"""Train or resume the six Letterbox runs and regenerate their paired results."""

import argparse
import csv
import hashlib
import json
import os
import statistics
import subprocess
import sys
from math import isclose
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from torch import nn
from torch.utils.data import DataLoader

from train import ROOT, Birds, build_model, make_splits, run_epoch, save_test_results

SEEDS = (42, 43, 44)
PREFIXES = {'full': 'full_letterbox', 'box': 'letterbox'}
METRICS = {'top1': 'accuracy', 'top5': 'top5', 'macro_f1': 'macro_f1'}
SPLIT_SEED = 42
TRAINING = {'epochs': 10, 'freeze_epochs': 2, 'batch_size': 32, 'workers': 4, 'margin': 0.1}


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def check_config(config, expected, path):
    for key, value in expected.items():
        if config.get(key) != value:
            raise ValueError(f'{path}: expected {key}={value!r}, found {config.get(key)!r}')


def load_checkpoint(path, expected, split_hash):
    checkpoint = torch.load(path, map_location='cpu', weights_only=False)
    check_config(checkpoint['config'], expected, path)
    if checkpoint['split_sha256'] != split_hash:
        raise ValueError(f'{path}: dataset split does not match this reproduction')
    return checkpoint


def prepare_run(data, run, expected, split_hash, split_ids):
    config = run / 'config.json'
    last = run / 'last.pt'
    completed = run / 'completed.json'
    if config.exists():
        check_config(read_json(config), expected, config)

    if not completed.exists():
        args = ['--data', str(data), '--run', str(run), '--seed', str(expected['seed']),
                '--split-seed', str(SPLIT_SEED), '--resize-mode', 'letterbox']
        for key, value in TRAINING.items():
            args += ['--' + key.replace('_', '-'), str(value)]
        if expected['crop']:
            args.append('--crop')
        if last.is_file():
            load_checkpoint(last, expected, split_hash)
            args.append('--resume')
        elif config.exists() or (run / 'history.csv').exists() or (run / 'best.pt').exists():
            raise RuntimeError(f'{run}: incomplete run without last.pt. Use a new --runs-dir for a fresh run.')
        print(f'{"Resuming" if last.is_file() else "Training"} {run.name}', flush=True)
        subprocess.run([sys.executable, '-u', str(ROOT / 'train.py'), *args], check=True, cwd=ROOT)
    else:
        print(f'Reusing {run.name}', flush=True)

    check_config(read_json(completed), {'epochs': TRAINING['epochs'], 'smoke': False}, completed)
    if read_json(run / 'splits.json') != split_ids:
        raise ValueError(f'{run}: recorded split image IDs do not match this reproduction')
    path = run / 'best.pt'
    checkpoint = load_checkpoint(path, expected, split_hash)
    with (run / 'history.csv').open(newline='', encoding='utf-8') as file:
        history = list(csv.DictReader(file))
    if [int(row['epoch']) for row in history] != list(range(1, TRAINING['epochs'] + 1)):
        raise ValueError(f'{run}: training history is missing or repeats an epoch')
    best = max(history, key=lambda row: float(row['val_accuracy']))
    if (checkpoint['epoch'] != int(best['epoch'])
            or not isclose(checkpoint['best_val_accuracy'], float(best['val_accuracy']), abs_tol=1e-8)):
        raise ValueError(f'{path}: checkpoint does not match the best validation epoch')
    return path, checkpoint['epoch'], checkpoint['best_val_accuracy'], checkpoint['model']


def evaluate(model, device, criterion, data, rows, crop):
    dataset = Birds(data, rows, False, crop, TRAINING['margin'], 'letterbox')
    loader = DataLoader(dataset, batch_size=TRAINING['batch_size'], pin_memory=True)
    with torch.inference_mode():
        scores, matrix, predictions = run_epoch(model, loader, device, criterion)
    if [(image_id, label) for image_id, label, _ in predictions] != [
            (row['id'], row['label']) for row in rows]:
        raise RuntimeError('Evaluation prediction IDs or labels differ from the requested split')
    return scores, matrix, predictions


def compare_seed(seed, checkpoints, model, device, criterion, data, splits, split_hash, staging):
    validation_scores = {}
    correct = {}
    paths, epochs, best_accuracies, test_scores = {}, {}, {}, {}
    for mode in PREFIXES:
        path, epoch, best_accuracy, weights = checkpoints[seed, mode]
        paths[mode] = (path.relative_to(ROOT) if path.is_relative_to(ROOT) else path).as_posix()
        epochs[mode], best_accuracies[mode] = epoch, best_accuracy
        model.load_state_dict(weights)
        crop = mode == 'box'
        validation_scores[mode], _, predictions = evaluate(model, device, criterion, data, splits['val'], crop)
        correct[mode] = {image_id for image_id, label, guess in predictions if label == guess}
        test_scores[mode], matrix, predictions = evaluate(model, device, criterion, data, splits['test'], crop)
        test_scores[mode].update(checkpoint_epoch=epoch, split_sha256=split_hash, smoke=False)

        destination = staging / path.parent.name
        destination.mkdir()
        save_test_results(destination, test_scores[mode], matrix, predictions)
        print(f'{path.parent.name}: validation Top-1 {validation_scores[mode]["accuracy"]:.2%}, '
              f'test Top-1 {test_scores[mode]["accuracy"]:.2%}', flush=True)

    validation = {'seed': seed, 'full_best_epoch': epochs['full'], 'box_best_epoch': epochs['box'],
                  'validation_images': len(splits['val'])}
    test = {'seed': seed, 'test_images': len(splits['test']),
            **{f'{mode}_checkpoint': paths[mode] for mode in PREFIXES},
            **{f'{mode}_best_epoch': epochs[mode] for mode in PREFIXES},
            **{f'{mode}_val_top1': best_accuracies[mode] for mode in PREFIXES}}
    for key, metric in METRICS.items():
        validation[f'full_{metric}'] = validation_scores['full'][metric]
        validation[f'box_{metric}'] = validation_scores['box'][metric]
        test[f'full_test_{key}'] = test_scores['full'][metric]
        test[f'box_test_{key}'] = test_scores['box'][metric]
        test[f'box_minus_full_{key}_pp'] = (test_scores['box'][metric] - test_scores['full'][metric]) * 100

    full_only = len(correct['full'] - correct['box'])
    box_only = len(correct['box'] - correct['full'])
    validation.update(box_minus_full_top1_pp=100 * (box_only - full_only) / len(splits['val']),
                      full_only_correct=full_only, box_only_correct=box_only)
    return validation, test


def write_csv(path, rows):
    with path.open('w', newline='', encoding='utf-8') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def describe(values):
    return {'mean': statistics.mean(values), 'sample_std': statistics.stdev(values)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=ROOT / 'data' / 'CUB_200_2011')
    parser.add_argument('--runs-dir', type=Path, default=ROOT / 'runs',
                        help='Training directory. Choose a new directory to train all six from scratch.')
    args = parser.parse_args()
    data, runs_dir = args.data.resolve(), args.runs_dir.resolve()
    if not torch.cuda.is_available():
        parser.error('A CUDA GPU is required for the six-run reproduction.')
    torch.backends.cudnn.benchmark = False

    splits = make_splits(data, SPLIT_SEED)
    split_hash = hashlib.sha256(json.dumps(splits, sort_keys=True).encode()).hexdigest()
    split_ids = {name: [row['id'] for row in rows] for name, rows in splits.items()}
    output = runs_dir / 'full_letterbox_reproduction'
    output.mkdir(parents=True, exist_ok=True)

    # The OS releases this lock on exit, including after an interrupted run.
    with (output / '.lock').open('a+b') as lock:
        try:
            if os.name == 'nt':
                import msvcrt
                lock.seek(0)
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            parser.error(f'Another reproduction is using {runs_dir}.')

        checkpoints = {}
        for seed in SEEDS:
            for mode, prefix in PREFIXES.items():
                run = runs_dir / f'{prefix}_seed{seed}'
                expected = {**TRAINING, 'seed': seed, 'split_seed': SPLIT_SEED, 'crop': mode == 'box',
                            'resize_mode': 'letterbox', 'smoke': False}
                checkpoints[seed, mode] = prepare_run(data, run, expected, split_hash, split_ids)

        device = torch.device('cuda')
        model = build_model().to(device)
        criterion = nn.CrossEntropyLoss()
        with TemporaryDirectory(dir=output) as temporary:
            staging = Path(temporary)
            validation_rows, test_rows = [], []
            for seed in SEEDS:
                validation, test = compare_seed(seed, checkpoints, model, device, criterion, data,
                                                splits, split_hash, staging)
                validation_rows.append(validation)
                test_rows.append(test)

            summary = {
                'dataset': 'CUB-200-2011', 'evaluation_split': 'official_test',
                'test_images': len(splits['test']), 'classes': model.fc.out_features,
                'split_seed': SPLIT_SEED, 'split_sha256': split_hash, 'training_seeds': list(SEEDS),
                'checkpoint_selection': 'Highest validation Top-1 for each run, earliest epoch on ties',
                'box_uses_annotated_bounds_at_inference': True, 'box_margin_per_side': TRAINING['margin'],
                'full_letterbox': {key: describe([row[f'full_test_{key}'] for row in test_rows])
                                   for key in METRICS},
                'box_letterbox': {key: describe([row[f'box_test_{key}'] for row in test_rows])
                                  for key in METRICS},
                'box_minus_full_percentage_points': {
                    key: describe([row[f'box_minus_full_{key}_pp'] for row in test_rows]) for key in METRICS},
            }
            write_csv(staging / 'validation_comparison.csv', validation_rows)
            write_csv(staging / 'test_comparison.csv', test_rows)
            (staging / 'test_summary.json').write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')
            for file in staging.rglob('*'):
                if file.is_file():
                    destination = output / file.relative_to(staging)
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    file.replace(destination)

    print(f'Validation and official test comparisons saved to {output}', flush=True)


if __name__ == '__main__':
    main()
