"""Fit or evaluate DINOv2 linear classifiers for both Letterbox input conditions."""
import argparse
import csv
import hashlib
import json
import statistics
from pathlib import Path

import torch
from filelock import FileLock
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

from bird_features import ARCH, IMAGE_SIZE, REVISION, WEIGHTS_SHA256, WIDTHS, classify_features, image_features, load_encoder
from train import ROOT, Birds, make_splits, metrics, read_pairs, save_test_results

SEEDS = (42, 43, 44)
MODES = ('full', 'box')
MARGIN = 0.1
RECIPE = {'epochs': 32, 'batch_size': 256, 'lr': 0.001, 'min_lr': 0.00002,
          'weight_decay': 0.01, 'dropout': 0.2, 'label_smoothing': 0.05}
SCORES = ('top1', 'top5', 'macro_f1')


def save_tensor(path, value):
    temporary = path.with_suffix('.tmp')
    torch.save(value, temporary)
    temporary.replace(path)


def save_json(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n', encoding='utf-8')
    temporary.replace(path)


def save_csv(path, rows):
    temporary = path.with_suffix('.tmp')
    with temporary.open('w', encoding='utf-8', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def get_features(encoder, device, data, rows, split, mode, run, signature, workers):
    cache = run / 'features'
    cache.mkdir(exist_ok=True)
    path = cache / f'{mode}_{split}.pt'
    ids = torch.tensor([row['id'] for row in rows])
    labels = torch.tensor([row['label'] for row in rows])
    expected = {**signature, 'split': split, 'mode': mode, 'views': 2 if split == 'train' else 1}
    if path.exists():
        cached = torch.load(path, map_location='cpu', weights_only=True)
        if (cached['metadata'] != expected or not torch.equal(cached['ids'], ids)
                or not torch.equal(cached['labels'], labels)
                or cached['features'].shape != (len(rows), expected['views'], WIDTHS['multilayer'])):
            raise ValueError(f'Feature cache does not match these inputs: {path}')
        return cached['features'].to(device), labels.to(device)
    dataset = Birds(data, rows, False, mode == 'box', MARGIN, 'letterbox', IMAGE_SIZE)
    loader = DataLoader(dataset, batch_size=16, num_workers=workers, pin_memory=True)
    print(f'Extracting {mode} {split}: {len(rows)} images, {expected["views"]} view(s)', flush=True)
    chunks = []
    for images, _, _ in loader:
        images = images.to(device, non_blocking=True)
        views = [image_features(encoder, images)]
        if split == 'train':
            views.append(image_features(encoder, images.flip(-1)))
        chunks.append(torch.stack(views, dim=1).cpu())
    features = torch.cat(chunks)
    save_tensor(path, {'metadata': expected, 'ids': ids, 'labels': labels, 'features': features})
    return features.to(device), labels.to(device)


def score_logits(logits, labels):
    guesses = logits.topk(5, dim=1).indices
    num_classes = logits.shape[1]
    matrix = torch.bincount(labels * num_classes + guesses[:, 0], minlength=num_classes ** 2)
    matrix = matrix.reshape(num_classes, num_classes).cpu()
    scores = metrics(matrix)
    scores.update(loss=F.cross_entropy(logits, labels).item(),
                  top5=guesses.eq(labels[:, None]).any(dim=1).float().mean().item())
    return scores, matrix, guesses[:, 0].tolist()


def fit_head(train_x, train_y, val_x, val_y, seed, class_count):
    torch.manual_seed(seed)
    device = train_x.device
    head = nn.Linear(train_x.shape[1], class_count).to(device)
    optimizer = torch.optim.AdamW(head.parameters(), lr=RECIPE['lr'], weight_decay=RECIPE['weight_decay'])
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, RECIPE['epochs'], eta_min=RECIPE['min_lr'])
    best, history = None, []
    for epoch in range(1, RECIPE['epochs'] + 1):
        for batch in torch.randperm(len(train_y), device=device).split(RECIPE['batch_size']):
            inputs = F.dropout(train_x[batch], p=RECIPE['dropout'], training=True)
            loss = F.cross_entropy(head(inputs), train_y[batch], label_smoothing=RECIPE['label_smoothing'])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        schedule.step()
        with torch.inference_mode():
            scores, _, _ = score_logits(head(val_x), val_y)
        history.append({'epoch': epoch, **scores})
        if best is None or scores['accuracy'] > best['validation']['accuracy']:
            best = {'epoch': epoch, 'validation': scores,
                    'model': {name: tensor.detach().cpu().clone() for name, tensor in head.state_dict().items()}}
    return best, history


def train_heads(args, encoder, device, splits, signature, classes):
    history = []
    selection = {'metadata': signature, 'training': RECIPE, 'modes': {}}
    for mode in MODES:
        train_views, train_labels = get_features(encoder, device, args.data, splits['train'], 'train',
                                                 mode, args.run, signature, args.workers)
        val_views, val_labels = get_features(encoder, device, args.data, splits['val'], 'val',
                                             mode, args.run, signature, args.workers)
        train_labels = train_labels.repeat_interleave(train_views.shape[1])
        by_variant = {}
        for variant, width in WIDTHS.items():
            train_x = train_views.flatten(0, 1)[:, :width].float().contiguous()
            val_x = val_views[:, 0, :width].float().contiguous()
            by_variant[variant] = {}
            for seed in SEEDS:
                best, epochs = fit_head(train_x, train_labels, val_x, val_labels, seed, len(classes))
                by_variant[variant][seed] = best
                info = {'mode': mode, 'features': variant, 'seed': seed}
                history.extend({**info, **row} for row in epochs)
                print(f'{mode} {variant} seed {seed}: val Top-1 {best["validation"]["accuracy"]:.2%} '
                      f'at epoch {best["epoch"]}', flush=True)

        # Select the feature recipe by its three-seed validation mean. A tie keeps the smaller head.
        variant = max(WIDTHS, key=lambda key: statistics.mean(
            head['validation']['accuracy'] for head in by_variant[key].values()))
        heads = by_variant[variant]
        best_seed = max(SEEDS, key=lambda seed: heads[seed]['validation']['accuracy'])
        selection['modes'][mode] = {'features': variant, 'deployment_seed': best_seed}
        for seed, head in heads.items():
            config = {**signature, 'features': variant, 'seed': seed, 'crop': mode == 'box',
                      'resize_mode': 'letterbox'}
            checkpoint = {**head, 'config': config, 'classes': classes}
            path = args.run / f'{mode}_seed{seed}'
            path.mkdir(exist_ok=True)
            save_tensor(path / 'best.pt', checkpoint)
            if seed == best_seed:
                save_tensor(args.run / f'{mode}_best.pt', checkpoint)
    save_csv(args.run / 'validation_history.csv', history)
    save_json(args.run / 'selection.json', selection)
    return selection


def publish_validation(run, results, selection):
    best = {}
    with (run / 'validation_history.csv').open(encoding='utf-8', newline='') as file:
        for row in csv.DictReader(file):
            key = row['mode'], row['features'], row['seed']
            if key not in best or float(row['accuracy']) > float(best[key]['accuracy']):
                best[key] = row
    save_csv(results / 'validation_candidates.csv', list(best.values()))
    save_json(results / 'selection.json', selection)


def evaluate_selected(args, encoder, device, splits, signature, selection, classes):
    archive = ROOT / 'results' / 'full_letterbox_comparison'
    baseline = json.loads((archive / 'test_summary.json').read_text(encoding='utf-8'))
    if baseline['split_sha256'] != signature['split_sha256'] or baseline['training_seeds'] != list(SEEDS):
        raise ValueError('The archived baseline uses different image splits or training seeds.')

    def baseline_rows(filename):
        with (archive / filename).open(encoding='utf-8-sig', newline='') as file:
            return {int(row['seed']): row for row in csv.DictReader(file)}

    baseline_val = baseline_rows('validation_comparison.csv')
    baseline_test = baseline_rows('test_comparison.csv')
    selected = {}
    for mode in MODES:
        for seed in SEEDS:
            path = args.run / f'{mode}_seed{seed}' / 'best.pt'
            checkpoint = torch.load(path, map_location='cpu', weights_only=True)
            expected = {**signature, 'seed': seed, 'crop': mode == 'box', 'resize_mode': 'letterbox',
                        'features': selection['modes'][mode]['features']}
            if checkpoint['config'] != expected or checkpoint['classes'] != classes:
                raise ValueError(f'{path} does not match the validation selection')
            selected[mode, seed] = checkpoint

    rows = []
    for mode in MODES:
        views, labels = get_features(encoder, device, args.data, splits['test'], 'test', mode,
                                     args.run, signature, args.workers)
        for seed in SEEDS:
            checkpoint = selected[mode, seed]
            logits = classify_features(checkpoint, views[:, 0])
            test, matrix, predictions = score_logits(logits, labels)
            test.update(checkpoint_epoch=checkpoint['epoch'], split_sha256=signature['split_sha256'], smoke=False)
            triples = [(row['id'], row['label'], guess) for row, guess in zip(splits['test'], predictions, strict=True)]
            save_test_results(args.run / f'{mode}_seed{seed}', test, matrix, triples)
            for split, new in [('val', checkpoint['validation']), ('test', test)]:
                output = {'split': split, 'mode': mode, 'seed': seed, 'images': len(splits[split]),
                          'features': checkpoint['config']['features'], 'best_epoch': checkpoint['epoch']}
                for key in SCORES:
                    metric = 'accuracy' if key == 'top1' else key
                    reference = (baseline_val[seed][f'{mode}_{metric}'] if split == 'val'
                                 else baseline_test[seed][f'{mode}_test_{key}'])
                    output[f'baseline_{key}'] = float(reference)
                    output[f'dinov2_{key}'] = new[metric]
                    output[f'gain_{key}_pp'] = 100 * (new[metric] - float(reference))
                rows.append(output)
            print(f'{mode} seed {seed}: official test Top-1 {test["accuracy"]:.2%}', flush=True)

    summary = []
    for split in ('val', 'test'):
        for mode in MODES:
            subset = [row for row in rows if row['mode'] == mode and row['split'] == split]
            for key in SCORES:
                result = {'split': split, 'mode': mode, 'metric': key}
                for name, column in [('baseline', f'baseline_{key}'), ('dinov2', f'dinov2_{key}'),
                                     ('gain_pp', f'gain_{key}_pp')]:
                    values = [row[column] for row in subset]
                    result[name + '_mean'] = statistics.mean(values)
                    result[name + '_sd'] = statistics.stdev(values)
                summary.append(result)
    save_csv(args.results / 'comparison.csv', rows)
    save_csv(args.results / 'summary.csv', summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=ROOT / 'data' / 'CUB_200_2011')
    parser.add_argument('--run', type=Path, default=ROOT / 'runs' / 'dinov2_letterbox')
    parser.add_argument('--results', type=Path, help='Report directory. Custom runs default to their own results folder.')
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--evaluate', action='store_true', help='Also score validation-selected heads on the official test set')
    args = parser.parse_args()
    if not torch.cuda.is_available():
        parser.error('Training and comparison require a CUDA GPU.')
    if args.results is None:
        default_run = ROOT / 'runs' / 'dinov2_letterbox'
        args.results = ROOT / 'results' / 'dinov2_letterbox' if args.run.resolve() == default_run else args.run / 'results'
    device = torch.device('cuda')
    args.run.mkdir(parents=True, exist_ok=True)
    args.results.mkdir(parents=True, exist_ok=True)
    with FileLock(str(args.run / '.lock'), timeout=0):
        splits = make_splits(args.data, 42)
        split_hash = hashlib.sha256(json.dumps(splits, sort_keys=True).encode()).hexdigest()
        signature = {'architecture': ARCH, 'revision': REVISION, 'weights_sha256': WEIGHTS_SHA256,
                     'split_sha256': split_hash, 'split_seed': 42, 'image_size': IMAGE_SIZE,
                     'margin': MARGIN, 'feature_version': 1}
        classes = list(read_pairs(args.data / 'classes.txt').values())
        encoder = load_encoder(device)
        manifest = args.run / 'selection.json'
        if manifest.is_file():
            selection = json.loads(manifest.read_text(encoding='utf-8'))
            if selection['metadata'] != signature or selection['training'] != RECIPE:
                raise ValueError('Existing run uses a different recipe. Choose a new --run directory.')
            print('Reusing validation-selected heads.', flush=True)
        else:
            selection = train_heads(args, encoder, device, splits, signature, classes)
        publish_validation(args.run, args.results, selection)
        if args.evaluate:
            evaluate_selected(args, encoder, device, splits, signature, selection, classes)


if __name__ == '__main__':
    main()
