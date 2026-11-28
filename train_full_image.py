"""Fit box-free CUB classifiers on the fixed split, then optionally score the locked models."""
import argparse
import csv
import hashlib
import json
import shutil
import statistics
import time
from pathlib import Path

import torch
from filelock import FileLock
from torch.nn import functional as F
from torch.utils.data import DataLoader

from bird_features import ARCH, LARGE_ARCH, LARGE_SHA256, REVISION
from full_image_model import (
    GLOBAL_WIDTH, GRID, HEAD_NAMES, HIGH_SIZE, IMAGE_SIZE, MIRROR, VIEW_NAMES, WIDTH, FullFrameViews, FullImageHead,
    blend_logits, combined_logits, extract_features, kernel_logits, load_full_encoder, restore_readout,
)
from train import ROOT, Birds, make_splits, read_pairs, save_test_results
from train_dinov2 import SEEDS, save_csv, save_json, save_tensor, score_logits

DEFAULT_RUN = ROOT / 'runs' / 'full_image_vitl14'
SPLIT_IDS_SHA256 = '32958a148ed1434db7d79101cabd8dc4f1343198a0006da7bb9566f3074b506d'
RECIPE = {'epochs': 28, 'batch_size': 128, 'lr': 0.0006, 'min_lr': 0.00002,
          'weight_decay': 0.02, 'dropout': 0.2, 'label_smoothing': 0.05}
SELECTION_VERSION = 3
KERNEL_RIDGE = 0.2
NATIVE_TRAIN = ('518_letterbox', '518_full_resize_flip')
MULTISCALE_TRAIN = ('518_letterbox', '672_letterbox_flip')


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode('utf-8')).hexdigest()


def file_digest(path):
    with path.open('rb') as file:
        return hashlib.file_digest(file, 'sha256').hexdigest()


def fixed_data(data):
    splits = make_splits(data, 42, include_boxes=False)
    ids = {split: [r['id'] for r in rows] for split, rows in splits.items()}
    if digest(ids) != SPLIT_IDS_SHA256:
        raise ValueError('Image IDs differ from the original three-seed experiment.')
    classes = list(read_pairs(data / 'classes.txt').values())
    metadata = {'architecture': LARGE_ARCH, 'revision': REVISION, 'weights_sha256': LARGE_SHA256,
                'grid': GRID, 'image_size': IMAGE_SIZE, 'crop': False, 'feature_version': 1,
                'split_seed': 42, 'split_ids_sha256': SPLIT_IDS_SHA256,
                'records_sha256': digest(splits), 'classes_sha256': digest(classes)}
    return splits, classes, metadata


def feature_bank(args, rows, split, metadata, device, encoder, view_names=VIEW_NAMES, image_size=IMAGE_SIZE):
    cache = args.run / 'features'
    cache.mkdir(exist_ok=True)
    path = cache / f'{split}.pt'
    ids = torch.tensor([r['id'] for r in rows])
    labels = torch.tensor([r['label'] for r in rows])
    expected = {**metadata, 'split': split, 'views': list(view_names), 'image_size': image_size}
    n, views = len(rows), len(view_names)
    shapes = {'global': (n, views, GLOBAL_WIDTH), 'cells': (n, views, GRID ** 2, WIDTH)}
    if path.is_file():
        data = torch.load(path, map_location='cpu', weights_only=True, mmap=True)
        if (data['metadata'] != expected or not torch.equal(data['ids'], ids)
                or not torch.equal(data['labels'], labels)
                or any(data[k].shape != s or data[k].dtype != torch.float16 for k, s in shapes.items())):
            raise ValueError(f'Feature cache does not match the dataset or model: {path}')
        return data

    if encoder is None:
        raise RuntimeError(f'Missing encoder for extracting {split}.')
    dataset = Birds(args.data, rows, False, False, 0, transform=FullFrameViews(view_names, image_size))
    loader = DataLoader(dataset, batch_size=args.image_batch, num_workers=args.workers, pin_memory=True)
    data = {k: torch.empty(shape, dtype=torch.float16) for k, shape in shapes.items()}
    start = time.monotonic()
    offset = 0
    print(f'Extracting {split}: {n} full images, {view_names}, {image_size}px', flush=True)
    for step, (images, batch_labels, batch_ids) in enumerate(loader, 1):
        end = offset + len(images)
        if not torch.equal(ids[offset:end], batch_ids) or not torch.equal(labels[offset:end], batch_labels):
            raise RuntimeError('Image order changed during feature extraction.')
        vectors, cells = extract_features(encoder, images.flatten(0, 1).to(device, non_blocking=True))
        data['global'][offset:end].copy_(vectors.reshape(-1, views, GLOBAL_WIDTH))
        data['cells'][offset:end].copy_(cells.reshape(-1, views, GRID ** 2, WIDTH))
        offset = end
        if step % 80 == 0 or end == n:
            print(f'  {split}: {end}/{n} images ({time.monotonic() - start:.0f}s)', flush=True)
    data.update(metadata=expected, labels=labels, ids=ids)
    save_tensor(path, data)
    return data


def device_features(bank, device):
    return {key: bank[key].to(device) for key in ('global', 'cells', 'labels')}


@torch.inference_mode()
def view_logits(head, bank):
    # Score both views before pooling so that each protocol can select its own epoch.
    scores = []
    for vectors, cells in zip(bank['global'].split(96), bank['cells'].split(96), strict=True):
        logits = head(vectors.flatten(0, 1), cells.flatten(0, 1))
        scores.append(logits.float().reshape(len(vectors), vectors.shape[1], -1))
    return torch.cat(scores)


def fit_head(kind, seed, train, val, class_count):
    torch.manual_seed(seed)
    device = train['labels'].device
    head = FullImageHead(kind, class_count).to(device)
    optimizer = torch.optim.AdamW(head.parameters(), lr=RECIPE['lr'], weight_decay=RECIPE['weight_decay'])
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, RECIPE['epochs'], eta_min=RECIPE['min_lr'])
    vectors = train['global'].flatten(0, 1)
    cells = train['cells'].flatten(0, 1) if kind == 'attention' else None
    labels = train['labels'].repeat_interleave(train['global'].shape[1])
    best = {}
    use_bfloat16 = torch.cuda.is_bf16_supported()
    for epoch in range(1, RECIPE['epochs'] + 1):
        head.train()
        batches = torch.randperm(len(labels), device=device).split(RECIPE['batch_size'])
        for batch in batches:
            # The global classifier never reads regional features.
            local = cells[batch] if kind == 'attention' else None
            with torch.autocast('cuda', dtype=torch.bfloat16, enabled=use_bfloat16):
                logits = head(vectors[batch], local)
                loss = F.cross_entropy(logits, labels[batch], label_smoothing=RECIPE['label_smoothing'])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        schedule.step()
        head.eval()
        logits = view_logits(head, val)
        for views in (1, 2):
            pooled = logits[:, :views].mean(1)
            correct = int((pooled.argmax(1) == val['labels']).sum())
            if views not in best or correct > best[views]['correct']:
                best[views] = {'epoch': epoch, 'correct': correct, 'logits': pooled.cpu(),
                               'model': {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}}
    return best


def fit_kernel(train, classes):
    gallery = F.normalize(train['global'].float().mean(1), dim=-1)
    cosine = gallery @ gallery.T
    gram = cosine + cosine.square()
    gram.diagonal().add_(KERNEL_RIDGE)
    targets = F.one_hot(train['labels'], classes).float()
    coefficients = torch.cholesky_solve(targets, torch.linalg.cholesky(gram))
    return {'gallery': gallery, 'coefficients': coefficients}


def validation_views(banks, multiscale):
    ordinary = banks['val']
    high = banks['val_high']
    mirror = banks['val_mirror']
    if any(not torch.equal(other[k], ordinary[k]) for other in (high, mirror) for k in ('ids', 'labels')):
        raise ValueError('Validation views must refer to the same ordered photographs.')
    def inputs(bank, count):
        return {k: bank[k][:, :count] for k in ('global', 'cells')}

    if multiscale:
        yield HIGH_SIZE, VIEW_NAMES[:1], 1, inputs(high, 1), True
        yield HIGH_SIZE, ('letterbox', MIRROR), 2, inputs(high, 2), True
        return
    yield IMAGE_SIZE, VIEW_NAMES[:1], 1, inputs(ordinary, 1), True
    yield IMAGE_SIZE, VIEW_NAMES, 2, inputs(ordinary, 2), True
    flipped = {k: torch.cat((ordinary[k][:, :1], mirror[k]), dim=1) for k in ('global', 'cells')}
    yield IMAGE_SIZE, ('letterbox', MIRROR), 1, flipped, False
    yield HIGH_SIZE, VIEW_NAMES[:1], 1, inputs(high, 1), False
    yield HIGH_SIZE, ('letterbox', MIRROR), 1, inputs(high, 2), False


@torch.inference_mode()
def compare_validation(banks, candidates, kernel, classes, device, multiscale):
    labels = banks['val']['labels']
    rows, protocols = [], []
    kinds = ('global',) if multiscale else HEAD_NAMES
    readouts = [(('global',), False), (('global',), True)]
    if not multiscale:
        readouts.extend([(('attention',), False), (HEAD_NAMES, False)])
    train_views = MULTISCALE_TRAIN if multiscale else NATIVE_TRAIN
    for size, names, fitted_views, inputs, original in validation_views(banks, multiscale):
        inputs = {k: v.to(device) for k, v in inputs.items()}
        kernel_scores = kernel_logits(kernel, inputs['global']).mean(1).cpu()
        by_head = {}
        for kind in kinds:
            for seed in SEEDS:
                fitted = candidates[kind, seed][fitted_views]
                if original:
                    by_head[kind, seed] = fitted['logits']
                else:
                    head = FullImageHead(kind, classes).to(device).eval()
                    head.load_state_dict(fitted['model'])
                    by_head[kind, seed] = view_logits(head, inputs).mean(1).cpu()
        for heads, mix in readouts:
            scores = {}
            for seed in SEEDS:
                logits = torch.stack([by_head[k, seed] for k in heads]).mean(0)
                if mix:
                    logits = blend_logits(logits, kernel_scores)
                metrics, matrix, _ = score_logits(logits, labels)
                correct = int(matrix.diag().sum())
                scores[seed] = {**metrics, 'correct': correct}
                epochs = [candidates[k, seed][fitted_views]['epoch'] for k in heads]
                rows.append({'training_views': '+'.join(train_views), 'heads': '+'.join(heads),
                             'kernel': mix, 'inference_size': size, 'views': '+'.join(names),
                             'seed': seed, 'epochs': '+'.join(map(str, epochs)), 'correct': correct, 'images': len(labels),
                             'top1': correct / len(labels), 'top5': metrics['top5'], 'macro_f1': metrics['macro_f1']})
            protocols.append({'training_views': train_views, 'size': size, 'names': names,
                              'heads': heads, 'kernel': mix, 'scores': scores,
                              'fitted_views': fitted_views, 'total': sum(m['correct'] for m in scores.values())})
    return rows, max(protocols, key=validation_rank)


def validation_rank(protocol):
    return (protocol['total'], -len(protocol['names']) * protocol['size'] ** 2,
            -len(protocol['heads']) - int(protocol['kernel']))


def fit_candidates(folder, train, val, class_count, metadata, multiscale):
    candidates = {}
    for kind in (('global',) if multiscale else HEAD_NAMES):
        for seed in SEEDS:
            prefix = 'multiscale_' if multiscale else ''
            path = folder / f'{prefix}{kind}_seed{seed}.pt'
            expected = {'metadata': metadata, 'training': RECIPE, 'seed': seed, 'head': kind}
            if multiscale:
                expected['training_views'] = list(MULTISCALE_TRAIN)
            if path.is_file():
                saved = torch.load(path, map_location='cpu', weights_only=True)
                if saved['settings'] != expected:
                    raise ValueError(f'Mismatched training recipe in {path}')
                best = saved['views']
            else:
                best = fit_head(kind, seed, train, val, class_count)
                save_tensor(path, {'settings': expected, 'views': best})
            candidates[kind, seed] = best
            print(f'{prefix}{kind}, seed {seed}, validation: ' + ', '.join(
                f'{v} view(s) {best[v]["correct"]}/{len(val["labels"])} (epoch {best[v]["epoch"]})'
                for v in (1, 2)), flush=True)
    return candidates

def select_models(args, banks, classes, metadata, device):
    folder = args.run / 'candidates'
    folder.mkdir(exist_ok=True)
    rows, winner = [], None
    for multiscale in (False, True):
        if multiscale:
            native, high = banks['train'], banks['train_high']
            if any(not torch.equal(native[k], high[k]) for k in ('ids', 'labels')):
                raise ValueError('Multi-scale training views have different image IDs or labels.')
            train = {'global': torch.stack((native['global'][:, 0], high['global'][:, 0]), dim=1).to(device),
                     'labels': native['labels'].to(device)}
            val = device_features(banks['val_high'], device)
        else:
            train = device_features(banks['train'], device)
            val = device_features(banks['val'], device)
        fitted = fit_candidates(folder, train, val, len(classes), metadata, multiscale)
        ridge = fit_kernel(train, len(classes))
        trials, best = compare_validation(banks, fitted, ridge, len(classes), device, multiscale)
        rows.extend(trials)
        if winner is None or validation_rank(best) > validation_rank(winner):
            winner, candidates, kernel = best, fitted, ridge
        del train, val
    heads, scores = winner['heads'], winner['scores']
    deployment_seed = max(SEEDS, key=lambda s: scores[s]['correct'])
    settings = {'training_views': list(winner['training_views']), 'inference_size': winner['size'], 'views': list(winner['names']),
                'heads': list(heads), 'kernel': winner['kernel']}
    selection = {'metadata': metadata, 'training': RECIPE, 'seeds': list(SEEDS), **settings,
                 'protocol_version': SELECTION_VERSION, 'kernel_ridge': KERNEL_RIDGE,
                 'deployment_seed': deployment_seed, 'checkpoints': {},
                 'selection_rule': 'Highest three-seed validation Top-1; ties prefer fewer input pixels, then fewer classifiers.'}
    kernel_cpu = {k: v.cpu() for k, v in kernel.items()} if winner['kernel'] else None
    for seed in SEEDS:
        path = args.run / f'seed{seed}'
        path.mkdir(exist_ok=True)
        picked = {k: candidates[k, seed][winner['fitted_views']] for k in heads}
        epochs = {k: h['epoch'] for k, h in picked.items()}
        config = {**metadata, **settings, 'seed': seed}
        checkpoint = {'config': config, 'classes': classes, 'epochs': epochs, 'validation': scores[seed],
                      'heads': {k: h['model'] for k, h in picked.items()}}
        if kernel_cpu is not None:
            checkpoint['kernel'] = kernel_cpu
        save_tensor(path / 'best.pt', checkpoint)
        selection['checkpoints'][str(seed)] = {'epochs': epochs, 'validation': scores[seed],
                                               'sha256': file_digest(path / 'best.pt')}
        if seed == deployment_seed:
            temporary = args.run / 'full_best.tmp'
            shutil.copyfile(path / 'best.pt', temporary)
            temporary.replace(args.run / 'full_best.pt')
    save_csv(args.run / 'validation_candidates.csv', rows)
    save_json(args.run / 'selection.json', selection)
    print(f'Validation selection: {heads}, {selection["views"]}, deployment seed {deployment_seed}.', flush=True)


def previous_results():
    archive = ROOT / 'results' / 'dinov2_letterbox'
    reference = json.loads((archive / 'selection.json').read_text(encoding='utf-8'))['metadata']
    # The older manifest hashed full records including boxes. The current ID hash
    # was verified against the ordered IDs from that same run, without reading boxes in training.
    if (reference['architecture'] != ARCH or reference['split_seed'] != 42
            or reference['split_sha256'] != '40122ce37b1e511dcd2975be60d9b52bc99a4e2601d3ad310f588f6aed996df6'):
        raise ValueError('Archived ViT-B results do not match the original fixed split.')
    with (archive / 'comparison.csv').open(encoding='utf-8', newline='') as file:
        rows = {(r['split'], int(r['seed'])): r for r in csv.DictReader(file) if r['mode'] == 'full'}
    if set(rows) != {(s, seed) for s in ('val', 'test') for seed in SEEDS}:
        raise ValueError('Incomplete archived full-image baseline.')
    return rows


@torch.inference_mode()
def evaluate(args, rows, classes, metadata, selection, device):
    picked = {}
    for seed in SEEDS:
        path = args.run / f'seed{seed}' / 'best.pt'
        record = selection['checkpoints'][str(seed)]
        if file_digest(path) != record['sha256']:
            raise ValueError(f'{path} has changed since validation selection.')
        checkpoint = torch.load(path, map_location='cpu', weights_only=True)
        config = {**metadata, **{k: selection[k] for k in ('training_views', 'heads', 'views', 'inference_size', 'kernel')}, 'seed': seed}
        if (checkpoint['config'] != config or checkpoint['classes'] != classes
                or checkpoint['validation'] != record['validation'] or checkpoint['epochs'] != record['epochs']):
            raise ValueError(f'{path} does not match the validation selection.')
        picked[seed] = checkpoint

    previous = previous_results()
    views = len(selection['views'])
    encoder = None if (args.run / 'features' / 'test.pt').is_file() else load_full_encoder(device)
    bank = feature_bank(args, rows, 'test', metadata, device, encoder, selection['views'], selection['inference_size'])
    del encoder
    comparison = []
    for seed, checkpoint in picked.items():
        heads, kernel = restore_readout(checkpoint, device)
        parts = []
        for vectors, cells in zip(bank['global'].split(64), bank['cells'].split(64), strict=True):
            parts.append(combined_logits(heads, vectors[:, :views].to(device), cells[:, :views].to(device), kernel).cpu())
        logits = torch.cat(parts)
        labels = bank['labels']
        scores, matrix, predictions = score_logits(logits, labels)
        correct = int(matrix.diag().sum())
        scores.update(accuracy=correct / len(rows), correct=correct, images=len(rows),
                      top5=logits.topk(5).indices.eq(labels[:, None]).any(1).sum().item() / len(rows),
                      epochs=checkpoint['epochs'], split_ids_sha256=SPLIT_IDS_SHA256,
                      checkpoint_sha256=selection['checkpoints'][str(seed)]['sha256'], smoke=False)
        triples = zip(bank['ids'].tolist(), labels.tolist(), predictions, strict=True)
        save_test_results(args.run / f'seed{seed}', scores, matrix, triples)
        for split, current in [('val', checkpoint['validation']), ('test', scores)]:
            baseline = previous[split, seed]
            images = int(baseline['images'])
            if images != (len(rows) if split == 'test' else 1200):
                raise ValueError('Baseline and current image counts differ.')
            entry = {'split': split, 'seed': seed, 'images': images,
                     'previous_correct': round(float(baseline['dinov2_top1']) * images),
                     'current_correct': current['correct']}
            for metric in ('top1', 'top5', 'macro_f1'):
                before = (entry['previous_correct'] / images if metric == 'top1'
                          else float(baseline['dinov2_' + metric]))
                after = current['correct'] / images if metric == 'top1' else current[metric]
                entry.update({f'previous_{metric}': before, f'current_{metric}': after,
                              f'gain_{metric}_pp': 100 * (after - before)})
            comparison.append(entry)
        print(f'Seed {seed}: official test Top-1 {correct}/{len(rows)} = {scores["accuracy"]:.4%}', flush=True)

    summary = []
    for split in ('val', 'test'):
        subset = [r for r in comparison if r['split'] == split]
        for metric in ('top1', 'top5', 'macro_f1'):
            row = {'split': split, 'metric': metric, 'seeds': len(subset)}
            for key, column in [('previous', f'previous_{metric}'), ('current', f'current_{metric}'),
                                ('gain_pp', f'gain_{metric}_pp')]:
                values = [r[column] for r in subset]
                row[key + '_mean'] = statistics.mean(values)
                row[key + '_sample_sd'] = statistics.stdev(values)
            summary.append(row)
    save_csv(args.results / 'comparison.csv', comparison)
    save_csv(args.results / 'summary.csv', summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=ROOT / 'data' / 'CUB_200_2011')
    parser.add_argument('--run', type=Path, default=DEFAULT_RUN)
    parser.add_argument('--results', type=Path)
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--image-batch', type=int, default=6, help='Photos per encoder batch (up to two views each)')
    action = parser.add_mutually_exclusive_group()
    action.add_argument('--prepare', action='store_true', help='Only cache training and validation features')
    action.add_argument('--evaluate', action='store_true', help='Also evaluate the validation-selected models on the official test set')
    args = parser.parse_args()
    if args.workers < 0 or args.image_batch < 1:
        parser.error('--workers must be nonnegative and --image-batch positive.')
    if not torch.cuda.is_available():
        parser.error('CUDA is required for the full experiment.')
    if args.results is None:
        args.results = (ROOT / 'results' / 'full_image_vitl14' if args.run.resolve() == DEFAULT_RUN
                        else args.run / 'results')
    args.run.mkdir(exist_ok=True, parents=True)
    args.results.mkdir(exist_ok=True, parents=True)
    device = torch.device('cuda')
    with FileLock(str(args.run / '.lock'), timeout=0):
        splits, classes, metadata = fixed_data(args.data)
        lock = args.run / 'selection.json'
        if args.prepare or not lock.is_file():
            needed = {'train': ('train', VIEW_NAMES, IMAGE_SIZE), 'val': ('val', VIEW_NAMES, IMAGE_SIZE),
                      'val_mirror': ('val', (MIRROR,), IMAGE_SIZE),
                      'val_high': ('val', ('letterbox', MIRROR), HIGH_SIZE),
                      'train_high': ('train', (MIRROR,), HIGH_SIZE)}
            encoder = (load_full_encoder(device) if any(not (args.run / 'features' / f'{s}.pt').is_file()
                                                        for s in needed) else None)
            banks = {key: feature_bank(args, splits[s], key, metadata, device, encoder, names, size)
                     for key, (s, names, size) in needed.items()}
            del encoder
            if args.prepare:
                return
            select_models(args, banks, classes, metadata, device)
            del banks
        selection = json.loads(lock.read_text(encoding='utf-8'))
        if (selection['metadata'] != metadata or selection['training'] != RECIPE or selection['seeds'] != list(SEEDS)
                or selection.get('protocol_version') != SELECTION_VERSION or selection.get('kernel_ridge') != KERNEL_RIDGE):
            raise ValueError('Selection and current recipe differ. Choose an independent --run directory.')
        save_json(args.results / 'selection.json', selection)
        with (args.run / 'validation_candidates.csv').open(encoding='utf-8', newline='') as file:
            save_csv(args.results / 'validation_candidates.csv', list(csv.DictReader(file)))
        if args.evaluate:
            evaluate(args, splits['test'], classes, metadata, selection, device)


if __name__ == '__main__':
    main()
