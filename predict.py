import argparse
import json
import math
from collections import Counter
from itertools import batched
from pathlib import Path

import torch
from PIL import Image, ImageOps

from bird_features import ARCH, LARGE_ARCH, classify_features, image_features, load_encoder
from train import ROOT, build_model, crop_bird, image_transform


def default_checkpoint(needs_box):
    whole = ROOT / 'runs' / 'full_image_vitl14'
    optimized = ROOT / 'runs' / 'dinov2_letterbox'
    if needs_box:
        return optimized / 'box_best.pt'
    if (whole / 'selection.json').is_file():
        return whole / 'full_best.pt'
    if (optimized / 'selection.json').is_file():
        return optimized / 'full_best.pt'
    return ROOT / 'runs' / 'baseline_full' / 'best.pt'


@torch.inference_mode()
def predict_species(images, checkpoint, device):
    """Use one classifier for all supplied RGB crops, preserving their order."""
    config = checkpoint['config']
    architecture = config.get('architecture')
    if architecture == LARGE_ARCH:
        from full_image_model import FullFrameViews, combined_logits, extract_features, load_full_encoder, restore_readout
        transform = FullFrameViews(config['views'], config.get('inference_size', config['image_size']))
        heads, kernel = restore_readout(checkpoint, device)
        encoder = load_full_encoder(device)
    else:
        transform = image_transform(resize_mode=config.get('resize_mode', 'legacy'), image_size=config.get('image_size', 224))
        if architecture == ARCH:
            encoder = load_encoder(device)
        else:
            model = build_model()
            model.load_state_dict(checkpoint['model'])
            model.to(device).eval()

    predictions = []
    # A full-image input already contains multiple views. Box crops can share a GPU batch.
    for batch in batched(images, 1 if architecture == LARGE_ARCH else 8):
        if architecture == LARGE_ARCH:
            vectors, cells = extract_features(encoder, transform(batch[0]).to(device))
            logits = combined_logits(heads, vectors.unsqueeze(0), cells.unsqueeze(0), kernel)
        else:
            inputs = torch.stack([transform(image) for image in batch]).to(device)
            if architecture == ARCH:
                logits = classify_features(checkpoint, image_features(encoder, inputs))
            else:
                logits = model(inputs)
        scores, indices = logits.softmax(dim=1).topk(5, dim=1)
        for values, labels in zip(scores.tolist(), indices.tolist(), strict=True):
            predictions.append([{'class': checkpoint['classes'][label], 'score': value}
                                for label, value in zip(labels, values, strict=True)])
    return predictions


def predict_flock(image, checkpoint, device, threshold):
    from multi_bird import detect_birds
    detections = detect_birds(image, device, threshold)
    if detections:
        crops = (crop_bird(image, bird['bbox'], checkpoint['config']['margin']) for bird in detections)
        rankings = predict_species(crops, checkpoint, device)
        for number, (bird, ranking) in enumerate(zip(detections, rankings, strict=True), 1):
            bird.update(id=number, top5=ranking)
    counts = Counter(bird['top5'][0]['class'] for bird in detections)
    return {'image_size': {'width': image.width, 'height': image.height}, 'bbox_format': 'xywh',
            'detection_threshold': threshold, 'bird_count': len(detections),
            'species_counts': dict(counts), 'birds': detections}


def main():
    parser = argparse.ArgumentParser(description='Identify bird species in a photograph.')
    parser.add_argument('image', type=Path)
    parser.add_argument('--checkpoint', type=Path, help='Override the default validation-selected species classifier')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--bbox', type=float, nargs=4, metavar=('X', 'Y', 'WIDTH', 'HEIGHT'),
                      help='Manually specify one bird box, in original image pixels')
    mode.add_argument('--multi', action='store_true', help='Automatically locate birds and classify each one')
    parser.add_argument('--detection-threshold', type=float, metavar='SCORE',
                        help='Minimum bird detection score for --multi, between 0 and 1 (default 0.5)')
    parser.add_argument('--annotated', type=Path, metavar='IMAGE', help='Save numbered bird boxes as JPG or PNG with --multi')
    parser.add_argument('--output', type=Path, help='Also write the JSON predictions to this path')
    args = parser.parse_args()
    if not args.multi and (args.annotated is not None or args.detection_threshold is not None):
        parser.error('--annotated and --detection-threshold require --multi.')
    if args.detection_threshold is not None and not 0 <= args.detection_threshold <= 1:
        parser.error('--detection-threshold must be a finite number between 0 and 1.')
    if args.annotated and args.annotated.suffix.lower() not in ('.jpg', '.jpeg', '.png'):
        parser.error('--annotated must be a JPG or PNG file.')
    paths = [path.resolve() for path in (args.image, args.output, args.annotated) if path is not None]
    if len(set(paths)) != len(paths):
        parser.error('Use distinct paths for the input image and each output file.')

    needs_box = args.multi or args.bbox is not None
    path = args.checkpoint or default_checkpoint(needs_box)
    if not path.is_file():
        parser.error(f'Species checkpoint not found: {path}. Train the classifier or supply --checkpoint.')
    checkpoint = torch.load(path, map_location='cpu', weights_only=False)
    config = checkpoint['config']
    if config['crop'] and not needs_box:
        parser.error('This bird-box checkpoint requires --multi or --bbox X Y WIDTH HEIGHT.')
    if needs_box and not config['crop']:
        parser.error('--multi and --bbox require a bird-box species checkpoint.')
    with Image.open(args.image) as source:
        image = (ImageOps.exif_transpose(source) if args.multi else source).convert('RGB')
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    if args.multi:
        from multi_bird import DEFAULT_THRESHOLD, draw_birds
        threshold = DEFAULT_THRESHOLD if args.detection_threshold is None else args.detection_threshold
        results = predict_flock(image, checkpoint, device, threshold)
        if args.annotated:
            args.annotated.parent.mkdir(parents=True, exist_ok=True)
            draw_birds(image, results['birds']).save(args.annotated)
    else:
        if args.bbox is not None:
            x, y, width, height = args.bbox
            if (not all(map(math.isfinite, args.bbox)) or width <= 0 or height <= 0
                    or x >= image.width or y >= image.height or x + width <= 0 or y + height <= 0):
                parser.error('--bbox must have finite coordinates, positive dimensions, and overlap the image.')
            image = crop_bird(image, args.bbox, config['margin'])
            if min(image.size) == 0:
                parser.error('--bbox is too small to produce a nonempty pixel crop.')
        results = predict_species([image], checkpoint, device)[0]
    output = json.dumps(results, ensure_ascii=False, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(output, encoding='utf-8')
    print(output)


if __name__ == '__main__':
    main()
