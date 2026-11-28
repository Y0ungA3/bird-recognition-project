"""Locate individual birds in a photograph and draw their species predictions."""
import math
import sys
from contextlib import redirect_stdout

import torch
from PIL import ImageDraw, ImageFont
from torchvision.models.detection import FasterRCNN_ResNet50_FPN_V2_Weights, fasterrcnn_resnet50_fpn_v2


DEFAULT_THRESHOLD = 0.5
WEIGHTS = FasterRCNN_ResNet50_FPN_V2_Weights.COCO_V1


def whole_bird_indices(boxes, scores):
    """Suppress nested part detections while keeping separate birds inside a broad proposal."""
    if len(boxes) < 2:
        return list(range(len(boxes)))
    areas = (boxes[:, 2:] - boxes[:, :2]).prod(dim=1)
    left_top = torch.maximum(boxes[:, None, :2], boxes[None, :, :2])
    right_bottom = torch.minimum(boxes[:, None, 2:], boxes[None, :, 2:])
    overlap = (right_bottom - left_top).clamp_min(0).prod(dim=2)
    # A row is a possible whole bird and a column is a possible head/body fragment.
    ratio = areas[None, :] / areas[:, None].clamp_min(1)
    nested = (overlap >= 0.90 * areas[None, :]) & (ratio >= 0.15) & (ratio < 1)
    apart = overlap <= 0.10 * torch.minimum(areas[:, None], areas[None, :])
    kept = []
    for i in areas.argsort(descending=True).tolist():
        children = (nested[i] & (scores >= scores[i] - 0.10)).nonzero().flatten()
        if len(children) >= 2 and apart[children][:, children].any():
            continue
        if any(nested[j, i] and scores[j] >= scores[i] - 0.10 for j in kept):
            continue
        kept.append(i)
    return kept


@torch.inference_mode()
def detect_birds(image, device, threshold):
    # Torch Hub can write its first-download message to stdout, which is reserved for JSON.
    with redirect_stdout(sys.stderr):
        detector = fasterrcnn_resnet50_fpn_v2(weights=WEIGHTS, progress=False, box_score_thresh=threshold)
    detector.to(device).eval()
    prediction = detector([WEIGHTS.transforms()(image).to(device)])[0]
    is_bird = prediction['labels'] == WEIGHTS.meta['categories'].index('bird')
    boxes = prediction['boxes'][is_bird].cpu()
    scores = prediction['scores'][is_bird].cpu()

    birds = []
    for index in whole_bird_indices(boxes, scores):
        left, top, right, bottom = boxes[index].tolist()
        x = max(0, math.floor(left))
        y = max(0, math.floor(top))
        width = min(image.width, math.ceil(right)) - x
        height = min(image.height, math.ceil(bottom)) - y
        if width > 0 and height > 0:
            birds.append({'bbox': [x, y, width, height], 'detection_score': scores[index].item()})
    return sorted(birds, key=lambda bird: (bird['bbox'][0], bird['bbox'][1]))


def draw_birds(image, birds):
    canvas = image.copy()
    draw = ImageDraw.Draw(canvas)
    short_edge = min(canvas.size)
    stroke = max(2, round(short_edge / 200))
    font = ImageFont.load_default(size=max(12, min(44, round(short_edge / 26))))
    padding = max(2, stroke)
    for bird in birds:
        x, y, width, height = bird['bbox']
        draw.rectangle((x, y, x + width - 1, y + height - 1), outline='#ffce4a', width=stroke)
        species = bird['top5'][0]['class'].split('.', 1)[-1].replace('_', ' ')
        label = f"#{bird['id']} {species}"
        if draw.textlength(label, font=font) + 2 * padding > canvas.width:
            label = f"#{bird['id']}"
        left, top, right, bottom = draw.textbbox((0, 0), label, font=font)
        label_w = right - left + 2 * padding
        label_h = bottom - top + 2 * padding
        label_x = max(0, min(x, canvas.width - label_w))
        label_y = y - label_h if y >= label_h else max(0, min(y, canvas.height - label_h))
        draw.rectangle((label_x, label_y, label_x + label_w - 1, label_y + label_h - 1), fill='#182128')
        draw.text((label_x + padding - left, label_y + padding - top), label, font=font, fill='white')
    return canvas
