"""Frozen DINOv2 features used by training and single-image inference."""
import hashlib
import math
import sys
from contextlib import redirect_stdout
from pathlib import Path

import torch
from torch.nn import functional as F

ARCH = 'dinov2_vitb14'
LARGE_ARCH = 'dinov2_vitl14'
LARGE_SHA256 = 'd5383ea8f4877b2472eb973e0fd72d557c7da5d3611bd527ceeb1d7162cbf428'
REVISION = '7764ea0f912e53c92e82eb78a2a1631e92725fc8'
WEIGHTS_SHA256 = '0b8b82f85de91b424aded121c7e1dcc2b7bc6d0adeea651bf73a13307fad8c73'
IMAGE_SIZE = 392
# The first block is the final class token. The larger head also sees the
# preceding three class tokens and the spatial mean of the final patch tokens.
WIDTHS = {'cls': 768, 'multilayer': 5 * 768}


def load_encoder(device, architecture=ARCH):
    expected_hash = {ARCH: WEIGHTS_SHA256, LARGE_ARCH: LARGE_SHA256}[architecture]
    hub = Path(torch.hub.get_dir())
    local = hub / f'facebookresearch_dinov2_{REVISION}'
    with redirect_stdout(sys.stderr):
        if local.is_dir():
            encoder = torch.hub.load(str(local), architecture, source='local', pretrained=False)
        else:
            encoder = torch.hub.load(f'facebookresearch/dinov2:{REVISION}', architecture,
                                     pretrained=False, trust_repo=True)
    weights = hub / 'checkpoints' / f'{architecture}_pretrain.pth'
    if not weights.is_file():
        weights.parent.mkdir(parents=True, exist_ok=True)
        url = f'https://dl.fbaipublicfiles.com/dinov2/{architecture}/{weights.name}'
        torch.hub.download_url_to_file(url, str(weights), hash_prefix=expected_hash)
    with weights.open('rb') as file:
        if hashlib.file_digest(file, 'sha256').hexdigest() != expected_hash:
            raise ValueError(f'Unexpected DINOv2 weight checksum in {weights}')
    encoder.load_state_dict(torch.load(weights, map_location='cpu', weights_only=True))
    return encoder.requires_grad_(False).to(device).eval()


@torch.inference_mode()
def image_features(encoder, images):
    with torch.autocast('cuda', enabled=images.is_cuda):
        layers = encoder.get_intermediate_layers(images, n=4, return_class_token=True)
    return global_features(layers)


def global_features(layers):
    tokens = [cls.float() for _, cls in reversed(layers)]
    tokens.append(layers[-1][0].float().mean(dim=1))
    vectors = [F.normalize(token, dim=1) * math.sqrt(token.shape[1]) for token in tokens]
    return torch.cat(vectors, dim=1).half()


def classify_features(checkpoint, features):
    config = checkpoint['config']
    if (config['architecture'], config['revision'], config['weights_sha256']) != (ARCH, REVISION, WEIGHTS_SHA256):
        raise ValueError('The checkpoint expects a different DINOv2 encoder.')
    width = WIDTHS[config['features']]
    head = checkpoint['model']
    return F.linear(features[:, :width].float(), head['weight'].to(features.device),
                    head['bias'].to(features.device))
