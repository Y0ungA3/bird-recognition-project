"""Two box-free full-photo views and classifiers for DINOv2 ViT-L/14."""
import math

import torch
from torch import nn
from torch.nn import functional as F

from bird_features import LARGE_ARCH, LARGE_SHA256, REVISION, global_features, load_encoder
from train import image_transform

IMAGE_SIZE = 518
HIGH_SIZE = 672
WIDTH = 1024
GRID = 8
GLOBAL_WIDTH = 5 * WIDTH
VIEW_NAMES = ('letterbox', 'full_resize_flip')
MIRROR = 'letterbox_flip'
HEAD_NAMES = ('global', 'attention')


def load_full_encoder(device):
    encoder = load_encoder(device, LARGE_ARCH)
    return encoder.half() if torch.device(device).type == 'cuda' else encoder


class FullFrameViews:
    def __init__(self, views=VIEW_NAMES, image_size=IMAGE_SIZE):
        self.views = tuple(views)
        if not self.views or len(set(self.views)) != len(self.views) or not set(self.views) <= {*VIEW_NAMES, MIRROR}:
            raise ValueError(f'Unsupported full-photo views: {views}')
        self.letterbox = image_transform(resize_mode='letterbox', image_size=image_size)
        self.square = image_transform(resize_mode='full_resize', image_size=image_size)

    def __call__(self, image):
        letterbox = self.letterbox(image) if 'letterbox' in self.views or MIRROR in self.views else None
        views = []
        for name in self.views:
            if name == 'letterbox':
                views.append(letterbox)
            elif name == MIRROR:
                views.append(letterbox.flip(-1))
            else:
                views.append(self.square(image).flip(-1))
        return torch.stack(views)


@torch.inference_mode()
def extract_features(encoder, images):
    with torch.autocast('cuda', enabled=images.is_cuda):
        layers = encoder.get_intermediate_layers(images, n=4, return_class_token=True)
    patches = layers[-1][0]
    side = math.isqrt(patches.shape[1])
    patches = patches.transpose(1, 2).reshape(len(images), WIDTH, side, side)
    cells = F.adaptive_avg_pool2d(patches.float(), (GRID, GRID)).flatten(2).transpose(1, 2)
    cells = F.normalize(cells, dim=-1) * math.sqrt(WIDTH)
    return global_features(layers), cells.half()


class FullImageHead(nn.Module):
    def __init__(self, kind, classes):
        super().__init__()
        if kind not in HEAD_NAMES:
            raise ValueError(f'Unknown head: {kind}')
        self.global_fc = nn.Linear(GLOBAL_WIDTH, classes)
        self.dropout = nn.Dropout(0.2)
        if kind == 'attention':
            self.attention = nn.Sequential(nn.Linear(WIDTH, 96), nn.Tanh(), nn.Linear(96, 4))
            self.regional_fc = nn.Linear(4 * WIDTH, classes, bias=False)
            nn.init.zeros_(self.regional_fc.weight)
        else:
            self.attention = None

    def forward(self, global_vectors, cells):
        scores = self.global_fc(self.dropout(global_vectors.float()))
        if self.attention is not None:
            cells = cells.float()
            weights = self.attention(cells).softmax(dim=1)
            regions = weights.transpose(1, 2) @ cells
            regions = F.normalize(regions, dim=-1) * math.sqrt(WIDTH)
            scores = scores + self.regional_fc(self.dropout(regions.flatten(1)))
        return scores


def restore_readout(checkpoint, device):
    config = checkpoint['config']
    expected = (LARGE_ARCH, REVISION, LARGE_SHA256, IMAGE_SIZE, GRID, False)
    actual = tuple(config[k] for k in ('architecture', 'revision', 'weights_sha256', 'image_size', 'grid', 'crop'))
    if (actual != expected or config.get('inference_size', IMAGE_SIZE) not in (IMAGE_SIZE, HIGH_SIZE)
            or tuple(config['views']) not in (VIEW_NAMES[:1], VIEW_NAMES, ('letterbox', MIRROR))):
        raise ValueError('The checkpoint uses incompatible full-image features.')
    heads = []
    for kind in config['heads']:
        head = FullImageHead(kind, len(checkpoint['classes']))
        head.load_state_dict(checkpoint['heads'][kind])
        heads.append(head.to(device).eval())
    kernel = None
    if config.get('kernel'):
        kernel = {k: v.to(device) for k, v in checkpoint['kernel'].items()}
    return heads, kernel


def kernel_logits(kernel, vectors):
    similarities = F.normalize(vectors.float(), dim=-1) @ kernel['gallery'].T
    return (similarities + similarities.square()) @ kernel['coefficients']


def blend_logits(scores, kernel_scores):
    center = scores.mean(-1, keepdim=True)
    direction = F.normalize(kernel_scores - kernel_scores.mean(-1, keepdim=True), dim=-1)
    return (scores + center + direction * (scores - center).norm(dim=-1, keepdim=True)) * 0.5


def combined_logits(heads, global_vectors, cells, kernel=None):
    """Average raw class scores over the selected heads and views of each photo."""
    batch, views = global_vectors.shape[:2]
    vectors, cells = global_vectors.flatten(0, 1), cells.flatten(0, 1)
    logits = torch.stack([head(vectors, cells).float() for head in heads]).mean(0)
    scores = logits.reshape(batch, views, -1).mean(1)
    if kernel is not None:
        scores = blend_logits(scores, kernel_logits(kernel, global_vectors).mean(1))
    return scores
