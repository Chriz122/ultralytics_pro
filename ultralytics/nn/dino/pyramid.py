# Ultralytics AGPL-3.0
"""YAML building blocks for DINO and MaskDINO. All pyramid inputs and outputs are BCHW."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint

from ..modules.transformer import MSDeformAttn
from ..rtdetrv4.ops import inverse_sigmoid
from .queries import anchor_grid, sine_embedding


def mlp(in_dim, width, out_dim, depth=3):
    layers = []
    for i in range(depth - 1):
        layers.extend([nn.Linear(in_dim if i == 0 else width, width), nn.ReLU()])
    return nn.Sequential(*layers, nn.Linear(width, out_dim))


def box_head(width):
    head = mlp(width, width, 4)
    nn.init.zeros_(head[-1].weight)
    nn.init.zeros_(head[-1].bias)
    return head


def classifier(width, nc):
    layer = nn.Linear(width, nc)
    nn.init.constant_(layer.bias, -math.log(99.0))
    return layer


def common_width(channels):
    if not channels or len(set(channels)) != 1 or channels[0] % 4:
        raise ValueError(
            f"DINO needs equal feature widths divisible by 4, received {channels}. Check the projection layers."
        )
    return channels[0]


class DINOInputProj(nn.Sequential):
    """One independently replaceable convolution and GroupNorm. A stride of two builds the next level."""

    def __init__(self, c1, c2, kernel=1, stride=1):
        if c2 < 2 or kernel % 2 != 1 or stride < 1:
            raise ValueError("DINOInputProj expects at least two channels, an odd kernel and positive stride.")
        super().__init__(
            nn.Conv2d(c1, c2, kernel, stride, kernel // 2, bias=False),
            nn.GroupNorm(math.gcd(32, c2 // 2), c2),
        )


def pack_pyramid(features):
    shapes = [(x.shape[-2], x.shape[-1]) for x in features]
    memory = torch.cat([x.flatten(2).transpose(1, 2) for x in features], dim=1)
    anchors = anchor_grid(shapes, memory.device)
    return memory, shapes, anchors


def encoder_inputs(features, level_embed, temperature):
    memory, shapes, anchors = pack_pyramid(features)
    centers = anchors[..., :2].unsqueeze(2).to(memory.dtype)
    positions = sine_embedding(anchors[..., :2], memory.shape[-1], temperature=temperature)
    level_ids = torch.cat([memory.new_full((h * w,), i, dtype=torch.long) for i, (h, w) in enumerate(shapes)])
    positions = (positions + level_embed[level_ids]).to(memory.dtype)
    return memory, positions, centers, shapes


class DINOEncoderInput(nn.Module):
    """Turn the projected pyramid into tokens once, with shared position and level embeddings."""

    def __init__(self, ch, temperature=20.0):
        super().__init__()
        self.num_levels = len(ch)
        self.level_embed = nn.Parameter(torch.randn(self.num_levels, common_width(ch)))
        self.temperature = float(temperature)
        if self.temperature <= 0:
            raise ValueError("DINOEncoderInput temperature must be positive.")

    def forward(self, features):
        return encoder_inputs(features, self.level_embed, self.temperature)


class EncoderLayer(nn.Module):
    """Single deformable encoder layer, also used by the legacy checkpoint loader."""

    def __init__(self, width, heads, ffn, points, num_levels=4):
        super().__init__()
        if min(heads, ffn, points, num_levels) <= 0 or width % heads:
            raise ValueError("Invalid DINO encoder dimensions. Width must be divisible by heads.")
        self.num_levels = num_levels
        self.attention = MSDeformAttn(width, num_levels, heads, points)
        self.norm1 = nn.LayerNorm(width)
        self.norm2 = nn.LayerNorm(width)
        self.ffn = mlp(width, ffn, width, 2)

    def forward(self, memory, pos, centers, shapes):
        x = self.norm1(memory + self.attention(memory + pos, centers, memory, shapes))
        return self.norm2(x + self.ffn(x))


class DINOEncoderLayer(EncoderLayer):
    """One repeatable YAML block. Subsequent blocks can have different head/FFN/point settings."""

    def __init__(self, width, num_levels, heads=8, ffn=2048, points=4, checkpoint_encoder=True):
        super().__init__(width, heads, ffn, points, num_levels)
        self.checkpoint_encoder = bool(checkpoint_encoder)

    def forward(self, state):
        memory, pos, centers, shapes = state
        if self.checkpoint_encoder and self.training and torch.is_grad_enabled():
            memory = checkpoint(super().forward, *state, use_reentrant=False)
        else:
            memory = super().forward(*state)
        return memory, pos, centers, shapes


class DINOEncoderOutput(nn.Module):
    """Restore independent BCHW maps so ordinary Index, Conv, AIFI or custom necks can process them."""

    def forward(self, state):
        memory, _, _, shapes = state
        tokens = memory.split([h * w for h, w in shapes], dim=1)
        return [x.transpose(1, 2).reshape(x.shape[0], x.shape[-1], h, w) for x, (h, w) in zip(tokens, shapes)]


class DINOResizeAdd(nn.Module):
    """Fuse [lateral, coarse] by resizing the second input to the first input's actual spatial size."""

    def __init__(self, mode="bilinear"):
        super().__init__()
        if mode not in {"nearest", "bilinear", "bicubic"}:
            raise ValueError("DINOResizeAdd expects nearest, bilinear or bicubic.")
        self.mode = mode

    def forward(self, inputs):
        lateral, coarse = inputs
        align = None if self.mode == "nearest" else False
        return lateral + F.interpolate(coarse, size=lateral.shape[-2:], mode=self.mode, align_corners=align)


class MaskDINOProjection(nn.Conv2d):
    """Final linear projection to a configurable pixel-embedding dimension."""

    def __init__(self, c1, c2, kernel=1):
        if kernel < 1 or kernel % 2 != 1 or c2 < 1:
            raise ValueError("MaskDINOProjection expects an odd kernel and a positive output width.")
        super().__init__(c1, c2, kernel, padding=kernel // 2)


def select_proposals(module, memory, shapes, anchors):
    proposals = module.enc_output(memory)
    scores = module.enc_class(proposals)
    n = min(module.num_queries, memory.shape[1])
    order = scores.amax(-1).topk(n, dim=1).indices.unsqueeze(-1)
    selected = proposals.gather(1, order.expand(-1, -1, module.hidden_dim))
    prior = anchors.expand(memory.shape[0], -1, -1).gather(1, order.expand(-1, -1, 4))
    boxes = (inverse_sigmoid(prior) + module.enc_box(selected).float()).sigmoid()
    enc = {"pred_logits": scores.gather(1, order.expand(-1, -1, module.nc)), "pred_boxes": boxes}
    return memory, shapes, selected, enc


class DINOQuerySelect(nn.Module):
    """Select encoder proposals from any equal-width pyramid in fine-to-coarse order."""

    def __init__(self, nc, ch, num_queries=900):
        super().__init__()
        if min(nc, num_queries) < 1:
            raise ValueError("DINOQuerySelect needs a positive class and query count.")
        self.hidden_dim = d = common_width(ch)
        self.nc, self.num_queries, self.num_levels = nc, num_queries, len(ch)
        self.enc_output = nn.Sequential(nn.Linear(d, d), nn.LayerNorm(d))
        self.enc_class = classifier(d, nc)
        self.enc_box = box_head(d)

    def forward(self, features):
        return select_proposals(self, *pack_pyramid(features))
