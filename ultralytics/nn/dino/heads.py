# Ultralytics AGPL-3.0
"""Compatibility for 8.4.101.19.170+dino.1 YAML and .pt files. New models use pyramid.py and decoder.py."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint

from ..modules.transformer import DeformableTransformerDecoderLayer
from .decoder import DINOQueryDecoder
from .mask_decoder import MaskDINOQueryDecoder
from .pyramid import DINOInputProj as _projection
from .pyramid import EncoderLayer, encoder_inputs, select_proposals
from .pyramid import box_head as _box_head
from .pyramid import classifier as _classifier
from .pyramid import mlp as _mlp
from .queries import anchor_grid


class DINODetectDecoder(DINOQueryDecoder):
    """DINO with mixed query selection, contrastive DN and look forward twice."""

    task = "detect"

    def __init__(
        self,
        nc,
        ch,
        num_queries=900,
        num_denoising=100,
        hidden_dim=256,
        encoder_layers=6,
        decoder_layers=6,
        heads=8,
        ffn=2048,
        points=4,
        checkpoint_encoder=True,
        mask_points=12544,
        mask_init=True,
    ):
        nn.Module.__init__(self)
        self.segment = self.task == "segment"
        if len(ch) != 3 + int(self.segment):
            raise ValueError("DINO requires P3/P4/P5. MaskDINO requires P2/P3/P4/P5.")
        if min(nc, num_queries, hidden_dim, encoder_layers, decoder_layers, heads, ffn, points, mask_points) < 1:
            raise ValueError("DINO dimensions, layer counts and sampling counts must be positive.")
        if num_denoising < 0 or hidden_dim % heads or hidden_dim % 4:
            raise ValueError("Use nonnegative DN count and hidden_dim divisible by both heads and 4.")
        d = self.hidden_dim = int(hidden_dim)
        self.nc, self.num_queries = int(nc), int(num_queries)
        self.num_denoising = int(num_denoising)
        self.max_det = min(self.num_queries, 300)
        self.checkpoint_encoder = bool(checkpoint_encoder)
        self.mask_points = int(mask_points)
        self.mask_init = bool(mask_init)
        self.input_proj = nn.ModuleList(_projection(c, d) for c in ch[-3:])
        self.input_proj.append(_projection(ch[-1], d, 3, 2))
        self.level_embed = nn.Parameter(torch.randn(4, d))
        self.encoder = nn.ModuleList(EncoderLayer(d, heads, ffn, points) for _ in range(encoder_layers))
        self.enc_output = nn.Sequential(nn.Linear(d, d), nn.LayerNorm(d))
        self.enc_class = _classifier(d, self.nc)
        self.enc_box = _box_head(d)
        self.label_encoder = nn.Embedding(self.nc + 1, d, padding_idx=self.nc)
        self.query_position = _mlp(2 * d, d, d, 2)
        self.decoder = nn.ModuleList(
            DeformableTransformerDecoderLayer(d, heads, ffn, n_levels=4, n_points=points) for _ in range(decoder_layers)
        )
        self.output_norm = nn.LayerNorm(d)
        self.class_head = _classifier(d, self.nc)
        self.box_head = _box_head(d)
        if self.segment:
            self.lateral = _projection(ch[0], d)
            self.pixel_head = nn.Sequential(_projection(d, d, 3), nn.ReLU(), nn.Conv2d(d, d, 1))
            self.mask_head = _mlp(d, d, d)
        else:
            self.content = nn.Embedding(self.num_queries, d)

    def forward_features(self, features):
        """Preserve the original parameter layout and execute the common decoder."""
        levels = [proj(x) for proj, x in zip(self.input_proj, features[-3:])]
        levels.append(self.input_proj[-1](features[-1]))
        memory, positions, centers, shapes = encoder_inputs(levels, self.level_embed, 20.0)
        for layer in self.encoder:
            if self.checkpoint_encoder and self.training and torch.is_grad_enabled():
                memory = checkpoint(layer, memory, positions, centers, shapes, use_reentrant=False)
            else:
                memory = layer(memory, positions, centers, shapes)
        inputs = [select_proposals(self, memory, shapes, anchor_grid(shapes, memory.device))]
        if self.segment:
            h, w = shapes[0]
            fine = memory[:, : h * w].transpose(1, 2).reshape(memory.shape[0], self.hidden_dim, h, w)
            lateral = self.lateral(features[0])
            fused = lateral + F.interpolate(fine, size=lateral.shape[-2:], mode="bilinear", align_corners=False)
            inputs.append(self.pixel_head(fused))
        return inputs


class MaskDINOSegmentDecoder(DINODetectDecoder, MaskDINOQueryDecoder):
    """Mask-enhanced query initialization, a stride-4 pixel decoder and per-query mask logits."""

    task = "segment"
    mask_format = "maskdino_logits"
    mask_downsample_ratio = 4

    def __init__(
        self,
        nc,
        ch,
        num_queries=300,
        num_denoising=100,
        hidden_dim=256,
        encoder_layers=6,
        decoder_layers=9,
        heads=8,
        ffn=2048,
        points=4,
        checkpoint_encoder=True,
        mask_points=12544,
        mask_init=True,
    ):
        super().__init__(
            nc,
            ch,
            num_queries,
            num_denoising,
            hidden_dim,
            encoder_layers,
            decoder_layers,
            heads,
            ffn,
            points,
            checkpoint_encoder,
            mask_points,
            mask_init,
        )
