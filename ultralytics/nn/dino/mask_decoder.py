# Ultralytics AGPL-3.0
"""MaskDINO-specific query initialization, mask prediction and instance ranking."""

from __future__ import annotations

import torch

from .decoder import DINOQueryDecoder
from .pyramid import mlp
from .queries import masks_to_anchors


class MaskDINOQueryDecoder(DINOQueryDecoder):
    """Decode selected encoder content with a separate, YAML-defined pixel embedding."""

    task = "segment"
    mask_format = "maskdino_logits"
    mask_downsample_ratio = 4

    def __init__(
        self,
        nc,
        ch,
        num_queries,
        num_levels,
        decoder_layers,
        num_denoising=100,
        heads=8,
        ffn=2048,
        points=4,
        mask_points=12544,
        mask_init=True,
    ):
        super().__init__(nc, ch, num_queries, num_levels, decoder_layers, num_denoising, heads, ffn, points)
        if mask_points < 1:
            raise ValueError("MaskDINO needs a positive mask point count.")
        self.mask_points = int(mask_points)
        self.mask_init = bool(mask_init)
        self.mask_head = mlp(self.hidden_dim, self.hidden_dim, ch[1])

    def _masks(self, tokens, pixels):
        return torch.bmm(self.mask_head(tokens), pixels.flatten(2)).reshape(*tokens.shape[:2], *pixels.shape[-2:])

    def _initial_queries(self, selected, enc, pixels):
        """Use encoder content and optionally refine the initial anchors using foreground masks."""
        refs = enc["pred_boxes"].detach()
        enc["pred_masks"] = self._masks(selected, pixels)
        if self.mask_init:
            refs = masks_to_anchors(enc["pred_masks"], refs)
        return selected.detach(), refs

    def _prediction(self, tokens, boxes, pixels):
        result = super()._prediction(tokens, boxes, pixels)
        result["pred_masks"] = self._masks(tokens, pixels)
        return result

    def _inference(self, raw):
        detections, query = self._format_detections(raw)
        logits = raw["pred_masks"]
        masks = logits.gather(1, query[..., None, None].expand(-1, -1, *logits.shape[-2:]))
        return (detections, masks) if self.export else (detections, masks, raw)

    def _format_detections(self, raw):
        """Re-score each selected class by foreground mask confidence and keep query IDs aligned."""
        det, ids = super()._format_detections(raw)
        masks = raw["pred_masks"]
        foreground = masks > 0
        total = (foreground * masks.sigmoid()).sum((-2, -1), dtype=torch.float32)
        quality = total / foreground.sum((-2, -1)).clamp_min(1)
        scores = det[..., 4].float() * quality.gather(1, ids)
        order = scores.argsort(1, descending=True)
        refined = torch.cat((det[..., :4], scores[..., None].to(det.dtype), det[..., 5:]), -1)
        return refined.gather(1, order[..., None].expand(-1, -1, 6)), ids.gather(1, order)
