"""
# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved
https://github.com/facebookresearch/detr/blob/main/util/box_ops.py
"""

from functools import lru_cache

import torch
from torch import Tensor


def box_cxcywh_to_xyxy(x):
    x_c, y_c, w, h = x.unbind(-1)
    b = [
        (x_c - 0.5 * w.clamp(min=0.0)),
        (y_c - 0.5 * h.clamp(min=0.0)),
        (x_c + 0.5 * w.clamp(min=0.0)),
        (y_c + 0.5 * h.clamp(min=0.0)),
    ]
    return torch.stack(b, dim=-1)


def box_xyxy_to_cxcywh(x: Tensor) -> Tensor:
    x0, y0, x1, y1 = x.unbind(-1)
    b = [(x0 + x1) / 2, (y0 + y1) / 2, (x1 - x0), (y1 - y0)]
    return torch.stack(b, dim=-1)


def _overlaps(a: Tensor, b: Tensor, generalized: bool):
    """IoU and union for broadcastable sets of xyxy boxes. Use FP32 or higher and handle zero area."""
    if a.dtype in (torch.float16, torch.bfloat16):
        a = a.float()
    if b.dtype in (torch.float16, torch.bfloat16):
        b = b.float()
    area_a = (a[..., 2] - a[..., 0]) * (a[..., 3] - a[..., 1])
    area_b = (b[..., 2] - b[..., 0]) * (b[..., 3] - b[..., 1])
    wh = (torch.minimum(a[..., 2:], b[..., 2:]) - torch.maximum(a[..., :2], b[..., :2])).clamp_min(0)
    inter = wh[..., 0] * wh[..., 1]
    union = area_a + area_b - inter
    iou = inter / union.clamp_min(1e-12)
    if generalized:
        enclosing = torch.maximum(a[..., 2:], b[..., 2:]) - torch.minimum(a[..., :2], b[..., :2])
        area = enclosing[..., 0] * enclosing[..., 1]
        iou = iou - (area - union) / area.clamp_min(1e-12)
    return iou, union


def box_iou(boxes1: Tensor, boxes2: Tensor):
    """Pairwise IoU and union for the matcher and other callers."""
    return _overlaps(boxes1[:, None], boxes2, False)


def generalized_box_iou(boxes1: Tensor, boxes2: Tensor):
    """Pairwise generalized IoU for ordered xyxy boxes."""
    assert (boxes1[:, 2:] >= boxes1[:, :2]).all()
    assert (boxes2[:, 2:] >= boxes2[:, :2]).all()
    return _overlaps(boxes1[:, None], boxes2, True)[0]


def _matched_inputs(pred: Tensor, target: Tensor):
    # A query chosen on another decoder layer or by denoising can bypass this layer's matcher mask.
    # Exclude it BEFORE any arithmetic. Keeping every row preserves the indices used by FGL and DDF.
    pred, target = pred.float(), target.float()
    valid = torch.isfinite(pred).all(-1)
    return torch.where(valid[:, None], pred, 0.0), target, valid


def matched_box_iou(pred: Tensor, target: Tensor, generalized: bool = False):
    """Aligned IoU weights for classification and distribution losses, zero for invalid predictions."""
    pred, target, valid = _matched_inputs(pred, target)
    iou, _ = _overlaps(box_cxcywh_to_xyxy(pred), box_cxcywh_to_xyxy(target), generalized)
    return torch.where(valid, iou, 0.0)


@lru_cache(maxsize=1)
def _warn_nonfinite_boxes():
    """Log once per process even when other experimental modules suppress Python warnings."""
    from ultralytics.utils import LOGGER

    LOGGER.warning(
        "RT-DETRv4 ignored non-finite matched box predictions. Check warmup_bias_lr, lr0, AMP and checkpoint."
    )


def matched_box_losses(pred: Tensor, target: Tensor, num_boxes, boxes_weight=None):
    """FP32 L1 and GIoU for matched cxcywh rows, retaining the original distributed normalizer."""
    pred, target, valid = _matched_inputs(pred, target)
    if not torch.isfinite(target).all():
        raise ValueError("Matched target boxes contain NaN or Inf. Check the dataset annotations.")
    if not valid.all():
        _warn_nonfinite_boxes()
    # Retain signed widths and heights for L1. Only the IoU conversion clamps negative sizes.
    l1 = (pred - target).abs().sum(-1)
    giou, _ = _overlaps(box_cxcywh_to_xyxy(pred), box_cxcywh_to_xyxy(target), True)
    loss_giou = 1 - giou
    if boxes_weight is not None:
        loss_giou = loss_giou * torch.where(valid, boxes_weight.float(), 0.0)
    return {
        "loss_bbox": torch.where(valid, l1, 0.0).sum() / num_boxes,
        "loss_giou": torch.where(valid, loss_giou, 0.0).sum() / num_boxes,
    }


def masks_to_boxes(masks):
    """Compute the bounding boxes around the provided masks

    The masks should be in format [N, H, W] where N is the number of masks, (H, W) are the spatial dimensions.

    Returns a [N, 4] tensors, with the boxes in xyxy format
    """
    if masks.numel() == 0:
        return torch.zeros((0, 4), device=masks.device)

    h, w = masks.shape[-2:]

    y = torch.arange(0, h, dtype=torch.float)
    x = torch.arange(0, w, dtype=torch.float)
    y, x = torch.meshgrid(y, x)

    x_mask = masks * x.unsqueeze(0)
    x_max = x_mask.flatten(1).max(-1)[0]
    x_min = x_mask.masked_fill(~(masks.bool()), 1e8).flatten(1).min(-1)[0]

    y_mask = masks * y.unsqueeze(0)
    y_max = y_mask.flatten(1).max(-1)[0]
    y_min = y_mask.masked_fill(~(masks.bool()), 1e8).flatten(1).min(-1)[0]

    return torch.stack([x_min, y_min, x_max, y_max], 1)
