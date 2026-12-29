# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license
"""Shared RT-DETR detection and instance-mask post-processing."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F

from ultralytics.nn.rtdetrv4 import RTDETRv4TaskHead
from ultralytics.utils.nms import TorchNMS


def detection_columns(preds, *, legacy=False):
    """Normalize dense RTDETRDecoder class scores and preselected RT-DETRv4 detections.

    A two-class legacy decoder and a v4 decoder both have six columns. Use the head
    type to disambiguate them when the underlying PyTorch model is available.
    """
    if preds.shape[-1] == 6 and not legacy:
        return preds.split((4, 1, 1), dim=-1)
    scores, labels = preds[..., 4:].max(dim=-1, keepdim=True)
    return preds[..., :4], scores, labels.to(scores.dtype)


def _find_rtdetrv4_head(model: torch.nn.Module) -> RTDETRv4TaskHead | None:
    """Resolve the task head through AutoBackend, student/EMA, compiled, or parallel wrappers."""
    visited: set[int] = set()

    def find(candidate: Any) -> RTDETRv4TaskHead | None:
        if candidate is None or id(candidate) in visited:
            return None
        visited.add(id(candidate))
        if isinstance(candidate, RTDETRv4TaskHead):
            return candidate
        if isinstance(candidate, torch.nn.Sequential) and len(candidate) and isinstance(candidate[-1], RTDETRv4TaskHead):
            return candidate[-1]

        # AutoBackend.backend is a plain backend object rather than a registered nn.Module, so modules() alone cannot
        # reach backend.model. Prefer the student model when a distillation wrapper exposes both student and teacher.
        backend = getattr(candidate, "backend", None)
        nested_candidates = (
            getattr(candidate, "student_model", None),
            getattr(backend, "model", None),
            getattr(candidate, "ema", None),
            getattr(candidate, "model", None),
            getattr(candidate, "module", None),
            getattr(candidate, "_orig_mod", None),
        )
        for nested in nested_candidates:
            head = find(nested)
            if head is not None:
                return head

        if isinstance(candidate, torch.nn.Module):
            return next(
                (module for module in reversed(tuple(candidate.modules())) if isinstance(module, RTDETRv4TaskHead)),
                None,
            )
        return None

    return find(model)


def instance_keep_indices(
    boxes: torch.Tensor,
    scores: torch.Tensor,
    labels: torch.Tensor,
    conf_threshold: float,
    iou_threshold: float | None,
    max_det: int,
    classes: list[int] | tuple[int, ...] | torch.Tensor | None = None,
) -> torch.Tensor:
    """Filter by confidence and class, optionally applying D-FINE-seg's class-agnostic NMS."""
    keep = scores > conf_threshold
    if classes is not None:
        allowed = torch.as_tensor(classes, device=labels.device, dtype=labels.dtype).flatten()
        keep &= (labels[:, None] == allowed[None]).any(1)
    keep = keep.nonzero(as_tuple=False).flatten()
    if iou_threshold is None or keep.numel() == 0:
        return keep[: int(max_det)]

    # The reference D-FINE-seg inference path uses torchvision.ops.nms without class offsets, i.e. class-agnostic NMS.
    selected = TorchNMS.nms(boxes[keep].float(), scores[keep].float(), float(iou_threshold))
    return keep[selected[: int(max_det)]]


def resize_mask_values(values: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
    """Resize scores in their native representation, either logits or probabilities."""
    if values.shape[-2:] == tuple(size):
        return values
    if not values.is_cuda and values.dtype in {torch.float16, torch.bfloat16}:
        values = values.float()
    return F.interpolate(values[:, None], size=size, mode="bilinear", align_corners=False)[:, 0]


def cleanup_instance_masks(masks: torch.Tensor, boxes: torch.Tensor) -> torch.Tensor:
    """Zero each binary/probability mask outside its own xyxy box."""
    if masks.ndim != 3:
        raise ValueError(f"Expected masks with shape [N,H,W], received {tuple(masks.shape)}.")
    if masks.shape[0] != boxes.shape[0]:
        raise ValueError(f"Mask/box count mismatch: {masks.shape[0]} masks and {boxes.shape[0]} boxes.")
    if masks.shape[0] == 0:
        return masks

    height, width = masks.shape[-2:]
    x = torch.arange(width, device=masks.device)[None, None]
    y = torch.arange(height, device=masks.device)[None, :, None]
    x1, y1, x2, y2 = boxes.to(device=masks.device).unbind(-1)
    inside_x = (x >= x1[:, None, None]) & (x < x2[:, None, None])
    inside_y = (y >= y1[:, None, None]) & (y < y2[:, None, None])
    inside = inside_x & inside_y
    return masks & inside if masks.dtype == torch.bool else masks * inside.to(masks.dtype)
