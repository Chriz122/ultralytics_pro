"""Object-aligned boundary and angular regression from RiO-DETRv2 (AGPL-3.0)."""

import math

import torch

from .dfine_utils import translate_gt


def decode_angle_residual(logits, circular, max_delta):
    """Use the circular mean at layer zero and a bounded linear expectation thereafter."""
    probabilities = logits.float().softmax(dim=-1)
    count = logits.shape[-1]
    if not circular:
        grid = torch.linspace(-max_delta, max_delta, count, device=logits.device)
        return (probabilities * grid).sum(dim=-1, keepdim=True)
    phase = torch.arange(count, device=logits.device, dtype=torch.float32) * (2 * math.pi / count)
    sine = (probabilities * phase.sin()).sum(dim=-1, keepdim=True)
    cosine = (probabilities * phase.cos()).sum(dim=-1, keepdim=True)
    # Uniform distributions have no defined direction and atan2(0, 0) has no finite derivative.
    defined = sine.square() + cosine.square() > 1e-12
    sine = torch.where(defined, sine, 0.0)
    cosine = torch.where(defined, cosine, 1.0)
    return torch.atan2(sine, cosine) / (2 * math.pi)


def angle_targets(reference, target, bins, circular, max_delta):
    """Interpolate between angle bins, wrapping the endpoints on the circular grid."""
    delta = (target.flatten() - reference.flatten() + 0.5).remainder(1.0) - 0.5
    if circular:
        position = delta.remainder(1.0) * bins
        lower = position.floor().long()
        return lower % bins, (lower + 1) % bins, position - lower
    position = (delta.clamp(-max_delta, max_delta) + max_delta) * ((bins - 1) / (2 * max_delta))
    position = position.clamp(0, bins - 1)
    lower = position.floor().long()
    return lower, (lower + 1).clamp(max=bins - 1), position - lower


def _rotate(points, angle):
    x, y = points.unbind(-1)
    cosine, sine = angle.cos(), angle.sin()
    return torch.stack((x * cosine - y * sine, x * sine + y * cosine), dim=-1)


def distance_to_obb(reference, distance, angle, scale):
    """Decode four local-frame distances around the initial center and size."""
    near, far = (0.5 + distance / scale.abs()).split(2, dim=-1)
    ref_size = reference[..., 2:4]
    near, far = near * ref_size, far * ref_size
    center = reference[..., :2] + _rotate((far - near) * 0.5, angle[..., 0] * math.pi)
    size = (near + far).clamp_min(1e-6)
    return torch.cat((center, size, angle), dim=-1)


def boundary_targets(reference, target, reg_max, scale, up):
    """Encode GT edges in the GT's rotated frame using the shared D-FINE bin interpolation."""
    local_delta = _rotate(target[..., :2] - reference[..., :2], -target[..., 4] * math.pi)
    half_size = target[..., 2:4] * 0.5
    ref_size = reference[..., 2:4].clamp_min(1e-6)
    sides = torch.cat(((half_size - local_delta) / ref_size, (half_size + local_delta) / ref_size), dim=-1)
    lower, right, left = translate_gt((sides - 0.5) * scale.abs(), reg_max, scale, up)
    return lower.clamp(0, reg_max - 1).long(), right, left


def canonicalize_targets(boxes, image_shape):
    """Convert normalized Ultralytics xywhr to RiO-DETRv2 long-edge xywh and angle/pi."""
    if boxes.ndim != 2 or boxes.shape[-1] != 5:
        raise ValueError(f"RiO-DETRv2 needs oriented xywhr labels, got {tuple(boxes.shape)}.")
    boxes = boxes.float()
    if not torch.isfinite(boxes).all() or (boxes[..., 2:4] < 0).any():
        raise ValueError("RiO-DETRv2 targets must be finite with nonnegative width and height.")
    height, width = image_shape
    scale = boxes.new_tensor((width, height))
    size = boxes[..., 2:4] * scale
    swap = size[..., 0:1] < size[..., 1:2]
    size = torch.where(swap, size.flip(-1), size) / scale
    angle = (boxes[..., 4:5] / math.pi + 0.5 * swap).remainder(1.0)
    return torch.cat((boxes[..., :2], size, angle), dim=-1)
