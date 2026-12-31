# Ultralytics AGPL-3.0
"""Normalized anchor geometry and grouped denoising for DINO and MaskDINO."""

from __future__ import annotations

import math

import torch

from ..rtdetrv4.box_ops import box_cxcywh_to_xyxy, box_xyxy_to_cxcywh


def sine_embedding(coords, width, temperature=10000.0):
    """Encode each coordinate with width/2 features, in y,x[,w,h] order."""
    i = torch.arange(width // 4, dtype=torch.float32, device=coords.device)
    scale = (2.0 * math.pi) / (temperature ** (i * (4.0 / width)))
    parts = coords.float().unbind(-1)
    phase = torch.stack((parts[1], parts[0], *parts[2:]), -1).unsqueeze(-1) * scale
    return torch.stack((phase.sin(), phase.cos()), -1).flatten(-3)


def anchor_grid(shapes, device):
    """Return centered, normalized P3-P6 sampling locations and two-stage box priors."""
    anchors = []
    for level, (h, w) in enumerate(shapes):
        y, x = torch.meshgrid(
            torch.arange(h, device=device, dtype=torch.float32),
            torch.arange(w, device=device, dtype=torch.float32),
            indexing="ij",
        )
        centers = torch.stack(((x + 0.5) / w, (y + 0.5) / h), -1).reshape(-1, 2)
        anchors.append(torch.cat((centers, torch.full_like(centers, 0.05 * 2**level)), -1))
    return torch.cat(anchors).unsqueeze(0)


@torch.no_grad()
def masks_to_anchors(logits, fallback):
    """Use inclusive pixel extents so one-pixel instances survive. Empty masks keep the encoder box."""
    foreground = logits > 0
    h, w = foreground.shape[-2:]

    def extents(occupied, size):
        pos = torch.arange(size, device=occupied.device, dtype=torch.float32)
        lo = torch.where(occupied, pos, float(size)).amin(-1) / size
        hi = torch.where(occupied, pos + 1.0, 0.0).amax(-1) / size
        return lo, hi

    x0, x1 = extents(foreground.any(-2), w)
    y0, y1 = extents(foreground.any(-1), h)
    boxes = box_xyxy_to_cxcywh(torch.stack((x0, y0, x1, y1), -1))
    return torch.where((x1 > x0).unsqueeze(-1), boxes, fallback)


def denoising_queries(targets, label_encoder, num_queries, budget, segmentation):
    """Build isolated DN groups and direct supervision indices. DINO adds hard background pairs."""
    counts = [len(t["labels"]) for t in targets]
    largest = max(counts, default=0)
    if not budget or not largest:
        return None
    device = label_encoder.weight.device
    nc = label_encoder.num_embeddings - 1
    groups = max(1, budget // largest)
    group_size = largest if segmentation else 2 * largest
    nd = groups * group_size
    labels = torch.full((len(targets), largest), nc, dtype=torch.long, device=device)
    boxes = torch.full((*labels.shape, 4), 0.5, device=device, dtype=torch.float32)
    indices = []
    offsets = torch.arange(groups, device=device)[:, None] * group_size
    for i, (target, n) in enumerate(zip(targets, counts)):
        labels[i, :n], boxes[i, :n] = target["labels"], target["boxes"]
        gt = torch.arange(n, device=device)
        indices.append(((gt + offsets).flatten(), gt.repeat(groups)))

    repeat = nd // largest
    labels = labels.repeat(1, repeat)
    boxes = boxes.repeat(1, repeat, 1)
    valid = labels != nc
    change = (torch.rand(labels.shape, device=device) < (0.2 if segmentation else 0.25)) & valid
    labels = torch.where(change, torch.randint_like(labels, nc), labels)
    wh = boxes[..., 2:]
    if segmentation:
        # Positive-only label/box perturbations. The clean instance mask is also a DN target.
        delta = torch.cat((wh * 0.5, wh), -1)
        boxes = (boxes + (torch.rand_like(boxes) * 2 - 1) * delta * 0.4).clamp(0, 1)
    else:
        negative = (torch.arange(nd, device=device) % group_size >= largest)[None, :, None]
        magnitude = torch.rand_like(boxes) + negative.float()
        sign = torch.randint_like(boxes, 2) * 2 - 1
        corners = box_cxcywh_to_xyxy(boxes) + sign * magnitude * wh.repeat(1, 1, 2) * 0.5
        a, b = corners.clamp(0, 1).chunk(2, -1)
        boxes = box_xyxy_to_cxcywh(torch.cat((torch.minimum(a, b), torch.maximum(a, b)), -1))

    # Regular queries never see DN. A DN query sees its own group and the regular queries.
    group = torch.arange(nd + num_queries, device=device) // group_size
    block = (group[:, None] != group[None, :]) & (group[None, :] < groups)
    meta = {"indices": indices, "valid": valid, "groups": groups, "size": nd}
    return label_encoder(labels), boxes, block, meta
