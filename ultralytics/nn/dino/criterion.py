# Ultralytics AGPL-3.0
"""Set prediction losses for DINO and MaskDINO. No custom operators or external trainer."""

from __future__ import annotations

import torch
import torch.distributed as dist
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment
from torch import nn

from ..rtdetrv4.box_ops import box_cxcywh_to_xyxy, generalized_box_iou, matched_box_losses


def _sample(masks, coords):
    """Bilinear sample [N,H,W] at common [1,P,2] or per-mask [N,P,2] normalized xy locations."""
    grid = coords.mul(2).sub(1).expand(len(masks), -1, -1).unsqueeze(2)
    return F.grid_sample(masks[:, None].float(), grid, align_corners=False)[:, 0, :, 0]


@torch.no_grad()
def _mask_cost(pred, gt, npoints):
    """Compute pairwise BCE and Dice costs without allocating a [queries,instances,points] tensor."""
    coords = torch.rand(1, npoints, 2, device=pred.device)
    x, y = _sample(pred, coords), _sample(gt, coords)
    bce = F.softplus(x).mean(-1, keepdim=True) - (x @ y.T) / npoints
    prob = x.sigmoid()
    dice = 1 - (2 * (prob @ y.T) + 1) / (prob.sum(-1, keepdim=True) + y.sum(-1)[None] + 1)
    return 5.0 * (bce + dice)


@torch.no_grad()
def _uncertain_points(masks, npoints):
    """Oversample 3x, retain the 75% most uncertain points and draw the remaining 25% uniformly."""
    candidates = torch.rand(len(masks), npoints * 3, 2, device=masks.device)
    k = int(npoints * 0.75)
    ids = _sample(masks, candidates).abs().topk(k, largest=False, sorted=False).indices
    focused = candidates.gather(1, ids[..., None].expand(-1, -1, 2))
    random = torch.rand(len(masks), npoints - k, 2, device=masks.device)
    return torch.cat((focused, random), 1)


def _mask_losses(pred, targets, indices, count, npoints):
    bce = dice = pred[..., 0, 0].sum(dtype=torch.float32) * 0
    for i, (src, dst) in enumerate(indices):
        if not src.numel():
            continue
        gt = targets[i]["masks"]
        # Limit temporary copies of full-resolution GT when DN repeats a single instance many times.
        for qi, ti in zip(src.split(32), dst.split(32)):
            masks = pred[i, qi]
            coords = _uncertain_points(masks, npoints)
            x, y = _sample(masks, coords), _sample(gt[ti], coords)
            bce = bce + F.binary_cross_entropy_with_logits(x, y, reduction="none").mean(-1).sum()
            p = x.sigmoid()
            dice = dice + (1 - (2 * (p * y).sum(-1) + 1) / (p.sum(-1) + y.sum(-1) + 1)).sum()
    return {"loss_mask_bce": 5 * bce / count, "loss_mask_dice": 5 * dice / count}


class DINOCriterion(nn.Module):
    """Hungarian set matching at each stage and fixed correspondence for denoising queries."""

    def __init__(self, segmentation=False, mask_points=12544):
        super().__init__()
        self.segmentation = segmentation
        self.mask_points = int(mask_points)

    @torch.no_grad()
    def match(self, outputs, targets):
        indices = []
        for i, target in enumerate(targets):
            labels = target["labels"]
            if not len(labels):
                indices.append((labels.new_empty(0), labels.new_empty(0)))
                continue
            boxes = outputs["pred_boxes"][i].float()
            gt = target["boxes"].float()
            logits = outputs["pred_logits"][i].float()[:, labels]
            p = logits.sigmoid()
            positive = 0.25 * (1 - p).square() * F.softplus(-logits)
            negative = 0.75 * p.square() * F.softplus(logits)
            cost = (4 if self.segmentation else 2) * (positive - negative)
            cost += 5 * torch.cdist(boxes, gt, p=1)
            cost -= 2 * generalized_box_iou(box_cxcywh_to_xyxy(boxes), box_cxcywh_to_xyxy(gt))
            if self.segmentation:
                cost += _mask_cost(outputs["pred_masks"][i], target["masks"], self.mask_points)
            matrix = cost.cpu()
            if not torch.isfinite(matrix).all():
                raise FloatingPointError("DINO matching cost is not finite. Check images, annotations, LR and AMP.")
            rows, columns = linear_sum_assignment(matrix.numpy())
            indices.append(tuple(torch.as_tensor(x, dtype=torch.long, device=boxes.device) for x in (rows, columns)))
        return indices

    def _loss(self, outputs, targets, count, meta=None):
        indices = self.match(outputs, targets) if meta is None else meta["indices"]
        logits = outputs["pred_logits"].float()
        truth = torch.zeros_like(logits)
        predicted, expected = [], []
        for i, (src, dst) in enumerate(indices):
            truth[i, src, targets[i]["labels"][dst]] = 1.0
            predicted.append(outputs["pred_boxes"][i, src])
            expected.append(targets[i]["boxes"][dst])
        losses = matched_box_losses(torch.cat(predicted), torch.cat(expected), count)
        losses["loss_bbox"] *= 5
        losses["loss_giou"] *= 2
        prob = logits.sigmoid()
        ce = F.binary_cross_entropy_with_logits(logits, truth, reduction="none")
        focal = (truth - prob).square() * (0.75 - 0.5 * truth) * ce
        if meta is not None:
            focal = focal * meta["valid"].unsqueeze(-1)
        losses["loss_focal"] = (4.0 if self.segmentation else 1.0) * focal.sum() / count
        if self.segmentation:
            losses.update(_mask_losses(outputs["pred_masks"], targets, indices, count, self.mask_points))
        return losses

    def forward(self, outputs, targets):
        # Keep coordinates, assignment and all reductions in FP32 even under AMP.
        device = outputs["pred_logits"].device
        with torch.autocast(device_type=device.type, enabled=False):
            count = torch.tensor(sum(len(t["labels"]) for t in targets), device=device, dtype=torch.float32)
            if dist.is_available() and dist.is_initialized():
                dist.all_reduce(count)
                count /= dist.get_world_size()
            count = count.clamp_min(1)
            losses = self._loss(outputs, targets, count)
            for i, aux in enumerate(outputs.get("aux_outputs", ())):
                losses.update({f"{k}_aux{i}": v for k, v in self._loss(aux, targets, count).items()})
            if "enc_outputs" in outputs:
                losses.update({f"{k}_enc": v for k, v in self._loss(outputs["enc_outputs"], targets, count).items()})
            if "dn_meta" in outputs:
                meta = outputs["dn_meta"]
                for i, dn in enumerate(outputs["dn_outputs"]):
                    parts = self._loss(dn, targets, count * meta["groups"], meta)
                    losses.update({f"{k}_dn{i}": v for k, v in parts.items()})
            return losses
