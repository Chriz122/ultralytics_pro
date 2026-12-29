"""
D-FINE-seg: Object Detection and Instance Segmentation Framework with Multi-backend Deployment
Copyright (c) 2026 The D-FINE-seg Authors. All Rights Reserved.
---------------------------------------------------------------------------------
Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved.
Modules to compute the matching cost and solve the corresponding LSAP.
---------------------------------------------------------------------------------
Copyright (c) 2024 The D-FINE Authors. All Rights Reserved.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from scipy.optimize import linear_sum_assignment

from .dfine_utils import prepare_matcher_boxes
from .ec_box_ops import box_cxcywh_to_xyxy, generalized_box_iou


def dice_cost(pred_masks: torch.Tensor, target_masks: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Return the full-map pairwise Dice cost used by D-FINE-seg."""
    pred_masks = pred_masks.flatten(1).float()
    target_masks = target_masks.flatten(1).float()
    numerator = 2 * torch.einsum("qp,tp->qt", pred_masks, target_masks)
    denominator = pred_masks.sum(1, keepdim=True) + target_masks.sum(1).unsqueeze(0)
    return 1 - (numerator + eps) / (denominator + eps)


def sigmoid_focal_cost(
    pred_logits: torch.Tensor,
    target_masks: torch.Tensor,
    alpha: float = 0.25,
    gamma: float = 2.0,
) -> torch.Tensor:
    """Return the full-map pairwise sigmoid focal cost used by D-FINE-seg."""
    pred_logits = pred_logits.float()
    target_masks = target_masks.float()
    pred_prob = pred_logits.sigmoid()
    negative = (1 - alpha) * pred_prob.pow(gamma) * (-(1 - pred_prob + 1e-8).log())
    positive = alpha * (1 - pred_prob).pow(gamma) * (-(pred_prob + 1e-8).log())
    cost = torch.einsum("qp,tp->qt", positive, target_masks)
    cost += torch.einsum("qp,tp->qt", negative, 1 - target_masks)
    return cost / pred_logits.shape[1]


class HungarianMatcher(nn.Module):
    """Match one query to each GT using class, box, GIoU, focal-mask, and Dice-mask costs."""

    __share__ = ("use_focal_loss",)

    def __init__(self, weight_dict, use_focal_loss=False, alpha=0.25, gamma=2.0, **kwargs):
        super().__init__()
        self.cost_class = weight_dict["cost_class"]
        self.cost_bbox = weight_dict["cost_bbox"]
        self.cost_giou = weight_dict["cost_giou"]
        self.cost_mask = weight_dict.get("cost_mask", 0)
        self.cost_mask_dice = weight_dict.get("cost_mask_dice", 0)
        self.use_focal_loss = use_focal_loss
        self.alpha = alpha
        self.gamma = gamma
        if not any((self.cost_class, self.cost_bbox, self.cost_giou)):
            raise ValueError("At least one class or box matching cost must be non-zero.")

    @torch.no_grad()
    def forward(self, outputs: dict[str, torch.Tensor], targets, return_topk=False):
        """Compute the batch-wise linear-sum assignment."""
        bs, num_queries = outputs["pred_logits"].shape[:2]
        sizes = [len(target["labels"]) for target in targets]
        if sum(sizes) == 0:
            empty = torch.empty(0, dtype=torch.int64, device=outputs["pred_logits"].device)
            indices = [(empty.clone(), empty.clone()) for _ in range(bs)]
            return {"indices_o2m" if return_topk else "indices": indices}

        logits = outputs["pred_logits"].flatten(0, 1).float()
        out_prob = logits.sigmoid() if self.use_focal_loss else logits.softmax(-1)
        out_bbox = outputs["pred_boxes"].flatten(0, 1)
        target_ids = torch.cat([target["labels"] for target in targets])
        target_bbox = torch.cat([target["boxes"] for target in targets])
        out_bbox, target_bbox, invalid_boxes = prepare_matcher_boxes(out_bbox, target_bbox)

        if self.use_focal_loss:
            class_prob = out_prob[:, target_ids]
            negative = (1 - self.alpha) * class_prob.pow(self.gamma) * (-(1 - class_prob + 1e-8).log())
            positive = self.alpha * (1 - class_prob).pow(self.gamma) * (-(class_prob + 1e-8).log())
            cost_class = positive - negative
        else:
            cost_class = -out_prob[:, target_ids]

        cost_bbox = torch.cdist(out_bbox, target_bbox, p=1)
        cost_giou = -generalized_box_iou(box_cxcywh_to_xyxy(out_bbox), box_cxcywh_to_xyxy(target_bbox))
        cost = self.cost_bbox * cost_bbox + self.cost_class * cost_class + self.cost_giou * cost_giou
        cost = cost.view(bs, num_queries, -1)

        pred_masks = outputs.get("pred_masks")
        if pred_masks is not None and (self.cost_mask or self.cost_mask_dice):
            target_offset = 0
            mask_h, mask_w = pred_masks.shape[-2:]
            for batch_index, target in enumerate(targets):
                target_count = sizes[batch_index]
                target_masks = target.get("masks")
                if target_count and target_masks is not None and target_masks.numel():
                    target_masks = F.interpolate(
                        target_masks[:, None].float(),
                        size=(mask_h, mask_w),
                        mode="bilinear",
                        align_corners=False,
                    )[:, 0]
                    mask_cost = cost.new_zeros(num_queries, target_count)
                    if self.cost_mask_dice:
                        mask_cost += self.cost_mask_dice * dice_cost(pred_masks[batch_index].sigmoid(), target_masks)
                    if self.cost_mask:
                        mask_cost += self.cost_mask * sigmoid_focal_cost(
                            pred_masks[batch_index].flatten(1),
                            target_masks.flatten(1),
                            alpha=self.alpha,
                            gamma=self.gamma,
                        )
                    cost[batch_index, :, target_offset : target_offset + target_count] += mask_cost
                target_offset += target_count

        cost.masked_fill_(invalid_boxes.view(bs, num_queries, 1), 1e6)
        cost = torch.nan_to_num(cost, nan=1e6, posinf=1e6, neginf=1e6).cpu()
        assignment = [linear_sum_assignment(matrix[index]) for index, matrix in enumerate(cost.split(sizes, -1))]
        device = outputs["pred_logits"].device
        indices = [
            (
                torch.as_tensor(rows, dtype=torch.int64, device=device),
                torch.as_tensor(columns, dtype=torch.int64, device=device),
            )
            for rows, columns in assignment
        ]
        if return_topk:
            return {"indices_o2m": indices}
        return {"indices": indices}
