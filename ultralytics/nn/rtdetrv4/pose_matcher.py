# ------------------------------------------------------------------------
# Modified from DETRPose: Real-time end-to-end transformer model for multi-person pose estimation
# (https://github.com/SebastianJanampa/DETRPose)
# ------------------------------------------------------------------------
# Modified from :
# Modules to compute the matching cost and solve the corresponding LSAP.
# Copyright (c) 2021 Microsoft. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
# Modified from DETR (https://github.com/facebookresearch/detr)
# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved.
# ------------------------------------------------------------------------
# Modified from Deformable DETR (https://github.com/fundamentalvision/Deformable-DETR)
# Copyright (c) 2020 SenseTime. All Rights Reserved.
# ------------------------------------------------------------------------


import numpy as np
import torch
from torch import nn

from scipy.optimize import linear_sum_assignment

from .dfine_utils import prepare_matcher_boxes
from .ec_box_ops import box_cxcywh_to_xyxy, generalized_box_iou


class DETRPoseHungarianMatcher(nn.Module):
    def __init__(
        self,
        cost_class: float = 1,
        cost_bbox: float = 5,
        cost_giou: float = 2,
        focal_alpha=0.25,
        cost_keypoints=1.0,
        cost_oks=0.01,
        num_body_points=17,
    ):
        super().__init__()
        self.cost_class = cost_class
        self.cost_bbox = cost_bbox
        self.cost_giou = cost_giou
        self.cost_keypoints = cost_keypoints
        self.cost_oks = cost_oks
        self.focal_alpha = focal_alpha
        self.num_body_points = num_body_points

        if num_body_points == 17:
            self.sigmas = (
                np.array(
                    [
                        0.26,
                        0.25,
                        0.25,
                        0.35,
                        0.35,
                        0.79,
                        0.79,
                        0.72,
                        0.72,
                        0.62,
                        0.62,
                        1.07,
                        1.07,
                        0.87,
                        0.87,
                        0.89,
                        0.89,
                    ],
                    dtype=np.float32,
                )
                / 10.0
            )

        elif num_body_points == 14:
            self.sigmas = (
                np.array([0.79, 0.79, 0.72, 0.72, 0.62, 0.62, 1.07, 1.07, 0.87, 0.87, 0.89, 0.89, 0.79, 0.79]) / 10.0
            )
        elif num_body_points == 3:
            self.sigmas = np.array([1.07, 1.07, 0.67], dtype=np.float32) / 10.0
        else:
            self.sigmas = np.full(num_body_points, 1.0 / max(num_body_points, 1), dtype=np.float32)

    @torch.no_grad()
    def forward(self, outputs, targets):
        bs, num_queries = outputs["pred_logits"].shape[:2]
        if sum(len(v["labels"]) for v in targets) == 0:
            empty = torch.empty(0, dtype=torch.int64, device=outputs["pred_logits"].device)
            return [(empty.clone(), empty.clone()) for _ in range(bs)]

        # We flatten to compute the cost matrices in a batch
        out_prob = outputs["pred_logits"].flatten(0, 1).float().sigmoid()
        out_bbox = outputs["pred_boxes"].flatten(0, 1)
        out_keypoints = outputs["pred_keypoints"].flatten(0, 1).float()

        # Also concat the target labels and boxes
        tgt_ids = torch.cat([v["labels"] for v in targets])
        tgt_bbox = torch.cat([v["boxes"] for v in targets])
        out_bbox, tgt_bbox, invalid_boxes = prepare_matcher_boxes(out_bbox, tgt_bbox)
        tgt_keypoints = torch.cat([v["keypoints"] for v in targets])  # nkp, 51
        tgt_area = torch.cat([v["area"] for v in targets])  # nkp, 51

        # Compute the classification cost.
        alpha = self.focal_alpha
        gamma = 2.0
        neg_cost_class = (1 - alpha) * (out_prob**gamma) * (-(1 - out_prob + 1e-8).log())
        pos_cost_class = alpha * ((1 - out_prob) ** gamma) * (-(out_prob + 1e-8).log())
        cost_class = pos_cost_class[:, tgt_ids] - neg_cost_class[:, tgt_ids]
        cost_bbox = torch.cdist(out_bbox, tgt_bbox, p=1)
        cost_giou = -generalized_box_iou(box_cxcywh_to_xyxy(out_bbox), box_cxcywh_to_xyxy(tgt_bbox))

        # compute the keypoint costs
        Z_pred = out_keypoints[:, 0 : (self.num_body_points * 2)]
        Z_gt = tgt_keypoints[:, 0 : (self.num_body_points * 2)]
        V_gt: torch.Tensor = tgt_keypoints[:, (self.num_body_points * 2) :]
        if Z_pred.sum() > 0:
            sigmas = Z_pred.new_tensor(self.sigmas)
            variances = (sigmas * 2) ** 2
            kpt_preds = Z_pred.reshape(-1, Z_pred.size(-1) // 2, 2)
            kpt_gts = Z_gt.reshape(-1, Z_gt.size(-1) // 2, 2)
            squared_distance = (kpt_preds[:, None, :, 0] - kpt_gts[None, :, :, 0]) ** 2 + (
                kpt_preds[:, None, :, 1] - kpt_gts[None, :, :, 1]
            ) ** 2
            squared_distance0 = squared_distance / (tgt_area[:, None] * variances[None, :] * 2)
            squared_distance1 = torch.exp(-squared_distance0)
            squared_distance1 = squared_distance1 * V_gt
            oks = squared_distance1.sum(dim=-1) / (V_gt.sum(dim=-1) + 1e-6)
            oks = oks.clamp(min=1e-6)
            cost_oks = 1 - oks

            cost_keypoints = torch.abs(Z_pred[:, None, :] - Z_gt[None])  # npred, ngt, 34
            cost_keypoints = cost_keypoints * V_gt.repeat_interleave(2, dim=1)[None]
            cost_keypoints = cost_keypoints.sum(-1)
            C = (
                self.cost_class * cost_class
                + self.cost_bbox * cost_bbox
                + self.cost_giou * cost_giou
                + self.cost_keypoints * cost_keypoints
                + self.cost_oks * cost_oks
            )
            C = C.view(bs, num_queries, -1)

        else:
            cost_keypoints = cost_oks = 0
            C = self.cost_class * cost_class + self.cost_bbox * cost_bbox + self.cost_giou * cost_giou
            C = C.view(bs, num_queries, -1)

        C.masked_fill_(invalid_boxes.view(bs, num_queries, 1), 1e6)
        C = torch.nan_to_num(C, nan=1e6, posinf=1e6, neginf=1e6).cpu()

        # Final cost matrix
        sizes = [len(v["boxes"]) for v in targets]
        indices = [linear_sum_assignment(c[i]) for i, c in enumerate(C.split(sizes, -1))]

        device = outputs["pred_logits"].device
        return [
            (
                torch.as_tensor(i, dtype=torch.int64, device=device),
                torch.as_tensor(j, dtype=torch.int64, device=device),
            )
            for i, j in indices
        ]
