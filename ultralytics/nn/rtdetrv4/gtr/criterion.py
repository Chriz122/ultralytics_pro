"""Group matching and point-sampled GTR segmentation losses."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment
from torch import nn

from ..box_ops import box_cxcywh_to_xyxy, generalized_box_iou
from ..distributed import get_world_size, is_dist_available_and_initialized
from ..segmentation_criterion import ECCriterion
from ..segmentation_head import get_uncertain_point_coords_with_randomness, point_sample


class GTRMatcher(nn.Module):
    """Independent Hungarian assignment per query group, with sampled mask BCE and Dice costs."""

    def __init__(self, point_ratio=16):
        super().__init__()
        self.point_ratio = point_ratio

    @torch.no_grad()
    def forward(self, outputs, targets, groups):
        batch, queries = outputs["pred_logits"].shape[:2]
        sizes = [len(target["labels"]) for target in targets]
        total = sum(sizes)
        if not total:
            empty = torch.empty(0, dtype=torch.long)
            return [(empty, empty) for _ in targets]

        labels = torch.cat([target["labels"] for target in targets])
        gt = torch.cat([target["boxes"] for target in targets]).float()
        boxes = outputs["pred_boxes"].flatten(0, 1).float()
        prob = outputs["pred_logits"].flatten(0, 1).float()[:, labels].sigmoid()
        focal = 0.25 * (1 - prob).square() * -(prob + 1e-8).log()
        focal -= 0.75 * prob.square() * -(1 - prob + 1e-8).log()
        cost = 2 * focal + torch.cdist(boxes, gt, p=1)
        cost -= generalized_box_iou(box_cxcywh_to_xyxy(boxes), box_cxcywh_to_xyxy(gt))
        if outputs.get("pred_masks") is not None:
            masks = outputs["pred_masks"].flatten(0, 1).float()
            gt_masks = torch.cat([target["masks"] for target in targets]).float()
            count = max(1, masks.shape[-2] * masks.shape[-1] // self.point_ratio)
            coords = torch.rand(1, count, 2, device=masks.device)
            sample = point_sample(masks[:, None], coords.expand(len(masks), -1, -1), align_corners=False)[:, 0]
            target = point_sample(gt_masks[:, None], coords.expand(total, -1, -1), mode="nearest", align_corners=False)[
                :, 0
            ]
            bce = (F.softplus(-sample) @ target.T + F.softplus(sample) @ (1 - target).T) / count
            prob = sample.sigmoid()
            dice = 1 - (2 * (prob @ target.T) + 1) / (prob.sum(-1)[:, None] + target.sum(-1) + 1)
            cost += 5 * (bce + dice)

        cost = torch.nan_to_num(cost.view(batch, queries, total), nan=1.0).cpu()
        group_size = queries // groups
        indices = []
        for i, image in enumerate(cost.split(sizes, dim=-1)):
            matches = [linear_sum_assignment(group) for group in image[i].split(group_size, dim=0)]
            rows = [torch.as_tensor(row, dtype=torch.long) + j * group_size for j, (row, _) in enumerate(matches)]
            cols = [torch.as_tensor(col, dtype=torch.long) for _, col in matches]
            indices.append((torch.cat(rows), torch.cat(cols)))
        return indices


class GTRSegCriterion(ECCriterion):
    """GTR's MAL, box/FDR and PointRend-style instance mask objective."""

    def __init__(self, nc, reg_max, group_detr, point_ratio=16):
        super().__init__(
            GTRMatcher(point_ratio),
            {
                "loss_mal": 2.0,
                "loss_bbox": 1.0,
                "loss_giou": 1.0,
                "loss_fgl": 0.15,
                "loss_ddf": 1.5,
                "loss_mask_ce": 5.0,
                "loss_mask_dice": 5.0,
            },
            ("mal", "boxes", "local", "masks"),
            alpha=0.75,
            gamma=1.5,
            num_classes=nc,
            reg_max=reg_max,
        )
        self.group_detr = group_detr
        self.point_ratio = point_ratio

    def loss_masks(self, outputs, targets, indices, num_boxes):
        """Compute BCE and Dice at a mixture of uncertain and uniformly sampled points."""
        pred_masks = outputs.get("pred_masks")
        if pred_masks is None:
            return {}
        masks = pred_masks[self._get_src_permutation_idx(indices)].float()[:, None]
        if not masks.numel():
            zero = masks.sum()
            return {"loss_mask_ce": zero, "loss_mask_dice": zero}

        gt = torch.cat([target["masks"][j] for target, (_, j) in zip(targets, indices)]).float()[:, None]
        h, w = masks.shape[-2:]
        count = max(h, h * w // self.point_ratio)
        with torch.no_grad():
            coords = get_uncertain_point_coords_with_randomness(masks, lambda logits: -logits.abs(), count, 3, 0.75)
            labels = point_sample(gt, coords, mode="nearest", align_corners=False)[:, 0]
        logits = point_sample(masks, coords, align_corners=False)[:, 0]
        bce = F.binary_cross_entropy_with_logits(logits, labels, reduction="none").mean(dim=1)
        prob = logits.sigmoid()
        dice = 1 - (2 * (prob * labels).sum(-1) + 1) / (prob.sum(-1) + labels.sum(-1) + 1)
        return {"loss_mask_ce": bce.sum() / num_boxes, "loss_mask_dice": dice.sum() / num_boxes}

    def forward(self, outputs, targets):
        """Supervise final, intermediate, encoder and denoising predictions with their corresponding matches."""
        self._clear_cache()
        training_outputs = "aux_outputs" in outputs
        groups = self.group_detr if training_outputs else 1
        logits = outputs["pred_logits"]

        def normalize(count):
            count = logits.new_tensor(count, dtype=torch.float32)
            if is_dist_available_and_initialized():
                torch.distributed.all_reduce(count)
                count /= get_world_size()
            return count.clamp_min(1)

        def match(prediction):
            with torch.autocast(device_type=logits.device.type, enabled=False):
                return self.matcher(prediction, targets, groups)

        matched = match(outputs)
        num_boxes = normalize(sum(len(target["labels"]) for target in targets) * groups)
        aux = outputs.get("aux_outputs", [])
        pre = [outputs["pre_outputs"]] if "pre_outputs" in outputs else []
        enc = outputs.get("enc_aux_outputs", [])
        aux_matches = [match(layer) for layer in (*aux, *pre)]
        enc_matches = [match(layer) for layer in enc]
        union = self._get_go_indices(matched, aux_matches + enc_matches) if training_outputs else matched
        num_union = normalize(sum(len(rows) for rows, _ in union)) if training_outputs else num_boxes
        # The DDF normalization is shared by ordinary and denoising auxiliary outputs.
        positives = sum(len(rows) for rows, _ in union)
        scale = 32 / logits.shape[0]  # four corner distributions and the reference batch factor of eight
        self.num_pos = (positives * scale) ** 0.5
        self.num_neg = ((logits.shape[0] * logits.shape[1] - positives) * scale) ** 0.5

        losses = {}

        def supervise(prediction, indices, count, suffix="", box_indices=None, box_count=None, dn=False):
            pred = dict(prediction)
            if "pred_corners" in pred:
                pred.update(up=outputs["up"], reg_scale=outputs["reg_scale"])
                if dn:
                    pred["is_dn"] = True
            for loss in self.losses:
                use_union = box_indices is not None and loss in {"boxes", "local"}
                values = self.get_loss(
                    loss,
                    pred,
                    targets,
                    box_indices if use_union else indices,
                    box_count if use_union else count,
                )
                for name, value in values.items():
                    losses[name + suffix] = value * self.weight_dict[name]

        supervise(outputs, matched, num_boxes, box_indices=union, box_count=num_union)
        for i, layer in enumerate(aux):
            supervise(layer, aux_matches[i], num_boxes, f"_aux_{i}", union, num_union)
        if pre:
            supervise(pre[0], aux_matches[-1], num_boxes, "_pre", union, num_union)
        for i, (layer, indices) in enumerate(zip(enc, enc_matches)):
            supervise(layer, indices, num_boxes, f"_enc_{i}", union if groups == 1 else None, num_union)

        if "dn_meta" in outputs:
            meta = outputs["dn_meta"]
            repeats = meta["dn_num_group"] * meta["dn_group_detr"]
            dn_matches = [
                (rows, torch.arange(len(target["labels"]), device=rows.device).repeat(repeats))
                for rows, target in zip(meta["dn_positive_idx"], targets)
            ]
            num_dn = num_boxes * meta["dn_num_group"]
            for i, layer in enumerate(outputs["dn_outputs"]):
                supervise(layer, dn_matches, num_dn, f"_dn_{i}", dn=True)
            supervise(outputs["dn_pre_outputs"], dn_matches, num_dn, "_dn_pre", dn=True)
        return losses
