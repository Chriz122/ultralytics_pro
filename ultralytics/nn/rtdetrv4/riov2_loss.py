"""RiO-DETRv2 quality-aligned matching and training losses (AGPL-3.0)."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment
from torch import nn

from ultralytics.utils.ops import xywhr2xyxyxyxy

from .distributed import get_world_size, is_dist_available_and_initialized
from .riov2_geometry import angle_targets, boundary_targets


def kld_loss(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Bounded Gaussian KLD, evaluated in the predicted rectangle's principal axes in FP32."""
    prediction, target = prediction.float(), target.float()
    # The principal-axis form avoids determinants of nearly singular covariance matrices.
    pred_variance = (0.5 * prediction[..., 2:4]).square() + 1e-8
    target_variance = (0.5 * target[..., 2:4]).square() + 1e-8
    delta = target[..., :2] - prediction[..., :2]
    pred_angle = prediction[..., 4] * math.pi
    cosine, sine = pred_angle.cos(), pred_angle.sin()
    dx, dy = delta.unbind(-1)
    local = torch.stack((dx * cosine + dy * sine, dy * cosine - dx * sine), dim=-1)
    relative_angle = target[..., 4] * math.pi - pred_angle
    cos_sq, sin_sq = relative_angle.cos().square(), relative_angle.sin().square()
    projected_variance = target_variance * cos_sq[..., None] + target_variance.flip(-1) * sin_sq[..., None]
    trace = ((local.square() + projected_variance) / pred_variance).sum(-1)
    logdet_ratio = (pred_variance.log() - target_variance.log()).sum(-1)
    distance = (0.5 * (trace + logdet_ratio) - 1).clamp_min(0)
    return 1 - (1 + distance.log1p()).reciprocal()


def _hausdorff(prediction, target):
    """Compute the maximum of the two directed corner-set distances for every box pair."""
    pred_corners = xywhr2xyxyxyxy(torch.cat((prediction[..., :4], prediction[..., 4:] * math.pi), dim=-1))
    gt_corners = xywhr2xyxyxyxy(torch.cat((target[..., :4], target[..., 4:] * math.pi), dim=-1))
    distances = torch.cdist(pred_corners.flatten(0, 1), gt_corners.flatten(0, 1))
    distances = distances.view(len(prediction), 4, len(target), 4)
    return torch.maximum(distances.amin(3).amax(1), distances.amin(1).amax(2))


@torch.no_grad()
def match_riov2(outputs, targets):
    """Apply the official focal/KLD/Hausdorff cost (2/5/5) independently per image."""
    assignments = []
    for logits, boxes, target in zip(outputs["pred_logits"], outputs["pred_boxes"], targets):
        labels = target["labels"]
        if labels.numel() == 0:
            empty = labels.new_empty(0)
            assignments.append((empty, empty))
            continue
        probabilities = logits.float()[:, labels].sigmoid()
        positive = -0.25 * (1 - probabilities).square() * (probabilities + 1e-8).log()
        negative = -0.75 * probabilities.square() * (1 - probabilities + 1e-8).log()
        boxes, target_boxes = boxes.float(), target["boxes"].float()
        distance = kld_loss(boxes[:, None], target_boxes[None])
        cost = 2 * (positive - negative) + 5 * (distance + _hausdorff(boxes, target_boxes))
        rows, cols = linear_sum_assignment(cost.cpu().numpy())
        assignments.append((labels.new_tensor(rows), labels.new_tensor(cols)))
    return assignments


def _union_assignments(assignments):
    """Keep the most frequent target assignment for each query across decoder, pre and encoder outputs."""
    union = []
    for image in zip(*assignments):
        pairs = torch.cat([torch.stack(pair, dim=1) for pair in image], dim=0).cpu()
        unique, counts = pairs.unique(dim=0, return_counts=True)
        selected = {}
        for query, target in unique[counts.argsort(descending=True)].tolist():
            selected.setdefault(query, target)
        ref = image[0][0]
        union.append((ref.new_tensor(list(selected)), ref.new_tensor(list(selected.values()))))
    return union


def _matched_indices(assignments):
    batch = torch.cat([rows.new_full(rows.shape, index) for index, (rows, _) in enumerate(assignments)])
    return batch, torch.cat([rows for rows, _ in assignments])


def _matched_target(targets, assignments, key):
    return torch.cat([target[key][cols] for target, (_, cols) in zip(targets, assignments)])


class RiOv2Criterion(nn.Module):
    """Train class quality, local edges, and local angles from consistent complete-OBB quality."""

    weights = {"loss_vfl": 1.0, "loss_l1": 5.0, "loss_kld": 5.0, "loss_fgl": 0.15,
               "loss_angle_fgl": 0.15, "loss_ddf": 1.5}

    def __init__(self, reg_max=32):
        super().__init__()
        self.reg_max = reg_max

    @staticmethod
    def _class_loss(output, targets, assignments, normalizer):
        logits = output["pred_logits"].float()
        indices = _matched_indices(assignments)
        classes = _matched_target(targets, assignments, "labels")
        gt = _matched_target(targets, assignments, "boxes")
        quality = 1 - kld_loss(output["pred_boxes"][indices].detach(), gt)
        scores = torch.zeros_like(logits)
        indices = (*indices, classes)
        scores[indices] = quality
        weights = 0.75 * logits.detach().sigmoid().square()
        weights[indices] = quality
        return F.binary_cross_entropy_with_logits(logits, scores, weight=weights, reduction="sum") / normalizer

    @staticmethod
    def _bin_loss(logits, lower, upper, right_weight):
        probabilities = logits.log_softmax(dim=-1)
        left = probabilities.gather(-1, lower.unsqueeze(-1)).squeeze(-1)
        right = probabilities.gather(-1, upper.unsqueeze(-1)).squeeze(-1)
        return -left * (1 - right_weight) - right * right_weight

    @staticmethod
    def _distill_boundaries(student, teacher, indices, quality, balance):
        bins = student.shape[-1] // 4
        student_corners = student.unflatten(-1, (4, bins)) / 5.0
        teacher_corners = teacher["pred_corners"].detach().unflatten(-1, (4, bins)) / 5.0
        scores = teacher["pred_logits"].detach().float().sigmoid().amax(-1)
        scores[indices] = quality
        positive = torch.zeros_like(scores, dtype=torch.bool)
        positive[indices] = True
        loss = F.kl_div(
            student_corners.log_softmax(dim=-1), teacher_corners.softmax(dim=-1), reduction="none",
        ).sum(dim=-1).mean(dim=-1) * scores * 25
        pos = loss[positive].sum() / positive.sum().clamp_min(1)
        neg = loss[~positive].sum() / (~positive).sum().clamp_min(1)
        return pos * balance[0] + neg * balance[1]

    def _layer_losses(self, output, targets, classification, localization, counts, context, teacher=None, balance=None):
        cls_count, loc_count = counts
        indices = _matched_indices(localization)
        prediction = output["pred_boxes"][indices].float()
        target = _matched_target(targets, localization, "boxes").float()
        distance = kld_loss(prediction, target)
        difference = (prediction - target).abs()
        angle = difference[..., 4].remainder(1)
        losses = {
            "loss_vfl": self._class_loss(output, targets, classification, cls_count),
            "loss_l1": (difference[..., :4].sum() + torch.minimum(angle, 1 - angle).sum()) / loc_count,
            "loss_kld": distance.sum() / loc_count,
        }
        if "pred_corners" not in output:
            return losses

        quality = 1 - distance.detach()
        logits = output["pred_corners"][indices].float().reshape(-1, self.reg_max + 1)
        angle_logits = output["pred_angle_logits"][indices].float()
        with torch.no_grad():
            left, right_weight, _ = boundary_targets(
                output["ref_points"][indices], target, self.reg_max, context["reg_scale"], context["up"],
            )
            angle_left, angle_right, angle_weight = angle_targets(
                output["ref_angles"][indices], target[..., 4], angle_logits.shape[-1],
                output["angle_circular"], output["angle_max_residual"],
            )
        edge_loss = self._bin_loss(logits, left, left + 1, right_weight).view(-1, 4)
        angular_loss = self._bin_loss(angle_logits, angle_left, angle_right, angle_weight)
        losses["loss_fgl"] = (edge_loss.sum(-1) * quality).sum() / loc_count
        losses["loss_angle_fgl"] = (angular_loss * quality).sum() / loc_count
        if teacher is not None:
            losses["loss_ddf"] = self._distill_boundaries(
                output["pred_corners"].float(), teacher, indices, quality, balance,
            )
        return losses

    def forward(self, outputs, targets):
        """Aggregate one-to-one classification and union-set localization for all train-time branches."""
        with torch.autocast(device_type=outputs["pred_boxes"].device.type, enabled=False):
            return self._forward_fp32(outputs, targets)

    def _forward_fp32(self, outputs, targets):
        main_match = match_riov2(outputs, targets)
        aux = [
            *((f"_aux_{i}", output) for i, output in enumerate(outputs.get("aux_outputs", []))),
            *((f"_enc_{i}", output) for i, output in enumerate(outputs.get("enc_aux_outputs", []))),
        ]
        if "pre_outputs" in outputs:
            aux.append(("_pre", outputs["pre_outputs"]))
        aux_matches = [match_riov2(output, targets) for _, output in aux]
        union = _union_assignments([main_match, *aux_matches]) if aux else main_match
        dn_meta = outputs.get("dn_meta")
        dn = list(zip(dn_meta["dn_positive_idx"], dn_meta["dn_target_idx"])) if dn_meta is not None else []
        gt_count = sum(len(target["labels"]) for target in targets)
        union_count = sum(rows.numel() for rows, _ in union)
        dn_count = sum(rows.numel() for rows, _ in dn)
        normalizers = outputs["pred_boxes"].new_tensor((gt_count, union_count, dn_count))
        # Every training rank participates, including a rank with no DN queries.
        if "aux_outputs" in outputs and is_dist_available_and_initialized():
            torch.distributed.all_reduce(normalizers)
            normalizers /= get_world_size()
        gt_norm, union_norm, dn_norm = normalizers.clamp_min(1).unbind()
        batch_size, query_count = outputs["pred_boxes"].shape[:2]
        balance = normalizers.new_tensor((union_count, batch_size * query_count - union_count)).sqrt()
        balance = balance / balance.sum().clamp_min(1)
        losses = self._layer_losses(outputs, targets, main_match, union, (gt_norm, union_norm), outputs)
        weighted = {key: value * self.weights[key] for key, value in losses.items()}
        for (suffix, output), match in zip(aux, aux_matches):
            teacher = outputs if suffix.startswith("_aux_") else None
            losses = self._layer_losses(output, targets, match, union, (gt_norm, union_norm), outputs, teacher, balance)
            weighted.update({key + suffix: value * self.weights[key] for key, value in losses.items()})
        if dn:
            dn_outputs = outputs["dn_outputs"]
            dn_layers = [(f"_dn_{i}", output) for i, output in enumerate(dn_outputs)]
            dn_layers.append(("_dn_pre", outputs["dn_pre_outputs"]))
            for suffix, output in dn_layers:
                teacher = dn_outputs[-1] if output is not dn_outputs[-1] and "pred_corners" in output else None
                losses = self._layer_losses(output, targets, dn, dn, (dn_norm, dn_norm), outputs, teacher, balance)
                weighted.update({key + suffix: value * self.weights[key] for key, value in losses.items()})
        return weighted
