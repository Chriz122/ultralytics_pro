"""Matcher and criterion from the RiO-DETR project's released OBB baseline.

Boxes use ``(cx, cy, w, h, angle/pi)`` internally. This module ports the public
KLD/Hausdorff matching and focal + L1 + KLD training contract while reusing
Ultralytics' SciPy-optional linear-assignment solver.

Copyright (c) Facebook, Inc. and its affiliates.
Modifications Copyright (c) 2024 The D-FINE Authors.
RiO-DETR integration Copyright (c) 2026.
"""

from __future__ import annotations

import copy
import math

import numpy as np
import torch
import torch.distributed
import torch.nn.functional as F
import torchvision
from torch import nn

from scipy.optimize import linear_sum_assignment

from .distributed import get_world_size, is_dist_available_and_initialized

__all__ = (
    "RiOOBBCriterion",
    "RiOOBBHungarianMatcher",
    "hausdorff_loss",
    "kld_loss",
    "normalized_angle_to_radians",
)


def normalized_angle_to_radians(angle: torch.Tensor) -> torch.Tensor:
    """Convert RiO's normalized half-turn angle to radians in ``[0, pi]``."""
    return angle * math.pi


def _xywhr_to_gaussian(xywhr: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Convert radian oriented boxes to their 2-D Gaussian center and covariance."""
    shape = xywhr.shape
    if shape[-1] != 5:
        raise ValueError(f"Expected OBB shape (..., 5), received {shape}.")
    xy = xywhr[..., :2]
    wh = xywhr[..., 2:4].clamp(1e-8, 1e7).reshape(-1, 2)
    angle = xywhr[..., 4]
    if xywhr.dtype in {torch.float16, torch.bfloat16}:
        xy, wh, angle = xy.float(), wh.float(), angle.float()
    cosine, sine = torch.cos(angle), torch.sin(angle)
    rotation = torch.stack((cosine, -sine, sine, cosine), dim=-1).reshape(-1, 2, 2)
    scale = 0.5 * torch.diag_embed(wh)
    covariance = rotation.bmm(scale.square()).bmm(rotation.transpose(1, 2))
    return xy, covariance.reshape(shape[:-1] + (2, 2))


def _postprocess_distance(distance: torch.Tensor, fun: str = "log1p", tau: float = 1.0) -> torch.Tensor:
    """Map a Gaussian distance to the bounded loss used by the released baseline."""
    if fun == "log1p":
        distance = torch.log1p(distance.clamp(min=-1.0 + 1e-6))
    elif fun == "sqrt":
        distance = torch.sqrt(distance.clamp(min=1e-7))
    elif fun != "none":
        raise ValueError(f"Invalid KLD non-linearity: {fun}")
    return 1 - 1 / (tau + distance).clamp_min(1e-6) if tau >= 1.0 else distance


def kld_loss(
    prediction: torch.Tensor,
    target: torch.Tensor,
    fun: str = "log1p",
    tau: float = 1.0,
    alpha: float = 1.0,
    sqrt: bool = True,
) -> torch.Tensor:
    """Compute RiO's Gaussian KLD for normalized five-parameter oriented boxes."""
    output_dtype = prediction.dtype
    prediction, target = prediction.float(), target.float()
    prediction_radians, target_radians = prediction.clone(), target.clone()
    prediction_radians[..., 4] = normalized_angle_to_radians(prediction[..., 4])
    target_radians[..., 4] = normalized_angle_to_radians(target[..., 4])
    xy_prediction, covariance_prediction = _xywhr_to_gaussian(prediction_radians)
    xy_target, covariance_target = _xywhr_to_gaussian(target_radians)
    output_shape = xy_prediction.shape[:-1]

    xy_prediction, xy_target = xy_prediction.reshape(-1, 2), xy_target.reshape(-1, 2)
    covariance_prediction = covariance_prediction.reshape(-1, 2, 2)
    covariance_target = covariance_target.reshape(-1, 2, 2)
    epsilon = 1e-8
    eye = torch.eye(2, device=prediction.device, dtype=prediction.dtype).unsqueeze(0)
    covariance_prediction = covariance_prediction + epsilon * eye
    covariance_target = covariance_target + epsilon * eye

    determinant_prediction = covariance_prediction.det().clamp_min(epsilon)
    inverse_prediction = torch.stack(
        (
            covariance_prediction[..., 1, 1],
            -covariance_prediction[..., 0, 1],
            -covariance_prediction[..., 1, 0],
            covariance_prediction[..., 0, 0],
        ),
        dim=-1,
    ).reshape(-1, 2, 2)
    inverse_prediction = inverse_prediction / determinant_prediction[:, None, None]
    center_delta = (xy_prediction - xy_target).unsqueeze(-1)
    center_distance = 0.5 * center_delta.transpose(1, 2).bmm(inverse_prediction).bmm(center_delta).flatten()
    shape_distance = 0.5 * inverse_prediction.bmm(covariance_target).diagonal(dim1=-2, dim2=-1).sum(-1)
    determinant_target = covariance_target.det().clamp_min(epsilon)
    shape_distance += 0.5 * (determinant_prediction.log() - determinant_target.log()) - 1
    distance = (center_distance / max(alpha * alpha, epsilon) + shape_distance).clamp_min(0)
    if sqrt:
        distance = distance.clamp_min(1e-7).sqrt()
    return _postprocess_distance(distance.reshape(output_shape), fun=fun, tau=tau).to(output_dtype)


def _box_to_corners(box: torch.Tensor) -> torch.Tensor:
    """Convert radian ``xywhr`` boxes to four corners."""
    shape = box.shape
    box = box.reshape(-1, 5)
    center_x, center_y, width, height, angle = box.unbind(-1)
    half_width, half_height = width / 2, height / 2
    corners = torch.stack(
        (
            torch.stack((-half_width, -half_height), dim=-1),
            torch.stack((half_width, -half_height), dim=-1),
            torch.stack((half_width, half_height), dim=-1),
            torch.stack((-half_width, half_height), dim=-1),
        ),
        dim=1,
    )
    sine, cosine = torch.sin(angle), torch.cos(angle)
    rotation = torch.stack(
        (torch.stack((cosine, sine), dim=-1), torch.stack((-sine, cosine), dim=-1)), dim=-2
    )
    rotated = corners @ rotation
    rotated[..., 0] += center_x[:, None]
    rotated[..., 1] += center_y[:, None]
    return rotated.reshape(shape[:-1] + (4, 2))


def hausdorff_loss(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Compute pairwise corner-set Hausdorff distance for normalized RiO OBBs."""
    prediction, target = prediction.float(), target.float()
    prediction_radians, target_radians = prediction.clone(), target.clone()
    prediction_radians[..., 4] = normalized_angle_to_radians(prediction[..., 4])
    target_radians[..., 4] = normalized_angle_to_radians(target[..., 4])
    corners_prediction, corners_target = _box_to_corners(prediction_radians), _box_to_corners(target_radians)
    count_prediction, points, _ = corners_prediction.shape
    count_target = corners_target.shape[0]
    flattened_prediction = corners_prediction.reshape(count_prediction * points, 2)
    flattened_target = corners_target.reshape(count_target * points, 2)
    distances = torch.cdist(flattened_prediction, flattened_target, p=2).square()
    distances = distances.view(count_prediction, points, count_target, points)
    prediction_to_target = distances.min(dim=3).values.max(dim=1).values
    target_to_prediction = distances.min(dim=1).values.max(dim=2).values
    return torch.maximum(prediction_to_target, target_to_prediction).clamp_min(0).sqrt()


class RiOOBBHungarianMatcher(nn.Module):
    """Match RiO OBB queries with focal, KLD, and corner Hausdorff costs."""

    def __init__(
        self,
        weight_dict: dict[str, float],
        use_focal_loss: bool = True,
        alpha: float = 0.25,
        gamma: float = 2.0,
    ) -> None:
        super().__init__()
        self.cost_class = float(weight_dict["cost_class"])
        self.cost_bbox = float(weight_dict["cost_bbox"])
        self.cost_kld = float(weight_dict["cost_kld"])
        self.cost_hausdorff = float(weight_dict.get("cost_hausdorff", 0))
        self.use_focal_loss = bool(use_focal_loss)
        self.alpha, self.gamma = float(alpha), float(gamma)
        if not any((self.cost_class, self.cost_bbox, self.cost_kld, self.cost_hausdorff)):
            raise ValueError("At least one OBB matching cost must be non-zero.")

    @torch.no_grad()
    def forward(self, outputs: dict[str, torch.Tensor], targets: list[dict], return_topk: int | bool = False) -> dict:
        batch_size, num_queries = outputs["pred_logits"].shape[:2]
        sizes = [len(target["boxes"]) for target in targets]
        if sum(sizes) == 0:
            empty = torch.empty(0, dtype=torch.int64)
            return {"indices": [(empty.clone(), empty.clone()) for _ in range(batch_size)]}

        probabilities = outputs["pred_logits"].flatten(0, 1)
        probabilities = probabilities.sigmoid() if self.use_focal_loss else probabilities.softmax(-1)
        prediction_boxes = outputs["pred_boxes"].flatten(0, 1)
        target_ids = torch.cat([target["labels"] for target in targets])
        target_boxes = torch.cat([target["boxes"] for target in targets])
        if target_boxes.shape[-1] != 5:
            raise ValueError(f"RiO OBB matcher requires target shape (N, 5), received {target_boxes.shape}.")
        if not torch.isfinite(target_boxes).all():
            invalid = int((~torch.isfinite(target_boxes)).sum())
            raise ValueError(f"RiO OBB matcher received target boxes containing {invalid} NaN or Inf values.")
        if self.use_focal_loss:
            probabilities = probabilities[:, target_ids]
            negative = (1 - self.alpha) * probabilities.pow(self.gamma) * (-(1 - probabilities + 1e-8).log())
            positive = self.alpha * (1 - probabilities).pow(self.gamma) * (-(probabilities + 1e-8).log())
            classification_cost = positive - negative
        else:
            classification_cost = -probabilities[:, target_ids]

        l1_cost = torch.cdist(prediction_boxes, target_boxes, p=1)
        expanded_prediction = prediction_boxes[:, None].expand(-1, len(target_boxes), -1)
        expanded_target = target_boxes[None].expand(len(prediction_boxes), -1, -1)
        gaussian_cost = kld_loss(expanded_prediction, expanded_target, fun="log1p", tau=1.0, sqrt=False)
        cost = self.cost_class * classification_cost + self.cost_bbox * l1_cost + self.cost_kld * gaussian_cost
        if self.cost_hausdorff:
            cost = cost + self.cost_hausdorff * hausdorff_loss(prediction_boxes, target_boxes)
        cost = torch.nan_to_num(cost.view(batch_size, num_queries, -1), nan=1e6, posinf=1e6, neginf=1e6).cpu()
        assignments = [linear_sum_assignment(chunk[index]) for index, chunk in enumerate(cost.split(sizes, -1))]
        indices = [
            (torch.as_tensor(rows, dtype=torch.int64), torch.as_tensor(columns, dtype=torch.int64))
            for rows, columns in assignments
        ]
        if return_topk:
            return {"indices_o2m": self._get_top_k_matches(cost, sizes, int(return_topk), assignments)}
        return {"indices": indices}

    @staticmethod
    def _get_top_k_matches(cost, sizes, k: int, initial):
        all_indices = []
        for iteration in range(k):
            current = (
                [linear_sum_assignment(chunk[index]) for index, chunk in enumerate(cost.split(sizes, -1))]
                if iteration
                else initial
            )
            all_indices.append(
                [
                    (torch.as_tensor(rows, dtype=torch.int64), torch.as_tensor(columns, dtype=torch.int64))
                    for rows, columns in current
                ]
            )
            for batch_index, (chunk, (rows, columns)) in enumerate(zip(cost.split(sizes, -1), current)):
                if len(rows):
                    chunk[batch_index, np.asarray(rows), np.asarray(columns)] = 1e6
        return [
            (
                torch.cat([all_indices[index][batch][0] for index in range(k)]),
                torch.cat([all_indices[index][batch][1] for index in range(k)]),
            )
            for batch in range(len(sizes))
        ]


class RiOOBBCriterion(nn.Module):
    """RiO public baseline focal + direct 5-D L1 + Gaussian KLD criterion."""

    def __init__(
        self,
        matcher: RiOOBBHungarianMatcher,
        weight_dict: dict[str, float],
        losses: tuple[str, ...] | list[str] = ("focal", "l1", "kld"),
        alpha: float = 0.75,
        gamma: float = 2.0,
        num_classes: int = 80,
        use_uni_set: bool = True,
    ) -> None:
        super().__init__()
        self.num_classes = int(num_classes)
        self.matcher = matcher
        self.weight_dict = weight_dict
        self.losses = tuple(losses)
        self.alpha, self.gamma = float(alpha), float(gamma)
        self.use_uni_set = bool(use_uni_set)

    @staticmethod
    def _get_src_permutation_idx(indices):
        batch_index = torch.cat([torch.full_like(source, index) for index, (source, _) in enumerate(indices)])
        source_index = torch.cat([source for source, _ in indices])
        return batch_index, source_index

    def loss_labels_focal(self, outputs, targets, indices, num_boxes) -> dict[str, torch.Tensor]:
        source_logits = outputs["pred_logits"]
        source_index = self._get_src_permutation_idx(indices)
        target_classes_object = torch.cat(
            [target["labels"][target_index] for target, (_, target_index) in zip(targets, indices)]
        )
        target_classes = torch.full(
            source_logits.shape[:2], self.num_classes, dtype=torch.int64, device=source_logits.device
        )
        target_classes[source_index] = target_classes_object
        target = F.one_hot(target_classes, num_classes=self.num_classes + 1)[..., :-1].to(source_logits.dtype)
        loss = torchvision.ops.sigmoid_focal_loss(
            source_logits, target, self.alpha, self.gamma, reduction="none"
        )
        return {"loss_focal": loss.mean(1).sum() * source_logits.shape[1] / num_boxes}

    def _matched_boxes(self, outputs, targets, indices) -> tuple[torch.Tensor, torch.Tensor]:
        source = outputs["pred_boxes"][self._get_src_permutation_idx(indices)]
        target = torch.cat([item["boxes"][index] for item, (_, index) in zip(targets, indices)], dim=0)
        return source, target

    def loss_l1(self, outputs, targets, indices, num_boxes) -> dict[str, torch.Tensor]:
        source, target = self._matched_boxes(outputs, targets, indices)
        return {"loss_l1": F.l1_loss(source, target, reduction="none").sum() / num_boxes}

    def loss_kld(self, outputs, targets, indices, num_boxes) -> dict[str, torch.Tensor]:
        source, target = self._matched_boxes(outputs, targets, indices)
        return {"loss_kld": kld_loss(source, target, fun="log1p", tau=1.0, sqrt=False).sum() / num_boxes}

    def get_loss(self, name, outputs, targets, indices, num_boxes):
        mapping = {"focal": self.loss_labels_focal, "l1": self.loss_l1, "kld": self.loss_kld}
        if name not in mapping:
            raise ValueError(f"Unsupported RiO OBB loss: {name}")
        return mapping[name](outputs, targets, indices, num_boxes)

    @staticmethod
    def _get_union_indices(indices, auxiliary_indices):
        merged = indices
        for auxiliary in auxiliary_indices:
            merged = [
                (torch.cat((left[0], right[0])), torch.cat((left[1], right[1])))
                for left, right in zip(merged, auxiliary)
            ]
        results = []
        for pairs in [torch.stack((source, target), dim=1) for source, target in merged]:
            if not pairs.numel():
                empty = torch.empty(0, dtype=torch.long, device=pairs.device)
                results.append((empty, empty.clone()))
                continue
            unique, counts = torch.unique(pairs, return_counts=True, dim=0)
            unique = unique[torch.argsort(counts, descending=True)]
            chosen = {}
            for source, target in unique.tolist():
                chosen.setdefault(source, target)
            rows = torch.tensor(tuple(chosen), dtype=torch.long, device=pairs.device)
            columns = torch.tensor(tuple(chosen.values()), dtype=torch.long, device=pairs.device)
            results.append((rows, columns))
        return results

    @staticmethod
    def get_cdn_matched_indices(metadata, targets):
        positive_indices, groups = metadata["dn_positive_idx"], metadata["dn_num_group"]
        device = targets[0]["labels"].device
        matches = []
        for positive, target in zip(positive_indices, targets):
            count = len(target["labels"])
            target_index = torch.arange(count, dtype=torch.int64, device=device).tile(groups)
            matches.append((positive, target_index))
        return matches

    def _normalizer(self, count: int, device: torch.device) -> float:
        value = torch.tensor([count], dtype=torch.float, device=device)
        if is_dist_available_and_initialized():
            torch.distributed.all_reduce(value)
        return torch.clamp(value / get_world_size(), min=1).item()

    def _weighted_losses(self, output, targets, indices, num_boxes) -> dict[str, torch.Tensor]:
        result = {}
        for name in self.losses:
            values = self.get_loss(name, output, targets, indices, num_boxes)
            result.update({key: value * self.weight_dict[key] for key, value in values.items()})
        return result

    def forward(self, outputs: dict, targets: list[dict], **kwargs) -> dict[str, torch.Tensor]:
        """Match main/auxiliary queries, apply union regression supervision, and add DN losses."""
        core = {"pred_logits": outputs["pred_logits"], "pred_boxes": outputs["pred_boxes"]}
        indices = self.matcher(core, targets)["indices"]
        device = outputs["pred_logits"].device
        num_boxes = self._normalizer(sum(len(target["labels"]) for target in targets), device)
        union_indices, union_boxes = indices, num_boxes
        cached_auxiliary, cached_encoder, all_auxiliary = [], [], []

        for auxiliary in outputs.get("aux_outputs", []):
            matched = self.matcher(auxiliary, targets)["indices"]
            cached_auxiliary.append(matched)
            all_auxiliary.append(matched)
        encoder_targets = targets
        class_agnostic = bool(outputs.get("enc_meta", {}).get("class_agnostic", False))
        if class_agnostic:
            encoder_targets = copy.deepcopy(targets)
            for target in encoder_targets:
                target["labels"] = torch.zeros_like(target["labels"])
        for auxiliary in outputs.get("enc_aux_outputs", []):
            # An agnostic encoder has one logit channel, so its labels must be
            # remapped before matching as well as before focal supervision.
            matched = self.matcher(auxiliary, encoder_targets)["indices"]
            cached_encoder.append(matched)
            all_auxiliary.append(matched)
        if all_auxiliary:
            union_indices = self._get_union_indices(indices, all_auxiliary)
            union_boxes = self._normalizer(sum(len(source) for source, _ in union_indices), device)

        losses = {}
        for name in self.losses:
            use_union = self.use_uni_set and name in {"l1", "kld"}
            current_indices, current_count = (union_indices, union_boxes) if use_union else (indices, num_boxes)
            values = self.get_loss(name, outputs, targets, current_indices, current_count)
            losses.update({key: value * self.weight_dict[key] for key, value in values.items()})

        for index, auxiliary in enumerate(outputs.get("aux_outputs", [])):
            for name in self.losses:
                use_union = self.use_uni_set and name in {"l1", "kld"}
                current_indices = union_indices if use_union else cached_auxiliary[index]
                current_count = union_boxes if use_union else num_boxes
                values = self.get_loss(name, auxiliary, targets, current_indices, current_count)
                losses.update(
                    {f"{key}_aux_{index}": value * self.weight_dict[key] for key, value in values.items()}
                )

        original_num_classes = self.num_classes
        if class_agnostic:
            self.num_classes = 1
        for index, auxiliary in enumerate(outputs.get("enc_aux_outputs", [])):
            for name in self.losses:
                use_union = self.use_uni_set and name in {"l1", "kld"}
                current_indices = union_indices if use_union else cached_encoder[index]
                current_count = union_boxes if use_union else num_boxes
                values = self.get_loss(name, auxiliary, encoder_targets, current_indices, current_count)
                losses.update(
                    {f"{key}_enc_{index}": value * self.weight_dict[key] for key, value in values.items()}
                )
        self.num_classes = original_num_classes

        if "dn_outputs" in outputs:
            dn_indices = self.get_cdn_matched_indices(outputs["dn_meta"], targets)
            dn_boxes = max(num_boxes * outputs["dn_meta"]["dn_num_group"], 1)
            for index, auxiliary in enumerate(outputs["dn_outputs"]):
                values = self._weighted_losses(auxiliary, targets, dn_indices, dn_boxes)
                losses.update({f"{key}_dn_{index}": value for key, value in values.items()})
        return {key: torch.nan_to_num(value, nan=0.0, posinf=1e4, neginf=-1e4) for key, value in losses.items()}
