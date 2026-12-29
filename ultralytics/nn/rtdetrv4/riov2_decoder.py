"""RiO-DETRv2 OBB transformer, adapted from RicePasteM/RiO-DETRv2 (AGPL-3.0).

Retains the published decoder parameter names and the object-aligned boundary and angle refinement.
See NOTICE-RiO-DETRv2 for upstream attribution.
"""

from __future__ import annotations

import copy
import math
from collections import OrderedDict

import torch
import torch.nn.functional as F
from torch import nn
from torch.nn import init

from .dfine_decoder import MLP
from .dfine_utils import regression_head_forward, weighting_function
from .ops import bias_init_with_prob, deformable_attention_core_func_v2, get_activation, inverse_sigmoid
from .riov2_geometry import decode_angle_residual, distance_to_obb

class _RotatedMSDeformableAttention(nn.Module):
    """Multi-scale deformable cross-attention conditioned on ``(cx, cy, w, h, angle/pi)``."""

    def __init__(
        self,
        embed_dim: int = 256,
        num_heads: int = 8,
        num_levels: int = 3,
        num_points: int | list[int] = 4,
        method: str = "default",
        offset_scale: float = 0.5,
    ) -> None:
        super().__init__()
        self.embed_dim = int(embed_dim)
        self.num_heads = int(num_heads)
        self.num_levels = int(num_levels)
        self.offset_scale = float(offset_scale)
        self.num_points_list = list(num_points) if isinstance(num_points, list) else [int(num_points)] * num_levels
        if len(self.num_points_list) != self.num_levels:
            raise ValueError("num_points must provide one entry per feature level.")

        num_points_scale = [1 / count for count in self.num_points_list for _ in range(count)]
        self.register_buffer("num_points_scale", torch.tensor(num_points_scale, dtype=torch.float32))
        self.total_points = self.num_heads * sum(self.num_points_list)
        self.method = method
        self.head_dim = self.embed_dim // self.num_heads
        if self.head_dim * self.num_heads != self.embed_dim:
            raise ValueError("embed_dim must be divisible by num_heads.")

        self.sampling_offsets = nn.Linear(self.embed_dim, self.total_points * 2)
        self.attention_weights = nn.Linear(self.embed_dim, self.total_points)
        self.value_proj = nn.Linear(self.embed_dim, self.embed_dim)
        self.output_proj = nn.Linear(self.embed_dim, self.embed_dim)
        self._reset_parameters()

        if method == "discrete":
            for parameter in self.sampling_offsets.parameters():
                parameter.requires_grad = False

    def _reset_parameters(self) -> None:
        init.constant_(self.sampling_offsets.weight, 0)
        thetas = torch.arange(self.num_heads, dtype=torch.float32) * (2.0 * math.pi / self.num_heads)
        grid_init = torch.stack((thetas.cos(), thetas.sin()), -1)
        grid_init = grid_init / grid_init.abs().max(-1, keepdim=True).values
        grid_init = grid_init.reshape(self.num_heads, 1, 2).tile((1, sum(self.num_points_list), 1))
        scaling = torch.cat([torch.arange(1, count + 1) for count in self.num_points_list]).reshape(1, -1, 1)
        self.sampling_offsets.bias.data[...] = (grid_init * scaling).flatten()

        init.constant_(self.attention_weights.weight, 0)
        init.constant_(self.attention_weights.bias, 0)
        init.xavier_uniform_(self.value_proj.weight)
        init.constant_(self.value_proj.bias, 0)
        init.xavier_uniform_(self.output_proj.weight)
        init.constant_(self.output_proj.bias, 0)

    def forward(
        self,
        query: torch.Tensor,
        reference_points: torch.Tensor,
        value: torch.Tensor,
        value_spatial_shapes: list[list[int]],
        value_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        batch_size, query_length = query.shape[:2]
        value_length = value.shape[1]
        value = self.value_proj(value)
        if value_mask is not None:
            value = value * value_mask.to(value.dtype).unsqueeze(-1)
        value = value.reshape(batch_size, value_length, self.num_heads, self.head_dim)

        offsets = self.sampling_offsets(query).reshape(
            batch_size, query_length, self.num_heads, sum(self.num_points_list), 2
        )
        weights = self.attention_weights(query).reshape(
            batch_size, query_length, self.num_heads, sum(self.num_points_list)
        )
        weights = F.softmax(weights, dim=-1)

        # Each decoder reference is shared over the pyramid levels, then expanded
        # to the number of sampling points assigned to each level.
        reference_points = reference_points.expand(-1, -1, self.num_levels, -1)
        expanded = []
        for level, count in enumerate(self.num_points_list):
            expanded.append(reference_points[:, :, level : level + 1].unsqueeze(2).repeat(1, 1, 1, count, 1))
        expanded_refs = torch.cat(expanded, dim=3)

        point_scale = self.num_points_scale.to(device=query.device, dtype=query.dtype).view(1, 1, 1, -1, 1)
        angle = (expanded_refs[..., 4:] * math.pi).expand(-1, -1, self.num_heads, -1, -1)
        # The second half of the heads sample using the orthogonal reference axis.
        orthogonal = (torch.arange(self.num_heads, device=angle.device) >= self.num_heads // 2) * (math.pi / 2)
        angle = angle + orthogonal.to(angle.dtype).view(1, 1, -1, 1, 1)
        cosine, sine = angle.cos(), angle.sin()
        width, height = (expanded_refs[..., 2:4] * self.offset_scale).split(1, dim=-1)
        rotated_extent = torch.cat((cosine * width - sine * height, sine * width + cosine * height), dim=-1)
        sampling_locations = expanded_refs[..., :2] + offsets * point_scale * rotated_extent

        output = deformable_attention_core_func_v2(
            value,
            value_spatial_shapes,
            sampling_locations.to(value.dtype),
            weights,
            self.num_points_list,
            method=self.method,
            value_shape="reshape",
        )
        return self.output_proj(output)


class _TransformerDecoderLayer(nn.Module):
    """One self-attention, rotated cross-attention, and FFN decoder layer."""

    def __init__(
        self,
        d_model: int,
        n_head: int,
        dim_feedforward: int,
        dropout: float,
        activation: str,
        n_levels: int,
        n_points: int | list[int],
        cross_attn_method: str,
    ) -> None:
        super().__init__()
        self.self_attn = nn.MultiheadAttention(d_model, n_head, dropout=dropout, batch_first=True)
        self.dropout1, self.dropout2 = nn.Dropout(dropout), nn.Dropout(dropout)
        self.norm1, self.norm2 = nn.LayerNorm(d_model), nn.LayerNorm(d_model)
        self.cross_attn = _RotatedMSDeformableAttention(
            d_model, n_head, n_levels, n_points, method=cross_attn_method
        )
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.activation = get_activation(activation)
        self.dropout3, self.dropout4 = nn.Dropout(dropout), nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model)
        self.norm3 = nn.LayerNorm(d_model)
        init.xavier_uniform_(self.linear1.weight)
        init.xavier_uniform_(self.linear2.weight)

    @staticmethod
    def _with_pos_embed(tensor: torch.Tensor, position: torch.Tensor | None) -> torch.Tensor:
        return tensor if position is None else tensor + position

    def forward(
        self,
        target: torch.Tensor,
        reference_points: torch.Tensor,
        memory: torch.Tensor,
        memory_spatial_shapes: list[list[int]],
        attn_mask: torch.Tensor | None = None,
        memory_mask: torch.Tensor | None = None,
        query_pos_embed: torch.Tensor | None = None,
    ) -> torch.Tensor:
        query = key = self._with_pos_embed(target, query_pos_embed)
        update, _ = self.self_attn(query, key, value=target, attn_mask=attn_mask)
        target = self.norm1(target + self.dropout1(update))
        update = self.cross_attn(
            self._with_pos_embed(target, query_pos_embed),
            reference_points,
            memory,
            memory_spatial_shapes,
            memory_mask,
        )
        target = self.norm2(target + self.dropout2(update))
        update = self.linear2(self.dropout3(self.activation(self.linear1(target))))
        return self.norm3(target + self.dropout4(update))


def get_contrastive_denoising_training_group_obb(
    targets: list[dict[str, torch.Tensor]] | None,
    num_classes: int,
    num_queries: int,
    class_embed: nn.Embedding,
    num_denoising: int = 100,
    label_noise_ratio: float = 0.5,
    box_noise_scale: float = 1.0,
):
    """Build RiO's contrastive denoising queries for five-parameter OBB targets.

    Bound the DN budget for dense images and perturb xywh while keeping the angle fixed.
    """
    if num_denoising <= 0 or not targets:
        return None, None, None, None
    device = targets[0]["labels"].device
    target_indices = [
        torch.randperm(count, device=device)[:num_denoising]
        if count > num_denoising
        else torch.arange(count, device=device)
        for count in (len(target["labels"]) for target in targets)
    ]
    num_gts = [indices.numel() for indices in target_indices]
    max_gt_num = max(num_gts)
    if max_gt_num == 0:
        return None, None, None, None

    dtype = torch.float32
    num_group = max(num_denoising // max_gt_num, 1)
    batch_size = len(num_gts)
    query_class = torch.full((batch_size, max_gt_num), num_classes, dtype=torch.int32, device=device)
    query_box = torch.zeros((batch_size, max_gt_num, 5), device=device, dtype=dtype)
    pad_mask = torch.zeros((batch_size, max_gt_num), dtype=torch.bool, device=device)
    for batch_index, (target, indices) in enumerate(zip(targets, target_indices)):
        count = indices.numel()
        query_class[batch_index, :count] = target["labels"][indices].to(query_class.dtype)
        query_box[batch_index, :count] = target["boxes"][indices].to(query_box.dtype)
        pad_mask[batch_index, :count] = True

    query_class = query_class.tile((1, 2 * num_group))
    query_box = query_box.tile((1, 2 * num_group, 1))
    pad_mask = pad_mask.tile((1, 2 * num_group))
    negative_mask = torch.zeros((batch_size, max_gt_num * 2, 1), device=device, dtype=dtype)
    negative_mask[:, max_gt_num:] = 1
    negative_mask = negative_mask.tile((1, num_group, 1))
    positive_mask = (1 - negative_mask).squeeze(-1).bool() & pad_mask
    positive_index = torch.nonzero(positive_mask)[:, 1]
    positive_index = torch.split(positive_index, [count * num_group for count in num_gts])
    denoising_queries = max_gt_num * 2 * num_group

    if label_noise_ratio > 0:
        change = torch.rand_like(query_class, dtype=torch.float) < label_noise_ratio * 0.5
        random_labels = torch.randint_like(query_class, 0, num_classes)
        query_class = torch.where(change & pad_mask, random_labels, query_class)

    if box_noise_scale > 0:
        wh = query_box[..., 2:4]
        scale = torch.cat((wh, wh, torch.zeros_like(wh[..., :1])), dim=-1)
        sign = torch.randint_like(query_box, 0, 2) * 2.0 - 1.0
        random_part = torch.rand_like(query_box)
        random_part = (random_part + 1.0) * negative_mask + random_part * (1 - negative_mask)
        query_box = (query_box + sign * random_part * scale * box_noise_scale / 2).clamp(1e-6, 1 - 1e-6)

    query_box_unact = inverse_sigmoid(query_box, eps=1e-8)
    query_logits = class_embed(query_class)
    target_size = denoising_queries + num_queries
    attn_mask = torch.zeros((target_size, target_size), dtype=torch.bool, device=device)
    attn_mask[denoising_queries:, :denoising_queries] = True
    group_width = max_gt_num * 2
    for group in range(num_group):
        start, end = group_width * group, group_width * (group + 1)
        attn_mask[start:end, :start] = True
        attn_mask[start:end, end:denoising_queries] = True

    metadata = {
        "dn_positive_idx": positive_index,
        "dn_target_idx": [indices.repeat(num_group) for indices in target_indices],
        "dn_num_split": [denoising_queries, num_queries],
    }
    return query_logits, query_box_unact, attn_mask, metadata


class RiOv2QueryPosition(nn.Module):
    """Encode xywh with the published sine/cosine ordering (y, x, w, h)."""

    def __init__(self, hidden_dim: int):
        super().__init__()
        self.num_feats = hidden_dim // 2
        self.ref_point_head = MLP(hidden_dim * 2, hidden_dim, hidden_dim, 2, act="relu")
        for layer in self.ref_point_head.layers:
            init.xavier_uniform_(layer.weight)

    def forward(self, refs: torch.Tensor) -> torch.Tensor:
        dim = torch.arange(self.num_feats, device=refs.device, dtype=torch.float32)
        frequency = 10000 ** (2 * torch.floor(dim / 2) / self.num_feats)
        phase = refs[..., [1, 0, 2, 3]].unsqueeze(-1) * (2 * math.pi) / frequency
        position = torch.stack((phase[..., ::2].sin(), phase[..., 1::2].cos()), dim=-1).flatten(2)
        return regression_head_forward(self.ref_point_head, position)


class RiOv2BoundaryQuality(nn.Module):
    """Predict a score correction from each edge distribution's top four bins and their mean."""

    def __init__(self, reg_max: int):
        super().__init__()
        self.reg_max = reg_max
        self.reg_conf = MLP(20, 64, 1, 2, act="relu")
        init.zeros_(self.reg_conf.layers[-1].weight)
        init.zeros_(self.reg_conf.layers[-1].bias)

    def forward(self, scores: torch.Tensor, corners: torch.Tensor) -> torch.Tensor:
        probabilities = corners.unflatten(-1, (4, self.reg_max + 1)).float().softmax(-1)
        top = probabilities.topk(4, dim=-1).values
        stats = torch.cat((top, top.mean(-1, keepdim=True)), dim=-1).flatten(-2)
        return scores.float() + regression_head_forward(self.reg_conf, stats).float()


class RiOv2AngleQuality(nn.Module):
    """Correct the final score using angle entropy at every layer and the box aspect ratio."""

    def __init__(self, num_layers: int):
        super().__init__()
        self.angle_conf = MLP(num_layers + 1, 16, 1, 2, act="relu")
        init.zeros_(self.angle_conf.layers[-1].weight)
        init.zeros_(self.angle_conf.layers[-1].bias)

    def forward(self, scores: torch.Tensor, entropies: list[torch.Tensor], boxes: torch.Tensor) -> torch.Tensor:
        sides = boxes[..., 2:4].detach().clamp_min(1e-6)
        anisotropy = 1 - sides.amin(-1, keepdim=True) / sides.amax(-1, keepdim=True)
        return scores + regression_head_forward(self.angle_conf, torch.cat([*entropies, anisotropy], dim=-1))


class RiOv2Refinement(nn.Module):
    """Progressively refine the four edges and the angle in the reference implementation's order."""

    def __init__(self, hidden_dim: int, num_layers: int, num_points: tuple[int, ...], feedforward: int, reg_max: int):
        super().__init__()
        layer = _TransformerDecoderLayer(
            hidden_dim, 8, feedforward, 0.0, "relu", len(num_points), list(num_points), "default"
        )
        self.layers = nn.ModuleList(copy.deepcopy(layer) for _ in range(num_layers))
        self.lqe_layers = nn.ModuleList(RiOv2BoundaryQuality(reg_max) for _ in range(num_layers))
        self.angle_lqe = RiOv2AngleQuality(num_layers)
        self.angle_ranges = tuple(0.5 / 1.5**index for index in range(num_layers))
        self.reg_max = reg_max

    def forward(self, content, refs, memory, shapes, attn_mask, head, project):
        output = content
        detached_output = corners = 0
        entropies, outputs = [], []
        for index, layer in enumerate(self.layers):
            position = head.query_pos_head(refs).to(output.dtype)
            output = layer(output, refs.unsqueeze(2), memory, shapes, attn_mask, query_pos_embed=position)
            reference_angle = refs[..., 4:5]
            angle_logits = regression_head_forward(head.dec_angle_head[index], output).float()
            log_prob = angle_logits.detach().log_softmax(-1)
            entropies.append(-(log_prob.exp() * log_prob).sum(dim=-1, keepdim=True) / math.log(head.angle_bins))
            circular = index == 0
            angle_range = self.angle_ranges[index]
            angle = (reference_angle + decode_angle_residual(angle_logits, circular, angle_range)).remainder(1.0)
            if index == 0:
                pre_delta = regression_head_forward(head.pre_bbox_head, output).float()
                pre_xywh = (pre_delta + inverse_sigmoid(refs[..., :4])).sigmoid()
                pre_boxes = torch.cat((pre_xywh.clamp(1e-6, 1 - 1e-6), angle), dim=-1)
                initial_box = pre_boxes.detach()
                pre_output = {"pred_boxes": pre_boxes, "pred_logits": head.dec_score_head[0](output)}

            corners = corners + regression_head_forward(head.dec_bbox_head[index], output + detached_output).float()
            with torch.autocast(device_type=output.device.type, enabled=False):
                distance = F.linear(corners.unflatten(-1, (4, self.reg_max + 1)).softmax(-1), project.float())
            boxes = distance_to_obb(initial_box, distance, angle, head.reg_scale.float())
            refs = boxes.detach()
            detached_output = output.detach()
            if self.training or index == len(self.layers) - 1:
                logits = self.lqe_layers[index](head.dec_score_head[index](output), corners)
                if index == len(self.layers) - 1:
                    logits = self.angle_lqe(logits, entropies, boxes)
                outputs.append({
                    "pred_boxes": boxes,
                    "pred_logits": logits,
                    "pred_corners": corners,
                    "ref_points": initial_box,
                    "pred_angle_logits": angle_logits,
                    "ref_angles": reference_angle,
                    "angle_circular": circular,
                    "angle_max_residual": angle_range,
                })
        return outputs, pre_output


class RiOv2Transformer(nn.Module):
    """RiO-DETRv2 decoder with the published state-dict layout and multi-level feature inputs."""

    reg_max = 32
    angle_bins = 36

    def __init__(
        self, nc: int, hidden_dim: int, num_queries: int, num_denoising: int,
        num_layers: int, num_points: tuple[int, ...], feedforward: int, reg_scale: float,
    ):
        super().__init__()
        self.num_classes = nc
        self.hidden_dim = hidden_dim
        self.num_queries = num_queries
        self.num_denoising = num_denoising
        self.register_buffer("up", torch.tensor([0.5]))
        self.register_buffer("reg_scale", torch.tensor([reg_scale], dtype=torch.float32))
        self.input_proj = nn.ModuleList(
            nn.Sequential(OrderedDict((
                ("conv", nn.Conv2d(hidden_dim, hidden_dim, 1, bias=False)),
                ("norm", nn.BatchNorm2d(hidden_dim)),
            )))
            for _ in num_points
        )
        for projection in self.input_proj:
            init.xavier_uniform_(projection.conv.weight)
        self.decoder = RiOv2Refinement(hidden_dim, num_layers, num_points, feedforward, self.reg_max)
        self.query_pos_head = RiOv2QueryPosition(hidden_dim)
        self.tgt_embed = nn.Embedding(num_queries, hidden_dim)
        init.xavier_uniform_(self.tgt_embed.weight)
        if num_denoising:
            self.denoising_class_embed = nn.Embedding(nc + 1, hidden_dim, padding_idx=nc)
            init.normal_(self.denoising_class_embed.weight[:-1])
        self.enc_output = nn.Sequential(OrderedDict((
            ("proj", nn.Linear(hidden_dim, hidden_dim)),
            ("norm", nn.LayerNorm(hidden_dim)),
        )))
        init.xavier_uniform_(self.enc_output.proj.weight)
        self.enc_score_head = nn.Linear(hidden_dim, nc)
        self.enc_bbox_head = MLP(hidden_dim, hidden_dim, 5, 3, act="relu")
        self.pre_bbox_head = MLP(hidden_dim, hidden_dim, 4, 3, act="relu")
        self.dec_score_head = nn.ModuleList(nn.Linear(hidden_dim, nc) for _ in range(num_layers))
        self.dec_bbox_head = nn.ModuleList(
            MLP(hidden_dim, hidden_dim, 4 * (self.reg_max + 1), 3, act="relu") for _ in range(num_layers)
        )
        self.dec_angle_head = nn.ModuleList(
            MLP(hidden_dim, hidden_dim, self.angle_bins, 3, act="relu") for _ in range(num_layers)
        )
        for head in (self.enc_score_head, *self.dec_score_head):
            init.constant_(head.bias, bias_init_with_prob(0.01))
        for head in (self.enc_bbox_head, self.pre_bbox_head, *self.dec_bbox_head, *self.dec_angle_head):
            init.zeros_(head.layers[-1].weight)
            init.zeros_(head.layers[-1].bias)

    @staticmethod
    def _anchors(shapes, device):
        anchors = []
        for level, (height, width) in enumerate(shapes):
            y, x = torch.meshgrid(
                torch.arange(height, device=device, dtype=torch.float32),
                torch.arange(width, device=device, dtype=torch.float32), indexing="ij",
            )
            center = torch.stack(((x + 0.5) / width, (y + 0.5) / height), dim=-1)
            size = torch.full_like(center, 0.05 * 2**level)
            anchors.append(torch.cat((center, size), dim=-1).reshape(1, -1, 4))
        anchors = torch.cat(anchors, dim=1)
        valid = ((anchors > 0.01) & (anchors < 0.99)).all(dim=-1, keepdim=True)
        anchors = torch.where(valid, inverse_sigmoid(anchors), torch.inf)
        return F.pad(anchors, (0, 1)), valid

    def forward(self, features, targets=None):
        projected = [layer(feature) for layer, feature in zip(self.input_proj, features)]
        shapes = [feature.shape[-2:] for feature in projected]
        memory = torch.cat([feature.flatten(2).transpose(1, 2) for feature in projected], dim=1)
        anchors, valid = self._anchors(shapes, memory.device)
        encoded = self.enc_output(memory * valid.to(memory.dtype))
        scores = self.enc_score_head(encoded)
        boxes = (regression_head_forward(self.enc_bbox_head, encoded).float() + anchors).clamp(-20, 20).sigmoid()
        num_queries = min(self.num_queries, encoded.shape[1])
        indices = scores.amax(-1).topk(num_queries, dim=1).indices
        top_boxes = boxes.gather(1, indices[..., None].expand(-1, -1, 5))
        content = self.tgt_embed.weight[:num_queries].unsqueeze(0).expand(memory.shape[0], -1, -1)
        refs = top_boxes.detach()
        mask = dn_meta = None
        if self.training and self.num_denoising:
            dn_content, dn_refs, mask, dn_meta = get_contrastive_denoising_training_group_obb(
                targets, self.num_classes, num_queries, self.denoising_class_embed, self.num_denoising,
            )
            if dn_meta is not None:
                content = torch.cat((dn_content, content), dim=1)
                refs = torch.cat((dn_refs.sigmoid(), refs), dim=1)
            else:
                # Keep the class embedding in the graph when an entire local batch has no objects.
                content = content + self.denoising_class_embed.weight[0, 0] * 0
        project = weighting_function(self.reg_max, self.up.float(), self.reg_scale.float())
        outputs, pre = self.decoder(content, refs, memory, shapes, mask, self, project)
        if not self.training:
            return {"pred_boxes": outputs[-1]["pred_boxes"], "pred_logits": outputs[-1]["pred_logits"]}

        dn_outputs = []
        if dn_meta is not None:
            count = dn_meta["dn_num_split"][0]
            for output in [*outputs, pre]:
                split = dict(output)
                for key, value in output.items():
                    if isinstance(value, torch.Tensor):
                        split[key], output[key] = value.split((count, num_queries), dim=1)
                dn_outputs.append(split)
        result = dict(outputs[-1])
        result.update(
            aux_outputs=outputs[:-1], pre_outputs=pre,
            enc_aux_outputs=[{"pred_boxes": top_boxes, "pred_logits": scores.gather(
                1, indices[..., None].expand(-1, -1, self.num_classes)
            )}],
            up=self.up, reg_scale=self.reg_scale,
        )
        if dn_outputs:
            result.update(dn_outputs=dn_outputs[:-1], dn_pre_outputs=dn_outputs[-1], dn_meta=dn_meta)
        return result
