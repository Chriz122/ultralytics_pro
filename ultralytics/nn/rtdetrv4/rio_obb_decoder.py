"""RiO-DETR project's released RT-DETRv2-OBB transformer decoder.

This is an Ultralytics adapter of the public OBB baseline in RiO-DETR. The public
repository explicitly omits the paper-only RiO improvements; this module therefore
implements the released five-parameter OBB decoder, not the unreleased full method.

Copyright (c) 2023 lyuwenyu. All Rights Reserved.
Modifications Copyright (c) 2024 The DEIM Authors. All Rights Reserved.
RiO-DETR integration Copyright (c) 2026.
"""

from __future__ import annotations

import copy
import math
from collections import OrderedDict

import torch
import torch.nn.functional as F
from torch import nn
from torch.nn import init

from .ops import bias_init_with_prob, deformable_attention_core_func_v2, get_activation, inverse_sigmoid

__all__ = ("RiOOBBTransformer", "get_contrastive_denoising_training_group_obb")


class _MLP(nn.Module):
    """Small feed-forward network used by the released RiO OBB decoder."""

    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int, num_layers: int, act: str = "relu") -> None:
        super().__init__()
        self.num_layers = int(num_layers)
        hidden = [hidden_dim] * (self.num_layers - 1)
        self.layers = nn.ModuleList(
            nn.Linear(in_dim, out_dim)
            for in_dim, out_dim in zip([input_dim, *hidden], [*hidden, output_dim])
        )
        self.act = get_activation(act)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for index, layer in enumerate(self.layers):
            x = self.act(layer(x)) if index < self.num_layers - 1 else layer(x)
        return x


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

        # Each decoder reference is shared over the three pyramid levels, then expanded
        # to the number of sampling points assigned to each level.
        reference_points = reference_points.expand(-1, -1, self.num_levels, -1)
        expanded = []
        for level, count in enumerate(self.num_points_list):
            expanded.append(reference_points[:, :, level : level + 1].unsqueeze(2).repeat(1, 1, 1, count, 1))
        expanded_refs = torch.cat(expanded, dim=3)

        point_scale = self.num_points_scale.to(device=query.device, dtype=query.dtype).view(1, 1, 1, -1, 1)
        angle = (expanded_refs[..., 4:] * math.pi).expand(-1, -1, self.num_heads, -1, -1)
        cosine, sine = torch.cos(angle), torch.sin(angle)
        rotation = torch.cat((cosine, -sine, sine, cosine), dim=-1).reshape(*angle.shape[:-1], 2, 2)
        wh = (expanded_refs[..., 2:4] * self.offset_scale).expand(-1, -1, self.num_heads, -1, -1)
        rotated_extent = torch.einsum("...ij,...j->...i", rotation, wh)
        sampling_locations = expanded_refs[..., :2] + offsets * point_scale * rotated_extent

        output = deformable_attention_core_func_v2(
            value,
            value_spatial_shapes,
            sampling_locations,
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


class _TransformerDecoderOBB(nn.Module):
    """Iteratively refine all five normalized oriented-box parameters."""

    def __init__(self, hidden_dim: int, decoder_layer: nn.Module, num_layers: int, eval_idx: int = -1) -> None:
        super().__init__()
        if num_layers < 1:
            raise ValueError("RiO OBB decoder requires at least one layer.")
        self.layers = nn.ModuleList(copy.deepcopy(decoder_layer) for _ in range(num_layers))
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.eval_idx = eval_idx if eval_idx >= 0 else num_layers + eval_idx
        if not 0 <= self.eval_idx < num_layers:
            raise ValueError(f"eval_idx must resolve inside [0, {num_layers}), received {eval_idx}.")

    def forward(
        self,
        target: torch.Tensor,
        ref_points_unact: torch.Tensor,
        memory: torch.Tensor,
        memory_spatial_shapes: list[list[int]],
        bbox_head: nn.ModuleList,
        score_head: nn.ModuleList,
        query_pos_head: nn.Module,
        attn_mask: torch.Tensor | None = None,
        memory_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        boxes, logits = [], []
        reference_detached = ref_points_unact.sigmoid()
        reference = reference_detached
        output = target
        for index, layer in enumerate(self.layers):
            position = query_pos_head(reference_detached)
            output = layer(
                output,
                reference_detached.unsqueeze(2),
                memory,
                memory_spatial_shapes,
                attn_mask,
                memory_mask,
                position,
            )
            refined = (bbox_head[index](output) + inverse_sigmoid(reference_detached)).sigmoid()
            if self.training:
                logits.append(score_head[index](output))
                boxes.append(
                    refined
                    if index == 0
                    else (bbox_head[index](output) + inverse_sigmoid(reference)).sigmoid()
                )
            elif index == self.eval_idx:
                logits.append(score_head[index](output))
                boxes.append(refined)
                break
            reference = refined
            reference_detached = refined.detach()
        return torch.stack(boxes), torch.stack(logits)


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

    The released baseline perturbs ``cx, cy, w, h`` but deliberately leaves the
    normalized angle untouched.
    """
    if num_denoising <= 0 or not targets:
        return None, None, None, None
    num_gts = [len(target["labels"]) for target in targets]
    max_gt_num = max(num_gts)
    if max_gt_num == 0:
        return None, None, None, None

    device = targets[0]["labels"].device
    dtype = targets[0]["boxes"].dtype
    num_group = max(num_denoising // max_gt_num, 1)
    batch_size = len(num_gts)
    query_class = torch.full((batch_size, max_gt_num), num_classes, dtype=torch.int32, device=device)
    query_box = torch.zeros((batch_size, max_gt_num, 5), device=device, dtype=dtype)
    pad_mask = torch.zeros((batch_size, max_gt_num), dtype=torch.bool, device=device)
    for batch_index, count in enumerate(num_gts):
        if count:
            query_class[batch_index, :count] = targets[batch_index]["labels"]
            query_box[batch_index, :count] = targets[batch_index]["boxes"]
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
        query_box = (query_box + sign * random_part * scale * box_noise_scale / 2).clamp(1e-8, 1 - 1e-8)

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
        "dn_num_group": num_group,
        "dn_num_split": [denoising_queries, num_queries],
        "num_denoising_groups": num_group,
        "num_denoising_queries": denoising_queries,
    }
    return query_logits, query_box_unact, attn_mask, metadata


class RiOOBBTransformer(nn.Module):
    """Released RiO-DETR project OBB transformer head with normalized ``angle/pi`` regression."""

    def __init__(
        self,
        num_classes: int = 80,
        hidden_dim: int = 256,
        num_queries: int = 300,
        feat_channels: tuple[int, ...] | list[int] = (256, 256, 256),
        feat_strides: tuple[int, ...] | list[int] = (8, 16, 32),
        num_levels: int = 3,
        num_points: int | list[int] = 4,
        nhead: int = 8,
        num_layers: int = 6,
        dim_feedforward: int = 1024,
        dropout: float = 0.0,
        activation: str = "relu",
        num_denoising: int = 100,
        label_noise_ratio: float = 0.5,
        box_noise_scale: float = 1.0,
        learn_query_content: bool = True,
        eval_spatial_size: tuple[int, int] | None = None,
        eval_idx: int = -1,
        eps: float = 1e-2,
        aux_loss: bool = True,
        cross_attn_method: str = "default",
        query_select_method: str = "default",
        mlp_act: str = "relu",
        anchor_aspect_ratio: float = 1.0,
    ) -> None:
        super().__init__()
        feat_channels, feat_strides = list(feat_channels), list(feat_strides)
        if len(feat_channels) > num_levels or len(feat_strides) != len(feat_channels):
            raise ValueError("RiO OBB decoder requires matching feature channels/strides within num_levels.")
        for _ in range(num_levels - len(feat_strides)):
            feat_strides.append(feat_strides[-1] * 2)
        if query_select_method not in {"default", "one2many", "agnostic"}:
            raise ValueError(f"Unsupported query_select_method: {query_select_method}")
        if cross_attn_method not in {"default", "discrete"}:
            raise ValueError(f"Unsupported cross_attn_method: {cross_attn_method}")

        self.hidden_dim = int(hidden_dim)
        self.nhead = int(nhead)
        self.feat_strides = feat_strides
        self.num_levels = int(num_levels)
        self.num_classes = int(num_classes)
        self.num_queries = int(num_queries)
        self.eps = float(eps)
        self.num_layers = int(num_layers)
        self.eval_spatial_size = eval_spatial_size
        self.aux_loss = bool(aux_loss)
        self.anchor_aspect_ratio = float(anchor_aspect_ratio)
        self.cross_attn_method = cross_attn_method
        self.query_select_method = query_select_method
        self._build_input_proj_layer(feat_channels)

        decoder_layer = _TransformerDecoderLayer(
            self.hidden_dim,
            self.nhead,
            dim_feedforward,
            dropout,
            activation,
            self.num_levels,
            num_points,
            cross_attn_method,
        )
        self.decoder = _TransformerDecoderOBB(self.hidden_dim, decoder_layer, self.num_layers, eval_idx)
        self.num_denoising = int(num_denoising)
        self.label_noise_ratio = float(label_noise_ratio)
        self.box_noise_scale = float(box_noise_scale)
        if self.num_denoising > 0:
            self.denoising_class_embed = nn.Embedding(
                self.num_classes + 1, self.hidden_dim, padding_idx=self.num_classes
            )
            init.normal_(self.denoising_class_embed.weight[:-1])

        self.learn_query_content = bool(learn_query_content)
        if self.learn_query_content:
            self.tgt_embed = nn.Embedding(self.num_queries, self.hidden_dim)
        self.query_pos_head = _MLP(5, 2 * self.hidden_dim, self.hidden_dim, 2, act=mlp_act)
        self.enc_output = nn.Sequential(
            OrderedDict(
                (("proj", nn.Linear(self.hidden_dim, self.hidden_dim)), ("norm", nn.LayerNorm(self.hidden_dim)))
            )
        )
        self.enc_score_head = nn.Linear(self.hidden_dim, 1 if query_select_method == "agnostic" else self.num_classes)
        self.enc_bbox_head = _MLP(self.hidden_dim, self.hidden_dim, 5, 3, act=mlp_act)
        self.dec_score_head = nn.ModuleList(
            nn.Linear(self.hidden_dim, self.num_classes) for _ in range(self.num_layers)
        )
        self.dec_bbox_head = nn.ModuleList(
            _MLP(self.hidden_dim, self.hidden_dim, 5, 3, act=mlp_act) for _ in range(self.num_layers)
        )

        if self.eval_spatial_size:
            anchors, valid_mask = self._generate_anchors()
            self.register_buffer("anchors", anchors)
            self.register_buffer("valid_mask", valid_mask)
        self._reset_parameters()

    def _reset_parameters(self) -> None:
        bias = bias_init_with_prob(0.01)
        init.constant_(self.enc_score_head.bias, bias)
        init.constant_(self.enc_bbox_head.layers[-1].weight, 0)
        init.constant_(self.enc_bbox_head.layers[-1].bias, 0)
        for classification, regression in zip(self.dec_score_head, self.dec_bbox_head):
            init.constant_(classification.bias, bias)
            init.constant_(regression.layers[-1].weight, 0)
            init.constant_(regression.layers[-1].bias, 0)
        init.xavier_uniform_(self.enc_output[0].weight)
        if self.learn_query_content:
            init.xavier_uniform_(self.tgt_embed.weight)
        for layer in self.query_pos_head.layers[:2]:
            init.xavier_uniform_(layer.weight)
        for projection in self.input_proj:
            init.xavier_uniform_(projection[0].weight)

    def _build_input_proj_layer(self, feat_channels: list[int]) -> None:
        self.input_proj = nn.ModuleList(
            nn.Sequential(
                OrderedDict(
                    (
                        ("conv", nn.Conv2d(channels, self.hidden_dim, 1, bias=False)),
                        ("norm", nn.BatchNorm2d(self.hidden_dim)),
                    )
                )
            )
            for channels in feat_channels
        )
        in_channels = feat_channels[-1]
        for _ in range(self.num_levels - len(feat_channels)):
            self.input_proj.append(
                nn.Sequential(
                    OrderedDict(
                        (
                            ("conv", nn.Conv2d(in_channels, self.hidden_dim, 3, 2, padding=1, bias=False)),
                            ("norm", nn.BatchNorm2d(self.hidden_dim)),
                        )
                    )
                )
            )
            in_channels = self.hidden_dim

    def _get_encoder_input(self, features: list[torch.Tensor]) -> tuple[torch.Tensor, list[list[int]]]:
        projected = [self.input_proj[index](feature) for index, feature in enumerate(features)]
        for index in range(len(projected), self.num_levels):
            projected.append(self.input_proj[index](features[-1] if index == len(features) else projected[-1]))
        flattened, spatial_shapes = [], []
        for feature in projected:
            _, _, height, width = feature.shape
            flattened.append(feature.flatten(2).permute(0, 2, 1))
            spatial_shapes.append([height, width])
        return torch.cat(flattened, dim=1), spatial_shapes

    def _generate_anchors(
        self,
        spatial_shapes: list[list[int]] | None = None,
        grid_size: float = 0.05,
        dtype: torch.dtype = torch.float32,
        device: torch.device | str = "cpu",
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if spatial_shapes is None:
            spatial_shapes = [
                [int(self.eval_spatial_size[0] / stride), int(self.eval_spatial_size[1] / stride)]
                for stride in self.feat_strides
            ]
        anchors = []
        for level, (height, width) in enumerate(spatial_shapes):
            grid_y, grid_x = torch.meshgrid(
                torch.arange(height, dtype=dtype, device=device),
                torch.arange(width, dtype=dtype, device=device),
                indexing="ij",
            )
            xy = (torch.stack((grid_x, grid_y), dim=-1).unsqueeze(0) + 0.5) / torch.tensor(
                [width, height], dtype=dtype, device=device
            )
            wh = torch.stack(
                (torch.ones_like(grid_x), torch.ones_like(grid_y) * self.anchor_aspect_ratio), dim=-1
            ).unsqueeze(0)
            anchors.append(torch.cat((xy, wh * grid_size * (2.0**level)), dim=-1).reshape(1, height * width, 4))
        anchors = torch.cat(anchors, dim=1)
        valid_mask = ((anchors > self.eps) & (anchors < 1 - self.eps)).all(-1, keepdim=True)
        anchors = torch.where(valid_mask, torch.log(anchors / (1 - anchors)), torch.inf)
        return anchors, valid_mask

    def _select_topk(
        self, memory: torch.Tensor, logits: torch.Tensor, coordinates: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.query_select_method == "default":
            indices = torch.topk(logits.max(-1).values, self.num_queries, dim=-1).indices
        elif self.query_select_method == "one2many":
            indices = torch.topk(logits.flatten(1), self.num_queries, dim=-1).indices // self.num_classes
        else:
            indices = torch.topk(logits.squeeze(-1), self.num_queries, dim=-1).indices
        gather = indices.unsqueeze(-1)
        return (
            memory.gather(1, gather.expand(-1, -1, memory.shape[-1])),
            logits.gather(1, gather.expand(-1, -1, logits.shape[-1])),
            coordinates.gather(1, gather.expand(-1, -1, coordinates.shape[-1])),
        )

    def _get_decoder_input(
        self,
        memory: torch.Tensor,
        spatial_shapes: list[list[int]],
        denoising_logits: torch.Tensor | None = None,
        denoising_bbox_unact: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, list[torch.Tensor], list[torch.Tensor]]:
        if self.training or self.eval_spatial_size is None:
            anchors, valid_mask = self._generate_anchors(spatial_shapes, dtype=memory.dtype, device=memory.device)
        else:
            anchors, valid_mask = self.anchors, self.valid_mask
        output_memory = self.enc_output(memory * valid_mask.to(memory.dtype))
        encoder_logits = self.enc_score_head(output_memory)
        anchors_5d = torch.cat((anchors, torch.zeros_like(anchors[..., :1])), dim=-1)
        encoder_boxes_unact = (self.enc_bbox_head(output_memory) + anchors_5d).clamp(-20, 20)
        topk_memory, topk_logits, topk_boxes_unact = self._select_topk(
            output_memory, encoder_logits, encoder_boxes_unact
        )
        encoder_boxes, encoder_scores = [], []
        if self.training:
            encoder_boxes.append(topk_boxes_unact.sigmoid())
            encoder_scores.append(topk_logits)
        content = (
            self.tgt_embed.weight.unsqueeze(0).expand(memory.shape[0], -1, -1)
            if self.learn_query_content
            else topk_memory.detach()
        )
        topk_boxes_unact = topk_boxes_unact.detach()
        if denoising_bbox_unact is not None:
            topk_boxes_unact = torch.cat((denoising_bbox_unact, topk_boxes_unact), dim=1)
            content = torch.cat((denoising_logits, content), dim=1)
        return content, topk_boxes_unact, encoder_boxes, encoder_scores

    def forward(self, features: list[torch.Tensor], targets: list[dict[str, torch.Tensor]] | None = None) -> dict:
        """Return RiO baseline raw predictions with normalized boxes and ``angle/pi`` in the fifth channel."""
        memory, spatial_shapes = self._get_encoder_input(features)
        if self.training and self.num_denoising > 0:
            dn_logits, dn_boxes, attn_mask, dn_meta = get_contrastive_denoising_training_group_obb(
                targets,
                self.num_classes,
                self.num_queries,
                self.denoising_class_embed,
                self.num_denoising,
                self.label_noise_ratio,
                self.box_noise_scale,
            )
        else:
            dn_logits = dn_boxes = attn_mask = dn_meta = None
        content, references, encoder_boxes, encoder_scores = self._get_decoder_input(
            memory, spatial_shapes, dn_logits, dn_boxes
        )
        output_boxes, output_logits = self.decoder(
            content,
            references,
            memory,
            spatial_shapes,
            self.dec_bbox_head,
            self.dec_score_head,
            self.query_pos_head,
            attn_mask=attn_mask,
        )
        if self.training and dn_meta is not None:
            dn_output_boxes, output_boxes = torch.split(output_boxes, dn_meta["dn_num_split"], dim=2)
            dn_output_logits, output_logits = torch.split(output_logits, dn_meta["dn_num_split"], dim=2)

        output = {"pred_logits": output_logits[-1], "pred_boxes": output_boxes[-1]}
        if self.training and self.aux_loss:
            output["aux_outputs"] = self._set_aux_loss(output_logits[:-1], output_boxes[:-1])
            output["enc_aux_outputs"] = self._set_aux_loss(encoder_scores, encoder_boxes)
            output["enc_meta"] = {"class_agnostic": self.query_select_method == "agnostic"}
            if dn_meta is not None:
                output["dn_outputs"] = self._set_aux_loss(dn_output_logits, dn_output_boxes)
                output["dn_meta"] = dn_meta
        return output

    @staticmethod
    @torch.jit.unused
    def _set_aux_loss(classes, coordinates) -> list[dict[str, torch.Tensor]]:
        return [{"pred_logits": logits, "pred_boxes": boxes} for logits, boxes in zip(classes, coordinates)]
