"""
Group-DETR instance segmentation, adapted from Intellindust-AI-Lab/GTR (MIT).

The decoder reuses EdgeCrafter/D-FINE's deformable attention, FDR and mask primitives.
"""

from __future__ import annotations

import copy

import torch
from torch import nn

from ..box_ops import box_cxcywh_to_xyxy, box_xyxy_to_cxcywh
from ..dfine_utils import distance2bbox, weighting_function
from ..ec_decoder import LQE, MLP, Gate, Integral, MSDeformableAttention
from ..ops import bias_init_with_prob, get_activation, inverse_sigmoid
from ..segmentation_head import SegmentationHead


def group_denoising(targets, nc, num_queries, embedding, count, groups):
    """Build contrastive denoising pairs and replicate them for each detection group."""
    sizes = [len(target["labels"]) for target in targets]
    max_gt = max(sizes)
    if not max_gt:
        return None, None, None, None

    device = embedding.weight.device
    repeats = max(1, count // max_gt)
    total_repeats = repeats * groups
    labels = torch.full((len(targets), max_gt), nc, dtype=torch.long, device=device)
    boxes = torch.zeros((len(targets), max_gt, 4), device=device)
    for i, target in enumerate(targets):
        labels[i, : sizes[i]] = target["labels"]
        boxes[i, : sizes[i]] = target["boxes"]

    labels = labels.repeat(1, 2 * total_repeats)
    boxes = boxes.repeat(1, 2 * total_repeats, 1)
    num_dn = boxes.shape[1]
    dn_index = torch.arange(num_dn, device=device)
    negative = (dn_index // max_gt % 2).view(1, -1)
    valid = labels != nc
    positive = (valid & ~negative.bool()).nonzero()[:, 1].split([size * total_repeats for size in sizes])

    noisy = (torch.rand(labels.shape, device=device) < 0.25) & valid
    labels = torch.where(noisy, torch.randint_like(labels, high=nc), labels)
    signs = torch.randint_like(boxes, high=2) * 2 - 1
    offsets = signs * (torch.rand_like(boxes) + negative[..., None]) * boxes[..., 2:].repeat(1, 1, 2) * 0.5
    boxes = box_xyxy_to_cxcywh((box_cxcywh_to_xyxy(boxes) + offsets).clamp(0, 1)).abs()
    attention_mask = torch.zeros((num_dn + num_queries * groups,) * 2, device=device, dtype=torch.bool)
    attention_mask[num_dn:, :num_dn] = True
    block = dn_index // (2 * max_gt)
    attention_mask[:num_dn, :num_dn] = block[:, None] != block[None, :]
    meta = {
        "dn_positive_idx": positive,
        "dn_num_group": repeats,
        "dn_group_detr": groups,
        "dn_num_split": [num_dn, num_queries * groups],
    }
    return embedding(labels), inverse_sigmoid(boxes), attention_mask, meta


class GTRDecoderLayer(nn.Module):
    """Group-wise self-attention followed by multi-scale deformable cross-attention and an FFN."""

    def __init__(self, width, heads, feedforward, points, groups, activation, dropout):
        super().__init__()
        self.groups = groups
        self.self_attn = nn.MultiheadAttention(width, heads, dropout=dropout, batch_first=True)
        self.norm1 = nn.LayerNorm(width)
        self.cross_attn = MSDeformableAttention(width, heads, len(points), list(points))
        self.gateway = Gate(width)
        self.linear1 = nn.Linear(width, feedforward)
        self.activation = get_activation(activation)
        self.linear2 = nn.Linear(feedforward, width)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.dropout3 = nn.Dropout(dropout)
        self.dropout4 = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(width)

    def forward(self, target, reference, value, shapes, pos, mask, num_dn):
        q = target + pos
        if self.training and self.groups > 1:
            q_det = torch.cat(q[:, num_dn:].chunk(self.groups, dim=1), dim=0)
            v_det = torch.cat(target[:, num_dn:].chunk(self.groups, dim=1), dim=0)
            attended = self.self_attn(q_det, q_det, v_det, need_weights=False)[0]
            attended = torch.cat(attended.chunk(self.groups, dim=0), dim=1)
            if num_dn:
                q_dn = q[:, :num_dn]
                dn = self.self_attn(
                    q_dn, q_dn, target[:, :num_dn], attn_mask=mask[:num_dn, :num_dn], need_weights=False
                )[0]
                attended = torch.cat((dn, attended), dim=1)
        else:
            attended = self.self_attn(q, q, target, attn_mask=mask, need_weights=False)[0]
        target = self.norm1(target + self.dropout1(attended))
        target = self.gateway(target, self.dropout2(self.cross_attn(target + pos, reference, value, shapes)))
        ffn = self.linear2(self.dropout3(self.activation(self.linear1(target))))
        return self.norm2((target + self.dropout4(ffn)).clamp(-65504, 65504))


class GTRQueryDecoder(nn.Module):
    """Iterative FDR box refinement and per-layer query-to-pixel mask prediction."""

    def __init__(self, layer, width, layers, reg_max, activation, mask_stride):
        super().__init__()
        self.layers = nn.ModuleList(copy.deepcopy(layer) for _ in range(layers))
        self.lqe_layers = nn.ModuleList(LQE(4, 64, 2, reg_max, act=activation) for _ in range(layers))
        self.segmentation_head = SegmentationHead(width, layers, downsample_ratio=mask_stride)

    def forward(self, target, anchors, value, shapes, heads, mask, num_dn, spatial):
        project = weighting_function(heads.reg_max, heads.up, heads.reg_scale)
        reference = anchors.sigmoid()
        pos = heads.query_pos_head(reference).clamp(-10, 10)
        residual, previous = 0, 0
        layer_outputs, query_features = [], []
        for i, layer in enumerate(self.layers):
            target = layer(target, reference.unsqueeze(2), value, shapes, pos, mask, num_dn)
            if i == 0:
                pre_boxes = (heads.pre_bbox_head(target) + inverse_sigmoid(reference)).sigmoid()
                pre_logits = heads.dec_score_head[0](target)
                initial = pre_boxes.detach()
            corners = heads.dec_bbox_head[i](target + residual) + previous
            boxes = distance2bbox(initial, heads.integral(corners, project), heads.reg_scale)
            if self.training or i == len(self.layers) - 1:
                logits = self.lqe_layers[i](heads.dec_score_head[i](target), corners)
                layer_outputs.append(
                    {"pred_boxes": boxes, "pred_logits": logits, "pred_corners": corners, "ref_points": initial}
                )
                query_features.append(target)
            previous, residual, reference = corners, target.detach(), boxes.detach()

        image_size = (spatial.shape[-2] * 8, spatial.shape[-1] * 8)
        mask_head = self.segmentation_head
        if self.training:
            masks = mask_head(spatial, query_features, image_size=image_size)
        else:
            masks = mask_head.forward_export(spatial, query_features, image_size=image_size)
        for output, mask_logits in zip(layer_outputs, masks):
            output["pred_masks"] = mask_logits
        pre = {"pred_boxes": pre_boxes, "pred_logits": pre_logits, "pred_masks": masks[0]}
        return layer_outputs, pre


class GTRTransformer(nn.Module):
    """Original GTR instance decoder with independent encoder query heads for Group DETR."""

    def __init__(
        self,
        nc,
        width,
        num_queries,
        num_denoising,
        layers,
        feedforward,
        groups,
        mask_stride,
        heads,
        points,
        reg_max,
        reg_scale,
        activation,
        dropout,
    ):
        super().__init__()
        self.num_classes = nc
        self.num_queries = num_queries
        self.num_denoising = num_denoising
        self.group_detr = groups
        self.nhead = heads
        self.reg_max = reg_max
        self.up = nn.Parameter(torch.tensor([0.5]), requires_grad=False)
        self.reg_scale = nn.Parameter(torch.tensor([float(reg_scale)]), requires_grad=False)
        self.decoder = GTRQueryDecoder(
            GTRDecoderLayer(width, heads, feedforward, points, groups, activation, dropout),
            width,
            layers,
            reg_max,
            activation,
            mask_stride,
        )
        if num_denoising:
            self.denoising_class_embed = nn.Embedding(nc + 1, width, padding_idx=nc)
        self.enc_score_head = nn.Linear(width, nc)
        self.enc_bbox_head = MLP(width, width, 4, 3, act=activation)
        if groups > 1:
            self.enc_score_head.requires_grad_(False)
            self.enc_bbox_head.requires_grad_(False)
            self.enc_score_head_group = nn.ModuleList(nn.Linear(width, nc) for _ in range(groups))
            self.enc_bbox_head_group = nn.ModuleList(MLP(width, width, 4, 3, act=activation) for _ in range(groups))

        self.query_pos_head = MLP(4, width, width, 3, act=activation)
        self.pre_bbox_head = MLP(width, width, 4, 3, act=activation)
        self.integral = Integral(reg_max)
        self.dec_score_head = nn.ModuleList(nn.Linear(width, nc) for _ in range(layers))
        self.dec_bbox_head = nn.ModuleList(
            MLP(width, width, 4 * (reg_max + 1), 3, act=activation) for _ in range(layers)
        )
        for cls in [self.enc_score_head, *self.dec_score_head, *getattr(self, "enc_score_head_group", ())]:
            nn.init.constant_(cls.bias, bias_init_with_prob(0.01))
        for reg in [
            self.enc_bbox_head,
            self.pre_bbox_head,
            *self.dec_bbox_head,
            *getattr(self, "enc_bbox_head_group", ()),
        ]:
            nn.init.zeros_(reg.layers[-1].weight)
            nn.init.zeros_(reg.layers[-1].bias)
        for linear in self.query_pos_head.layers:
            nn.init.xavier_uniform_(linear.weight)

    @staticmethod
    def _anchors(shapes, device):
        """Compute unactivated multilevel grid anchors for the current input size."""
        anchors = []
        for i, (h, w) in enumerate(shapes):
            y, x = torch.meshgrid(torch.arange(h, device=device), torch.arange(w, device=device), indexing="ij")
            center = torch.stack(((x + 0.5) / w, (y + 0.5) / h), dim=-1)
            anchors.append(torch.cat((center, torch.full_like(center, 0.05 * 2**i)), dim=-1).reshape(1, -1, 4))
        anchors = torch.cat(anchors, dim=1)
        valid = ((anchors > 0.01) & (anchors < 0.99)).all(dim=-1, keepdim=True)
        return inverse_sigmoid(anchors).masked_fill(~valid, torch.inf), valid

    def permanently_frozen_parameters(self):
        """Keep FDR constants and unused Group DETR templates out of the optimizer."""
        yield self.up
        yield self.reg_scale
        if self.group_detr > 1:
            yield from self.enc_score_head.parameters()
            yield from self.enc_bbox_head.parameters()

    def forward(self, features, targets=None):
        batch = features[0].shape[0]
        shapes = [x.shape[-2:] for x in features]
        memory = torch.cat([x.flatten(2).transpose(1, 2) for x in features], dim=1)
        value = tuple(x.reshape(batch, self.nhead, -1, h * w) for x, (h, w) in zip(features, shapes))
        anchors, valid = self._anchors(shapes, memory.device)
        anchors = anchors.expand(batch, -1, -1)
        masked_memory = memory * valid.to(memory.dtype)
        num_queries = min(self.num_queries, memory.shape[1])
        groups = self.group_detr if self.training else 1
        if self.group_detr > 1:
            cls_heads, box_heads = self.enc_score_head_group[:groups], self.enc_bbox_head_group[:groups]
        else:
            cls_heads, box_heads = [self.enc_score_head], [self.enc_bbox_head]
        query_features, query_boxes, enc_logits = [], [], []
        for cls, box in zip(cls_heads, box_heads):
            scores = cls(masked_memory)
            index = scores.amax(-1).topk(num_queries, dim=1).indices.unsqueeze(-1)
            content = masked_memory.gather(1, index.expand(-1, -1, memory.shape[-1]))
            query_features.append(content.detach())
            query_boxes.append(box(content) + anchors.gather(1, index.expand(-1, -1, 4)))
            if self.training:
                enc_logits.append(scores.gather(1, index.expand(-1, -1, scores.shape[-1])))
        query = torch.cat(query_features, dim=1)
        boxes = torch.cat(query_boxes, dim=1)
        reference = boxes.detach()
        mask = meta = None
        if self.training and self.num_denoising and targets is not None:
            dn_query, dn_box, mask, meta = group_denoising(
                targets,
                self.num_classes,
                num_queries,
                self.denoising_class_embed,
                self.num_denoising,
                groups,
            )
            if meta is not None:
                query = torch.cat((dn_query, query), dim=1)
                reference = torch.cat((dn_box, reference), dim=1)
        num_dn = meta["dn_num_split"][0] if meta else 0
        layers, pre = self.decoder(query, reference, value, shapes, self, mask, num_dn, features[0])
        if not self.training:
            return {key: layers[-1][key] for key in ("pred_logits", "pred_boxes", "pred_masks")}

        output = {}
        if meta is not None:
            output["dn_meta"] = meta
            output["dn_outputs"] = [{key: value[:, :num_dn] for key, value in layer.items()} for layer in layers]
            output["dn_pre_outputs"] = {key: value[:, :num_dn] for key, value in pre.items()}
            layers = [{key: value[:, num_dn:] for key, value in layer.items()} for layer in layers]
            pre = {key: value[:, num_dn:] for key, value in pre.items()}
            for layer in output["dn_outputs"]:
                layer["teacher_corners"] = output["dn_outputs"][-1]["pred_corners"]
                layer["teacher_logits"] = output["dn_outputs"][-1]["pred_logits"]
        for layer in layers[:-1]:
            layer["teacher_corners"] = layers[-1]["pred_corners"]
            layer["teacher_logits"] = layers[-1]["pred_logits"]
        output.update(layers[-1])
        output["up"], output["reg_scale"] = self.up, self.reg_scale
        output["aux_outputs"] = layers[:-1]
        output["pre_outputs"] = pre
        output["enc_aux_outputs"] = [{"pred_boxes": boxes.sigmoid(), "pred_logits": torch.cat(enc_logits, dim=1)}]
        output["enc_meta"] = {"class_agnostic": False}
        return output
