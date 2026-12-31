# Ultralytics AGPL-3.0
"""Decoder-only tasks. Input projections, encoder, proposals and pixel maps live in the YAML graph."""

from __future__ import annotations

import torch
from torch import nn

from ..modules.transformer import DeformableTransformerDecoderLayer
from ..rtdetrv4.heads import RTDETRv4TaskHead
from ..rtdetrv4.ops import inverse_sigmoid
from .pyramid import box_head, classifier, mlp
from .queries import denoising_queries, sine_embedding


class DINOQueryDecoder(RTDETRv4TaskHead):
    """Decode preselected queries. The YAML repeat count sets the number of iterative refinements."""

    task = "detect"

    def __init__(self, nc, ch, num_queries, num_levels, decoder_layers, num_denoising=100, heads=8, ffn=2048, points=4):
        nn.Module.__init__(self)
        self.segment = self.task == "segment"
        if len(ch) != 1 + int(self.segment):
            raise ValueError("DINOQueryDecoder needs [queries]. MaskDINOQueryDecoder needs [queries, pixels].")
        d = self.hidden_dim = ch[0]
        if min(nc, num_queries, num_levels, decoder_layers, d, heads, ffn, points) <= 0:
            raise ValueError("DINO decoder dimensions and sampling counts must be positive.")
        if d % heads or d % 4 or num_denoising < 0:
            raise ValueError("Use non-negative DN budget and a decoder width divisible by heads and 4.")
        self.nc, self.num_queries = int(nc), int(num_queries)
        self.num_denoising = int(num_denoising)
        self.num_levels = int(num_levels)
        self.max_det = min(self.num_queries, 300)
        self.label_encoder = nn.Embedding(self.nc + 1, d, padding_idx=self.nc)
        self.query_position = mlp(2 * d, d, d, 2)
        self.decoder = nn.ModuleList(
            DeformableTransformerDecoderLayer(d, heads, ffn, n_levels=num_levels, n_points=points)
            for _ in range(decoder_layers)
        )
        self.output_norm = nn.LayerNorm(d)
        self.class_head = classifier(d, self.nc)
        self.box_head = box_head(d)
        if not self.segment:
            self.content = nn.Embedding(self.num_queries, d)

    def convert_to_deploy(self):
        return self.eval()

    def forward_features(self, features):
        return features

    def _initial_queries(self, selected, enc, pixels):
        """DINO takes only the anchor positions from the encoder, and learns query content."""
        content = self.content.weight[None, : selected.shape[1]].expand(selected.shape[0], -1, -1)
        return content, enc["pred_boxes"].detach()

    def _prediction(self, tokens, boxes, pixels):
        return {"pred_logits": self.class_head(tokens), "pred_boxes": boxes}

    def _decode(self, features, targets):
        inputs = self.forward_features(features)
        memory, shapes, selected, proposals = inputs[0]
        enc = dict(proposals)
        pixels = inputs[1] if self.segment else None
        x, refs = self._initial_queries(selected, enc, pixels)
        attn_mask = meta = None
        if self.training:
            dn = denoising_queries(targets or [], self.label_encoder, x.shape[1], self.num_denoising, self.segment)
            if dn is not None:
                labels, noisy, attn_mask, meta = dn
                x = torch.cat((labels, x), 1)
                refs = torch.cat((noisy, refs), 1)
            else:
                # Keep the embedding in the DDP graph on a rank without annotations.
                x = x + self.label_encoder.weight[0, 0] * 0.0
        outputs, dn_outputs = [], []

        def predict(tokens, boxes):
            result = self._prediction(tokens, boxes, pixels)
            if meta is not None:
                nd = meta["size"]
                dn_outputs.append({key: value[:, :nd] for key, value in result.items()})
                result = {key: value[:, nd:] for key, value in result.items()}
            outputs.append(result)

        if self.training and self.segment:
            predict(self.output_norm(x), refs)
        previous = refs
        for index, layer in enumerate(self.decoder):
            pos = self.query_position(sine_embedding(refs, self.hidden_dim).to(x.dtype))
            x = layer(x, refs.to(memory.dtype), memory, shapes, attn_mask=attn_mask, query_pos=pos)
            tokens = self.output_norm(x)
            delta = self.box_head(tokens).float()
            # The next sampling locations are detached. Box supervision reaches just one preceding offset.
            update = (inverse_sigmoid(refs) + delta).sigmoid()
            if self.training or index == len(self.decoder) - 1:
                boxes = (inverse_sigmoid(previous) + delta).sigmoid() if self.training and index else update
                predict(tokens, boxes)
            previous, refs = update, update.detach()

        result = outputs[-1]
        if self.training:
            result.update(aux_outputs=outputs[:-1], enc_outputs=enc)
            if meta is not None:
                result.update(dn_outputs=dn_outputs, dn_meta=meta)
        return result

    def forward(self, features, targets=None):
        raw = self._decode(features, targets)
        if self.training:
            return raw
        return self._inference(raw)

    def _inference(self, raw):
        detections, _ = self._format_detections(raw)
        return detections if self.export else (detections, raw)
