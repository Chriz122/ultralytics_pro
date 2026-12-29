"""Ultralytics adapters for complete RT-DETRv4, D-FINE-seg, and EdgeCrafter task heads.

The shared image path is HGNetv2 -> AIFI/CCFM HybridEncoder. Detection uses the
RT-DETRv4 D-FINE decoder, segmentation uses D-FINE-seg's query/pixel mask branch,
and pose combines EdgeCrafter's structured instance/joint-token decoder with D-FINE box regression.
"""

from __future__ import annotations

import math
from typing import ClassVar

import torch
from torch import nn

from .dfine_decoder import DFINETransformer
from .ec_decoder import ECTransformer
from .gtr.decoder import GTRTransformer
from .hgnetv2 import HGNetv2
from .hybrid_encoder import HybridEncoder, RiOv2RepBlock
from .pose_decoder import DETRTransformer
from .riov2_decoder import RiOv2Transformer

RTDETRV4_SCALES: dict[str, dict] = {
    "s": {
        "backbone": "B0",
        "use_lab": True,
        "in_channels": [256, 512, 1024],
        "hidden_dim": 256,
        "depth_mult": 0.34,
        "expansion": 0.5,
        "decoder_layers": 3,
        "pose_layers": 3,
        "dim_feedforward": 1024,
        "reg_scale": 4.0,
    },
    "m": {
        "backbone": "B2",
        "use_lab": True,
        "in_channels": [384, 768, 1536],
        "hidden_dim": 256,
        "depth_mult": 0.67,
        "expansion": 1.0,
        "decoder_layers": 4,
        "pose_layers": 4,
        "dim_feedforward": 1024,
        "reg_scale": 4.0,
    },
    "l": {
        "backbone": "B4",
        "use_lab": False,
        "in_channels": [512, 1024, 2048],
        "hidden_dim": 256,
        "depth_mult": 1.0,
        "expansion": 1.0,
        "decoder_layers": 6,
        "pose_layers": 4,
        "dim_feedforward": 1024,
        "reg_scale": 4.0,
    },
    "x": {
        "backbone": "B5",
        "use_lab": False,
        "in_channels": [512, 1024, 2048],
        "hidden_dim": 384,
        "depth_mult": 1.0,
        "expansion": 1.0,
        "decoder_layers": 6,
        "pose_layers": 4,
        "dim_feedforward": 2048,
        "reg_scale": 8.0,
    },
}


class RTDETRv4TaskHead(nn.Module):
    """Shared RT-DETRv4 backbone and hybrid encoder used by all three tasks."""

    export = False
    dynamic = False
    format = None
    max_det = 300
    agnostic_nms = False
    end2end = True
    task = "detect"
    _scale_configs: ClassVar[dict[str, dict]] = RTDETRV4_SCALES

    def __init__(self, nc: int = 80, scale: str = "s") -> None:
        super().__init__()
        scale = str(scale).lower()
        if scale not in self._scale_configs:
            raise ValueError(f"RT-DETRv4 scale must be one of {tuple(self._scale_configs)}, received '{scale}'.")
        cfg = self._scale_configs[scale].copy()
        self.nc = int(nc)
        self.scale = scale
        self.hidden_dim = int(cfg["hidden_dim"])
        self.scale_cfg = cfg
        freeze_large_seg_backbone = self.task == "segment" and scale in {"l", "x"}
        self.register_buffer("pixel_mean", torch.tensor((0.485, 0.456, 0.406)).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("pixel_std", torch.tensor((0.229, 0.224, 0.225)).view(1, 3, 1, 1), persistent=False)
        self.backbone = HGNetv2(
            name=cfg["backbone"],
            use_lab=cfg["use_lab"],
            return_idx=[1, 2, 3],
            freeze_at=0 if freeze_large_seg_backbone else -1,
            freeze_norm=freeze_large_seg_backbone,
            pretrained=False,
        )
        self.encoder = HybridEncoder(
            in_channels=list(cfg["in_channels"]),
            feat_strides=[8, 16, 32],
            hidden_dim=self.hidden_dim,
            nhead=8,
            dim_feedforward=cfg["dim_feedforward"],
            dropout=0.0,
            enc_act="gelu",
            use_encoder_idx=[2],
            num_encoder_layers=1,
            expansion=cfg["expansion"],
            depth_mult=cfg["depth_mult"],
            act="silu",
            eval_spatial_size=None,
            version="dfine",
            distill_teacher_dim=0,
        )
        self.decoder: nn.Module
        self.num_queries = 0

    def forward_features(self, images: torch.Tensor) -> list[torch.Tensor]:
        """Run the exact HGNetv2 and AIFI/CCFM feature path."""
        if not getattr(self, "dfine_zero_one_input", False):
            images = (images - self.pixel_mean) / self.pixel_std
        features = self.encoder(self.backbone(images))
        return features[0] if isinstance(features, tuple) else features

    @staticmethod
    def _topk(
        boxes: torch.Tensor, logits: torch.Tensor, max_det: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Select class-query pairs without NMS, preserving the originating query index."""
        scores = logits.sigmoid()
        k = min(max_det, scores.shape[1], scores.shape[1] * scores.shape[2])
        scores, flat_index = scores.flatten(1).topk(k, dim=1)
        query_index = torch.div(flat_index, logits.shape[-1], rounding_mode="floor")
        labels = flat_index - query_index * logits.shape[-1]
        boxes = boxes.gather(1, query_index.unsqueeze(-1).expand(-1, -1, boxes.shape[-1]))
        return boxes, scores, labels, query_index

    def _format_detections(self, raw: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        boxes, scores, labels, query_index = self._topk(raw["pred_boxes"], raw["pred_logits"], self.max_det)
        boxes = boxes.to(scores.dtype)
        detections = torch.cat((boxes, scores.unsqueeze(-1), labels.to(boxes.dtype).unsqueeze(-1)), dim=-1)
        return detections, query_index

    def _build_edge_decoder(
        self, num_queries: int, num_denoising: int, mask_downsample_ratio: int | None = None
    ) -> ECTransformer:
        """Build EdgeCrafter's four-layer detection decoder against RT-DETRv4 encoder features."""
        return ECTransformer(
            num_classes=self.nc,
            hidden_dim=self.hidden_dim,
            num_queries=num_queries,
            feat_channels=[self.hidden_dim] * 3,
            feat_strides=[8, 16, 32],
            num_levels=3,
            num_points=[3, 6, 3],
            nhead=8,
            num_layers=4,
            dim_feedforward=self.scale_cfg["dim_feedforward"],
            dropout=0.0,
            activation="silu",
            num_denoising=num_denoising,
            label_noise_ratio=0.5,
            box_noise_scale=1.0,
            eval_spatial_size=None,
            eval_idx=-1,
            aux_loss=True,
            reg_max=32,
            reg_scale=self.scale_cfg["reg_scale"],
            layer_scale=1,
            mask_downsample_ratio=mask_downsample_ratio,
        )

    def convert_to_deploy(self):
        """Fuse deploy-capable imported blocks and trim auxiliary decoder layers."""
        if getattr(self, "_rtdetrv4_deployed", False):
            return self
        self.eval()
        for module in (self.backbone, self.encoder, self.decoder):
            if hasattr(module, "convert_to_deploy"):
                module.convert_to_deploy()
            for child in module.modules():
                if child is not module and hasattr(child, "convert_to_deploy"):
                    child.convert_to_deploy()
        self._rtdetrv4_deployed = True
        return self


class RTDETRv4Detect(RTDETRv4TaskHead):
    """Complete RT-DETRv4 HGNetv2 + HybridEncoder + D-FINE detector."""

    task = "detect"

    def __init__(
        self,
        nc: int = 80,
        scale: str = "s",
        num_queries: int = 300,
        num_denoising: int = 100,
    ) -> None:
        super().__init__(nc, scale)
        cfg = self.scale_cfg
        self.num_queries = int(num_queries)
        self.max_det = self.num_queries
        self.decoder = DFINETransformer(
            num_classes=self.nc,
            hidden_dim=self.hidden_dim,
            num_queries=self.num_queries,
            feat_channels=[self.hidden_dim] * 3,
            feat_strides=[8, 16, 32],
            num_levels=3,
            num_points=[3, 6, 3],
            nhead=8,
            num_layers=cfg["decoder_layers"],
            dim_feedforward=cfg["dim_feedforward"],
            dropout=0.0,
            activation="silu",
            num_denoising=int(num_denoising),
            label_noise_ratio=0.5,
            box_noise_scale=1.0,
            eval_spatial_size=None,
            eval_idx=-1,
            aux_loss=True,
            reg_max=32,
            reg_scale=cfg["reg_scale"],
            layer_scale=1,
            mlp_act="silu",
        )

    def forward(self, images: torch.Tensor, targets: list[dict] | None = None):
        raw = self.decoder(self.forward_features(images), targets)
        if self.training:
            return raw
        predictions, _ = self._format_detections(raw)
        return predictions if self.export else (predictions, raw)


class RTDETRv4EdgeDetect(RTDETRv4TaskHead):
    """RT-DETRv4 feature path with EdgeCrafter's ECTransformer object-detection head."""

    task = "detect"

    def __init__(self, nc: int = 80, scale: str = "s", num_queries: int = 300, num_denoising: int = 100) -> None:
        super().__init__(nc, scale)
        self.num_queries = int(num_queries)
        self.max_det = self.num_queries
        self.decoder = self._build_edge_decoder(self.num_queries, int(num_denoising))

    def forward(self, images: torch.Tensor, targets: list[dict] | None = None):
        raw = self.decoder(self.forward_features(images), targets)
        if self.training:
            return raw
        predictions, _ = self._format_detections(raw)
        return predictions if self.export else (predictions, raw)


class RiOv2OBB(RTDETRv4TaskHead):
    """Published RiO-DETRv2 neck and decoder, with a YAML-visible backbone."""

    task = "obb"
    # hidden, decoder layers, encoder FFN, neck expansion, neck depth, regression scale
    scale_configs = {
        "n": (128, 3, 512, 0.34, 0.5, 4.0),
        "s": (224, 3, 1024, 0.5, 0.34, 4.0),
        "m": (256, 3, 1024, 1.0, 0.67, 4.0),
        "l": (256, 4, 1024, 1.0, 0.67, 4.0),
        "x": (384, 4, 2048, 1.0, 0.67, 8.0),
    }

    def __init__(self, nc=15, scale="s", in_channels=(256, 512, 1024), num_queries=300, num_denoising=100):
        nn.Module.__init__(self)
        self.nc = int(nc)
        self.scale = scale
        self.num_queries = int(num_queries)
        self.max_det = self.num_queries
        hidden, layers, feedforward, expansion, depth, reg_scale = self.scale_configs[scale]
        nano = scale == "n"
        strides = [16, 32] if nano else [8, 16, 32]
        self.encoder = HybridEncoder(
            in_channels=in_channels,
            feat_strides=strides,
            hidden_dim=hidden,
            use_encoder_idx=[len(strides) - 1],
            dim_feedforward=feedforward,
            expansion=expansion,
            depth_mult=depth,
            version="rtdetr",
            bottletype=RiOv2RepBlock,
        )
        self.decoder = RiOv2Transformer(
            self.nc, hidden, self.num_queries, num_denoising, layers,
            (6, 6) if nano else (4, 4, 4), 1024, reg_scale,
        )

    def forward(self, features, targets=None):
        raw = self.decoder(self.forward_features(features), targets)
        if self.training:
            return raw
        boxes, scores, labels, _ = self._topk(raw["pred_boxes"], raw["pred_logits"], self.max_det)
        predictions = torch.cat((boxes[..., :4], boxes[..., 4:5] * math.pi, scores[..., None], labels[..., None]), -1)
        return predictions if self.export else (predictions, raw)

    def forward_features(self, features):
        return self.encoder(features)

    def convert_to_deploy(self):
        """Fuse the hybrid encoder while preserving the final quality-corrected decoder output."""
        self.eval()
        for module in list(self.encoder.modules()):
            if hasattr(module, "convert_to_deploy"):
                module.convert_to_deploy()
        return self


class RTDETRv4Segment(RTDETRv4TaskHead):
    """RT-DETRv4 feature path with D-FINE-seg's joint box and instance-mask decoder."""

    task = "segment"

    def __init__(
        self,
        nc: int = 80,
        scale: str = "s",
        num_queries: int = 300,
        num_denoising: int = 100,
        mask_downsample_ratio: int = 4,
    ) -> None:
        super().__init__(nc, scale)
        self.dfine_zero_one_input = True
        self.num_queries = int(num_queries)
        self.max_det = self.num_queries
        self.mask_downsample_ratio = int(mask_downsample_ratio)
        decoder_hidden_dim = 256  # D-FINE-seg keeps X's 384-channel PAN but projects its decoder to 256.
        self.decoder = DFINETransformer(
            num_classes=self.nc,
            hidden_dim=decoder_hidden_dim,
            num_queries=self.num_queries,
            feat_channels=[self.hidden_dim] * 3,
            feat_strides=[8, 16, 32],
            num_levels=3,
            num_points=[3, 6, 3],
            nhead=8,
            num_layers=self.scale_cfg["decoder_layers"],
            dim_feedforward=1024,
            dropout=0.0,
            activation="relu",
            num_denoising=int(num_denoising),
            label_noise_ratio=0.5,
            box_noise_scale=1.0,
            eval_spatial_size=None,
            eval_idx=-1,
            aux_loss=True,
            reg_max=32,
            reg_scale=self.scale_cfg["reg_scale"],
            layer_scale=1,
            mlp_act="relu",
            enable_mask_head=True,
            mask_dim=256,
        )

    def _forward_segment_decoder(self, features, targets, image_size):
        """Run D-FINE-seg while retaining inference compatibility with an older EdgeCrafter checkpoint object."""
        if isinstance(self.decoder, ECTransformer):
            self.decoder.decoder.segmentation_head.image_size = tuple(image_size)
            return self.decoder(features, targets, spatial_feat=features[0])
        return self.decoder(features, targets)

    def forward(self, images: torch.Tensor, targets: list[dict] | None = None):
        features = self.forward_features(images)
        raw = self._forward_segment_decoder(features, targets, images.shape[-2:])
        if self.training:
            return raw
        predictions, query_index = self._format_detections(raw)
        mask_probabilities = raw["pred_masks"].sigmoid()
        masks = mask_probabilities.gather(
            1,
            query_index[..., None, None].expand(
                -1, -1, mask_probabilities.shape[-2], mask_probabilities.shape[-1]
            ),
        )
        return (predictions, masks) if self.export else (predictions, masks, raw)


class RTDETRv4Pose(RTDETRv4TaskHead):
    """RT-DETRv4 path with EdgeCrafter joint queries and a D-FINE/FDR bounding-box branch."""

    task = "pose"

    def __init__(
        self,
        nc: int = 1,
        scale: str = "s",
        num_queries: int = 60,
        kpt_shape: tuple[int, int] | list[int] = (17, 3),
    ) -> None:
        super().__init__(nc, scale)
        cfg = self.scale_cfg
        self.kpt_shape = tuple(int(x) for x in kpt_shape)
        if self.kpt_shape[1] not in {2, 3}:
            raise ValueError("RT-DETRv4 pose kpt_shape must be [number_of_keypoints, 2 or 3].")
        self.num_queries = int(num_queries)
        self.max_det = self.num_queries
        self.decoder = DETRTransformer(
            hidden_dim=self.hidden_dim,
            nhead=8,
            num_queries=self.num_queries,
            num_decoder_layers=cfg["pose_layers"],
            dim_feedforward=cfg["dim_feedforward"],
            dropout=0.0,
            activation="relu",
            return_intermediate_dec=True,
            num_feature_levels=3,
            dec_n_points=4,
            learnable_tgt_init=True,
            two_stage_type="standard",
            num_classes=self.nc,
            aux_loss=True,
            num_body_points=self.kpt_shape[0],
            feat_strides=[8, 16, 32],
            eval_spatial_size=None,
            reg_max=32,
            reg_scale=cfg["reg_scale"],
        )

    def forward(self, images: torch.Tensor, targets: list[dict] | None = None):
        raw = self.decoder(self.forward_features(images), targets, images if self.training else None)
        if self.training:
            return raw
        predictions = self._format_pose_predictions(raw)
        return predictions if self.export else (predictions, raw)

    def _format_pose_predictions(self, raw: dict[str, torch.Tensor]) -> torch.Tensor:
        """Convert structured pose queries to the Ultralytics normalized pose result tensor."""
        scores = raw["pred_logits"].sigmoid()
        k = min(self.max_det, scores.shape[1], scores.shape[1] * scores.shape[2])
        scores, flat_index = scores.flatten(1).topk(k, dim=1)
        query_index = torch.div(flat_index, self.nc, rounding_mode="floor")
        labels = flat_index - query_index * self.nc
        boxes = raw["pred_boxes"].gather(1, query_index.unsqueeze(-1).expand(-1, -1, 4)).clamp(0, 1)
        boxes = boxes.to(scores.dtype)
        xy = raw["pred_keypoints"].view(*raw["pred_keypoints"].shape[:2], self.kpt_shape[0], 2)
        xy = xy.gather(1, query_index[..., None, None].expand(-1, -1, self.kpt_shape[0], 2)).clamp(0, 1)
        xy = xy.to(scores.dtype)
        if self.kpt_shape[1] == 3:
            visibility = scores[..., None, None].expand(-1, -1, self.kpt_shape[0], 1)
            keypoints = torch.cat((xy, visibility), dim=-1)
        else:
            keypoints = xy
        predictions = torch.cat(
            (
                boxes,
                scores.unsqueeze(-1),
                labels.to(boxes.dtype).unsqueeze(-1),
                keypoints.flatten(2),
            ),
            dim=-1,
        )
        return predictions


class _RTDETRv4VisibleDecoder:
    """Shared setup for decoder-only heads fed by the YAML-visible HGNetv2 and hybrid encoder."""

    def _init_visible_decoder(self, nc: int, ch: tuple[int, ...] | list[int], num_queries: int) -> None:
        nn.Module.__init__(self)
        channels = tuple(int(channel) for channel in ch)
        if len(channels) != 3 or len(set(channels)) != 1:
            raise ValueError(f"RT-DETRv4 decoders require three equal-width P3/P4/P5 features, received {channels}.")
        self.nc = int(nc)
        self.hidden_dim = channels[0]
        self.num_queries = int(num_queries)
        self.max_det = self.num_queries

    @staticmethod
    def forward_features(features: list[torch.Tensor] | tuple[torch.Tensor, ...]) -> list[torch.Tensor]:
        """Validate and return the three YAML-produced P3/P4/P5 feature maps."""
        if not isinstance(features, (list, tuple)) or len(features) != 3:
            raise TypeError("RT-DETRv4 decoder heads expect [P3, P4, P5] from the visible hybrid encoder.")
        return list(features)

    def convert_to_deploy(self):
        """Fuse deploy-capable decoder blocks without assuming a nested backbone or encoder."""
        if getattr(self, "_rtdetrv4_deployed", False):
            return self
        self.eval()
        if hasattr(self.decoder, "convert_to_deploy"):
            self.decoder.convert_to_deploy()
        for child in self.decoder.modules():
            if child is not self.decoder and hasattr(child, "convert_to_deploy"):
                child.convert_to_deploy()
        self._rtdetrv4_deployed = True
        return self


class RiOv2OBBDecoder(_RTDETRv4VisibleDecoder, RiOv2OBB):
    """RiO-DETRv2 rotated box decoder fed by the YAML-visible AIFI/FPN/PAN graph."""

    def __init__(self, nc, ch, scale, num_queries, num_denoising, num_layers, points, feedforward, reg_scale):
        nn.Module.__init__(self)
        if len(ch) not in {2, 3} or len(set(ch)) != 1 or len(points) != len(ch):
            raise ValueError("RiO-DETRv2 requires equal-width feature levels and a sampling count for each level.")
        self.nc = int(nc)
        self.scale = scale
        self.num_queries = self.max_det = int(num_queries)
        self.decoder = RiOv2Transformer(
            self.nc, ch[0], self.num_queries, num_denoising, num_layers, tuple(points), feedforward, reg_scale,
        )

    @staticmethod
    def forward_features(features):
        return features


class GTRSegmentDecoder(_RTDETRv4VisibleDecoder, RTDETRv4TaskHead):
    """GTR Group-DETR decoder with FDR boxes and per-query instance mask logits."""

    task = "segment"
    mask_format = "gtr_logits"

    def __init__(
        self, nc, ch, num_queries=300, num_denoising=100, num_layers=4, dim_feedforward=512, groups=3,
        mask_stride=4, heads=8, points=(3, 6, 3), reg_max=32, reg_scale=4.0, activation="silu", dropout=0.0,
    ):
        self._init_visible_decoder(nc, ch, num_queries)
        if len(points) != 3 or not all(p > 0 for p in points) or min(groups, num_queries, num_layers, mask_stride) < 1:
            raise ValueError("GTR segmentation requires positive decoder dimensions and P3/P4/P5 sampling counts.")
        if reg_max < 4 or reg_max % 2 or num_denoising < 0 or 32 % mask_stride:
            raise ValueError("GTR segmentation requires even reg_max >= 4, num_denoising >= 0 and mask_stride dividing 32.")
        self.mask_downsample_ratio = mask_stride
        self.decoder = GTRTransformer(
            nc, self.hidden_dim, num_queries, num_denoising, num_layers, dim_feedforward, groups, mask_stride,
            heads, points, reg_max, reg_scale, activation, dropout,
        )

    def forward(self, features, targets=None):
        raw = self.decoder(self.forward_features(features), targets)
        if self.training:
            return raw
        detections, query = self._format_detections(raw)
        logits = raw["pred_masks"]
        masks = logits.gather(1, query[..., None, None].expand(-1, -1, *logits.shape[-2:]))
        return (detections, masks) if self.export else (detections, masks, raw)


class RTDETRv4DetectDecoder(_RTDETRv4VisibleDecoder, RTDETRv4Detect):
    """D-FINE detection decoder for a YAML-visible RT-DETRv4 feature graph."""

    def __init__(
        self,
        nc: int = 80,
        ch: tuple[int, ...] | list[int] = (256, 256, 256),
        num_queries: int = 300,
        num_denoising: int = 100,
        num_layers: int = 6,
        dim_feedforward: int = 1024,
        reg_scale: float = 4.0,
    ) -> None:
        self._init_visible_decoder(nc, ch, num_queries)
        self.decoder = DFINETransformer(
            num_classes=self.nc,
            hidden_dim=self.hidden_dim,
            num_queries=self.num_queries,
            feat_channels=[self.hidden_dim] * 3,
            feat_strides=[8, 16, 32],
            num_levels=3,
            num_points=[3, 6, 3],
            nhead=8,
            num_layers=int(num_layers),
            dim_feedforward=int(dim_feedforward),
            dropout=0.0,
            activation="silu",
            num_denoising=int(num_denoising),
            label_noise_ratio=0.5,
            box_noise_scale=1.0,
            eval_spatial_size=None,
            eval_idx=-1,
            aux_loss=True,
            reg_max=32,
            reg_scale=float(reg_scale),
            layer_scale=1,
            mlp_act="silu",
        )

    def forward(self, features: list[torch.Tensor], targets: list[dict] | None = None):
        raw = self.decoder(self.forward_features(features), targets)
        if self.training:
            return raw
        predictions, _ = self._format_detections(raw)
        return predictions if self.export else (predictions, raw)


class RTDETRv4EdgeDetectDecoder(_RTDETRv4VisibleDecoder, RTDETRv4EdgeDetect):
    """EdgeCrafter detection decoder for a YAML-visible RT-DETRv4 feature graph."""

    def __init__(
        self,
        nc: int = 80,
        ch: tuple[int, ...] | list[int] = (256, 256, 256),
        num_queries: int = 300,
        num_denoising: int = 100,
        num_layers: int = 4,
        dim_feedforward: int = 1024,
        reg_scale: float = 4.0,
    ) -> None:
        self._init_visible_decoder(nc, ch, num_queries)
        self.decoder = ECTransformer(
            num_classes=self.nc,
            hidden_dim=self.hidden_dim,
            num_queries=self.num_queries,
            feat_channels=[self.hidden_dim] * 3,
            feat_strides=[8, 16, 32],
            num_levels=3,
            num_points=[3, 6, 3],
            nhead=8,
            num_layers=int(num_layers),
            dim_feedforward=int(dim_feedforward),
            dropout=0.0,
            activation="silu",
            num_denoising=int(num_denoising),
            label_noise_ratio=0.5,
            box_noise_scale=1.0,
            eval_spatial_size=None,
            eval_idx=-1,
            aux_loss=True,
            reg_max=32,
            reg_scale=float(reg_scale),
            layer_scale=1,
        )

    def forward(self, features: list[torch.Tensor], targets: list[dict] | None = None):
        raw = self.decoder(self.forward_features(features), targets)
        if self.training:
            return raw
        predictions, _ = self._format_detections(raw)
        return predictions if self.export else (predictions, raw)


class RTDETRv4SegmentDecoder(_RTDETRv4VisibleDecoder, RTDETRv4Segment):
    """D-FINE-seg instance-segmentation decoder for a YAML-visible RT-DETRv4 feature graph."""

    def __init__(
        self,
        nc: int = 80,
        ch: tuple[int, ...] | list[int] = (256, 256, 256),
        num_queries: int = 300,
        num_denoising: int = 100,
        mask_downsample_ratio: int = 4,
        num_layers: int = 4,
        dim_feedforward: int = 1024,
        reg_scale: float = 4.0,
    ) -> None:
        self._init_visible_decoder(nc, ch, num_queries)
        self.mask_downsample_ratio = int(mask_downsample_ratio)
        decoder_hidden_dim = 256
        self.decoder = DFINETransformer(
            num_classes=self.nc,
            hidden_dim=decoder_hidden_dim,
            num_queries=self.num_queries,
            feat_channels=[self.hidden_dim] * 3,
            feat_strides=[8, 16, 32],
            num_levels=3,
            num_points=[3, 6, 3],
            nhead=8,
            num_layers=int(num_layers),
            dim_feedforward=int(dim_feedforward),
            dropout=0.0,
            activation="relu",
            num_denoising=int(num_denoising),
            label_noise_ratio=0.5,
            box_noise_scale=1.0,
            eval_spatial_size=None,
            eval_idx=-1,
            aux_loss=True,
            reg_max=32,
            reg_scale=float(reg_scale),
            layer_scale=1,
            mlp_act="relu",
            enable_mask_head=True,
            mask_dim=256,
        )

    def forward(self, features: list[torch.Tensor], targets: list[dict] | None = None):
        features = self.forward_features(features)
        image_size = (features[0].shape[-2] * 8, features[0].shape[-1] * 8)
        raw = self._forward_segment_decoder(features, targets, image_size)
        if self.training:
            return raw
        predictions, query_index = self._format_detections(raw)
        mask_probabilities = raw["pred_masks"].sigmoid()
        masks = mask_probabilities.gather(
            1,
            query_index[..., None, None].expand(
                -1, -1, mask_probabilities.shape[-2], mask_probabilities.shape[-1]
            ),
        )
        return (predictions, masks) if self.export else (predictions, masks, raw)


class RTDETRv4PoseDecoder(_RTDETRv4VisibleDecoder, RTDETRv4Pose):
    """EdgeCrafter structured pose decoder for a YAML-visible RT-DETRv4 feature graph."""

    def __init__(
        self,
        nc: int = 1,
        ch: tuple[int, ...] | list[int] = (256, 256, 256),
        num_queries: int = 60,
        kpt_shape: tuple[int, int] | list[int] = (17, 3),
        num_layers: int = 4,
        dim_feedforward: int = 1024,
        reg_scale: float = 4.0,
    ) -> None:
        self._init_visible_decoder(nc, ch, num_queries)
        self.kpt_shape = tuple(int(x) for x in kpt_shape)
        if self.kpt_shape[1] not in {2, 3}:
            raise ValueError("RT-DETRv4 pose kpt_shape must be [number_of_keypoints, 2 or 3].")
        self.decoder = DETRTransformer(
            hidden_dim=self.hidden_dim,
            nhead=8,
            num_queries=self.num_queries,
            num_decoder_layers=int(num_layers),
            dim_feedforward=int(dim_feedforward),
            dropout=0.0,
            activation="relu",
            return_intermediate_dec=True,
            num_feature_levels=3,
            dec_n_points=4,
            learnable_tgt_init=True,
            two_stage_type="standard",
            num_classes=self.nc,
            aux_loss=True,
            num_body_points=self.kpt_shape[0],
            feat_strides=[8, 16, 32],
            eval_spatial_size=None,
            reg_max=32,
            reg_scale=float(reg_scale),
        )

    def forward(self, features: list[torch.Tensor], targets: list[dict] | None = None):
        raw = self.decoder(self.forward_features(features), targets)
        if self.training:
            return raw
        predictions = self._format_pose_predictions(raw)
        return predictions if self.export else (predictions, raw)
