"""RT-DETRv4 and EdgeCrafter architecture integration."""

from .dinov3_backbone import LightlyDINOv3Backbone
from .gtr.backbone import GTRBackbone
from .gtr.projector import GTRProjector
from .heads import (
    RTDETRV4_SCALES,
    GTRSegmentDecoder,
    RiOv2OBB,
    RiOv2OBBDecoder,
    RTDETRv4Detect,
    RTDETRv4DetectDecoder,
    RTDETRv4EdgeDetect,
    RTDETRv4EdgeDetectDecoder,
    RTDETRv4Pose,
    RTDETRv4PoseDecoder,
    RTDETRv4Segment,
    RTDETRv4SegmentDecoder,
    RTDETRv4TaskHead,
)
from .h2detr import H2ViTBackbone
from .hgnetv2 import HGNetv2Stage, HGNetv2Stem, ImageNetNormalize
from .hybrid_encoder import RiOv2Conv, RiOv2CSP, RTDETRv4InputProj, RTDETRv4RepNCSPELAN4, RTDETRv4SCDown

from .loopdvr import (
    LoopDVRBackbone,
    LoopRiOv2OBBDecoder,
    LoopRTDETRv4DetectDecoder,
    LoopRTDETRv4PoseDecoder,
    LoopRTDETRv4SegmentDecoder,
)

__all__ = (
    "H2ViTBackbone",
    "LoopDVRBackbone",
    "LoopRiOv2OBBDecoder",
    "LoopRTDETRv4DetectDecoder",
    "LoopRTDETRv4PoseDecoder",
    "LoopRTDETRv4SegmentDecoder",
    "RTDETRV4_SCALES",
    "GTRBackbone",
    "GTRProjector",
    "GTRSegmentDecoder",
    "HGNetv2Stage",
    "HGNetv2Stem",
    "ImageNetNormalize",
    "LightlyDINOv3Backbone",
    "RTDETRv4Detect",
    "RTDETRv4DetectDecoder",
    "RTDETRv4EdgeDetect",
    "RTDETRv4EdgeDetectDecoder",
    "RTDETRv4InputProj",
    "RTDETRv4Pose",
    "RTDETRv4PoseDecoder",
    "RTDETRv4RepNCSPELAN4",
    "RTDETRv4SCDown",
    "RTDETRv4Segment",
    "RTDETRv4SegmentDecoder",
    "RTDETRv4TaskHead",
    "RiOv2CSP",
    "RiOv2Conv",
    "RiOv2OBB",
    "RiOv2OBBDecoder",
)
