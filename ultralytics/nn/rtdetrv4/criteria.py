"""Factories for the RT-DETRv4 and EdgeCrafter task-specific criteria."""

from .detection_criterion import RTv4Criterion
from .detection_matcher import HungarianMatcher as DetectionHungarianMatcher
from .pose_criterion import DETRPoseCriterion
from .pose_matcher import DETRPoseHungarianMatcher
from .segmentation_criterion import ECCriterion
from .segmentation_matcher import HungarianMatcher as SegmentationHungarianMatcher


def build_detection_criterion(nc: int) -> RTv4Criterion:
    """Build RT-DETRv4 MAL + L1/GIoU + FGL/DDF criterion."""
    matcher = DetectionHungarianMatcher(
        weight_dict={"cost_class": 2, "cost_bbox": 5, "cost_giou": 2},
        use_focal_loss=True,
        alpha=0.25,
        gamma=2.0,
    )
    return RTv4Criterion(
        matcher=matcher,
        weight_dict={"loss_mal": 1, "loss_bbox": 5, "loss_giou": 2, "loss_fgl": 0.15, "loss_ddf": 1.5},
        losses=["mal", "boxes", "local"],
        alpha=0.75,
        gamma=1.5,
        num_classes=nc,
        reg_max=32,
        use_uni_set=True,
    )


def build_edge_detection_criterion(nc: int) -> ECCriterion:
    """Build EdgeCrafter's MAL + L1/GIoU + FGL/DDF object-detection criterion."""
    matcher = SegmentationHungarianMatcher(
        weight_dict={"cost_class": 2, "cost_bbox": 5, "cost_giou": 2},
        use_focal_loss=True,
        alpha=0.25,
        gamma=2.0,
    )
    return ECCriterion(
        matcher=matcher,
        weight_dict={"loss_mal": 1, "loss_bbox": 5, "loss_giou": 2, "loss_fgl": 0.15, "loss_ddf": 1.5},
        losses=["mal", "boxes", "local"],
        alpha=0.75,
        gamma=1.5,
        num_classes=nc,
        reg_max=32,
        use_uni_set=True,
    )


def build_segmentation_criterion(nc: int) -> ECCriterion:
    """Build D-FINE-seg VFL/FDR plus full-map matching and bbox-cropped mask losses."""
    matcher = SegmentationHungarianMatcher(
        weight_dict={
            "cost_class": 2,
            "cost_bbox": 5,
            "cost_giou": 2,
            "cost_mask": 1,
            "cost_mask_dice": 1,
        },
        use_focal_loss=True,
        alpha=0.25,
        gamma=2.0,
    )
    return ECCriterion(
        matcher=matcher,
        weight_dict={
            "loss_vfl": 1.0,
            "loss_bbox": 5,
            "loss_giou": 2,
            "loss_fgl": 0.15,
            "loss_ddf": 1.5,
            "loss_mask_bce": 1.0,
            "loss_mask_dice": 1.0,
        },
        losses=["vfl", "boxes", "local", "masks"],
        alpha=0.75,
        gamma=2.0,
        num_classes=nc,
        reg_max=32,
        use_uni_set=True,
    )


def build_pose_criterion(nc: int, num_keypoints: int) -> DETRPoseCriterion:
    """Build pose VFL/keypoint losses plus D-FINE L1/GIoU/FGL/DDF box supervision."""
    matcher = DETRPoseHungarianMatcher(
        cost_class=2.0,
        cost_bbox=5.0,
        cost_giou=2.0,
        cost_keypoints=10.0,
        cost_oks=4.0,
        focal_alpha=0.25,
        num_body_points=num_keypoints,
    )
    return DETRPoseCriterion(
        num_classes=nc,
        matcher=matcher,
        weight_dict={
            "loss_vfl": 2.0,
            "loss_bbox": 5.0,
            "loss_giou": 2.0,
            "loss_fgl": 0.15,
            "loss_ddf": 1.5,
            "loss_keypoints": 10.0,
            "loss_oks": 4.0,
        },
        losses=["vfl", "boxes", "box_local", "keypoints"],
        num_body_points=num_keypoints,
        focal_alpha=0.25,
    )
