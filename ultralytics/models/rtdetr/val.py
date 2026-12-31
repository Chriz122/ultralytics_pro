# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch

from ultralytics.data import YOLODataset
from ultralytics.data.augment import LetterBox
from ultralytics.models.yolo.detect import DetectionValidator
from ultralytics.models.yolo.obb import OBBValidator
from ultralytics.models.yolo.pose import PoseValidator
from ultralytics.models.yolo.segment import SegmentationValidator
from ultralytics.utils import colorstr, ops

from .postprocess import (
    _find_rtdetrv4_head,
    cleanup_instance_masks,
    detection_columns,
    instance_keep_indices,
    resize_mask_values,
)

__all__ = (
    "RTDETRDataset",
    "RTDETROBBDataset",
    "RTDETROBBValidator",
    "RTDETRPoseValidator",
    "RTDETRSegmentationValidator",
    "RTDETRValidator",
)


def _image_size(imgsz: int | tuple[int, int] | list[int]) -> tuple[int, int]:
    """Normalize an Ultralytics image-size setting to (height, width)."""
    if isinstance(imgsz, int):
        return imgsz, imgsz
    if len(imgsz) == 1:
        return int(imgsz[0]), int(imgsz[0])
    return int(imgsz[0]), int(imgsz[1])


def _confidence_mask(scores: torch.Tensor, labels: torch.Tensor, args) -> list[torch.Tensor]:
    """Build per-image confidence/class filters for NMS-free transformer output."""
    selected = []
    allowed = None if args.classes is None else torch.as_tensor(args.classes, device=labels.device)
    for score, label in zip(scores, labels):
        keep = score > args.conf
        if allowed is not None:
            keep &= (label[:, None] == allowed[None]).any(1)
        selected.append(keep.nonzero().squeeze(1)[: args.max_det])
    return selected


class RTDETRDataset(YOLODataset):
    """Real-Time DEtection TRansformer (RT-DETR) dataset class extending the base YOLODataset class.

    This specialized dataset class is designed for use with the RT-DETR object detection model and is optimized for
    real-time detection and tracking tasks.

    Attributes:
        augment (bool): Whether to apply data augmentation.
        rect (bool): Whether to use rectangular training.
        use_segments (bool): Whether to use segmentation masks.
        use_keypoints (bool): Whether to use keypoint annotations.
        imgsz (int): Target image size for training.

    Methods:
        load_image: Load one image from dataset index.
        build_transforms: Build transformation pipeline for the dataset.

    Examples:
        Initialize an RT-DETR dataset
        >>> dataset = RTDETRDataset(img_path="path/to/images", imgsz=640)
        >>> image, hw0, hw = dataset.load_image(0)
    """

    def __init__(self, *args, data=None, **kwargs):
        """Initialize the RTDETRDataset class by inheriting from the YOLODataset class.

        This constructor sets up a dataset specifically optimized for the RT-DETR (Real-Time DEtection TRansformer)
        model, building upon the base YOLODataset functionality.

        Args:
            *args (Any): Variable length argument list passed to the parent YOLODataset class.
            data (dict | None): Dictionary containing dataset information. If None, default values will be used.
            **kwargs (Any): Additional keyword arguments passed to the parent YOLODataset class.
        """
        super().__init__(*args, data=data, **kwargs)

    def load_image(self, i, rect_mode=False):
        """Load one image from dataset index 'i'.

        Args:
            i (int): Index of the image to load.
            rect_mode (bool, optional): Whether to use rectangular mode for batch inference.

        Returns:
            im (np.ndarray): Loaded image as a NumPy array.
            hw_original (tuple[int, int]): Original image dimensions in (height, width) format.
            hw_resized (tuple[int, int]): Resized image dimensions in (height, width) format.

        Examples:
            Load an image from the dataset
            >>> dataset = RTDETRDataset(img_path="path/to/images")
            >>> image, hw0, hw = dataset.load_image(0)
        """
        return super().load_image(i=i, rect_mode=rect_mode)


class RTDETROBBDataset(RTDETRDataset):
    """RT-DETR OBB dataset that preserves aspect ratio before square padding."""

    def load_image(self, i, rect_mode=True):
        """Keep rotations valid by avoiding the axis-dependent stretch used by horizontal RT-DETR boxes."""
        return super().load_image(i=i, rect_mode=True)

    def build_transforms(self, hyp=None):
        transforms = super().build_transforms(hyp)
        if not self.augment:
            transforms[0] = LetterBox((self.imgsz, self.imgsz), scaleup=False, center=False, padding_value=0)
        return transforms


class RTDETRValidator(DetectionValidator):
    """RTDETRValidator extends the DetectionValidator class to provide validation capabilities specifically tailored for
    the RT-DETR (Real-Time DETR) object detection model.

    The class allows building of an RTDETR-specific dataset for validation, applies confidence thresholding for
    post-processing, and updates evaluation metrics accordingly.

    Attributes:
        args (Namespace): Configuration arguments for validation.
        data (dict): Dataset configuration dictionary.

    Methods:
        build_dataset: Build an RTDETR Dataset for validation.
        postprocess: Apply confidence thresholding to prediction outputs.

    Examples:
        Initialize and run RT-DETR validation
        >>> from ultralytics.models.rtdetr import RTDETRValidator
        >>> args = dict(model="rtdetr-l.pt", data="coco8.yaml")
        >>> validator = RTDETRValidator(args=args)
        >>> validator()

    Notes:
        For further details on the attributes and methods, refer to the parent DetectionValidator class.
    """

    def build_dataset(self, img_path, mode="val", batch=None):
        """Build an RTDETR Dataset.

        Args:
            img_path (str): Path to the folder containing images.
            mode (str, optional): `train` mode or `val` mode, users are able to customize different augmentations for
                each mode.
            batch (int, optional): Size of batches, this is for `rect`.

        Returns:
            (RTDETRDataset): Dataset configured for RT-DETR validation.
        """
        return RTDETRDataset(
            img_path=img_path,
            imgsz=self.args.imgsz,
            batch_size=batch,
            augment=False,  # no augmentation
            hyp=self.args,
            rect=False,  # no rect
            cache=self.args.cache or None,
            single_cls=self.args.single_cls or False,
            prefix=colorstr(f"{mode}: "),
            classes=self.args.classes,
            data=self.data,
            task=self.args.task,
        )

    def scale_preds(self, predn: dict[str, torch.Tensor], pbatch: dict[str, Any]) -> dict[str, torch.Tensor]:
        """Scale input-space predictions to the original image for serialization."""
        return super().scale_preds(predn, pbatch)

    def init_metrics(self, model):
        """Remember which decoder format is used before running validation batches."""
        super().init_metrics(model)
        self.legacy_decoder = len(self.names) == 2 and _find_rtdetrv4_head(model) is None

    def postprocess(
        self, preds: torch.Tensor | list[torch.Tensor] | tuple[torch.Tensor]
    ) -> list[dict[str, torch.Tensor]]:
        """Apply post-processing to prediction outputs.

        Top-k selection is already performed inside the decoder head. This method converts normalized xywh
        coordinates to pixel xyxy format.

        Args:
            preds (torch.Tensor | list | tuple): Predictions from the model with shape (batch_size, num_queries, 6),
                where the last dimension is [cx, cy, w, h, score, class].

        Returns:
            (list[dict[str, torch.Tensor]]): List of dictionaries for each image, each containing:
                - 'bboxes': Tensor of shape (N, 4) with bounding box coordinates in xyxy pixel format
                - 'conf': Tensor of shape (N,) with confidence scores
                - 'cls': Tensor of shape (N,) with class indices
        """
        if isinstance(preds, (list, tuple)):
            preds = preds[0]

        legacy = getattr(self, "legacy_decoder", False)
        bboxes, scores, labels = detection_columns(preds, legacy=legacy)
        h, w = _image_size(self.args.imgsz)
        bboxes = ops.xywh2xyxy(bboxes) * bboxes.new_tensor([w, h, w, h])
        scores, labels = scores.squeeze(-1), labels.squeeze(-1)
        masks = _confidence_mask(scores, labels, self.args)

        return [
            {"bboxes": bbox[m], "conf": score[m], "cls": label[m]}
            for bbox, score, label, m in zip(bboxes, scores, labels, masks)
        ]

    def pred_to_json(self, predn: dict[str, torch.Tensor], pbatch: dict[str, Any]) -> None:
        """Serialize YOLO predictions to COCO json format.

        Args:
            predn (dict[str, torch.Tensor]): Predictions dictionary containing 'bboxes', 'conf', and 'cls' keys with
                bounding box coordinates, confidence scores, and class predictions.
            pbatch (dict[str, Any]): Batch dictionary containing 'imgsz', 'ori_shape', 'ratio_pad', and 'im_file'.
        """
        path = Path(pbatch["im_file"])
        stem = path.stem
        image_id = int(stem) if stem.isnumeric() else stem
        box = ops.xyxy2xywh(predn["bboxes"].clone())  # xywh
        box[:, :2] -= box[:, 2:] / 2  # xy center to top-left corner
        for b, s, c in zip(box.tolist(), predn["conf"].tolist(), predn["cls"].tolist()):
            self.jdict.append(
                {
                    "image_id": image_id,
                    "file_name": path.name,
                    "category_id": self.class_map[int(c)],
                    "bbox": [round(x, 3) for x in b],
                    "score": round(s, 5),
                }
            )


class RTDETROBBValidator(OBBValidator):
    """Validate NMS-free RiO-DETRv2 predictions using geometric rotated IoU."""

    def build_dataset(self, img_path, mode="val", batch=None):
        """Build a ratio-preserving OBB dataset for RT-DETR validation."""
        return RTDETROBBDataset(
            img_path=img_path,
            imgsz=self.args.imgsz,
            batch_size=batch,
            augment=False,
            hyp=self.args,
            rect=False,
            cache=self.args.cache or None,
            single_cls=self.args.single_cls or False,
            prefix=colorstr(f"{mode}: "),
            classes=self.args.classes,
            data=self.data,
            task="obb",
        )

    def postprocess(self, preds) -> list[dict[str, torch.Tensor]]:
        """Filter decoder top-k output and convert normalized RiO-DETRv2 boxes to input-space radian OBBs."""
        if isinstance(preds, (list, tuple)):
            preds = preds[0]
        if preds.shape[-1] != 7:
            raise ValueError(f"Expected RiO-DETRv2 OBB output width 7, received {preds.shape[-1]}.")
        boxes, scores, labels = preds.split((5, 1, 1), dim=-1)
        height, width = _image_size(self.args.imgsz)
        boxes = boxes.clone()
        boxes[..., :4] *= boxes.new_tensor((width, height, width, height))
        boxes = ops.regularize_rboxes(boxes)
        scores, labels = scores.squeeze(-1), labels.squeeze(-1)
        selected = _confidence_mask(scores, labels, self.args)
        return [
            {"bboxes": box[index], "conf": score[index], "cls": label[index]}
            for box, score, label, index in zip(boxes, scores, labels, selected)
        ]


    def _process_batch(self, preds, batch):
        """Score true polygon intersections at Ultralytics' AP thresholds."""
        if not batch["cls"].numel() or not preds["cls"].numel():
            return {"tp": np.zeros((len(preds["cls"]), self.niou), dtype=bool)}
        gt_boxes, pred_boxes = batch["bboxes"].float(), preds["bboxes"].float()
        gt = ops.xywhr2xyxyxyxy(gt_boxes).cpu().numpy()
        pred = ops.xywhr2xyxyxyxy(pred_boxes).cpu().numpy()
        gt_area = gt_boxes[:, 2:4].prod(-1).cpu().numpy()
        pred_area = pred_boxes[:, 2:4].prod(-1).cpu().numpy()
        same_class = (batch["cls"][:, None] == preds["cls"][None, :]).cpu().numpy()
        lower = np.maximum(gt.min(axis=1)[:, None], pred.min(axis=1)[None, :])
        upper = np.minimum(gt.max(axis=1)[:, None], pred.max(axis=1)[None, :])
        overlap = same_class & (upper > lower).all(axis=-1)
        iou = np.zeros_like(overlap, dtype=np.float32)
        for row, col in zip(*overlap.nonzero()):
            area, _ = cv2.intersectConvexConvex(gt[row], pred[col])
            union = gt_area[row] + pred_area[col] - area
            if union > 0:
                iou[row, col] = np.clip(area / union, 0.0, 1.0)
        correct = self.match_predictions(preds["cls"], batch["cls"], torch.as_tensor(iou, device=pred_boxes.device))
        return {"tp": correct.cpu().numpy()}


class RTDETRSegmentationValidator(SegmentationValidator):
    """Validate RT-DETRv4 detections and D-FINE-seg masks with reference post-processing."""

    def __init__(self, dataloader=None, save_dir=None, args=None, _callbacks=None) -> None:
        super().__init__(dataloader, save_dir, args, _callbacks)
        self.mask_downsample_ratio = 4
        self.mask_format = None

    def build_dataset(self, img_path, mode="val", batch=None):
        """Build an RT-DETR dataset that returns polygon-derived instance masks."""
        return RTDETRDataset(
            img_path=img_path,
            imgsz=self.args.imgsz,
            batch_size=batch,
            augment=False,
            hyp=self.args,
            rect=False,
            cache=self.args.cache or None,
            single_cls=self.args.single_cls or False,
            prefix=colorstr(f"{mode}: "),
            classes=self.args.classes,
            data=self.data,
            task="segment",
        )

    def init_metrics(self, model: torch.nn.Module) -> None:
        """Initialize box/mask metrics and read the mask stride from the integrated head."""
        super().init_metrics(model)
        head = _find_rtdetrv4_head(model)
        metadata = getattr(model, "metadata", None) or {}
        self.mask_format = getattr(head, "mask_format", metadata.get("mask_format"))
        self.mask_downsample_ratio = int(
            getattr(head, "mask_downsample_ratio", metadata.get("mask_downsample_ratio", 4))
        )

    def postprocess(self, preds) -> list[dict[str, torch.Tensor]]:
        """Decode GTR/MaskDINO mask logits or D-FINE-seg probabilities for mask AP evaluation."""
        if not isinstance(preds, (list, tuple)) or len(preds) < 2:
            raise TypeError("RT-DETRv4 segmentation expects (detections, mask_values[, raw_outputs]).")
        detections, mask_values = preds[:2]
        bboxes, scores, labels = detections.split((4, 1, 1), dim=-1)
        scores, labels = scores.squeeze(-1), labels.squeeze(-1)
        input_size = (
            int(mask_values.shape[-2] * self.mask_downsample_ratio),
            int(mask_values.shape[-1] * self.mask_downsample_ratio),
        )
        scale = bboxes.new_tensor([input_size[1], input_size[0], input_size[1], input_size[0]])
        bboxes = ops.xywh2xyxy(bboxes) * scale
        results = []
        native = self.process is ops.process_mask_native
        use_logits = self.mask_format in {"gtr_logits", "maskdino_logits"}
        for bbox, score, label, values in zip(bboxes, scores, labels, mask_values):
            keep = instance_keep_indices(
                bbox,
                score,
                label,
                self.args.conf,
                None if use_logits else getattr(self.args, "iou", 0.7),
                self.args.max_det,
                getattr(self.args, "classes", None),
            )
            bbox, score, label = bbox[keep], score[keep], label[keep]
            values = values[keep]
            mask_size = tuple(dim // 4 for dim in input_size) if use_logits else values.shape[-2:]
            mask_size = input_size if native else mask_size
            resized = resize_mask_values(values, mask_size)
            if use_logits:
                masks = resized.gt(0.0)
            else:
                mask_scale = bbox.new_tensor([mask_size[1] / input_size[1], mask_size[0] / input_size[0]] * 2)
                masks = cleanup_instance_masks(resized.gt(0.5), bbox * mask_scale)
            result = {"bboxes": bbox, "conf": score, "cls": label, "masks": masks}
            if use_logits and (self.args.save_json or self.args.save_txt):
                result["mask_logits"] = values
            results.append(result)
        return results

    def scale_preds(self, predn, pbatch):
        """Serialize GTR/MaskDINO masks from logits directly at the original image resolution."""
        if "mask_logits" not in predn:
            return super().scale_preds(predn, pbatch)
        h, w = pbatch["ori_shape"]
        ih, iw = pbatch["imgsz"]
        return {
            **predn,
            "bboxes": predn["bboxes"] * predn["bboxes"].new_tensor((w / iw, h / ih, w / iw, h / ih)),
            "masks": resize_mask_values(predn["mask_logits"], (h, w)).gt(0.0).byte(),
        }


class RTDETRPoseValidator(PoseValidator):
    """Validate the EdgeCrafter instance/joint-token pose decoder with box and OKS metrics."""

    def build_dataset(self, img_path, mode="val", batch=None):
        """Build an RT-DETR dataset that returns keypoint targets."""
        return RTDETRDataset(
            img_path=img_path,
            imgsz=self.args.imgsz,
            batch_size=batch,
            augment=False,
            hyp=self.args,
            rect=False,
            cache=self.args.cache or None,
            single_cls=self.args.single_cls or False,
            prefix=colorstr(f"{mode}: "),
            classes=self.args.classes,
            data=self.data,
            task="pose",
        )

    def postprocess(self, preds) -> list[dict[str, torch.Tensor]]:
        """Convert normalized NMS-free pose output to model-input pixel coordinates."""
        if isinstance(preds, (list, tuple)):
            preds = preds[0]
        nk, ndim = self.kpt_shape
        expected = 6 + nk * ndim
        if preds.shape[-1] != expected:
            raise ValueError(f"Expected RT-DETRv4 pose output width {expected}, received {preds.shape[-1]}.")
        h, w = _image_size(self.args.imgsz)
        bboxes, scores, labels, keypoints = preds.split((4, 1, 1, nk * ndim), dim=-1)
        scores, labels = scores.squeeze(-1), labels.squeeze(-1)
        bboxes = ops.xywh2xyxy(bboxes) * bboxes.new_tensor([w, h, w, h])
        keypoints = keypoints.view(*keypoints.shape[:2], nk, ndim).clone()
        keypoints[..., 0] *= w
        keypoints[..., 1] *= h
        selected = _confidence_mask(scores, labels, self.args)
        return [
            {"bboxes": bbox[m], "conf": score[m], "cls": label[m], "keypoints": kpts[m]}
            for bbox, score, label, kpts, m in zip(bboxes, scores, labels, keypoints, selected)
        ]
