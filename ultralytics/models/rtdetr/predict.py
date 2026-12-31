# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

import torch

from ultralytics.data.augment import LetterBox
from ultralytics.engine.predictor import BasePredictor
from ultralytics.engine.results import Results
from ultralytics.utils import DEFAULT_CFG, ops

from .postprocess import (
    _find_rtdetrv4_head,
    cleanup_instance_masks,
    detection_columns,
    instance_keep_indices,
    resize_mask_values,
)


class RTDETRPredictor(BasePredictor):
    """RT-DETR (Real-Time Detection Transformer) Predictor extending the BasePredictor class for making predictions.

    This class leverages Vision Transformers to provide real-time object detection while maintaining high accuracy. It
    supports key features like efficient hybrid encoding and IoU-aware query selection.

    Attributes:
        imgsz (int): Image size for inference (must be square and scale-filled).
        args (dict): Argument overrides for the predictor.
        model (torch.nn.Module): The loaded RT-DETR model.
        batch (list): Current batch of processed inputs.

    Methods:
        postprocess: Postprocess raw model predictions to generate bounding boxes and confidence scores.
        pre_transform: Pre-transform input images before feeding them into the model for inference.

    Examples:
        >>> from ultralytics.utils import ASSETS
        >>> from ultralytics.models.rtdetr import RTDETRPredictor
        >>> args = dict(model="rtdetr-l.pt", source=ASSETS)
        >>> predictor = RTDETRPredictor(overrides=args)
        >>> predictor.predict_cli()
    """

    def postprocess(self, preds, img, orig_imgs):
        """Postprocess the raw predictions from the model to generate bounding boxes and confidence scores.

        The method filters detections based on confidence and class if specified in `self.args`. It converts model
        predictions (already top-k selected by the decoder head) to Results objects containing properly scaled bounding
        boxes.

        Args:
            preds (list | tuple): List of [predictions, extra] from the model, where predictions have shape (bs,
                num_queries, 6) with format [cx, cy, w, h, score, class].
            img (torch.Tensor): Processed input images with shape (N, 3, H, W).
            orig_imgs (list | torch.Tensor): Original, unprocessed images.

        Returns:
            (list[Results]): A list of Results objects containing the post-processed bounding boxes, confidence scores,
                and class labels.
        """
        if isinstance(preds, (list, tuple)):
            preds = preds[0]
        legacy = preds.shape[-1] == 6 and len(self.model.names) == 2 and _find_rtdetrv4_head(self.model) is None
        bboxes, scores, labels = detection_columns(preds, legacy=legacy)
        if not isinstance(orig_imgs, list):  # input images are a torch.Tensor, not a list
            orig_imgs = ops.convert_torch2numpy_batch(orig_imgs)[..., ::-1]

        results = []
        for bbox, score, label, orig_img, img_path in zip(bboxes, scores, labels, orig_imgs, self.batch[0]):
            bbox = ops.xywh2xyxy(bbox)
            idx = score.squeeze(-1) > self.args.conf
            if self.args.classes is not None:
                idx = (label == torch.tensor(self.args.classes, device=label.device)).any(1) & idx
            pred = torch.cat([bbox, score, label], dim=-1)[idx]
            pred = pred[pred[:, 4].argsort(descending=True)][: self.args.max_det]
            oh, ow = orig_img.shape[:2]
            pred[..., [0, 2]] *= ow  # scale x coordinates to original width
            pred[..., [1, 3]] *= oh  # scale y coordinates to original height
            results.append(Results(orig_img, path=img_path, names=self.model.names, boxes=pred))
        return results

    def pre_transform(self, im):
        """Pre-transform input images before feeding them into the model for inference.

        The input images are letterboxed to ensure a square aspect ratio and scale-filled.

        Args:
            im (list[np.ndarray]): Input images of shape [(H, W, 3) x N].

        Returns:
            (list): List of pre-transformed images ready for model inference.
        """
        letterbox = LetterBox(self.imgsz, auto=False, scale_fill=True)
        return [letterbox(image=x) for x in im]


class RTDETRSegmentationPredictor(RTDETRPredictor):
    """Predict boxes and query-to-pixel masks with model-specific post-processing."""

    def __init__(self, cfg=DEFAULT_CFG, overrides=None, _callbacks=None) -> None:
        overrides = {} if overrides is None else overrides
        overrides["task"] = "segment"
        super().__init__(cfg, overrides, _callbacks)

    def postprocess(self, preds, img, orig_imgs):
        """Decode native GTR/MaskDINO mask logits or D-FINE-seg mask probabilities into Results."""
        if not isinstance(preds, (list, tuple)) or len(preds) < 2:
            raise TypeError("RT-DETRv4 segmentation expects (detections, mask_values[, raw_outputs]).")
        detections, mask_values = preds[:2]
        metadata = getattr(self.model, "metadata", None) or {}
        head = _find_rtdetrv4_head(self.model)
        use_logits = getattr(head, "mask_format", metadata.get("mask_format")) in {"gtr_logits", "maskdino_logits"}
        bboxes, scores, labels = detections.split((4, 1, 1), dim=-1)
        if not isinstance(orig_imgs, list):
            orig_imgs = ops.convert_torch2numpy_batch(orig_imgs)[..., ::-1]

        results = []
        for bbox, score, label, values, orig_img, img_path in zip(
            bboxes, scores, labels, mask_values, orig_imgs, self.batch[0]
        ):
            score, label = score.squeeze(-1), label.squeeze(-1)
            boxes = ops.xywh2xyxy(bbox)
            keep = instance_keep_indices(
                boxes,
                score,
                label,
                self.args.conf,
                None if use_logits else getattr(self.args, "iou", 0.7),
                self.args.max_det,
                getattr(self.args, "classes", None),
            )
            pred = torch.cat((boxes, score[:, None], label[:, None]), dim=-1)[keep]
            oh, ow = orig_img.shape[:2]
            pred[..., [0, 2]] *= ow
            pred[..., [1, 3]] *= oh
            values = resize_mask_values(values[keep], (oh, ow))
            masks = values.gt(0.0) if use_logits else cleanup_instance_masks(values.gt(0.5), pred[:, :4])
            results.append(Results(orig_img, path=img_path, names=self.model.names, boxes=pred, masks=masks))
        return results


class RTDETROBBPredictor(RTDETRPredictor):
    """Predict NMS-free RiO-DETRv2 oriented boxes through the standard Ultralytics Results API."""

    def __init__(self, cfg=DEFAULT_CFG, overrides=None, _callbacks=None) -> None:
        overrides = {} if overrides is None else overrides
        overrides["task"] = "obb"
        super().__init__(cfg, overrides, _callbacks)

    def pre_transform(self, im):
        """Preserve aspect ratio so image resizing does not distort OBB angles."""
        letterbox = LetterBox(self.imgsz, auto=False, center=False, padding_value=0)
        return [letterbox(image=image) for image in im]

    def postprocess(self, preds, img, orig_imgs):
        """Filter RiO-DETRv2 top-k queries and scale normalized radian OBBs to each source image."""
        if isinstance(preds, (list, tuple)):
            preds = preds[0]
        if preds.shape[-1] != 7:
            raise ValueError(f"Expected RiO-DETRv2 OBB output width 7, received {preds.shape[-1]}.")
        if not isinstance(orig_imgs, list):
            orig_imgs = ops.convert_torch2numpy_batch(orig_imgs)[..., ::-1]
        allowed = None if self.args.classes is None else torch.as_tensor(self.args.classes, device=preds.device)
        input_height, input_width = img.shape[2:]
        scale = preds.new_tensor((input_width, input_height, input_width, input_height))
        results = []
        for prediction, orig_img, img_path in zip(preds, orig_imgs, self.batch[0]):
            boxes, scores, labels = prediction.split((5, 1, 1), dim=-1)
            scores, labels = scores.squeeze(-1), labels.squeeze(-1)
            keep = scores > self.args.conf
            if allowed is not None:
                keep &= (labels[:, None] == allowed[None]).any(1)
            keep = keep.nonzero().squeeze(1)[: self.args.max_det]
            boxes = boxes[keep].clone()
            boxes[:, :4] *= scale
            boxes[:, :4] = ops.scale_boxes(img.shape[2:], boxes[:, :4], orig_img.shape, padding=False, xywh=True)
            boxes = ops.regularize_rboxes(boxes)
            obb = torch.cat((boxes, scores[keep, None], labels[keep, None]), dim=-1)
            results.append(Results(orig_img, path=img_path, names=self.model.names, obb=obb))
        return results


class RTDETRPosePredictor(RTDETRPredictor):
    """Predict EdgeCrafter structured pose output through the standard Ultralytics Results API."""

    def __init__(self, cfg=DEFAULT_CFG, overrides=None, _callbacks=None) -> None:
        overrides = {} if overrides is None else overrides
        overrides["task"] = "pose"
        super().__init__(cfg, overrides, _callbacks)

    def postprocess(self, preds, img, orig_imgs):
        """Convert normalized NMS-free boxes/keypoints directly to source-image coordinates."""
        if isinstance(preds, (list, tuple)):
            preds = preds[0]
        if not isinstance(orig_imgs, list):
            orig_imgs = ops.convert_torch2numpy_batch(orig_imgs)[..., ::-1]
        nk, ndim = self.model.kpt_shape
        expected = 6 + nk * ndim
        if preds.shape[-1] != expected:
            raise ValueError(f"Expected RT-DETRv4 pose output width {expected}, received {preds.shape[-1]}.")

        allowed = None if self.args.classes is None else torch.as_tensor(self.args.classes, device=preds.device)
        results = []
        for prediction, orig_img, img_path in zip(preds, orig_imgs, self.batch[0]):
            bbox, score, label, keypoints = prediction.split((4, 1, 1, nk * ndim), dim=-1)
            score, label = score.squeeze(-1), label.squeeze(-1)
            keep = score > self.args.conf
            if allowed is not None:
                keep &= (label[:, None] == allowed[None]).any(1)
            keep = keep.nonzero().squeeze(1)[: self.args.max_det]
            boxes = torch.cat((ops.xywh2xyxy(bbox), score[:, None], label[:, None]), dim=-1)[keep]
            keypoints = keypoints.view(-1, nk, ndim)[keep].clone()
            oh, ow = orig_img.shape[:2]
            boxes[..., [0, 2]] *= ow
            boxes[..., [1, 3]] *= oh
            keypoints[..., 0] *= ow
            keypoints[..., 1] *= oh
            results.append(Results(orig_img, path=img_path, names=self.model.names, boxes=boxes, keypoints=keypoints))
        return results
