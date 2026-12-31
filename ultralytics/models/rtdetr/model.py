# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license
"""
Interface for Baidu's RT-DETR, a Vision Transformer-based real-time object detector.

RT-DETR offers real-time performance and high accuracy, excelling in accelerated backends like CUDA with TensorRT.
It features an efficient hybrid encoder and IoU-aware query selection for enhanced detection accuracy.

References:
    https://arxiv.org/pdf/2304.08069.pdf
"""

from __future__ import annotations

from ultralytics.engine.model import Model
from ultralytics.nn.tasks import RTDETRDetectionModel, RTDETROBBModel, RTDETRPoseModel, RTDETRSegmentationModel
from ultralytics.utils.torch_utils import TORCH_1_11

from .predict import RTDETROBBPredictor, RTDETRPosePredictor, RTDETRPredictor, RTDETRSegmentationPredictor
from .train import RTDETROBBTrainer, RTDETRPoseTrainer, RTDETRSegmentationTrainer, RTDETRTrainer
from .val import RTDETROBBValidator, RTDETRPoseValidator, RTDETRSegmentationValidator, RTDETRValidator


class RTDETR(Model):
    """Interface for Baidu's RT-DETR model, a Vision Transformer-based real-time object detector.

    This model provides real-time performance with high accuracy. It supports efficient hybrid encoding, IoU-aware query
    selection, and adaptable inference speed.

    Attributes:
        model (str): Path to the pre-trained model.

    Methods:
        task_map: Return a task map for RT-DETR, associating tasks with corresponding Ultralytics classes.

    Examples:
        Initialize RT-DETR with a pre-trained model
        >>> from ultralytics import RTDETR
        >>> model = RTDETR("rtdetr-l.pt")
        >>> results = model("image.jpg")
    """

    def __init__(self, model: str = "rtdetr-l.pt", task: str | None = None, verbose: bool = False) -> None:
        """Initialize the RT-DETR model with the given pre-trained model file.

        Args:
            model (str): Path to the pre-trained model. Supports .pt, .yaml, and .yml formats.
        """
        assert TORCH_1_11, "RTDETR requires torch>=1.11"
        super().__init__(model=model, task=task, verbose=verbose)

    def train(self, trainer=None, **kwargs):
        """Retain DINO training defaults when fine-tuning a renamed checkpoint."""
        from .train import _dino_defaults, _uses_dino

        if (
            self.ckpt
            and not kwargs.get("resume")
            and not kwargs.get("cfg")
            and _uses_dino(getattr(self.model, "yaml", {}))
        ):
            _dino_defaults(kwargs)
            if self.task == "segment":
                kwargs.setdefault("dfine_seg_pretrained", False)
        return super().train(trainer=trainer, **kwargs)

    @property
    def task_map(self) -> dict:
        """Return a task map for RT-DETR, associating tasks with corresponding Ultralytics classes.

        Returns:
            (dict): A dictionary mapping task names to Ultralytics task classes for the RT-DETR model.
        """
        return {
            "detect": {
                "predictor": RTDETRPredictor,
                "validator": RTDETRValidator,
                "trainer": RTDETRTrainer,
                "model": RTDETRDetectionModel,
            },
            "segment": {
                "predictor": RTDETRSegmentationPredictor,
                "validator": RTDETRSegmentationValidator,
                "trainer": RTDETRSegmentationTrainer,
                "model": RTDETRSegmentationModel,
            },
            "obb": {
                "predictor": RTDETROBBPredictor,
                "validator": RTDETROBBValidator,
                "trainer": RTDETROBBTrainer,
                "model": RTDETROBBModel,
            },
            "pose": {
                "predictor": RTDETRPosePredictor,
                "validator": RTDETRPoseValidator,
                "trainer": RTDETRPoseTrainer,
                "model": RTDETRPoseModel,
            },
        }


class DINO(RTDETR):
    """DINO detector using the shared DETR training, validation and prediction pipeline."""

    def __init__(self, model="dino-hgnetv2-s.yaml", verbose=False):
        super().__init__(
            model=model, task=None if str(model).endswith((".yaml", ".yml")) else "detect", verbose=verbose
        )
        if self.task != "detect":
            raise ValueError("Use DINO for detection and MaskDINO for instance segmentation.")


class MaskDINO(RTDETR):
    """MaskDINO instance segmentation with Ultralytics polygon labels and Results."""

    def __init__(self, model="maskdino-hgnetv2-s-seg.yaml", verbose=False):
        super().__init__(
            model=model, task=None if str(model).endswith((".yaml", ".yml")) else "segment", verbose=verbose
        )
        if self.task != "segment":
            raise ValueError("MaskDINO needs a segmentation model.")
