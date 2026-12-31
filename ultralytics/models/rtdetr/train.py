# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

from __future__ import annotations

from copy import copy
from pathlib import Path
from typing import Any

import torch

from ultralytics.models.yolo.detect import DetectionTrainer
from ultralytics.nn.dino import DINOQueryDecoder
from ultralytics.nn.rtdetrv4 import GTRSegmentDecoder, RTDETRv4TaskHead
from ultralytics.nn.tasks import (
    RTDETRDetectionModel,
    RTDETROBBModel,
    RTDETRPoseModel,
    RTDETRSegmentationModel,
    yaml_model_load,
)
from ultralytics.utils import DEFAULT_CFG, LOGGER, RANK, colorstr
from ultralytics.utils.torch_utils import unwrap_model

from .val import (
    RTDETRDataset,
    RTDETROBBDataset,
    RTDETROBBValidator,
    RTDETRPoseValidator,
    RTDETRSegmentationValidator,
    RTDETRValidator,
)

DFINE_SEG_BASE_LR = {"s": 2.5e-4, "m": 1.5e-4, "l": 1.6e-4, "x": 2.0e-4}
DFINE_SEG_BACKBONE_LR = {"s": 6.0e-5, "m": 2.0e-5, "l": 1.0e-5, "x": 2.0e-6}
GTR_SEG_BACKBONE_LR = {"s": 1.5e-5, "m": 1.5e-5, "l": 2.5e-6, "x": 2.5e-6}
RIO_OBB_BASE_LR = {"n": 2.0e-4, "s": 1.0e-4, "m": 1.0e-4, "l": 8.0e-5, "x": 8.0e-5}
RIO_OBB_BACKBONE_LR = {"n": 2.0e-5, "s": 1.0e-5, "m": 1.0e-5, "l": 8.0e-6, "x": 8.0e-6}
RIO_OBB_WEIGHT_DECAY = {"n": 1.0e-4, "s": 1.0e-4, "m": 1.0e-4, "l": 1.25e-4, "x": 1.25e-4}


def _uses_dino(cfg):
    return bool(cfg.get("head")) and cfg["head"][-1][2] in {
        "DINODetectDecoder", "MaskDINOSegmentDecoder", "DINOQueryDecoder", "MaskDINOQueryDecoder"
    }


def _dino_defaults(overrides):
    overrides.setdefault("optimizer", "AdamW")
    overrides.setdefault("lr0", 1e-4)
    overrides.setdefault("momentum", 0.9)
    overrides.setdefault("weight_decay", 1e-4)
    overrides.setdefault("warmup_bias_lr", 0.0)
    overrides.setdefault("clip_grad", 0.1)
    overrides.setdefault("amp", False)
    overrides.setdefault("mosaic", 0.0)
    overrides.setdefault("close_mosaic", 0)
    # Loading an Objects365 backbone is opt-in for the new GTR configurations.
    overrides.setdefault("gtr_pretrained", False)


def _checkpoint_cfg(cfg, weights):
    """A full DINOv3 checkpoint already owns its encoder. Rebuild without the original download/file."""
    if weights is not None and isinstance(cfg, dict) and _uses_dino(cfg):
        from copy import deepcopy

        source = getattr(weights, "yaml", {}).get("backbone", ())
        cfg = deepcopy(cfg)
        for i, layer in enumerate(cfg["backbone"]):
            if layer[2] != "LightlyDINOv3Backbone" or i >= len(source) or source[i][2] != layer[2]:
                continue
            args = layer[3]
            defaults = ["dinov3/vitb16", 256, None, None]
            encoder = (args or defaults)[0]
            if encoder == (source[i][3] or defaults)[0]:
                layer[3] = args[:4] + defaults[len(args):] + [None, False]
    return cfg


def _uses_h2(cfg):
    return any(block[2] == "H2ViTBackbone" for block in cfg.get("backbone", ()))


def _uses_loopdvr(cfg):
    """The stock full-model initializers assume a different backbone or decoder layout."""
    return any(
        block[2] in {
            "LoopDVRBackbone", "LoopRiOv2OBBDecoder", "LoopRTDETRv4SegmentDecoder",
            "LoopRTDETRv4DetectDecoder", "LoopRTDETRv4PoseDecoder",
        }
        for section in ("backbone", "head") for block in cfg.get(section, ())
    )


class RTDETRTrainer(DetectionTrainer):
    """Trainer class for the RT-DETR model developed by Baidu for real-time object detection.

    This class extends the DetectionTrainer class for YOLO to adapt to the specific features and architecture of
    RT-DETR. The model leverages Vision Transformers and has capabilities like IoU-aware query selection and adaptable
    inference speed.

    Attributes:
        loss_names (tuple): Names of the loss components used for training.
        data (dict): Dataset configuration containing class count and other parameters.
        args (dict): Training arguments and hyperparameters.
        save_dir (Path): Directory to save training results.
        test_loader (DataLoader): DataLoader for validation/testing data.

    Methods:
        get_model: Initialize and return an RT-DETR model for object detection tasks.
        build_dataset: Build and return an RT-DETR dataset for training or validation.
        get_validator: Return a DetectionValidator suitable for RT-DETR model validation.

    Examples:
        >>> from ultralytics.models.rtdetr.train import RTDETRTrainer
        >>> args = dict(model="rtdetr-l.yaml", data="coco8.yaml", imgsz=640, epochs=3)
        >>> trainer = RTDETRTrainer(overrides=args)
        >>> trainer.train()

    Notes:
        - F.grid_sample used in RT-DETR does not support the `deterministic=True` argument.
        - AMP training can lead to NaN outputs and may produce errors during bipartite graph matching.
    """

    def __init__(self, cfg=DEFAULT_CFG, overrides: dict | None = None, _callbacks: dict | None = None):
        """Use transformer defaults for fresh LoopDVR or H2ViT detect/pose runs. Keep explicit choices and resumes."""
        overrides = dict(overrides or {})
        if overrides.get("task", "detect") in {"detect", "pose"} and not overrides.get("resume"):
            model_cfg = overrides.get("model")
            if isinstance(model_cfg, (str, Path)) and Path(model_cfg).suffix in {".yaml", ".yml"}:
                model_cfg = yaml_model_load(model_cfg)
            if isinstance(model_cfg, dict) and _uses_dino(model_cfg):
                _dino_defaults(overrides)
            elif isinstance(model_cfg, dict) and (_uses_loopdvr(model_cfg) or _uses_h2(model_cfg)):
                # Bias groups include LoopAdapter's two residual coefficients, initially 1 and 0.
                overrides.setdefault("optimizer", "AdamW")
                if str(overrides["optimizer"]).lower() == "adamw":
                    overrides.setdefault("lr0", 1e-4)
                overrides.setdefault("warmup_bias_lr", 0.0)
                overrides.setdefault("clip_grad", 0.1)
                overrides.setdefault("amp", False)
        super().__init__(cfg, overrides, _callbacks)

    def set_model_names_for_load(self, model):
        """Attach the dataset class names before loading checkpoint weights."""
        if self.data.get("names"):
            model.names = self.data["names"]
        return model

    def set_model_attributes(self):
        """Also guard actual LoopDVR models loaded from checkpoints or wrapped for distillation."""
        super().set_model_attributes()
        core = unwrap_model(self.model)
        core = getattr(core, "student_model", core)
        self.guard_nonfinite_gradients = _uses_loopdvr(getattr(core, "yaml", {}) or {})

    def get_model(self, cfg: dict | None = None, weights: str | None = None, verbose: bool = True):
        """Initialize and return an RT-DETR model for object detection tasks.

        Args:
            cfg (dict, optional): Model configuration.
            weights (str, optional): Path to pre-trained model weights.
            verbose (bool): Verbose logging if True.

        Returns:
            (RTDETRDetectionModel): Initialized model.
        """
        cfg = _checkpoint_cfg(cfg, weights)
        model = RTDETRDetectionModel(cfg, nc=self.data["nc"], ch=self.data["channels"], verbose=verbose and RANK == -1)
        if weights:
            model.load(weights)
        else:
            self._initialize_backbone(model)
        return model

    def _initialize_backbone(self, model):
        """An explicit backbone source applies to fresh models only, never resumed checkpoints."""
        if getattr(self.args, "h2_pretrained", None):
            if self.args.loopdvr_pretrained or self.args.gtr_pretrained:
                raise ValueError("Choose one backbone initializer: h2_pretrained, loopdvr_pretrained or gtr_pretrained.")
            model.load_h2_pretrained(self.args.h2_pretrained)
        elif self.args.loopdvr_pretrained:
            if self.args.gtr_pretrained:
                raise ValueError("Choose just one of loopdvr_pretrained and gtr_pretrained.")
            model.load_loopdvr_pretrained(self.args.loopdvr_pretrained)
        else:
            self._initialize_gtr(model)

    def _initialize_gtr(self, model):
        """Select GTR initialization for fresh YAML models, honoring explicit local or offline overrides."""
        source = self.args.gtr_pretrained
        if source is None and model.yaml.get("gtr_scale") and self.args.pretrained is not False:
            source = "auto"
        if source:
            model.load_gtr_pretrained(source)

    @staticmethod
    def _model_scale(model) -> str | None:
        """Infer an RT-DETRv4 public scale from a visible YAML or composite task head."""
        core = unwrap_model(model)
        if hasattr(core, "student_model"):
            core = core.student_model
        scale = str(getattr(core, "yaml", {}).get("scale", "")).lower()
        if scale in DFINE_SEG_BASE_LR:
            return scale
        head = getattr(core, "model", [None])[-1]
        scale = str(getattr(head, "scale", "")).lower()
        return scale if scale in DFINE_SEG_BASE_LR else None

    @staticmethod
    def _backbone_parameter_ids(model) -> set[int]:
        """Locate the trainable backbone in a composite or YAML-visible graph."""
        core = unwrap_model(model)
        if hasattr(core, "student_model"):
            core = core.student_model
        layers = getattr(core, "model", ())
        head = layers[-1] if len(layers) else None
        if hasattr(head, "backbone"):
            return {id(parameter) for parameter in head.backbone.parameters()}
        backbone_types = {"HGNetv2", "HGNetv2Stem", "HGNetv2Stage", "GTRBackbone", "LoopDVRBackbone", "H2ViTBackbone"}
        return {
            id(parameter)
            for module in layers
            if module.__class__.__name__ in backbone_types
            for parameter in module.parameters()
        }

    def _build_backbone_optimizer(
        self,
        model,
        name,
        lr,
        momentum,
        decay,
        iterations,
        backbone_lr: float | None,
        label: str,
    ):
        """Build an optimizer with a lower HGNetv2 learning rate and no decay on biases/norms."""
        backbone_ids = self._backbone_parameter_ids(model) if backbone_lr is not None else set()
        if str(name).lower() == "adamw" and backbone_lr is not None:
            grouped = {"main_decay": [], "main_no_decay": [], "backbone_decay": [], "backbone_no_decay": []}
            for parameter_name, parameter in unwrap_model(model).named_parameters():
                if not parameter.requires_grad:
                    continue
                prefix = "backbone" if id(parameter) in backbone_ids else "main"
                suffix = "no_decay" if parameter.ndim < 2 or parameter_name.endswith(".bias") else "decay"
                grouped[f"{prefix}_{suffix}"].append(parameter)

            parameter_groups = []
            for group_name, parameters in grouped.items():
                if not parameters:
                    continue
                group_lr = float(backbone_lr) if group_name.startswith("backbone") else float(lr)
                group_decay = 0.0 if group_name.endswith("no_decay") else float(decay)
                parameter_groups.append(
                    {
                        "params": parameters,
                        "lr": group_lr,
                        "weight_decay": group_decay,
                        "param_group": group_name,
                    }
                )
            optimizer = torch.optim.AdamW(parameter_groups, betas=(float(momentum), 0.999))
            LOGGER.info(
                f"{colorstr('optimizer:')} AdamW(base_lr={float(lr):g}, backbone_lr={float(backbone_lr):g}) "
                f"with {sum(len(group['params']) for group in parameter_groups)} unique parameter tensors."
            )
            return optimizer

        optimizer = super().build_optimizer(model, name, lr, momentum, decay, iterations)
        if not backbone_ids:
            return optimizer
        backbone_count = 0
        for group in list(optimizer.param_groups):
            backbone = [parameter for parameter in group["params"] if id(parameter) in backbone_ids]
            remainder = [parameter for parameter in group["params"] if id(parameter) not in backbone_ids]
            if not backbone:
                continue
            backbone_count += len(backbone)
            if remainder:
                group["params"] = remainder
                new_group = {key: value for key, value in group.items() if key != "params"}
                new_group["lr"] = float(backbone_lr)
                new_group.pop("initial_lr", None)
                optimizer.add_param_group({"params": backbone, **new_group})
            else:
                group["lr"] = float(backbone_lr)
                group.pop("initial_lr", None)
        LOGGER.info(f"{label} backbone LR={float(backbone_lr):g} applied to {backbone_count} parameter tensors.")
        return optimizer

    def build_dataset(self, img_path: str, mode: str = "val", batch: int | None = None):
        """Build and return an RT-DETR dataset for training or validation.

        Args:
            img_path (str): Path to the folder containing images.
            mode (str): Dataset mode, either 'train' or 'val'.
            batch (int, optional): Batch size for rectangle training.

        Returns:
            (RTDETRDataset): Dataset object for the specific mode.
        """
        return RTDETRDataset(
            img_path=img_path,
            imgsz=self.args.imgsz,
            batch_size=batch,
            augment=mode == "train",
            hyp=self.args,
            rect=False,
            cache=self.args.cache or None,
            single_cls=self.args.single_cls or False,
            prefix=colorstr(f"{mode}: "),
            classes=self.args.classes,
            data=self.data,
            task=self.args.task,
            fraction=self.args.fraction if mode == "train" else 1.0,
        )

    def get_validator(self):
        """Return an RTDETRValidator suitable for RT-DETR model validation."""
        model = unwrap_model(self.model)
        if hasattr(model, "student_model"):
            model = model.student_model
        self.loss_names = (
            ("l1_loss", "cls_loss", "giou_loss")
            if isinstance(model.model[-1], DINOQueryDecoder)
            else ("box_loss", "cls_loss", "local_loss")
            if isinstance(model.model[-1], RTDETRv4TaskHead)
            else ("giou_loss", "cls_loss", "l1_loss")
        )
        return RTDETRValidator(
            self.test_loader, save_dir=self.save_dir, args=copy(self.args), _callbacks=self.callbacks
        )


class RTDETROBBTrainer(RTDETRTrainer):
    """Fine-tune RiO-DETRv2 detectors through the Ultralytics OBB pipeline."""

    def __init__(self, cfg=DEFAULT_CFG, overrides: dict | None = None, _callbacks: dict | None = None):
        overrides = dict(overrides or {})
        self._rio_obb_lr_explicit = "lr0" in overrides
        self._rio_obb_decay_explicit = "weight_decay" in overrides
        overrides["task"] = "obb"
        overrides.setdefault("optimizer", "AdamW")
        overrides.setdefault("clip_grad", 0.1)
        overrides.setdefault("warmup_epochs", 0.0)
        overrides.setdefault("warmup_bias_lr", 0.0)
        overrides.setdefault("mosaic", 0.5)
        overrides.setdefault("close_mosaic", 12)
        model_path = str(overrides.get("model") or "")
        model_yaml = {}
        if Path(model_path).suffix in {".yml", ".yaml"}:
            model_yaml = yaml_model_load(model_path)
            dataset = model_yaml.get("riov2_dataset", "dota_1_ss")
            scale = model_yaml.get("scale")
            overrides.setdefault("imgsz", 1024 if dataset == "dota_1_ss" else 800)
            if dataset == "aitodr":
                overrides.setdefault("max_det", 900)
            if scale in RIO_OBB_BASE_LR:
                overrides.setdefault("lr0", RIO_OBB_BASE_LR[scale])
                overrides.setdefault("weight_decay", RIO_OBB_WEIGHT_DECAY[scale])
                overrides.setdefault("rio_obb_backbone_lr", RIO_OBB_BACKBONE_LR[scale])
        if overrides.get("rio_obb_pretrained") is None:
            use_rio_weights = overrides.get("pretrained") is not False and not (
                model_yaml.get("gtr_scale") or _uses_loopdvr(model_yaml) or _uses_h2(model_yaml)
            )
            overrides["rio_obb_pretrained"] = "auto" if use_rio_weights else False
        super().__init__(cfg, overrides, _callbacks)

    def get_model(self, cfg: dict | None = None, weights: str | None = None, verbose: bool = True):
        """Build an RT-DETR OBB model and optionally load compatible weights."""
        model = self.set_model_names_for_load(
            RTDETROBBModel(cfg, nc=self.data["nc"], ch=self.data["channels"], verbose=verbose and RANK == -1)
        )
        if weights:
            model.load(weights)
        else:
            self._initialize_backbone(model)
            if self.args.rio_obb_pretrained:
                model.load_rio_obb_pretrained(self.args.rio_obb_pretrained)
        return model

    def build_optimizer(self, model, name="auto", lr=0.001, momentum=0.9, decay=1e-5, iterations=1e5):
        """Apply scale-specific AdamW and lower HGNetv2 learning rates."""
        core = unwrap_model(model)
        scale = getattr(core, "student_model", core).model[-1].scale
        if scale and not self._rio_obb_lr_explicit:
            lr = RIO_OBB_BASE_LR[scale]
            self.args.lr0 = lr
        if scale and not self._rio_obb_decay_explicit:
            decay = RIO_OBB_WEIGHT_DECAY[scale]
            self.args.weight_decay = decay
        backbone_lr = self.args.rio_obb_backbone_lr
        if backbone_lr is None and scale:
            backbone_lr = RIO_OBB_BACKBONE_LR[scale]
        return self._build_backbone_optimizer(model, name, lr, momentum, decay, iterations, backbone_lr, "RiO-DETRv2")

    def build_dataset(self, img_path: str, mode: str = "val", batch: int | None = None):
        """Use ratio-preserving image loading so OBB angles remain geometrically valid."""
        return RTDETROBBDataset(
            img_path=img_path,
            imgsz=self.args.imgsz,
            batch_size=batch,
            augment=mode == "train",
            hyp=self.args,
            rect=False,
            cache=self.args.cache or None,
            single_cls=self.args.single_cls or False,
            prefix=colorstr(f"{mode}: "),
            classes=self.args.classes,
            data=self.data,
            task="obb",
            fraction=self.args.fraction if mode == "train" else 1.0,
        )

    def get_validator(self):
        """Return NMS-free OBB validation and report the two distribution losses separately."""
        self.loss_names = ("box_loss", "cls_loss", "boundary_loss", "angle_loss")
        return RTDETROBBValidator(
            self.test_loader, save_dir=self.save_dir, args=copy(self.args), _callbacks=self.callbacks
        )


class RTDETRSegmentationTrainer(RTDETRTrainer):
    """Train D-FINE-seg, MaskDINO and GTR instance-segmentation heads."""

    def __init__(self, cfg=DEFAULT_CFG, overrides: dict | None = None, _callbacks: dict | None = None):
        overrides = dict(overrides or {})
        model_path = Path(str(overrides.get("model", "")))
        model_yaml = yaml_model_load(model_path) if model_path.suffix in {".yaml", ".yml"} else {}
        if _uses_dino(model_yaml) and not overrides.get("resume"):
            _dino_defaults(overrides)
            overrides["dfine_seg_pretrained"] = False
        self._seg_lr_explicit = "lr0" in overrides
        self._seg_amp_explicit = "amp" in overrides
        self._seg_decay_explicit = "weight_decay" in overrides
        overrides["task"] = "segment"
        overrides.setdefault("overlap_mask", False)
        overrides.setdefault("mask_ratio", 1)
        overrides.setdefault("mosaic", 0.5)
        overrides.setdefault("close_mosaic", 5)
        overrides.setdefault("optimizer", "AdamW")
        overrides.setdefault("clip_grad", 0.1)
        gtr_seg = bool(model_yaml) and model_yaml["head"][-1][2] == "GTRSegmentDecoder"
        if gtr_seg:
            scale = model_yaml.get("scale")
            overrides.setdefault("amp", False)
            overrides.setdefault("lr0", 5e-4)
            overrides.setdefault("dfine_seg_backbone_lr", GTR_SEG_BACKBONE_LR.get(scale))
            overrides.setdefault("weight_decay", 1e-4 if scale in {"s", "m"} else 1.25e-4)
        else:
            overrides.setdefault("weight_decay", 1.25e-4)
        if overrides.get("dfine_seg_pretrained") is None:
            use_dfine_weights = overrides.get("pretrained") is not False and not (
                model_yaml.get("gtr_scale") or _uses_loopdvr(model_yaml) or _uses_h2(model_yaml)
            )
            overrides["dfine_seg_pretrained"] = "auto" if use_dfine_weights else False

        model_stem = model_path.stem.lower()
        scale = next((value for value in DFINE_SEG_BASE_LR if f"rtdetrv4-{value}-seg" in model_stem), None)
        if scale is not None:
            overrides.setdefault("lr0", DFINE_SEG_BASE_LR[scale])
            overrides.setdefault("dfine_seg_backbone_lr", DFINE_SEG_BACKBONE_LR[scale])
        super().__init__(cfg, overrides, _callbacks)

    def get_model(
        self, cfg: dict | str | None = None, weights: str | Path | None = None, verbose: bool = True
    ) -> RTDETRSegmentationModel:
        """Build the integrated RT-DETRv4 segmentation model."""
        cfg = _checkpoint_cfg(cfg, weights)
        model = self.set_model_names_for_load(
            RTDETRSegmentationModel(cfg, nc=self.data["nc"], ch=self.data["channels"], verbose=verbose and RANK == -1)
        )
        gtr_seg = isinstance(model.model[-1], GTRSegmentDecoder)
        if gtr_seg and not self.resume:
            if not self._seg_amp_explicit:
                self.args.amp = False
            if not self._seg_decay_explicit:
                self.args.weight_decay = 1e-4 if self._model_scale(model) in {"s", "m"} else 1.25e-4
        if weights:
            model.load(weights)
        else:
            self._initialize_backbone(model)
            if self.args.dfine_seg_pretrained and not isinstance(
                model.model[-1], (GTRSegmentDecoder, DINOQueryDecoder)
            ):
                model.load_dfine_seg_pretrained(self.args.dfine_seg_pretrained)
        return model

    def build_optimizer(self, model, name="auto", lr=0.001, momentum=0.9, decay=1e-5, iterations=1e5):
        """Build AdamW with the scale-specific low LR used for the pretrained HGNetv2 backbone."""
        core = unwrap_model(model)
        head = getattr(core, "student_model", core).model[-1]
        if isinstance(head, DINOQueryDecoder) and head.segment:
            return self._build_backbone_optimizer(
                model, name, lr, momentum, decay, iterations, self.args.dfine_seg_backbone_lr, "MaskDINO"
            )
        gtr_seg = isinstance(head, GTRSegmentDecoder)
        scale = self._model_scale(core)
        if scale and not self._seg_lr_explicit and not self.resume:
            lr = 5e-4 if gtr_seg else DFINE_SEG_BASE_LR[scale]
            self.args.lr0 = lr
        backbone_lr = self.args.dfine_seg_backbone_lr
        if backbone_lr is None and scale:
            backbone_lr = (GTR_SEG_BACKBONE_LR if gtr_seg else DFINE_SEG_BACKBONE_LR)[scale]

        label = "GTR segmentation" if gtr_seg else "D-FINE-seg"
        return self._build_backbone_optimizer(model, name, lr, momentum, decay, iterations, backbone_lr, label)

    def get_validator(self):
        """Return the mask-aware RT-DETR validator."""
        core = unwrap_model(self.model)
        head = getattr(core, "student_model", core).model[-1]
        self.loss_names = (
            ("l1_loss", "cls_loss", "giou_loss", "mask_loss", "dice_loss")
            if isinstance(head, DINOQueryDecoder) and head.segment
            else ("box_loss", "cls_loss", "local_loss", "mask_loss")
        )
        return RTDETRSegmentationValidator(
            self.test_loader, save_dir=self.save_dir, args=copy(self.args), _callbacks=self.callbacks
        )


class RTDETRPoseTrainer(RTDETRTrainer):
    """Train RT-DETRv4 with EdgeCrafter's structured instance/joint-token pose head."""

    def __init__(
        self, cfg=DEFAULT_CFG, overrides: dict[str, Any] | None = None, _callbacks: dict | None = None
    ) -> None:
        overrides = {} if overrides is None else overrides
        overrides["task"] = "pose"
        super().__init__(cfg, overrides, _callbacks)

    def get_dataset(self) -> dict[str, Any]:
        """Load a pose dataset and require its keypoint schema."""
        data = super().get_dataset()
        if "kpt_shape" not in data:
            raise KeyError(f"No `kpt_shape` in {self.args.data}. See https://docs.ultralytics.com/datasets/pose/")
        return data

    def get_model(
        self, cfg: dict | str | None = None, weights: str | Path | None = None, verbose: bool = True
    ) -> RTDETRPoseModel:
        """Build the integrated RT-DETRv4 pose model with the dataset keypoint shape."""
        model = self.set_model_names_for_load(
            RTDETRPoseModel(
                cfg,
                nc=self.data["nc"],
                ch=self.data["channels"],
                data_kpt_shape=self.data["kpt_shape"],
                verbose=verbose and RANK == -1,
            )
        )
        if weights:
            model.load(weights)
        else:
            self._initialize_backbone(model)
        return model

    def set_model_attributes(self) -> None:
        """Attach class and keypoint metadata used by validators and Results."""
        super().set_model_attributes()
        self.model.kpt_shape = self.data["kpt_shape"]
        kpt_names = self.data.get("kpt_names")
        if not kpt_names:
            names = list(map(str, range(self.model.kpt_shape[0])))
            kpt_names = {i: names for i in range(self.model.nc)}
        self.model.kpt_names = kpt_names

    def get_validator(self):
        """Return the bbox- and OKS-aware RT-DETR pose validator."""
        self.loss_names = "box_loss", "pose_loss", "cls_loss"
        return RTDETRPoseValidator(
            self.test_loader, save_dir=self.save_dir, args=copy(self.args), _callbacks=self.callbacks
        )
