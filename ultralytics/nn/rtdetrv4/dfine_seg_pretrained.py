# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license
"""Import official D-FINE-seg weights into the YAML-visible Ultralytics graph."""

from __future__ import annotations

from pathlib import Path

import torch

from ultralytics.utils import LOGGER
from ultralytics.utils.torch_utils import unwrap_model

from .heads import RTDETRv4Segment
from .pretrained import aifi_suffix, load_state_dict, normalize_source_key

HF_REPO_ID = "ArgoSA/D-FINE-seg"
SUPPORTED_SCALES = frozenset({"s", "m", "l", "x"})


def _find_segment_head(model: torch.nn.Module) -> tuple[torch.nn.Module, int, RTDETRv4Segment]:
    """Return the unwrapped model, sequential index, and D-FINE-seg head."""
    core = unwrap_model(model)
    if hasattr(core, "student_model"):
        core = core.student_model
    layers = getattr(core, "model", None)
    if layers is None:
        raise TypeError("D-FINE-seg pretrained import requires an Ultralytics model with a sequential `model` graph.")
    for index in range(len(layers) - 1, -1, -1):
        if isinstance(layers[index], RTDETRv4Segment):
            return core, index, layers[index]
    raise TypeError("The target model does not contain an RTDETRv4Segment head.")


def _resolve_source(source: str | Path | bool, model: torch.nn.Module, head: RTDETRv4Segment) -> Path:
    """Resolve a local checkpoint or download the official scale-matched COCO segmentation checkpoint."""
    if source is True or str(source).lower() == "auto":
        scale = str(getattr(model, "yaml", {}).get("scale") or getattr(head, "scale", "")).lower()
        if scale not in SUPPORTED_SCALES:
            raise ValueError(f"Cannot infer D-FINE-seg checkpoint scale from model scale '{scale}'.")
        filename = f"dfine_seg_{scale}_coco.pt"
        try:
            from huggingface_hub import hf_hub_download
        except ImportError as error:
            raise ImportError(
                "Automatic D-FINE-seg initialization requires `huggingface_hub`. Install it or pass "
                "`dfine_seg_pretrained=/path/to/dfine_seg_<scale>_coco.pt`."
            ) from error
        return Path(hf_hub_download(repo_id=HF_REPO_ID, filename=filename))

    path = Path(source).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"D-FINE-seg pretrained checkpoint not found: {path}")
    return path


def _decoder_suffix(suffix: str) -> str:
    """Preserve v5 checkpoint names while importing the original MaskDecoder GroupNorm tensors."""
    replacements = {
        "mask_decoder.bn.": "mask_decoder.lateral_norm.",
        "mask_decoder.bn1.": "mask_decoder.up_norm.",
    }
    for source, target in replacements.items():
        if suffix.startswith(source):
            return target + suffix[len(source) :]
    return suffix


def _visible_key(key: str, head_index: int, gtr_backbone: bool = False) -> str | None:
    """Map a reference D-FINE-seg key into a public YAML graph."""
    direct_prefixes = (
        ("backbone.stem.", "model.1."),
        ("backbone.stages.0.", "model.2."),
        ("backbone.stages.1.", "model.3."),
        ("backbone.stages.2.", "model.4."),
        ("backbone.stages.3.", "model.5."),
        ("encoder.input_proj.0.", "model.6."),
        ("encoder.input_proj.1.", "model.7."),
        ("encoder.input_proj.2.", "model.8."),
        ("encoder.lateral_convs.0.", "model.10."),
        ("encoder.fpn_blocks.0.", "model.13."),
        ("encoder.lateral_convs.1.", "model.14."),
        ("encoder.fpn_blocks.1.", "model.17."),
        ("encoder.downsample_convs.0.0.", "model.18."),
        ("encoder.pan_blocks.0.", "model.20."),
        ("encoder.downsample_convs.1.0.", "model.21."),
        ("encoder.pan_blocks.1.", "model.23."),
    )
    if gtr_backbone and key.startswith(("backbone.", "encoder.input_proj.")):
        return None
    offset = head_index - 24 if gtr_backbone else 0
    encoder_layer = "encoder.encoder.0.layers.0."
    if key.startswith(encoder_layer):
        return f"model.{9 + offset}." + aifi_suffix(key[len(encoder_layer) :])
    if key.startswith("decoder."):
        return f"model.{head_index}.decoder." + _decoder_suffix(key[len("decoder.") :])
    for source, target in direct_prefixes:
        if key.startswith(source):
            if offset:
                target = f"model.{int(target.split('.')[1]) + offset}."
            return target + key[len(source) :]
    return None


def _composite_key(key: str, head_index: int) -> str | None:
    """Map a reference key into the legacy composite RTDETRv4Segment graph."""
    prefix = f"model.{head_index}."
    encoder_layer = "encoder.encoder.0.layers.0."
    if key.startswith(encoder_layer):
        return prefix + "encoder.encoder.0.0." + aifi_suffix(key[len(encoder_layer) :])
    if key.startswith("decoder."):
        return prefix + "decoder." + _decoder_suffix(key[len("decoder.") :])
    if key.startswith(("backbone.", "encoder.")):
        return prefix + key
    return None


def load_dfine_seg_pretrained(model: torch.nn.Module, source: str | Path | bool = "auto") -> dict[str, object]:
    """Load all shape-compatible official D-FINE-seg tensors, requiring the trained mask branch to match."""
    core, head_index, head = _find_segment_head(model)
    path = _resolve_source(source, core, head)
    source_state = load_state_dict(path, "D-FINE-seg")
    target_state = core.state_dict()
    composite = hasattr(head, "backbone")
    gtr_backbone = bool(core.yaml.get("gtr_scale"))
    matched: dict[str, torch.Tensor] = {}
    shape_mismatch: list[str] = []
    unmapped: list[str] = []

    for original_key, value in source_state.items():
        original_key = normalize_source_key(original_key)
        target_key = (
            _composite_key(original_key, head_index)
            if composite
            else _visible_key(original_key, head_index, gtr_backbone)
        )
        if target_key is None or target_key not in target_state:
            unmapped.append(original_key)
        elif target_state[target_key].shape != value.shape:
            shape_mismatch.append(original_key)
        else:
            matched[target_key] = value.to(dtype=target_state[target_key].dtype)

    mask_tensors = sum(".mask_decoder." in key or ".mask_head." in key for key in matched)
    if mask_tensors == 0:
        raise RuntimeError(
            f"No D-FINE-seg mask tensors matched {path}. Use the scale-matched `dfine_seg_<scale>_coco.pt` checkpoint."
        )
    core.load_state_dict(matched, strict=False)
    report = {
        "path": str(path),
        "loaded": len(matched),
        "mask_tensors": mask_tensors,
        "shape_mismatch": len(shape_mismatch),
        "unmapped": len(unmapped),
    }
    LOGGER.info(
        "Loaded D-FINE-seg pretrained initialization: "
        f"{report['loaded']} tensors ({report['mask_tensors']} mask tensors), "
        f"{report['shape_mismatch']} shape mismatches and {report['unmapped']} unmapped tensors."
    )
    return report
