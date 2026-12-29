"""Load official GTR Objects365 backbone or GTRSeg COCO EMA tensors."""

from __future__ import annotations

from pathlib import Path

from ultralytics.utils import LOGGER, ROOT, YAML

from ..pretrained import load_state_dict, normalize_source_key
from .backbone import GTRBackbone
from .projector import GTRProjector

REPO_ID = "Phoenix8125/GTR"
REVISION = "9fc62c8c2b2c976835d0f1c1ffc544dbc0f9e29f"


def _checkpoint_path(source, scale, segmentation):
    if source is True or source == "auto":
        source = "coco" if segmentation else "obj365"
    if source in {"obj365", "coco"}:
        if source == "coco" and not segmentation:
            raise ValueError("GTR COCO segmentation checkpoints require a native GTR segmentation YAML.")
        if scale not in {"s", "m", "l", "x"}:
            raise ValueError("Set gtr_scale to s/m/l/x in the model YAML or pass a local GTR checkpoint.")
        try:
            from huggingface_hub import hf_hub_download
        except ImportError as error:
            raise ImportError("Install huggingface-hub or pass a local path to gtr_pretrained.") from error
        filename = f"seg/gtrseg_{scale}_coco.pth" if source == "coco" else f"obj365/gtr_{scale}_obj365.pth"
        return Path(hf_hub_download(repo_id=REPO_ID, filename=filename, revision=REVISION)), source == "coco"

    path = Path(source).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"GTR checkpoint not found: {path}")
    return path, path.name in {f"gtrseg_{size}_coco.pth" for size in "smlx"}


def _matching_state(target, source, prefix, description, remap=None):
    result, incompatible = {}, []
    for key, tensor in target.state_dict().items():
        value = source.get(prefix + key)
        if value is not None and remap is not None:
            value = remap(key, value, tensor)
        if value is not None and value.shape == tensor.shape:
            result[key] = value
        elif not key.endswith(".num_batches_tracked"):
            incompatible.append(key)
    if incompatible:
        examples = ", ".join(incompatible[:6])
        raise ValueError(
            f"{description} has {len(incompatible)} missing or incompatible tensors ({examples}). Check the GTR scale and YAML."
        )
    return result


def load_gtr_pretrained(model, source="auto"):
    """Load an official or extracted GTR state dictionary, validating every component before updating the model."""
    if source is False:
        return {}
    backbone = next((layer for layer in model.model if isinstance(layer, GTRBackbone)), None)
    if backbone is None:
        raise TypeError("GTR initialization requires a GTRBackbone layer in the model YAML.")
    head = model.model[-1]
    segmentation = getattr(head, "mask_format", None) == "gtr_logits"
    path, official_coco = _checkpoint_path(source, model.yaml.get("gtr_scale"), segmentation)
    state = {normalize_source_key(key): tensor for key, tensor in load_state_dict(path, "GTR").items()}
    stem = "patch_embed.convs.0.conv.weight"
    prefix = next(
        (p for p in ("backbone.backbone._model.", "backbone._model.", "_model.", "backbone.", "") if p + stem in state),
        None,
    )
    if prefix is None:
        raise ValueError(f"{path} does not contain a GTR Spatial SwiGLU backbone.")
    weights = [("backbone", backbone._model, _matching_state(backbone._model, state, prefix, "GTR backbone"))]
    has_mask_head = "decoder.decoder.segmentation_head.bias" in state
    update_names = False
    if segmentation and has_mask_head:
        projector = next(layer for layer in model.model if isinstance(layer, GTRProjector))
        weights.append(("projector", projector, _matching_state(projector, state, "encoder.", "GTR projector")))

        names = model.names
        rows = {}
        if official_coco:
            coco_names = YAML.load(ROOT / "cfg/datasets/coco.yaml")["names"]
            update_names = head.nc == len(coco_names) and all(str(names.get(i)) == str(i) for i in range(head.nc))
            lookup = {name.casefold(): i for i, name in coco_names.items()}
            rows = (
                dict(enumerate(range(head.nc)))
                if update_names
                else {i: lookup[str(name).casefold()] for i, name in names.items() if str(name).casefold() in lookup}
            )

        def remap(key, tensor, target):
            if not key.startswith(
                ("enc_score_head.", "enc_score_head_group.", "dec_score_head.", "denoising_class_embed.")
            ):
                return tensor
            if tensor.shape[1:] != target.shape[1:]:
                return tensor
            if not official_coco:
                return tensor if tensor.shape == target.shape else target
            has_padding = key.startswith("denoising_class_embed.")
            if tensor.shape[0] != 80 + has_padding:
                return None
            result = target.clone()
            for dst, src in rows.items():
                result[dst] = tensor[src].to(result)
            if has_padding:
                result[-1] = tensor[-1].to(result)
            return result

        weights.append(
            ("decoder", head.decoder, _matching_state(head.decoder, state, "decoder.", "GTR decoder", remap))
        )
    elif official_coco and segmentation:
        raise ValueError(f"{path} does not contain the GTR instance mask decoder.")

    for _, module, tensors in weights:
        module.load_state_dict(tensors, strict=False)
    if update_names:
        model.names = coco_names
    counts = {component: len(tensors) for component, _, tensors in weights}
    LOGGER.info(f"Loaded GTR weights from {path.name}: {counts}.")
    return {"checkpoint": str(path), "tensors": counts}
