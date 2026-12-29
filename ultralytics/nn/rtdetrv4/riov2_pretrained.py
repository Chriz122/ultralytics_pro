"""Load official, scale-matched RiO-DETRv2 EMA detector checkpoints."""

from __future__ import annotations

import re
from pathlib import Path

from ultralytics.utils import LOGGER

from .dinov3_backbone import LightlyDINOv3Backbone
from .gtr.backbone import GTRBackbone
from .heads import RiOv2OBB, RiOv2OBBDecoder
from .hgnetv2 import HGNetv2Stage, HGNetv2Stem
from .hybrid_encoder import RiOv2Conv, RiOv2CSP, RTDETRv4InputProj
from .pretrained import aifi_suffix, load_state_dict, normalize_source_key, sha256_file

REPO_ID = "RicePasteM/RiO-DETRv2"
REVISION = "5f578f57929aded1962ebf8c5584a4771461124f"
# Official SHA256SUMS at the release revision above.
CHECKSUMS = {
    "aitodr/riov2_hgnetv2_m_aitodr.pth": "a78f0316258412a7119381902ca7426840c64f7be796971f9feea7a5f1dee1c3",
    "aitodr/riov2_hgnetv2_x_aitodr.pth": "216c2b079b54e5e0acaffb3ce43ac8bb30b1e4f96b3b8f2131f56887007a42ce",
    "diorr/riov2_hgnetv2_l_diorr.pth": "e5a8d6a477ccf30b44da710f932babbbf5e798fa200f45c1680b931f88f19bbc",
    "diorr/riov2_hgnetv2_m_diorr.pth": "fee58e76a3ac8a8b806cdeee0b471c3d260504c75065aa16b773db520ce33887",
    "diorr/riov2_hgnetv2_n_diorr.pth": "b5a30c69089e4be6b3284105c98475c1b007a117fbd3c6395b017111414595ff",
    "diorr/riov2_hgnetv2_s_diorr.pth": "1704d13d5dbc5be71ea72d0df52b5332b2b03c17afc5e24fd04645f19395b41b",
    "diorr/riov2_hgnetv2_x_diorr.pth": "5b98009cd6e7e0b823755266b8b9daa75dae3fe9ec9ffa8d31d48e6b65e93b72",
    "dota_1_ss/riov2_hgnetv2_l_dota_1_ss.pth": "e09ecc75cc2271c3e56062005d099755394ee6fd9729aa6a14eab74d66d0f22b",
    "dota_1_ss/riov2_hgnetv2_m_dota_1_ss.pth": "dea2350c1ff5b289a1151e0a02f9ee856a3db4d130e489b2a9b85c309792c4a7",
    "dota_1_ss/riov2_hgnetv2_n_dota_1_ss.pth": "5e132e6582014a2cfe40ebbd476329f8feef5e408f70c2c3b1db1df5da6cdc74",
    "dota_1_ss/riov2_hgnetv2_s_dota_1_ss.pth": "94c34fe46d4e164ed96e16b41d5b3a13df5fa27868a0ead4e610055f31da261a",
    "dota_1_ss/riov2_hgnetv2_x_dota_1_ss.pth": "6b73febbbd71ae78fb61606b9f2006e143a6d7b41419f665c02dfc99448217ce",
}
SOURCE_CLASSES = {
    "dota_1_ss": (
        "plane", "baseball-diamond", "bridge", "ground-track-field", "small-vehicle", "large-vehicle", "ship",
        "tennis-court", "basketball-court", "storage-tank", "soccer-ball-field", "roundabout", "harbor",
        "swimming-pool", "helicopter",
    ),
    "diorr": (
        "airplane", "airport", "baseballfield", "basketballcourt", "bridge", "chimney", "expressway-service-area",
        "expressway-toll-station", "dam", "golffield", "groundtrackfield", "harbor", "overpass", "ship", "stadium",
        "storagetank", "tenniscourt", "trainstation", "vehicle", "windmill",
    ),
    "aitodr": ("airplane", "bridge", "storage-tank", "ship", "swimming-pool", "vehicle", "person", "wind-mill"),
}


def _resolve_source(source, scale, default_dataset):
    if source is True:
        source = "auto"
    path = Path(source).expanduser()
    if path.is_file():
        # A known filename carries a known class order and must match the release's digest.
        release = next((name for name in CHECKSUMS if Path(name).name == path.name), None)
        return path, release

    dataset = default_dataset if str(source).lower() == "auto" else str(source).lower()
    if dataset not in SOURCE_CLASSES:
        if path.suffix:
            raise FileNotFoundError(f"RiO-DETRv2 checkpoint not found: {path}")
        raise ValueError(f"Use one of auto, {', '.join(SOURCE_CLASSES)}, or a local RiO-DETRv2 .pth path.")
    release = f"{dataset}/riov2_hgnetv2_{scale}_{dataset}.pth"
    if release not in CHECKSUMS:
        raise ValueError(f"RiO-DETRv2 {dataset} checkpoints are available for M and X.")
    try:
        from huggingface_hub import hf_hub_download
    except ImportError as error:
        raise ImportError("Install huggingface-hub or set rio_obb_pretrained to a local RiO-DETRv2 .pth.") from error
    return Path(hf_hub_download(repo_id=REPO_ID, filename=release, revision=REVISION)), release


def _name_key(name):
    return re.sub(r"[^a-z0-9]", "", str(name).lower())


def _mapped_classifier(source, target, source_count, target_count, rows, denoising):
    if source.shape[0] != source_count + denoising or source.shape[1:] != target.shape[1:]:
        return None
    result = target.clone()
    result[:target_count] = source[:source_count].float().mean(dim=0).to(result)
    for dst, src in rows.items():
        result[dst] = source[src].to(result)
    if denoising:
        result[target_count] = source[source_count].to(result)
    return result


def _aifi_key(key):
    match = re.fullmatch(r"encoder\.encoder\.(\d+)\.layers\.(\d+)\.(.+)", key)
    if match:
        stage, layer, suffix = match.groups()
        return f"encoder.encoder.{stage}.{layer}.{aifi_suffix(suffix)}"
    return key


def riov2_layout(model):
    """Map the v10 RiO component namespace to module paths in either model graph."""
    from ultralytics.nn.modules import AIFI

    head = model.model[-1]
    if not isinstance(head, RiOv2OBB):
        raise TypeError("RiO-DETRv2 checkpoints require a RiO-DETRv2 OBB head.")
    if not isinstance(head, RiOv2OBBDecoder):
        return {"backbone": "model.0", "encoder": "model.1.encoder", "decoder": "model.1.decoder"}

    layout = {"decoder": f"model.{head.i}.decoder"}
    counts = {}
    for i, layer in enumerate(model.model[:-1]):
        if isinstance(layer, HGNetv2Stem):
            name = "backbone.stem"
        elif isinstance(layer, (LightlyDINOv3Backbone, GTRBackbone)):
            name = "backbone"
        else:
            if isinstance(layer, HGNetv2Stage):
                component = "backbone.stages"
            elif isinstance(layer, RTDETRv4InputProj):
                component = "encoder.input_proj"
            elif isinstance(layer, AIFI):
                component = "encoder.encoder.0"
            elif isinstance(layer, RiOv2Conv):
                component = "encoder.lateral_convs" if layer.stride == 1 else "encoder.downsample_convs"
            elif isinstance(layer, RiOv2CSP):
                component = "encoder.pan_blocks" if counts.get("encoder.downsample_convs") else "encoder.fpn_blocks"
            else:
                continue
            index = counts.get(component, 0)
            counts[component] = index + 1
            name = f"{component}.{index}"
        layout[name] = f"model.{i}"
    return layout


def riov2_state_keys(model):
    """Return the canonical and native tensor keys of a RiO-DETRv2 model."""
    layout = {native: canonical for canonical, native in riov2_layout(model).items()}
    keys = {}
    for key in model.state_dict():
        prefix, _, suffix = key.rpartition(".")
        while prefix and prefix not in layout:
            prefix, _, part = prefix.rpartition(".")
            suffix = part + "." + suffix
        if prefix:
            keys[f"{layout[prefix]}.{suffix}"] = key
    return keys


def load_riov2_pretrained(model, source="auto"):
    """Load compatible v2 detector tensors, with all core tensors required before mutation."""
    if source is False:
        return {}
    head = model.model[-1]
    keys = riov2_state_keys(model)
    path, release = _resolve_source(source, head.scale, model.yaml.get("riov2_dataset", "dota_1_ss"))
    digest = sha256_file(path)
    if release and digest != CHECKSUMS[release]:
        raise ValueError(f"RiO-DETRv2 checkpoint SHA-256 mismatch: {path}")
    if release is None:
        release = next((name for name, expected in CHECKSUMS.items() if digest == expected), None)
    state = {normalize_source_key(key): value for key, value in load_state_dict(path, "RiO-DETRv2").items()}
    if not all(key in state for key in ("decoder.dec_angle_head.0.layers.2.weight",
                                       "decoder.decoder.angle_lqe.angle_conf.layers.0.weight",
                                       "decoder.tgt_embed.weight", "decoder.enc_score_head.bias")):
        raise ValueError(f"{path} is incompatible with the released RiO-DETRv2 OBB architecture.")

    source_count = state["decoder.enc_score_head.bias"].numel()
    dataset = release.split("/", 1)[0] if release else None
    source_names = SOURCE_CLASSES[dataset] if dataset else ()
    if dataset and source_count != len(source_names):
        raise ValueError(f"Unexpected classifier width in the {dataset} RiO-DETRv2 checkpoint.")
    target_names = getattr(model, "names", {})
    apply_names = (
        dataset and head.nc == source_count
        and all(str(target_names.get(i)) == str(i) for i in range(head.nc))
    )
    if apply_names:
        target_names = dict(enumerate(source_names))
    lookup = {_name_key(name): index for index, name in enumerate(source_names)}
    rows = {index: lookup[key] for index, name in target_names.items() if (key := _name_key(name)) in lookup}

    alternate_backbone = next(
        (layer for layer in model.model if isinstance(layer, (LightlyDINOv3Backbone, GTRBackbone))), None
    )
    skipped = ("backbone.", "encoder.input_proj.") if alternate_backbone is not None else ()
    native_state = model.state_dict()
    target_state = {key: native_state[value] for key, value in keys.items() if not key.startswith(skipped)}
    transfer = {}
    mismatched = []
    for key, value in state.items():
        key = _aifi_key(key)
        target = target_state.get(key)
        if target is None:
            continue
        if key.startswith(("decoder.enc_score_head.", "decoder.dec_score_head.", "decoder.denoising_class_embed.")):
            value = _mapped_classifier(
                value, target, source_count, head.nc, rows, key.startswith("decoder.denoising_class_embed."),
            )
        elif key == "decoder.tgt_embed.weight" and value.shape[1:] == target.shape[1:]:
            if value.shape[0] >= target.shape[0]:
                value = value[:target.shape[0]]
        if value is None or value.shape != target.shape:
            mismatched.append(key)
        else:
            transfer[key] = value

    optional = ("decoder.denoising_class_embed.",)
    missing = [
        key for key in target_state.keys() - transfer.keys()
        if not key.startswith(optional) and not key.endswith(".num_batches_tracked")
    ]
    if missing or mismatched:
        bad = ", ".join(sorted(set(missing + mismatched))[:10])
        raise ValueError(
            f"RiO-DETRv2 {head.scale.upper()} checkpoint has {len(set(missing + mismatched))} incompatible "
            f"tensors ({bad}). Use the same model scale and query preset as the release."
        )

    model.load_state_dict({keys[key]: value for key, value in transfer.items()}, strict=False)
    if apply_names:
        model.names = target_names
    counts = {part: sum(key.startswith(part + ".") for key in transfer) for part in ("backbone", "encoder", "decoder")}
    LOGGER.info(f"Loaded RiO-DETRv2 {head.scale.upper()} from {path.name}: {counts}, "
                f"matched class names={len(rows)}/{head.nc}.")
    if alternate_backbone is not None:
        LOGGER.info(f"RiO-DETRv2 transferred neck and decoder to {type(alternate_backbone).__name__}.")
    return {"checkpoint": str(path), "dataset": dataset, "tensors": counts, "matched_classes": len(rows)}
