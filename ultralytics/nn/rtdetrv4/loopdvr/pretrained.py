"""Opt-in LoopDet release download and backbone-only initialization."""

from __future__ import annotations

from pathlib import Path

import torch

from ..pretrained import sha256_file
from .backbone import LoopDVRBackbone

RELEASE = "https://github.com/Siruuui/LoopDVR_Weights/releases/download/v1.0"
DIGESTS = {
    "s": "67b11c0d6b20096362b6f3e6930bd9748a4083cc3e4affa93c8689bf29c3d307",
    "m": "d07cc40aa60d3235d72f8df1470c9715bb76403603daaffe20edac08a4866829",
    "l": "9a8883a4b723a28c5bf8aab7fd03fed7750f905dd6e4cbcd1ce2f35eb779b83a",
    "x": "b1064a4ad5c409a8f2de81691a006c771faa673d76d5bc7d9685c19a5c97ad3d",
}


def _release_path(scale):
    if scale not in DIGESTS:
        raise ValueError("For auto loading, specify scale: s, m, l or x in the LoopDVR YAML.")
    directory = Path(torch.hub.get_dir()) / "checkpoints"
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"loopdet-{scale}.pth"
    if not path.is_file():
        torch.hub.download_url_to_file(f"{RELEASE}/{path.name}", str(path), hash_prefix=DIGESTS[scale])
    if sha256_file(path) != DIGESTS[scale]:
        raise ValueError(f"Unexpected SHA256 for {path}. Check the cached file or select a local .pth.")
    return path


def load_loopdvr_pretrained(model, source="auto"):
    backbones = [layer for layer in model.model if isinstance(layer, LoopDVRBackbone)]
    if len(backbones) != 1:
        raise ValueError("loopdvr_pretrained requires exactly one LoopDVRBackbone in the model YAML.")
    if source is True or source == "auto":
        source = _release_path(model.yaml.get("scale"))
    return backbones[0].load_pretrained(source)
