# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license
"""Shared checkpoint loading and integrity helpers for RT-DETRv4 integrations."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from pathlib import Path

import torch

from ultralytics.utils.patches import torch_load
from ultralytics.utils.torch_utils import TORCH_1_13


def extract_state_dict(checkpoint, description: str) -> dict[str, torch.Tensor]:
    """Extract a tensor state dict from raw, model, state-dict, or EMA checkpoint containers."""
    visited: set[int] = set()

    def extract(candidate):
        if candidate is None or id(candidate) in visited:
            return None
        visited.add(id(candidate))
        if isinstance(candidate, torch.nn.Module):
            return candidate.float().state_dict()
        if isinstance(candidate, Mapping):
            tensors = {str(key): value for key, value in candidate.items() if isinstance(value, torch.Tensor)}
            if tensors and len(tensors) == len(candidate):
                return tensors
            for key in ("module", "ema", "model", "state_dict"):
                if key in candidate:
                    state = extract(candidate[key])
                    if state is not None:
                        return state
        return None

    state = extract(checkpoint)
    if state is None:
        raise TypeError(f"The {description} checkpoint does not contain a tensor state dict.")
    return state


def load_state_dict(path: str | Path, description: str) -> dict[str, torch.Tensor]:
    """Safely load only tensors from a trusted checkpoint path."""
    kwargs = {"map_location": "cpu"}
    if TORCH_1_13:
        kwargs["weights_only"] = True
    return extract_state_dict(torch_load(path, **kwargs), description)


def normalize_source_key(key: str) -> str:
    """Remove distributed and wrapper prefixes while retaining the model component namespace."""
    while key.startswith("module."):
        key = key[7:]
    if key.startswith("model.") and key[6:].startswith(("backbone.", "encoder.", "decoder.")):
        key = key[6:]
    return key


def aifi_suffix(suffix: str) -> str:
    """Map reference TransformerEncoderLayer names to Ultralytics AIFI names."""
    replacements = {"self_attn.": "ma.", "linear1.": "fc1.", "linear2.": "fc2."}
    for source, target in replacements.items():
        if suffix.startswith(source):
            return target + suffix[len(source) :]
    return suffix


def sha256_file(path: str | Path) -> str:
    """Return a streaming SHA-256 digest without loading a checkpoint into memory."""
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
