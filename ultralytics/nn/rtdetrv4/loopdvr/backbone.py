"""Ultralytics-facing LoopedViT with explicit architecture parameters and strict release weight loading."""

from __future__ import annotations

from itertools import accumulate
from pathlib import Path

import torch

from .looped_vit import LoopedViT


def validate_groups(sizes, depth=None):
    """Return a nonempty, contiguous partition in logical depth order."""
    if not isinstance(sizes, (tuple, list)) or not sizes or any(type(n) is not int or n < 1 for n in sizes):
        raise ValueError(f"group_sizes must be a list of positive integers, received {sizes!r}")
    if depth is not None and sum(sizes) != depth:
        raise ValueError(f"sum(group_sizes)={sum(sizes)} must match num_layers={depth}")
    return tuple(sizes)


class LoopDVRBackbone(LoopedViT):
    """Consume ImageNet-normalized RGB and return P3/8, P4/16 and P5/32. Indices are zero-based."""

    def __init__(
        self, in_channels=3, embed_dim=192, num_heads=3, ffn_ratio=4.0, proj_dim=None,
        group_sizes=(2, 2, 2, 3, 2, 1), interaction_indexes=(10, 11), adapter_hidden_dim=None,
    ):
        if in_channels != 3:
            raise ValueError("LoopDVR expects RGB input. Use ImageNetNormalize before this layer.")
        if min(embed_dim, num_heads, ffn_ratio) <= 0 or (proj_dim is not None and proj_dim <= 0):
            raise ValueError("LoopDVR widths, num_heads and ffn_ratio must be positive.")
        groups = validate_groups(group_sizes)
        if adapter_hidden_dim is None:
            adapter_hidden_dim = embed_dim
        if type(adapter_hidden_dim) is not int or adapter_hidden_dim < 1:
            raise ValueError("adapter_hidden_dim must be a positive integer.")
        offsets = (0, *accumulate(groups))
        super().__init__(
            group_boundaries=tuple(zip(offsets, offsets[1:])), interaction_indexes=interaction_indexes,
            embed_dim=embed_dim, num_heads=num_heads, ffn_ratio=ffn_ratio, proj_dim=proj_dim,
            adapter_hidden_dim=adapter_hidden_dim,
        )
        self.group_sizes = groups
        self.out_channels = (proj_dim or embed_dim,) * 3
        self.strides = (8, 16, 32)

    def load_pretrained(self, source):
        """Load only the LoopedViT, rejecting incomplete or wrong-scale weights before changing parameters."""
        if isinstance(source, (str, Path)):
            source = torch.load(Path(source).expanduser(), map_location="cpu", weights_only=True)
        if not isinstance(source, dict):
            raise TypeError("Expected a LoopDVR release .pth or a backbone state_dict.")
        state = source.get("state_dict", source)
        if not isinstance(state, dict):
            raise TypeError("Expected a tensor state_dict.")
        prefix = "looped_vit."
        if any(key.startswith(prefix) for key in state):
            state = {key[len(prefix):]: value for key, value in state.items() if key.startswith(prefix)}
        expected = self.state_dict()
        missing = sorted(expected.keys() - state.keys())
        extra = sorted(state.keys() - expected.keys())
        mismatch = sorted(
            name for name in expected.keys() & state.keys()
            if not torch.is_tensor(state[name]) or state[name].shape != expected[name].shape
        )
        if missing or extra or mismatch:
            raise ValueError(
                "LoopDVR backbone mismatch. Check variant and grouping. "
                f"Missing {missing[:3]}, unexpected {extra[:3]}, incompatible {mismatch[:3]}"
            )
        self.load_state_dict(state, strict=True)
        return {"model_id": source.get("model_id", "LoopedViT"), "loaded": len(state)}
