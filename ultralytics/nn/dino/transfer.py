# Ultralytics AGPL-3.0
"""Map dino.1 checkpoint keys into a modular graph when initializing it via model.load()."""

from torch import nn

from ..rtdetrv4.hgnetv2 import ImageNetNormalize
from .decoder import DINOQueryDecoder
from .heads import DINODetectDecoder
from .pyramid import (
    DINOEncoderInput,
    DINOEncoderLayer,
    DINOInputProj,
    DINOQuerySelect,
    DINOResizeAdd,
    MaskDINOProjection,
)


def remap_dino_state(state, source, target):
    """Move only recognized legacy head tensors. The caller filters by key and shape before copying."""
    src = getattr(source, "model", None)
    dst = target.model
    if not isinstance(src, (nn.Sequential, nn.ModuleList)) or not len(src):
        return state
    if not isinstance(src[-1], DINODetectDecoder) or isinstance(dst[-1], DINODetectDecoder):
        return state
    if not isinstance(dst[-1], DINOQueryDecoder) or src[-1].task != dst[-1].task:
        return state

    # ImageNetNormalize has non-persistent buffers. A .pt saved in half precision can
    # carry rounded statistics that affect the order of top-k encoder proposals.
    for old_layer, new_layer in zip(src, dst):
        if isinstance(old_layer, ImageNetNormalize) and isinstance(new_layer, ImageNetNormalize):
            new_layer.mean.copy_(old_layer.mean)
            new_layer.std.copy_(old_layer.std)

    prefix = f"model.{len(src) - 1}."
    decoder = f"model.{len(dst) - 1}."
    mapping = {}
    layer_num = 0

    def projection(old, index):
        if isinstance(dst[index], DINOInputProj):
            mapping[old] = f"model.{index}."

    for i, module in enumerate(dst):
        path = f"model.{i}."
        if isinstance(module, DINOEncoderInput):
            mapping["level_embed"] = path + "level_embed"
            for level, index in enumerate(module.f):
                projection(f"input_proj.{level}.", index if index >= 0 else i + index)
        elif isinstance(module, DINOQuerySelect):
            for name in ("enc_class.", "enc_output.", "enc_box."):
                mapping[name] = path + name
        elif isinstance(module, DINOResizeAdd):
            lateral = module.f[0]
            projection("lateral.", lateral if lateral >= 0 else i + lateral)
            if i + 1 < len(dst):
                projection("pixel_head.0.", i + 1)
        elif isinstance(module, MaskDINOProjection):
            mapping["pixel_head.2."] = path

        blocks = enumerate(module) if isinstance(module, nn.Sequential) else [(None, module)]
        for j, block in blocks:
            if isinstance(block, DINOEncoderLayer):
                mapping[f"encoder.{layer_num}."] = path if j is None else f"{path}{j}."
                layer_num += 1

    result = {}
    for name, tensor in state.items():
        if name.startswith(prefix):
            key = name[len(prefix) :]
            name = next((new + key[len(old) :] for old, new in mapping.items() if key.startswith(old)), decoder + key)
        result[name] = tensor
    return result
