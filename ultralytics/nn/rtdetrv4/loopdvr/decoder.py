"""LoopDVR-style recurrent refinement for the four YAML-visible Ultralytics decoders.

The host decoders still own proposals, denoising, references, distribution accumulation, masks,
per-step supervision and output formatting. Only block and prediction-head selection changes.
Based on LoopDVR (2026), decoder_common.py, detection.py and pose.py, Apache-2.0.
"""

from __future__ import annotations

from functools import partial
from itertools import accumulate

from torch import nn

from ..dfine_utils import weighting_function
from ..heads import RiOv2OBBDecoder, RTDETRv4DetectDecoder, RTDETRv4PoseDecoder, RTDETRv4SegmentDecoder
from .backbone import validate_groups
from .loop_adapter import LoopAdapter


class GroupedHeads(nn.Module):
    """Index by logical step, registering each physical prediction head just once."""

    def __init__(self, modules, group_sizes):
        super().__init__()
        if len(modules) != sum(group_sizes):
            raise ValueError("Head count must match the number of refinement steps.")
        self.layer_to_group = tuple(g for g, size in enumerate(group_sizes) for _ in range(size))
        self.groups = nn.ModuleList(modules[end - 1] for end in accumulate(group_sizes))

    def __len__(self):
        return len(self.layer_to_group)

    def __getitem__(self, step):
        return self.groups[self.layer_to_group[step]]


class LoopLayers(nn.Module):
    """Iterate over logical steps with the host layer's positional or keyword calling convention.

    The transient partials carry only the step number. Parameters live in one ModuleList per set,
    so optimizers, EMA and state_dict see no extra copies of recurrent parameters.
    """

    def __init__(self, layers, group_sizes, width, adapter_hidden_dim):
        super().__init__()
        self.group_sizes = validate_groups(group_sizes, len(layers))
        self.layer_to_group = tuple(g for g, size in enumerate(group_sizes) for _ in range(size))
        self.blocks = nn.ModuleList(layers[end - 1] for end in accumulate(group_sizes))
        self.loop_adapters = nn.ModuleList(LoopAdapter(width, adapter_hidden_dim) for _ in self.layer_to_group)

    def __len__(self):
        return len(self.layer_to_group)

    def __iter__(self):
        for step in range(len(self)):
            yield partial(self, step)

    def forward(self, step, *args, **kwargs):
        shared = self.blocks[self.layer_to_group[step]]
        return self.loop_adapters[step](shared(*args, **kwargs))


class _LoopDecoder:
    """Apply group sharing only to this head instance, leaving the original classes unchanged."""

    def _init_loop(self, group_sizes, adapter_hidden_dim):
        outer = self.decoder
        inner = outer.decoder
        depth = len(inner.layers)
        if group_sizes is None:
            # Preserve the logical depth of drop-in replacements, including 3/5/6-layer YAMLs.
            group_sizes = (2,) * (depth // 2) + (1,) * (depth % 2)
        self.group_sizes = validate_groups(group_sizes, depth)
        width = outer.hidden_dim  # D-FINE-seg can project a narrower input to 256.
        self.adapter_hidden_dim = width if adapter_hidden_dim is None else adapter_hidden_dim
        if type(self.adapter_hidden_dim) is not int or self.adapter_hidden_dim < 1:
            raise ValueError("adapter_hidden_dim must be a positive integer.")
        # Fixed FDR bin constants must not be promoted to trainable parameters by the base trainer.
        for owner in (outer, inner):
            for name in ("up", "reg_scale"):
                value = getattr(owner, name, None)
                if isinstance(value, nn.Parameter) and not value.requires_grad:
                    delattr(owner, name)
                    owner.register_buffer(name, value.detach())
        inner.layers = LoopLayers(inner.layers, self.group_sizes, width, self.adapter_hidden_dim)
        if isinstance(self, RTDETRv4PoseDecoder):
            # Apply each adapter to the whole [B, Q, 1+K, C] tensor before separating the tokens.
            for name in ("class_embed", "lqe_embed", "pose_embed", "bbox_embed"):
                setattr(outer, name, GroupedHeads(getattr(outer, name), self.group_sizes))
        else:
            inner.lqe_layers = GroupedHeads(inner.lqe_layers, self.group_sizes)
            outer.dec_score_head = GroupedHeads(outer.dec_score_head, self.group_sizes)
            if isinstance(self, RiOv2OBBDecoder):
                # Retain the original per-step circular/residual schedule and final angle quality estimator.
                outer.dec_bbox_head = GroupedHeads(outer.dec_bbox_head, self.group_sizes)
                outer.dec_angle_head = GroupedHeads(outer.dec_angle_head, self.group_sizes)
            else:
                # LoopDet/LoopSeg use a single FDR projection for every step, plus group-specific scores/LQE.
                outer.dec_bbox_head = GroupedHeads(outer.dec_bbox_head, (depth,))

    def convert_to_deploy(self):
        """Cache FDR bins without slicing or expanding the recurrent groups in the host deploy code."""
        self.eval()
        if not getattr(self, "_rtdetrv4_deployed", False) and not isinstance(self, RiOv2OBBDecoder):
            owner = self.decoder if isinstance(self, RTDETRv4PoseDecoder) else self.decoder.decoder
            bins = weighting_function(owner.reg_max, owner.up, owner.reg_scale)
            owner.register_buffer("project", bins.detach(), persistent=False)
        self._rtdetrv4_deployed = True
        return self


class LoopRTDETRv4DetectDecoder(_LoopDecoder, RTDETRv4DetectDecoder):
    """D-FINE detection with recurrent refinement and independent residual adapters."""

    def __init__(
        self, nc=80, ch=(256, 256, 256), num_queries=300, num_denoising=100, num_layers=4,
        dim_feedforward=1024, reg_scale=4.0, group_sizes=None, adapter_hidden_dim=None,
    ):
        super().__init__(nc, ch, num_queries, num_denoising, num_layers, dim_feedforward, reg_scale)
        self._init_loop(group_sizes, adapter_hidden_dim)


class LoopRTDETRv4SegmentDecoder(_LoopDecoder, RTDETRv4SegmentDecoder):
    """D-FINE-seg with recurrent queries passed to the original shared instance mask head."""

    def __init__(
        self, nc=80, ch=(256, 256, 256), num_queries=300, num_denoising=100, mask_downsample_ratio=4,
        num_layers=4, dim_feedforward=1024, reg_scale=4.0, group_sizes=None, adapter_hidden_dim=None,
    ):
        super().__init__(nc, ch, num_queries, num_denoising, mask_downsample_ratio, num_layers, dim_feedforward, reg_scale)
        self._init_loop(group_sizes, adapter_hidden_dim)


class LoopRTDETRv4PoseDecoder(_LoopDecoder, RTDETRv4PoseDecoder):
    """Recurrent instance and joint refinement with both keypoint and box supervision."""

    def __init__(
        self, nc=1, ch=(256, 256, 256), num_queries=60, kpt_shape=(17, 3), num_layers=4,
        dim_feedforward=1024, reg_scale=4.0, group_sizes=None, adapter_hidden_dim=None,
    ):
        super().__init__(nc, ch, num_queries, kpt_shape, num_layers, dim_feedforward, reg_scale)
        self._init_loop(group_sizes, adapter_hidden_dim)


class LoopRiOv2OBBDecoder(_LoopDecoder, RiOv2OBBDecoder):
    """LoopDVR grouping extended to the RiO-DETRv2 rotated-box task."""

    def __init__(
        self, nc, ch, scale, num_queries, num_denoising, num_layers, points, feedforward, reg_scale,
        group_sizes=None, adapter_hidden_dim=None,
    ):
        super().__init__(nc, ch, scale, num_queries, num_denoising, num_layers, points, feedforward, reg_scale)
        self._init_loop(group_sizes, adapter_hidden_dim)
