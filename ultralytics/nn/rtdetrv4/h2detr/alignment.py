"""H2-DETR section 3.3. Shared by backbone pretraining and optional online distillation."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


class H2Alignment(nn.Module):
    """Match the joint native-stage representation to the two concatenated teacher blocks."""

    def __init__(self, channels, teacher_dim, hidden_dim=None):
        super().__init__()
        if len(channels) != 3 or min(channels) <= 0 or teacher_dim <= 0:
            raise ValueError("H2-DETR requires three nonempty stages and a nonempty teacher target.")
        hidden = teacher_dim // 2 if hidden_dim is None else hidden_dim
        if type(hidden) is not int or hidden < 1:
            raise ValueError("h2_hidden_dim must be a positive integer.")
        self.channels = tuple(channels)
        self.teacher_dim = teacher_dim
        self.layers = nn.Sequential(nn.Linear(sum(channels), hidden), nn.Linear(hidden, teacher_dim))

    def forward(self, features, target):
        if len(features) != 3 or target.ndim != 4 or target.shape[1] != self.teacher_dim:
            raise ValueError("H2-DETR expects P3/P4/P5 and a BCHW target with the configured teacher width.")
        size = target.shape[-2:]
        aligned = []
        for feature, channels in zip(features, self.channels):
            if feature.ndim != 4 or feature.shape[:2] != (target.shape[0], channels):
                raise ValueError(f"Expected BCHW stage with {channels} channels, got {tuple(feature.shape)}.")
            if feature.shape[-2:] != size:
                feature = F.interpolate(feature, size=size, mode="bilinear", align_corners=False)
            aligned.append(feature)
        # One adaptor and one squared L2 loss, averaged over batch, channels, and locations.
        x = torch.cat(aligned, dim=1).permute(0, 2, 3, 1)
        pred = self.layers(x)
        return F.mse_loss(pred.float(), target.detach().permute(0, 2, 3, 1).float())
