"""PyTorch adapters for experimental configurations in the Pro catalog."""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .AFPN import ASFF_3
from .block import C2f
from .conv import Conv
from .head import Pose, v10Detect


class Multiin(nn.Module):
    """Select one of two registered, three-channel images."""

    def __init__(self, branch):
        super().__init__()
        self.start = 3 * (branch - 1)

    def forward(self, x):
        if x.shape[1] != 6:
            raise ValueError("RGBIR expects RGB and IR stacked along the channel axis (B, 6, H, W)")
        return x[:, self.start:self.start + 3]


class RestorationStem(nn.Module):
    """Compact degradation-conditioned residual restoration for the AirNet experiment."""

    def __init__(self, channels):
        super().__init__()
        self.local = nn.Sequential(Conv(channels, 24, 3), Conv(24, 24, 3, g=24))
        self.gate = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(24, 24, 1), nn.Sigmoid())
        self.restore = nn.Conv2d(24, channels, 3, padding=1)

    def forward(self, x):
        features = self.local(x)
        return x + self.restore(features * self.gate(features))


class MLA(nn.Module):
    """Combine local and global channel attention."""

    def __init__(self, channels):
        super().__init__()
        self.local = nn.Conv2d(channels, channels, 3, padding=1, groups=channels)
        self.global_pool = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(channels, channels, 1))

    def forward(self, x):
        return x * (self.local(x) + self.global_pool(x)).sigmoid()


class MSFM(C2f):
    """Fuse three receptive fields after the CSP stage."""

    def __init__(self, c1, c2, n=1, shortcut=False):
        super().__init__(c1, c2, n, shortcut)
        self.branches = nn.ModuleList(Conv(c2, c2, k, g=c2) for k in (3, 5, 7))
        self.mix = Conv(3 * c2, c2, 1)

    def forward(self, x):
        y = super().forward(x)
        return self.mix(torch.cat([branch(y) for branch in self.branches], 1))


class Detect_ASFF(v10Detect):
    """Fuse three spatially aligned pyramid levels before v10 dual prediction."""

    def __init__(self, nc, ch):
        super().__init__(nc, ch)
        self.project = nn.ModuleList(nn.ModuleList(Conv(c, target) for c in ch) for target in ch)
        self.fusions = nn.ModuleList(ASFF_3(c) for c in ch)

    def forward(self, x):
        features = []
        for target, projections, fusion in zip(x, self.project, self.fusions):
            aligned = [F.interpolate(proj(src), size=target.shape[-2:], mode="nearest")
                       for proj, src in zip(projections, x)]
            features.append(fusion(*aligned))
        return super().forward(features)


class PoseNeckMoE(Pose):
    """Route each sample to the top three scale-specific residual experts."""

    def __init__(self, nc, kpt_shape, reg_max, end2end, ch):
        super().__init__(nc, kpt_shape, reg_max, end2end, ch)
        self.router = nn.Linear(sum(ch), len(ch))
        self.experts = nn.ModuleList(Conv(c, c, 3, g=c) for c in ch)

    def forward(self, x):
        scores = self.router(torch.cat([t.mean((2, 3)) for t in x], 1))
        values, indices = scores.topk(3, dim=1)
        weights = torch.zeros_like(scores).scatter(1, indices, values.softmax(1))
        return super().forward([t + weights[:, i, None, None, None] * layer(t)
                                for i, (t, layer) in enumerate(zip(x, self.experts))])


class SelfCalibratedConv(nn.Module):
    """Spatial calibration from a pooled branch followed by a strided projection."""

    def __init__(self, c1, c2, stride):
        super().__init__()
        self.context = nn.Sequential(nn.AvgPool2d(4, 4), Conv(c1, c1, 3, act=False))
        self.local = Conv(c1, c1, 3, act=False)
        self.project = Conv(c1, c2, 3, stride, act=False)

    def forward(self, x):
        mask = (x + F.interpolate(self.context(x), size=x.shape[-2:])).sigmoid()
        return self.project(self.local(x) * mask)
