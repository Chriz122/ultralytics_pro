"""Multi-scale projector adapted from Intellindust-AI-Lab/GTR (MIT)."""

from __future__ import annotations

import torch
from torch import nn

from ..ops import get_activation


class ChannelLayerNorm(nn.LayerNorm):
    """Apply the official GTR LayerNorm across channels in an NCHW feature map."""

    def __init__(self, channels):
        super().__init__(channels, eps=1e-6)

    def forward(self, x):
        return super().forward(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)


class ProjectorConv(nn.Module):
    """Conv, channel normalization and activation used by the GTR projector."""

    def __init__(self, c1, c2, kernel, stride, layer_norm, act):
        super().__init__()
        self.conv = nn.Conv2d(c1, c2, kernel, stride, kernel // 2, bias=False)
        self.norm = ChannelLayerNorm(c2) if layer_norm else nn.BatchNorm2d(c2)
        self.act = get_activation(act)

    def forward(self, x):
        return self.act(self.norm(self.conv(x.contiguous())))


class ProjectorBottleneck(nn.Module):
    """Two convolutions in a projector C2f block."""

    def __init__(self, width, layer_norm, act):
        super().__init__()
        self.cv1 = ProjectorConv(width, width, 3, 1, layer_norm, act)
        self.cv2 = ProjectorConv(width, width, 3, 1, layer_norm, act)

    def forward(self, x):
        return self.cv2(self.cv1(x))


class ProjectorC2f(nn.Module):
    """Concatenate successive bottleneck features before the output projection."""

    def __init__(self, c1, c2, blocks, layer_norm, act):
        super().__init__()
        self.c = c2 // 2
        self.cv1 = ProjectorConv(c1, 2 * self.c, 1, 1, layer_norm, act)
        self.cv2 = ProjectorConv((2 + blocks) * self.c, c2, 1, 1, layer_norm, act)
        self.m = nn.ModuleList(ProjectorBottleneck(self.c, layer_norm, act) for _ in range(blocks))

    def forward(self, x):
        outputs = list(self.cv1(x).split((self.c, self.c), dim=1))
        for block in self.m:
            outputs.append(block(outputs[-1]))
        return self.cv2(torch.cat(outputs, dim=1))


class GTRProjector(nn.Module):
    """Resample and fuse all stride-16 backbone taps independently for each pyramid level."""

    def __init__(self, in_channels, width=192, scales=(2.0, 1.0, 0.5), blocks=3, layer_norm=True, act="silu"):
        super().__init__()
        self.scales = tuple(scales)
        self.stages_sampling = nn.ModuleList()
        self.stages = nn.ModuleList()
        for scale in scales:
            sampling = nn.ModuleList()
            channels = 0
            for c in in_channels:
                if scale == 2.0:
                    sampling.append(nn.Sequential(nn.ConvTranspose2d(c, c // 2, 2, stride=2)))
                    channels += c // 2
                elif scale == 1.0:
                    sampling.append(nn.Identity())
                    channels += c
                elif scale == 0.5:
                    sampling.append(nn.Sequential(ProjectorConv(c, c, 3, 2, layer_norm, act)))
                    channels += c
                else:
                    raise ValueError(f"Unsupported GTR projector scale: {scale}")
            self.stages_sampling.append(sampling)
            self.stages.append(
                nn.Sequential(ProjectorC2f(channels, width, blocks, layer_norm, act), ChannelLayerNorm(width))
            )

    def forward(self, features):
        return [
            fusion(torch.cat([sample(x) for sample, x in zip(sampling, features)], dim=1))
            for sampling, fusion in zip(self.stages_sampling, self.stages)
        ]
