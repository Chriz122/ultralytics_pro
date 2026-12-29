"""GTR Spatial SwiGLU vision backbone, adapted from Intellindust-AI-Lab/GTR (MIT)."""

from __future__ import annotations

from functools import lru_cache

import torch
import torch.nn.functional as F
from torch import nn

from ..hybrid_encoder import ConvNormLayer_fuse


@lru_cache(maxsize=1)
def _fla_kernel():
    """Import the optional differentiable CUDA/Triton kernel only when needed."""
    try:
        from fla.ops.gla import chunk_gla
    except (ImportError, OSError):
        return None
    return chunk_gla


def chunk_gla_torch(q, k, v, log_gate, chunk_size=16):
    """Evaluate the causal GLA recurrence with standard PyTorch operations.

    The state update is S_t = exp(g_t) * S_(t-1) + k_t outer v_t. Local
    interactions use differences of log gates to avoid inverting small decays.
    An associative prefix scan carries state between chunks.
    """
    tokens, heads = q.shape[1:3]
    chunks = (tokens + chunk_size - 1) // chunk_size
    pad = chunks * chunk_size - tokens
    with torch.autocast(device_type=q.device.type, enabled=False):
        q, k, values, gates = [
            F.pad(t.transpose(1, 2).float(), (0, 0, 0, pad)).reshape(-1, heads, chunks, chunk_size, t.shape[-1])
            for t in (q, k, v, log_gate)
        ]
        prefix = gates.cumsum(dim=-2)
        last = prefix[..., -1:, :]
        decay = last.squeeze(-2).exp()[..., None]
        state = (k * (last - prefix).exp()).transpose(-2, -1) @ values

        offset = 1
        while offset < chunks:
            state = torch.cat(
                (state[:, :, :offset], state[:, :, offset:] + decay[:, :, offset:] * state[:, :, :-offset]), 2
            )
            decay = torch.cat((decay[:, :, :offset], decay[:, :, offset:] * decay[:, :, :-offset]), 2)
            offset *= 2
        previous = torch.cat((torch.zeros_like(state[:, :, :1]), state[:, :, :-1]), dim=2)

        indices = torch.arange(chunk_size, device=q.device)
        future = indices[:, None] < indices[None, :]
        delta = prefix.unsqueeze(-2) - prefix.unsqueeze(-3)
        local_weights = (
            q.unsqueeze(-2) * k.unsqueeze(-3) * delta.masked_fill(future[..., None], -torch.inf).exp()
        ).sum(-1)
        output = local_weights @ values + (q * prefix.exp()) @ previous
        output = output.flatten(2, 3)[:, :, :tokens].transpose(1, 2) * (q.shape[-1] ** -0.5)
    return output.to(v.dtype)


class GatedLinearAttention(nn.Module):
    """Official GTR Q/K/V projections, low-rank key gate and RMSNorm-SiLU output gate."""

    def __init__(self, width, heads, backend):
        super().__init__()
        self.heads = heads
        self.backend = backend
        key_width = width // 2
        self.q_proj = nn.Linear(width, key_width, bias=False)
        self.k_proj = nn.Linear(width, key_width, bias=False)
        self.v_proj = nn.Linear(width, width, bias=False)
        self.g_proj = nn.Linear(width, width, bias=False)
        self.gk_proj = nn.Sequential(nn.Linear(width, 16, bias=False), nn.Linear(16, key_width))
        self.g_norm_swish_gate = nn.Module()
        self.g_norm_swish_gate.register_parameter("weight", nn.Parameter(torch.ones(width // heads)))
        self.o_proj = nn.Linear(width, width, bias=False)

    def forward(self, x):
        q = self.q_proj(x).unflatten(-1, (self.heads, -1))
        k = self.k_proj(x).unflatten(-1, (self.heads, -1))
        v = self.v_proj(x).unflatten(-1, (self.heads, -1))
        # Softplus keeps log-sigmoid stable in ONNX when the learned gate logits are very negative.
        log_gate = -F.softplus(-self.gk_proj(x).unflatten(-1, (self.heads, -1))) / 16
        cuda_kernel = (
            x.is_cuda and self.backend != "torch" and not torch.jit.is_tracing() and not torch.onnx.is_in_onnx_export()
        )
        kernel = _fla_kernel() if cuda_kernel else None
        if cuda_kernel and self.backend == "fla" and kernel is None:
            raise ImportError("GTR backend='fla' requires flash-linear-attention on a supported CUDA installation.")
        if kernel is None:
            y = chunk_gla_torch(q, k, v, log_gate)
        else:
            y, _ = kernel(q=q, k=k, v=v, g=log_gate, output_final_state=False)
        gate = self.g_proj(x).unflatten(-1, (self.heads, -1))
        y = y.float()
        y = y * (y.square().mean(dim=-1, keepdim=True) + 1e-5).rsqrt()
        y = y * self.g_norm_swish_gate.weight.float() * F.silu(gate.float())
        return self.o_proj(y.to(v.dtype).flatten(-2))


class SpatialSwiGLU(nn.Module):
    """Use a depthwise 3x3 convolution in the value branch of SwiGLU."""

    def __init__(self, width, ffn_ratio):
        super().__init__()
        channels = 256 * ((int(width * ffn_ratio * 2 / 3) + 255) // 256)
        self.gate_proj = nn.Linear(width, channels * 2, bias=False)
        self.dwconv = nn.Conv2d(channels, channels, 3, padding=1, groups=channels)
        self.down_proj = nn.Linear(channels, width, bias=False)

    def forward(self, x):
        gate, value = self.gate_proj(x).chunk(2, dim=-1)
        return self.down_proj(F.silu(gate) * self.dwconv(value.permute(0, 3, 1, 2)).permute(0, 2, 3, 1))


class GTRBlock(nn.Module):
    """Pre-normalized GLA and Spatial SwiGLU residual block."""

    def __init__(self, width, heads, ffn_ratio, backend):
        super().__init__()
        self.norm1 = nn.LayerNorm(width, eps=1e-6)
        self.attn = GatedLinearAttention(width, heads, backend)
        self.norm2 = nn.LayerNorm(width, eps=1e-6)
        self.mlp = SpatialSwiGLU(width, ffn_ratio)

    def forward(self, x):
        x = x + self.attn(self.norm1(x.flatten(1, 2))).reshape_as(x)
        return x + self.mlp(self.norm2(x))


class ConvPyramidPatchEmbed(nn.Module):
    """Four stride-2 convolutions with the original GTR parameter layout."""

    def __init__(self, in_channels, width):
        super().__init__()
        channels = (in_channels, width // 8, width // 4, width // 2)
        self.convs = nn.ModuleList(
            ConvNormLayer_fuse(c1, c2, 3, 2, act="relu") for c1, c2 in zip(channels[:-1], channels[1:])
        )
        self.proj = nn.Conv2d(channels[-1], width, 3, stride=2, padding=1)

    def forward(self, x):
        for conv in self.convs:
            x = conv(x)
        return self.proj(x)


class GTRBackbone(nn.Module):
    """Return three native stride-16 taps from the official four-direction GTR scan."""

    stride = 16

    def __init__(self, in_channels, width=192, heads=3, depth=12, ffn_ratio=4, taps=(3, 7, 11), backend="auto"):
        super().__init__()
        if in_channels != 3 or width % (2 * heads):
            raise ValueError("GTR requires RGB input and an embedding width divisible by twice the head count.")
        if list(taps) != sorted(set(taps)) or not taps or taps[0] < 0 or taps[-1] != depth - 1:
            raise ValueError("GTR taps must be unique, increasing layer indices ending at depth - 1.")
        if backend not in {"auto", "torch", "fla"}:
            raise ValueError("GTR attention backend must be auto, torch, or fla.")
        self.taps = tuple(taps)
        # Keep the official _model namespace and the unused final ViT norm for checkpoint compatibility.
        self._model = nn.Module()
        self._model.patch_embed = ConvPyramidPatchEmbed(in_channels, width)
        self._model.norm = nn.LayerNorm(width, eps=1e-6).requires_grad_(False)
        self._model.blocks = nn.ModuleList(GTRBlock(width, heads, ffn_ratio, backend) for _ in range(depth))
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def permanently_frozen_parameters(self):
        """Keep the unused final ViT norm for official checkpoint compatibility."""
        return self._model.norm.parameters()

    def forward(self, x):
        x = self._model.patch_embed(x).permute(0, 2, 3, 1)
        features = []
        for i, block in enumerate(self._model.blocks):
            x = block(x)
            # Scan order is forward rows, reverse rows, forward columns, reverse columns.
            if i in self.taps:
                feature = x.flip((1, 2)) if i % 2 else x
                if i % 4 >= 2:
                    feature = feature.transpose(1, 2)
                features.append(feature.permute(0, 3, 1, 2).contiguous())
            x = x.flip((1, 2))
            if i % 2:
                x = x.transpose(1, 2)
        return features
