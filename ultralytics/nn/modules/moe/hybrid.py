# 🐧Please note that this file has been modified by Tencent on 2026/02/13. All Tencent Modifications are Copyright (C) 2026 Tencent.
"""Mixture-of-Experts (MoE) modules, routing layers, and compatibility shims.

This module provides several MoE variants and routers optimized for inference efficiency,
plus backward-compatibility aliases so legacy checkpoints can be loaded without changes.
All public class/function names are preserved; only comments/docstrings have been clarified.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import copy
import weakref
from typing import Tuple, Dict, Optional, Union

from .loss import MoELoss
import math
from .utils import FlopsUtils, get_safe_groups
from torch.amp import autocast as _autocast

def autocast(enabled=True, **kwargs):
    """Device-agnostic autocast wrapper. Falls back gracefully on non-CUDA devices."""
    if torch.cuda.is_available():
        return _autocast('cuda', enabled=enabled, **kwargs)
    # On MPS/CPU, autocast is not fully supported; disable to avoid warnings/errors
    from contextlib import nullcontext
    return nullcontext() if not enabled else nullcontext()

from .loss import MoELoss

# Global registry to store auxiliary losses for MoE modules
# This prevents storing non-leaf tensors in the module instance, avoiding deepcopy errors
MOE_LOSS_REGISTRY = weakref.WeakKeyDictionary()

def _zero_aux_loss_like(module: nn.Module) -> torch.Tensor:
    """Return a scalar zero on the same device/dtype as the module parameters."""
    try:
        param = next(module.parameters())
        return param.new_zeros(())
    except StopIteration:
        return torch.tensor(0.0)


def _get_moe_aux_loss(module: nn.Module) -> torch.Tensor:
    """Read the registered MoE aux loss, defaulting to a device-safe zero."""
    loss = MOE_LOSS_REGISTRY.get(module)
    return loss if isinstance(loss, torch.Tensor) else _zero_aux_loss_like(module)


def _flatten_moe_topk(topk_tensor: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
    """Normalize Top-K tensors to `[N, K]` for lightweight diagnostics.

    Supports shapes:
      - 2D: `[N, K]` — already flat, return as-is
      - 4D: `[B, K, H, W]` — spatial top-k (permute + reshape)
      - 4D: `[B, H, W, K]` — NHWC top-k (reshape only)
      - Other: flatten first dim, treat second dim as K
    """
    if topk_tensor is None:
        return None

    if topk_tensor.dim() == 2:
        return topk_tensor
    if topk_tensor.dim() == 4:
        # Heuristic: if dim 1 is small (<= top_k max, usually <=8), assume [B, K, H, W]
        # Otherwise assume [B, H, W, K]
        if topk_tensor.shape[1] <= 8:
            return topk_tensor.permute(0, 2, 3, 1).reshape(-1, topk_tensor.shape[1])
        else:
            return topk_tensor.reshape(-1, topk_tensor.shape[3])
    return topk_tensor.reshape(topk_tensor.shape[0], -1)


def _compute_usage_from_topk(topk_indices: Optional[torch.Tensor], num_experts: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return normalized usage share and raw hit counts from Top-K indices."""
    if topk_indices is None or num_experts <= 0:
        zero = torch.zeros(max(num_experts, 0), dtype=torch.float32)
        return zero, zero

    flat_indices = _flatten_moe_topk(topk_indices)
    if flat_indices is None or flat_indices.numel() == 0:
        zero = torch.zeros(num_experts, dtype=torch.float32)
        return zero, zero

    counts = torch.bincount(flat_indices.reshape(-1).to(torch.long).cpu(), minlength=num_experts).to(torch.float32)
    total = counts.sum().clamp_min(1.0)
    return counts / total, counts


def _record_moe_snapshot(
    module: nn.Module,
    *,
    expert_usage: Optional[torch.Tensor] = None,
    topk_indices: Optional[torch.Tensor] = None,
    topk_weights: Optional[torch.Tensor] = None,
    router_probs: Optional[torch.Tensor] = None,
    aux_loss: Optional[torch.Tensor] = None,
) -> None:
    """Store a compact, detached routing snapshot for later diagnostics.

    If both `expert_usage` and `topk_indices` are provided, `expert_usage` takes
    precedence because it reflects the router's actual computed usage frequencies.
    `topk_indices` is only used as a fallback to derive usage counts.
    """
    # Prefer expert_usage when available; fallback to topk_indices-derived counts
    if isinstance(expert_usage, torch.Tensor):
        usage_tensor = expert_usage.detach().float().cpu()
        counts_tensor = None
    elif topk_indices is not None:
        usage_tensor, counts_tensor = _compute_usage_from_topk(topk_indices, getattr(module, "num_experts", 0))
    else:
        usage_tensor = None
        counts_tensor = None

    mean_probs = None
    if isinstance(router_probs, torch.Tensor):
        probs = router_probs.detach().float().cpu()
        if probs.dim() == 4:
            mean_probs = probs.mean(dim=(0, 2, 3))
        elif probs.dim() == 2:
            mean_probs = probs.mean(dim=0)
        else:
            mean_probs = probs.reshape(probs.shape[0], -1).mean(dim=0)

    snapshot = {
        "num_experts": int(getattr(module, "num_experts", 0)),
        "top_k": int(_flatten_moe_topk(topk_indices).shape[1]) if isinstance(topk_indices, torch.Tensor) else int(getattr(module, "top_k", 0)),
        "expert_usage": usage_tensor,
        "topk_counts": counts_tensor,
        "mean_router_probs": mean_probs,
        "aux_loss": float(aux_loss.detach().item()) if isinstance(aux_loss, torch.Tensor) else float(aux_loss or 0.0),
    }

    if isinstance(topk_weights, torch.Tensor):
        weights = _flatten_moe_topk(topk_weights.detach().float().cpu())
        if weights is not None and weights.numel():
            snapshot["mean_topk_weight"] = weights.mean(dim=0)

    module.last_routing_snapshot = snapshot


def _robust_deepcopy(obj, memo):
    """
    Robust deepcopy helper that sanitizes the object's __dict__ to remove
    any non-leaf tensors (which cause RuntimeError in deepcopy) before copying.
    """
    cls = obj.__class__
    new_obj = cls.__new__(cls)
    memo[id(obj)] = new_obj

    for k, v in obj.__dict__.items():
        # Check for non-leaf tensor (has grad_fn)
        if isinstance(v, torch.Tensor) and v.grad_fn is not None:
            # Replace with a safe scalar zero (detached)
            setattr(new_obj, k, torch.tensor(0.0))
        else:
            try:
                setattr(new_obj, k, copy.deepcopy(v, memo))
            except RuntimeError as e:
                # Fallback: if deepcopy fails on a specific attribute, try to skip or reset it
                if "Only Tensors created explicitly" in str(e):
                    print(f"WARNING: Skipped deepcopy for attribute '{k}' in {cls.__name__} due to non-leaf tensor error.")
                    setattr(new_obj, k, torch.tensor(0.0))
                else:
                    raise e
            except Exception:
                # Best effort copy for other errors (e.g. pickling issues)
                # If it fails, we assume it's transient state and ignore it or shallow copy
                setattr(new_obj, k, v)

    return new_obj


# ==========================================
# Ultra-optimized MoE module
# ==========================================

class SharedInvertedExpertGroup(nn.Module):
    """
    Efficient expert group with shared inverted-residual feature extraction.

    The expensive expand + depthwise spatial processing is computed once for the
    dynamic branch. Experts specialize through lightweight pointwise projection
    heads, which are dispatched sparsely according to Top-K routing.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        num_experts: int,
        expand_ratio: float = 2.0,
        kernel_size: int = 3,
        top_k: int = 2,
        weight_threshold: float = 0.0,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.num_experts = num_experts
        self.top_k = top_k
        self.weight_threshold = weight_threshold
        hidden_dim = max(1, int(in_channels * expand_ratio))
        padding = kernel_size // 2

        self.shared_feature = nn.Sequential(
            nn.Conv2d(in_channels, hidden_dim, 1, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden_dim, hidden_dim, kernel_size, padding=padding, groups=hidden_dim, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.SiLU(inplace=True),
        )
        self.expert_projections = nn.ModuleList(
            nn.Sequential(
                nn.Conv2d(hidden_dim, out_channels, 1, bias=False),
                nn.BatchNorm2d(out_channels),
            )
            for _ in range(num_experts)
        )

    @staticmethod
    def _flatten_topk(tensor: torch.Tensor, batch: int, top_k: int) -> torch.Tensor:
        return tensor.reshape(batch, -1)[:, :top_k]

    def forward(self, x, routing_weights, routing_indices, top_k: int):
        B, _, H, W = x.shape
        top_k = min(int(top_k), routing_indices.numel() // max(B, 1))
        features = self.shared_feature(x)
        indices = self._flatten_topk(routing_indices, B, top_k).to(torch.long)
        weights = self._flatten_topk(routing_weights, B, top_k)
        valid_mask = weights > self.weight_threshold

        output = x.new_zeros(B, self.out_channels, H, W)
        active_experts = torch.unique(indices[valid_mask]).to(torch.long).tolist()
        for expert_idx in active_experts:
            projection = self.expert_projections[expert_idx]
            expert_mask = (indices == expert_idx) & valid_mask

            batch_indices, k_indices = torch.where(expert_mask)
            expert_out = projection(features[batch_indices])
            expert_weight = weights[batch_indices, k_indices].view(-1, 1, 1, 1).to(expert_out.dtype)
            output.index_add_(0, batch_indices, expert_out * expert_weight)

        return output

    def compute_flops(self, input_shape):
        B, _, H, W = input_shape
        flops = FlopsUtils.count_conv2d(self.shared_feature, input_shape)
        hidden_dim = self.shared_feature[0].out_channels
        single_projection = FlopsUtils.count_conv2d(self.expert_projections[0][0], (1, hidden_dim, H, W))
        flops += single_projection * B * min(self.num_experts, self.top_k)
        return flops

class DualStreamGateRouter(nn.Module):
    """
    Dual-Stream Gate Router for v0.4 AdaptiveGateMoE.

    Combines global context (channel statistics) with local spatial cues
    for richer routing decisions than ZeroCostRouter alone.

    Stream A (Global): AdaptiveAvgPool → FC → expert scores (near-zero cost)
    Stream B (Local):   Light DW-Conv → PW compress → expert scores
    Merge: learned scalar gate α ∈ [0,1] blends the two streams.

    This preserves the near-zero overhead of ZeroCostRouter while adding
    spatial awareness that was previously missing.
    """

    def __init__(self, in_channels, num_experts, top_k, temperature=1.0,
                 local_reduction=16, pool_scale=4):
        super().__init__()
        self.num_experts = num_experts
        self.top_k = top_k
        self.temperature = max(float(temperature), 1e-3)
        self.pool_scale = pool_scale

        # --- Stream A: Global (channel-statistics) ---
        stat_dim = 2 * in_channels  # mean + std
        self.global_fc = nn.Linear(stat_dim, num_experts, bias=False)
        nn.init.normal_(self.global_fc.weight, std=0.05)

        # --- Stream B: Local (spatial) ---
        reduced = max(in_channels // local_reduction, 4)
        self.local_conv = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, 3, padding=1, groups=in_channels, bias=False),
            nn.GroupNorm(get_safe_groups(in_channels, 8), in_channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(in_channels, reduced, 1, bias=False),
            nn.GroupNorm(get_safe_groups(reduced, 4), reduced),
            nn.SiLU(inplace=True),
            nn.Conv2d(reduced, num_experts, 1, bias=True),
        )

        # --- Merge gate α ---
        self.alpha = nn.Parameter(torch.tensor(0.5))

    def forward(self, x):
        B, C, H, W = x.shape

        # Stream A: global statistics
        mean = x.mean(dim=[2, 3])                          # [B, C]
        std = x.std(dim=[2, 3], unbiased=False) if H * W > 1 else torch.zeros_like(mean)
        stats = torch.cat([mean, std], dim=1)               # [B, 2C]
        global_logits = self.global_fc(stats)                # [B, E]

        # Stream B: local spatial cues (with optional downsampling)
        if H > self.pool_scale and W > self.pool_scale:
            x_local = F.avg_pool2d(x, kernel_size=self.pool_scale, stride=self.pool_scale)
        else:
            x_local = x
        local_map = self.local_conv(x_local)                # [B, E, h', w']
        local_logits = local_map.mean(dim=[2, 3])           # [B, E]

        # Merge with learned gate
        alpha = torch.sigmoid(self.alpha)
        logits = alpha * global_logits + (1 - alpha) * local_logits   # [B, E]

        # Numerical stability
        logits = logits.clamp(-30.0, 30.0)

        # Softmax + Top-K
        probs = F.softmax(logits / self.temperature, dim=1)  # [B, E]
        topk_weights, topk_indices = torch.topk(probs, self.top_k, dim=1)
        topk_weights = topk_weights / (topk_weights.sum(dim=1, keepdim=True) + 1e-6)

        # Expand to spatial dims for downstream consumers
        routing_weights = topk_weights.view(B, self.top_k, 1, 1)
        routing_indices = topk_indices.view(B, self.top_k, 1, 1)

        routing_stats = {'topk_indices': topk_indices}
        if self.training:
            expert_usage = torch.zeros(self.num_experts, device=x.device)
            expert_usage.scatter_add_(0, topk_indices.view(-1),
                                      torch.ones_like(topk_indices.view(-1), dtype=torch.float32))
            expert_usage = expert_usage / (B * self.top_k)

            routing_stats = {
                'router_probs': probs,
                'router_logits': logits,
                'topk_indices': topk_indices,
                'expert_usage': expert_usage,
            }

        return routing_weights, routing_indices, routing_stats

    def compute_flops(self, input_shape):
        B, C, H, W = input_shape
        # Stream A: negligible (linear on 2C)
        flops_a = B * 2 * C * self.num_experts
        # Stream B: DW-Conv + PW + PW
        h_d = max(H // self.pool_scale, 1)
        w_d = max(W // self.pool_scale, 1)
        down_shape = (B, C, h_d, w_d)
        flops_b = FlopsUtils.count_conv2d(self.local_conv, down_shape)
        return flops_a + flops_b


class AdaptiveGateMoE(nn.Module):
    """
    AdaptiveGateMoE (v0.4): Dual-stream gated routing + SE-gated split +
    stabilized training.

    Key innovations over v0.3 (UltimateOptimizedMoE):
    ──────────────────────────────────────────────────
    1. DualStreamGateRouter: merges global-statistics stream (near-zero cost)
       with lightweight spatial stream for richer routing decisions.
    2. SE-Gated Split: Squeeze-and-Excitation block learns the optimal
       channel allocation ratio between static/dynamic paths (instead of
       fixed 0.5 split).
    3. StableComplexityEstimator: clamped + smoothed complexity scoring
       that eliminates NaN hazards from v0.3.
    4. Warmup-free training: removed progressive-sparsity warmup that
       conflicted with short training schedules (coco128 lesson).
    5. Direct MoELoss integration: uses the production-grade MoELoss with
       soft balancing, z-loss, and entropy regularization.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        num_experts: int = 4,
        top_k: int = 2,
        split_ratio: float = 0.5,
        num_groups: int = 8,
        initial_temperature: float = 1.0,
        final_temperature: float = 0.5,
        balance_loss_coeff: float = 0.01,
        router_z_loss_coeff: float = 1e-3,
        entropy_loss_coeff: float = 0.01,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.num_experts = num_experts
        self.top_k = top_k
        self.balance_loss_coeff = balance_loss_coeff
        self.router_z_loss_coeff = router_z_loss_coeff
        self.initial_temperature = initial_temperature
        self.final_temperature = final_temperature

        # ── SE-Gated Split ──
        # Instead of a fixed split, SE learns a soft allocation.
        # We still define nominal splits for structural allocation.
        self.nominal_split_ratio = split_ratio
        self.dynamic_channels = int(in_channels * split_ratio)
        self.static_channels = in_channels - self.dynamic_channels
        self.out_dynamic = int(out_channels * split_ratio)
        self.out_static = out_channels - self.out_dynamic

        # SE gate: decides how much of each channel goes dynamic vs static
        se_hidden = max(in_channels // 4, 4)
        self.se_gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(in_channels, se_hidden, bias=False),
            nn.SiLU(inplace=True),
            nn.Linear(se_hidden, in_channels, bias=True),
            nn.Sigmoid(),
        )

        # ── Static Path ──
        self.static_net = nn.Sequential(
            nn.Conv2d(self.static_channels, self.static_channels, 3,
                      padding=1, groups=self.static_channels, bias=False),
            nn.BatchNorm2d(self.static_channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(self.static_channels, self.out_static, 1, bias=False),
            nn.BatchNorm2d(self.out_static),
            nn.SiLU(inplace=True),
        )

        # ── Dual-Stream Gate Router ──
        self.routing = DualStreamGateRouter(
            self.dynamic_channels, num_experts, top_k,
            temperature=initial_temperature,
        )

        # Shared feature extraction keeps inverted-residual spatial processing
        # cheap while preserving sparse expert-specific projections.
        self.fused_experts = SharedInvertedExpertGroup(
            self.dynamic_channels, self.out_dynamic, num_experts, top_k=top_k, weight_threshold=0.0
        )

        # ── Stable Complexity Estimator ──
        self.complexity_estimator = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(self.dynamic_channels, 1, 1),
            nn.Sigmoid(),
        )

        # ── MoE Loss ──
        self.moe_loss_fn = MoELoss(
            balance_loss_coeff=balance_loss_coeff,
            z_loss_coeff=router_z_loss_coeff,
            entropy_loss_coeff=entropy_loss_coeff,
            num_experts=num_experts,
            top_k=top_k,
            use_soft_balancing=True,
        )

        # ── Output Fusion ──
        self.proj = nn.Conv2d(out_channels, out_channels, 1, bias=False)
        self.bn = nn.GroupNorm(get_safe_groups(out_channels, num_groups), out_channels)

        # ── Training state ──
        self.register_buffer('training_step', torch.tensor(0))
        self._training_step_value = 0

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.kaiming_uniform_(m.weight, a=math.sqrt(5))
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

        # Router: small std for initially near-uniform routing
        if hasattr(self.routing, 'global_fc') and self.routing.global_fc is not None:
            nn.init.normal_(self.routing.global_fc.weight, std=0.05)

    def _safe_complexity(self, x_dynamic):
        """Compute complexity score with NaN/Inf protection."""
        raw = self.complexity_estimator(x_dynamic).mean()
        if torch.isnan(raw) or torch.isinf(raw):
            return torch.tensor(1.0, device=raw.device, dtype=raw.dtype)
        # Smooth clamping: keep in [0.3, 1.5] to avoid degenerate top_k
        return raw.clamp(0.3, 1.5)

    def _apply_complexity_gate(self, routing_weights, routing_indices, routing_stats, complexity):
        """Apply complexity-aware Top-K masking without CPU synchronization.

        Older versions converted the scalar complexity score to Python with
        `.item()` and then sliced Top-K tensors. That forces GPU/MPS sync and
        creates dynamic tensor shapes. Keeping the full Top-K shape while
        zeroing low-rank weights preserves the adaptive behavior with a much
        friendlier execution path.
        """
        top_k = routing_weights.shape[1]
        if top_k <= 1:
            return routing_weights, routing_indices, routing_stats, top_k

        safe_complexity = torch.nan_to_num(complexity, nan=1.0, posinf=1.0, neginf=1.0).clamp(0.3, 1.5)
        keep_count = torch.round(safe_complexity * top_k).clamp(1, top_k)
        expert_rank = torch.arange(1, top_k + 1, device=routing_weights.device, dtype=keep_count.dtype)
        mask = (expert_rank.view(1, top_k, 1, 1) <= keep_count).to(routing_weights.dtype)

        routing_weights = routing_weights * mask
        routing_weights = routing_weights / routing_weights.sum(dim=1, keepdim=True).clamp_min(1e-6)

        if self.training and isinstance(routing_stats, dict):
            flat_indices = routing_indices.view(routing_indices.shape[0], top_k).to(torch.long)
            flat_weights = routing_weights.view(routing_weights.shape[0], top_k)
            usage = F.one_hot(flat_indices, num_classes=self.num_experts).to(flat_weights.dtype)
            usage = (usage * flat_weights.unsqueeze(-1)).sum(dim=(0, 1))
            routing_stats['expert_usage'] = usage / usage.sum().clamp_min(1e-6)
            routing_stats['effective_top_k'] = keep_count.detach()

        return routing_weights, routing_indices, routing_stats, top_k

    def _update_temperature(self):
        """Cosine annealing of router temperature over training."""
        # Short schedule: anneal over 2000 steps (not 5000)
        anneal_steps = 2000
        progress = min(1.0, self._training_step_value / anneal_steps)
        # Cosine annealing
        cos_val = 0.5 * (1 + math.cos(math.pi * progress))
        current_temp = self.final_temperature + (self.initial_temperature - self.final_temperature) * cos_val
        self.routing.temperature = max(current_temp, 0.1)

    def forward(self, x):
        B, C, H, W = x.shape

        if self.training:
            self._update_temperature()
            self.training_step += 1
            self._training_step_value += 1

        # ── 1. SE-Gated Channel Allocation ──
        gate_weights = self.se_gate(x)                        # [B, C]
        # Separate gate for static and dynamic portions
        gate_static = gate_weights[:, :self.static_channels].unsqueeze(-1).unsqueeze(-1)   # [B, Cs, 1, 1]
        gate_dynamic = gate_weights[:, self.static_channels:].unsqueeze(-1).unsqueeze(-1)  # [B, Cd, 1, 1]

        x_static_raw = x[:, :self.static_channels, :, :]
        x_dynamic_raw = x[:, self.static_channels:, :, :]

        # Apply SE gates
        x_static = x_static_raw * gate_static
        x_dynamic = x_dynamic_raw * gate_dynamic

        # ── 2. Static Path ──
        out_static = self.static_net(x_static)

        # ── 3. Stable Complexity Estimation ──
        complexity = self._safe_complexity(x_dynamic)

        # ── 4. Dual-Stream Routing ──
        routing_weights, routing_indices, routing_stats = self.routing(x_dynamic)
        routing_weights, routing_indices, routing_stats, adaptive_top_k = self._apply_complexity_gate(
            routing_weights, routing_indices, routing_stats, complexity
        )

        # ── 5. Fused Expert Computation ──
        out_dynamic = self.fused_experts(
            x_dynamic, routing_weights, routing_indices, adaptive_top_k
        )

        # ── 6. Feature Fusion + Residual ──
        out_concat = torch.cat([out_static, out_dynamic], dim=1)
        out = self.proj(out_concat)
        out = self.bn(out) + x

        # ── 7. Auxiliary Loss ──
        if self.training:
            router_probs = routing_stats.get('router_probs')
            router_logits = routing_stats.get('router_logits')
            topk_indices = routing_stats.get('topk_indices')

            if isinstance(router_probs, torch.Tensor) and isinstance(router_logits, torch.Tensor):
                aux_loss = self.moe_loss_fn(router_probs, router_logits, topk_indices)
                MOE_LOSS_REGISTRY[self] = aux_loss
                _record_moe_snapshot(
                    self,
                    expert_usage=routing_stats.get('expert_usage'),
                    topk_indices=topk_indices,
                    topk_weights=routing_weights,
                    router_probs=router_probs,
                    aux_loss=aux_loss,
                )

        return out

    @property
    def aux_loss(self):
        return _get_moe_aux_loss(self)

    def get_gflops(self, input_shape):
        B, C, H, W = input_shape
        flops = {}

        # SE gate
        se_hidden = max(C // 4, 4)
        flops['se_gate'] = (B * C * se_hidden + B * se_hidden * C) * 2 / 1e9

        # Static path
        flops['static_path'] = FlopsUtils.count_conv2d(
            self.static_net, (B, self.static_channels, H, W)) / 1e9

        # Router
        flops['router'] = self.routing.compute_flops(
            (B, self.dynamic_channels, H, W)) / 1e9

        # Complexity estimator
        flops['complexity_estimator'] = FlopsUtils.count_conv2d(
            self.complexity_estimator, (B, self.dynamic_channels, H, W)) / 1e9

        # Fused experts (effective)
        flops['effective_experts'] = self.fused_experts.compute_flops(
            (B, self.dynamic_channels, H, W)) / 1e9

        # Projection
        flops['projection'] = FlopsUtils.count_conv2d(
            self.proj, (B, self.out_channels, H, W)) / 1e9

        flops['total_gflops'] = sum(flops.values())
        return flops

    def get_efficiency_stats(self, input_shape):
        flops = self.get_gflops(input_shape)
        return {
            'gflops': flops,
            'num_params': sum(p.numel() for p in self.parameters()) / 1e6,
            'current_temperature': self.routing.temperature,
            'alpha_gate': torch.sigmoid(self.routing.alpha).item(),
        }

    def __deepcopy__(self, memo):
        return _robust_deepcopy(self, memo)

class FusedExpertGroup(nn.Module):
    """
    Fused Expert Group: Reduces memory access via kernel fusion.

    Optimization Strategies:
    1. Merges convolution kernels of multiple experts into a single large convolution.
    2. Uses grouped convolution for expert isolation.
    3. Uses dynamic slicing to extract Top-K expert outputs.
    """

    def __init__(self, in_channels, out_channels, num_experts, num_groups=8, top_k=2):
        super().__init__()
        self.num_experts = num_experts
        self.out_channels = out_channels
        self.top_k = min(int(top_k), num_experts)
        fused_out_channels = num_experts * out_channels
        conv_groups = min(get_safe_groups(in_channels, num_groups), fused_out_channels)
        while conv_groups > 1 and (in_channels % conv_groups != 0 or fused_out_channels % conv_groups != 0):
            conv_groups -= 1
        self.num_groups = max(1, conv_groups)

        # === Fused Convolution: Merged weights of all experts ===
        # Output channels = num_experts * out_channels
        self.fused_conv = nn.Conv2d(
            in_channels,
            fused_out_channels,
            kernel_size=3,
            padding=1,
            groups=self.num_groups,
            bias=False
        )

        # Independent normalization affine parameters for each expert. Keeping
        # them as compact tables avoids stacking ModuleList parameters every
        # forward while preserving per-expert scaling.
        self.norm_groups = get_safe_groups(out_channels, num_groups)
        self.norm_eps = 1e-5
        self.expert_norm_weight = nn.Parameter(torch.ones(num_experts, out_channels))
        self.expert_norm_bias = nn.Parameter(torch.zeros(num_experts, out_channels))

        self.activation = nn.SiLU(inplace=True)

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs):
        """Map legacy per-expert GroupNorm keys to compact affine tables."""
        weight_key = prefix + "expert_norm_weight"
        bias_key = prefix + "expert_norm_bias"
        legacy_weight_keys = [prefix + f"expert_norms.{i}.weight" for i in range(self.num_experts)]
        legacy_bias_keys = [prefix + f"expert_norms.{i}.bias" for i in range(self.num_experts)]

        if weight_key not in state_dict and all(k in state_dict for k in legacy_weight_keys):
            state_dict[weight_key] = torch.stack([state_dict.pop(k) for k in legacy_weight_keys], dim=0)
        if bias_key not in state_dict and all(k in state_dict for k in legacy_bias_keys):
            state_dict[bias_key] = torch.stack([state_dict.pop(k) for k in legacy_bias_keys], dim=0)

        super()._load_from_state_dict(state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs)

    def forward(self, x, routing_weights, routing_indices, top_k):
        B, C, H, W = x.shape
        E, OC = self.num_experts, self.out_channels

        # === 1. Fused Forward Pass (Compute all experts in one convolution) ===
        fused_out = self.fused_conv(x)  # [B, E*OC, H, W]

        # === 2. Reshape to Expert Dimension ===
        fused_out = fused_out.view(B, E, OC, H, W)

        # === 3. Top-K gather FIRST (process only selected experts) ===
        # Gathering before normalization means we only run GroupNorm/activation on
        # top_k experts instead of all E experts -> big saving when E >> top_k.
        idx = routing_indices.view(B, top_k)              # [B, top_k]
        wts = routing_weights.view(B, top_k)              # [B, top_k]
        idx_exp = idx.view(B, top_k, 1, 1, 1).expand(B, top_k, OC, H, W)
        selected = torch.gather(fused_out, 1, idx_exp)    # [B, top_k, OC, H, W]

        # === 4. Vectorized per-expert GroupNorm (no Python loops / mask sync) ===
        w_sel = self.expert_norm_weight[idx].to(fused_out.dtype)  # [B, top_k, OC]
        b_sel = self.expert_norm_bias[idx].to(fused_out.dtype)    # [B, top_k, OC]

        # group_norm over channel dim per (sample, k) instance
        flat = selected.reshape(B * top_k, OC, H, W)
        normed = F.group_norm(flat, self.norm_groups, None, None, self.norm_eps).view(B, top_k, OC, H, W)
        normed = normed * w_sel.view(B, top_k, OC, 1, 1) + b_sel.view(B, top_k, OC, 1, 1)
        normed = self.activation(normed)

        # === 5. Weighted sum over top_k ===
        output = (normed * wts.view(B, top_k, 1, 1, 1)).sum(dim=1)  # [B, OC, H, W]

        return output

    def compute_flops(self, input_shape):
        """FLOPs calculation"""
        B, C, H, W = input_shape
        # FLOPs of fused convolution
        flops = FlopsUtils.count_conv2d(self.fused_conv, input_shape)
        # FLOPs of Top-K GroupNorm/activation (approximate)
        flops += B * self.top_k * self.out_channels * H * W * 10
        return flops

class HybridAdaptiveGateMoE(AdaptiveGateMoE):
    """
    v0.6 MoE: hybrid expert backend with lightweight channel mixing.

    Layers with fewer experts use the fused backend from v0.5 to amortize
    launch overhead. Layers with many experts use the shared inverted backend
    from v0.4 to avoid computing large inactive expert sets. A small channel
    shuffle before projection improves static/dynamic feature exchange.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        num_experts: int = 4,
        top_k: int = 2,
        split_ratio: float = 0.5,
        num_groups: int = 8,
        initial_temperature: float = 1.2,
        final_temperature: float = 0.5,
        balance_loss_coeff: float = 0.01,
        router_z_loss_coeff: float = 1e-3,
        entropy_loss_coeff: float = 0.01,
        fused_expert_threshold: int = 8,
        shuffle_groups: int = 2,
    ):
        super().__init__(
            in_channels,
            out_channels,
            num_experts,
            top_k,
            split_ratio,
            num_groups,
            initial_temperature,
            final_temperature,
            balance_loss_coeff,
            router_z_loss_coeff,
            entropy_loss_coeff,
        )
        self.fused_expert_threshold = fused_expert_threshold
        self.shuffle_groups = shuffle_groups if out_channels % shuffle_groups == 0 else 1
        if num_experts <= fused_expert_threshold:
            self.expert_backend = "fused"
            self.fused_experts = FusedExpertGroup(self.dynamic_channels, self.out_dynamic, num_experts, num_groups, top_k=top_k)
        else:
            self.expert_backend = "shared_inverted"
            self.fused_experts = SharedInvertedExpertGroup(
                self.dynamic_channels,
                self.out_dynamic,
                num_experts,
                top_k=top_k,
                weight_threshold=0.0,
            )

    def _channel_shuffle(self, x: torch.Tensor) -> torch.Tensor:
        if self.shuffle_groups <= 1:
            return x
        B, C, H, W = x.shape
        return x.view(B, self.shuffle_groups, C // self.shuffle_groups, H, W).transpose(1, 2).reshape(B, C, H, W)

    def forward(self, x):
        B, C, H, W = x.shape

        if self.training:
            self._update_temperature()
            self.training_step += 1
            self._training_step_value += 1

        gate_weights = self.se_gate(x)
        gate_static = gate_weights[:, :self.static_channels].unsqueeze(-1).unsqueeze(-1)
        gate_dynamic = gate_weights[:, self.static_channels:].unsqueeze(-1).unsqueeze(-1)

        x_static = x[:, :self.static_channels, :, :] * gate_static
        x_dynamic = x[:, self.static_channels:, :, :] * gate_dynamic

        out_static = self.static_net(x_static)

        complexity = self._safe_complexity(x_dynamic)

        routing_weights, routing_indices, routing_stats = self.routing(x_dynamic)
        routing_weights, routing_indices, routing_stats, adaptive_top_k = self._apply_complexity_gate(
            routing_weights, routing_indices, routing_stats, complexity
        )

        out_dynamic = self.fused_experts(x_dynamic, routing_weights, routing_indices, adaptive_top_k)

        out_concat = self._channel_shuffle(torch.cat([out_static, out_dynamic], dim=1))
        out = self.proj(out_concat)
        out = self.bn(out) + x

        if self.training:
            router_probs = routing_stats.get('router_probs')
            router_logits = routing_stats.get('router_logits')
            topk_indices = routing_stats.get('topk_indices')
            if isinstance(router_probs, torch.Tensor) and isinstance(router_logits, torch.Tensor):
                aux_loss = self.moe_loss_fn(router_probs, router_logits, topk_indices)
                MOE_LOSS_REGISTRY[self] = aux_loss
                _record_moe_snapshot(
                    self,
                    expert_usage=routing_stats.get('expert_usage'),
                    topk_indices=topk_indices,
                    topk_weights=routing_weights,
                    router_probs=router_probs,
                    aux_loss=aux_loss,
                )

        return out
