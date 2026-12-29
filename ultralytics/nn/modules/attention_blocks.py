"""Attention residual, ViT-5, LaSt and ULM blocks adapted from Ultralytics Ultra."""
from __future__ import annotations

import math
import torch
from torch import nn
from torch.nn import functional as F
from einops import rearrange, repeat
from timm.models.layers import DropPath
try:
    from flash_attn import flash_attn_func
except (ImportError, OSError):
    flash_attn_func = None

from .conv import Conv, DWConv
from .block import ABlock, Bottleneck, C2f, C3k, PSABlock

class LazyStrike(nn.Module):
    """
    LazyStrike module adapted from "Vision Transformers Need More Than Registers".
    Calculates stability scores using channel-wise 1D FFT and masks out lazy background tokens.
    """
    def __init__(self, dim, keep_ratio=0.5):
        super().__init__()
        self.keep_ratio = keep_ratio

        # Pre-compute and register the 1D Gaussian kernel
        kernel = self.gaussian_kernel_1d(dim, dim ** 0.5)
        self.register_buffer("gs_k", kernel.view(1, 1, dim))

    def gaussian_kernel_1d(self, kernel_size, sigma):
        x = torch.arange(-kernel_size // 2 + 1, kernel_size // 2 + 1).float()
        kernel = torch.exp(-0.5 * (x / sigma) ** 2)
        kernel = kernel / torch.max(kernel)
        return kernel

    def forward(self, v):
        """
        v: Tensor of shape (B, N, C)
        """
        B, N, C = v.shape

        # FFT often requires float32 to avoid precision/support issues in half-precision training
        v_float = v.float()

        # 1. 1D FFT and Low-pass filtering
        v_freq = torch.fft.fft(v_float, dim=-1)
        v_freq = torch.fft.fftshift(v_freq, dim=-1)
        v_freq = v_freq * self.gs_k
        v_freq = torch.fft.ifftshift(v_freq, dim=-1)
        v_lp = torch.fft.ifft(v_freq, dim=-1).real

        # 2. Compute Stability Score (diff)
        eps = 1e-6
        diff = v_float / (torch.abs(v_lp - v_float) + eps)

        # 3. Channel-wise Top-K Selection
        K = max(1, int(N * self.keep_ratio))
        _, indices = torch.topk(diff, k=K, dim=1, largest=True)

        # 4. Create Mask and Apply
        mask = torch.zeros_like(diff)
        mask.scatter_(1, indices, 1.0)

        # Apply mask to original precision tensor
        return v * mask.to(v.dtype)


class LaSt_AAttn(nn.Module):
    """
    Area-attention module integrated with LazyStrike to prevent lazy aggregation.
    """
    def __init__(self, dim, num_heads, area=1, use_last=True, last_ratio=0.5):
        super().__init__()
        self.area = area
        self.num_heads = num_heads
        self.head_dim = head_dim = dim // num_heads
        all_head_dim = head_dim * self.num_heads

        self.qk = Conv(dim, all_head_dim * 2, 1, act=False)
        self.v = Conv(dim, all_head_dim, 1, act=False)
        self.proj = Conv(all_head_dim, dim, 1, act=False)

        self.pe = Conv(all_head_dim, dim, 5, 1, 2, g=dim, act=False)

        # LazyStrike initialization
        self.use_last = use_last
        if self.use_last:
            self.lazy_strike = LazyStrike(all_head_dim, keep_ratio=last_ratio)

    def forward(self, x):
        B, C, H, W = x.shape
        N = H * W

        qk = self.qk(x).flatten(2).transpose(1, 2)

        # Extract Value and process with LazyStrike before attention
        v = self.v(x)
        pp = self.pe(v)
        v = v.flatten(2).transpose(1, 2)  # Shape: (B, N, C_all)

        # 核心改動：對 Value 矩陣應用 LazyStrike 遮罩，消除背景捷徑
        if self.use_last:
            v = self.lazy_strike(v)

        if self.area > 1:
            qk = qk.reshape(B * self.area, N // self.area, C * 2)
            v = v.reshape(B * self.area, N // self.area, C)
            B, N, _ = qk.shape

        q, k = qk.split([C, C], dim=2)

        if x.is_cuda and flash_attn_func is not None:
            q = q.view(B, N, self.num_heads, self.head_dim)
            k = k.view(B, N, self.num_heads, self.head_dim)
            v = v.view(B, N, self.num_heads, self.head_dim)

            x = flash_attn_func(
                q.contiguous().half(),
                k.contiguous().half(),
                v.contiguous().half()
            ).to(q.dtype)
        else:
            q = q.transpose(1, 2).view(B, self.num_heads, self.head_dim, N)
            k = k.transpose(1, 2).view(B, self.num_heads, self.head_dim, N)
            v = v.transpose(1, 2).view(B, self.num_heads, self.head_dim, N)

            attn = (q.transpose(-2, -1) @ k) * (self.head_dim ** -0.5)
            max_attn = attn.max(dim=-1, keepdim=True).values
            exp_attn = torch.exp(attn - max_attn)
            attn = exp_attn / exp_attn.sum(dim=-1, keepdim=True)
            x = (v @ attn.transpose(-2, -1))

            x = x.permute(0, 3, 1, 2)

        if self.area > 1:
            x = x.reshape(B // self.area, N * self.area, C)
            B, N, _ = x.shape
        x = x.reshape(B, H, W, C).permute(0, 3, 1, 2)

        return self.proj(x + pp)


class LaSt_ABlock(nn.Module):
    """
    ABlock class implementing a Area-Attention block with effective feature extraction and LazyStrike.
    """
    def __init__(self, dim, num_heads, mlp_ratio=1.2, area=1, use_last=True, last_ratio=0.5):
        super().__init__()

        self.attn = LaSt_AAttn(dim, num_heads=num_heads, area=area, use_last=use_last, last_ratio=last_ratio)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(Conv(dim, mlp_hidden_dim, 1), Conv(mlp_hidden_dim, dim, 1, act=False))

        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Conv2d):
            nn.init.trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        x = x + self.attn(x)
        x = x + self.mlp(x)
        return x


class LaSt_A2C2f(nn.Module):
    """
    A2C2f module with residual enhanced feature extraction and LaSt-ViT improvements.
    """
    def __init__(self, c1, c2, n=1, a2=True, area=1, residual=False, mlp_ratio=2.0, e=0.5, g=1, shortcut=True, use_last=True, last_ratio=0.5):
        super().__init__()
        c_ = int(c2 * e)
        assert c_ % 32 == 0, "Dimension of ABlock be a multiple of 32."

        num_heads = c_ // 32

        self.cv1 = Conv(c1, c_, 1, 1)
        self.cv2 = Conv((1 + n) * c_, c2, 1)

        init_values = 0.01
        self.gamma = nn.Parameter(init_values * torch.ones((c2)), requires_grad=True) if a2 and residual else None

        self.m = nn.ModuleList(
            nn.Sequential(*(LaSt_ABlock(c_, num_heads, mlp_ratio, area, use_last, last_ratio) for _ in range(2))) if a2 else C3k(c_, c_, 2, shortcut, g) for _ in range(n)
        )

    def forward(self, x):
        y = [self.cv1(x)]
        y.extend(m(y[-1]) for m in self.m)
        if self.gamma is not None:
            return x + self.gamma.view(1, -1, 1, 1) * self.cv2(torch.cat(y, 1))
        return self.cv2(torch.cat(y, 1))

# ---------------------------------------------------------
# 新增: ViT-5 (RMSNorm、RoPE) 核心模塊，針對密集特徵圖適配
# ---------------------------------------------------------
def rotate_half(x):
    """Rotates half the hidden dims of the input."""
    x = rearrange(x, '... (d r) -> ... d r', r=2)
    x1, x2 = x.unbind(dim=-1)
    x = torch.stack((-x2, x1), dim=-1)
    return rearrange(x, '... d r -> ... (d r)')


class RMSNorm(nn.Module):
    """RMSNorm applied to sequence components."""
    def __init__(self, hidden_size, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    def forward(self, hidden_states):
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.to(torch.float32)
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        return (self.weight * hidden_states).to(input_dtype)


class RMSNorm_spatial(nn.Module):
    """RMSNorm applied to spatial 2D feature maps (B, C, H, W)."""
    def __init__(self, hidden_size, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(1, hidden_size, 1, 1))
        self.variance_epsilon = eps

    def forward(self, hidden_states):
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.to(torch.float32)
        variance = hidden_states.pow(2).mean(1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        return (self.weight * hidden_states).to(input_dtype)


class VisionRotaryEmbedding(nn.Module):
    """2D RoPE adapting to spatial maps and avoiding Numpy."""
    def __init__(self, dim, pt_seq_len=14, theta=10000):
        super().__init__()
        freqs = 1. / (theta ** (torch.arange(0, dim, 2)[:(dim // 2)].float() / dim))
        self.pt_seq_len = pt_seq_len
        self.register_buffer("freqs", freqs)

    def forward(self, H, W, B, area, device, dtype=torch.float32):
        ty = torch.arange(H, device=device) / max(H, 1) * self.pt_seq_len
        tx = torch.arange(W, device=device) / max(W, 1) * self.pt_seq_len

        freqs_y = torch.einsum('..., f -> ... f', ty, self.freqs)
        freqs_y = repeat(freqs_y, '... n -> ... (n r)', r=2)

        freqs_x = torch.einsum('..., f -> ... f', tx, self.freqs)
        freqs_x = repeat(freqs_x, '... n -> ... (n r)', r=2)

        freqs_y = freqs_y[:, None, :].expand(H, W, -1)
        freqs_x = freqs_x[None, :, :].expand(H, W, -1)
        freqs = torch.cat([freqs_y, freqs_x], dim=-1)

        N = H * W
        freqs = freqs.view(1, N, 1, freqs.shape[-1])

        if area > 1:
            freqs = freqs.view(1, area, N // area, 1, freqs.shape[-1])
            freqs = freqs.expand(B, area, N // area, 1, freqs.shape[-1]).reshape(B * area, N // area, 1, freqs.shape[-1])
        else:
            freqs = freqs.expand(B, N, 1, freqs.shape[-1])

        # 修復：將算好的 RoPE 的 sin、cos 手動轉回輸入對象對應的 dtype (例如 FP16)
        return freqs.cos().to(dtype), freqs.sin().to(dtype)


class AAttn_5(nn.Module):
    """
    ViT-5 Modernized Area-attention module.
    Features QK-Norm, 2D RoPE, Bias-Free Projections, and Learnable Registers.
    """
    def __init__(self, dim, num_heads, area=1, num_registers=4, qk_norm=True):
        super().__init__()
        self.area = area
        self.num_heads = num_heads
        self.head_dim = head_dim = dim // num_heads
        all_head_dim = head_dim * self.num_heads

        # ViT-5: We remove bias terms in the QKV projection layers
        self.qk = nn.Conv2d(dim, all_head_dim * 2, 1, bias=False)
        self.v = nn.Conv2d(dim, all_head_dim, 1, bias=False)
        self.proj = nn.Conv2d(all_head_dim, dim, 1, bias=False)

        self.pe = nn.Conv2d(all_head_dim, dim, 5, 1, 2, groups=dim, bias=False)

        # ViT-5: QK-Norm
        self.qk_norm = qk_norm
        if qk_norm:
            self.q_norm = RMSNorm(head_dim, eps=1e-6)
            self.k_norm = RMSNorm(head_dim, eps=1e-6)

        # ViT-5: 2D RoPE
        self.rope = VisionRotaryEmbedding(head_dim // 2, theta=10000)

        # ViT-5: Register Tokens
        self.num_registers = num_registers
        if num_registers > 0:
            self.rope_reg_size = int(math.isqrt(num_registers))
            assert self.rope_reg_size ** 2 == num_registers, "num_registers must be a square number"
            self.q_reg = nn.Parameter(torch.zeros(1, num_registers, num_heads, head_dim))
            self.k_reg = nn.Parameter(torch.zeros(1, num_registers, num_heads, head_dim))
            self.v_reg = nn.Parameter(torch.zeros(1, num_registers, num_heads, head_dim))
            nn.init.trunc_normal_(self.q_reg, std=.02)
            nn.init.trunc_normal_(self.k_reg, std=.02)
            nn.init.trunc_normal_(self.v_reg, std=.02)

            # Registers need high-frequency separate 2D RoPE bases (theta=100)
            self.rope_reg = VisionRotaryEmbedding(head_dim // 2, pt_seq_len=self.rope_reg_size, theta=100)

    def forward(self, x):
        B, C, H, W = x.shape
        N = H * W

        qk = self.qk(x).flatten(2).transpose(1, 2)
        v_orig = self.v(x)
        pp = self.pe(v_orig)
        v = v_orig.flatten(2).transpose(1, 2)

        if self.area > 1:
            qk = qk.reshape(B * self.area, N // self.area, C * 2)
            v = v.reshape(B * self.area, N // self.area, C)
            B_area, N_area = B * self.area, N // self.area
        else:
            B_area, N_area = B, N

        q, k = qk.split([C, C], dim=2)

        q = q.view(B_area, N_area, self.num_heads, self.head_dim)
        k = k.view(B_area, N_area, self.num_heads, self.head_dim)
        v = v.view(B_area, N_area, self.num_heads, self.head_dim)

        # QK Normalization
        if self.qk_norm:
            qk_dtype = q.dtype
            q = self.q_norm(q).to(qk_dtype)
            k = self.k_norm(k).to(qk_dtype)

        # Apply spatial 2D RoPE
        # 修復：傳遞 x.dtype 保證矩陣乘法不會溢出至 FP32
        freqs_cos, freqs_sin = self.rope(H, W, B, self.area, x.device, x.dtype)
        q = q * freqs_cos + rotate_half(q) * freqs_sin
        k = k * freqs_cos + rotate_half(k) * freqs_sin

        # Dynamic Appending of Register Tokens
        if self.num_registers > 0:
            q_reg = self.q_reg.expand(B_area, self.num_registers, -1, -1)
            k_reg = self.k_reg.expand(B_area, self.num_registers, -1, -1)
            v_reg = self.v_reg.expand(B_area, self.num_registers, -1, -1)

            if self.qk_norm:
                q_reg = self.q_norm(q_reg).to(x.dtype)
                k_reg = self.k_norm(k_reg).to(x.dtype)

            freqs_cos_reg, freqs_sin_reg = self.rope_reg(self.rope_reg_size, self.rope_reg_size, B_area, 1, x.device, x.dtype)
            q_reg = q_reg * freqs_cos_reg + rotate_half(q_reg) * freqs_sin_reg
            k_reg = k_reg * freqs_cos_reg + rotate_half(k_reg) * freqs_sin_reg

            q = torch.cat([q, q_reg], dim=1)
            k = torch.cat([k, k_reg], dim=1)
            v = torch.cat([v, v_reg], dim=1)

        # Execution of Flash Attention / Standard Attention
        if x.is_cuda and flash_attn_func is not None:
            # Flash Attention 只接受 fp16/bf16，需要安全轉型
            attn_dtype = q.dtype if q.dtype in (torch.float16, torch.bfloat16) else torch.float16
            x_attn = flash_attn_func(
                q.contiguous().to(attn_dtype),
                k.contiguous().to(attn_dtype),
                v.contiguous().to(attn_dtype)
            ).to(x.dtype)

            x_attn = x_attn[:, :N_area, :, :] # Remove registers
            x_attn = x_attn.reshape(B_area, N_area, C)
        else:
            q = q.transpose(1, 2)
            k = k.transpose(1, 2)
            v = v.transpose(1, 2)

            attn = (q @ k.transpose(-2, -1)) * (self.head_dim ** -0.5)
            max_attn = attn.max(dim=-1, keepdim=True).values
            exp_attn = torch.exp(attn - max_attn)
            attn = exp_attn / exp_attn.sum(dim=-1, keepdim=True)
            x_attn = (attn @ v)

            x_attn = x_attn.transpose(1, 2)[:, :N_area, :, :] # Remove registers
            x_attn = x_attn.reshape(B_area, N_area, C)

        # Restore original spatial shape mapping
        if self.area > 1:
            x_attn = x_attn.reshape(B, N, C)

        x_attn = x_attn.reshape(B, H, W, C).permute(0, 3, 1, 2)

        return self.proj(x_attn + pp)


class ABlock_5(nn.Module):
    """
    ViT-5 Modernized ABlock.
    Incorporating Pre-RMSNorm, LayerScale and preventing SwiGLU over-gating.
    """
    def __init__(self, dim, num_heads, mlp_ratio=1.2, area=1, num_registers=4, qk_norm=True, layer_scale=True, init_values=1e-4):
        super().__init__()

        self.norm1 = RMSNorm_spatial(dim, eps=1e-6)
        self.attn = AAttn_5(dim, num_heads=num_heads, area=area, num_registers=num_registers, qk_norm=qk_norm)

        self.norm2 = RMSNorm_spatial(dim, eps=1e-6)
        mlp_hidden_dim = int(dim * mlp_ratio)

        # ViT-5: To avoid sparsity logic issue of combining SwiGLU and LayerScale, uses explicit GELU formulation.
        self.mlp = nn.Sequential(
            nn.Conv2d(dim, mlp_hidden_dim, 1, bias=False),
            nn.GELU(),
            nn.Conv2d(mlp_hidden_dim, dim, 1, bias=False)
        )

        self.layer_scale = layer_scale
        if layer_scale:
            self.gamma_1 = nn.Parameter(init_values * torch.ones((1, dim, 1, 1)), requires_grad=True)
            self.gamma_2 = nn.Parameter(init_values * torch.ones((1, dim, 1, 1)), requires_grad=True)

        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Conv2d):
            nn.init.trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        if self.layer_scale:
            # 加入 to(x.dtype) 安全防護避免被 FloatTensor 污染
            x = x + (self.gamma_1 * self.attn(self.norm1(x))).to(x.dtype)
            x = x + (self.gamma_2 * self.mlp(self.norm2(x))).to(x.dtype)
        else:
            x = x + self.attn(self.norm1(x))
            x = x + self.mlp(self.norm2(x))
        return x


class A2C2f_5(nn.Module):
    """
    A2C2f module utilizing modernized ViT-5 ABlock mechanics with R-ELAN mapping.
    """
    def __init__(self, c1, c2, n=1, a2=True, area=1, residual=False, mlp_ratio=2.0, e=0.5, g=1, shortcut=True):
        super().__init__()
        c_ = int(c2 * e)  # hidden channels
        assert c_ % 32 == 0, "Dimension of ABlock be a multiple of 32."

        num_heads = c_ // 32

        # 這裡假設您的環境中已經導入了 Conv / C3k (例如：from ultralytics.nn.modules import Conv, C3k)
        self.cv1 = Conv(c1, c_, 1, 1)
        self.cv2 = Conv((1 + n) * c_, c2, 1)

        init_values = 0.01
        self.gamma = nn.Parameter(init_values * torch.ones((c2)), requires_grad=True) if a2 and residual else None

        self.m = nn.ModuleList(
            nn.Sequential(*(ABlock_5(c_, num_heads, mlp_ratio, area) for _ in range(2))) if a2 else C3k(c_, c_, 2, shortcut, g) for _ in range(n)
        )

    def forward(self, x):
        """Forward pass through R-ELAN layer."""
        y =[self.cv1(x)]
        y.extend(m(y[-1]) for m in self.m)
        if self.gamma is not None:
            # 同樣為殘差合併添加 dtype 強制轉換
            return x + (self.gamma.view(1, -1, 1, 1) * self.cv2(torch.cat(y, 1))).to(x.dtype)
        return self.cv2(torch.cat(y, 1))

# ---------------------------------------------------------
# 新增: RoPEMixed 核心模塊，針對密集特徵圖適配
# ---------------------------------------------------------
class VisionRotaryEmbeddingMixed(nn.Module):
    """2D RoPE-Mixed: Adapting to spatial maps with learnable mixed-axis frequencies."""
    def __init__(self, head_dim, num_heads, theta=10.0, rotate=True):
        super().__init__()
        assert head_dim % 4 == 0, "head_dim must be divisible by 4 for RoPE-Mixed"
        self.head_dim = head_dim
        self.num_heads = num_heads

        freqs_x = []
        freqs_y =[]
        # 初始化基底倍率
        mag = 1 / (theta ** (torch.arange(0, head_dim, 4)[: (head_dim // 4)].float() / head_dim))

        for i in range(num_heads):
            angles = torch.rand(1) * 2 * math.pi if rotate else torch.zeros(1)
            fx = torch.cat([mag * torch.cos(angles), mag * torch.cos(math.pi/2 + angles)], dim=-1)
            fy = torch.cat([mag * torch.sin(angles), mag * torch.sin(math.pi/2 + angles)], dim=-1)
            freqs_x.append(fx)
            freqs_y.append(fy)

        # [num_heads, head_dim // 2] - RoPE-Mixed 的核心: 讓頻率矩陣可學習 (Learnable Parameter)
        self.freqs_x = nn.Parameter(torch.stack(freqs_x, dim=0), requires_grad=True)
        self.freqs_y = nn.Parameter(torch.stack(freqs_y, dim=0), requires_grad=True)

    def forward(self, H, W, B, area, device, dtype=torch.float32):
        # 關閉 AMP 以避免生成網格與指數相加時發生 Float16 溢出
        with torch.cuda.amp.autocast(enabled=False):
            t_x = torch.arange(W, device=device, dtype=torch.float32)
            t_y = torch.arange(H, device=device, dtype=torch.float32)

            # 【修復點】：將 'hd' 改為 'nd' 以避免和前面的 'h' (高度) 發生字母衝突
            fx = torch.einsum('w, nd -> w n d', t_x, self.freqs_x.float())
            fy = torch.einsum('h, nd -> h n d', t_y, self.freqs_y.float())

            #[H, W, num_heads, head_dim // 2] 混合雙軸
            freqs = fx.unsqueeze(0) + fy.unsqueeze(1)

            N = H * W
            freqs = freqs.view(N, self.num_heads, self.head_dim // 2)

            # 配對 Expand 用於 rotate_half (將 [f1, f2] 重複為[f1, f1, f2, f2])
            freqs = freqs.unsqueeze(-1).expand(*freqs.shape, 2).reshape(N, self.num_heads, self.head_dim)

            if area > 1:
                freqs = freqs.view(1, area, N // area, self.num_heads, self.head_dim)
                freqs = freqs.expand(B, area, N // area, self.num_heads, self.head_dim)
                freqs = freqs.reshape(B * area, N // area, self.num_heads, self.head_dim)
            else:
                freqs = freqs.view(1, N, self.num_heads, self.head_dim)
                freqs = freqs.expand(B, N, self.num_heads, self.head_dim)

            freqs_cos = freqs.cos().to(dtype)
            freqs_sin = freqs.sin().to(dtype)

        return freqs_cos, freqs_sin


class AAttn_5_RoPEMixed(nn.Module):
    """
    ViT-5 Modernized Area-attention module.
    Features QK-Norm, RoPE-Mixed, Bias-Free Projections, and Learnable Registers.
    """
    def __init__(self, dim, num_heads, area=1, num_registers=4, qk_norm=True):
        super().__init__()
        self.area = area
        self.num_heads = num_heads
        self.head_dim = head_dim = dim // num_heads
        all_head_dim = head_dim * self.num_heads

        # Bias-Free
        self.qk = nn.Conv2d(dim, all_head_dim * 2, 1, bias=False)
        self.v = nn.Conv2d(dim, all_head_dim, 1, bias=False)
        self.proj = nn.Conv2d(all_head_dim, dim, 1, bias=False)
        self.pe = nn.Conv2d(all_head_dim, dim, 5, 1, 2, groups=dim, bias=False)

        # QK-Norm
        self.qk_norm = qk_norm
        if qk_norm:
            self.q_norm = RMSNorm(head_dim, eps=1e-6)
            self.k_norm = RMSNorm(head_dim, eps=1e-6)

        # ViT-5: 2D RoPE-Mixed
        self.rope = VisionRotaryEmbeddingMixed(head_dim, num_heads, theta=10.0, rotate=True)

        # Register Tokens
        self.num_registers = num_registers
        if num_registers > 0:
            self.rope_reg_size = int(math.isqrt(num_registers))
            assert self.rope_reg_size ** 2 == num_registers, "num_registers must be a square number"
            self.q_reg = nn.Parameter(torch.zeros(1, num_registers, num_heads, head_dim))
            self.k_reg = nn.Parameter(torch.zeros(1, num_registers, num_heads, head_dim))
            self.v_reg = nn.Parameter(torch.zeros(1, num_registers, num_heads, head_dim))
            nn.init.trunc_normal_(self.q_reg, std=.02)
            nn.init.trunc_normal_(self.k_reg, std=.02)
            nn.init.trunc_normal_(self.v_reg, std=.02)

            # Registers need high-frequency separate RoPE-Mixed bases
            self.rope_reg = VisionRotaryEmbeddingMixed(head_dim, num_heads, theta=100.0, rotate=True)

    def forward(self, x):
        B, C, H, W = x.shape
        N = H * W

        qk = self.qk(x).flatten(2).transpose(1, 2)
        v_orig = self.v(x)
        pp = self.pe(v_orig)
        v = v_orig.flatten(2).transpose(1, 2)

        if self.area > 1:
            qk = qk.reshape(B * self.area, N // self.area, C * 2)
            v = v.reshape(B * self.area, N // self.area, C)
            B_area, N_area = B * self.area, N // self.area
        else:
            B_area, N_area = B, N

        q, k = qk.split([C, C], dim=2)
        q = q.view(B_area, N_area, self.num_heads, self.head_dim)
        k = k.view(B_area, N_area, self.num_heads, self.head_dim)
        v = v.view(B_area, N_area, self.num_heads, self.head_dim)

        if self.qk_norm:
            qk_dtype = q.dtype
            q = self.q_norm(q).to(qk_dtype)
            k = self.k_norm(k).to(qk_dtype)

        # Apply spatial 2D RoPE-Mixed
        freqs_cos, freqs_sin = self.rope(H, W, B, self.area, x.device, x.dtype)
        q = q * freqs_cos + rotate_half(q) * freqs_sin
        k = k * freqs_cos + rotate_half(k) * freqs_sin

        if self.num_registers > 0:
            q_reg = self.q_reg.expand(B_area, self.num_registers, -1, -1)
            k_reg = self.k_reg.expand(B_area, self.num_registers, -1, -1)
            v_reg = self.v_reg.expand(B_area, self.num_registers, -1, -1)

            if self.qk_norm:
                q_reg = self.q_norm(q_reg).to(x.dtype)
                k_reg = self.k_norm(k_reg).to(x.dtype)

            freqs_cos_reg, freqs_sin_reg = self.rope_reg(self.rope_reg_size, self.rope_reg_size, B_area, 1, x.device, x.dtype)
            q_reg = q_reg * freqs_cos_reg + rotate_half(q_reg) * freqs_sin_reg
            k_reg = k_reg * freqs_cos_reg + rotate_half(k_reg) * freqs_sin_reg

            q = torch.cat([q, q_reg], dim=1)
            k = torch.cat([k, k_reg], dim=1)
            v = torch.cat([v, v_reg], dim=1)

        # Flash Attention / Standard Attention (支援 AMP fp16/bf16 格式)
        if x.is_cuda and flash_attn_func is not None:
            attn_dtype = q.dtype if q.dtype in (torch.float16, torch.bfloat16) else torch.float16
            x_attn = flash_attn_func(
                q.contiguous().to(attn_dtype),
                k.contiguous().to(attn_dtype),
                v.contiguous().to(attn_dtype)
            ).to(x.dtype)

            x_attn = x_attn[:, :N_area, :, :] # Remove registers
            x_attn = x_attn.reshape(B_area, N_area, C)
        else:
            q = q.transpose(1, 2)
            k = k.transpose(1, 2)
            v = v.transpose(1, 2)

            attn = (q @ k.transpose(-2, -1)) * (self.head_dim ** -0.5)
            max_attn = attn.max(dim=-1, keepdim=True).values
            exp_attn = torch.exp(attn - max_attn)
            attn = exp_attn / exp_attn.sum(dim=-1, keepdim=True)
            x_attn = (attn @ v)

            x_attn = x_attn.transpose(1, 2)[:, :N_area, :, :]
            x_attn = x_attn.reshape(B_area, N_area, C)

        if self.area > 1:
            x_attn = x_attn.reshape(B, N, C)

        x_attn = x_attn.reshape(B, H, W, C).permute(0, 3, 1, 2)

        return self.proj(x_attn + pp)


class ABlock_5_RoPEMixed(nn.Module):
    """
    ViT-5 Modernized ABlock.
    Incorporating Pre-RMSNorm, LayerScale, RoPE-Mixed, timm DropPath and preventing SwiGLU over-gating.
    """
    def __init__(self, dim, num_heads, mlp_ratio=1.2, area=1, num_registers=4, qk_norm=True, layer_scale=True, init_values=1e-4, drop_path=0.):
        super().__init__()

        self.norm1 = RMSNorm_spatial(dim, eps=1e-6)
        self.attn = AAttn_5_RoPEMixed(dim, num_heads=num_heads, area=area, num_registers=num_registers, qk_norm=qk_norm)

        # Timm DropPath
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()

        self.norm2 = RMSNorm_spatial(dim, eps=1e-6)
        mlp_hidden_dim = int(dim * mlp_ratio)

        self.mlp = nn.Sequential(
            nn.Conv2d(dim, mlp_hidden_dim, 1, bias=False),
            nn.GELU(),
            nn.Conv2d(mlp_hidden_dim, dim, 1, bias=False)
        )

        self.layer_scale = layer_scale
        if layer_scale:
            self.gamma_1 = nn.Parameter(init_values * torch.ones((1, dim, 1, 1)), requires_grad=True)
            self.gamma_2 = nn.Parameter(init_values * torch.ones((1, dim, 1, 1)), requires_grad=True)

        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Conv2d):
            nn.init.trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        if self.layer_scale:
            x = x + self.drop_path((self.gamma_1 * self.attn(self.norm1(x))).to(x.dtype))
            x = x + self.drop_path((self.gamma_2 * self.mlp(self.norm2(x))).to(x.dtype))
        else:
            x = x + self.drop_path(self.attn(self.norm1(x)))
            x = x + self.drop_path(self.mlp(self.norm2(x)))
        return x


class A2C2f_5_RoPEMixed(nn.Module):
    """
    A2C2f module utilizing modernized ViT-5 ABlock mechanics with R-ELAN mapping.
    """
    def __init__(self, c1, c2, n=1, a2=True, area=1, residual=False, mlp_ratio=2.0, e=0.5, g=1, shortcut=True, drop_path=0.):
        super().__init__()
        c_ = int(c2 * e)  # hidden channels
        assert c_ % 32 == 0, "Dimension of ABlock be a multiple of 32."

        num_heads = c_ // 32

        # 這裡假設您的環境中已經導入了 Conv / C3k (例如：from ultralytics.nn.modules import Conv, C3k)
        self.cv1 = Conv(c1, c_, 1, 1)
        self.cv2 = Conv((1 + n) * c_, c2, 1)

        init_values = 0.01
        self.gamma = nn.Parameter(init_values * torch.ones((c2)), requires_grad=True) if a2 and residual else None

        self.m = nn.ModuleList(
            nn.Sequential(*(ABlock_5_RoPEMixed(c_, num_heads, mlp_ratio, area, drop_path=drop_path) for _ in range(2))) if a2 else C3k(c_, c_, 2, shortcut, g) for _ in range(n)
        )

    def forward(self, x):
        """Forward pass through R-ELAN layer."""
        y =[self.cv1(x)]
        y.extend(m(y[-1]) for m in self.m)
        if self.gamma is not None:
            return x + (self.gamma.view(1, -1, 1, 1) * self.cv2(torch.cat(y, 1))).to(x.dtype)
        return self.cv2(torch.cat(y, 1))

# ---------------------------------------------------------
# 新增: 基於 Attention Residuals 論文設計的空間特徵聚合模塊
# ---------------------------------------------------------
class SpatialAttnRes(nn.Module):
    """
    Attention Residuals (AttnRes) for spatial feature maps.
    Ref: Technical Report of Attention Residuals (Kimi Team)
    """
    def __init__(self, dim):
        super().__init__()
        # 論文規定: "Crucially, all pseudo-query vectors must be initialized to zero."
        # 這確保了初始化時對歷史層具有相同的注意力權重 (均勻分佈)，避免訓練初期的不穩定。
        self.w = nn.Parameter(torch.zeros(dim))

        # 論文規定: 使用 RMSNorm 來限制 Key 的幅度，避免具有較大輸出的層主導 Softmax
        self.norm = RMSNorm(dim, eps=1e-6)

    def forward(self, past_states):
        """
        past_states: 歷史層特徵列表 List[Tensor], Tensor shape=(B, C, H, W)
        """
        # 如果只有一層歷史狀態，直接返回 (無需計算 attention)
        if len(past_states) == 1:
            return past_states[0]

        # 1. 取得 Keys: 透過 Global Average Pooling 將 (B, C, H, W) 壓縮為 (B, C)
        keys =[F.adaptive_avg_pool2d(v, 1).flatten(1) for v in past_states]
        keys = torch.stack(keys, dim=1)  # shape: (B, L, C)，L為歷史層數

        # 2. Key 進行 RMSNorm 正規化 (防止個別層幅度爆炸)
        keys = self.norm(keys)           # shape: (B, L, C)

        # 3. 計算 Attention Logits (Pseudo-query 點乘 Keys)
        # w: (C,), keys: (B, L, C) -> logits: (B, L)
        logits = torch.einsum('c, b l c -> b l', self.w, keys)

        # 4. Softmax over depth (跨層的注意力權重分配)
        attn = F.softmax(logits, dim=-1) # shape: (B, L)

        # 5. Aggregate Values (加權歷史層特徵)
        # 使用 unbind 和 view 避免對 4D tensors 進行高成本的 stack，優化顯存佔用
        out = sum(a.view(-1, 1, 1, 1) * v for a, v in zip(attn.unbind(1), past_states))

        return out.to(past_states[0].dtype)


# ---------------------------------------------------------
# 修改: C3k2 整合 Attention Residuals
# ---------------------------------------------------------
class C3k2_AttnRes(C2f):
    """Faster Implementation of CSP Bottleneck with 2 convolutions and Attention Residuals."""

    def __init__(
        self,
        c1: int,
        c2: int,
        n: int = 1,
        c3k: bool = False,
        e: float = 0.5,
        attn: bool = False,
        g: int = 1,
        shortcut: bool = True,
    ):
        super().__init__(c1, c2, n, shortcut, g, e)
        self.m = nn.ModuleList(
            nn.Sequential(
                Bottleneck(self.c, self.c, shortcut, g),
                PSABlock(self.c, attn_ratio=0.5, num_heads=max(self.c // 64, 1)),
            )
            if attn
            else C3k(self.c, self.c, 2, shortcut, g)
            if c3k
            else Bottleneck(self.c, self.c, shortcut, g)
            for _ in range(n)
        )

        # 針對深度方向引入 AttnRes
        # 為每一個 Block 初始化一個專屬的 SpatialAttnRes 查詢器
        self.attn_res_layers = nn.ModuleList([SpatialAttnRes(self.c) for _ in range(n)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass with Attention Residual aggregation."""
        y = list(self.cv1(x).chunk(2, 1))

        # 記錄主幹上的歷史特徵狀態，用於計算 AttnRes
        past_states = [y[-1]]

        for i, m in enumerate(self.m):
            # 1. 運用 AttnRes 進行歷史特徵深度方向聚合
            h_in = self.attn_res_layers[i](past_states)
            # 2. 送入當前 Block 運算
            h_out = m(h_in)
            # 3. 將輸出加入狀態庫
            past_states.append(h_out)
            y.append(h_out)

        return self.cv2(torch.cat(y, 1))

    def forward_split(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass using split() instead of chunk() with Attention Residual aggregation."""
        y = self.cv1(x).split((self.c, self.c), 1)
        y = [y[0], y[1]]

        past_states = [y[-1]]

        for i, m in enumerate(self.m):
            h_in = self.attn_res_layers[i](past_states)
            h_out = m(h_in)
            past_states.append(h_out)
            y.append(h_out)

        return self.cv2(torch.cat(y, 1))


# ---------------------------------------------------------
# 修改: SPPF 整合 Attention Residuals
# ---------------------------------------------------------
class SPPF_AttnRes_Pyramid(nn.Module):
    """
    改進版 SPPF (方案一)：使用 SpatialAttnRes 動態聚合不同感受野的金字塔特徵
    """
    def __init__(self, c1: int, c2: int, k: int = 5, n: int = 3, shortcut: bool = False):
        super().__init__()
        c_ = c1 // 2  # hidden channels
        self.cv1 = Conv(c1, c_, 1, 1, act=False)

        # 【關鍵修改】因為使用 AttnRes 進行融合，輸出的通道數不會疊加！
        # 原本是 c_ * (n + 1)，現在直接維持 c_ 即可，大幅減少了參數量
        self.cv2 = Conv(c_, c2, 1, 1)

        self.m = nn.MaxPool2d(kernel_size=k, stride=1, padding=k // 2)
        self.n = n
        self.add = shortcut and c1 == c2

        # 實例化 SpatialAttnRes，用於聚合 n+1 個感受野分支
        self.attn_res = SpatialAttnRes(dim=c_)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = [self.cv1(x)]

        # 產生連續不同感受野的特徵: [cv1(x), pool1, pool2, pool3]
        y.extend(self.m(y[-1]) for _ in range(getattr(self, "n", 3)))

        # 【關鍵修改】使用 Attention Residuals 取代原先的 torch.cat(y, 1)
        # 動態學習這 n+1 個特徵圖的權重並進行融合
        y_fused = self.attn_res(y)

        out = self.cv2(y_fused)
        return out + x if getattr(self, "add", False) else out


# ---------------------------------------------------------
# 修改: A2C2f、A2C2f_5、A2C2f_5_RoPEMixed 整合 Attention Residuals
# ---------------------------------------------------------
class A2C2f_AttnRes(nn.Module):
    """
    A2C2f module with residual enhanced feature extraction using ABlock blocks with area-attention. Also known as R-ELAN

    This class extends the C2f module by incorporating ABlock blocks for fast attention mechanisms and feature extraction.

    Attributes:
        c1 (int): Number of input channels;
        c2 (int): Number of output channels;
        n (int, optional): Number of 2xABlock modules to stack. Defaults to 1;
        a2 (bool, optional): Whether use area-attention. Defaults to True;
        area (int, optional): Number of areas the feature map is divided. Defaults to 1;
        residual (bool, optional): Whether use the residual (with layer scale). Defaults to False;
        mlp_ratio (float, optional): MLP expansion ratio (or MLP hidden dimension ratio). Defaults to 1.2;
        e (float, optional): Expansion ratio for R-ELAN modules. Defaults to 0.5;
        g (int, optional): Number of groups for grouped convolution. Defaults to 1;
        shortcut (bool, optional): Whether to use shortcut connection. Defaults to True;

    Methods:
        forward: Performs a forward pass through the A2C2f module.

    Examples:
        >>> import torch
        >>> from ultralytics.nn.modules import A2C2f
        >>> model = A2C2f(c1=64, c2=64, n=2, a2=True, area=4, residual=True, e=0.5)
        >>> x = torch.randn(2, 64, 128, 128)
        >>> output = model(x)
        >>> print(output.shape)
    """

    def __init__(self, c1, c2, n=1, a2=True, area=1, residual=False, mlp_ratio=2.0, e=0.5, g=1, shortcut=True):
        super().__init__()
        c_ = int(c2 * e)  # hidden channels
        assert c_ % 32 == 0, "Dimension of ABlock be a multiple of 32."

        # num_heads = c_ // 64 if c_ // 64 >= 2 else c_ // 32
        num_heads = c_ // 32

        self.cv1 = Conv(c1, c_, 1, 1)
        self.cv2 = Conv((1 + n) * c_, c2, 1)  # optional act=FReLU(c2)

        init_values = 0.01  # or smaller
        self.gamma = nn.Parameter(init_values * torch.ones((c2)), requires_grad=True) if a2 and residual else None

        self.m = nn.ModuleList(
            nn.Sequential(*(ABlock(c_, num_heads, mlp_ratio, area) for _ in range(2))) if a2 else C3k(c_, c_, 2, shortcut, g) for _ in range(n)
        )

        # 針對深度方向引入 AttnRes
        self.attn_res_layers = nn.ModuleList([SpatialAttnRes(c_) for _ in range(n)])

    def forward(self, x):
        """Forward pass through R-ELAN layer with Attention Residual aggregation."""
        cv1_out = self.cv1(x)
        y = [cv1_out]

        # 記錄主幹上的歷史特徵狀態，用於計算 AttnRes
        past_states =[cv1_out]

        for i, m in enumerate(self.m):
            # 1. 取出並進行深度方向自適應加權聚合
            h_in = self.attn_res_layers[i](past_states)
            # 2. 進行 ABlock 等網絡層運算
            h_out = m(h_in)
            # 3. 推進歷史狀態
            past_states.append(h_out)
            y.append(h_out)

        # 殘差與併發分支整合
        if self.gamma is not None:
            return x + (self.gamma.view(1, -1, 1, 1) * self.cv2(torch.cat(y, 1))).to(x.dtype)

        return self.cv2(torch.cat(y, 1))


class A2C2f_5_AttnRes(nn.Module):
    """
    A2C2f module utilizing modernized ViT-5 ABlock mechanics with R-ELAN mapping and Attention Residuals.
    """
    def __init__(self, c1, c2, n=1, a2=True, area=1, residual=False, mlp_ratio=2.0, e=0.5, g=1, shortcut=True):
        super().__init__()
        c_ = int(c2 * e)  # hidden channels
        assert c_ % 32 == 0, "Dimension of ABlock be a multiple of 32."

        num_heads = c_ // 32

        self.cv1 = Conv(c1, c_, 1, 1)
        self.cv2 = Conv((1 + n) * c_, c2, 1)

        init_values = 0.01
        self.gamma = nn.Parameter(init_values * torch.ones((c2)), requires_grad=True) if a2 and residual else None

        self.m = nn.ModuleList(
            nn.Sequential(*(ABlock_5(c_, num_heads, mlp_ratio, area) for _ in range(2))) if a2 else C3k(c_, c_, 2, shortcut, g) for _ in range(n)
        )

        # 針對深度方向引入 AttnRes
        self.attn_res_layers = nn.ModuleList([SpatialAttnRes(c_) for _ in range(n)])

    def forward(self, x):
        """Forward pass through R-ELAN layer with Attention Residual aggregation."""
        cv1_out = self.cv1(x)
        y = [cv1_out]

        # 記錄主幹上的歷史特徵狀態，用於計算 AttnRes
        past_states =[cv1_out]

        for i, m in enumerate(self.m):
            # 1. 取出並進行深度方向自適應加權聚合
            h_in = self.attn_res_layers[i](past_states)
            # 2. 進行 ABlock_5 等網絡層運算
            h_out = m(h_in)
            # 3. 推進歷史狀態
            past_states.append(h_out)
            y.append(h_out)

        # 殘差與併發分支整合
        if self.gamma is not None:
            return x + (self.gamma.view(1, -1, 1, 1) * self.cv2(torch.cat(y, 1))).to(x.dtype)

        return self.cv2(torch.cat(y, 1))


class A2C2f_5_RoPEMixed_AttnRes(nn.Module):
    """
    A2C2f module utilizing modernized ViT-5 ABlock mechanics with R-ELAN mapping and Attention Residuals.
    """
    def __init__(self, c1, c2, n=1, a2=True, area=1, residual=False, mlp_ratio=2.0, e=0.5, g=1, shortcut=True):
        super().__init__()
        c_ = int(c2 * e)  # hidden channels
        assert c_ % 32 == 0, "Dimension of ABlock be a multiple of 32."

        num_heads = c_ // 32

        self.cv1 = Conv(c1, c_, 1, 1)
        self.cv2 = Conv((1 + n) * c_, c2, 1)

        init_values = 0.01
        self.gamma = nn.Parameter(init_values * torch.ones((c2)), requires_grad=True) if a2 and residual else None

        self.m = nn.ModuleList(
            nn.Sequential(*(ABlock_5_RoPEMixed(c_, num_heads, mlp_ratio, area) for _ in range(2))) if a2 else C3k(c_, c_, 2, shortcut, g) for _ in range(n)
        )

        # 針對深度方向引入 AttnRes
        self.attn_res_layers = nn.ModuleList([SpatialAttnRes(c_) for _ in range(n)])

    def forward(self, x):
        """Forward pass through R-ELAN layer with Attention Residual aggregation."""
        cv1_out = self.cv1(x)
        y = [cv1_out]

        # 記錄主幹上的歷史特徵狀態，用於計算 AttnRes
        past_states =[cv1_out]

        for i, m in enumerate(self.m):
            # 1. 取出並進行深度方向自適應加權聚合
            h_in = self.attn_res_layers[i](past_states)
            # 2. 進行 ABlock_5 等網絡層運算
            h_out = m(h_in)
            # 3. 推進歷史狀態
            past_states.append(h_out)
            y.append(h_out)

        # 殘差與併發分支整合
        if self.gamma is not None:
            return x + (self.gamma.view(1, -1, 1, 1) * self.cv2(torch.cat(y, 1))).to(x.dtype)

        return self.cv2(torch.cat(y, 1))


class D3Block(nn.Module):
    """
    D3 Block 依據圖(c)細節設計，用於 D3C2f 的瓶頸層。
    圖示展開：
    1. Conv-k1 -> DWConv-k3 (圖中標註為 DSConv k=3, g=C_)
    2. DWConv-k7 (k=7, g=C_)
    3. Conv-k1 -> DWConv-k3 (圖中標註為 DSConv k=3, g=Cout)
    """
    def __init__(self, c, shortcut=True, e=0.5):
        """
        初始化 D3Block
        Args:
            c (int): 輸入及輸出的通道數 (Cout)
            shortcut (bool): 是否使用殘差連接
            e (float): 中間通道數的縮放比例 (對應圖中 C_ = e * Cout)
        """
        super().__init__()
        c_ = int(c * e)  # 對應圖中的 C_

        # 模塊1: 對應上方紅框 "DSConv k=3, g=C_" (圖示展開為 Conv-k1 -> DWConv)
        self.cv1 = Conv(c, c_, 1, 1)
        self.dw1 = DWConv(c_, c_, 3, 1)

        # 模塊2: 對應中間紅框 "DWConv k=7, g=C_"
        self.dw2 = DWConv(c_, c_, 7, 1)

        # 模塊3: 對應下方紅框 "DSConv k=3, g=Cout" (圖示展開為 Conv-k1 -> DWConv)
        self.cv2 = Conv(c_, c, 1, 1)
        self.dw3 = DWConv(c, c, 3, 1)

        self.add = shortcut

    def forward(self, x):
        # Forward 通道流轉: c -> c_ -> c_ -> c_ -> c -> c
        y = self.dw1(self.cv1(x))
        y = self.dw2(y)
        y = self.dw3(self.cv2(y))

        return x + y if self.add else y


class D3C2f(nn.Module):
    """
    D3C2f 模塊：將標準 C2f 中的 Bottleneck 替換為 D3Block。
    結構對齊圖(c) D3C2f。
    """
    def __init__(self, c1: int, c2: int, n: int = 1, shortcut: bool = False, g: int = 1, e: float = 0.5):
        """
        Args:
            c1 (int): 輸入通道數
            c2 (int): 輸出通道數
            n (int): D3Block 的堆疊數量 (圖中對應 *N)
            shortcut (bool): D3Block 是否使用殘差連接
            g (int): Conv 分組數 (此處保留介面以相容C2f格式)
            e (float): 通道數擴張/縮小率
        """
        super().__init__()
        self.c = int(c2 * e)  # 隱藏層通道數 (Transition 之後的單支通道數)

        # 進入 transition 層，通道數轉為 2 * self.c 準備 Split
        self.cv1 = Conv(c1, 2 * self.c, 1, 1)

        # 最終 Concat 之後的融合層 Conv-k1
        self.cv2 = Conv((2 + n) * self.c, c2, 1)

        # D3Block 的堆疊
        # 依照圖示 D3Block 內部指定了 e=0.5，故傳入 e=0.5
        self.m = nn.ModuleList(D3Block(self.c, shortcut=shortcut, e=0.5) for _ in range(n))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 通過 transition 並 split (對齊圖中 Split)
        y = list(self.cv1(x).chunk(2, 1))

        # 通過 N 個 D3 Block
        y.extend(m(y[-1]) for m in self.m)

        # 對齊圖中 Concat 後接 Conv-k1
        return self.cv2(torch.cat(y, 1))

    def forward_split(self, x: torch.Tensor) -> torch.Tensor:
        """使用 split 代替 chunk 的前向傳播 (相容導出用)"""
        y = self.cv1(x).split((self.c, self.c), 1)
        y = [y[0], y[1]]
        y.extend(m(y[-1]) for m in self.m)
        return self.cv2(torch.cat(y, 1))


class RepDown(nn.Module):
    """
    RepDown 模塊，對齊圖(c) RepDown 結構。
    可重參數化(Re-parameterization)的下採樣模塊。
    """
    def __init__(self, c1, c2):
        """
        Args:
            c1 (int): 輸入通道 H1xW1xCin
            c2 (int): 輸出通道 H2xW2xCout
        """
        super().__init__()
        # 首先經過 Conv-k1，通道由 Cin 轉為 Cout
        self.cv1 = Conv(c1, c2, k=1, s=1)

        # 並行的 DWConv 結構 (為了能重參數化，分支不帶獨立激活函數，設定 act=False)
        # s=2 代表下採樣 (stride=2)。
        # DWConv 在您的基礎代碼中 g=math.gcd(c2, c2) 即 g=c2，自動對齊圖中的 g=Cout
        self.dw1 = DWConv(c2, c2, k=3, s=2, act=False)  # autopad 會自動設定 p=1
        self.dw2 = DWConv(c2, c2, k=7, s=2, act=False)  # autopad 會自動設定 p=3

        # 融合相加後的統一激活函數
        self.act = nn.SiLU()

    def forward(self, x):
        # 1. 1x1 Conv 轉換通道
        x = self.cv1(x)
        # 2. 兩條並行下採樣路徑 DWConv
        out1 = self.dw1(x)
        out2 = self.dw2(x)
        # 3. 相加後激活 (對應圖中 ⊕ 後出箭頭)
        return self.act(out1 + out2)
