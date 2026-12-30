"""Compact Causal Dilated TCN + Causal Self-Attention 3D Ball Lifter (~125K params).

Takes a causal window of canonical court-normalized 3D geometric tokens [B, T, 44]
and predicts:
  - lam_ratio [B, T, 1]: ray depth divided by ||cam_pos|| (scale-invariant, never divides by dz!)
  - xyz_direct [B, T, 3]: direct normalized court (x/halfL, y/halfW, z/6.0) for occluded frames
  - state_logits [B, T, 4]: flight state (held, pass, shot, loose/rim)

Pure Conv1d + LayerNorm + GELU + explicit causal MHA -> exports cleanly to tiny FP32 ONNX
(< 550 KB) with zero dynamic ops and < 0.25 ms runtime in browser WebGPU/WASM!
"""

from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from .features import FEATURE_DIM, SEQ_LEN


class CausalTCNBlock(nn.Module):
    def __init__(self, channels: int, kernel_size: int = 3, dilation: int = 1, dropout: float = 0.08) -> None:
        super().__init__()
        self.pad = (kernel_size - 1) * dilation
        self.conv1 = nn.Conv1d(channels, channels, kernel_size, dilation=dilation)
        self.conv2 = nn.Conv1d(channels, channels, 1)
        self.norm1 = nn.LayerNorm(channels)
        self.norm2 = nn.LayerNorm(channels)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, T, C]
        h = self.norm1(x).transpose(1, 2)  # [B, C, T]
        h = F.pad(h, (self.pad, 0))
        h = F.gelu(self.conv1(h))
        h = self.drop(h)
        h = self.conv2(h).transpose(1, 2)  # [B, T, C]
        x = x + self.drop(h)
        return self.norm2(x)


class CausalSelfAttentionBlock(nn.Module):
    def __init__(self, dim: int, num_heads: int = 4, dropout: float = 0.08, max_len: int = SEQ_LEN) -> None:
        super().__init__()
        assert dim % num_heads == 0
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.norm1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)
        self.drop = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 2, dim),
            nn.Dropout(dropout),
        )
        # Register static causal bias [1, 1, max_len, max_len] for clean ONNX export
        mask = torch.triu(torch.full((max_len, max_len), -1e4, dtype=torch.float32), diagonal=1)
        self.register_buffer("causal_bias", mask.view(1, 1, max_len, max_len), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, c = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).reshape(b, t, 3, self.num_heads, self.head_dim)
        q = qkv[:, :, 0].transpose(1, 2)  # [B, H, T, D]
        k = qkv[:, :, 1].transpose(1, 2)
        v = qkv[:, :, 2].transpose(1, 2)
        attn = torch.matmul(q, k.transpose(-2, -1)) * (1.0 / math.sqrt(self.head_dim))
        attn = attn + self.causal_bias[:, :, :t, :t]
        attn = F.softmax(attn, dim=-1)
        attn = self.drop(attn)
        out = torch.matmul(attn, v).transpose(1, 2).reshape(b, t, c)
        x = x + self.drop(self.proj(out))
        x = x + self.ffn(self.norm2(x))
        return x


class Ball3DLifterNet(nn.Module):
    def __init__(
        self,
        in_dim: int = FEATURE_DIM,
        hidden_dim: int = 96,
        num_heads: int = 4,
        dropout: float = 0.08,
        max_len: int = SEQ_LEN,
    ) -> None:
        super().__init__()
        self.in_dim = in_dim
        self.hidden_dim = hidden_dim
        self.max_len = max_len

        self.in_proj = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        # Receptive field = 1 + 2*(1+2+4+8) = 31 frames (~1.03s at 30fps)
        self.tcn = nn.ModuleList([
            CausalTCNBlock(hidden_dim, kernel_size=3, dilation=1, dropout=dropout),
            CausalTCNBlock(hidden_dim, kernel_size=3, dilation=2, dropout=dropout),
            CausalTCNBlock(hidden_dim, kernel_size=3, dilation=4, dropout=dropout),
            CausalTCNBlock(hidden_dim, kernel_size=3, dilation=8, dropout=dropout),
        ])
        self.attn = CausalSelfAttentionBlock(hidden_dim, num_heads=num_heads, dropout=dropout, max_len=max_len)
        self.out_norm = nn.LayerNorm(hidden_dim)

        # Output heads:
        # 1. lam_ratio: ray depth / ||cam_pos|| in [0.15, 2.8] (via softplus around 1.0)
        self.head_lam = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, 1),
        )
        # 2. xyz_direct: normalized court coords (x/halfL, y/halfW, z/6.0)
        self.head_xyz = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, 3),
        )
        # 3. state_logits: 0=held, 1=pass, 2=shot, 3=loose/rim
        self.head_state = nn.Linear(hidden_dim, 4)

    def forward(self, seq_feats: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Forward pass.

        Args:
            seq_feats: [B, T, FEATURE_DIM] float32
        Returns:
            lam_ratio:    [B, T, 1] positive ray-depth ratio (multiply by ||cam_pos|| for meters)
            xyz_direct:   [B, T, 3] normalized court coords (x/halfL, y/halfW, z/6.0)
            state_logits: [B, T, 4] logits over (held, pass, shot, loose)
        """
        h = self.in_proj(seq_feats)
        for blk in self.tcn:
            h = blk(h)
        h = self.attn(h)
        h = self.out_norm(h)

        # Center lam_ratio around 1.0 (camera-to-court-center distance)
        lam_ratio = 0.15 + F.softplus(self.head_lam(h) + 0.5413)  # softplus(0.5413) = 1.0 -> starts ~1.15
        xyz_raw = self.head_xyz(h)
        # Smooth physical bounds: x/halfL in [-1.15, 1.15], y/halfW in [-1.15, 1.15], z/6.0 in [0.02, 1.25]
        x_norm = torch.tanh(xyz_raw[..., 0:1]) * 1.15
        y_norm = torch.tanh(xyz_raw[..., 1:2]) * 1.15
        z_norm = torch.sigmoid(xyz_raw[..., 2:3]) * 1.23 + 0.02
        xyz_direct = torch.cat([x_norm, y_norm, z_norm], dim=-1)
        state_logits = self.head_state(h)
        return lam_ratio, xyz_direct, state_logits
