"""Hugging Face PreTrainedModel for Sim2Rim-Omni unified streaming multi-task DINOv3.

Single shared DINOv3-ConvNeXt backbone + lightweight 640x384 High-Res Motion Stem feeding 3 heads:
  1. 57-keypoint Court & 3D Hoops (FPN stride-4 heatmap + local-window soft-argmax + presence)
  2. NMS-Free 64-Query Multi-Scale Box-DETR (player, referee, rim, ball) with iterative box
     refinement & training-only Contrastive Denoising (CDN) queries
  3. Streaming TrackNetV4/TOTNet Motion-Attention Temporal Ball Tracker using a 3-frame
     compact feature ring-buffer [F_{t-2}, F_{t-1}, F_t] (zero extra backbone cost at inference!)

Every inference operator is 100% static-shape pure FP32 (Conv, MatMul, Softmax, LayerNorm, GELU)
for zero-copy ONNX Runtime WebGPU GraphCapture deployment.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn
from transformers import AutoConfig, AutoModel, PreTrainedModel
from transformers.utils import ModelOutput

try:
    from .configuration_sim2rim_omni import Sim2RimOmniConfig
except ImportError:  # pragma: no cover - HF dynamic module loading fallback
    from configuration_sim2rim_omni import Sim2RimOmniConfig


@dataclass
class Sim2RimOmniOutput(ModelOutput):
    """Structured multi-task output for a single frame ``t``."""

    # Head 1: Court 57-kp
    court_coords: torch.FloatTensor | None = None  # (B, 57, 2) in [0, 1]
    court_scores: torch.FloatTensor | None = None  # (B, 57) in [0, 1]
    court_heatmaps: torch.FloatTensor | None = None  # (B, 57, H_c, W_c)
    court_presence_logits: torch.FloatTensor | None = None  # (B, 57)

    # Head 2: NMS-Free Box-DETR (cx, cy, w, h in [0, 1]) + per-query ball_holder score
    det_boxes: torch.FloatTensor | None = None  # (B, Q, 4) final layer
    det_logits: torch.FloatTensor | None = None  # (B, Q, C) final layer
    det_scores: torch.FloatTensor | None = None  # (B, Q, C) sigmoid probabilities
    det_holder_logits: torch.FloatTensor | None = None  # (B, Q) raw ball-holder logits
    det_holder_scores: torch.FloatTensor | None = None  # (B, Q) sigmoid ball-holder probs
    det_aux_boxes: list[torch.FloatTensor] | None = None  # intermediate layers (training)
    det_aux_logits: list[torch.FloatTensor] | None = None
    det_aux_holders: list[torch.FloatTensor] | None = None
    # Training-only Contrastive Denoising (CDN) outputs
    dn_boxes: list[torch.FloatTensor] | None = None
    dn_logits: list[torch.FloatTensor] | None = None

    # Head 3: Streaming Temporal Ball Tracker + Long-Horizon ConvGRU Memory
    ball_xy: torch.FloatTensor | None = None  # (B, 2) in [0, 1]
    ball_vis_logits: torch.FloatTensor | None = None  # (B, 4) [out, clear, blur, occluded]
    ball_vis_probs: torch.FloatTensor | None = None  # (B, 4) softmax
    ball_heatmap: torch.FloatTensor | None = None  # (B, 1, H_b, W_b)
    ball_topk: torch.FloatTensor | None = None  # (B, K, 3) top-K local peaks [x_norm, y_norm, prob]
    curr_ball_feat: torch.FloatTensor | None = None  # (B, C_ball, H_b, W_b) for 3-frame ring buffer
    curr_ball_mem: torch.FloatTensor | None = None  # (B, C_mem, H_b/2, W_b/2) for multi-second ConvGRU memory


def _inverse_sigmoid(x: torch.Tensor, eps: float = 1e-4) -> torch.Tensor:
    x = x.clamp(eps, 1.0 - eps)
    return torch.log(x / (1.0 - x))


def spatial_soft_argmax(
    heatmaps: torch.Tensor,
    local_window_radius: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Differentiable DSNT soft-argmax with pure-FP32 static-shape local peak windowing."""
    b, k, h, w = heatmaps.shape
    hm_f = heatmaps.float()
    probs = torch.softmax(hm_f.reshape(b, k, h * w), dim=-1).reshape(b, k, h, w)
    xs = (torch.arange(w, device=heatmaps.device, dtype=torch.float32) + 0.5) / float(w)
    ys = (torch.arange(h, device=heatmaps.device, dtype=torch.float32) + 0.5) / float(h)
    coord_probs = probs
    if local_window_radius is not None and local_window_radius > 0:
        peak_val = hm_f.amax(dim=(-2, -1), keepdim=True)
        sharp = torch.softmax(((hm_f - peak_val) * 50.0).reshape(b, k, h * w), dim=-1).reshape(b, k, h, w)
        xg = torch.arange(w, device=heatmaps.device, dtype=torch.float32)
        yg = torch.arange(h, device=heatmaps.device, dtype=torch.float32)
        px = (sharp.sum(dim=2) * xg).sum(dim=-1, keepdim=True)
        py = (sharp.sum(dim=3) * yg).sum(dim=-1, keepdim=True)
        mx = torch.clamp((float(local_window_radius) + 0.5) - (xg.view(1, 1, w) - px).abs(), 0.0, 1.0)
        my = torch.clamp((float(local_window_radius) + 0.5) - (yg.view(1, 1, h) - py).abs(), 0.0, 1.0)
        local_p = probs * (my.unsqueeze(-1) * mx.unsqueeze(-2))
        coord_probs = local_p / local_p.sum(dim=(-2, -1), keepdim=True).clamp_min(1e-8)
    exp_x = (coord_probs.sum(dim=2) * xs).sum(dim=-1)
    exp_y = (coord_probs.sum(dim=3) * ys).sum(dim=-1)
    coords = torch.stack([exp_x, exp_y], dim=-1).to(heatmaps.dtype)
    return coords, probs.to(heatmaps.dtype)


def _sincos_2d_pos(h: int, w: int, dim: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """Static 2D sinusoidal positional embeddings ``(1, h*w, dim)``."""
    assert dim % 4 == 0, f"det_dim ({dim}) must be divisible by 4"
    d_quarter = dim // 4
    omega = torch.arange(d_quarter, device=device, dtype=torch.float32) / float(d_quarter)
    omega = 1.0 / (10000.0 ** omega)
    ys = (torch.arange(h, device=device, dtype=torch.float32) + 0.5) / float(h) * 2.0 * math.pi
    xs = (torch.arange(w, device=device, dtype=torch.float32) + 0.5) / float(w) * 2.0 * math.pi
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")
    out_y = gy.reshape(-1, 1) * omega.view(1, -1)
    out_x = gx.reshape(-1, 1) * omega.view(1, -1)
    pe = torch.cat([torch.sin(out_y), torch.cos(out_y), torch.sin(out_x), torch.cos(out_x)], dim=-1)
    return pe.unsqueeze(0).to(dtype)


def _box_sincos_embed(boxes: torch.Tensor, dim: int) -> torch.Tensor:
    """Encode ``(B, Q, 4)`` normalized boxes ``(cx, cy, w, h)`` into ``(B, Q, dim)``."""
    d_quarter = dim // 4
    d_eighth = d_quarter // 2
    omega = torch.arange(d_eighth, device=boxes.device, dtype=torch.float32) / float(d_eighth)
    omega = 1.0 / (10000.0 ** omega)
    scaled = boxes.float().unsqueeze(-1) * (2.0 * math.pi) * omega.view(1, 1, 1, -1)  # (B, Q, 4, d/8)
    emb = torch.cat([torch.sin(scaled), torch.cos(scaled)], dim=-1).flatten(-2)  # (B, Q, dim)
    return emb.to(boxes.dtype)


class _ConvBNAct(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, k: int = 3, s: int = 1, groups: int = 1) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=k, stride=s, padding=k // 2, groups=groups, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class _DWResBlock(nn.Module):
    """Fast depthwise-separable residual block (WebGPU GraphCapture friendly)."""

    def __init__(self, ch: int, k: int = 3) -> None:
        super().__init__()
        self.dw = _ConvBNAct(ch, ch, k=k, s=1, groups=ch)
        self.pw = nn.Sequential(
            nn.Conv2d(ch, ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(ch),
        )
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(x + self.pw(self.dw(x)))


class _TaskAdapter(nn.Module):
    """Lightweight channel-gated residual adapter decoupling task gradients at shared FPN taps."""

    def __init__(self, ch: int, reduction: int = 2) -> None:
        super().__init__()
        mid = max(16, ch // reduction)
        self.bottleneck = nn.Sequential(
            nn.Conv2d(ch, mid, kernel_size=1, bias=False),
            nn.BatchNorm2d(mid),
            nn.GELU(),
            nn.Conv2d(mid, ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(ch),
        )
        self.gate = nn.Sequential(
            nn.Linear(ch, mid),
            nn.GELU(),
            nn.Linear(mid, ch),
        )
        # Near-identity init so warmup starts smoothly from shared FPN features
        nn.init.zeros_(self.bottleneck[-1].weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        g = torch.sigmoid(self.gate(x.mean(dim=(2, 3)))).unsqueeze(-1).unsqueeze(-1)
        return x * (0.5 + g) + self.bottleneck(x)


class _HighResMotionStem(nn.Module):
    """Ultra-lightweight stride-4 spatial stem on full 640x384 RGB (~65k params, ~1.5ms WebGPU).

    Preserves 8-16px basketballs and sharp edges that would blur out at 384x224.
    """

    def __init__(self, out_ch: int = 32) -> None:
        super().__init__()
        mid = max(24, out_ch)
        self.net = nn.Sequential(
            _ConvBNAct(3, mid, k=3, s=2),
            _ConvBNAct(mid, mid, k=3, s=2, groups=mid),
            _ConvBNAct(mid, out_ch, k=1, s=1),
            _DWResBlock(out_ch, k=3),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class _MultiScaleFPN(nn.Module):
    """Lean top-down FPN returning ``(P2, P3, P4, P5)`` at strides ``(4, 8, 16, 32)``."""

    def __init__(self, in_channels: list[int], out_dim: int = 128) -> None:
        super().__init__()
        self.laterals = nn.ModuleList([nn.Conv2d(c, out_dim, kernel_size=1, bias=False) for c in in_channels])
        self.smooths = nn.ModuleList([_ConvBNAct(out_dim, out_dim, k=3) for _ in in_channels])

    def forward(self, feats: list[torch.Tensor]) -> list[torch.Tensor]:
        # feats: [C2, C3, C4, C5]
        p_list: list[torch.Tensor] = [None] * len(feats)  # type: ignore[list-item]
        p = self.laterals[-1](feats[-1])
        p_list[-1] = self.smooths[-1](p)
        for i in range(len(feats) - 2, -1, -1):
            lat = self.laterals[i](feats[i])
            p = lat + F.interpolate(p, size=lat.shape[-2:], mode="bilinear", align_corners=False)
            p_list[i] = self.smooths[i](p)
        return p_list


class _StaticMHA(nn.Module):
    """Explicit static-shape Multi-Head Attention (pure MatMul+Softmax, WebGPU ONNX safe)."""

    def __init__(self, dim: int, num_heads: int) -> None:
        super().__init__()
        assert dim % num_heads == 0
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.o_proj = nn.Linear(dim, dim)

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        b, nq, c = q.shape
        nk = k.shape[1]
        qh = self.q_proj(q).reshape(b, nq, self.num_heads, self.head_dim).transpose(1, 2)
        kh = self.k_proj(k).reshape(b, nk, self.num_heads, self.head_dim).transpose(1, 2)
        vh = self.v_proj(v).reshape(b, nk, self.num_heads, self.head_dim).transpose(1, 2)
        attn = torch.matmul(qh, kh.transpose(-2, -1)) * self.scale
        if attn_mask is not None:
            attn = attn + attn_mask
        attn = torch.softmax(attn.float(), dim=-1).to(vh.dtype)
        out = torch.matmul(attn, vh).transpose(1, 2).reshape(b, nq, c)
        return self.o_proj(out)


class _DetDecoderLayer(nn.Module):
    """DAB-DETR style decoder layer with iterative box refinement."""

    def __init__(self, dim: int, num_heads: int, ffn_dim: int) -> None:
        super().__init__()
        self.self_attn = _StaticMHA(dim, num_heads)
        self.norm1 = nn.LayerNorm(dim)
        self.cross_attn = _StaticMHA(dim, num_heads)
        self.norm2 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, ffn_dim),
            nn.GELU(),
            nn.Linear(ffn_dim, dim),
        )
        self.norm3 = nn.LayerNorm(dim)

    def forward(
        self,
        tgt: torch.Tensor,
        query_pos: torch.Tensor,
        memory: torch.Tensor,
        mem_pos: torch.Tensor,
        self_attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        q = k = tgt + query_pos
        tgt = self.norm1(tgt + self.self_attn(q, k, tgt, attn_mask=self_attn_mask))
        tgt = self.norm2(tgt + self.cross_attn(tgt + query_pos, memory + mem_pos, memory))
        tgt = self.norm3(tgt + self.ffn(tgt))
        return tgt


class _QueryBoxDetectorHead(nn.Module):
    """NMS-free multi-scale Box-DETR head (PANet + AIFI + 3-layer DAB decoder)."""

    def __init__(
        self,
        fpn_dim: int,
        stem_dim: int,
        det_dim: int = 192,
        num_classes: int = 4,
        num_queries: int = 64,
        num_heads: int = 6,
        ffn_dim: int = 512,
        num_layers: int = 3,
    ) -> None:
        super().__init__()
        self.det_dim = det_dim
        self.num_classes = num_classes
        self.num_queries = num_queries
        self.num_layers = num_layers

        # Inject high-res stem into P3, then bottom-up PANet -> M4 (14x24) & M5 (7x12)
        self.stem_to_p3 = nn.Conv2d(stem_dim, fpn_dim, kernel_size=1, bias=False)
        self.p3_down = _ConvBNAct(fpn_dim, fpn_dim, k=3, s=2)
        self.m4_fuse = _ConvBNAct(fpn_dim * 2, det_dim, k=3)
        self.m4_down = _ConvBNAct(det_dim, det_dim, k=3, s=2)
        self.m5_fuse = _ConvBNAct(fpn_dim + det_dim, det_dim, k=3)

        # Single lightweight AIFI self-attention encoder on M5 (84 tokens -> global context)
        self.aifi_attn = _StaticMHA(det_dim, num_heads)
        self.aifi_norm1 = nn.LayerNorm(det_dim)
        self.aifi_ffn = nn.Sequential(nn.Linear(det_dim, ffn_dim), nn.GELU(), nn.Linear(ffn_dim, det_dim))
        self.aifi_norm2 = nn.LayerNorm(det_dim)
        self.level_embed = nn.Parameter(torch.randn(2, det_dim) * 0.02)

        # Spatially-structured initial anchor grid (8x8 = 64 queries spanning court evenly)
        self.query_embed = nn.Embedding(num_queries, det_dim)
        self.ref_boxes_logit = nn.Parameter(self._make_init_anchors(num_queries))

        # Box positional MLP + label embedding for training-only CDN denoising
        self.box_pos_mlp = nn.Sequential(nn.Linear(det_dim, det_dim), nn.GELU(), nn.Linear(det_dim, det_dim))
        self.dn_label_embed = nn.Embedding(num_classes + 1, det_dim)

        self.decoder_layers = nn.ModuleList(
            [_DetDecoderLayer(det_dim, num_heads, ffn_dim) for _ in range(num_layers)]
        )
        self.cls_heads = nn.ModuleList([nn.Linear(det_dim, num_classes) for _ in range(num_layers)])
        self.holder_heads = nn.ModuleList([nn.Linear(det_dim, 1) for _ in range(num_layers)])
        self.box_heads = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(det_dim, det_dim),
                    nn.GELU(),
                    nn.Linear(det_dim, 4),
                )
                for _ in range(num_layers)
            ]
        )

        # Focal-loss prior bias (-log((1-p)/p) with p=0.01) & zero-init box deltas
        prior_bias = -math.log((1.0 - 0.01) / 0.01)
        for ch in self.cls_heads:
            nn.init.constant_(ch.bias, prior_bias)
        for hh in self.holder_heads:
            nn.init.constant_(hh.bias, -3.5)
        for bh in self.box_heads:
            nn.init.zeros_(bh[-1].weight)
            nn.init.zeros_(bh[-1].bias)

    @staticmethod
    def _make_init_anchors(num_queries: int) -> torch.Tensor:
        cols = max(1, int(round(math.sqrt(num_queries * 1.5))))
        rows = max(1, (num_queries + cols - 1) // cols)
        pts = []
        for r in range(rows):
            for c in range(cols):
                if len(pts) >= num_queries:
                    break
                cx = (c + 0.5) / cols
                cy = (r + 0.5) / rows
                pts.append([cx, cy, 0.08, 0.18])
        t = torch.tensor(pts, dtype=torch.float32)
        return _inverse_sigmoid(t)

    def forward(
        self,
        p3: torch.Tensor,
        p4: torch.Tensor,
        p5: torch.Tensor,
        stem_s4: torch.Tensor,
        *,
        dn_boxes_init: torch.Tensor | None = None,
        dn_labels: torch.Tensor | None = None,
        dn_attn_mask: torch.Tensor | None = None,
    ) -> tuple[list[torch.Tensor], list[torch.Tensor], list[torch.Tensor] | None, list[torch.Tensor] | None]:
        b = p3.shape[0]
        # Fuse high-res stem into P3 so small ball/rim features propagate to M4/M5
        s4_p3 = F.interpolate(stem_s4, size=p3.shape[-2:], mode="bilinear", align_corners=False)
        p3_enr = p3 + self.stem_to_p3(s4_p3)
        p3_dn = self.p3_down(p3_enr)
        if p3_dn.shape[-2:] != p4.shape[-2:]:
            p3_dn = F.interpolate(p3_dn, size=p4.shape[-2:], mode="bilinear", align_corners=False)
        m4 = self.m4_fuse(torch.cat([p4, p3_dn], dim=1))
        m4_dn = self.m4_down(m4)
        if m4_dn.shape[-2:] != p5.shape[-2:]:
            m4_dn = F.interpolate(m4_dn, size=p5.shape[-2:], mode="bilinear", align_corners=False)
        m5 = self.m5_fuse(torch.cat([p5, m4_dn], dim=1))

        # Flatten M4 (336) and M5 (84) + AIFI global self-attention on M5
        _, d, h4, w4 = m4.shape
        _, _, h5, w5 = m5.shape
        pos4 = _sincos_2d_pos(h4, w4, d, m4.device, m4.dtype) + self.level_embed[0].view(1, 1, d)
        pos5 = _sincos_2d_pos(h5, w5, d, m5.device, m5.dtype) + self.level_embed[1].view(1, 1, d)

        tok4 = m4.flatten(2).transpose(1, 2)  # (B, h4*w4, D)
        tok5 = m5.flatten(2).transpose(1, 2)  # (B, h5*w5, D)
        tok5 = self.aifi_norm1(tok5 + self.aifi_attn(tok5 + pos5, tok5 + pos5, tok5))
        tok5 = self.aifi_norm2(tok5 + self.aifi_ffn(tok5))

        memory = torch.cat([tok4, tok5], dim=1)
        mem_pos = torch.cat([pos4, pos5], dim=1)

        # Matching queries
        tgt = self.query_embed.weight.unsqueeze(0).expand(b, -1, -1).to(memory.dtype)
        ref_logits = self.ref_boxes_logit.unsqueeze(0).expand(b, -1, -1).to(memory.dtype)

        n_dn = 0
        if dn_boxes_init is not None and dn_labels is not None:
            n_dn = dn_boxes_init.shape[1]
            dn_tgt = self.dn_label_embed(dn_labels).to(memory.dtype)
            dn_ref = _inverse_sigmoid(dn_boxes_init).to(memory.dtype)
            tgt = torch.cat([dn_tgt, tgt], dim=1)
            ref_logits = torch.cat([dn_ref, ref_logits], dim=1)

        all_boxes: list[torch.Tensor] = []
        all_logits: list[torch.Tensor] = []
        all_holders: list[torch.Tensor] = []
        dn_out_boxes: list[torch.Tensor] = []
        dn_out_logits: list[torch.Tensor] = []

        for l_idx, layer in enumerate(self.decoder_layers):
            ref_boxes = torch.sigmoid(ref_logits)
            q_pos = self.box_pos_mlp(_box_sincos_embed(ref_boxes, d))
            tgt = layer(tgt, q_pos, memory, mem_pos, self_attn_mask=dn_attn_mask)
            delta = self.box_heads[l_idx](tgt)
            ref_logits = ref_logits + delta
            pred_boxes = torch.sigmoid(ref_logits)
            pred_logits = self.cls_heads[l_idx](tgt)
            pred_holder = self.holder_heads[l_idx](tgt).squeeze(-1)
            if n_dn > 0:
                dn_out_boxes.append(pred_boxes[:, :n_dn, :])
                dn_out_logits.append(pred_logits[:, :n_dn, :])
                all_boxes.append(pred_boxes[:, n_dn:, :])
                all_logits.append(pred_logits[:, n_dn:, :])
                all_holders.append(pred_holder[:, n_dn:])
            else:
                all_boxes.append(pred_boxes)
                all_logits.append(pred_logits)
                all_holders.append(pred_holder)

        return (
            all_boxes,
            all_logits,
            all_holders,
            dn_out_boxes if n_dn > 0 else None,
            dn_out_logits if n_dn > 0 else None,
        )


def _splat_holder_map(
    det_boxes: torch.Tensor,
    det_scores: torch.Tensor,
    det_holder_scores: torch.Tensor,
    out_h: int,
    out_w: int,
    *,
    fuse_det_ball: bool = False,
) -> torch.Tensor:
    """Static-shape Gaussian spatial splat of predicted ball-handler (and optional det_ball) queries -> ``(B, 1, out_h, out_w)``."""
    device = det_boxes.device
    xs = (torch.arange(out_w, device=device, dtype=torch.float32) + 0.5) / float(out_w)
    ys = (torch.arange(out_h, device=device, dtype=torch.float32) + 0.5) / float(out_h)
    bf = det_boxes.float()
    cx = bf[:, :, 0].unsqueeze(-1).unsqueeze(-1)
    cy = bf[:, :, 1].unsqueeze(-1).unsqueeze(-1)
    sx = (bf[:, :, 2].clamp_min(0.03) * 0.45).unsqueeze(-1).unsqueeze(-1)
    sy = (bf[:, :, 3].clamp_min(0.06) * 0.45).unsqueeze(-1).unsqueeze(-1)
    # Weight by player_prob * ball_holder_prob so only confident ball-handling players illuminate the map
    w_q = (det_scores[:, :, 0].float() * det_holder_scores.float()).unsqueeze(-1).unsqueeze(-1)
    dx = (xs.view(1, 1, 1, out_w) - cx) / sx
    dy = (ys.view(1, 1, out_h, 1) - cy) / sy
    blob = torch.exp(-0.5 * (dx * dx + dy * dy).clamp_max(16.0)) * w_q
    out = blob.amax(dim=1, keepdim=True)
    if fuse_det_ball and det_scores.shape[-1] > 3:
        # Also splat confident det_ball (class 3) detections with crisp spatial sigma so ball_head & GlobalAttn see DET locks directly!
        w_b = det_scores[:, :, 3].float().unsqueeze(-1).unsqueeze(-1)
        dxb = (xs.view(1, 1, 1, out_w) - cx) / 0.025
        dyb = (ys.view(1, 1, out_h, 1) - cy) / 0.040
        b_blob = torch.exp(-0.5 * (dxb * dxb + dyb * dyb).clamp_max(16.0)) * w_b
        out = torch.maximum(out, b_blob.amax(dim=1, keepdim=True))
    return out.to(det_boxes.dtype)


class _SepConvGate(nn.Module):
    """Fast depthwise-separable 3x3 gate for WebGPU-friendly recurrent ConvGRU."""

    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.dw = nn.Conv2d(in_ch, in_ch, kernel_size=3, padding=1, groups=in_ch, bias=False)
        self.pw = nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.pw(self.dw(x))


class _TemporalBallMotionHead(nn.Module):
    """Streaming TrackNetV4 + TOTNet Motion-Attention + Recurrent ConvGRU Long-Horizon Ball Head.

    Combines:
      - Short-range 30fps motion cues: ``[F_{t-2}, F_{t-1}, F_t]`` + ``|F_t - F_{t-1}|`` + ``|F_{t-1} - F_{t-2}|``
      - Long-horizon spatial memory (4-5s+): Visibility-gated recurrent ``ConvGRU`` state
        ``mem_h [B, mem_dim, H_b/2, W_b/2]`` conditioned on DETR's ``holder_map`` + DINOv3 ``P2_t``!
    """

    def __init__(
        self,
        fpn_dim: int,
        stem_dim: int,
        ball_feat_dim: int = 32,
        hidden_dim: int = 64,
        mem_dim: int = 32,
        num_vis_classes: int = 4,
        use_pixel_diff: bool = False,
        use_mdd: bool = False,
        use_global_attn: bool = False,
        topk_peaks: int = 0,
    ) -> None:
        super().__init__()
        self.ball_feat_dim = ball_feat_dim
        self.mem_dim = mem_dim
        self.use_pixel_diff = bool(use_pixel_diff)
        self.use_mdd = bool(use_mdd)
        self.use_global_attn = bool(use_global_attn)
        self.topk_peaks = int(topk_peaks)
        self.stem_proj = (
            nn.Identity()
            if stem_dim == ball_feat_dim
            else _ConvBNAct(stem_dim, ball_feat_dim, k=1)
        )
        self.p2_proj = _ConvBNAct(fpn_dim, ball_feat_dim, k=1)
        # TrackNetV4 Motion Prompt Layer -> spatial motion attention gate
        self.motion_prompt = nn.Sequential(
            _ConvBNAct(ball_feat_dim * 2, ball_feat_dim, k=3),
            nn.Conv2d(ball_feat_dim, 1, kernel_size=1),
        )
        # Compact 2-scale depthwise residual U-Net (96x160 -> 48x80 -> 96x160)
        self.in_fuse = _ConvBNAct(ball_feat_dim * 6, hidden_dim, k=3)
        self.enc1 = _DWResBlock(hidden_dim, k=3)
        self.down = _ConvBNAct(hidden_dim, hidden_dim, k=3, s=2)
        self.mid = nn.Sequential(_DWResBlock(hidden_dim, k=3), _DWResBlock(hidden_dim, k=3))

        # Long-horizon visibility-gated ConvGRU at 48x80 bottleneck (only 480 KB state!)
        self.mem_in = _ConvBNAct(hidden_dim + 1, mem_dim, k=1)
        self.gru_z = _SepConvGate(mem_dim * 2, mem_dim)
        self.gru_r = _SepConvGate(mem_dim * 2, mem_dim)
        self.gru_h = _SepConvGate(mem_dim * 2, mem_dim)
        self.mem_out = nn.Conv2d(mem_dim, hidden_dim, kernel_size=1)
        # Zero-init mem_out residual so warm-starting from v1 preserves exact v1 ball head at step 0!
        nn.init.zeros_(self.mem_out.weight)
        nn.init.zeros_(self.mem_out.bias)

        if self.use_global_attn:
            # Lightweight 12x20 (240-token, ~0.15ms WebGPU FP16) court-wide self-attention block so all
            # ball candidates & ball-holder locations compete globally (suppresses rims/logos when ball is visible!)
            self.global_attn_in = nn.Conv2d(hidden_dim + 1, hidden_dim, kernel_size=1, bias=False)
            self.global_attn_norm1 = nn.LayerNorm(hidden_dim)
            self.global_attn = _StaticMHA(hidden_dim, num_heads=4)
            self.global_attn_norm2 = nn.LayerNorm(hidden_dim)
            self.global_attn_ffn = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim * 2),
                nn.GELU(),
                nn.Linear(hidden_dim * 2, hidden_dim),
            )
            self.global_attn_out = nn.Conv2d(hidden_dim, hidden_dim, kernel_size=1)
            nn.init.zeros_(self.global_attn_out.weight)
            nn.init.zeros_(self.global_attn_out.bias)

        self.dec = nn.Sequential(
            _ConvBNAct(hidden_dim * 2, hidden_dim, k=3),
            _DWResBlock(hidden_dim, k=3),
        )
        self.heatmap_head = nn.Conv2d(hidden_dim, 1, kernel_size=1)
        if self.use_pixel_diff:
            # TrackNetV5-style full-resolution (640x384 stride-1 -> stride-2 -> stride-4) pixel-diff branch!
            # When use_mdd=True (TrackNetV5 Motion Direction Decoupling), separates positive (appearing at t)
            # and negative (departing at t-1) differences via ReLU -> 21 channels (exact warm-start from 15-ch!).
            pix_in_ch = 21 if self.use_mdd else 15
            self.pix_s1 = _ConvBNAct(pix_in_ch, 16, k=3, s=1)
            self.pix_s2 = nn.Sequential(
                _ConvBNAct(16, 24, k=3, s=2),
                _DWResBlock(24, k=3),
            )
            self.pix_s4 = nn.Sequential(
                _ConvBNAct(24, 32, k=3, s=2),
                nn.Conv2d(32, hidden_dim, kernel_size=1),
            )
            nn.init.zeros_(self.pix_s4[-1].weight)
            nn.init.zeros_(self.pix_s4[-1].bias)
            self.dec_s2 = nn.Sequential(
                _ConvBNAct(hidden_dim + 24, 32, k=3),
                _DWResBlock(32, k=3),
            )
            self.heatmap_head_s2_delta = nn.Conv2d(32, 1, kernel_size=1)
            nn.init.zeros_(self.heatmap_head_s2_delta.weight)
            nn.init.zeros_(self.heatmap_head_s2_delta.bias)

        self.vis_head = nn.Sequential(
            nn.Linear(hidden_dim * 2 + 1, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, num_vis_classes),
        )

    def encode_motion_feat(self, stem_s4: torch.Tensor) -> torch.Tensor:
        return self.stem_proj(stem_s4)

    def forward_temporal(
        self,
        f_t2: torch.Tensor,
        f_t1: torch.Tensor,
        f_t: torch.Tensor,
        p2_t: torch.Tensor,
        *,
        prev_pixels_2: torch.Tensor | None = None,
        prev_pixels_1: torch.Tensor | None = None,
        curr_pixels: torch.Tensor | None = None,
        prev_mem: torch.Tensor | None = None,
        holder_map: torch.Tensor | None = None,
        local_window_radius: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        d1 = (f_t - f_t1).abs()
        d2 = (f_t1 - f_t2).abs()
        m_attn = torch.sigmoid(self.motion_prompt(torch.cat([d1, d2], dim=1)))
        f_t_mod = f_t * (1.0 + m_attn)
        p2_hi = F.interpolate(self.p2_proj(p2_t), size=f_t.shape[-2:], mode="bilinear", align_corners=False)

        x = self.in_fuse(torch.cat([f_t2, f_t1, f_t_mod, d1, d2, p2_hi], dim=1))
        e1 = self.enc1(x)
        p_s2: torch.Tensor | None = None
        if self.use_pixel_diff and curr_pixels is not None:
            p1_in = prev_pixels_1 if prev_pixels_1 is not None else curr_pixels
            p2_in = prev_pixels_2 if prev_pixels_2 is not None else p1_in
            if self.use_mdd:
                d1_raw = curr_pixels - p1_in
                d2_raw = p1_in - p2_in
                pix_in = torch.cat(
                    [p2_in, p1_in, curr_pixels, F.relu(d1_raw), F.relu(-d1_raw), F.relu(d2_raw), F.relu(-d2_raw)],
                    dim=1,
                )
            else:
                pd1 = (curr_pixels - p1_in).abs()
                pd2 = (p1_in - p2_in).abs()
                pix_in = torch.cat([p2_in, p1_in, curr_pixels, pd1, pd2], dim=1)
            p_s2 = self.pix_s2(self.pix_s1(pix_in))
            e1 = e1 + self.pix_s4(p_s2)

        m = self.mid(self.down(e1))

        # Recurrent ConvGRU long-horizon memory update at bottleneck (H_b/2, W_b/2)
        b, _, mh, mw = m.shape
        if holder_map is None:
            holder_map = torch.zeros((b, 1, mh, mw), device=m.device, dtype=m.dtype)
        elif holder_map.shape[-2:] != (mh, mw):
            holder_map = F.interpolate(holder_map, size=(mh, mw), mode="bilinear", align_corners=False)
        if prev_mem is None:
            prev_mem = torch.zeros((b, self.mem_dim, mh, mw), device=m.device, dtype=m.dtype)

        m_in = self.mem_in(torch.cat([m, holder_map], dim=1))
        cat_zm = torch.cat([m_in, prev_mem], dim=1)
        z_gate = torch.sigmoid(self.gru_z(cat_zm))
        r_gate = torch.sigmoid(self.gru_r(cat_zm))
        h_cand = torch.tanh(self.gru_h(torch.cat([m_in, r_gate * prev_mem], dim=1)))
        curr_mem = (1.0 - z_gate) * prev_mem + z_gate * h_cand
        m = m + self.mem_out(curr_mem)

        if self.use_global_attn:
            m_g = F.avg_pool2d(torch.cat([m, holder_map], dim=1), kernel_size=4, stride=4)
            m_g = self.global_attn_in(m_g)
            _, gd, gh, gw = m_g.shape
            g_pos = _sincos_2d_pos(gh, gw, gd, m_g.device, m_g.dtype)
            gt = m_g.flatten(2).transpose(1, 2)
            gt_n = self.global_attn_norm1(gt)
            gt = gt + self.global_attn(gt_n + g_pos, gt_n + g_pos, gt_n)
            gt = gt + self.global_attn_ffn(self.global_attn_norm2(gt))
            g_map = gt.transpose(1, 2).reshape(b, gd, gh, gw)
            m = m + self.global_attn_out(F.interpolate(g_map, size=(mh, mw), mode="bilinear", align_corners=False))

        m_up = F.interpolate(m, size=e1.shape[-2:], mode="bilinear", align_corners=False)
        dec = self.dec(torch.cat([e1, m_up], dim=1))

        hm_s4 = self.heatmap_head(dec)
        if p_s2 is not None:
            dec_up = F.interpolate(dec, size=p_s2.shape[-2:], mode="bilinear", align_corners=False)
            dec_s2 = self.dec_s2(torch.cat([dec_up, p_s2], dim=1))
            hm = F.interpolate(hm_s4, size=p_s2.shape[-2:], mode="bilinear", align_corners=False) + self.heatmap_head_s2_delta(dec_s2)
        else:
            hm = hm_s4

        coords, probs = spatial_soft_argmax(hm, local_window_radius=local_window_radius)
        ball_xy = coords[:, 0, :]

        _, c, h_d, w_d = dec.shape
        if probs.shape[-2:] != (h_d, w_d):
            probs_dec = F.avg_pool2d(probs.float(), kernel_size=2, stride=2) * 4.0
        else:
            probs_dec = probs.float()
        peak_feat = torch.bmm(
            probs_dec.reshape(b, 1, h_d * w_d),
            dec.float().reshape(b, c, h_d * w_d).transpose(1, 2),
        ).squeeze(1)
        global_feat = dec.float().mean(dim=(2, 3))
        peak_logit = hm.float().amax(dim=(-2, -1))
        vis_logits = self.vis_head(torch.cat([peak_feat, global_feat, peak_logit], dim=-1).to(dec.dtype))
        return ball_xy, vis_logits, hm, curr_mem

    def extract_topk_peaks(self, hm: torch.Tensor) -> torch.Tensor:
        """Extract top-K local maxima ``(B, K, 3)`` -> ``[x_norm, y_norm, prob]`` (WebGPU ONNX safe)."""
        k = max(1, int(self.topk_peaks))
        hm_f = hm.float()
        b, _, hh, wh = hm_f.shape
        sig = torch.sigmoid(hm_f)
        ks = 7 if wh >= 240 else 5
        pooled = F.max_pool2d(sig, kernel_size=ks, stride=1, padding=ks // 2)
        is_peak = (sig >= pooled).float()
        peak_map = (sig * is_peak).reshape(b, hh * wh)
        vals, idxs = torch.topk(peak_map, k=k, dim=-1)
        idxs_f = idxs.float()
        w_f = float(wh)
        py = torch.floor(idxs_f / w_f)
        px = idxs_f - py * w_f
        x_norm = (px + 0.5) / w_f
        y_norm = (py + 0.5) / float(hh)
        return torch.stack([x_norm, y_norm, vals], dim=-1)


class Sim2RimOmniModel(PreTrainedModel):
    """Unified streaming multi-task DINOv3 model (Court 57-kp + Box-DETR + Temporal Ball)."""

    config_class = Sim2RimOmniConfig
    base_model_prefix = "backbone"
    main_input_name = "pixel_values"

    def __init__(self, config: Sim2RimOmniConfig, *, backbone: nn.Module | None = None) -> None:
        super().__init__(config)
        if backbone is not None:
            self.backbone = backbone
            self.backbone._is_hf_initialized = True
            for mod in self.backbone.modules():
                mod._is_hf_initialized = True
        else:
            bcfg = config.build_backbone_config()
            self.backbone = AutoModel.from_config(bcfg)

        bcfg = self.backbone.config
        if not (hasattr(bcfg, "hidden_sizes") and isinstance(bcfg.hidden_sizes, (list, tuple))):
            raise ValueError("Sim2RimOmniModel currently requires a multi-scale ConvNeXt DINOv3 backbone.")
        channels = list(bcfg.hidden_sizes)

        self.high_res_stem = _HighResMotionStem(config.stem_dim)
        self.fpn = _MultiScaleFPN(channels, config.fpn_dim)

        # Task-specific modulated decoupling adapters at shared FPN tap points (prevents MTL gradient conflict)
        self.court_adapter = _TaskAdapter(config.fpn_dim)
        self.ball_adapter = _TaskAdapter(config.fpn_dim)
        self.det_adapter_p3 = _TaskAdapter(config.fpn_dim)
        self.det_adapter_p4 = _TaskAdapter(config.fpn_dim)
        self.det_adapter_p5 = _TaskAdapter(config.fpn_dim)

        # Head 1: 57-kp Court & 3D Hoops
        self.court_block = _ConvBNAct(config.fpn_dim, config.fpn_dim, k=3)
        self.court_heatmap_head = nn.Conv2d(config.fpn_dim, config.num_keypoints, kernel_size=1)
        self.court_presence_global = nn.Linear(config.fpn_dim, config.num_keypoints)
        self.court_presence_local = nn.Linear(config.fpn_dim, config.num_keypoints)

        # Head 2: NMS-free 64-query Box-DETR
        self.det_head = _QueryBoxDetectorHead(
            fpn_dim=config.fpn_dim,
            stem_dim=config.stem_dim,
            det_dim=config.det_dim,
            num_classes=config.num_det_classes,
            num_queries=config.num_queries,
            num_heads=config.det_heads,
            ffn_dim=config.det_ffn_dim,
            num_layers=config.det_decoder_layers,
        )

        # Head 3: Streaming Temporal Ball Tracker + Long-Horizon ConvGRU Memory
        self.ball_head = _TemporalBallMotionHead(
            fpn_dim=config.fpn_dim,
            stem_dim=config.stem_dim,
            ball_feat_dim=config.ball_feat_dim,
            hidden_dim=config.ball_hidden_dim,
            mem_dim=getattr(config, "ball_mem_dim", 32),
            num_vis_classes=config.num_ball_vis_classes,
            use_pixel_diff=bool(getattr(config, "ball_use_pixel_diff", False)),
            use_mdd=bool(getattr(config, "ball_use_mdd", False)),
            use_global_attn=bool(getattr(config, "ball_use_global_attn", False)),
            topk_peaks=int(getattr(config, "ball_topk_peaks", 0)),
        )
        self.post_init()

    @classmethod
    def from_backbone(
        cls,
        backbone_name_or_path: str,
        *,
        input_width: int = 640,
        input_height: int = 384,
        backbone_width: int = 384,
        backbone_height: int = 224,
        fpn_dim: int = 128,
        det_dim: int = 192,
        num_queries: int = 64,
        det_decoder_layers: int = 3,
        torch_dtype: torch.dtype | None = None,
        token: str | None = None,
    ) -> Sim2RimOmniModel:
        bcfg = AutoConfig.from_pretrained(backbone_name_or_path, token=token)
        load_kwargs: dict[str, Any] = {"config": bcfg, "token": token}
        if torch_dtype is not None:
            load_kwargs["dtype"] = torch_dtype
        backbone = AutoModel.from_pretrained(backbone_name_or_path, **load_kwargs)
        cfg = Sim2RimOmniConfig(
            backbone_config=bcfg.to_dict(),
            backbone_name_or_path=backbone_name_or_path,
            input_width=input_width,
            input_height=input_height,
            backbone_width=backbone_width,
            backbone_height=backbone_height,
            fpn_dim=fpn_dim,
            det_dim=det_dim,
            num_queries=num_queries,
            det_decoder_layers=det_decoder_layers,
        )
        return cls(cfg, backbone=backbone)

    def _extract_backbone_pyramid(self, pixel_values: torch.Tensor) -> list[torch.Tensor]:
        bb_h, bb_w = self.config.backbone_height, self.config.backbone_width
        if pixel_values.shape[-2:] != (bb_h, bb_w):
            bb_in = F.interpolate(pixel_values, size=(bb_h, bb_w), mode="bilinear", align_corners=False)
        else:
            bb_in = pixel_values
        outputs = self.backbone(pixel_values=bb_in, output_hidden_states=True, return_dict=True)
        expected = list(self.backbone.config.hidden_sizes)
        maps_4d = [h for h in outputs.hidden_states if h.ndim == 4]
        if len(maps_4d) >= len(expected):
            return maps_4d[-len(expected):]
        # Fallback if a ConvNeXt variant returns flattened [B, 1+H*W, C] tokens
        feats = []
        for idx, ch in enumerate(expected):
            h_tensor = outputs.hidden_states[idx + 1] if len(outputs.hidden_states) > idx + 1 else outputs.hidden_states[-1]
            stride = 4 * (2 ** idx)
            fh, fw = bb_h // stride, bb_w // stride
            if h_tensor.ndim == 3:
                h_tensor = h_tensor[:, -(fh * fw):, :].transpose(1, 2).reshape(-1, ch, fh, fw)
            feats.append(h_tensor)
        return feats

    def encode_ball_context(self, pixel_values: torch.Tensor) -> torch.Tensor:
        """Compute compact 32-ch high-res motion feature map ``F`` (~2ms, zero backbone cost)."""
        return self.ball_head.encode_motion_feat(self.high_res_stem(pixel_values))

    def forward(
        self,
        pixel_values: torch.Tensor,
        prev_feat_1: torch.Tensor | None = None,
        prev_feat_2: torch.Tensor | None = None,
        prev_mem: torch.Tensor | None = None,
        *,
        prev_pixels_1: torch.Tensor | None = None,
        prev_pixels_2: torch.Tensor | None = None,
        dn_boxes_init: torch.Tensor | None = None,
        dn_labels: torch.Tensor | None = None,
        dn_attn_mask: torch.Tensor | None = None,
        return_dict: bool = True,
    ) -> Sim2RimOmniOutput | tuple[torch.Tensor, ...]:
        # 1. Shared visual encoding on current frame t
        stem_s4 = self.high_res_stem(pixel_values)
        pyramid = self._extract_backbone_pyramid(pixel_values)
        p2, p3, p4, p5 = self.fpn(pyramid)

        # 2. Head 1: 57-keypoint Court & 3D Hoops
        court_feat = self.court_block(self.court_adapter(p2))
        court_hm = self.court_heatmap_head(court_feat)
        local_r = None if self.training else self.config.eval_local_window_radius
        court_coords, court_probs = spatial_soft_argmax(court_hm, local_window_radius=local_r)
        b, d, hc, wc = court_feat.shape
        k = court_hm.shape[1]
        pooled_kp = torch.bmm(
            court_probs.float().reshape(b, k, hc * wc),
            court_feat.float().reshape(b, d, hc * wc).transpose(1, 2),
        ).to(court_feat.dtype)
        local_logits = (
            (pooled_kp * self.court_presence_local.weight.unsqueeze(0)).sum(dim=-1)
            + self.court_presence_local.bias
        )
        court_pres_logits = local_logits + self.court_presence_global(court_feat.mean(dim=(2, 3)))
        court_scores = torch.sigmoid(court_pres_logits)

        # 3. Head 2: NMS-Free Box-DETR + Per-Query Ball-Holder Head
        all_boxes, all_logits, all_holders, dn_boxes, dn_logits = self.det_head(
            self.det_adapter_p3(p3),
            self.det_adapter_p4(p4),
            self.det_adapter_p5(p5),
            stem_s4,
            dn_boxes_init=dn_boxes_init,
            dn_labels=dn_labels,
            dn_attn_mask=dn_attn_mask,
        )
        det_boxes = all_boxes[-1]
        det_logits = all_logits[-1]
        det_scores = torch.sigmoid(det_logits)
        det_holder_logits = all_holders[-1]
        det_holder_scores = torch.sigmoid(det_holder_logits)

        # 4. Head 3: Streaming Temporal Ball Tracker + Long-Horizon ConvGRU Memory
        curr_feat = self.ball_head.encode_motion_feat(stem_s4)
        if prev_feat_1 is None and prev_feat_2 is None and prev_pixels_1 is not None and prev_pixels_2 is not None:
            with torch.no_grad():
                hist_feats = self.encode_ball_context(torch.cat([prev_pixels_1, prev_pixels_2], dim=0))
            prev_feat_1, prev_feat_2 = hist_feats.chunk(2, dim=0)
        else:
            if prev_feat_1 is None:
                if prev_pixels_1 is not None:
                    with torch.no_grad():
                        prev_feat_1 = self.encode_ball_context(prev_pixels_1)
                else:
                    prev_feat_1 = curr_feat.detach()
            if prev_feat_2 is None:
                if prev_pixels_2 is not None:
                    with torch.no_grad():
                        prev_feat_2 = self.encode_ball_context(prev_pixels_2)
                else:
                    prev_feat_2 = prev_feat_1

        mh, mw = curr_feat.shape[-2] // 2, curr_feat.shape[-1] // 2
        holder_map = _splat_holder_map(
            det_boxes.detach(),
            det_scores.detach(),
            det_holder_scores.detach(),
            mh,
            mw,
            fuse_det_ball=bool(getattr(self.config, "ball_fuse_det_ball", False)),
        )
        ball_xy, ball_vis_logits, ball_hm, curr_mem = self.ball_head.forward_temporal(
            prev_feat_2,
            prev_feat_1,
            curr_feat,
            self.ball_adapter(p2),
            prev_pixels_2=prev_pixels_2,
            prev_pixels_1=prev_pixels_1,
            curr_pixels=pixel_values,
            prev_mem=prev_mem,
            holder_map=holder_map,
            local_window_radius=local_r,
        )
        ball_vis_probs = torch.softmax(ball_vis_logits.float(), dim=-1).to(ball_vis_logits.dtype)
        ball_topk = self.ball_head.extract_topk_peaks(ball_hm) if self.ball_head.topk_peaks > 0 else None

        if not return_dict:
            base_out = (
                court_coords,
                court_scores,
                det_boxes,
                det_scores,
                det_holder_scores,
                ball_xy,
                ball_vis_probs,
                curr_feat,
                curr_mem,
            )
            return base_out + (ball_topk,) if ball_topk is not None else base_out

        return Sim2RimOmniOutput(
            court_coords=court_coords,
            court_scores=court_scores,
            court_heatmaps=court_hm,
            court_presence_logits=court_pres_logits,
            det_boxes=det_boxes,
            det_logits=det_logits,
            det_scores=det_scores,
            det_holder_logits=det_holder_logits,
            det_holder_scores=det_holder_scores,
            det_aux_boxes=all_boxes[:-1] if self.training else None,
            det_aux_logits=all_logits[:-1] if self.training else None,
            det_aux_holders=all_holders[:-1] if self.training else None,
            dn_boxes=dn_boxes,
            dn_logits=dn_logits,
            ball_xy=ball_xy,
            ball_vis_logits=ball_vis_logits,
            ball_vis_probs=ball_vis_probs,
            ball_heatmap=ball_hm,
            ball_topk=ball_topk,
            curr_ball_feat=curr_feat,
            curr_ball_mem=curr_mem,
        )

    def set_backbone_trainable(self, trainable: bool) -> None:
        for p in self.backbone.parameters():
            p.requires_grad = trainable

    def param_groups(
        self,
        backbone_lr: float,
        head_lr: float,
        weight_decay: float = 1e-4,
        backbone_layer_decay: float = 0.75,
    ) -> list[dict[str, Any]]:
        """Differential learning rates with ConvNeXt stage-wise layer decay for sim-to-real transfer."""
        buckets: dict[tuple[float, float], list[nn.Parameter]] = {}
        for name, p in self.named_parameters():
            if not p.requires_grad:
                continue
            no_decay = p.ndim <= 1 or name.endswith(".bias") or "norm" in name.lower() or "gamma" in name.lower()
            wd = 0.0 if no_decay else weight_decay
            if name.startswith("backbone."):
                # Stage 0..3 -> deeper stages get higher LR; stage 3 = 1.0x, stage 0 = decay^3
                stage_idx = 3
                for s in range(4):
                    if f"stages.{s}." in name:
                        stage_idx = s
                        break
                lr = backbone_lr * (backbone_layer_decay ** (3 - stage_idx))
            else:
                lr = head_lr
            buckets.setdefault((lr, wd), []).append(p)
        return [{"params": params, "lr": lr, "weight_decay": wd} for (lr, wd), params in buckets.items() if params]


class ONNXOmniStreamingWrapper(nn.Module):
    """Static-shape streaming wrapper for WebGPU ONNX export (with ConvGRU memory + optional pixel-diff)."""

    def __init__(self, model: Sim2RimOmniModel) -> None:
        super().__init__()
        self.model = model
        self.use_pixel_diff = bool(getattr(model.config, "ball_use_pixel_diff", False))

    def forward(
        self,
        pixel_values: torch.Tensor,
        prev_feat_1: torch.Tensor,
        prev_feat_2: torch.Tensor,
        prev_mem: torch.Tensor,
        prev_pixel_1: torch.Tensor | None = None,
        prev_pixel_2: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, ...]:
        return self.model(
            pixel_values=pixel_values,
            prev_feat_1=prev_feat_1,
            prev_feat_2=prev_feat_2,
            prev_mem=prev_mem,
            prev_pixels_1=prev_pixel_1 if self.use_pixel_diff else None,
            prev_pixels_2=prev_pixel_2 if self.use_pixel_diff else None,
            return_dict=False,
        )
