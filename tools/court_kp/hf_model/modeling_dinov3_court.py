"""Hugging Face PreTrainedModel for DINOv3 57-keypoint basketball court detection.

Supports both:
  - **Edge tier:** ``DINOv3ConvNextModel`` (multi-scale FPN fusing strides 4/8/16/32 -> stride 4)
  - **Large tier:** ``DINOv3ViTModel`` (multi-layer fusion of 4 ViT blocks + 2x/2x upsampling -> stride 4)

Outputs high-resolution stride-4 spatial heatmaps, differentiable sub-pixel normalized
coordinates ``[B, 57, 2]`` in ``[0, 1]`` (via DSNT spatial soft-argmax), and calibrated
keypoint visibility/presence scores ``[B, 57]`` in ``[0, 1]``.

Self-contained for ``AutoModel.from_pretrained(..., trust_remote_code=True)`` on Hugging Face Hub.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn
from transformers import AutoConfig, AutoModel, PreTrainedModel
from transformers.utils import ModelOutput

try:
    from .configuration_dinov3_court import DINOv3CourtConfig
except ImportError:  # pragma: no cover - HF dynamic module loading fallback
    from configuration_dinov3_court import DINOv3CourtConfig


@dataclass
class DINOv3CourtOutput(ModelOutput):
    """Structured output for 57-keypoint basketball court detection."""

    coords: torch.FloatTensor | None = None  # (B, K, 2) normalized (x, y) in [0, 1]
    scores: torch.FloatTensor | None = None  # (B, K) presence probability in [0, 1]
    heatmaps: torch.FloatTensor | None = None  # (B, K, H_hm, W_hm) raw spatial logits
    presence_logits: torch.FloatTensor | None = None  # (B, K) raw presence logits


class _ConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 3) -> None:
        super().__init__()
        pad = kernel_size // 2
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size, padding=pad, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class _ConvNeXtFPNDecoder(nn.Module):
    """Lean top-down additive FPN fusing 4 ConvNeXt pyramid levels (strides 4..32) to stride 4.

    Avoids concatenating all 4 scales at stride 4 (which creates huge 4*D activations),
    cutting decoder VRAM by ~5x and improving L4/edge throughput substantially.
    """

    def __init__(self, in_channels: list[int], out_dim: int) -> None:
        super().__init__()
        self.laterals = nn.ModuleList([nn.Conv2d(c, out_dim, kernel_size=1, bias=False) for c in in_channels])
        self.smooths = nn.ModuleList([_ConvBlock(out_dim, out_dim, 3) for _ in in_channels[:-1]])
        self.head_block = _ConvBlock(out_dim, out_dim, 3)

    def forward(self, feats: list[torch.Tensor]) -> torch.Tensor:
        # feats ordered shallow -> deep (strides 4, 8, 16, 32)
        p = self.laterals[-1](feats[-1])
        for i in range(len(feats) - 2, -1, -1):
            lat = self.laterals[i](feats[i])
            p = lat + F.interpolate(p, size=lat.shape[-2:], mode="bilinear", align_corners=False)
            p = self.smooths[i](p)
        return self.head_block(p)


class _ViTMultiLayerDecoder(nn.Module):
    """Fuses 4 ViT hidden layers (stride 16) and upsamples 4x to stride-4 spatial features."""

    def __init__(self, hidden_size: int, num_layers_fused: int, out_dim: int) -> None:
        super().__init__()
        self.proj = nn.ModuleList([_ConvBlock(hidden_size, out_dim, 1) for _ in range(num_layers_fused)])
        self.mix = _ConvBlock(out_dim * num_layers_fused, out_dim, 3)
        self.up1 = nn.Sequential(
            nn.ConvTranspose2d(out_dim, out_dim, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(out_dim),
            nn.GELU(),
            _ConvBlock(out_dim, out_dim, 3),
        )
        self.up2 = nn.Sequential(
            nn.ConvTranspose2d(out_dim, out_dim, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(out_dim),
            nn.GELU(),
            _ConvBlock(out_dim, out_dim, 3),
        )

    def forward(self, feats: list[torch.Tensor]) -> torch.Tensor:
        merged = self.mix(torch.cat([p(f) for p, f in zip(self.proj, feats)], dim=1))
        return self.up2(self.up1(merged))


def spatial_soft_argmax(
    heatmaps: torch.Tensor,
    local_window_radius: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Differentiable DSNT soft-argmax over ``(B, K, H, W)`` heatmap logits.

    When ``local_window_radius`` is set (e.g. ``5`` -> ``11x11`` stride-4 window around the argmax peak),
    restricts coordinate expectation to the local peak neighborhood so distant crowd/logo secondary
    activations cannot bias sub-pixel keypoint coordinates (pure static-shape ops for ONNX/WebGPU).

    Returns:
        coords: ``(B, K, 2)`` normalized ``(x, y)`` in ``[0, 1]`` where pixel centers lie at
            ``(i + 0.5) / W`` and ``(j + 0.5) / H``.
        probs: ``(B, K, H, W)`` normalized spatial probability distributions.
    """
    b, k, h, w = heatmaps.shape
    flat = heatmaps.reshape(b, k, h * w).float()
    probs = torch.softmax(flat, dim=-1).reshape(b, k, h, w)
    xs = (torch.arange(w, device=heatmaps.device, dtype=torch.float32) + 0.5) / float(w)
    ys = (torch.arange(h, device=heatmaps.device, dtype=torch.float32) + 0.5) / float(h)
    coord_probs = probs
    if local_window_radius is not None and local_window_radius > 0:
        # 100% FP32 static-shape peak finder (no int64 ArgMax/Div -> guaranteed WebGPU GraphCapture safe!)
        hm_f = heatmaps.float()
        peak_val = hm_f.amax(dim=(-2, -1), keepdim=True)
        sharp = torch.softmax(((hm_f - peak_val) * 50.0).reshape(b, k, h * w), dim=-1).reshape(b, k, h, w)
        xg = torch.arange(w, device=heatmaps.device, dtype=torch.float32)
        yg = torch.arange(h, device=heatmaps.device, dtype=torch.float32)
        px = (sharp.sum(dim=2) * xg).sum(dim=-1, keepdim=True)  # (B, K, 1)
        py = (sharp.sum(dim=3) * yg).sum(dim=-1, keepdim=True)  # (B, K, 1)
        mx = torch.clamp((float(local_window_radius) + 0.5) - (xg.view(1, 1, w) - px).abs(), 0.0, 1.0)
        my = torch.clamp((float(local_window_radius) + 0.5) - (yg.view(1, 1, h) - py).abs(), 0.0, 1.0)
        local_p = probs * (my.unsqueeze(-1) * mx.unsqueeze(-2))
        coord_probs = local_p / local_p.sum(dim=(-2, -1), keepdim=True).clamp_min(1e-8)
    exp_x = (coord_probs.sum(dim=2) * xs).sum(dim=-1)
    exp_y = (coord_probs.sum(dim=3) * ys).sum(dim=-1)
    coords = torch.stack([exp_x, exp_y], dim=-1).to(heatmaps.dtype)
    return coords, probs.to(heatmaps.dtype)


class DINOv3CourtKeypointModel(PreTrainedModel):
    """DINOv3 backbone + stride-4 FPN/ViT heatmap + DSNT coordinate + presence model."""

    config_class = DINOv3CourtConfig
    base_model_prefix = "backbone"
    main_input_name = "pixel_values"

    def __init__(self, config: DINOv3CourtConfig, *, backbone: nn.Module | None = None) -> None:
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
        self._is_convnext = hasattr(bcfg, "hidden_sizes") and isinstance(bcfg.hidden_sizes, (list, tuple))

        if self._is_convnext:
            channels = list(bcfg.hidden_sizes)
            self.decoder: nn.Module = _ConvNeXtFPNDecoder(channels, config.decoder_dim)
            self._vit_layers: list[int] = []
        else:
            num_hidden = int(getattr(bcfg, "num_hidden_layers", 12))
            if config.vit_feature_layers:
                self._vit_layers = [int(i) for i in config.vit_feature_layers]
            else:
                # 4 evenly-spaced transformer blocks ending at the final block (1-indexed in hidden_states)
                self._vit_layers = [
                    max(1, round(num_hidden * frac)) for frac in (0.25, 0.50, 0.75, 1.0)
                ]
            self.decoder = _ViTMultiLayerDecoder(
                int(bcfg.hidden_size), len(self._vit_layers), config.decoder_dim
            )

        self.heatmap_head = nn.Conv2d(config.decoder_dim, config.num_keypoints, kernel_size=1)
        # Presence head combines attention-pooled keypoint features + global context
        self.presence_global = nn.Linear(config.decoder_dim, config.num_keypoints)
        self.presence_local = nn.Linear(config.decoder_dim, config.num_keypoints)
        self.post_init()

    @classmethod
    def from_backbone(
        cls,
        backbone_name_or_path: str,
        *,
        num_keypoints: int = 57,
        decoder_dim: int = 192,
        input_width: int = 640,
        input_height: int = 384,
        torch_dtype: torch.dtype | None = None,
        token: str | None = None,
    ) -> DINOv3CourtKeypointModel:
        """Initialize with a pretrained Hugging Face DINOv3 backbone for training."""
        bcfg = AutoConfig.from_pretrained(backbone_name_or_path, token=token)
        load_kwargs: dict[str, Any] = {"config": bcfg, "token": token}
        if torch_dtype is not None:
            load_kwargs["dtype"] = torch_dtype
        backbone = AutoModel.from_pretrained(backbone_name_or_path, **load_kwargs)
        cfg = DINOv3CourtConfig(
            backbone_config=bcfg.to_dict(),
            backbone_name_or_path=backbone_name_or_path,
            num_keypoints=num_keypoints,
            decoder_dim=decoder_dim,
            input_width=input_width,
            input_height=input_height,
        )
        return cls(cfg, backbone=backbone)

    def _extract_spatial_features(self, pixel_values: torch.Tensor) -> torch.Tensor:
        _, _, in_h, in_w = pixel_values.shape
        outputs = self.backbone(pixel_values=pixel_values, output_hidden_states=True, return_dict=True)
        hidden_states = outputs.hidden_states

        if self._is_convnext:
            # Filter 4D spatial pyramid stages matching hidden_sizes (strides 4, 8, 16, 32).
            expected = list(self.backbone.config.hidden_sizes)
            maps_4d = [h for h in hidden_states if h.ndim == 4]
            if len(maps_4d) >= len(expected):
                feats = maps_4d[-len(expected):]
            else:
                # Fallback if a ConvNeXt variant returns flattened [B, 1+H*W, C] tokens
                feats = []
                for idx, ch in enumerate(expected):
                    h_tensor = hidden_states[idx + 1] if len(hidden_states) > idx + 1 else hidden_states[-1]
                    stride = 4 * (2 ** idx)
                    fh, fw = in_h // stride, in_w // stride
                    if h_tensor.ndim == 3:
                        n_tok = fh * fw
                        h_tensor = h_tensor[:, -n_tok:, :].transpose(1, 2).reshape(-1, ch, fh, fw)
                    feats.append(h_tensor)
            return self.decoder(feats)

        # ViT path: remove CLS + register tokens and reshape patch tokens to 2D grid.
        patch_size = int(getattr(self.backbone.config, "patch_size", 16))
        num_reg = int(getattr(self.backbone.config, "num_register_tokens", 0))
        gh, gw = in_h // patch_size, in_w // patch_size
        n_patches = gh * gw
        prefix = 1 + num_reg
        feats = []
        for layer_idx in self._vit_layers:
            hs = hidden_states[layer_idx]
            if hs.shape[1] == prefix + n_patches:
                patches = hs[:, prefix:, :]
            else:
                patches = hs[:, -n_patches:, :]
            feats.append(patches.transpose(1, 2).reshape(hs.shape[0], hs.shape[2], gh, gw))
        return self.decoder(feats)

    def forward(
        self,
        pixel_values: torch.Tensor,
        return_dict: bool = True,
    ) -> DINOv3CourtOutput | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        feat = self._extract_spatial_features(pixel_values)  # (B, D, H/4, W/4)
        heatmaps = self.heatmap_head(feat)  # (B, K, H/4, W/4)
        # Use 11x11 local peak window (r=5) during eval to suppress distant crowd/logo tail bias (+1.0% PCK@5px)
        local_r = None if self.training else 5
        coords, probs = spatial_soft_argmax(heatmaps, local_window_radius=local_r)  # (B, K, 2), (B, K, H/4, W/4)

        # Per-keypoint spatial feature pooling via MatMul (clean ONNX/TensorRT graph)
        b, d, h, w = feat.shape
        k = heatmaps.shape[1]
        pooled_kp = torch.bmm(
            probs.float().reshape(b, k, h * w),
            feat.float().reshape(b, d, h * w).transpose(1, 2),
        ).to(feat.dtype)  # (B, K, D)
        local_logits = (pooled_kp * self.presence_local.weight.unsqueeze(0)).sum(dim=-1) + self.presence_local.bias
        global_feat = feat.mean(dim=(2, 3))  # (B, D)
        presence_logits = local_logits + self.presence_global(global_feat)
        scores = torch.sigmoid(presence_logits)

        if not return_dict:
            return coords, scores, heatmaps
        return DINOv3CourtOutput(
            coords=coords,
            scores=scores,
            heatmaps=heatmaps,
            presence_logits=presence_logits,
        )

    def set_backbone_trainable(self, trainable: bool) -> None:
        for p in self.backbone.parameters():
            p.requires_grad = trainable

    def param_groups(self, backbone_lr: float, head_lr: float, weight_decay: float = 1e-4) -> list[dict[str, Any]]:
        """Differential learning rates for sim-to-real transfer (tiny LR on DINOv3 backbone)."""
        bb_decay, bb_no_decay, hd_decay, hd_no_decay = [], [], [], []
        for name, p in self.named_parameters():
            if not p.requires_grad:
                continue
            no_decay = p.ndim <= 1 or name.endswith(".bias") or "norm" in name.lower()
            if name.startswith("backbone."):
                (bb_no_decay if no_decay else bb_decay).append(p)
            else:
                (hd_no_decay if no_decay else hd_decay).append(p)
        groups = []
        for params, lr, wd in (
            (bb_decay, backbone_lr, weight_decay),
            (bb_no_decay, backbone_lr, 0.0),
            (hd_decay, head_lr, weight_decay),
            (hd_no_decay, head_lr, 0.0),
        ):
            if params:
                groups.append({"params": params, "lr": lr, "weight_decay": wd})
        return groups


class ONNXCourtWrapper(nn.Module):
    """Thin tensor-only wrapper for clean static-shape ONNX / TensorRT export."""

    def __init__(self, model: DINOv3CourtKeypointModel) -> None:
        super().__init__()
        self.model = model

    def forward(self, pixel_values: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        coords, scores, heatmaps = self.model(pixel_values=pixel_values, return_dict=False)
        return coords, scores, heatmaps


def decode_keypoints_pixels(
    coords_norm: torch.Tensor,
    scores: torch.Tensor,
    image_width: int,
    image_height: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Scale normalized ``(B, K, 2)`` coordinates in ``[0, 1]`` to pixel space."""
    scale = torch.tensor([float(image_width), float(image_height)], device=coords_norm.device, dtype=coords_norm.dtype)
    return coords_norm * scale, scores
