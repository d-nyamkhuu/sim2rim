"""Convert ``zeromodels/dinov3-convnext-tiny-pretrain-lvd1689m`` (Keras .h5) to HF Transformers.

Saves a standard ``transformers.DINOv3ConvNextModel`` checkpoint in safetensors format
that loads directly via ``AutoModel.from_pretrained(out_dir)``.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import h5py
import numpy as np
import torch
from transformers import DINOv3ConvNextConfig, DINOv3ConvNextModel


def _h5_layer_name(base: str, idx: int) -> str:
    return f"layers/{base}" if idx == 0 else f"layers/{base}_{idx}"


def _read_pair(f: h5py.File, base: str, idx: int) -> tuple[np.ndarray, np.ndarray]:
    prefix = _h5_layer_name(base, idx)
    return np.asarray(f[f"{prefix}/vars/0"]), np.asarray(f[f"{prefix}/vars/1"])


def _read_single(f: h5py.File, base: str, idx: int) -> np.ndarray:
    prefix = _h5_layer_name(base, idx)
    return np.asarray(f[f"{prefix}/vars/0"])


def convert_zeromodels_convnext(
    repo_id: str = "zeromodels/dinov3-convnext-tiny-pretrain-lvd1689m",
    out_dir: Path = Path("/content/dinov3_convnext_tiny_hf"),
) -> Path:
    from huggingface_hub import hf_hub_download

    cfg_path = hf_hub_download(repo_id, "zm_config.json")
    h5_path = hf_hub_download(repo_id, "model.weights.h5")
    zm = json.loads(Path(cfg_path).read_text())
    vcfg = zm["vision_config"]
    depths = [int(d) for d in vcfg["depths"]]
    dims = [int(c) for c in vcfg["projection_dim"]]

    hf_cfg = DINOv3ConvNextConfig(
        num_channels=3,
        hidden_sizes=dims,
        depths=depths,
        image_size=int(vcfg.get("image_size", 224)),
    )
    model = DINOv3ConvNextModel(hf_cfg)
    sd = model.state_dict()
    new_sd: dict[str, torch.Tensor] = {}

    conv_idx = 0
    dw_idx = 0
    ln_idx = 0
    ls_idx = 0

    with h5py.File(h5_path, "r") as f:
        for s_idx, depth in enumerate(depths):
            # Downsample layer:
            #   Stage 0: Conv2d (4x4, 3->96) followed by LayerNorm (96)
            #   Stage 1..3: LayerNorm (prev_dim) followed by Conv2d (2x2, prev_dim->dim)
            if s_idx == 0:
                w, b = _read_pair(f, "conv2d", conv_idx)
                conv_idx += 1
                new_sd["stages.0.downsample_layers.0.weight"] = torch.from_numpy(w.transpose(3, 2, 0, 1).copy())
                new_sd["stages.0.downsample_layers.0.bias"] = torch.from_numpy(b.copy())
                ln_w, ln_b = _read_pair(f, "layer_normalization", ln_idx)
                ln_idx += 1
                new_sd["stages.0.downsample_layers.1.weight"] = torch.from_numpy(ln_w.copy())
                new_sd["stages.0.downsample_layers.1.bias"] = torch.from_numpy(ln_b.copy())
            else:
                ln_w, ln_b = _read_pair(f, "layer_normalization", ln_idx)
                ln_idx += 1
                new_sd[f"stages.{s_idx}.downsample_layers.0.weight"] = torch.from_numpy(ln_w.copy())
                new_sd[f"stages.{s_idx}.downsample_layers.0.bias"] = torch.from_numpy(ln_b.copy())
                w, b = _read_pair(f, "conv2d", conv_idx)
                conv_idx += 1
                new_sd[f"stages.{s_idx}.downsample_layers.1.weight"] = torch.from_numpy(w.transpose(3, 2, 0, 1).copy())
                new_sd[f"stages.{s_idx}.downsample_layers.1.bias"] = torch.from_numpy(b.copy())

            for b_idx in range(depth):
                p = f"stages.{s_idx}.layers.{b_idx}"
                dw_w, dw_b = _read_pair(f, "depthwise_conv2d", dw_idx)
                dw_idx += 1
                # Keras depthwise (kH, kW, C, mult=1) -> PyTorch (C, 1, kH, kW)
                new_sd[f"{p}.depthwise_conv.weight"] = torch.from_numpy(dw_w.transpose(2, 3, 0, 1).copy())
                new_sd[f"{p}.depthwise_conv.bias"] = torch.from_numpy(dw_b.copy())

                ln_w, ln_b = _read_pair(f, "layer_normalization", ln_idx)
                ln_idx += 1
                new_sd[f"{p}.layer_norm.weight"] = torch.from_numpy(ln_w.copy())
                new_sd[f"{p}.layer_norm.bias"] = torch.from_numpy(ln_b.copy())

                pw1_w, pw1_b = _read_pair(f, "conv2d", conv_idx)
                conv_idx += 1
                # Keras 1x1 conv (1, 1, in, out) -> PyTorch Linear (out, in)
                new_sd[f"{p}.pointwise_conv1.weight"] = torch.from_numpy(pw1_w[0, 0].T.copy())
                new_sd[f"{p}.pointwise_conv1.bias"] = torch.from_numpy(pw1_b.copy())

                pw2_w, pw2_b = _read_pair(f, "conv2d", conv_idx)
                conv_idx += 1
                new_sd[f"{p}.pointwise_conv2.weight"] = torch.from_numpy(pw2_w[0, 0].T.copy())
                new_sd[f"{p}.pointwise_conv2.bias"] = torch.from_numpy(pw2_b.copy())

                gamma = _read_single(f, "conv_ne_xt_layer_scale", ls_idx)
                ls_idx += 1
                new_sd[f"{p}.gamma"] = torch.from_numpy(gamma.reshape(-1).copy())

        # Count all datasets in h5 to ensure 100% were consumed
        total_h5 = 0
        def _count(_n, obj):
            nonlocal total_h5
            if isinstance(obj, h5py.Dataset):
                total_h5 += 1
        f.visititems(_count)

    # Check exact key prefix ("model." vs bare "stages." depending on transformers version)
    sample_key = next(iter(sd.keys()))
    prefix = "model." if sample_key.startswith("model.") else ""
    mapped_sd = {f"{prefix}{k}": v for k, v in new_sd.items()}

    # Preserve final pooler layer_norm (not present in backbone-only h5, not used by FPN)
    for k, v in sd.items():
        if k not in mapped_sd:
            mapped_sd[k] = v.clone()

    # Validate shapes strictly before loading
    for k, v in sd.items():
        if tuple(mapped_sd[k].shape) != tuple(v.shape):
            raise ValueError(f"Shape mismatch for {k}: {tuple(mapped_sd[k].shape)} != {tuple(v.shape)}")

    model.load_state_dict(mapped_sd, strict=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out_dir, safe_serialization=True)
    print(
        f"[convert_zeromodels] Converted {len(new_sd)}/{total_h5} h5 tensors "
        f"(conv={conv_idx}, dw={dw_idx}, ln={ln_idx}, ls={ls_idx}) -> {out_dir}"
    )
    return out_dir


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default="zeromodels/dinov3-convnext-tiny-pretrain-lvd1689m")
    ap.add_argument("--out", type=Path, default=Path("/content/dinov3_convnext_tiny_hf"))
    args = ap.parse_args()
    convert_zeromodels_convnext(args.repo, args.out)


if __name__ == "__main__":
    main()
