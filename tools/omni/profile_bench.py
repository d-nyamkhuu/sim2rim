"""CPU DataLoader + GPU throughput & VRAM profiler for Sim2Rim-Omni.

Measures:
  1. CPU DataLoader triplet decoding/augmentation throughput across worker counts.
  2. End-to-end GPU step latency (data + H2D/aug + fwd + loss + bwd + optim) across
     batch sizes, BF16, ``torch.compile``, and frozen vs unfrozen DINOv3 backbone.
  3. Prints projected ``min/epoch`` for the full ~85k-triplet 10h dataset so we pick
     the fastest safe config before launching the full training run.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from .dataset import Sim2RimOmniDataset, discover_omni_samples, gpu_prepare_omni_batch
from .hf_model import Sim2RimOmniModel
from .losses import build_cdn_queries, compute_omni_loss


def bench_loader(samples, *, batch_size: int, workers: int, steps: int = 25) -> float:
    ds = Sim2RimOmniDataset(samples, width=640, height=384, augment=True)
    loader = DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=True,
        persistent_workers=(workers > 0),
        prefetch_factor=(2 if workers > 0 else None),
    )
    it = iter(loader)
    # Warmup 3 batches
    for _ in range(3):
        try:
            next(it)
        except StopIteration:
            it = iter(loader)
            next(it)
    t0 = time.perf_counter()
    done = 0
    for _ in range(steps):
        try:
            b = next(it)
        except StopIteration:
            it = iter(loader)
            b = next(it)
        done += len(b["ball_vc"])
    dt = time.perf_counter() - t0
    return done / max(dt, 1e-6)


def bench_gpu_config(
    samples,
    backbone: str,
    *,
    batch_size: int,
    workers: int,
    compile_model: bool,
    unfrozen: bool,
    steps: int = 16,
    full_train_size: int = 85000,
) -> dict:
    device = torch.device("cuda")
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    torch.backends.cudnn.benchmark = True
    torch.set_float32_matmul_precision("high")

    model = Sim2RimOmniModel.from_backbone(backbone).to(device)
    model.set_backbone_trainable(unfrozen)
    model.train()
    opt = torch.optim.AdamW(model.param_groups(backbone_lr=2e-5, head_lr=3e-4))
    run_mod = torch.compile(model) if compile_model else model

    ds = Sim2RimOmniDataset(samples, width=640, height=384, augment=True)
    loader = DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=workers,
        pin_memory=True,
        drop_last=True,
        persistent_workers=(workers > 0),
        prefetch_factor=(2 if workers > 0 else None),
    )
    it = iter(loader)

    def _next():
        nonlocal it
        try:
            return next(it)
        except StopIteration:
            it = iter(loader)
            return next(it)

    # Warmup (includes compile)
    for _ in range(4):
        raw = _next()
        triplets = raw["triplets_u8"].to(device, non_blocking=True)
        c_xy = raw["court_xy"].to(device, non_blocking=True)
        c_vis = raw["court_vis"].to(device, non_blocking=True)
        d_box = raw["det_boxes"].to(device, non_blocking=True)
        d_lbl = raw["det_labels"].to(device, non_blocking=True)
        ig_b = raw["ignore_boxes"].to(device, non_blocking=True)
        ig_v = raw["ignore_valid"].to(device, non_blocking=True)
        b_xy = raw["ball_xy"].to(device, non_blocking=True)
        b_vc = raw["ball_vc"].to(device, non_blocking=True)

        p2, p1, p0, c_vis, b_vc = gpu_prepare_omni_batch(triplets, c_xy, c_vis, b_xy, b_vc, augment=True)
        cdn = build_cdn_queries(d_box, d_lbl)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = run_mod(
                p0,
                prev_pixels_1=p1,
                prev_pixels_2=p2,
                dn_boxes_init=cdn["dn_boxes_init"] if cdn else None,
                dn_labels=cdn["dn_labels_in"] if cdn else None,
                dn_attn_mask=cdn["dn_attn_mask"] if cdn else None,
            )
            loss, _ = compute_omni_loss(
                out,
                {
                    "court_xy": c_xy,
                    "court_vis": c_vis,
                    "det_boxes": d_box,
                    "det_labels": d_lbl,
                    "ignore_boxes": ig_b,
                    "ignore_valid": ig_v,
                    "ball_xy": b_xy,
                    "ball_vc": b_vc,
                },
                cdn_meta=cdn,
            )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()

    torch.cuda.synchronize()
    t_data = 0.0
    t_gpu = 0.0
    t_all0 = time.perf_counter()
    for _ in range(steps):
        td0 = time.perf_counter()
        raw = _next()
        t_data += time.perf_counter() - td0

        tg0 = time.perf_counter()
        triplets = raw["triplets_u8"].to(device, non_blocking=True)
        c_xy = raw["court_xy"].to(device, non_blocking=True)
        c_vis = raw["court_vis"].to(device, non_blocking=True)
        d_box = raw["det_boxes"].to(device, non_blocking=True)
        d_lbl = raw["det_labels"].to(device, non_blocking=True)
        ig_b = raw["ignore_boxes"].to(device, non_blocking=True)
        ig_v = raw["ignore_valid"].to(device, non_blocking=True)
        b_xy = raw["ball_xy"].to(device, non_blocking=True)
        b_vc = raw["ball_vc"].to(device, non_blocking=True)

        p2, p1, p0, c_vis, b_vc = gpu_prepare_omni_batch(triplets, c_xy, c_vis, b_xy, b_vc, augment=True)
        cdn = build_cdn_queries(d_box, d_lbl)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = run_mod(
                p0,
                prev_pixels_1=p1,
                prev_pixels_2=p2,
                dn_boxes_init=cdn["dn_boxes_init"] if cdn else None,
                dn_labels=cdn["dn_labels_in"] if cdn else None,
                dn_attn_mask=cdn["dn_attn_mask"] if cdn else None,
            )
            loss, _ = compute_omni_loss(
                out,
                {
                    "court_xy": c_xy,
                    "court_vis": c_vis,
                    "det_boxes": d_box,
                    "det_labels": d_lbl,
                    "ignore_boxes": ig_b,
                    "ignore_valid": ig_v,
                    "ball_xy": b_xy,
                    "ball_vc": b_vc,
                },
                cdn_meta=cdn,
            )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        torch.cuda.synchronize()
        t_gpu += time.perf_counter() - tg0

    dt = time.perf_counter() - t_all0
    sps = (steps * batch_size) / max(dt, 1e-6)
    peak_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
    ep_min = (full_train_size / sps) / 60.0
    del model, run_mod, opt
    torch.cuda.empty_cache()
    return {
        "batch_size": batch_size,
        "workers": workers,
        "compile": compile_model,
        "unfrozen": unfrozen,
        "samples_per_sec": round(sps, 1),
        "data_ms": round(1000.0 * t_data / steps, 1),
        "gpu_ms": round(1000.0 * t_gpu / steps, 1),
        "peak_vram_gb": round(peak_gb, 2),
        "est_min_per_epoch_85k": round(ep_min, 2),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Profile Sim2Rim-Omni CPU & GPU training throughput.")
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--backbone", default="/content/dinov3_convnext_tiny_hf")
    ap.add_argument("--split", default="val", help="Split with enough decoded clips for profiling")
    ap.add_argument("--max-samples", type=int, default=1200)
    args = ap.parse_args()

    samples = discover_omni_samples(
        args.data, args.split, max_samples=args.max_samples, index_workers=8, single_split_only=True
    )
    print(f"[profile] Loaded {len(samples)} triplets from {args.data}/{args.split}")
    if len(samples) < 64:
        raise RuntimeError(f"Need >= 64 samples to profile, found {len(samples)}")

    print("\n=== 1. CPU DataLoader Throughput (bs=48) ===")
    for w in (4, 6, 8, 10):
        sps = bench_loader(samples, batch_size=48, workers=w, steps=20)
        print(f"  workers={w:2d} -> {sps:6.1f} triplets/s")

    if not torch.cuda.is_available():
        return

    print(f"\n=== 2. GPU Throughput Sweep ({torch.cuda.get_device_name(0)}) ===")
    configs = [
        (32, 8, False, True),
        (48, 8, False, True),
        (64, 8, False, True),
        (48, 8, True, True),
        (64, 8, True, True),
        (64, 8, True, False),
    ]
    for bs, w, comp, unfr in configs:
        try:
            r = bench_gpu_config(samples, args.backbone, batch_size=bs, workers=w, compile_model=comp, unfrozen=unfr)
            print(
                f"  bs={bs:2d} w={w} compile={int(comp)} unfrozen={int(unfr)} | "
                f"{r['samples_per_sec']:6.1f} samp/s | data={r['data_ms']:5.1f}ms gpu={r['gpu_ms']:5.1f}ms | "
                f"VRAM={r['peak_vram_gb']:4.2f}GB | est_85k={r['est_min_per_epoch_85k']:4.2f} min/ep"
            )
        except torch.cuda.OutOfMemoryError:
            print(f"  bs={bs:2d} compile={int(comp)} unfrozen={int(unfr)} -> OOM")
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
