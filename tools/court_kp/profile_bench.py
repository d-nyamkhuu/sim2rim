"""Post-optimization CPU + GPU benchmark on L4."""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from transformers import DINOv3ConvNextConfig

from .dataset import CourtKeypointDataset, discover_court_samples, gpu_prepare_batch
from .hf_model import DINOv3CourtConfig, DINOv3CourtKeypointModel
from .train import compute_court_loss


def make_model(width: int, height: int, decoder_dim: int = 128) -> DINOv3CourtKeypointModel:
    bcfg = DINOv3ConvNextConfig(num_channels=3, hidden_sizes=[96, 192, 384, 768], depths=[3, 3, 9, 3])
    cfg = DINOv3CourtConfig(
        backbone_config=bcfg.to_dict(), num_keypoints=57, decoder_dim=decoder_dim,
        input_width=width, input_height=height,
    )
    return DINOv3CourtKeypointModel(cfg)


def bench_loader(samples, width: int, height: int, bs: int = 48) -> None:
    print(f"\n=== Optimized DataLoader (uint8 + cv2, no CPU photo/norm, {width}x{height}, bs={bs}) ===")
    ds = CourtKeypointDataset(samples, input_width=width, input_height=height, augment=True, gpu_augment=True)
    for nw in (4, 8, 12):
        loader = DataLoader(
            ds, batch_size=bs, shuffle=True, num_workers=nw,
            pin_memory=True, drop_last=True, persistent_workers=True, prefetch_factor=3,
        )
        it = iter(loader)
        _ = next(it)
        t0 = time.perf_counter()
        n = 0
        for b in it:
            n += b["pixel_values"].shape[0]
        dt = time.perf_counter() - t0
        print(f"  workers={nw:2d}: {n/dt:6.1f} img/s ({dt:.2f}s for {n} imgs)")
        del loader


def bench_gpu_and_e2e(samples) -> None:
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True

    print("\n=== Optimized GPU Compute (Lean Additive FPN dim=128, channels_last, fused AdamW, BF16) ===")
    cases = [
        ("640x384_bs24_eager", 640, 384, 24, False, True),
        ("640x384_bs32_eager", 640, 384, 32, False, True),
        ("640x384_bs32_compile", 640, 384, 32, True, True),
        ("640x384_bs48_compile", 640, 384, 48, True, True),
        ("640x384_bs48_frozen_compile", 640, 384, 48, True, False),
        ("512x288_bs48_eager", 512, 288, 48, False, True),
        ("512x288_bs48_compile", 512, 288, 48, True, True),
        ("512x288_bs64_compile", 512, 288, 64, True, True),
        ("512x288_bs64_frozen_compile", 512, 288, 64, True, False),
    ]
    for label, w, h, bs, use_compile, unfrozen in cases:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        try:
            m = make_model(w, h, decoder_dim=128).cuda().to(memory_format=torch.channels_last)
            m.set_backbone_trainable(unfrozen)
            opt = torch.optim.AdamW(m.param_groups(4e-5 if unfrozen else 0.0, 4e-4), fused=True)
            rm = torch.compile(m) if use_compile else m

            raw_u8 = torch.randint(0, 255, (bs, h, w, 3), dtype=torch.uint8, device="cuda")
            gc = torch.rand(bs, 57, 2, device="cuda")
            gv = torch.randint(0, 3, (bs, 57), device="cuda")

            for _ in range(3):
                opt.zero_grad(set_to_none=True)
                px, gv2 = gpu_prepare_batch(raw_u8, gc, gv, augment=True, channels_last=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    out = rm(pixel_values=px)
                    loss, _ = compute_court_loss(out, gc, gv2)
                loss.backward()
                opt.step()
            torch.cuda.synchronize()

            steps = 20
            t0 = time.perf_counter()
            for _ in range(steps):
                opt.zero_grad(set_to_none=True)
                px, gv2 = gpu_prepare_batch(raw_u8, gc, gv, augment=True, channels_last=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    out = rm(pixel_values=px)
                    loss, _ = compute_court_loss(out, gc, gv2)
                loss.backward()
                opt.step()
            torch.cuda.synchronize()
            dt = time.perf_counter() - t0
            vram = torch.cuda.max_memory_allocated() / (1024 ** 3)
            print(f"  {label:30s}: {bs*steps/dt:6.1f} img/s | {dt/steps*1000:5.1f} ms/step | peak VRAM={vram:5.2f} GB")
        except torch.cuda.OutOfMemoryError:
            print(f"  {label:30s}: OOM")
        finally:
            torch.cuda.empty_cache()

    print("\n=== Optimized End-to-End Loop (DataLoader w=10 + GPU aug + compiled step) ===")
    for w, h, bs in ((512, 288, 64), (640, 384, 32)):
        torch.cuda.empty_cache()
        ds = CourtKeypointDataset(samples, input_width=w, input_height=h, augment=True, gpu_augment=True)
        loader = DataLoader(
            ds, batch_size=bs, shuffle=True, num_workers=10,
            pin_memory=True, drop_last=True, persistent_workers=True, prefetch_factor=3,
        )
        m = make_model(w, h, decoder_dim=128).cuda().to(memory_format=torch.channels_last)
        opt = torch.optim.AdamW(m.param_groups(4e-5, 4e-4), fused=True)
        rm = torch.compile(m)
        it = iter(loader)
        for _ in range(3):
            b = next(it)
            px, gv = gpu_prepare_batch(
                b["pixel_values"].cuda(non_blocking=True),
                b["coords_norm"].cuda(non_blocking=True),
                b["vis"].cuda(non_blocking=True),
                augment=True, channels_last=True,
            )
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = rm(pixel_values=px)
                loss, _ = compute_court_loss(out, b["coords_norm"].cuda(non_blocking=True), gv)
            loss.backward()
            opt.step()
        torch.cuda.synchronize()

        n_steps = min(20, len(loader) - 4)
        wait_t, gpu_t, n_imgs = 0.0, 0.0, 0
        t_start = time.perf_counter()
        for _ in range(n_steps):
            t0 = time.perf_counter()
            b = next(it)
            t1 = time.perf_counter()
            raw = b["pixel_values"].cuda(non_blocking=True)
            gc = b["coords_norm"].cuda(non_blocking=True)
            gv0 = b["vis"].cuda(non_blocking=True)
            px, gv = gpu_prepare_batch(raw, gc, gv0, augment=True, channels_last=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = rm(pixel_values=px)
                loss, _ = compute_court_loss(out, gc, gv)
            loss.backward()
            opt.step()
            torch.cuda.synchronize()
            t2 = time.perf_counter()
            wait_t += t1 - t0
            gpu_t += t2 - t1
            n_imgs += px.shape[0]
        tot = time.perf_counter() - t_start
        print(
            f"  E2E {w}x{h} bs={bs}: {n_imgs/tot:6.1f} img/s | "
            f"data_wait={wait_t/tot*100:4.1f}% | gpu_step={gpu_t/tot*100:4.1f}%"
        )
        del loader, m, rm


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("/content/court_prof"))
    args = ap.parse_args()
    samples = discover_court_samples(args.data, "train")
    bench_loader(samples, 640, 384, bs=48)
    bench_gpu_and_e2e(samples)


if __name__ == "__main__":
    main()
