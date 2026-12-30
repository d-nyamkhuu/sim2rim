"""Train DINOv3 (Edge ConvNeXt-Tiny or Large ViT-L/16) 57-keypoint court detector on Sim2Rim.

Features:
  - 2-stage sim-to-real transfer schedule:
      Stage 1 (warmup): frozen DINOv3 backbone, train FPN/ViT decoder + heads.
      Stage 2 (fine-tune): unfreeze backbone with differential LR (tiny backbone LR)
      + cosine decay so real-image SSL features stay intact for real-footage transfer.
  - GPU-side Gaussian target heatmaps + hybrid KL-divergence + SmoothL1 sub-pixel coord
    + visibility-weighted presence BCE loss.
  - Evaluates BOTH all 57 extended landmarks AND the 33 Roboflow subset (PCK@5/10/20px,
    median pixel error, presence F1, and homography IoU_part / IoU_whole).
  - Exports best checkpoint directly in self-contained Hugging Face ``save_pretrained`` format.

Examples:
    # Edge tier (DINOv3-ConvNeXt-Tiny @ 640x384, fits easily on L4 24GB)
    python -m tools.court_kp.train --data ./sim2rim_10h --tier edge --epochs 25 --batch-size 48 --workers 8

    # Large tier (DINOv3-ViT-L/16 @ 640x384, progressive fine-tune to 1024x576)
    python -m tools.court_kp.train --data ./sim2rim_10h --tier large --epochs 15 --batch-size 32 --workers 8
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import time
from copy import deepcopy
from pathlib import Path

import numpy as np

from .calibration import evaluate_homography_iou, evaluate_keypoints, solve_homography
from .dataset import CourtKeypointDataset, discover_court_samples, gpu_prepare_batch
from .schema import NUM_KEYPOINTS, ext57_to_roboflow33

TIER_PRESETS: dict[str, dict] = {
    "edge": {
        "backbone": "facebook/dinov3-convnext-tiny-pretrain-lvd1689m",
        "decoder_dim": 128,
        "width": 640,
        "height": 384,
        "batch_size": 48,
        "epochs": 25,
        "warmup_epochs": 2,
        "head_lr": 4e-4,
        "backbone_lr": 4e-5,
    },
    "edge-vit": {
        "backbone": "facebook/dinov3-vits16-pretrain-lvd1689m",
        "decoder_dim": 128,
        "width": 640,
        "height": 384,
        "batch_size": 48,
        "epochs": 25,
        "warmup_epochs": 2,
        "head_lr": 3e-4,
        "backbone_lr": 2e-5,
    },
    "large": {
        "backbone": "facebook/dinov3-vitl16-pretrain-lvd1689m",
        "decoder_dim": 192,
        "width": 640,
        "height": 384,
        "batch_size": 32,
        "epochs": 16,
        "warmup_epochs": 2,
        "head_lr": 3e-4,
        "backbone_lr": 1e-5,
    },
}


def compute_court_loss(
    outputs,
    coords_gt,
    vis_gt,
    *,
    sigma_hm: float = 2.0,
    coord_weight: float = 15.0,
    presence_weight: float = 1.0,
    occluded_weight: float = 0.5,
):
    """Hybrid KL spatial heatmap + sub-pixel SmoothL1 coordinate + presence BCE loss.

    All target Gaussian heatmaps are generated on the GPU directly from ``coords_gt``.
    """
    import torch
    import torch.nn.functional as F

    heatmaps = outputs.heatmaps.float()  # (B, K, Hh, Wh)
    coords_pred = outputs.coords.float()  # (B, K, 2) in [0, 1]
    pres_logits = outputs.presence_logits.float()  # (B, K)

    b, k, hh, wh = heatmaps.shape
    device = heatmaps.device

    # Visibility masks: vis=2 (clearly visible) gets weight 1.0, vis=1 (occluded in-frame) gets occluded_weight
    present_mask = (vis_gt > 0).float()  # (B, K)
    kp_weight = torch.where(vis_gt == 2, 1.0, torch.where(vis_gt == 1, occluded_weight, 0.0)).float()
    denom = kp_weight.sum().clamp_min(1.0)

    # 1. Target normalized 2D Gaussian distribution on heatmap grid (for KL divergence)
    xs = (torch.arange(wh, device=device, dtype=torch.float32) + 0.5).view(1, 1, 1, wh)
    ys = (torch.arange(hh, device=device, dtype=torch.float32) + 0.5).view(1, 1, hh, 1)
    gx = (coords_gt[..., 0] * float(wh)).view(b, k, 1, 1)
    gy = (coords_gt[..., 1] * float(hh)).view(b, k, 1, 1)
    gauss = torch.exp(-((xs - gx) ** 2 + (ys - gy) ** 2) / (2.0 * sigma_hm * sigma_hm))
    target_probs = gauss / gauss.sum(dim=(2, 3), keepdim=True).clamp_min(1e-8)

    log_probs = F.log_softmax(heatmaps.reshape(b, k, hh * wh), dim=-1).reshape(b, k, hh, wh)
    # Cross-entropy H(target, pred) = -sum(p * log q) per keypoint (minimizes KL(p || q))
    hm_ce = -(target_probs * log_probs).sum(dim=(2, 3))  # (B, K)
    loss_hm = (hm_ce * kp_weight).sum() / denom

    # 2. Direct sub-pixel coordinate regression loss (SmoothL1 with small beta for sub-pixel accuracy)
    coord_err = F.smooth_l1_loss(coords_pred, coords_gt.float(), beta=0.01, reduction="none").sum(dim=-1)  # (B, K)
    loss_coord = (coord_err * kp_weight).sum() / denom

    # 3. Keypoint in-frame presence BCE loss
    loss_pres = F.binary_cross_entropy_with_logits(pres_logits, present_mask)

    total = loss_hm + coord_weight * loss_coord + presence_weight * loss_pres
    return total, {
        "loss_total": float(total.item()),
        "loss_hm": float(loss_hm.item()),
        "loss_coord": float(loss_coord.item()),
        "loss_pres": float(loss_pres.item()),
    }


def _update_ema(ema_model, model, decay: float = 0.999) -> None:
    import torch

    with torch.no_grad():
        for p_ema, p in zip(ema_model.parameters(), model.parameters()):
            p_ema.data.mul_(decay).add_(p.data, alpha=1.0 - decay)
        for b_ema, b in zip(ema_model.buffers(), model.buffers()):
            b_ema.copy_(b)


def evaluate_model(
    model,
    val_loader,
    device,
    *,
    use_bf16: bool = True,
    max_homography_frames: int = 400,
) -> dict[str, float]:
    """Evaluate 57-kp, Roboflow-33 subset, and homography IoU_part / IoU_whole on validation split."""
    import torch

    model.eval()
    all_p57, all_c57, all_g57, all_v57 = [], [], [], []
    iou_parts, iou_wholes, floor_errs = [], [], []
    h_count = 0

    amp_dtype = torch.bfloat16 if (use_bf16 and device.type == "cuda") else torch.float16
    with torch.no_grad():
        for batch in val_loader:
            raw_px = batch["pixel_values"].to(device, non_blocking=True)
            if raw_px.dtype == torch.uint8:
                px, _ = gpu_prepare_batch(
                    raw_px,
                    batch["coords_norm"].to(device, non_blocking=True),
                    batch["vis"].to(device, non_blocking=True),
                    augment=False,
                    channels_last=(device.type == "cuda"),
                )
            else:
                px = raw_px
            with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=device.type == "cuda"):
                out = model(pixel_values=px)
            coords = out.coords.float().cpu().numpy()  # (B, 57, 2) in [0, 1]
            scores = out.scores.float().cpu().numpy()  # (B, 57)
            gt_coords = batch["coords_norm"].numpy()
            gt_vis = batch["vis"].numpy()
            orig_sizes = batch["orig_size"].numpy()
            H_gts = batch["H_gt"].numpy()
            leagues = batch["league"]

            for i in range(len(coords)):
                w, h = int(orig_sizes[i, 0]), int(orig_sizes[i, 1])
                p_px = coords[i] * np.array([w, h], dtype=np.float64)
                g_px = gt_coords[i] * np.array([w, h], dtype=np.float64)
                # Normalize all frames to 1280x720 for cross-resolution comparable PCK
                scale = np.array([1280.0 / w, 720.0 / h], dtype=np.float64)
                all_p57.append(p_px * scale)
                all_c57.append(scores[i])
                all_g57.append(g_px * scale)
                all_v57.append(gt_vis[i])

                if h_count < max_homography_frames:
                    h_res = solve_homography(p_px, scores[i], league=str(leagues[i]), min_conf=0.35)
                    h_m = evaluate_homography_iou(
                        h_res.H_floor_to_image if h_res.ok else None,
                        H_gts[i],
                        league=str(leagues[i]),
                        image_size=(w, h),
                    )
                    iou_parts.append(h_m["iou_part"])
                    iou_wholes.append(h_m["iou_whole"])
                    if np.isfinite(h_m["floor_reproj_err_px"]):
                        floor_errs.append(h_m["floor_reproj_err_px"])
                    h_count += 1

    p57 = np.stack(all_p57, axis=0)
    c57 = np.stack(all_c57, axis=0)
    g57 = np.stack(all_g57, axis=0)
    v57 = np.stack(all_v57, axis=0)

    m57 = evaluate_keypoints(p57, c57, g57, v57, image_size=(1280, 720), norm_size=(1280, 720))
    m33 = evaluate_keypoints(
        ext57_to_roboflow33(p57),
        ext57_to_roboflow33(c57),
        ext57_to_roboflow33(g57),
        ext57_to_roboflow33(v57),
        image_size=(1280, 720),
        norm_size=(1280, 720),
    )

    metrics = {f"ext57/{k}": v for k, v in m57.items()}
    metrics.update({f"rf33/{k}": v for k, v in m33.items()})
    metrics["homog/iou_part"] = float(np.mean(iou_parts)) if iou_parts else 0.0
    metrics["homog/iou_whole"] = float(np.mean(iou_wholes)) if iou_wholes else 0.0
    metrics["homog/floor_reproj_px"] = float(np.median(floor_errs)) if floor_errs else float("nan")
    return metrics


def save_hf_checkpoint(model, out_dir: Path) -> None:
    """Save a self-contained Hugging Face Hub directory with ``auto_map`` registered."""
    out_dir.mkdir(parents=True, exist_ok=True)
    # Register auto_map so AutoModel.from_pretrained(out_dir, trust_remote_code=True) works out of the box
    model.config.auto_map = {
        "AutoConfig": "configuration_dinov3_court.DINOv3CourtConfig",
        "AutoModel": "modeling_dinov3_court.DINOv3CourtKeypointModel",
    }
    model.save_pretrained(out_dir, safe_serialization=True)

    # Copy the two self-contained HF modeling files alongside config.json + model.safetensors
    hf_src = Path(__file__).resolve().parent / "hf_model"
    for fname in ("configuration_dinov3_court.py", "modeling_dinov3_court.py"):
        shutil.copy2(hf_src / fname, out_dir / fname)

    # Write standard preprocessor_config.json matching exact training normalization & input size
    preproc = {
        "do_resize": True,
        "size": {"height": int(model.config.input_height), "width": int(model.config.input_width)},
        "resample": 2,
        "do_rescale": True,
        "rescale_factor": 1.0 / 255.0,
        "do_normalize": True,
        "image_mean": list(model.config.image_mean),
        "image_std": list(model.config.image_std),
        "image_processor_type": "BitImageProcessor",
    }
    (out_dir / "preprocessor_config.json").write_text(json.dumps(preproc, indent=2) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser(description="Train DINOv3 57-keypoint basketball court detector.")
    ap.add_argument("--data", type=Path, required=True, help="Dataset root containing clips/train and clips/val")
    ap.add_argument("--out", type=Path, default=Path("./runs/court_kp"), help="Output run directory")
    ap.add_argument("--tier", choices=list(TIER_PRESETS.keys()), default="edge")
    ap.add_argument("--backbone", type=str, default=None, help="Override HF DINOv3 backbone ID")
    ap.add_argument("--resume", type=Path, default=None, help="Optional HF checkpoint dir to resume/fine-tune (e.g. progressive res)")
    ap.add_argument("--width", type=int, default=None)
    ap.add_argument("--height", type=int, default=None)
    ap.add_argument("--decoder-dim", type=int, default=None)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--warmup-epochs", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--head-lr", type=float, default=None)
    ap.add_argument("--backbone-lr", type=float, default=None)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--frame-stride", type=int, default=1, help="Additional stride over decoded frames")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--max-samples", type=int, default=None, help="Cap train samples for quick smoke tests")
    ap.add_argument("--cache-dir", type=Path, default=None, help="Optional dir to cache indexed frame metadata")
    ap.add_argument("--compile", action="store_true", help="Enable torch.compile on the model")
    ap.add_argument("--no-ema", action="store_true", help="Disable exponential moving average weights")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--hf-token", type=str, default=None, help="Optional HF token (defaults to HF_TOKEN env)")
    args = ap.parse_args()

    import torch
    from torch.utils.data import DataLoader

    from .hf_model import DINOv3CourtKeypointModel

    preset = TIER_PRESETS[args.tier]
    backbone_id = args.backbone or preset["backbone"]
    width = args.width or preset["width"]
    height = args.height or preset["height"]
    decoder_dim = args.decoder_dim or preset["decoder_dim"]
    epochs = args.epochs or preset["epochs"]
    warmup_epochs = args.warmup_epochs if args.warmup_epochs is not None else preset["warmup_epochs"]
    batch_size = args.batch_size or preset["batch_size"]
    head_lr = args.head_lr or preset["head_lr"]
    backbone_lr = args.backbone_lr or preset["backbone_lr"]
    hf_token = args.hf_token or os.environ.get("HF_TOKEN")

    if width % 32 != 0 or height % 32 != 0:
        raise ValueError(f"Input width ({width}) and height ({height}) must be divisible by 32 for DINOv3 ConvNeXt/ViT.")

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True

    train_cache = (args.cache_dir / f"train_s{args.frame_stride}.npz") if args.cache_dir else None
    val_cache = (args.cache_dir / f"val_s{args.frame_stride}.npz") if args.cache_dir else None
    train_samples = discover_court_samples(
        args.data, "train", frame_stride=args.frame_stride, max_samples=args.max_samples, cache_path=train_cache
    )
    val_cap = max(32, args.max_samples // 4) if args.max_samples else None
    val_samples = discover_court_samples(
        args.data, "val", frame_stride=args.frame_stride, max_samples=val_cap, cache_path=val_cache
    )
    if not train_samples or not val_samples:
        raise RuntimeError(f"Need populated train ({len(train_samples)}) and val ({len(val_samples)}) court samples.")

    print(f"[court_kp] tier={args.tier} backbone={backbone_id} res={width}x{height} "
          f"train={len(train_samples)} val={len(val_samples)}")

    use_gpu_aug = args.device != "cpu" and torch.cuda.is_available()
    train_ds = CourtKeypointDataset(
        train_samples, input_width=width, input_height=height, augment=True, gpu_augment=use_gpu_aug, seed=args.seed
    )
    val_ds = CourtKeypointDataset(
        val_samples, input_width=width, input_height=height, augment=False, gpu_augment=use_gpu_aug, seed=args.seed
    )

    pin = use_gpu_aug
    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True, num_workers=args.workers,
        pin_memory=pin, drop_last=len(train_ds) >= batch_size, persistent_workers=args.workers > 0,
        prefetch_factor=3 if args.workers > 0 else None,
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False, num_workers=args.workers,
        pin_memory=pin, persistent_workers=args.workers > 0,
        prefetch_factor=2 if args.workers > 0 else None,
    )

    device = torch.device("cuda" if use_gpu_aug else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16

    if args.resume is not None:
        print(f"[court_kp] Resuming / progressive fine-tuning from {args.resume}")
        model = DINOv3CourtKeypointModel.from_pretrained(args.resume)
        model.config.input_width = width
        model.config.input_height = height
    else:
        model = DINOv3CourtKeypointModel.from_backbone(
            backbone_id,
            num_keypoints=NUM_KEYPOINTS,
            decoder_dim=decoder_dim,
            input_width=width,
            input_height=height,
            token=hf_token,
        )
    model.to(device)
    if device.type == "cuda":
        model.to(memory_format=torch.channels_last)
    ema_model = None if args.no_ema else deepcopy(model).eval()
    if ema_model is not None:
        for p in ema_model.parameters():
            p.requires_grad_(False)

    train_model = torch.compile(model) if (args.compile and hasattr(torch, "compile")) else model

    def make_optimizer(unfrozen: bool):
        model.set_backbone_trainable(unfrozen)
        groups = model.param_groups(
            backbone_lr=backbone_lr if unfrozen else 0.0,
            head_lr=head_lr,
            weight_decay=args.weight_decay,
        )
        return torch.optim.AdamW(groups, fused=(device.type == "cuda"))

    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda" and not use_bf16))
    args.out.mkdir(parents=True, exist_ok=True)
    history: list[dict] = []
    best_score = -1.0

    # Stage 1 starts frozen if warmup_epochs > 0 and not resuming
    backbone_unfrozen = (warmup_epochs == 0) or (args.resume is not None)
    optimizer = make_optimizer(backbone_unfrozen)
    total_steps = max(1, epochs * len(train_loader))
    global_step = 0
    unfreeze_step = 0

    for epoch in range(1, epochs + 1):
        if not backbone_unfrozen and epoch > warmup_epochs:
            print(f"[court_kp] Epoch {epoch}: unfreezing DINOv3 backbone (backbone_lr={backbone_lr}, head_lr={head_lr})")
            backbone_unfrozen = True
            unfreeze_step = global_step
            optimizer = make_optimizer(True)

        t0 = time.time()
        train_model.train()
        running = {"loss_total": 0.0, "loss_hm": 0.0, "loss_coord": 0.0, "loss_pres": 0.0}
        n_batches = 0

        for batch in train_loader:
            global_step += 1
            # Cosine LR decay after warmup
            if backbone_unfrozen:
                prog = (global_step - unfreeze_step) / max(1, total_steps - unfreeze_step)
                lr_scale = 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, max(0.0, prog))))
                for pg in optimizer.param_groups:
                    pg.setdefault("initial_lr", pg["lr"])
                    pg["lr"] = pg["initial_lr"] * lr_scale

            raw_px = batch["pixel_values"].to(device, non_blocking=True)
            coords_gt = batch["coords_norm"].to(device, non_blocking=True)
            vis_gt = batch["vis"].to(device, non_blocking=True)
            if raw_px.dtype == torch.uint8:
                px, vis_gt = gpu_prepare_batch(
                    raw_px, coords_gt, vis_gt, augment=True, channels_last=(device.type == "cuda")
                )
            else:
                px = raw_px

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=device.type == "cuda"):
                out = train_model(pixel_values=px)
                loss, stats = compute_court_loss(out, coords_gt, vis_gt)

            if scaler.is_enabled():
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                optimizer.step()

            if ema_model is not None:
                _update_ema(ema_model, model, decay=min(0.999, (1.0 + global_step) / (10.0 + global_step)))

            for k, v in stats.items():
                running[k] += v
            n_batches += 1

        eval_target = ema_model if ema_model is not None else model
        val_metrics = evaluate_model(eval_target, val_loader, device, use_bf16=use_bf16)
        dt = time.time() - t0
        row = {
            "epoch": epoch,
            "elapsed_s": round(dt, 1),
            "unfrozen": backbone_unfrozen,
            **{f"train/{k}": round(v / max(1, n_batches), 5) for k, v in running.items()},
            **{k: round(v, 5) if isinstance(v, float) and np.isfinite(v) else v for k, v in val_metrics.items()},
        }
        history.append(row)
        (args.out / "metrics.jsonl").open("a").write(json.dumps(row) + "\n")

        pck10 = val_metrics.get("ext57/pck@10px", 0.0)
        rf_pck10 = val_metrics.get("rf33/pck@10px", 0.0)
        iou_part = val_metrics.get("homog/iou_part", 0.0)
        score = 0.5 * (pck10 if np.isfinite(pck10) else 0.0) + 0.5 * iou_part

        print(
            f"  ep {epoch:02d}/{epochs} ({dt:5.1f}s) "
            f"loss={row['train/loss_total']:.4f}  "
            f"ext57_pck@10={pck10*100:.1f}% (med={val_metrics['ext57/median_err_px']:.1f}px)  "
            f"rf33_pck@10={rf_pck10*100:.1f}%  "
            f"IoU_part={iou_part*100:.1f}%  IoU_whole={val_metrics['homog/iou_whole']*100:.1f}%"
        )

        if score > best_score:
            best_score = score
            save_hf_checkpoint(eval_target, args.out / "best_hf")
            (args.out / "best_metrics.json").write_text(json.dumps(row, indent=2) + "\n")

    save_hf_checkpoint(ema_model if ema_model is not None else model, args.out / "last_hf")
    print(f"[court_kp] Done. Best HF checkpoint -> {args.out / 'best_hf'} (score={best_score:.4f})")


if __name__ == "__main__":
    main()
