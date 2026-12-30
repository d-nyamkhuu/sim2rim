"""Phase B: Long-Horizon Occluded Ball Memory (ConvGRU) BPTT Training for Sim2Rim-Omni v2.

Freezes the trained Phase A visual backbone, FPN, Court head, and Box-DETR + ball_holder head,
and unrolls the lightweight streaming ConvGRU ball head over T=8 consecutive stride-10 triplets
(2.67s clips -> generalizes recurrently to 4-5s+ at 3 Hz update cadence) with TOTNet-style
synthetic 1.0-2.0s total ball blackout augmentation.

Preserves 100% exact Court 57-kp and Detection AP@50 weights from Phase A while dramatically
improving occluded & behind-the-back ball localization!
"""
from __future__ import annotations

import argparse
import json
import math
import time
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from .dataset import (
    Sim2RimOmniSequenceDataset,
    discover_omni_samples,
    gpu_prepare_omni_sequence_batch,
)
from .hf_model import Sim2RimOmniModel
from .hf_model.modeling_sim2rim_omni import _splat_holder_map
from .losses import compute_ball_loss
from .train import _update_ema, save_hf_release


def _compute_phase_b_ball_loss(
    ball_heatmap: torch.Tensor,
    ball_xy_pred: torch.Tensor,
    ball_vis_logits: torch.Tensor,
    ball_xy_gt: torch.Tensor,
    ball_vc_gt: torch.Tensor,
    *,
    occluded_weight: float = 0.85,
) -> tuple[torch.Tensor, dict[str, float]]:
    """TOTNet ball loss with boosted occluded localization weight for long-horizon ConvGRU BPTT."""
    import torch.nn.functional as F

    # Reuse compute_ball_loss with occluded supervision enabled for recurrent ConvGRU BPTT
    base_loss, m = compute_ball_loss(
        ball_heatmap, ball_xy_pred, ball_vis_logits, ball_xy_gt, ball_vc_gt, supervise_occluded=True
    )
    occl_mask = (ball_vc_gt == 3).float()
    if float(occl_mask.sum().item()) > 0.0:
        hm_f = ball_heatmap.float()
        b, _, hh, wh = hm_f.shape
        device = hm_f.device
        occl_sig = 3.5 if wh >= 240 else 2.2
        xs = (torch.arange(wh, device=device, dtype=torch.float32) + 0.5).view(1, 1, 1, wh)
        ys = (torch.arange(hh, device=device, dtype=torch.float32) + 0.5).view(1, 1, hh, 1)
        gx = (ball_xy_gt[:, 0].float() * float(wh)).view(b, 1, 1, 1)
        gy = (ball_xy_gt[:, 1].float() * float(hh)).view(b, 1, 1, 1)
        gauss = torch.exp(-((xs - gx) ** 2 + (ys - gy) ** 2) / (2.0 * occl_sig * occl_sig))
        t_probs = gauss / gauss.sum(dim=(2, 3), keepdim=True).clamp_min(1e-8)
        t_ent = -(t_probs * torch.log(t_probs.clamp_min(1e-8))).sum(dim=(1, 2, 3))
        log_p = F.log_softmax(hm_f.reshape(b, 1, hh * wh), dim=-1).reshape(b, 1, hh, wh)
        kl = (-(t_probs * log_p).sum(dim=(1, 2, 3)) - t_ent).clamp_min(0.0)
        l_coord = F.smooth_l1_loss(ball_xy_pred.float(), ball_xy_gt.float(), beta=0.015, reduction="none").sum(dim=-1)
        denom = occl_mask.sum().clamp_min(1.0)
        occl_extra = ((kl + 12.0 * l_coord) * occl_mask).sum() / denom
        base_loss = base_loss + occluded_weight * occl_extra
        m["ball_occl_extra"] = float(occl_extra.item())
    else:
        m["ball_occl_extra"] = 0.0
    return base_loss, m


@torch.no_grad()
def _extract_frozen_step_inputs(
    model: Sim2RimOmniModel,
    x_seq: torch.Tensor,
    amp_dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run frozen backbone + high_res_stem + DETR across all (B*T) steps in ONE batched GPU pass!

    Returns:
        f_t2, f_t1, f_t0: (B, T, C_ball, H/4, W/4)
        p2_all:           (B, T, FPN_dim, H_bb/4, W_bb/4)
        holder_maps:      (B, T, 1, H/8, W/8)
    """
    b, t_len, _, c_in, h, w = x_seq.shape
    bt = b * t_len
    p2_in = x_seq[:, :, 0].reshape(bt, c_in, h, w)
    p1_in = x_seq[:, :, 1].reshape(bt, c_in, h, w)
    p0_in = x_seq[:, :, 2].reshape(bt, c_in, h, w)

    with torch.amp.autocast("cuda", enabled=(x_seq.is_cuda), dtype=amp_dtype):
        stem_0 = model.high_res_stem(p0_in)
        f0 = model.ball_head.encode_motion_feat(stem_0)
        # Process t-1 and t-2 stem in chunks to keep peak VRAM low
        f1 = model.encode_ball_context(p1_in)
        f2 = model.encode_ball_context(p2_in)

        pyramid = model._extract_backbone_pyramid(p0_in)
        p2, p3, p4, p5 = model.fpn(pyramid)
        all_boxes, all_logits, all_holders, _, _ = model.det_head(
            model.det_adapter_p3(p3),
            model.det_adapter_p4(p4),
            model.det_adapter_p5(p5),
            stem_0,
        )
        det_boxes = all_boxes[-1]
        det_scores = torch.sigmoid(all_logits[-1])
        det_holder_scores = torch.sigmoid(all_holders[-1])
        mh, mw = f0.shape[-2] // 2, f0.shape[-1] // 2
        hmap = _splat_holder_map(
            det_boxes,
            det_scores,
            det_holder_scores,
            mh,
            mw,
            fuse_det_ball=bool(getattr(model.config, "ball_fuse_det_ball", False)),
        )

    return (
        f2.view(b, t_len, *f2.shape[1:]),
        f1.view(b, t_len, *f1.shape[1:]),
        f0.view(b, t_len, *f0.shape[1:]),
        p2.view(b, t_len, *p2.shape[1:]),
        hmap.view(b, t_len, *hmap.shape[1:]),
    )


@torch.no_grad()
def evaluate_ball_memory(
    model: Sim2RimOmniModel,
    val_loader: DataLoader,
    device: torch.device,
    *,
    use_bf16: bool = True,
) -> dict[str, float]:
    """Evaluate visible, naturally occluded, AND synthetic 1.33s blackout tracking accuracy."""
    model.eval()
    w_in, h_in = float(model.config.input_width), float(model.config.input_height)
    scale_px = np.array([w_in, h_in], dtype=np.float32)
    amp_dtype = torch.bfloat16 if (use_bf16 and device.type == "cuda") else torch.float16

    errs_vis: list[float] = []
    errs_nat_occl: list[float] = []
    errs_bo_mem: list[float] = []
    errs_bo_nomem: list[float] = []
    vis_correct = 0
    vis_total = 0

    for raw in val_loader:
        seq_u8 = raw["seq_triplets_u8"].to(device, non_blocking=True)
        seq_bxy = raw["seq_ball_xy"].to(device, non_blocking=True)
        seq_bvc = raw["seq_ball_vc"].to(device, non_blocking=True)

        # 1. Natural evaluation (no synthetic blackout)
        x_nat, bvc_nat, _ = gpu_prepare_omni_sequence_batch(seq_u8, seq_bxy, seq_bvc, augment=False, blackout_prob=0.0)
        f2, f1, f0, p2, hmap = _extract_frozen_step_inputs(model, x_nat, amp_dtype)
        b, t_len = seq_bvc.shape
        prev_mem = None
        for ti in range(t_len):
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda"), dtype=amp_dtype):
                bxy_p, bvis_l, _, prev_mem = model.ball_head.forward_temporal(
                    f2[:, ti], f1[:, ti], f0[:, ti], model.ball_adapter(p2[:, ti]),
                    prev_pixels_2=x_nat[:, ti, 0], prev_pixels_1=x_nat[:, ti, 1], curr_pixels=x_nat[:, ti, 2],
                    prev_mem=prev_mem, holder_map=hmap[:, ti],
                    local_window_radius=model.config.eval_local_window_radius,
                )
            pred_px = bxy_p.float().cpu().numpy() * scale_px
            gt_px = seq_bxy[:, ti].float().cpu().numpy() * scale_px
            vp = bvis_l.float().argmax(dim=-1).cpu().numpy()
            vc = bvc_nat[:, ti].cpu().numpy()
            for bi in range(b):
                vis_total += 1
                if int(vp[bi]) == int(vc[bi]):
                    vis_correct += 1
                if vc[bi] in (1, 2):
                    errs_vis.append(float(np.hypot(pred_px[bi, 0] - gt_px[bi, 0], pred_px[bi, 1] - gt_px[bi, 1])))
                elif vc[bi] == 3:
                    errs_nat_occl.append(float(np.hypot(pred_px[bi, 0] - gt_px[bi, 0], pred_px[bi, 1] - gt_px[bi, 1])))

        # 2. Controlled 1.33s (steps 2..6 = 4 consecutive steps) total ball blackout test (with vs without ConvGRU)
        x_bo, _, bo_mask = gpu_prepare_omni_sequence_batch(
            seq_u8, seq_bxy, seq_bvc, augment=False, force_blackout_span=(2, 6)
        )
        f2b, f1b, f0b, p2b, hmapb = _extract_frozen_step_inputs(model, x_bo, amp_dtype)
        mem_on = None
        for ti in range(t_len):
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda"), dtype=amp_dtype):
                bxy_on, _, _, mem_on = model.ball_head.forward_temporal(
                    f2b[:, ti], f1b[:, ti], f0b[:, ti], model.ball_adapter(p2b[:, ti]),
                    prev_pixels_2=x_bo[:, ti, 0], prev_pixels_1=x_bo[:, ti, 1], curr_pixels=x_bo[:, ti, 2],
                    prev_mem=mem_on, holder_map=hmapb[:, ti],
                    local_window_radius=model.config.eval_local_window_radius,
                )
                bxy_off, _, _, _ = model.ball_head.forward_temporal(
                    f2b[:, ti], f1b[:, ti], f0b[:, ti], model.ball_adapter(p2b[:, ti]),
                    prev_pixels_2=x_bo[:, ti, 0], prev_pixels_1=x_bo[:, ti, 1], curr_pixels=x_bo[:, ti, 2],
                    prev_mem=None, holder_map=None,
                    local_window_radius=model.config.eval_local_window_radius,
                )
            p_on = bxy_on.float().cpu().numpy() * scale_px
            p_off = bxy_off.float().cpu().numpy() * scale_px
            gt_px = seq_bxy[:, ti].float().cpu().numpy() * scale_px
            bm = bo_mask[:, ti].cpu().numpy()
            for bi in range(b):
                if bm[bi]:
                    errs_bo_mem.append(float(np.hypot(p_on[bi, 0] - gt_px[bi, 0], p_on[bi, 1] - gt_px[bi, 1])))
                    errs_bo_nomem.append(float(np.hypot(p_off[bi, 0] - gt_px[bi, 0], p_off[bi, 1] - gt_px[bi, 1])))

    return {
        "seq/vis_acc@10px": float(np.mean([e <= 10.0 for e in errs_vis])) if errs_vis else 0.0,
        "seq/vis_med_px": float(np.median(errs_vis)) if errs_vis else float("nan"),
        "seq/nat_occl_acc@20px": float(np.mean([e <= 20.0 for e in errs_nat_occl])) if errs_nat_occl else 0.0,
        "seq/nat_occl_med_px": float(np.median(errs_nat_occl)) if errs_nat_occl else float("nan"),
        "seq/blackout_mem_acc@20px": float(np.mean([e <= 20.0 for e in errs_bo_mem])) if errs_bo_mem else 0.0,
        "seq/blackout_mem_med_px": float(np.median(errs_bo_mem)) if errs_bo_mem else float("nan"),
        "seq/blackout_nomem_acc@20px": float(np.mean([e <= 20.0 for e in errs_bo_nomem])) if errs_bo_nomem else 0.0,
        "seq/blackout_nomem_med_px": float(np.median(errs_bo_nomem)) if errs_bo_nomem else float("nan"),
        "seq/vis_cls_acc": float(vis_correct / max(1, vis_total)),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Phase B: Train long-horizon ConvGRU ball memory with frozen backbone.")
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--phase-a-model", type=Path, required=True, help="HF release dir from Phase A")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seq-len", type=int, default=8)
    ap.add_argument("--window-stride", type=int, default=4)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--ema-decay", type=float, default=0.995)
    ap.add_argument("--blackout-prob", type=float, default=0.65)
    ap.add_argument("--chest-logo-prob", type=float, default=0.0)
    ap.add_argument("--max-val-windows", type=int, default=600)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.set_float32_matmul_precision("high")

    args.out.mkdir(parents=True, exist_ok=True)
    cache_dir = args.data / ".omni_cache"
    train_samples = discover_omni_samples(args.data, "train", cache_path=cache_dir / "train_triplets_v2.npz")
    val_samples = discover_omni_samples(args.data, "val", cache_path=cache_dir / "val_triplets_v2.npz")

    model = Sim2RimOmniModel.from_pretrained(str(args.phase_a_model)).to(device)
    # Freeze everything EXCEPT ball_adapter and ball_head (court & det weights stay bit-exact!)
    for name, p in model.named_parameters():
        p.requires_grad = name.startswith(("ball_head.", "ball_adapter."))
    n_train_p = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[phase-b] Loaded {args.phase_a_model} | trainable ball_head+adapter params: {n_train_p:,}", flush=True)

    w_in, h_in = model.config.input_width, model.config.input_height
    train_ds = Sim2RimOmniSequenceDataset(
        train_samples, seq_len=args.seq_len, window_stride=args.window_stride, width=w_in, height=h_in,
        augment=True, chest_logo_prob=args.chest_logo_prob,
    )
    val_ds = Sim2RimOmniSequenceDataset(
        val_samples, seq_len=args.seq_len, window_stride=max(args.seq_len, args.window_stride), width=w_in, height=h_in, augment=False
    )
    if args.max_val_windows and len(val_ds.windows) > args.max_val_windows:
        val_ds.windows = val_ds.windows[: args.max_val_windows]
    print(f"[phase-b] Windows: train={len(train_ds)} val={len(val_ds)} (seq_len={args.seq_len}, bs={args.batch_size})", flush=True)

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        pin_memory=(device.type == "cuda"),
        drop_last=True,
        persistent_workers=(args.workers > 0),
        prefetch_factor=(2 if args.workers > 0 else None),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=max(1, args.workers // 2) if args.workers > 0 else 0,
        pin_memory=(device.type == "cuda"),
    )

    ema_model = deepcopy(model).to(device).eval()
    opt = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.lr,
        weight_decay=1e-4,
        fused=(device.type == "cuda"),
    )
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    metrics_file = args.out / "phase_b_metrics.jsonl"

    # Baseline eval (epoch 0 before Phase B BPTT)
    base_m = evaluate_ball_memory(ema_model, val_loader, device, use_bf16=use_bf16)
    print(
        f"  [ep 00 baseline] vis@10={base_m['seq/vis_acc@10px']*100:4.1f}% "
        f"nat_occl@20={base_m['seq/nat_occl_acc@20px']*100:4.1f}% "
        f"blackout_mem@20={base_m['seq/blackout_mem_acc@20px']*100:4.1f}% (med={base_m['seq/blackout_mem_med_px']:.1f}px) "
        f"vs nomem@20={base_m['seq/blackout_nomem_acc@20px']*100:4.1f}%",
        flush=True,
    )

    best_score = -1.0
    total_steps = max(1, args.epochs * len(train_loader))
    gstep = 0
    for epoch in range(1, args.epochs + 1):
        t0 = time.perf_counter()
        # Keep frozen modules in eval mode (BN stats locked!) and only ball_head/ball_adapter in train mode
        model.eval()
        model.ball_head.train()
        model.ball_adapter.train()

        loss_sum = 0.0
        n_steps = 0
        for raw in train_loader:
            gstep += 1
            lr_mult = 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * gstep / float(total_steps)))
            for pg in opt.param_groups:
                pg["lr"] = args.lr * lr_mult

            seq_u8 = raw["seq_triplets_u8"].to(device, non_blocking=True)
            seq_bxy = raw["seq_ball_xy"].to(device, non_blocking=True)
            seq_bvc = raw["seq_ball_vc"].to(device, non_blocking=True)

            x_seq, bvc_seq, _ = gpu_prepare_omni_sequence_batch(
                seq_u8, seq_bxy, seq_bvc, augment=True, blackout_prob=args.blackout_prob
            )
            f2, f1, f0, p2, hmap = _extract_frozen_step_inputs(model, x_seq, amp_dtype)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda"), dtype=amp_dtype):
                prev_mem = None
                seq_loss = f0.sum() * 0.0
                for ti in range(args.seq_len):
                    bxy_p, bvis_l, bhm_p, prev_mem = model.ball_head.forward_temporal(
                        f2[:, ti],
                        f1[:, ti],
                        f0[:, ti],
                        model.ball_adapter(p2[:, ti]),
                        prev_pixels_2=x_seq[:, ti, 0],
                        prev_pixels_1=x_seq[:, ti, 1],
                        curr_pixels=x_seq[:, ti, 2],
                        prev_mem=prev_mem,
                        holder_map=hmap[:, ti],
                    )
                    step_l, _ = _compute_phase_b_ball_loss(
                        bhm_p, bxy_p, bvis_l, seq_bxy[:, ti], bvc_seq[:, ti]
                    )
                    # Weight later steps slightly higher to reward long-horizon memory retention
                    step_w = 0.8 + 0.4 * (float(ti) / max(1.0, float(args.seq_len - 1)))
                    seq_loss = seq_loss + step_w * step_l
                seq_loss = seq_loss / float(args.seq_len)

            seq_loss.backward()
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 2.0)
            opt.step()
            cur_decay = min(args.ema_decay, 1.0 - 1.0 / max(10.0, float(gstep)))
            _update_ema(ema_model, model, decay=cur_decay)
            loss_sum += float(seq_loss.item())
            n_steps += 1

        val_m = evaluate_ball_memory(ema_model, val_loader, device, use_bf16=use_bf16)
        elapsed = time.perf_counter() - t0
        score = (
            0.40 * val_m["seq/vis_acc@10px"]
            + 0.30 * val_m["seq/nat_occl_acc@20px"]
            + 0.30 * val_m["seq/blackout_mem_acc@20px"]
        )
        rec = {
            "epoch": epoch,
            "elapsed_s": round(elapsed, 1),
            "train_loss": round(loss_sum / max(1, n_steps), 4),
            "score": round(score, 5),
            **{k: round(v, 5) if not math.isnan(v) else float("nan") for k, v in val_m.items()},
        }
        with metrics_file.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec) + "\n")
        print(
            f"  [phase-b ep {epoch:02d}/{args.epochs} ({elapsed:5.1f}s)] loss={rec['train_loss']:.3f} | "
            f"vis@10={val_m['seq/vis_acc@10px']*100:4.1f}% (med={val_m['seq/vis_med_px']:.1f}px) | "
            f"nat_occl@20={val_m['seq/nat_occl_acc@20px']*100:4.1f}% | "
            f"blackout_mem@20={val_m['seq/blackout_mem_acc@20px']*100:4.1f}% (med={val_m['seq/blackout_mem_med_px']:.1f}px) "
            f"vs nomem@20={val_m['seq/blackout_nomem_acc@20px']*100:4.1f}%",
            flush=True,
        )
        if score > best_score:
            best_score = score
            save_hf_release(ema_model, args.out / "hf_release")
            (args.out / "phase_b_best.json").write_text(json.dumps(rec, indent=2) + "\n")

    print(f"[phase-b] Complete! Best score={best_score:.4f} -> {args.out / 'hf_release'}", flush=True)


if __name__ == "__main__":
    main()
