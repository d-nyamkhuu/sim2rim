"""Train Sim2Rim-Omni (unified streaming multi-task DINOv3) on Pure Sim2Rim 10h triplets.

2-Stage Sim-to-Real Transfer Curriculum:
  - Stage 1 (warmup_epochs): Frozen LVD-1689M DINOv3 backbone; train High-Res Stem, FPN,
    57-kp Court head, 64-query Box-DETR head (with CDN), and TrackNetV4/TOTNet Ball head.
  - Stage 2 (remaining epochs): Unfreeze DINOv3 backbone with differential LR + stage-wise
    layer decay (0.75) + cosine schedule + EMA (0.999) + BF16 AMP + torch.compile.

Evaluates ALL 3 tasks every epoch (Court 57-kp / RF-33, Detection AP@50 per class,
Temporal Ball med/acc@10px + visibility accuracy) and optionally runs live zero-shot
Roboflow-33 court evaluation on unseen real NBA footage.
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import time
from collections import defaultdict
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from tools.court_kp.calibration import evaluate_keypoints
from tools.court_kp.schema import ext57_to_roboflow33

from .dataset import Sim2RimOmniDataset, discover_omni_samples, gpu_prepare_omni_batch
from .hf_model import DEFAULT_DET_CLASSES, Sim2RimOmniModel
from .losses import FAMOBalancer, build_cdn_queries, compute_omni_loss, cxcywh_to_xyxy


def _update_ema(ema_model: Sim2RimOmniModel, model: Sim2RimOmniModel, decay: float = 0.999) -> None:
    with torch.no_grad():
        for p_ema, p in zip(ema_model.parameters(), model.parameters()):
            p_ema.data.mul_(decay).add_(p.data, alpha=1.0 - decay)
        for b_ema, b in zip(ema_model.buffers(), model.buffers()):
            b_ema.copy_(b)


def _compute_ap50_per_class(
    preds_by_cls: dict[int, list[tuple[int, float, np.ndarray]]],
    gts_by_cls: dict[int, dict[int, np.ndarray]],
    num_classes: int = 4,
    iou_thresh: float = 0.50,
) -> dict[str, float]:
    """Compute standard interpolated AP@50 per class and mAP@50."""
    out: dict[str, float] = {}
    aps: list[float] = []
    for c in range(num_classes):
        cname = DEFAULT_DET_CLASSES[c] if c < len(DEFAULT_DET_CLASSES) else f"cls{c}"
        gt_map = gts_by_cls.get(c, {})
        n_gt = sum(len(v) for v in gt_map.values())
        preds = sorted(preds_by_cls.get(c, []), key=lambda x: -x[1])
        if n_gt == 0:
            out[f"det/ap50_{cname}"] = float("nan")
            continue
        if not preds:
            out[f"det/ap50_{cname}"] = 0.0
            aps.append(0.0)
            continue

        matched_flags = {img_id: np.zeros(len(boxes), dtype=bool) for img_id, boxes in gt_map.items()}
        tp = np.zeros(len(preds), dtype=np.float32)
        fp = np.zeros(len(preds), dtype=np.float32)
        for i, (img_id, _score, pbox) in enumerate(preds):
            gboxes = gt_map.get(img_id)
            if gboxes is None or len(gboxes) == 0:
                fp[i] = 1.0
                continue
            ix0 = np.maximum(pbox[0], gboxes[:, 0])
            iy0 = np.maximum(pbox[1], gboxes[:, 1])
            ix1 = np.minimum(pbox[2], gboxes[:, 2])
            iy1 = np.minimum(pbox[3], gboxes[:, 3])
            iw = np.maximum(0.0, ix1 - ix0)
            ih = np.maximum(0.0, iy1 - iy0)
            inter = iw * ih
            area_p = max(0.0, (pbox[2] - pbox[0]) * (pbox[3] - pbox[1]))
            area_g = np.maximum(0.0, (gboxes[:, 2] - gboxes[:, 0]) * (gboxes[:, 3] - gboxes[:, 1]))
            ious = inter / np.maximum(1e-6, area_p + area_g - inter)
            best_j = int(np.argmax(ious))
            if ious[best_j] >= iou_thresh and not matched_flags[img_id][best_j]:
                matched_flags[img_id][best_j] = True
                tp[i] = 1.0
            else:
                fp[i] = 1.0

        cum_tp = np.cumsum(tp)
        cum_fp = np.cumsum(fp)
        rec = cum_tp / float(n_gt)
        prec = cum_tp / np.maximum(1e-6, cum_tp + cum_fp)
        # Monotonic precision envelope (101-point COCO / continuous AP)
        mrec = np.concatenate([[0.0], rec, [1.0]])
        mpre = np.concatenate([[0.0], prec, [0.0]])
        for k in range(len(mpre) - 2, -1, -1):
            mpre[k] = max(mpre[k], mpre[k + 1])
        idx = np.where(mrec[1:] != mrec[:-1])[0]
        ap = float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))
        out[f"det/ap50_{cname}"] = ap
        aps.append(ap)

    out["det/mAP50"] = float(np.mean(aps)) if aps else 0.0
    return out


def evaluate_omni(
    model: Sim2RimOmniModel,
    val_loader: DataLoader,
    device: torch.device,
    *,
    use_bf16: bool = True,
    score_thresh: float = 0.05,
) -> dict[str, float]:
    """Evaluate Court 57-kp/RF-33, Detection AP@50, and Temporal Ball metrics on val split."""
    model.eval()
    w_in = float(model.config.input_width)
    h_in = float(model.config.input_height)
    scale_px = np.array([w_in, h_in], dtype=np.float32)

    all_p57, all_c57, all_g57, all_v57 = [], [], [], []
    preds_by_cls: dict[int, list[tuple[int, float, np.ndarray]]] = defaultdict(list)
    gts_by_cls: dict[int, dict[int, np.ndarray]] = defaultdict(dict)
    ball_errs_vis: list[float] = []
    ball_errs_occl: list[float] = []
    ball_vis_correct = 0
    ball_vis_total = 0
    holder_top1_hits = 0
    holder_total = 0
    img_counter = 0

    amp_dtype = torch.bfloat16 if (use_bf16 and device.type == "cuda") else torch.float16
    with torch.no_grad():
        for raw in val_loader:
            triplets = raw["triplets_u8"].to(device, non_blocking=True)
            c_xy = raw["court_xy"].to(device, non_blocking=True)
            c_vis = raw["court_vis"].to(device, non_blocking=True)
            b_xy = raw["ball_xy"].to(device, non_blocking=True)
            b_vc = raw["ball_vc"].to(device, non_blocking=True)

            p2, p1, p0, c_vis, b_vc = gpu_prepare_omni_batch(triplets, c_xy, c_vis, b_xy, b_vc, augment=False)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda"), dtype=amp_dtype):
                out = model(p0, prev_pixels_1=p1, prev_pixels_2=p2)

            # 1. Court keypoints
            all_p57.append(out.court_coords.float().cpu().numpy() * scale_px)
            all_c57.append(out.court_scores.float().cpu().numpy())
            all_g57.append(c_xy.float().cpu().numpy() * scale_px)
            all_v57.append(c_vis.cpu().numpy())

            # 2. Detections (per-class AP@50) + Ball-Holder Top-1 Accuracy
            det_xyxy = cxcywh_to_xyxy(out.det_boxes.float()).cpu().numpy()
            det_scores = out.det_scores.float().cpu().numpy()
            det_holder = (
                out.det_holder_scores.float().cpu().numpy()
                if getattr(out, "det_holder_scores", None) is not None
                else None
            )
            gt_xyxy = cxcywh_to_xyxy(raw["det_boxes"].float()).numpy()
            gt_labels = raw["det_labels"].numpy()
            gt_has_ball = raw["det_has_ball"].numpy() if "det_has_ball" in raw else None

            # 3. Ball
            b_pred_px = out.ball_xy.float().cpu().numpy() * scale_px
            b_gt_px = b_xy.float().cpu().numpy() * scale_px
            b_vis_pred = out.ball_vis_logits.float().argmax(dim=-1).cpu().numpy()
            b_vc_np = b_vc.cpu().numpy()

            bs = len(b_vc_np)
            for bi in range(bs):
                img_id = img_counter
                img_counter += 1
                # Collect GTs
                valid_g = gt_labels[bi] >= 0
                if valid_g.any():
                    gb = gt_xyxy[bi][valid_g]
                    gl = gt_labels[bi][valid_g]
                    for c_id in np.unique(gl):
                        gts_by_cls[int(c_id)][img_id] = gb[gl == c_id]
                # Collect predictions above score_thresh
                for c_id in range(det_scores.shape[2]):
                    sc = det_scores[bi, :, c_id]
                    keep = np.flatnonzero(sc >= score_thresh)
                    for qi in keep:
                        preds_by_cls[c_id].append((img_id, float(sc[qi]), det_xyxy[bi, qi]))
                # Ball-holder top-1 accuracy (on frames with a GT holder player)
                if det_holder is not None and gt_has_ball is not None:
                    gt_h_idx = np.flatnonzero((gt_labels[bi] == 0) & (gt_has_ball[bi] > 0.5))
                    if len(gt_h_idx) > 0:
                        holder_total += 1
                        h_score = det_scores[bi, :, 0] * det_holder[bi]
                        top_q = int(np.argmax(h_score))
                        pb = det_xyxy[bi, top_q]
                        gb = gt_xyxy[bi, gt_h_idx[0]]
                        ix0 = max(pb[0], gb[0])
                        iy0 = max(pb[1], gb[1])
                        ix1 = min(pb[2], gb[2])
                        iy1 = min(pb[3], gb[3])
                        inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
                        ap_b = max(0.0, (pb[2] - pb[0]) * (pb[3] - pb[1]))
                        ag_b = max(0.0, (gb[2] - gb[0]) * (gb[3] - gb[1]))
                        if inter / max(1e-6, ap_b + ag_b - inter) >= 0.45:
                            holder_top1_hits += 1
                # Ball metrics
                vc = int(b_vc_np[bi])
                ball_vis_total += 1
                if int(b_vis_pred[bi]) == vc:
                    ball_vis_correct += 1
                if vc in (1, 2):
                    err = float(np.hypot(b_pred_px[bi, 0] - b_gt_px[bi, 0], b_pred_px[bi, 1] - b_gt_px[bi, 1]))
                    ball_errs_vis.append(err)
                elif vc == 3:
                    err = float(np.hypot(b_pred_px[bi, 0] - b_gt_px[bi, 0], b_pred_px[bi, 1] - b_gt_px[bi, 1]))
                    ball_errs_occl.append(err)

    p57 = np.concatenate(all_p57, axis=0)
    c57 = np.concatenate(all_c57, axis=0)
    g57 = np.concatenate(all_g57, axis=0)
    v57 = np.concatenate(all_v57, axis=0)

    img_sz = (int(w_in), int(h_in))
    m57 = evaluate_keypoints(p57, c57, g57, v57, image_size=img_sz)
    p33, c33 = ext57_to_roboflow33(p57), ext57_to_roboflow33(c57)
    g33, v33 = ext57_to_roboflow33(g57), ext57_to_roboflow33(v57)
    m33 = evaluate_keypoints(p33, c33, g33, v33, image_size=img_sz)
    det_m = _compute_ap50_per_class(preds_by_cls, gts_by_cls, num_classes=model.config.num_det_classes)

    metrics: dict[str, float] = {}
    for k, v in m57.items():
        metrics[f"ext57/{k}"] = float(v)
    for k, v in m33.items():
        metrics[f"rf33/{k}"] = float(v)
    metrics.update(det_m)
    metrics["ball/mean_err_px"] = float(np.mean(ball_errs_vis)) if ball_errs_vis else float("nan")
    metrics["ball/med_err_px"] = float(np.median(ball_errs_vis)) if ball_errs_vis else float("nan")
    metrics["ball/acc@5px"] = float(np.mean([e <= 5.0 for e in ball_errs_vis])) if ball_errs_vis else 0.0
    metrics["ball/acc@10px"] = float(np.mean([e <= 10.0 for e in ball_errs_vis])) if ball_errs_vis else 0.0
    metrics["ball/occl_acc@20px"] = float(np.mean([e <= 20.0 for e in ball_errs_occl])) if ball_errs_occl else 0.0
    metrics["ball/vis_acc"] = float(ball_vis_correct / max(1, ball_vis_total))
    metrics["holder/top1_acc"] = float(holder_top1_hits / max(1, holder_total))
    # Composite checkpoint selection score (balances all 3 tasks + possession)
    metrics["omni/score"] = (
        0.35 * metrics["rf33/pck@5px"]
        + 0.35 * metrics["det/mAP50"]
        + 0.20 * metrics["ball/acc@10px"]
        + 0.10 * metrics["holder/top1_acc"]
    )
    return metrics


def save_hf_release(model: Sim2RimOmniModel, out_dir: Path) -> None:
    """Save self-contained Hugging Face model repository with AutoConfig/AutoModel code."""
    out_dir.mkdir(parents=True, exist_ok=True)
    hf_src = Path(__file__).resolve().parent / "hf_model"
    model.config.auto_map = {
        "AutoConfig": "configuration_sim2rim_omni.Sim2RimOmniConfig",
        "AutoModel": "modeling_sim2rim_omni.Sim2RimOmniModel",
    }
    model.save_pretrained(out_dir, safe_serialization=True)
    for fname in ("configuration_sim2rim_omni.py", "modeling_sim2rim_omni.py"):
        shutil.copy2(hf_src / fname, out_dir / fname)


def main() -> None:
    ap = argparse.ArgumentParser(description="Train Sim2Rim-Omni unified streaming multi-task DINOv3.")
    ap.add_argument("--data", type=Path, required=True, help="Root produced by tools/omni/prepare_triplets.py")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--backbone", default="/content/dinov3_convnext_tiny_hf")
    ap.add_argument("--input-width", type=int, default=640)
    ap.add_argument("--input-height", type=int, default=384)
    ap.add_argument("--backbone-width", type=int, default=384)
    ap.add_argument("--backbone-height", type=int, default=224)
    ap.add_argument("--epochs", type=int, default=18)
    ap.add_argument("--warmup-epochs", type=int, default=2)
    ap.add_argument("--batch-size", type=int, default=48)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--head-lr", type=float, default=3e-4)
    ap.add_argument("--backbone-lr", type=float, default=3e-5)
    ap.add_argument("--layer-decay", type=float, default=0.75)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--w-court", type=float, default=1.0)
    ap.add_argument("--w-det", type=float, default=1.5)
    ap.add_argument("--w-ball", type=float, default=1.2)
    ap.add_argument("--w-distill", type=float, default=0.45)
    ap.add_argument("--init-from", type=Path, default=None, help="Warm-start weights from prior HF release (strict=False)")
    ap.add_argument("--court-teacher", type=Path, default=None, help="Frozen 512x288 Sim2RimCourtKeypointModel for KL distillation")
    ap.add_argument("--no-famo", action="store_true", help="Disable O(1) FAMO adaptive multi-task loss balancing")
    ap.add_argument("--ema-decay", type=float, default=0.999)
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--no-bf16", action="store_true")
    ap.add_argument("--max-train-samples", type=int, default=None)
    ap.add_argument("--max-val-samples", type=int, default=None)
    ap.add_argument("--val-split", default="val")
    ap.add_argument("--train-split", default="train")
    ap.add_argument("--rf33-val-dir", type=Path, default=None, help="Optional Roboflow-33 root for live zero-shot NBA eval")
    ap.add_argument("--resume", type=Path, default=None)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = (not args.no_bf16) and device.type == "cuda" and torch.cuda.is_bf16_supported()
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.set_float32_matmul_precision("high")

    args.out.mkdir(parents=True, exist_ok=True)
    cache_dir = args.data / ".omni_cache"
    train_cache = None if args.max_train_samples else (cache_dir / f"{args.train_split}_triplets_v2.npz")
    val_cache = None if args.max_val_samples else (cache_dir / f"{args.val_split}_triplets_v2.npz")

    train_samples = discover_omni_samples(
        args.data, args.train_split, max_samples=args.max_train_samples, cache_path=train_cache
    )
    val_samples = discover_omni_samples(
        args.data, args.val_split, max_samples=args.max_val_samples, cache_path=val_cache
    )
    if not train_samples or not val_samples:
        raise RuntimeError(f"Insufficient samples under {args.data}: train={len(train_samples)} val={len(val_samples)}")

    print(
        f"[omni] backbone={args.backbone} in={args.input_width}x{args.input_height} "
        f"bb={args.backbone_width}x{args.backbone_height} train={len(train_samples)} val={len(val_samples)} "
        f"bs={args.batch_size} bf16={use_bf16} compile={args.compile}",
        flush=True,
    )

    train_ds = Sim2RimOmniDataset(
        train_samples, width=args.input_width, height=args.input_height, augment=True, seed=args.seed
    )
    val_ds = Sim2RimOmniDataset(
        val_samples, width=args.input_width, height=args.input_height, augment=False, seed=args.seed
    )
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        pin_memory=(device.type == "cuda"),
        drop_last=(len(train_ds) >= args.batch_size),
        persistent_workers=(args.workers > 0),
        prefetch_factor=(2 if args.workers > 0 else None),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=max(1, args.workers // 2) if args.workers > 0 else 0,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(args.workers > 0),
        prefetch_factor=(2 if args.workers > 0 else None),
    )

    model = Sim2RimOmniModel.from_backbone(
        args.backbone,
        input_width=args.input_width,
        input_height=args.input_height,
        backbone_width=args.backbone_width,
        backbone_height=args.backbone_height,
    ).to(device)
    if args.init_from is not None and args.init_from.exists():
        init_src = Sim2RimOmniModel.from_pretrained(str(args.init_from))
        missing, unexpected = model.load_state_dict(init_src.state_dict(), strict=False)
        print(
            f"[omni] Warm-started from {args.init_from} "
            f"(missing={len(missing)} new v2 params, unexpected={len(unexpected)})",
            flush=True,
        )
        del init_src

    court_teacher = None
    if args.court_teacher is not None and args.court_teacher.exists():
        from tools.court_kp.hf_model import DINOv3CourtKeypointModel

        court_teacher = DINOv3CourtKeypointModel.from_pretrained(str(args.court_teacher)).to(device).eval()
        for p in court_teacher.parameters():
            p.requires_grad = False
        if args.compile and device.type == "cuda":
            court_teacher = torch.compile(court_teacher)
        print(
            f"[omni] Loaded frozen court teacher from {args.court_teacher} "
            f"(in={court_teacher.config.input_width}x{court_teacher.config.input_height}, w_distill={args.w_distill})",
            flush=True,
        )

    ema_model = deepcopy(model).to(device)
    ema_model.eval()

    start_epoch = 1
    best_score = -1.0
    if args.resume is not None and args.resume.is_file():
        ckpt = torch.load(args.resume, map_location=device)
        model.load_state_dict(ckpt["model"])
        ema_model.load_state_dict(ckpt["ema_model"])
        start_epoch = int(ckpt["epoch"]) + 1
        best_score = float(ckpt.get("best_score", -1.0))
        print(f"[omni] Resumed from {args.resume} at epoch {start_epoch} (best_score={best_score:.4f})", flush=True)

    # Initial Stage 1 or Stage 2 setup
    unfrozen = start_epoch > args.warmup_epochs
    model.set_backbone_trainable(unfrozen)
    optimizer = torch.optim.AdamW(
        model.param_groups(args.backbone_lr, args.head_lr, args.weight_decay, args.layer_decay),
        fused=(device.type == "cuda"),
    )
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda" and not use_bf16))
    run_model = torch.compile(model) if (args.compile and device.type == "cuda") else model
    famo = None if args.no_famo else FAMOBalancer(n_tasks=3, prior_weights=(0.30, 0.42, 0.28))

    metrics_file = args.out / "metrics.jsonl"
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    steps_per_epoch = max(1, len(train_loader))

    for epoch in range(start_epoch, args.epochs + 1):
        t0 = time.perf_counter()
        if not unfrozen and epoch > args.warmup_epochs:
            unfrozen = True
            model.set_backbone_trainable(True)
            optimizer = torch.optim.AdamW(
                model.param_groups(args.backbone_lr, args.head_lr, args.weight_decay, args.layer_decay),
                fused=(device.type == "cuda"),
            )
            if args.compile and device.type == "cuda":
                run_model = torch.compile(model)
            print(
                f"[omni] Epoch {epoch}: Unfreezing DINOv3 backbone "
                f"(backbone_lr={args.backbone_lr}, head_lr={args.head_lr}, layer_decay={args.layer_decay})",
                flush=True,
            )

        # Cosine LR schedule per stage
        if not unfrozen:
            prog = (epoch - 1) / max(1, args.warmup_epochs)
            lr_mult = 0.5 * (1.0 + math.cos(math.pi * prog * 0.5))
        else:
            ft_epochs = max(1, args.epochs - args.warmup_epochs)
            ft_idx = epoch - args.warmup_epochs - 1
            lr_mult = 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * ft_idx / float(ft_epochs)))
        base_lrs = [g["lr"] for g in model.param_groups(args.backbone_lr, args.head_lr, args.weight_decay, args.layer_decay)]
        for g, blr in zip(optimizer.param_groups, base_lrs):
            g["lr"] = blr * lr_mult

        model.train()
        running: dict[str, float] = defaultdict(float)
        n_steps = 0

        for step, raw in enumerate(train_loader, 1):
            triplets = raw["triplets_u8"].to(device, non_blocking=True)
            c_xy = raw["court_xy"].to(device, non_blocking=True)
            c_vis = raw["court_vis"].to(device, non_blocking=True)
            d_box = raw["det_boxes"].to(device, non_blocking=True)
            d_lbl = raw["det_labels"].to(device, non_blocking=True)
            d_hb = raw["det_has_ball"].to(device, non_blocking=True)
            ig_b = raw["ignore_boxes"].to(device, non_blocking=True)
            ig_v = raw["ignore_valid"].to(device, non_blocking=True)
            b_xy = raw["ball_xy"].to(device, non_blocking=True)
            b_vc = raw["ball_vc"].to(device, non_blocking=True)

            p2, p1, p0, c_vis, b_vc = gpu_prepare_omni_batch(triplets, c_xy, c_vis, b_xy, b_vc, augment=True)
            cdn = build_cdn_queries(
                d_box,
                d_lbl,
                num_queries=model.config.num_queries,
                num_classes=model.config.num_det_classes,
            )

            t_hm = None
            t_sc = None
            if court_teacher is not None:
                with torch.no_grad(), torch.amp.autocast("cuda", enabled=(device.type == "cuda"), dtype=amp_dtype):
                    th = court_teacher.config.input_height
                    tw = court_teacher.config.input_width
                    p0_t = (
                        torch.nn.functional.interpolate(p0, size=(th, tw), mode="bilinear", align_corners=False)
                        if p0.shape[-2:] != (th, tw)
                        else p0
                    )
                    t_out = court_teacher(p0_t)
                    t_hm = t_out.heatmaps
                    t_sc = t_out.scores

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda"), dtype=amp_dtype):
                out = run_model(
                    p0,
                    prev_pixels_1=p1,
                    prev_pixels_2=p2,
                    dn_boxes_init=cdn["dn_boxes_init"] if cdn else None,
                    dn_labels=cdn["dn_labels_in"] if cdn else None,
                    dn_attn_mask=cdn["dn_attn_mask"] if cdn else None,
                )
                loss, l_dict = compute_omni_loss(
                    out,
                    {
                        "court_xy": c_xy,
                        "court_vis": c_vis,
                        "det_boxes": d_box,
                        "det_labels": d_lbl,
                        "det_has_ball": d_hb,
                        "ignore_boxes": ig_b,
                        "ignore_valid": ig_v,
                        "ball_xy": b_xy,
                        "ball_vc": b_vc,
                    },
                    cdn_meta=cdn,
                    famo=famo,
                    teacher_court_hm=t_hm,
                    teacher_court_scores=t_sc,
                    w_court=args.w_court,
                    w_det=args.w_det,
                    w_ball=args.w_ball,
                    w_distill=args.w_distill,
                )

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

            if famo is not None:
                famo.update([l_dict["court_total"], l_dict["det_total"], l_dict["ball_total"]])

            # Smooth warmup EMA decay so early epochs track fast
            cur_decay = min(args.ema_decay, 1.0 - 1.0 / max(10.0, float((epoch - 1) * steps_per_epoch + step)))
            _update_ema(ema_model, model, decay=cur_decay)

            for k, v in l_dict.items():
                running[k] += v
            n_steps += 1

        val_m = evaluate_omni(ema_model, val_loader, device, use_bf16=use_bf16)
        elapsed = time.perf_counter() - t0
        record: dict[str, float | int | bool] = {
            "epoch": epoch,
            "elapsed_s": round(elapsed, 1),
            "unfrozen": unfrozen,
            "lr_mult": round(lr_mult, 4),
        }
        for k, v in running.items():
            record[f"train/{k}"] = round(v / max(1, n_steps), 5)
        for k, v in val_m.items():
            record[k] = round(v, 5) if not math.isnan(v) else float("nan")

        with metrics_file.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record) + "\n")

        print(
            f"  ep {epoch:02d}/{args.epochs} ({elapsed:5.1f}s) "
            f"loss={record['train/loss_total']:.3f} "
            f"[C={record['train/court_total']:.2f} D={record['train/det_total']:.2f} B={record['train/ball_total']:.2f}] | "
            f"RF33_pck5={val_m['rf33/pck@5px']*100:4.1f}% (med={val_m['rf33/median_err_px']:4.1f}px) | "
            f"mAP50={val_m['det/mAP50']*100:4.1f}% "
            f"(P={val_m.get('det/ap50_player',0)*100:4.1f} R={val_m.get('det/ap50_referee',0)*100:4.1f} "
            f"Rim={val_m.get('det/ap50_rim',0)*100:4.1f} B={val_m.get('det/ap50_ball',0)*100:4.1f}) | "
            f"Ball@10px={val_m['ball/acc@10px']*100:4.1f}% (med={val_m['ball/med_err_px']:4.1f}px vis={val_m['ball/vis_acc']*100:4.1f}%) | "
            f"Holder@1={val_m.get('holder/top1_acc',0)*100:4.1f}%",
            flush=True,
        )

        # Save resume checkpoint every epoch
        torch.save(
            {
                "epoch": epoch,
                "model": model.state_dict(),
                "ema_model": ema_model.state_dict(),
                "best_score": max(best_score, val_m["omni/score"]),
                "metrics": record,
            },
            args.out / "latest.pt",
        )
        if val_m["omni/score"] > best_score:
            best_score = val_m["omni/score"]
            save_hf_release(ema_model, args.out / "hf_release")
            (args.out / "best_metrics.json").write_text(json.dumps(record, indent=2) + "\n")

        if args.rf33_val_dir and args.rf33_val_dir.is_dir() and (epoch % 2 == 0 or epoch == args.epochs):
            from .eval_real import eval_roboflow33_court

            rf_m = eval_roboflow33_court(ema_model, args.rf33_val_dir, device)
            print(
                f"    [zero-shot RF33] valid med={rf_m.get('rf33_valid/median_err_px', float('nan')):.2f}px "
                f"pck@5={rf_m.get('rf33_valid/pck@5px', 0.0)*100:.1f}% "
                f"pck@10={rf_m.get('rf33_valid/pck@10px', 0.0)*100:.1f}%",
                flush=True,
            )

    print(f"[omni] Training complete! Best composite score={best_score:.4f} -> {args.out / 'hf_release'}", flush=True)


if __name__ == "__main__":
    main()
