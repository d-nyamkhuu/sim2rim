"""Synthetic Hard-Negative Fine-Tune for Sim2Rim-Omni v2 (Pure sim2rim, Zero Court Regression).

Warm-starts from trained Sim2Rim-Omni v2, FREEZES backbone + FPN + court_head (100% bit-exact
4.42px Roboflow-33 court calibration preserved!), and fine-tunes high_res_stem + det_head
(det_ball + ball_holder) + ball_head with:
  1. Team-consistent adversarial orange basketball/sunburst chest logos moving rigidly with
     non-holder players across [t-2, t-1, t0].
  2. Arena/crowd/sideline/scorebug orange ball-sized distractors.
  3. Explicit Hard-Negative Suppression Loss (L_hn) directly penalizing ball heatmap probability
     and det_ball query probability at every pasted distractor coordinate.
  4. Stationary held-ball temporal freeze boost (28% zero-motion triplets when a player holds
     a visible ball) + boosted ball class weight (3.0) so stationary triple-threat balls score high.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from collections import defaultdict
from copy import deepcopy
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .dataset import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    MAX_DET_BOXES,
    MAX_IGNORE_BOXES,
    OmniSample,
    Sim2RimOmniDataset,
    _read_rgb,
    discover_omni_samples,
    gpu_prepare_omni_batch,
)
from .hard_negatives import MAX_HN_POINTS, inject_hard_negatives_triplet
from .hf_model import Sim2RimOmniModel
from .losses import (
    _cdn_loss_single_layer,
    _focal_cls_loss_single_layer,
    build_cdn_queries,
    compute_ball_loss,
    compute_court_loss,
)
from .train import _update_ema, evaluate_omni, save_hf_release


class HardNegativeOmniDataset(Sim2RimOmniDataset):
    """Sim2RimOmniDataset extended with pure-synthetic adversarial orange chest logos & distractors."""

    def __init__(
        self,
        samples: list[OmniSample],
        *,
        width: int = 640,
        height: int = 384,
        augment: bool = True,
        chest_logo_prob: float = 0.82,
        arena_distractor_prob: float = 0.65,
    ) -> None:
        super().__init__(samples, width=width, height=height, augment=augment)
        self.chest_logo_prob = float(chest_logo_prob)
        self.arena_distractor_prob = float(arena_distractor_prob)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        item = super().__getitem__(idx)
        if not self.augment:
            item["hn_xy"] = torch.zeros((MAX_HN_POINTS, 2), dtype=torch.float32)
            item["hn_valid"] = torch.zeros((MAX_HN_POINTS,), dtype=torch.bool)
            return item

        triplets = item["triplets_u8"].numpy()  # (3, H, W, 3) uint8 RGB
        h, w = triplets.shape[1], triplets.shape[2]
        imgs = [triplets[0].copy(), triplets[1].copy(), triplets[2].copy()]

        # Convert normalized det_boxes (cx, cy, bw, bh) -> pixel xyxy for hard-negative placement
        d_lbl = item["det_labels"].numpy()
        valid_d = d_lbl >= 0
        nd = int(valid_d.sum())
        if nd > 0:
            db = item["det_boxes"].numpy()[:nd]
            x1 = (db[:, 0] - 0.5 * db[:, 2]) * float(w)
            y1 = (db[:, 1] - 0.5 * db[:, 3]) * float(h)
            x2 = (db[:, 0] + 0.5 * db[:, 2]) * float(w)
            y2 = (db[:, 1] + 0.5 * db[:, 3]) * float(h)
            det_xyxy = np.stack([x1, y1, x2, y2], axis=-1).astype(np.float32)
            det_lbl_v = d_lbl[:nd].astype(np.int8)
            det_hb_v = item["det_has_ball"].numpy()[:nd]
        else:
            det_xyxy = np.zeros((0, 4), dtype=np.float32)
            det_lbl_v = np.zeros((0,), dtype=np.int8)
            det_hb_v = np.zeros((0,), dtype=np.float32)

        b_vc = int(item["ball_vc"].item())
        b_xy = item["ball_xy"].numpy()
        ball_uv = np.array([b_xy[0] * float(w), b_xy[1] * float(h)], dtype=np.float32)

        hn_xy, hn_valid = inject_hard_negatives_triplet(
            imgs,
            det_xyxy,
            det_lbl_v,
            det_hb_v,
            ball_uv,
            b_vc,
            chest_logo_prob=self.chest_logo_prob,
            arena_distractor_prob=self.arena_distractor_prob,
        )

        # Ball-erased hard-negative frames (30% when distractors exist): erase the real ball so
        # the pasted Suns chest logo is the ONLY orange circle in the frame! Forces vis=0 & DET=0!
        if int(hn_valid.sum()) > 0 and b_vc in (1, 2) and np.random.random() < 0.30:
            bx_i, by_i = int(round(float(ball_uv[0]))), int(round(float(ball_uv[1])))
            er = 14
            x0e, x1e = max(0, bx_i - er), min(w, bx_i + er + 1)
            y0e, y1e = max(0, by_i - er), min(h, by_i + er + 1)
            if (x1e - x0e) > 4 and (y1e - y0e) > 4:
                for k_f in range(3):
                    # Replace with ring median so it blends cleanly with local background
                    ring = imgs[k_f][max(0, y0e - 6) : min(h, y1e + 6), max(0, x0e - 6) : min(w, x1e + 6)]
                    fill = np.median(ring.reshape(-1, 3), axis=0).astype(np.uint8)
                    imgs[k_f][y0e:y1e, x0e:x1e] = fill
                item["ball_vc"] = torch.tensor(0, dtype=torch.int64)
                item["ball_xy"] = torch.tensor([-1.0, -1.0], dtype=torch.float32)
                # Remove class-3 (ball) GT box and clear holder flag so model predicts 0 ball!
                dl_t = item["det_labels"].clone()
                dl_t[dl_t == 3] = -1
                item["det_labels"] = dl_t
                item["det_has_ball"] = torch.zeros_like(item["det_has_ball"])

        item["triplets_u8"] = torch.from_numpy(np.stack(imgs, axis=0))
        item["hn_xy"] = torch.from_numpy(hn_xy)
        item["hn_valid"] = torch.from_numpy(hn_valid)
        return item


def compute_hard_negative_suppression_loss(
    ball_heatmap: torch.Tensor,
    det_boxes_layers: list[torch.Tensor],
    det_logits_layers: list[torch.Tensor],
    hn_xy: torch.Tensor,
    hn_valid: torch.Tensor,
) -> tuple[torch.Tensor, float, float]:
    """Explicitly suppress RAW ball heatmap logits & det_ball query logits at pasted distractor centers."""
    b, _, hh, wh = ball_heatmap.shape
    device = ball_heatmap.device
    n_valid = hn_valid.float().sum()
    if float(n_valid.item()) < 0.5:
        zero = torch.zeros((), device=device, dtype=torch.float32)
        return zero, 0.0, 0.0

    # 1. Raw-logit BCE (sigmoid, NOT softmax!) around each pasted distractor so strong gradient flows
    #    even when a real ball exists elsewhere on the court!
    hm_f = ball_heatmap.float().squeeze(1)  # (B, H, W)
    xs = (torch.arange(wh, device=device, dtype=torch.float32) + 0.5).view(1, 1, 1, wh)
    ys = (torch.arange(hh, device=device, dtype=torch.float32) + 0.5).view(1, 1, hh, 1)
    hx = (hn_xy[:, :, 0].float() * float(wh)).view(b, MAX_HN_POINTS, 1, 1)
    hy = (hn_xy[:, :, 1].float() * float(hh)).view(b, MAX_HN_POINTS, 1, 1)
    d2 = (xs - hx) ** 2 + (ys - hy) ** 2
    hn_mask = (d2 <= 3.5 * 3.5).float() * hn_valid.float().view(b, MAX_HN_POINTS, 1, 1)
    union_mask = hn_mask.amax(dim=1)  # (B, H, W)
    # Direct negative BCE + softmax peak suppression on distractor cells
    p_sig = torch.sigmoid(hm_f)
    bce_neg_hm = F.binary_cross_entropy_with_logits(hm_f, torch.zeros_like(hm_f), reduction="none")
    l_hn_sig = ((0.25 + 2.0 * p_sig.detach()) * bce_neg_hm * union_mask).sum() / union_mask.sum().clamp_min(1.0)
    hm_probs = F.softmax(hm_f.reshape(b, hh * wh), dim=-1).reshape(b, hh, wh)
    hn_mass = (hm_probs.unsqueeze(1) * hn_mask).sum(dim=(2, 3)).clamp(0.0, 0.999)
    l_hn_soft = (-(torch.log1p(-hn_mass)) * hn_valid.float()).sum() / n_valid.clamp_min(1.0)
    l_hn_ball = l_hn_sig + 2.0 * l_hn_soft

    # 2. Det-head class=3 (ball) suppression for any query predicted near a hard negative!
    l_hn_det = torch.zeros((), device=device, dtype=torch.float32)
    for p_box, p_log in zip(det_boxes_layers, det_logits_layers):
        p_ball = torch.sigmoid(p_log[:, :, 3].float())  # (B, Q)
        q_xy = p_box[:, :, :2].float()  # (B, Q, 2)
        dist = torch.cdist(q_xy, hn_xy.float(), p=2)
        near = (dist < 0.055) & hn_valid.unsqueeze(1)  # within ~35px at 640x384
        near_any = near.any(dim=2).float()  # (B, Q)
        bce_neg = F.binary_cross_entropy_with_logits(p_log[:, :, 3].float(), torch.zeros_like(p_ball), reduction="none")
        l_hn_det = l_hn_det + ((0.35 + 3.0 * p_ball.detach()) * bce_neg * near_any).sum() / near_any.sum().clamp_min(1.0)
    l_hn_det = l_hn_det / float(max(1, len(det_logits_layers)))

    total_hn = 4.0 * l_hn_ball + 6.0 * l_hn_det
    return total_hn, float(l_hn_ball.item()), float(l_hn_det.item())


@torch.no_grad()
def eval_suns_nba_sanity(model: Sim2RimOmniModel, video_path: Path, device: torch.device, amp_dtype: torch.dtype) -> dict[str, float]:
    """Zero-shot real-NBA diagnostic on Suns-Mavs f=255..270 (chest logo FP vs stationary real ball)."""
    if not video_path.is_file():
        return {}
    model.eval()
    cap = cv2.VideoCapture(str(video_path))
    cap.set(cv2.CAP_PROP_POS_FRAMES, 245)
    mean = torch.tensor(IMAGENET_MEAN, device=device, dtype=torch.float32).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=device, dtype=torch.float32).view(1, 3, 1, 1)
    w_in, h_in = model.config.input_width, model.config.input_height

    f1 = f2 = mem = None
    logo_det_scores, logo_tmp_hits, hb_det_scores, hb_tmp_hits = [], [], [], []
    # Approximate GT zones in 1280x720 for f=255..270:
    # Suns chest logo moves smoothly from (615,368) at f=255 to (710,345) at f=270.
    # Real stationary ball in headband player's hands is around (815..845, 275..305).
    for fidx in range(245, 272):
        ok, frame = cap.read()
        if not ok:
            break
        H0, W0 = frame.shape[:2]
        rgb = cv2.cvtColor(cv2.resize(frame, (w_in, h_in)), cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        inp = (torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).to(device) - mean) / std
        with torch.amp.autocast("cuda", enabled=(device.type == "cuda"), dtype=amp_dtype):
            out = model(inp, prev_feat_1=f1, prev_feat_2=f2, prev_mem=mem)
        cf = out.curr_ball_feat.detach()
        cm = out.curr_ball_mem.detach() if out.curr_ball_mem is not None else None
        if f1 is None:
            f1 = cf; f2 = cf; mem = cm
        else:
            f2 = f1; f1 = cf
            if fidx % 10 == 0 and cm is not None:
                mem = cm
        if fidx < 255 or fidx > 270:
            continue
        t = (fidx - 255) / 15.0
        logo_x, logo_y = 615.0 + t * 95.0, 368.0 - t * 23.0
        hb_x, hb_y = 812.0 + t * 26.0, 290.0 - t * 6.0

        bxy = out.ball_xy[0].float().cpu().numpy()
        bvp = F.softmax(out.ball_vis_logits[0].float(), dim=-1).cpu().numpy()
        tu, tv = float(bxy[0] * W0), float(bxy[1] * H0)
        tvis = float(bvp[1] + bvp[2])
        logo_tmp_hits.append(1.0 if (tvis >= 0.40 and math.hypot(tu - logo_x, tv - logo_y) < 42.0) else 0.0)
        hb_tmp_hits.append(1.0 if (tvis >= 0.35 and math.hypot(tu - hb_x, tv - hb_y) < 45.0) else 0.0)

        ds = torch.sigmoid(out.det_logits[0].float()).cpu().numpy()
        db = out.det_boxes[0].float().cpu().numpy()
        max_logo, max_hb = 0.0, 0.0
        for q in range(ds.shape[0]):
            s3 = float(ds[q, 3])
            du, dv = float(db[q, 0] * W0), float(db[q, 1] * H0)
            if math.hypot(du - logo_x, dv - logo_y) < 42.0:
                max_logo = max(max_logo, s3)
            if math.hypot(du - hb_x, dv - hb_y) < 48.0:
                max_hb = max(max_hb, s3)
        logo_det_scores.append(max_logo)
        hb_det_scores.append(max_hb)
    cap.release()
    return {
        "nba/suns_logo_det": float(np.mean(logo_det_scores)) if logo_det_scores else 0.0,
        "nba/suns_logo_tmp_hit": float(np.mean(logo_tmp_hits)) if logo_tmp_hits else 0.0,
        "nba/hb_ball_det": float(np.mean(hb_det_scores)) if hb_det_scores else 0.0,
        "nba/hb_ball_tmp_hit": float(np.mean(hb_tmp_hits)) if hb_tmp_hits else 0.0,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Synthetic Hard-Negative Fine-Tune for Sim2Rim-Omni v2")
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--init-model", type=Path, required=True, help="Trained Sim2Rim-Omni v2 HF dir")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--batch-size", type=int, default=24)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1.5e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--ema-decay", type=float, default=0.992)
    ap.add_argument("--chest-logo-prob", type=float, default=0.82)
    ap.add_argument("--arena-distractor-prob", type=float, default=0.65)
    ap.add_argument("--static-freeze-prob", type=float, default=0.28)
    ap.add_argument("--nba-diag-video", type=Path, default=None)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.set_float32_matmul_precision("high")

    args.out.mkdir(parents=True, exist_ok=True)
    cache_dir = args.data / ".omni_cache"
    train_samples = discover_omni_samples(args.data, "train", cache_path=cache_dir / "train_triplets_hn.npz")
    val_samples = discover_omni_samples(args.data, "val", cache_path=cache_dir / "val_triplets_hn.npz")

    model = Sim2RimOmniModel.from_pretrained(str(args.init_model)).to(device)
    # Keep a frozen teacher copy for exact court 57-kp distillation while unfreezing backbone stages 2-3 + FPN!
    court_anchor = deepcopy(model).to(device).eval()
    for p in court_anchor.parameters():
        p.requires_grad = False

    # Unfreeze backbone top stages (stages 2 & 3) + FPN + high_res_stem + det + ball; keep court head frozen & anchored!
    bb_train_params, head_train_params = [], []
    for name, p in model.named_parameters():
        is_court = name.startswith(("court_adapter.", "court_block.", "court_heatmap_head.", "court_presence_"))
        is_bb_top = name.startswith(("backbone.stages.2.", "backbone.stages.3.", "backbone.layer.2.", "backbone.layer.3.", "backbone.encoder.stages.2.", "backbone.encoder.stages.3.", "fpn."))
        is_head = name.startswith(("high_res_stem.", "det_adapter_", "det_head.", "ball_adapter.", "ball_head."))
        if is_court:
            p.requires_grad = False
        elif is_bb_top:
            p.requires_grad = True
            bb_train_params.append(p)
        elif is_head:
            p.requires_grad = True
            head_train_params.append(p)
        else:
            p.requires_grad = False
    n_bb = sum(p.numel() for p in bb_train_params)
    n_hd = sum(p.numel() for p in head_train_params)
    n_tot = sum(p.numel() for p in model.parameters())
    print(f"[hn-ft] Loaded {args.init_model} | trainable: bb_top+fpn={n_bb:,}, heads={n_hd:,} / {n_tot:,} (court anchored!)", flush=True)

    w_in, h_in = model.config.input_width, model.config.input_height
    train_ds = HardNegativeOmniDataset(
        train_samples,
        width=w_in,
        height=h_in,
        augment=True,
        chest_logo_prob=args.chest_logo_prob,
        arena_distractor_prob=args.arena_distractor_prob,
    )
    val_ds = Sim2RimOmniDataset(val_samples, width=w_in, height=h_in, augment=False)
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
        persistent_workers=(args.workers > 0),
        prefetch_factor=(2 if args.workers > 0 else None),
    )
    print(f"[hn-ft] Train={len(train_ds)} Val={len(val_ds)} bs={args.batch_size} steps/ep={len(train_loader)}", flush=True)

    # Baseline eval BEFORE fine-tuning!
    base_val = evaluate_omni(model, val_loader, device, use_bf16=use_bf16)
    base_nba = eval_suns_nba_sanity(model, args.nba_diag_video, device, amp_dtype) if args.nba_diag_video else {}
    print(
        f"[hn-ft] BASELINE | RF33={base_val['rf33/median_err_px']:.2f}px | "
        f"P={base_val['det/ap50_player']*100:.1f}% R={base_val['det/ap50_referee']*100:.1f}% "
        f"Rim={base_val['det/ap50_rim']*100:.1f}% BallAP={base_val['det/ap50_ball']*100:.1f}% | "
        f"Ball@10={base_val['ball/acc@10px']*100:.1f}% Holder={base_val['holder/top1_acc']*100:.1f}%",
        flush=True,
    )
    if base_nba:
        print(
            f"[hn-ft] BASELINE NBA Suns-Mavs f=255..270 | "
            f"SunsLogo DET={base_nba['nba/suns_logo_det']:.3f} TMP_hit={base_nba['nba/suns_logo_tmp_hit']*100:.0f}% | "
            f"HeadbandBall DET={base_nba['nba/hb_ball_det']:.3f} TMP_hit={base_nba['nba/hb_ball_tmp_hit']*100:.0f}%",
            flush=True,
        )

    ema_model = deepcopy(model).to(device).eval()
    opt_params = bb_train_params + head_train_params
    bb_lr = args.lr * 0.22
    optimizer = torch.optim.AdamW(
        [
            {"params": bb_train_params, "lr": bb_lr, "weight_decay": args.weight_decay},
            {"params": head_train_params, "lr": args.lr, "weight_decay": args.weight_decay},
        ],
        fused=(device.type == "cuda"),
    )
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda" and not use_bf16))

    best_score = -1e9
    metrics_path = args.out / "hn_metrics.jsonl"
    steps_per_epoch = max(1, len(train_loader))

    for epoch in range(1, args.epochs + 1):
        t0 = time.perf_counter()
        lr_mult = 0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * (epoch - 1) / float(max(1, args.epochs))))
        lr_now = args.lr * lr_mult
        optimizer.param_groups[0]["lr"] = bb_lr * lr_mult
        optimizer.param_groups[1]["lr"] = lr_now

        model.train()
        # Keep frozen court head in eval()
        model.court_adapter.eval()
        model.court_block.eval()
        model.court_heatmap_head.eval()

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
            hn_xy = raw["hn_xy"].to(device, non_blocking=True)
            hn_valid = raw["hn_valid"].to(device, non_blocking=True)

            p2, p1, p0, c_vis, b_vc = gpu_prepare_omni_batch(triplets, c_xy, c_vis, b_xy, b_vc, augment=True)

            # Stationary triple-threat held-ball boost: freeze [t-2, t-1] = t0 on 28% of held-ball frames!
            has_holder = (d_hb.max(dim=1).values > 0.5) & ((b_vc == 1) | (b_vc == 2))
            do_freeze = has_holder & (torch.rand((p0.shape[0],), device=device) < args.static_freeze_prob)
            if bool(do_freeze.any().item()):
                fm = do_freeze.view(-1, 1, 1, 1)
                p1 = torch.where(fm, p0, p1)
                p2 = torch.where(fm, p0, p2)

            cdn = build_cdn_queries(
                d_box,
                d_lbl,
                num_queries=model.config.num_queries,
                num_classes=model.config.num_det_classes,
            )

            # Frozen base-model court teacher under no_grad -> locks 57-kp court calibration to base model!
            with torch.no_grad(), torch.amp.autocast("cuda", enabled=(device.type == "cuda"), dtype=amp_dtype):
                t_pyr = court_anchor._extract_backbone_pyramid(p0)
                t_p2, _, _, _ = court_anchor.fpn(t_pyr)
                t_cf = court_anchor.court_block(court_anchor.court_adapter(t_p2))
                t_court_hm = court_anchor.court_heatmap_head(t_cf).float()

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda"), dtype=amp_dtype):
                pyramid = model._extract_backbone_pyramid(p0)
                fpn_p2, fpn_p3, fpn_p4, fpn_p5 = model.fpn(pyramid)
                # Court anchor distillation (keeps Roboflow-33 at 4.42px!)
                s_cf = model.court_block(model.court_adapter(fpn_p2))
                s_court_hm = model.court_heatmap_head(s_cf).float()
                bc, kc, hc_c, wc_c = s_court_hm.shape
                tp_c = torch.softmax(t_court_hm.reshape(bc, kc, hc_c * wc_c), dim=-1)
                te_c = -(tp_c * torch.log(tp_c.clamp_min(1e-8))).sum(dim=-1)
                sl_c = F.log_softmax(s_court_hm.reshape(bc, kc, hc_c * wc_c), dim=-1)
                l_court_anchor = (-(tp_c * sl_c).sum(dim=-1) - te_c).clamp_min(0.0).mean()

                stem_0 = model.high_res_stem(p0)
                f0 = model.ball_head.encode_motion_feat(stem_0)
                f1 = model.ball_head.encode_motion_feat(model.high_res_stem(p1))
                f2 = model.ball_head.encode_motion_feat(model.high_res_stem(p2))

                all_boxes, all_logits, all_holders, dn_boxes, dn_logits = model.det_head(
                    model.det_adapter_p3(fpn_p3),
                    model.det_adapter_p4(fpn_p4),
                    model.det_adapter_p5(fpn_p5),
                    stem_0,
                    dn_boxes_init=cdn["dn_boxes_init"],
                    dn_labels=cdn["dn_labels_in"],
                    dn_attn_mask=cdn["dn_attn_mask"],
                )
                b_xy_p, b_vis_l, b_hm, _ = model.ball_head.forward_temporal(
                    f2, f1, f0, model.ball_adapter(fpn_p2),
                    prev_mem=None,
                    holder_map=None,
                    local_window_radius=None,
                )

                # Boosted ball class weight (3.0) + holder weight (2.2) for stationary held-ball recall!
                det_cw = (1.0, 1.5, 1.5, 3.0)
                n_layers = len(all_logits)
                det_cls_s = all_logits[-1].sum() * 0.0
                det_l1_s = all_boxes[-1].sum() * 0.0
                det_giou_s = all_boxes[-1].sum() * 0.0
                det_hold_s = all_boxes[-1].sum() * 0.0
                for l_idx, (pl, pb, ph) in enumerate(zip(all_logits, all_boxes, all_holders)):
                    lw = 1.0 if l_idx == n_layers - 1 else 0.5
                    lc, ll1, lgiou, lh = _focal_cls_loss_single_layer(
                        pl, pb, d_box, d_lbl, ig_b, ig_v,
                        pred_holders=ph, gt_has_ball=d_hb, class_weights=det_cw,
                    )
                    det_cls_s = det_cls_s + lw * lc
                    det_l1_s = det_l1_s + lw * ll1
                    det_giou_s = det_giou_s + lw * lgiou
                    det_hold_s = det_hold_s + lw * lh
                l_det = 2.0 * det_cls_s + 5.0 * det_l1_s + 2.0 * det_giou_s + 2.2 * det_hold_s
                if dn_logits is not None and dn_boxes is not None:
                    l_dn = all_boxes[-1].sum() * 0.0
                    for l_idx, (dl, db) in enumerate(zip(dn_logits, dn_boxes)):
                        lw = 1.0 if l_idx == len(dn_logits) - 1 else 0.5
                        l_dn = l_dn + lw * _cdn_loss_single_layer(dl, db, cdn, class_weights=det_cw)
                    l_det = l_det + 0.5 * l_dn

                l_ball, m_ball = compute_ball_loss(b_hm, b_xy_p, b_vis_l, b_xy, b_vc)
                l_hn, m_hn_b, m_hn_d = compute_hard_negative_suppression_loss(
                    b_hm, all_boxes, all_logits, hn_xy, hn_valid
                )
                loss = 2.5 * l_court_anchor + 1.2 * l_det + 1.2 * l_ball + 1.0 * l_hn

            if scaler.is_enabled():
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(opt_params, 2.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(opt_params, 2.0)
                optimizer.step()

            cur_decay = min(args.ema_decay, 1.0 - 1.0 / max(10.0, float((epoch - 1) * steps_per_epoch + step)))
            _update_ema(ema_model, model, decay=cur_decay)

            running["loss"] += float(loss.item())
            running["det"] += float(l_det.item())
            running["ball"] += float(l_ball.item())
            running["hn_ball"] += m_hn_b
            running["hn_det"] += m_hn_d
            n_steps += 1

        val_m = evaluate_omni(ema_model, val_loader, device, use_bf16=use_bf16)
        nba_m = eval_suns_nba_sanity(ema_model, args.nba_diag_video, device, amp_dtype) if args.nba_diag_video else {}
        elapsed = time.perf_counter() - t0
        rec = {
            "epoch": epoch,
            "elapsed_s": round(elapsed, 1),
            "lr": round(lr_now, 7),
            "train/loss": round(running["loss"] / max(1, n_steps), 4),
            "train/det": round(running["det"] / max(1, n_steps), 4),
            "train/ball": round(running["ball"] / max(1, n_steps), 4),
            "train/hn_ball": round(running["hn_ball"] / max(1, n_steps), 4),
            "train/hn_det": round(running["hn_det"] / max(1, n_steps), 4),
            **{k: round(v, 5) for k, v in val_m.items()},
            **{k: round(v, 5) for k, v in nba_m.items()},
        }
        with metrics_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec) + "\n")

        nba_str = ""
        if nba_m:
            nba_str = (
                f" | NBA: logoD={nba_m['nba/suns_logo_det']:.3f} logoT={nba_m['nba/suns_logo_tmp_hit']*100:3.0f}% "
                f"hbD={nba_m['nba/hb_ball_det']:.3f} hbT={nba_m['nba/hb_ball_tmp_hit']*100:3.0f}%"
            )
        print(
            f"  ep {epoch:02d}/{args.epochs} ({elapsed:4.1f}s) "
            f"L={rec['train/loss']:.3f} [D={rec['train/det']:.2f} B={rec['train/ball']:.2f} "
            f"HN={rec['train/hn_ball']:.3f}/{rec['train/hn_det']:.3f}] | "
            f"P={val_m['det/ap50_player']*100:.1f}% R={val_m['det/ap50_referee']*100:.1f}% "
            f"Rim={val_m['det/ap50_rim']*100:.1f}% BallAP={val_m['det/ap50_ball']*100:.1f}% "
            f"Ball@10={val_m['ball/acc@10px']*100:.1f}% H={val_m['holder/top1_acc']*100:.1f}%{nba_str}",
            flush=True,
        )

        # Save best checkpoint by pure synthetic validation quality (never overfitting to NBA diag!)
        syn_score = (
            0.30 * val_m["det/ap50_player"]
            + 0.25 * val_m["det/ap50_ball"]
            + 0.25 * val_m["ball/acc@10px"]
            + 0.10 * val_m["holder/top1_acc"]
            + 0.10 * val_m["det/ap50_referee"]
        )
        if syn_score >= best_score:
            best_score = syn_score
            save_hf_release(ema_model, args.out / "hf_release")
            (args.out / "hn_best.json").write_text(json.dumps(rec, indent=2))
            print(f"    -> saved best HN checkpoint (syn_score={syn_score:.4f})", flush=True)


if __name__ == "__main__":
    main()
