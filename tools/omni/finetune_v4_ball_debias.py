"""Color-Debiased Ball + Rim-Negative Fine-Tune for Sim2Rim-Omni v4 (Stage 1 + Phase B).

Directly eliminates the measured bright-orange color shortcut (Sim2Rim ball S=204 vs.
real NBA brown leather S=25..126 vs. Celtics orange rim S=224 / scorebug S=246):
  1. Global low-saturation & pure grayscale augmentation (40% of triplets: 15% grayscale,
     25% sat in [0.08, 0.45]) so ball/holder/temporal heads rely on shape, player hands,
     and motion rather than bright-orange pixels.
  2. Local realistic NBA brown-leather ball desaturation + darkening (65% of visible-ball
     triplets) + GPU H.264 4:2:0 chroma subsampling (50% of triplets).
  3. Explicit Rim-as-Hard-Negative loss (`L_rim_hn`) on both `ball_head` heatmap and
     `det_ball` queries whenever the real ball is >28px from any GT rim, paired with
     rim saturation boost (`S * 1.35`) so bright orange rims are NEVER detected as balls.
  4. Out-of-court stands/crowd neon-orange distractor & non-holder flat graphic negative
     loss (`L_dist_hn`) WITHOUT pasting real basketball crops (preserving held-ball recall).
  5. Integrated Phase B ConvGRU refresh using the EXACT SAME color-debiasing + rim-HN
     supervision so the recurrent memory never re-acquires rim or logo locks.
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
    OmniSample,
    Sim2RimOmniDataset,
    Sim2RimOmniSequenceDataset,
    discover_omni_samples,
    gpu_prepare_omni_batch,
    gpu_prepare_omni_sequence_batch,
)
from .hf_model import Sim2RimOmniModel
from .hf_model.modeling_sim2rim_omni import _splat_holder_map
from .losses import (
    _cdn_loss_single_layer,
    _focal_cls_loss_single_layer,
    build_cdn_queries,
    compute_ball_loss,
)
from .train import _update_ema, evaluate_omni, save_hf_release
from .train_ball_memory import _compute_phase_b_ball_loss, _extract_frozen_step_inputs, evaluate_ball_memory


def _apply_420_chroma_subsample(x: torch.Tensor) -> torch.Tensor:
    """Simulate real YouTube/TV H.264 4:2:0 chroma subsampling on (N, 3, H, W) in [0, 1]."""
    r, g, b = x[:, 0:1], x[:, 1:2], x[:, 2:3]
    y = 0.299 * r + 0.587 * g + 0.114 * b
    cb = -0.168736 * r - 0.331264 * g + 0.5 * b
    cr = 0.5 * r - 0.418688 * g - 0.081312 * b
    chroma = torch.cat([cb, cr], dim=1)
    h, w = x.shape[-2], x.shape[-1]
    c_half = F.avg_pool2d(chroma, kernel_size=2, stride=2)
    c_up = F.interpolate(c_half, size=(h, w), mode="bilinear", align_corners=False)
    cb_u, cr_u = c_up[:, 0:1], c_up[:, 1:2]
    r2 = y + 1.402 * cr_u
    g2 = y - 0.344136 * cb_u - 0.714136 * cr_u
    b2 = y + 1.772 * cb_u
    return torch.cat([r2, g2, b2], dim=1).clamp_(0.0, 1.0)


def apply_color_debias_gpu(
    p2: torch.Tensor,
    p1: torch.Tensor,
    p0: torch.Tensor,
    ball_xy: torch.Tensor,
    ball_vc: torch.Tensor,
    det_boxes: torch.Tensor,
    det_labels: torch.Tensor,
    det_has_ball: torch.Tensor,
    court_xy: torch.Tensor,
    court_vis: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Apply color-debiasing directly in normalized ImageNet tensor space (fast, pure GPU).

    Returns:
      p2, p1, p0: modified normalized tensors
      rim_xy:  (B, 4, 2) normalized rim centers that are >=28px away from GT ball
      rim_val: (B, 4) bool mask
      dist_xy: (B, 6, 2) normalized synthetic orange distractor centers (stands + non-holder chests)
      dist_val:(B, 6) bool mask
    """
    device = p0.device
    dtype = p0.dtype
    b, _, h, w = p0.shape
    mean = torch.tensor(IMAGENET_MEAN, device=device, dtype=dtype).view(1, 1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=device, dtype=dtype).view(1, 1, 3, 1, 1)

    # Unnormalize to [0, 1] RGB: (B, 3, 3, H, W)
    x = (torch.stack([p2, p1, p0], dim=1) * std + mean).clamp_(0.0, 1.0)

    # 1. Global heavy desaturation / pure grayscale (40% of batch: 15% gray, 25% low-sat)
    u_sat = torch.rand((b, 1, 1, 1, 1), device=device)
    sat = torch.ones((b, 1, 1, 1, 1), device=device, dtype=dtype)
    low_sat = torch.empty((b, 1, 1, 1, 1), device=device, dtype=dtype).uniform_(0.08, 0.45)
    sat = torch.where(u_sat < 0.15, torch.zeros_like(sat), torch.where(u_sat < 0.40, low_sat, sat))
    luma = 0.299 * x[:, :, 0:1] + 0.587 * x[:, :, 1:2] + 0.114 * x[:, :, 2:3]
    x = (luma + (x - luma) * sat).clamp_(0.0, 1.0)

    gx = torch.linspace(0.0, 1.0, w, device=device, dtype=torch.float32).view(1, 1, 1, 1, w)
    gy = torch.linspace(0.0, 1.0, h, device=device, dtype=torch.float32).view(1, 1, 1, h, 1)

    # 2. Local realistic NBA muted brown-leather ball jitter (65% of visible-ball frames)
    ball_vis = (ball_vc == 1) | (ball_vc == 2)
    do_ball_mute = ball_vis & (torch.rand((b,), device=device) < 0.65)
    if bool(do_ball_mute.any().item()):
        bx = ball_xy[:, 0].view(b, 1, 1, 1, 1)
        by = ball_xy[:, 1].view(b, 1, 1, 1, 1)
        # Soft Gaussian around ball (radius ~18px in 640x384 so it covers slight t-2..t0 motion)
        sig_x = 18.0 / float(w)
        sig_y = 18.0 / float(h)
        g_ball = torch.exp(-0.5 * (((gx - bx) / sig_x) ** 2 + ((gy - by) / sig_y) ** 2)).to(dtype)
        g_ball = g_ball * do_ball_mute.view(b, 1, 1, 1, 1).to(dtype)
        b_sat = torch.empty((b, 1, 1, 1, 1), device=device, dtype=dtype).uniform_(0.15, 0.62)
        b_val = torch.empty((b, 1, 1, 1, 1), device=device, dtype=dtype).uniform_(0.58, 0.92)
        luma_b = 0.299 * x[:, :, 0:1] + 0.587 * x[:, :, 1:2] + 0.114 * x[:, :, 2:3]
        muted = ((luma_b + (x - luma_b) * b_sat) * b_val).clamp_(0.0, 1.0)
        x = (x * (1.0 - g_ball) + muted * g_ball).clamp_(0.0, 1.0)

    # 3. Extract GT rim negative coordinates (>= 28px away from GT ball) + boost rim orange saturation
    max_rims = 4
    rim_xy = torch.zeros((b, max_rims, 2), device=device, dtype=torch.float32)
    rim_val = torch.zeros((b, max_rims), device=device, dtype=torch.bool)
    max_dist = 6
    dist_xy = torch.zeros((b, max_dist, 2), device=device, dtype=torch.float32)
    dist_val = torch.zeros((b, max_dist), device=device, dtype=torch.bool)

    rim_boost_mask = torch.zeros((b, 1, 1, h, w), device=device, dtype=dtype)
    dist_paint = torch.zeros((b, 1, 3, h, w), device=device, dtype=dtype)
    dist_alpha = torch.zeros((b, 1, 1, h, w), device=device, dtype=dtype)

    bx_px = ball_xy[:, 0] * float(w)
    by_px = ball_xy[:, 1] * float(h)
    do_rim_boost = torch.rand((b,), device=device) < 0.55
    do_dist = torch.rand((b,), device=device) < 0.50

    # Vectorize-friendly small per-sample loop over at most 4 rims & 4 distractors
    det_lbl_cpu = det_labels.detach().cpu().numpy()
    det_box_cpu = det_boxes.detach().cpu().numpy()
    det_hb_cpu = det_has_ball.detach().cpu().numpy()
    bxy_cpu = ball_xy.detach().cpu().numpy()
    bvc_cpu = ball_vc.detach().cpu().numpy()
    cxy_cpu = court_xy.detach().cpu().numpy()
    cvis_cpu = court_vis.detach().cpu().numpy()

    for bi in range(b):
        has_b = bvc_cpu[bi] in (1, 2, 3)
        bux, buy = float(bxy_cpu[bi, 0]) * w, float(bxy_cpu[bi, 1]) * h
        # Rims
        rc = 0
        for qi in range(det_lbl_cpu.shape[1]):
            if det_lbl_cpu[bi, qi] != 2:
                continue
            rx, ry = float(det_box_cpu[bi, qi, 0]), float(det_box_cpu[bi, qi, 1])
            if has_b and math.hypot(rx * w - bux, ry * h - buy) < 28.0:
                continue
            if rc < max_rims:
                rim_xy[bi, rc, 0] = rx
                rim_xy[bi, rc, 1] = ry
                rim_val[bi, rc] = True
                rc += 1
                if bool(do_rim_boost[bi].item()):
                    rr_x, rr_y = 14.0 / w, 12.0 / h
                    m_r = torch.exp(-0.5 * (((gx[0, 0, 0] - rx) / rr_x) ** 2 + ((gy[0, 0, 0] - ry) / rr_y) ** 2)).to(dtype)
                    rim_boost_mask[bi, 0, 0] = torch.maximum(rim_boost_mask[bi, 0, 0], m_r)

        if not bool(do_dist[bi].item()):
            continue

        # Distractors: 1-2 flat neon-orange blobs in stands (above court) + 1-2 flat orange chest patches on non-holders
        dc = 0
        vis_k = cvis_cpu[bi] > 0
        top_court_y = float(cxy_cpu[bi, vis_k, 1].min()) if vis_k.any() else 0.30
        if top_court_y > 0.08:
            n_stands = 2
            for _ in range(n_stands):
                if dc >= max_dist:
                    break
                sx = float(np.random.uniform(0.06, 0.94))
                sy = float(np.random.uniform(0.04, max(0.06, top_court_y - 0.03)))
                if has_b and math.hypot(sx * w - bux, sy * h - buy) < 36.0:
                    continue
                dist_xy[bi, dc, 0] = sx
                dist_xy[bi, dc, 1] = sy
                dist_val[bi, dc] = True
                dc += 1
                rad_x = float(np.random.uniform(5.0, 10.0)) / w
                rad_y = float(np.random.uniform(5.0, 10.0)) / h
                d2 = ((gx[0, 0, 0] - sx) / rad_x) ** 2 + ((gy[0, 0, 0] - sy) / rad_y) ** 2
                mask_d = (d2 <= 1.0).to(dtype) * float(np.random.uniform(0.75, 0.95))
                orange = torch.tensor(
                    [float(np.random.uniform(0.82, 0.98)), float(np.random.uniform(0.28, 0.48)), float(np.random.uniform(0.04, 0.14))],
                    device=device, dtype=dtype,
                ).view(3, 1, 1)
                dist_paint[bi, 0] = torch.where(mask_d > dist_alpha[bi, 0, 0], orange, dist_paint[bi, 0])
                dist_alpha[bi, 0, 0] = torch.maximum(dist_alpha[bi, 0, 0], mask_d)

        # Non-holder players: circular basketball-like orange chest logos (Phoenix Suns / Hawks style!) on strictly non-holders >42px from ball
        non_holders = []
        for qi in range(det_lbl_cpu.shape[1]):
            if det_lbl_cpu[bi, qi] == 0 and det_hb_cpu[bi, qi] < 0.5:
                px, py, pw, ph = [float(v) for v in det_box_cpu[bi, qi]]
                cy_chest = py - 0.14 * ph
                if has_b and math.hypot(px * w - bux, cy_chest * h - buy) < 42.0:
                    continue
                if ph * h >= 30.0:
                    non_holders.append((px, cy_chest, pw, ph))
        np.random.shuffle(non_holders)
        for px, cy_chest, pw, ph in non_holders[:3]:
            if dc >= max_dist:
                break
            dist_xy[bi, dc, 0] = px
            dist_xy[bi, dc, 1] = cy_chest
            dist_val[bi, dc] = True
            dc += 1
            # Circular ball-sized chest logo (~5-9px radius) with 3D shading + dark seam cross (mimics Suns chest sunburst/ball logo!)
            rad_px = float(np.random.uniform(4.5, 9.0))
            rad_x = rad_px / w
            rad_y = rad_px / h
            nx_d = (gx[0, 0, 0] - px) / rad_x
            ny_d = (gy[0, 0, 0] - cy_chest) / rad_y
            d2 = nx_d * nx_d + ny_d * ny_d
            mask_d = (d2 <= 1.0).to(dtype) * float(np.random.uniform(0.75, 0.96))
            shade = (1.0 - 0.35 * d2.clamp(0.0, 1.0)).to(dtype)
            seam = (((nx_d.abs() < 0.16) | (ny_d.abs() < 0.16)) & (d2 <= 0.92)).to(dtype)
            base_org = torch.tensor(
                [float(np.random.uniform(0.78, 0.98)), float(np.random.uniform(0.26, 0.48)), float(np.random.uniform(0.04, 0.15))],
                device=device, dtype=dtype,
            ).view(3, 1, 1)
            logo_rgb = (base_org * shade.unsqueeze(0) * (1.0 - 0.55 * seam.unsqueeze(0))).clamp_(0.0, 1.0)
            dist_paint[bi, 0] = torch.where(mask_d > dist_alpha[bi, 0, 0], logo_rgb, dist_paint[bi, 0])
            dist_alpha[bi, 0, 0] = torch.maximum(dist_alpha[bi, 0, 0], mask_d)

    # Apply rim saturation boost (makes orange rim even brighter than muted leather ball!)
    if bool((rim_boost_mask > 0.01).any().item()):
        luma_r = 0.299 * x[:, :, 0:1] + 0.587 * x[:, :, 1:2] + 0.114 * x[:, :, 2:3]
        boosted = (luma_r + (x - luma_r) * 1.38).clamp_(0.0, 1.0)
        x = (x * (1.0 - rim_boost_mask) + boosted * rim_boost_mask).clamp_(0.0, 1.0)

    # Apply flat neon-orange distractors consistently across all 3 triplet frames
    if bool((dist_alpha > 0.01).any().item()):
        x = (x * (1.0 - dist_alpha) + dist_paint * dist_alpha).clamp_(0.0, 1.0)

    # 4. Simulate YouTube/TV H.264 4:2:0 chroma subsampling on 50% of triplets
    do_420 = (torch.rand((b, 1, 1, 1, 1), device=device) < 0.50).to(dtype)
    if bool(do_420.any().item()):
        x_420 = _apply_420_chroma_subsample(x.reshape(b * 3, 3, h, w)).reshape(b, 3, 3, h, w)
        x = x * (1.0 - do_420) + x_420 * do_420

    # Re-normalize
    x = (x - mean) / std
    return x[:, 0], x[:, 1], x[:, 2], rim_xy, rim_val, dist_xy, dist_val


def compute_spatial_hn_loss(
    ball_hm: torch.Tensor,
    all_boxes: list[torch.Tensor] | None,
    all_logits: list[torch.Tensor] | None,
    hn_xy: torch.Tensor,
    hn_valid: torch.Tensor,
    *,
    patch_rad_hm: int = 3,
    det_rad_norm: float = 0.042,
) -> tuple[torch.Tensor, float, float]:
    """Suppress both ball_head heatmap AND det_ball query logits at hard-negative coords (rims/distractors)."""
    device = ball_hm.device
    if not bool(hn_valid.any().item()):
        z = ball_hm.sum() * 0.0
        return z, 0.0, 0.0

    hm_f = ball_hm.float()
    b, _, hh, wh = hm_f.shape
    rad_hm = patch_rad_hm * 2 if wh >= 240 else patch_rad_hm
    # Ball heatmap probabilities (softmax over spatial map)
    probs = torch.softmax(hm_f.reshape(b, hh * wh), dim=-1).reshape(b, hh, wh)

    hm_losses = []
    for bi in range(b):
        v_idx = torch.nonzero(hn_valid[bi], as_tuple=False).squeeze(-1)
        if v_idx.numel() == 0:
            continue
        for k in v_idx.tolist():
            cx = int(round(float(hn_xy[bi, k, 0].item()) * float(wh)))
            cy = int(round(float(hn_xy[bi, k, 1].item()) * float(hh)))
            x0, x1 = max(0, cx - rad_hm), min(wh, cx + rad_hm + 1)
            y0, y1 = max(0, cy - rad_hm), min(hh, cy + rad_hm + 1)
            if x1 > x0 and y1 > y0:
                p_mass = probs[bi, y0:y1, x0:x1].sum().clamp(0.0, 0.9999)
                hm_losses.append(-torch.log(1.0 - p_mass))

    l_hm = torch.stack(hm_losses).mean() if hm_losses else (ball_hm.sum() * 0.0)

    l_det = ball_hm.sum() * 0.0
    if all_boxes is not None and all_logits is not None:
        det_losses = []
        for pb, pl in zip(all_boxes[-2:], all_logits[-2:]):
            # pb: (B, Q, 4) cx,cy,w,h ; pl: (B, Q, 4) -> ball is class 3
            pred_xy = pb[..., :2].float()  # (B, Q, 2)
            ball_logits = pl[..., 3].float()  # (B, Q)
            # Distance from every query to every valid hn_xy: (B, Q, K)
            diff = pred_xy.unsqueeze(2) - hn_xy.unsqueeze(1)
            dist = torch.sqrt((diff ** 2).sum(dim=-1) + 1e-8)
            near = (dist < det_rad_norm) & hn_valid.unsqueeze(1)
            hit_q = near.any(dim=-1)  # (B, Q)
            if bool(hit_q.any().item()):
                # Focal-weighted BCE pushing ball logit toward 0 at rims / distractors
                sel_l = ball_logits[hit_q]
                sel_p = torch.sigmoid(sel_l)
                bce = F.binary_cross_entropy_with_logits(sel_l, torch.zeros_like(sel_l), reduction="none")
                det_losses.append(((sel_p ** 1.5 + 0.15) * bce).mean())
        if det_losses:
            l_det = torch.stack(det_losses).mean()

    return l_hm + 1.5 * l_det, float(l_hm.item()), float(l_det.item())


@torch.no_grad()
def eval_real_nba_ball_audit(
    model: Sim2RimOmniModel,
    suns_video: Path | None,
    celtics_video: Path | None,
    device: torch.device,
    amp_dtype: torch.dtype,
) -> dict[str, float]:
    """Direct real-NBA audit measuring BOTH false positives (rim, Suns logo) AND real ball recall."""
    was_training = model.training
    model.eval()
    out: dict[str, float] = {}
    mean = torch.tensor(IMAGENET_MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=device).view(1, 3, 1, 1)

    def _run_seq(vpath: Path, start_f: int, end_f: int):
        cap = cv2.VideoCapture(str(vpath))
        frs = []
        for _ in range(end_f + 1):
            ok, f = cap.read()
            if not ok:
                break
            frs.append(f)
        cap.release()
        w_in, h_in = int(model.config.input_width), int(model.config.input_height)
        prev_mem = None
        f1 = f2 = None
        x1 = x2 = None
        recs = []
        loop_start = max(0, start_f - 12)
        for step_idx, fi in enumerate(range(loop_start, min(end_f + 1, len(frs)))):
            rgb = cv2.cvtColor(cv2.resize(frs[fi], (w_in, h_in), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
            x0 = (torch.from_numpy(rgb).to(device=device, dtype=torch.float32).permute(2, 0, 1).unsqueeze(0) / 255.0 - mean) / std
            if x1 is None:
                x1 = x0
                x2 = x0
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda"), dtype=amp_dtype):
                stem_0 = model.high_res_stem(x0)
                f0 = model.ball_head.encode_motion_feat(stem_0)
                if f1 is None:
                    f1 = f0.clone()
                    f2 = f0.clone()
                pyr = model._extract_backbone_pyramid(x0)
                p2, p3, p4, p5 = model.fpn(pyr)
                boxes, logits, holders, _, _ = model.det_head(
                    model.det_adapter_p3(p3), model.det_adapter_p4(p4), model.det_adapter_p5(p5), stem_0
                )
                d_boxes = boxes[-1][0].float().cpu().numpy()
                d_scores = torch.sigmoid(logits[-1][0]).float().cpu().numpy()
                d_hold = torch.sigmoid(holders[-1][0]).float().cpu().numpy()
                mh, mw = f0.shape[-2] // 2, f0.shape[-1] // 2
                hmap = _splat_holder_map(
                    boxes[-1],
                    torch.sigmoid(logits[-1]),
                    torch.sigmoid(holders[-1]),
                    mh,
                    mw,
                    fuse_det_ball=bool(getattr(model.config, "ball_fuse_det_ball", False)),
                )
                b_xy, b_vis, _, curr_mem = model.ball_head.forward_temporal(
                    f2, f1, f0, model.ball_adapter(p2),
                    prev_pixels_2=x2, prev_pixels_1=x1, curr_pixels=x0,
                    prev_mem=prev_mem, holder_map=hmap,
                    local_window_radius=model.config.eval_local_window_radius,
                )
                # Match webgpu_backend.js exact 3 Hz (every 10th frame) ConvGRU memory update cadence!
                if prev_mem is None or (step_idx % 10 == 0):
                    prev_mem = curr_mem
                bxy_np = b_xy[0].float().cpu().numpy()
                bvis_np = torch.softmax(b_vis[0].float(), dim=-1).cpu().numpy()
            f2, f1 = f1, f0
            x2, x1 = x1, x0
            if fi >= start_f:
                recs.append((fi, d_boxes, d_scores, d_hold, bxy_np, bvis_np))
        return recs

    # 1. Celtics-Knicks f=60..200: check rim FP rate (rim is around x=0.60..0.72, y=0.18..0.27)
    if celtics_video is not None and celtics_video.is_file():
        recs = _run_seq(celtics_video, 60, 200)
        rim_det_scores, rim_tmp_hits, nonrim_det_scores = [], [], []
        for fi, db, ds, _, bxy, bvis in recs[::5]:
            rim_qs = [q for q in range(len(ds)) if ds[q, 2] >= 0.35]
            rim_pts = [(db[q, 0], db[q, 1]) for q in rim_qs]
            best_rim_b = 0.0
            best_nonrim_b = 0.0
            for q in range(len(ds)):
                sc = float(ds[q, 3])
                if sc < 0.02:
                    continue
                near_rim = any(math.hypot(db[q, 0] - rx, db[q, 1] - ry) < 0.045 for rx, ry in rim_pts)
                if near_rim:
                    best_rim_b = max(best_rim_b, sc)
                else:
                    best_nonrim_b = max(best_nonrim_b, sc)
            rim_det_scores.append(best_rim_b)
            nonrim_det_scores.append(best_nonrim_b)
            tmp_near_rim = (float(bvis[1] + bvis[2]) >= 0.30) and any(
                math.hypot(float(bxy[0]) - rx, float(bxy[1]) - ry) < 0.045 for rx, ry in rim_pts
            )
            rim_tmp_hits.append(1.0 if tmp_near_rim else 0.0)
        out["nba/celtics_rim_det"] = float(np.mean(rim_det_scores))
        out["nba/celtics_rim_tmp_fp"] = float(np.mean(rim_tmp_hits))
        out["nba/celtics_nonrim_det"] = float(np.mean(nonrim_det_scores))

    # 2. Suns-Mavs f=252..274: Suns chest logo vs Mavs wing real ball (approx x=0.57..0.66, y=0.35..0.44)
    if suns_video is not None and suns_video.is_file():
        recs = _run_seq(suns_video, 252, 274)
        logo_dets, logo_tmps, real_dets, real_tmps = [], [], [], []
        for fi, db, ds, _, bxy, bvis in recs[::2]:
            # Approximate Suns purple player chest path (x moves 0.46 -> 0.56, y ~ 0.49..0.54)
            t_frac = (fi - 252) / 22.0
            lx, ly = 0.465 + 0.085 * t_frac, 0.510
            # Real Mavs headband player ball (top wing right: x ~ 0.63 -> 0.58, y ~ 0.38..0.41)
            rx, ry = 0.635 - 0.050 * t_frac, 0.385
            ld = max((float(ds[q, 3]) for q in range(len(ds)) if math.hypot(db[q, 0] - lx, db[q, 1] - ly) < 0.055), default=0.0)
            rd = max((float(ds[q, 3]) for q in range(len(ds)) if math.hypot(db[q, 0] - rx, db[q, 1] - ry) < 0.055), default=0.0)
            logo_dets.append(ld)
            real_dets.append(rd)
            vis_p = float(bvis[1] + bvis[2])
            logo_tmps.append(1.0 if (vis_p >= 0.30 and math.hypot(float(bxy[0]) - lx, float(bxy[1]) - ly) < 0.055) else 0.0)
            real_tmps.append(1.0 if (vis_p >= 0.30 and math.hypot(float(bxy[0]) - rx, float(bxy[1]) - ry) < 0.065) else 0.0)
        out["nba/suns_logo_det"] = float(np.mean(logo_dets))
        out["nba/suns_logo_tmp_fp"] = float(np.mean(logo_tmps))
        out["nba/suns_real_det"] = float(np.mean(real_dets))
        out["nba/suns_real_tmp_hit"] = float(np.mean(real_tmps))

    if was_training:
        model.train()
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Color-debiased ball + rim-negative fine-tune for Sim2Rim-Omni v4.")
    ap.add_argument("--init-ckpt", type=Path, required=True)
    ap.add_argument("--base-data", type=Path, required=True)
    ap.add_argument("--v3-data", type=Path, required=True)
    ap.add_argument("--merged-seq-data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--max-base-samples", type=int, default=8000)
    ap.add_argument("--v3-stride", type=int, default=2)
    ap.add_argument("--v3-repeat", type=int, default=2)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--phase-b-epochs", type=int, default=2)
    ap.add_argument("--batch-size", type=int, default=24)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--lr", type=float, default=8e-5)
    ap.add_argument("--bb-lr-mult", type=float, default=0.15)
    ap.add_argument("--rim-hn-weight", type=float, default=2.5)
    ap.add_argument("--dist-hn-weight", type=float, default=1.5)
    ap.add_argument("--suns-video", type=Path, default=None)
    ap.add_argument("--celtics-video", type=Path, default=None)
    ap.add_argument("--enable-pixel-diff", action="store_true", help="Upgrade ball_head with TrackNet stride-1->2 pixel-diff branch + 320x192 heatmap")
    ap.add_argument("--enable-global-attn", action="store_true", help="Add lightweight 12x20 court-wide self-attention block inside ball_head")
    ap.add_argument("--topk-peaks", type=int, default=0, help="Export top-K local heatmap peaks (e.g. 5) for Multi-Hypothesis Tracking")
    ap.add_argument("--phase-b-only", action="store_true")
    ap.add_argument("--seed", type=int, default=108)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    args.out.mkdir(parents=True, exist_ok=True)

    w_in, h_in = 640, 384
    stage1_dir = args.out / "stage1_hf"
    def _fmt_nba(m: dict[str, float]) -> str:
        parts = []
        if "nba/celtics_rim_det" in m:
            parts.append(f"CeltRimD={m['nba/celtics_rim_det']:.3f} RimT={m['nba/celtics_rim_tmp_fp']*100:3.0f}% NonRimD={m['nba/celtics_nonrim_det']:.3f}")
        if "nba/suns_logo_det" in m:
            parts.append(f"SunsLogoD={m['nba/suns_logo_det']:.3f} LogoT={m['nba/suns_logo_tmp_fp']*100:3.0f}% RealD={m['nba/suns_real_det']:.3f} RealT={m['nba/suns_real_tmp_hit']*100:3.0f}%")
        return " | ".join(parts)

    if not args.phase_b_only:
        print(f"[v4-debias] Loading init model {args.init_ckpt} on {device} (bf16={use_bf16})", flush=True)
        base_loaded = Sim2RimOmniModel.from_pretrained(str(args.init_ckpt))
        want_pix = bool(args.enable_pixel_diff or getattr(base_loaded.config, "ball_use_pixel_diff", False))
        want_attn = bool(args.enable_global_attn or getattr(base_loaded.config, "ball_use_global_attn", False))
        want_topk = int(args.topk_peaks if args.topk_peaks > 0 else getattr(base_loaded.config, "ball_topk_peaks", 0))
        needs_upgrade = (
            want_pix != bool(getattr(base_loaded.config, "ball_use_pixel_diff", False))
            or want_attn != bool(getattr(base_loaded.config, "ball_use_global_attn", False))
            or want_topk != int(getattr(base_loaded.config, "ball_topk_peaks", 0))
        )
        if needs_upgrade:
            cfg_up = deepcopy(base_loaded.config)
            cfg_up.ball_use_pixel_diff = want_pix
            cfg_up.ball_use_global_attn = want_attn
            cfg_up.ball_topk_peaks = want_topk
            model = Sim2RimOmniModel(cfg_up)
            incomp = model.load_state_dict(base_loaded.state_dict(), strict=False)
            print(
                f"[v6-upgrade] Warm-started pixel_diff={want_pix} global_attn={want_attn} topk={want_topk} | "
                f"new_keys={len(incomp.missing_keys)} unexpected={len(incomp.unexpected_keys)}",
                flush=True,
            )
            assert len(incomp.unexpected_keys) == 0, f"Unexpected keys on warm-start: {incomp.unexpected_keys}"
            model = model.to(device)
        else:
            model = base_loaded.to(device)
        court_anchor = deepcopy(base_loaded).to(device).eval()
        del base_loaded
        for p in court_anchor.parameters():
            p.requires_grad = False

        w_in, h_in = int(model.config.input_width), int(model.config.input_height)
        base_train = discover_omni_samples(args.base_data, "train")
        rng = np.random.default_rng(args.seed)
        if args.max_base_samples > 0 and len(base_train) > args.max_base_samples:
            idx_sub = sorted(rng.choice(len(base_train), args.max_base_samples, replace=False).tolist())
            base_train = [base_train[i] for i in idx_sub]
        base_val = discover_omni_samples(args.base_data, "val")
        v3_train = discover_omni_samples(args.v3_data, "train")[::max(1, args.v3_stride)]
        v3_val = discover_omni_samples(args.v3_data, "val")[::max(1, args.v3_stride * 2)]
        train_s = list(base_train) + list(v3_train) * max(1, args.v3_repeat)
        print(f"[v4-debias] Samples: train={len(train_s)} (base={len(base_train)}, v3={len(v3_train)}x{args.v3_repeat}) | base_val={len(base_val)} | v3_val={len(v3_val)}", flush=True)

        train_loader = DataLoader(
            Sim2RimOmniDataset(train_s, width=w_in, height=h_in, augment=True),
            batch_size=args.batch_size, shuffle=True, num_workers=args.workers,
            pin_memory=(device.type == "cuda"), drop_last=True, persistent_workers=(args.workers > 0),
        )
        base_val_loader = DataLoader(
            Sim2RimOmniDataset(base_val, width=w_in, height=h_in, augment=False),
            batch_size=args.batch_size, shuffle=False, num_workers=min(4, args.workers), pin_memory=(device.type == "cuda"),
        )
        v3_val_loader = DataLoader(
            Sim2RimOmniDataset(v3_val, width=w_in, height=h_in, augment=False),
            batch_size=args.batch_size, shuffle=False, num_workers=min(4, args.workers), pin_memory=(device.type == "cuda"),
        )

        # Freeze court head 100%, gentle LR on backbone/FPN, full LR on stem + det + ball, 2x LR on new pixel-diff & global-attn layers
        bb_params, head_params, pix_params = [], [], []
        new_pix_prefixes = (
            "ball_head.pix_s1.", "ball_head.pix_s2.", "ball_head.pix_s4.",
            "ball_head.dec_s2.", "ball_head.heatmap_head_s2_delta.",
            "ball_head.global_attn",
        )
        for name, p in model.named_parameters():
            if name.startswith(("court_adapter.", "court_block.", "court_heatmap_head.", "court_presence_")):
                p.requires_grad = False
            elif name.startswith(("backbone.", "fpn.")):
                p.requires_grad = True
                bb_params.append(p)
            elif name.startswith(new_pix_prefixes):
                p.requires_grad = True
                pix_params.append(p)
            else:
                p.requires_grad = True
                head_params.append(p)

        bval0 = evaluate_omni(model, base_val_loader, device, use_bf16=use_bf16)
        vval0 = evaluate_omni(model, v3_val_loader, device, use_bf16=use_bf16)
        nba0 = eval_real_nba_ball_audit(model, args.suns_video, args.celtics_video, device, amp_dtype)
        print(f"[v4-debias] BASELINE | Base: RF33={bval0['rf33/median_err_px']:.2f}px P={bval0['det/ap50_player']*100:.1f}% BallAP={bval0['det/ap50_ball']*100:.1f}% B@10={bval0['ball/acc@10px']*100:.1f}% H={bval0['holder/top1_acc']*100:.1f}%", flush=True)
        print(f"[v4-debias] BASELINE | V3  : RF33={vval0['rf33/median_err_px']:.2f}px P={vval0['det/ap50_player']*100:.1f}% BallAP={vval0['det/ap50_ball']*100:.1f}% B@10={vval0['ball/acc@10px']*100:.1f}% H={vval0['holder/top1_acc']*100:.1f}%", flush=True)
        print(f"[v4-debias] BASELINE | NBA : {_fmt_nba(nba0)}", flush=True)

        ema_model = deepcopy(model).to(device).eval()
        bb_lr = args.lr * args.bb_lr_mult
        pix_lr = args.lr * 2.0
        param_groups = [
            {"params": bb_params, "lr": bb_lr, "weight_decay": 1e-4},
            {"params": head_params, "lr": args.lr, "weight_decay": 1e-4},
        ]
        if pix_params:
            param_groups.append({"params": pix_params, "lr": pix_lr, "weight_decay": 1e-4})
        optimizer = torch.optim.AdamW(param_groups, fused=(device.type == "cuda"))
        opt_params = bb_params + head_params + pix_params
        scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda" and not use_bf16))
        det_cw = (1.0, 1.5, 1.8, 3.0)
        steps_per_epoch = max(1, len(train_loader))
        best_score = -1e9

        for epoch in range(1, args.epochs + 1):
            t0 = time.perf_counter()
            lr_mult = 0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * (epoch - 1) / float(max(1, args.epochs))))
            optimizer.param_groups[0]["lr"] = bb_lr * lr_mult
            optimizer.param_groups[1]["lr"] = args.lr * lr_mult
            if len(optimizer.param_groups) > 2:
                optimizer.param_groups[2]["lr"] = pix_lr * lr_mult

            model.train()
            model.court_adapter.eval()
            model.court_block.eval()
            model.court_heatmap_head.eval()

            running = defaultdict(float)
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
                p2, p1, p0, rim_xy, rim_val, dist_xy, dist_val = apply_color_debias_gpu(
                    p2, p1, p0, b_xy, b_vc, d_box, d_lbl, d_hb, c_xy, c_vis
                )

                cdn = build_cdn_queries(d_box, d_lbl, num_queries=model.config.num_queries, num_classes=model.config.num_det_classes)

                with torch.no_grad(), torch.amp.autocast("cuda", enabled=(device.type == "cuda"), dtype=amp_dtype):
                    t_p2, _, _, _ = court_anchor.fpn(court_anchor._extract_backbone_pyramid(p0))
                    t_court_hm = court_anchor.court_heatmap_head(court_anchor.court_block(court_anchor.court_adapter(t_p2))).float()

                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=(device.type == "cuda"), dtype=amp_dtype):
                    fpn_p2, fpn_p3, fpn_p4, fpn_p5 = model.fpn(model._extract_backbone_pyramid(p0))
                    s_court_hm = model.court_heatmap_head(model.court_block(model.court_adapter(fpn_p2))).float()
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
                        model.det_adapter_p3(fpn_p3), model.det_adapter_p4(fpn_p4), model.det_adapter_p5(fpn_p5), stem_0,
                        dn_boxes_init=cdn["dn_boxes_init"], dn_labels=cdn["dn_labels_in"], dn_attn_mask=cdn["dn_attn_mask"],
                    )
                    # Fix #3: ALWAYS pass detached holder_map matching Sim2RimOmniModel.forward() + Fix #4 pixel-diff inputs
                    mh, mw = f0.shape[-2] // 2, f0.shape[-1] // 2
                    hmap_s1 = _splat_holder_map(
                        all_boxes[-1].detach(),
                        torch.sigmoid(all_logits[-1].detach()),
                        torch.sigmoid(all_holders[-1].detach()),
                        mh,
                        mw,
                    )
                    b_xy_p, b_vis_l, b_hm, _ = model.ball_head.forward_temporal(
                        f2, f1, f0, model.ball_adapter(fpn_p2),
                        prev_pixels_2=p2, prev_pixels_1=p1, curr_pixels=p0,
                        prev_mem=None, holder_map=hmap_s1, local_window_radius=None,
                    )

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

                    l_ball, _ = compute_ball_loss(b_hm, b_xy_p, b_vis_l, b_xy, b_vc)
                    l_rim_hn, m_rb, m_rd = compute_spatial_hn_loss(b_hm, all_boxes, all_logits, rim_xy, rim_val, patch_rad_hm=3, det_rad_norm=0.042)
                    l_dist_hn, m_db, m_dd = compute_spatial_hn_loss(b_hm, all_boxes, all_logits, dist_xy, dist_val, patch_rad_hm=3, det_rad_norm=0.040)

                    loss = 2.5 * l_court_anchor + 1.2 * l_det + 1.3 * l_ball + args.rim_hn_weight * l_rim_hn + args.dist_hn_weight * l_dist_hn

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

                cur_decay = min(0.995, 1.0 - 1.0 / max(10.0, float((epoch - 1) * steps_per_epoch + step)))
                _update_ema(ema_model, model, decay=cur_decay)
                running["loss"] += float(loss.item())
                running["rim"] += m_rb + m_rd
                running["dist"] += m_db + m_dd
                n_steps += 1

            vb = evaluate_omni(ema_model, base_val_loader, device, use_bf16=use_bf16)
            vv = evaluate_omni(ema_model, v3_val_loader, device, use_bf16=use_bf16)
            nm = eval_real_nba_ball_audit(ema_model, args.suns_video, args.celtics_video, device, amp_dtype)
            elapsed = time.perf_counter() - t0
            print(
                f"  [S1 ep {epoch}/{args.epochs} ({elapsed:.1f}s)] L={running['loss']/n_steps:.3f} rimHN={running['rim']/n_steps:.4f} distHN={running['dist']/n_steps:.4f}\n"
                f"    Base: RF33={vb['rf33/median_err_px']:.2f}px P={vb['det/ap50_player']*100:.1f}% BallAP={vb['det/ap50_ball']*100:.1f}% B@10={vb['ball/acc@10px']*100:.1f}% H={vb['holder/top1_acc']*100:.1f}%\n"
                f"    V3  : RF33={vv['rf33/median_err_px']:.2f}px P={vv['det/ap50_player']*100:.1f}% BallAP={vv['det/ap50_ball']*100:.1f}% B@10={vv['ball/acc@10px']*100:.1f}% H={vv['holder/top1_acc']*100:.1f}%\n"
                f"    NBA : {_fmt_nba(nm)}",
                flush=True,
            )
            syn = 0.5 * (0.35 * vb["det/ap50_ball"] + 0.35 * vb["ball/acc@10px"] + 0.15 * vb["holder/top1_acc"] + 0.15 * vb["det/ap50_player"]) + \
                  0.5 * (0.35 * vv["det/ap50_ball"] + 0.35 * vv["ball/acc@10px"] + 0.15 * vv["holder/top1_acc"] + 0.15 * vv["det/ap50_player"])
            # Penalize real-NBA rim/logo false positives in Stage 1 checkpoint selection (never pick a high-rim-FP early epoch!)
            nba_pen = 0.06 * nm.get("nba/celtics_rim_det", 0.0) + 0.04 * nm.get("nba/celtics_rim_tmp_fp", 0.0) + 0.04 * nm.get("nba/suns_logo_det", 0.0)
            sel_score = syn - nba_pen
            if sel_score >= best_score:
                best_score = sel_score
                save_hf_release(ema_model, stage1_dir)
                print(f"    -> saved Stage 1 best (sel={sel_score:.4f}, syn={syn:.4f}, pen={nba_pen:.4f})", flush=True)

    # === STAGE 2: Phase B ConvGRU BPTT WITH color-debiasing + rim-HN ===
    print(f"\n[v4-debias] === STAGE 2: Color-Debiased Phase B ConvGRU ({args.phase_b_epochs} epochs) ===", flush=True)
    pb_model = Sim2RimOmniModel.from_pretrained(str(stage1_dir)).to(device)
    w_in, h_in = int(pb_model.config.input_width), int(pb_model.config.input_height)
    for name, p in pb_model.named_parameters():
        p.requires_grad = name.startswith(("ball_head.", "ball_adapter."))
    pb_ema = deepcopy(pb_model).to(device).eval()

    seq_train_s = discover_omni_samples(args.merged_seq_data, "train")
    seq_val_s = discover_omni_samples(args.merged_seq_data, "val")
    seq_train_ds = Sim2RimOmniSequenceDataset(seq_train_s, seq_len=8, width=w_in, height=h_in, augment=True, window_stride=3)
    seq_val_ds = Sim2RimOmniSequenceDataset(seq_val_s, seq_len=8, width=w_in, height=h_in, augment=False, window_stride=4)
    if len(seq_val_ds) > 300:
        seq_val_ds.windows = seq_val_ds.windows[:300]
    seq_train_loader = DataLoader(seq_train_ds, batch_size=8, shuffle=True, num_workers=args.workers, pin_memory=True, drop_last=True)
    seq_val_loader = DataLoader(seq_val_ds, batch_size=8, shuffle=False, num_workers=min(4, args.workers), pin_memory=True)

    pb_opt = torch.optim.AdamW([p for p in pb_model.parameters() if p.requires_grad], lr=1.2e-4, weight_decay=1e-4)
    pb_best = -1e9
    pb_dir = args.out / "hf_release"
    total_pb_steps = max(1, args.phase_b_epochs * len(seq_train_loader))
    gstep = 0
    mean_seq = torch.tensor(IMAGENET_MEAN, device=device, dtype=amp_dtype).view(1, 1, 1, 3, 1, 1)
    std_seq = torch.tensor(IMAGENET_STD, device=device, dtype=amp_dtype).view(1, 1, 1, 3, 1, 1)

    for epoch in range(1, args.phase_b_epochs + 1):
        t0 = time.perf_counter()
        pb_model.eval()
        pb_model.ball_head.train()
        pb_model.ball_adapter.train()
        l_sum, n_st = 0.0, 0
        for raw in seq_train_loader:
            gstep += 1
            lr_m = 0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * gstep / float(total_pb_steps)))
            for pg in pb_opt.param_groups:
                pg["lr"] = 1.2e-4 * lr_m

            seq_u8 = raw["seq_triplets_u8"].to(device, non_blocking=True)
            seq_bxy = raw["seq_ball_xy"].to(device, non_blocking=True)
            seq_bvc = raw["seq_ball_vc"].to(device, non_blocking=True)
            x_seq, bvc_seq, _ = gpu_prepare_omni_sequence_batch(seq_u8, seq_bxy, seq_bvc, augment=True, blackout_prob=0.60)

            # Global grayscale / low-sat across the entire 8-step sequence (40% of sequences!)
            bsz = x_seq.shape[0]
            u_s = torch.rand((bsz, 1, 1, 1, 1, 1), device=device)
            s_seq = torch.ones((bsz, 1, 1, 1, 1, 1), device=device, dtype=x_seq.dtype)
            ls = torch.empty((bsz, 1, 1, 1, 1, 1), device=device, dtype=x_seq.dtype).uniform_(0.08, 0.45)
            s_seq = torch.where(u_s < 0.15, torch.zeros_like(s_seq), torch.where(u_s < 0.40, ls, s_seq))
            if bool((s_seq < 0.99).any().item()):
                xr = (x_seq.to(amp_dtype) * std_seq + mean_seq).clamp_(0.0, 1.0)
                ly = 0.299 * xr[:, :, :, 0:1] + 0.587 * xr[:, :, :, 1:2] + 0.114 * xr[:, :, :, 2:3]
                xr = (ly + (xr - ly) * s_seq.to(amp_dtype)).clamp_(0.0, 1.0)
                x_seq = ((xr - mean_seq) / std_seq).to(x_seq.dtype)

            f2, f1, f0, p2, hmap = _extract_frozen_step_inputs(pb_model, x_seq, amp_dtype)
            # Also extract predicted rim boxes from frozen det_head so ConvGRU gets explicit rim-HN!
            with torch.no_grad(), torch.amp.autocast("cuda", enabled=(device.type == "cuda"), dtype=amp_dtype):
                bt = bsz * 8
                p0_flat = x_seq[:, :, 2].reshape(bt, 3, h_in, w_in)
                st0_flat = pb_model.high_res_stem(p0_flat)
                _, p3f, p4f, p5f = pb_model.fpn(pb_model._extract_backbone_pyramid(p0_flat))
                r_boxes, r_logits, _, _, _ = pb_model.det_head(
                    pb_model.det_adapter_p3(p3f), pb_model.det_adapter_p4(p4f), pb_model.det_adapter_p5(p5f), st0_flat
                )
                r_box_seq = r_boxes[-1].view(bsz, 8, -1, 4)
                r_sc_seq = torch.sigmoid(r_logits[-1][..., 2]).view(bsz, 8, -1)

            pb_opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda"), dtype=amp_dtype):
                prev_mem = None
                seq_loss = f0.sum() * 0.0
                for ti in range(8):
                    bxy_p, bvis_l, bhm_p, prev_mem = pb_model.ball_head.forward_temporal(
                        f2[:, ti], f1[:, ti], f0[:, ti], pb_model.ball_adapter(p2[:, ti]),
                        prev_pixels_2=x_seq[:, ti, 0], prev_pixels_1=x_seq[:, ti, 1], curr_pixels=x_seq[:, ti, 2],
                        prev_mem=prev_mem, holder_map=hmap[:, ti],
                    )
                    step_l, _ = _compute_phase_b_ball_loss(bhm_p, bxy_p, bvis_l, seq_bxy[:, ti], bvc_seq[:, ti])
                    # Rim-HN on ConvGRU heatmap whenever detected rim is >28px from GT ball
                    top_rim_sc, top_rim_idx = r_sc_seq[:, ti].topk(2, dim=-1)
                    rim_pts = torch.gather(r_box_seq[:, ti, :, :2], 1, top_rim_idx.unsqueeze(-1).expand(-1, -1, 2))
                    dist_rb = torch.sqrt(((rim_pts - seq_bxy[:, ti:ti+1]) * torch.tensor([w_in, h_in], device=device)).pow(2).sum(dim=-1) + 1e-6)
                    rim_v = (top_rim_sc >= 0.40) & (dist_rb >= 28.0)
                    l_rhn, _, _ = compute_spatial_hn_loss(bhm_p, None, None, rim_pts, rim_v, patch_rad_hm=3)
                    step_w = 0.8 + 0.4 * (float(ti) / 7.0)
                    seq_loss = seq_loss + step_w * (step_l + 2.0 * l_rhn)
                seq_loss = seq_loss / 8.0

            seq_loss.backward()
            torch.nn.utils.clip_grad_norm_([p for p in pb_model.parameters() if p.requires_grad], 2.0)
            pb_opt.step()
            _update_ema(pb_ema, pb_model, decay=min(0.995, 1.0 - 1.0 / max(10.0, float(gstep))))
            l_sum += float(seq_loss.item())
            n_st += 1

        vm = evaluate_ball_memory(pb_ema, seq_val_loader, device, use_bf16=use_bf16)
        nm = eval_real_nba_ball_audit(pb_ema, args.suns_video, args.celtics_video, device, amp_dtype)
        sc = 0.40 * vm["seq/vis_acc@10px"] + 0.30 * vm["seq/nat_occl_acc@20px"] + 0.30 * vm["seq/blackout_mem_acc@20px"]
        print(
            f"  [PB ep {epoch}/{args.phase_b_epochs} ({time.perf_counter()-t0:.1f}s)] L={l_sum/n_st:.3f} | "
            f"vis@10={vm['seq/vis_acc@10px']*100:.1f}% nat={vm['seq/nat_occl_acc@20px']*100:.1f}% blk={vm['seq/blackout_mem_acc@20px']*100:.1f}%\n"
            f"    NBA : {_fmt_nba(nm)}",
            flush=True,
        )
        if sc >= pb_best:
            pb_best = sc
            save_hf_release(pb_ema, pb_dir)
            print(f"    -> saved Phase B best (score={sc:.4f})", flush=True)


if __name__ == "__main__":
    main()
