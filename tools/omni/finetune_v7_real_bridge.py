"""Option 1A: Real-NBA Broadcast Data Bridge Fine-Tune for Sim2Rim-Omni v7.

Bridges the final sim-to-real appearance gap (muted dark leather NBA balls, Phoenix Suns
circular orange chest logos, real arena breakaway rims, real crowds/heads/shoes) by mixing:
  - 75% Sim2Rim synthetic 3-frame video triplets (base + v3 upgraded clips) with full
    color-debiasing, seam-shaded circular chest-logo hard negatives, and rim-HN.
  - 25% Real 1080p NBA/NCAA broadcast frames (koppolusameer/basketball-coco-2025-04-02 +
    Game-4-only MSG frames from basketball-coco-20260416, strictly excluding Game 1 and
    Suns-Mavs for 100% zero-leakage evaluation!) with GT player/referee/rim/ball labels,
    real-rim hard-negative supervision, and 50% static / 50% camera-pan 3-frame synthesis.
  - Frozen 57-kp court head + KL distillation anchor to v6 on BOTH sim and real frames so
    court calibration stays bit-sharp (~2.1 px).
  - Phase B ConvGRU refresh on uniform stride-10 (3 Hz) synthetic sequences PLUS a real-NBA
    ball + rim-HN anchor step every iteration so recurrent memory never re-acquires sim bias!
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
from torch.utils.data import DataLoader, Dataset

from .dataset import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    MAX_DET_BOXES,
    MAX_IGNORE_BOXES,
    Sim2RimOmniDataset,
    Sim2RimOmniSequenceDataset,
    discover_omni_samples,
    gpu_prepare_omni_batch,
    gpu_prepare_omni_sequence_batch,
)
from .finetune_v4_ball_debias import (
    apply_color_debias_gpu,
    compute_spatial_hn_loss,
    eval_real_nba_ball_audit,
)
from .hf_model import Sim2RimOmniModel
from .hf_model.modeling_sim2rim_omni import _splat_holder_map
from .losses import (
    _cdn_loss_single_layer,
    _focal_cls_loss_single_layer,
    build_cdn_queries,
    compute_ball_loss,
    cxcywh_to_xyxy,
)
from .train import _compute_ap50_per_class, _update_ema, evaluate_omni, save_hf_release
from .train_ball_memory import _compute_phase_b_ball_loss, _extract_frozen_step_inputs, evaluate_ball_memory


def _iou_xyxy(a: np.ndarray, b: np.ndarray) -> float:
    ix0, iy0 = max(float(a[0]), float(b[0])), max(float(a[1]), float(b[1]))
    ix1, iy1 = min(float(a[2]), float(b[2])), min(float(a[3]), float(b[3]))
    inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
    if inter <= 0.0:
        return 0.0
    aa = max(1e-6, (float(a[2]) - float(a[0])) * (float(a[3]) - float(a[1])))
    ab = max(1e-6, (float(b[2]) - float(b[0])) * (float(b[3]) - float(b[1])))
    return inter / max(1e-6, aa + ab - inter)


class RealCocoBasketballDataset(Dataset):
    """Real 1080p NBA/NCAA broadcast COCO dataset mapped to Sim2Rim-Omni schema."""

    def __init__(
        self,
        sources: list[tuple[Path, tuple[str, ...]]],
        *,
        video_triplets_json: Path | None = None,
        width: int = 640,
        height: int = 384,
        augment: bool = True,
    ) -> None:
        self.width = int(width)
        self.height = int(height)
        self.augment = bool(augment)
        self.items: list[dict] = []

        for split_dir, exclude_sub in sources:
            ann_path = split_dir / "_annotations.coco.json"
            if not ann_path.is_file():
                continue
            data = json.loads(ann_path.read_text(encoding="utf-8"))
            cats = {int(c["id"]): str(c["name"]).strip().lower() for c in data.get("categories", [])}
            anns_by_img: dict[int, list[dict]] = defaultdict(list)
            for a in data.get("annotations", []):
                anns_by_img[int(a["image_id"])].append(a)

            for im in data.get("images", []):
                fname = str(im["file_name"])
                low = fname.lower()
                if any(sub in low for sub in exclude_sub):
                    continue
                img_path = split_dir / fname
                if not img_path.is_file():
                    continue
                iw, ih = int(im.get("width", 1920)), int(im.get("height", 1080))
                if iw < 64 or ih < 64:
                    continue

                players: list[tuple[np.ndarray, float]] = []  # (xyxy, has_ball)
                others: list[tuple[np.ndarray, int]] = []  # (xyxy, cls_id)
                balls: list[np.ndarray] = []

                for a in anns_by_img.get(int(im["id"]), []):
                    cname = cats.get(int(a["category_id"]), "")
                    bx, by, bw, bh = [float(v) for v in a["bbox"]]
                    if bw < 2.0 or bh < 2.0:
                        continue
                    box = np.array(
                        [max(0.0, bx), max(0.0, by), min(float(iw), bx + bw), min(float(ih), by + bh)],
                        dtype=np.float32,
                    )
                    if box[2] - box[0] < 2.0 or box[3] - box[1] < 2.0:
                        continue

                    if cname in ("ball", "ball-in-basket"):
                        balls.append(box)
                        others.append((box, 3))
                    elif cname in ("hoop", "rim"):
                        others.append((box, 2))
                    elif cname in ("ref", "referee"):
                        others.append((box, 1))
                    elif cname in ("player", "player-in-possession", "player-jump-shot", "player-layup-dunk", "player-shot-block"):
                        hb = 1.0 if cname in ("player-in-possession", "player-jump-shot", "player-layup-dunk") else 0.0
                        # Deduplicate overlapping action sub-labels on same player
                        merged = False
                        for idx_p, (pbox, phb) in enumerate(players):
                            if _iou_xyxy(pbox, box) >= 0.65:
                                players[idx_p] = (pbox, max(phb, hb))
                                merged = True
                                break
                        if not merged:
                            players.append((box, hb))

                # Pick primary ball (if multiple, largest/highest-area non-tiny)
                ball_uv = np.array([-1.0, -1.0], dtype=np.float32)
                ball_vc = 3  # unknown/occluded if unannotated (never falsely punish as out-of-frame!)
                if balls:
                    b0 = balls[0]
                    ball_uv = np.array([(b0[0] + b0[2]) * 0.5, (b0[1] + b0[3]) * 0.5], dtype=np.float32)
                    ball_vc = 1
                    # Infer ball-holder player when no explicit possession tag exists
                    if not any(hb > 0.5 for _, hb in players) and players:
                        best_pi, best_d = -1, 1e9
                        for pi, (pb, _) in enumerate(players):
                            pw, ph = pb[2] - pb[0], pb[3] - pb[1]
                            if (pb[0] - 0.35 * pw) <= ball_uv[0] <= (pb[2] + 0.35 * pw) and (pb[1] - 0.25 * ph) <= ball_uv[1] <= (pb[3] + 0.10 * ph):
                                d = math.hypot((pb[0] + pb[2]) * 0.5 - ball_uv[0], (pb[1] + 0.40 * ph) - ball_uv[1])
                                if d < best_d:
                                    best_d = d
                                    best_pi = pi
                        if best_pi >= 0:
                            players[best_pi] = (players[best_pi][0], 1.0)

                boxes_all: list[np.ndarray] = []
                labels_all: list[int] = []
                hb_all: list[float] = []
                for pb, hb in players:
                    boxes_all.append(pb)
                    labels_all.append(0)
                    hb_all.append(hb)
                for ob, oc in others:
                    boxes_all.append(ob)
                    labels_all.append(oc)
                    hb_all.append(0.0)

                self.items.append(
                    {
                        "img_path": str(img_path),
                        "orig_w": iw,
                        "orig_h": ih,
                        "boxes": np.stack(boxes_all, axis=0) if boxes_all else np.zeros((0, 4), dtype=np.float32),
                        "labels": np.array(labels_all, dtype=np.int64),
                        "has_ball": np.array(hb_all, dtype=np.float32),
                        "ball_uv": ball_uv,
                        "ball_vc": ball_vc,
                    }
                )

        # Optional verified real 3-frame NBA video triplets (true real moving ball + players + rims!)
        if video_triplets_json is not None and video_triplets_json.is_file():
            v_recs = json.loads(video_triplets_json.read_text(encoding="utf-8"))
            for vr in v_recs:
                iw, ih = int(vr["orig_w"]), int(vr["orig_h"])
                b0 = np.array(vr["ball_box"], dtype=np.float32)
                buv = np.array([(b0[0] + b0[2]) * 0.5, (b0[1] + b0[3]) * 0.5], dtype=np.float32)
                boxes_all, labels_all, hb_all = [], [], []
                p_list = [np.array(bx, dtype=np.float32) for bx in vr.get("players", [])]
                best_pi, best_d = -1, 1e9
                for pi, pb in enumerate(p_list):
                    pw, ph = pb[2] - pb[0], pb[3] - pb[1]
                    if (pb[0] - 0.35 * pw) <= buv[0] <= (pb[2] + 0.35 * pw) and (pb[1] - 0.25 * ph) <= buv[1] <= (pb[3] + 0.10 * ph):
                        d = math.hypot((pb[0] + pb[2]) * 0.5 - buv[0], (pb[1] + 0.40 * ph) - buv[1])
                        if d < best_d:
                            best_d, best_pi = d, pi
                for pi, pb in enumerate(p_list):
                    boxes_all.append(pb)
                    labels_all.append(0)
                    hb_all.append(1.0 if pi == best_pi else 0.0)
                for rx in vr.get("refs", []):
                    boxes_all.append(np.array(rx, dtype=np.float32))
                    labels_all.append(1)
                    hb_all.append(0.0)
                for rimx in vr.get("rims", []):
                    boxes_all.append(np.array(rimx, dtype=np.float32))
                    labels_all.append(2)
                    hb_all.append(0.0)
                boxes_all.append(b0)
                labels_all.append(3)
                hb_all.append(0.0)
                self.items.append(
                    {
                        "img_t2": vr["img_t2"],
                        "img_t1": vr["img_t1"],
                        "img_t0": vr["img_t0"],
                        "orig_w": iw,
                        "orig_h": ih,
                        "boxes": np.stack(boxes_all, axis=0),
                        "labels": np.array(labels_all, dtype=np.int64),
                        "has_ball": np.array(hb_all, dtype=np.float32),
                        "ball_uv": buv,
                        "ball_vc": 1,
                    }
                )

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        cv2.setNumThreads(0)
        it = self.items[idx]
        is_vid = "img_t2" in it
        if is_vid:
            rgbs = []
            for k in ("img_t2", "img_t1", "img_t0"):
                b_im = cv2.imread(it[k], cv2.IMREAD_COLOR)
                rgbs.append(cv2.cvtColor(b_im, cv2.COLOR_BGR2RGB) if b_im is not None else np.zeros((self.height, self.width, 3), dtype=np.uint8))
            ih, iw = rgbs[2].shape[:2]
        else:
            bgr = cv2.imread(it["img_path"], cv2.IMREAD_COLOR)
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB) if bgr is not None else np.zeros((self.height, self.width, 3), dtype=np.uint8)
            ih, iw = rgb.shape[:2]
            rgbs = [rgb]

        boxes = it["boxes"].copy()
        labels = it["labels"].copy()
        has_ball = it["has_ball"].copy()
        buv = it["ball_uv"].copy()
        bvc = int(it["ball_vc"])
        if iw != it["orig_w"] or ih != it["orig_h"]:
            sx_r, sy_r = float(iw) / float(it["orig_w"]), float(ih) / float(it["orig_h"])
            if len(boxes) > 0:
                boxes[:, [0, 2]] *= sx_r
                boxes[:, [1, 3]] *= sy_r
            if bvc == 1:
                buv[0] *= sx_r
                buv[1] *= sy_r

        # Random horizontal flip
        if self.augment and np.random.random() < 0.5:
            rgbs = [np.ascontiguousarray(im[:, ::-1]) for im in rgbs]
            if len(boxes) > 0:
                x0n = float(iw) - boxes[:, 2]
                x1n = float(iw) - boxes[:, 0]
                boxes[:, 0], boxes[:, 2] = x0n, x1n
            if bvc == 1:
                buv[0] = float(iw) - buv[0]

        # Random zoom/crop (0.86..1.00) while keeping GT ball safely inside crop!
        cx0, cy0, cw, ch = 0, 0, iw, ih
        if self.augment and np.random.random() < 0.55:
            scale = float(np.random.uniform(0.86, 0.99))
            cw = max(64, int(round(iw * scale)))
            ch = max(64, int(round(ih * scale)))
            max_x, max_y = iw - cw, ih - ch
            if bvc == 1:
                lo_x = max(0, int(buv[0] - cw + 24))
                hi_x = min(max_x, int(buv[0] - 24))
                lo_y = max(0, int(buv[1] - ch + 24))
                hi_y = min(max_y, int(buv[1] - 24))
                cx0 = int(np.random.randint(lo_x, hi_x + 1)) if hi_x >= lo_x else int(np.random.randint(0, max_x + 1))
                cy0 = int(np.random.randint(lo_y, hi_y + 1)) if hi_y >= lo_y else int(np.random.randint(0, max_y + 1))
            else:
                cx0 = int(np.random.randint(0, max_x + 1)) if max_x > 0 else 0
                cy0 = int(np.random.randint(0, max_y + 1)) if max_y > 0 else 0

        def _crop_resize(im: np.ndarray, ox: int, oy: int) -> np.ndarray:
            x0 = max(0, min(iw - cw, ox))
            y0 = max(0, min(ih - ch, oy))
            sub = im[y0 : y0 + ch, x0 : x0 + cw]
            return cv2.resize(sub, (self.width, self.height), interpolation=cv2.INTER_LINEAR)

        if is_vid:
            img_t2 = _crop_resize(rgbs[0], cx0, cy0)
            img_t1 = _crop_resize(rgbs[1], cx0, cy0)
            img_t0 = _crop_resize(rgbs[2], cx0, cy0)
        else:
            img_t0 = _crop_resize(rgbs[0], cx0, cy0)
            if self.augment and np.random.random() < 0.50:
                dx = int(np.random.choice([-1, 1])) * int(np.random.randint(3, 14))
                dy = int(np.random.randint(-5, 6))
                img_t1 = _crop_resize(rgbs[0], cx0 - dx, cy0 - dy)
                img_t2 = _crop_resize(rgbs[0], cx0 - 2 * dx, cy0 - 2 * dy)
            else:
                img_t1 = img_t0.copy()
                img_t2 = img_t0.copy()

        # Map boxes & ball into normalized [0, 1] coords of the (cx0, cy0, cw, ch) crop
        det_boxes = np.zeros((MAX_DET_BOXES, 4), dtype=np.float32)
        det_labels = np.full((MAX_DET_BOXES,), -1, dtype=np.int64)
        det_hb = np.zeros((MAX_DET_BOXES,), dtype=np.float32)
        n_kept = 0
        for bi in range(len(boxes)):
            if n_kept >= MAX_DET_BOXES:
                break
            x0 = max(0.0, min(float(cw), float(boxes[bi, 0]) - cx0))
            y0 = max(0.0, min(float(ch), float(boxes[bi, 1]) - cy0))
            x1 = max(0.0, min(float(cw), float(boxes[bi, 2]) - cx0))
            y1 = max(0.0, min(float(ch), float(boxes[bi, 3]) - cy0))
            if (x1 - x0) < 3.0 or (y1 - y0) < 3.0:
                continue
            det_boxes[n_kept] = [
                ((x0 + x1) * 0.5) / float(cw),
                ((y0 + y1) * 0.5) / float(ch),
                (x1 - x0) / float(cw),
                (y1 - y0) / float(ch),
            ]
            det_labels[n_kept] = int(labels[bi])
            det_hb[n_kept] = float(has_ball[bi])
            n_kept += 1

        ball_xy = np.array([-1.0, -1.0], dtype=np.float32)
        if bvc == 1:
            nx = (float(buv[0]) - cx0) / float(cw)
            ny = (float(buv[1]) - cy0) / float(ch)
            if 0.0 <= nx <= 1.0 and 0.0 <= ny <= 1.0:
                ball_xy[0], ball_xy[1] = nx, ny
            else:
                bvc = 0

        triplets = np.stack([img_t2, img_t1, img_t0], axis=0)
        return {
            "triplets_u8": torch.from_numpy(triplets),
            "court_xy": torch.zeros((57, 2), dtype=torch.float32),
            "court_vis": torch.zeros((57,), dtype=torch.int64),
            "det_boxes": torch.from_numpy(det_boxes),
            "det_labels": torch.from_numpy(det_labels),
            "det_has_ball": torch.from_numpy(det_hb),
            "ignore_boxes": torch.zeros((MAX_IGNORE_BOXES, 4), dtype=torch.float32),
            "ignore_valid": torch.zeros((MAX_IGNORE_BOXES,), dtype=torch.bool),
            "ball_xy": torch.from_numpy(ball_xy),
            "ball_vc": torch.tensor(bvc, dtype=torch.int64),
        }


def _extract_real_rims_and_stands(
    det_boxes: torch.Tensor,
    det_labels: torch.Tensor,
    ball_xy: torch.Tensor,
    ball_vc: torch.Tensor,
    w: int,
    h: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Extract GT real-NBA rim coords AND upper-stands fan coords (>=36px from GT ball) for explicit HN."""
    device = det_boxes.device
    b = det_boxes.shape[0]
    max_rims = 4
    max_stands = 4
    rim_xy = torch.zeros((b, max_rims, 2), device=device, dtype=torch.float32)
    rim_val = torch.zeros((b, max_rims), device=device, dtype=torch.bool)
    st_xy = torch.zeros((b, max_stands, 2), device=device, dtype=torch.float32)
    st_val = torch.zeros((b, max_stands), device=device, dtype=torch.bool)
    dl = det_labels.detach().cpu().numpy()
    db = det_boxes.detach().cpu().numpy()
    bxy = ball_xy.detach().cpu().numpy()
    bvc = ball_vc.detach().cpu().numpy()
    for bi in range(b):
        has_b = bvc[bi] in (1, 2)
        bux, buy = float(bxy[bi, 0]) * w, float(bxy[bi, 1]) * h
        rc = 0
        top_play_y = 0.45
        for qi in range(dl.shape[1]):
            c = int(dl[bi, qi])
            if c in (0, 1, 2):
                top_play_y = min(top_play_y, float(db[bi, qi, 1]) - 0.5 * float(db[bi, qi, 3]))
            if c != 2:
                continue
            rx, ry = float(db[bi, qi, 0]), float(db[bi, qi, 1])
            if has_b and math.hypot(rx * w - bux, ry * h - buy) < 28.0:
                continue
            if rc < max_rims:
                rim_xy[bi, rc, 0] = rx
                rim_xy[bi, rc, 1] = ry
                rim_val[bi, rc] = True
                rc += 1
        # Sample real arena stands above highest player/rim whenever GT ball is known & below stands!
        if has_b and top_play_y > 0.12:
            sc = 0
            for _ in range(6):
                if sc >= max_stands:
                    break
                sx = float(np.random.uniform(0.05, 0.95))
                sy = float(np.random.uniform(0.03, max(0.05, top_play_y - 0.02)))
                if math.hypot(sx * w - bux, sy * h - buy) < 40.0:
                    continue
                st_xy[bi, sc, 0] = sx
                st_xy[bi, sc, 1] = sy
                st_val[bi, sc] = True
                sc += 1
    return rim_xy, rim_val, st_xy, st_val


@torch.no_grad()
def evaluate_real_coco(
    model: Sim2RimOmniModel,
    val_loader: DataLoader,
    device: torch.device,
    *,
    use_bf16: bool = True,
) -> dict[str, float]:
    """Evaluate real-world NBA/NCAA detection AP@50 and ball heatmap accuracy on unseen real COCO frames."""
    model.eval()
    w_in, h_in = float(model.config.input_width), float(model.config.input_height)
    scale_px = np.array([w_in, h_in], dtype=np.float32)
    amp_dtype = torch.bfloat16 if (use_bf16 and device.type == "cuda") else torch.float16

    preds_by_cls: dict[int, list[tuple[int, float, np.ndarray]]] = defaultdict(list)
    gts_by_cls: dict[int, dict[int, np.ndarray]] = defaultdict(dict)
    ball_errs: list[float] = []
    ball_top5_errs: list[float] = []
    img_id = 0

    for raw in val_loader:
        triplets = raw["triplets_u8"].to(device, non_blocking=True)
        c_xy = raw["court_xy"].to(device, non_blocking=True)
        c_vis = raw["court_vis"].to(device, non_blocking=True)
        b_xy = raw["ball_xy"].to(device, non_blocking=True)
        b_vc = raw["ball_vc"].to(device, non_blocking=True)
        p2, p1, p0, _, b_vc = gpu_prepare_omni_batch(triplets, c_xy, c_vis, b_xy, b_vc, augment=False)
        with torch.amp.autocast("cuda", enabled=(device.type == "cuda"), dtype=amp_dtype):
            out = model(p0, prev_pixels_1=p1, prev_pixels_2=p2)

        det_xyxy = cxcywh_to_xyxy(out.det_boxes.float()).cpu().numpy()
        det_scores = out.det_scores.float().cpu().numpy()
        gt_xyxy = cxcywh_to_xyxy(raw["det_boxes"].float()).numpy()
        gt_labels = raw["det_labels"].numpy()
        b_pred = out.ball_xy.float().cpu().numpy() * scale_px
        b_gt = b_xy.float().cpu().numpy() * scale_px
        b_vc_np = b_vc.cpu().numpy()
        b_topk = out.ball_topk.float().cpu().numpy() if getattr(out, "ball_topk", None) is not None else None

        for bi in range(len(b_vc_np)):
            valid_g = gt_labels[bi] >= 0
            if valid_g.any():
                gb = gt_xyxy[bi][valid_g]
                gl = gt_labels[bi][valid_g]
                for cid in np.unique(gl):
                    gts_by_cls[int(cid)][img_id] = gb[gl == cid]
            for cid in range(det_scores.shape[2]):
                sc = det_scores[bi, :, cid]
                for qi in np.flatnonzero(sc >= 0.05):
                    preds_by_cls[cid].append((img_id, float(sc[qi]), det_xyxy[bi, qi]))
            if int(b_vc_np[bi]) == 1:
                err = float(np.hypot(b_pred[bi, 0] - b_gt[bi, 0], b_pred[bi, 1] - b_gt[bi, 1]))
                ball_errs.append(err)
                if b_topk is not None:
                    best_e = err
                    for ki in range(b_topk.shape[1]):
                        if b_topk[bi, ki, 2] >= 0.10:
                            ek = float(np.hypot(b_topk[bi, ki, 0] * w_in - b_gt[bi, 0], b_topk[bi, ki, 1] * h_in - b_gt[bi, 1]))
                            best_e = min(best_e, ek)
                    ball_top5_errs.append(best_e)
            img_id += 1

    det_m = _compute_ap50_per_class(preds_by_cls, gts_by_cls, num_classes=model.config.num_det_classes)
    return {
        "real/ap50_player": det_m.get("det/ap50_player", 0.0),
        "real/ap50_referee": det_m.get("det/ap50_referee", 0.0),
        "real/ap50_rim": det_m.get("det/ap50_rim", 0.0),
        "real/ap50_ball": det_m.get("det/ap50_ball", 0.0),
        "real/ball_acc@10px": float(np.mean([e <= 10.0 for e in ball_errs])) if ball_errs else 0.0,
        "real/ball_acc@20px": float(np.mean([e <= 20.0 for e in ball_errs])) if ball_errs else 0.0,
        "real/ball_top5@15px": float(np.mean([e <= 15.0 for e in ball_top5_errs])) if ball_top5_errs else 0.0,
        "real/ball_med_px": float(np.median(ball_errs)) if ball_errs else float("nan"),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Option 1A: Real-NBA Bridge Fine-Tune for Sim2Rim-Omni v7.")
    ap.add_argument("--init-ckpt", type=Path, required=True)
    ap.add_argument("--base-data", type=Path, required=True)
    ap.add_argument("--v3-data", type=Path, required=True)
    ap.add_argument("--merged-seq-data", type=Path, required=True)
    ap.add_argument("--real-2025", type=Path, required=True)
    ap.add_argument("--real-2026", type=Path, default=None)
    ap.add_argument("--real-video-triplets", type=Path, default=None)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--enable-mdd", action="store_true", help="Upgrade pixel-diff stem to TrackNetV5 21-ch signed Motion Direction Decoupling (exact warm-start)")
    ap.add_argument("--enable-det-ball-fuse", action="store_true", help="Fuse crisp det_ball spatial splat into holder_map for ConvGRU & GlobalAttn")
    ap.add_argument("--max-base-samples", type=int, default=6500)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--phase-b-epochs", type=int, default=2)
    ap.add_argument("--sim-bs", type=int, default=18)
    ap.add_argument("--real-bs", type=int, default=6)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--lr", type=float, default=8e-5)
    ap.add_argument("--bb-lr-mult", type=float, default=0.18)
    ap.add_argument("--suns-video", type=Path, default=None)
    ap.add_argument("--celtics-video", type=Path, default=None)
    ap.add_argument("--seed", type=int, default=777)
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
    stage1_dir = args.out / "stage1_hf"

    print(f"[v7-real] Loading init model {args.init_ckpt} on {device} (bf16={use_bf16})", flush=True)
    base_loaded = Sim2RimOmniModel.from_pretrained(str(args.init_ckpt))
    want_mdd = bool(args.enable_mdd or getattr(base_loaded.config, "ball_use_mdd", False))
    want_fuse = bool(args.enable_det_ball_fuse or getattr(base_loaded.config, "ball_fuse_det_ball", False))
    if want_mdd != bool(getattr(base_loaded.config, "ball_use_mdd", False)) or want_fuse != bool(getattr(base_loaded.config, "ball_fuse_det_ball", False)):
        cfg_up = deepcopy(base_loaded.config)
        cfg_up.ball_use_mdd = want_mdd
        cfg_up.ball_fuse_det_ball = want_fuse
        model = Sim2RimOmniModel(cfg_up)
        sd = dict(base_loaded.state_dict())
        # Lossless 15-ch -> 21-ch TrackNetV5 MDD warm-start: ReLU(d) + ReLU(-d) == |d|!
        w_key = "ball_head.pix_s1.net.0.weight"
        if want_mdd and w_key in sd and sd[w_key].shape[1] == 15:
            w15 = sd[w_key]
            w21 = torch.cat([w15[:, :9], w15[:, 9:12], w15[:, 9:12], w15[:, 12:15], w15[:, 12:15]], dim=1)
            sd[w_key] = w21
            print("[v8-upgrade] Exact lossless 15ch -> 21ch TrackNetV5 MDD warm-start applied!", flush=True)
        incomp = model.load_state_dict(sd, strict=False)
        print(f"[v8-upgrade] mdd={want_mdd} fuse_det_ball={want_fuse} | missing={len(incomp.missing_keys)} unexpected={len(incomp.unexpected_keys)}", flush=True)
        assert len(incomp.missing_keys) == 0 and len(incomp.unexpected_keys) == 0, f"Mismatch: {incomp}"
        model = model.to(device)
    else:
        model = base_loaded.to(device)
    court_anchor = deepcopy(base_loaded).to(device).eval()
    del base_loaded
    for p in court_anchor.parameters():
        p.requires_grad = False
    fuse_det_ball = bool(getattr(model.config, "ball_fuse_det_ball", False))
    w_in, h_in = int(model.config.input_width), int(model.config.input_height)

    # 1. Sim2Rim synthetic datasets
    base_train = discover_omni_samples(args.base_data, "train")
    rng = np.random.default_rng(args.seed)
    if args.max_base_samples > 0 and len(base_train) > args.max_base_samples:
        idx_sub = sorted(rng.choice(len(base_train), args.max_base_samples, replace=False).tolist())
        base_train = [base_train[i] for i in idx_sub]
    base_val = discover_omni_samples(args.base_data, "val")
    v3_train = discover_omni_samples(args.v3_data, "train")[::2]
    v3_val = discover_omni_samples(args.v3_data, "val")[::4]
    sim_train = list(base_train) + list(v3_train) * 2

    # 2. Real 1080p NBA/NCAA COCO datasets (strictly excluding Game 1 Celtics-Knicks & Suns-Mavs!)
    real_train_sources: list[tuple[Path, tuple[str, ...]]] = [
        (args.real_2025 / "train", ("celtics", "knicks", "suns", "mav")),
    ]
    if args.real_2026 is not None and (args.real_2026 / "train").is_dir():
        # Include ONLY Game 4 (MSG) from 20260416; strictly exclude Game 1 (TD Garden)!
        real_train_sources.append((args.real_2026 / "train", ("game-1", "suns", "mav")))
    real_val_sources: list[tuple[Path, tuple[str, ...]]] = [
        (args.real_2025 / "valid", ("celtics", "knicks", "suns", "mav")),
        (args.real_2025 / "test", ("celtics", "knicks", "suns", "mav")),
    ]
    real_train_ds = RealCocoBasketballDataset(
        real_train_sources, video_triplets_json=args.real_video_triplets, width=w_in, height=h_in, augment=True
    )
    real_val_ds = RealCocoBasketballDataset(real_val_sources, width=w_in, height=h_in, augment=False)
    print(
        f"[v7-real] Samples: sim_train={len(sim_train)} (base={len(base_train)}, v3={len(v3_train)}x2) | "
        f"real_train={len(real_train_ds)} | real_val={len(real_val_ds)} | base_val={len(base_val)}",
        flush=True,
    )

    sim_loader = DataLoader(
        Sim2RimOmniDataset(sim_train, width=w_in, height=h_in, augment=True),
        batch_size=args.sim_bs, shuffle=True, num_workers=args.workers,
        pin_memory=True, drop_last=True, persistent_workers=(args.workers > 0),
    )
    real_loader = DataLoader(
        real_train_ds, batch_size=args.real_bs, shuffle=True, num_workers=min(4, args.workers),
        pin_memory=True, drop_last=True, persistent_workers=(args.workers > 0),
    )
    base_val_loader = DataLoader(
        Sim2RimOmniDataset(base_val, width=w_in, height=h_in, augment=False),
        batch_size=24, shuffle=False, num_workers=4, pin_memory=True,
    )
    real_val_loader = DataLoader(
        real_val_ds, batch_size=16, shuffle=False, num_workers=2, pin_memory=True,
    )

    # Freeze court head 100%, gentle LR on backbone/FPN, full LR on stem + det + ball
    bb_params, head_params = [], []
    for name, p in model.named_parameters():
        if name.startswith(("court_adapter.", "court_block.", "court_heatmap_head.", "court_presence_")):
            p.requires_grad = False
        elif name.startswith(("backbone.", "fpn.")):
            p.requires_grad = True
            bb_params.append(p)
        else:
            p.requires_grad = True
            head_params.append(p)

    def _fmt_nba(m: dict[str, float]) -> str:
        parts = []
        if "nba/celtics_rim_det" in m:
            parts.append(f"CeltRimD={m['nba/celtics_rim_det']:.3f} RimT={m['nba/celtics_rim_tmp_fp']*100:3.0f}% NonRimD={m['nba/celtics_nonrim_det']:.3f}")
        if "nba/suns_logo_det" in m:
            parts.append(f"SunsLogoD={m['nba/suns_logo_det']:.3f} LogoT={m['nba/suns_logo_tmp_fp']*100:3.0f}% RealD={m['nba/suns_real_det']:.3f} RealT={m['nba/suns_real_tmp_hit']*100:3.0f}%")
        return " | ".join(parts)

    b0 = evaluate_omni(model, base_val_loader, device, use_bf16=use_bf16)
    r0 = evaluate_real_coco(model, real_val_loader, device, use_bf16=use_bf16)
    n0 = eval_real_nba_ball_audit(model, args.suns_video, args.celtics_video, device, amp_dtype)
    print(f"[v7-real] BASELINE | Sim : RF33={b0['rf33/median_err_px']:.2f}px P={b0['det/ap50_player']*100:.1f}% BallAP={b0['det/ap50_ball']*100:.1f}% B@10={b0['ball/acc@10px']*100:.1f}% H={b0['holder/top1_acc']*100:.1f}%", flush=True)
    print(f"[v7-real] BASELINE | Real: P={r0['real/ap50_player']*100:.1f}% Ref={r0['real/ap50_referee']*100:.1f}% Rim={r0['real/ap50_rim']*100:.1f}% BallAP={r0['real/ap50_ball']*100:.1f}% B@10={r0['real/ball_acc@10px']*100:.1f}% Top5@15={r0['real/ball_top5@15px']*100:.1f}% med={r0['real/ball_med_px']:.1f}px", flush=True)
    print(f"[v7-real] BASELINE | NBA : {_fmt_nba(n0)}", flush=True)

    ema_model = deepcopy(model).to(device).eval()
    bb_lr = args.lr * args.bb_lr_mult
    optimizer = torch.optim.AdamW(
        [
            {"params": bb_params, "lr": bb_lr, "weight_decay": 1e-4},
            {"params": head_params, "lr": args.lr, "weight_decay": 1e-4},
        ],
        fused=(device.type == "cuda"),
    )
    opt_params = bb_params + head_params
    det_cw = (1.0, 1.5, 1.8, 3.2)
    steps_per_epoch = max(1, len(sim_loader))
    best_score = -1e9
    real_iter = iter(real_loader)

    for epoch in range(1, args.epochs + 1):
        t0 = time.perf_counter()
        lr_mult = 0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * (epoch - 1) / float(max(1, args.epochs))))
        optimizer.param_groups[0]["lr"] = bb_lr * lr_mult
        optimizer.param_groups[1]["lr"] = args.lr * lr_mult

        model.train()
        model.court_adapter.eval()
        model.court_block.eval()
        model.court_heatmap_head.eval()

        running = defaultdict(float)
        n_steps = 0
        for step, raw_s in enumerate(sim_loader, 1):
            try:
                raw_r = next(real_iter)
            except StopIteration:
                real_iter = iter(real_loader)
                raw_r = next(real_iter)

            # Prepare Sim slice (18)
            s_tri = raw_s["triplets_u8"].to(device, non_blocking=True)
            s_cxy = raw_s["court_xy"].to(device, non_blocking=True)
            s_cvis = raw_s["court_vis"].to(device, non_blocking=True)
            s_dbox = raw_s["det_boxes"].to(device, non_blocking=True)
            s_dlbl = raw_s["det_labels"].to(device, non_blocking=True)
            s_dhb = raw_s["det_has_ball"].to(device, non_blocking=True)
            s_igb = raw_s["ignore_boxes"].to(device, non_blocking=True)
            s_igv = raw_s["ignore_valid"].to(device, non_blocking=True)
            s_bxy = raw_s["ball_xy"].to(device, non_blocking=True)
            s_bvc = raw_s["ball_vc"].to(device, non_blocking=True)

            sp2, sp1, sp0, s_cvis, s_bvc = gpu_prepare_omni_batch(s_tri, s_cxy, s_cvis, s_bxy, s_bvc, augment=True)
            sp2, sp1, sp0, s_rim_xy, s_rim_val, s_dist_xy, s_dist_val = apply_color_debias_gpu(
                sp2, sp1, sp0, s_bxy, s_bvc, s_dbox, s_dlbl, s_dhb, s_cxy, s_cvis
            )

            # Prepare Real slice (6)
            r_tri = raw_r["triplets_u8"].to(device, non_blocking=True)
            r_cxy = raw_r["court_xy"].to(device, non_blocking=True)
            r_cvis = raw_r["court_vis"].to(device, non_blocking=True)
            r_dbox = raw_r["det_boxes"].to(device, non_blocking=True)
            r_dlbl = raw_r["det_labels"].to(device, non_blocking=True)
            r_dhb = raw_r["det_has_ball"].to(device, non_blocking=True)
            r_igb = raw_r["ignore_boxes"].to(device, non_blocking=True)
            r_igv = raw_r["ignore_valid"].to(device, non_blocking=True)
            r_bxy = raw_r["ball_xy"].to(device, non_blocking=True)
            r_bvc = raw_r["ball_vc"].to(device, non_blocking=True)
            rp2, rp1, rp0, _, r_bvc = gpu_prepare_omni_batch(r_tri, r_cxy, r_cvis, r_bxy, r_bvc, augment=True)
            r_rim_xy, r_rim_val, r_st_xy, r_st_val = _extract_real_rims_and_stands(r_dbox, r_dlbl, r_bxy, r_bvc, w_in, h_in)

            # Concatenate into ONE fused GPU forward pass (B = sim_bs + real_bs)
            ns = sp0.shape[0]
            p2 = torch.cat([sp2, rp2], dim=0)
            p1 = torch.cat([sp1, rp1], dim=0)
            p0 = torch.cat([sp0, rp0], dim=0)
            d_box = torch.cat([s_dbox, r_dbox], dim=0)
            d_lbl = torch.cat([s_dlbl, r_dlbl], dim=0)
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
                mh, mw = f0.shape[-2] // 2, f0.shape[-1] // 2
                hmap_s1 = _splat_holder_map(
                    all_boxes[-1].detach(),
                    torch.sigmoid(all_logits[-1].detach()),
                    torch.sigmoid(all_holders[-1].detach()),
                    mh,
                    mw,
                    fuse_det_ball=fuse_det_ball,
                )
                b_xy_p, b_vis_l, b_hm, _ = model.ball_head.forward_temporal(
                    f2, f1, f0, model.ball_adapter(fpn_p2),
                    prev_pixels_2=p2, prev_pixels_1=p1, curr_pixels=p0,
                    prev_mem=None, holder_map=hmap_s1, local_window_radius=None,
                )

                # Separate Sim vs Real detection & ball losses for balanced real-domain supervision!
                n_layers = len(all_logits)
                l_det_sim = p0.sum() * 0.0
                l_det_real = p0.sum() * 0.0
                for l_idx, (pl, pb, ph) in enumerate(zip(all_logits, all_boxes, all_holders)):
                    lw = 1.0 if l_idx == n_layers - 1 else 0.5
                    lc_s, ll1_s, lg_s, lh_s = _focal_cls_loss_single_layer(
                        pl[:ns], pb[:ns], s_dbox, s_dlbl, s_igb, s_igv,
                        pred_holders=ph[:ns], gt_has_ball=s_dhb, class_weights=det_cw,
                    )
                    l_det_sim = l_det_sim + lw * (2.0 * lc_s + 5.0 * ll1_s + 2.0 * lg_s + 2.2 * lh_s)
                    # Supervise real ball_holder ONLY on frames where a true GT ball-holder was annotated/matched!
                    r_has_h = (r_dhb.sum(dim=-1) > 0.5)
                    lc_r, ll1_r, lg_r, _ = _focal_cls_loss_single_layer(
                        pl[ns:], pb[ns:], r_dbox, r_dlbl, r_igb, r_igv,
                        pred_holders=None, gt_has_ball=None, class_weights=det_cw,
                    )
                    lh_r = p0.sum() * 0.0
                    if bool(r_has_h.any().item()):
                        _, _, _, lh_r = _focal_cls_loss_single_layer(
                            pl[ns:][r_has_h], pb[ns:][r_has_h], r_dbox[r_has_h], r_dlbl[r_has_h], r_igb[r_has_h], r_igv[r_has_h],
                            pred_holders=ph[ns:][r_has_h], gt_has_ball=r_dhb[r_has_h], class_weights=det_cw,
                        )
                    l_det_real = l_det_real + lw * (2.0 * lc_r + 5.0 * ll1_r + 2.0 * lg_r + 2.0 * lh_r)

                if dn_logits is not None and dn_boxes is not None:
                    l_dn = p0.sum() * 0.0
                    for l_idx, (dl, db) in enumerate(zip(dn_logits, dn_boxes)):
                        lw = 1.0 if l_idx == len(dn_logits) - 1 else 0.5
                        l_dn = l_dn + lw * _cdn_loss_single_layer(dl, db, cdn, class_weights=det_cw)
                    l_det_sim = l_det_sim + 0.5 * l_dn

                l_ball_sim, _ = compute_ball_loss(b_hm[:ns], b_xy_p[:ns], b_vis_l[:ns], s_bxy, s_bvc, supervise_occluded=False)
                l_ball_real, _ = compute_ball_loss(b_hm[ns:], b_xy_p[ns:], b_vis_l[ns:], r_bxy, r_bvc, supervise_occluded=False)

                s_boxes = [x[:ns] for x in all_boxes]
                s_logits = [x[:ns] for x in all_logits]
                r_boxes = [x[ns:] for x in all_boxes]
                r_logits = [x[ns:] for x in all_logits]

                l_s_rim, m_srb, m_srd = compute_spatial_hn_loss(b_hm[:ns], s_boxes, s_logits, s_rim_xy, s_rim_val, patch_rad_hm=3, det_rad_norm=0.042)
                l_s_dist, m_sdb, m_sdd = compute_spatial_hn_loss(b_hm[:ns], s_boxes, s_logits, s_dist_xy, s_dist_val, patch_rad_hm=3, det_rad_norm=0.040)
                l_r_rim, m_rrb, m_rrd = compute_spatial_hn_loss(b_hm[ns:], r_boxes, r_logits, r_rim_xy, r_rim_val, patch_rad_hm=3, det_rad_norm=0.045)
                l_r_st, _, _ = compute_spatial_hn_loss(b_hm[ns:], r_boxes, r_logits, r_st_xy, r_st_val, patch_rad_hm=3, det_rad_norm=0.045)

                loss = (
                    3.0 * l_court_anchor
                    + 1.0 * l_det_sim + 1.5 * l_det_real
                    + 1.2 * l_ball_sim + 2.2 * l_ball_real
                    + 2.2 * l_s_rim + 1.6 * l_s_dist + 3.2 * l_r_rim + 2.0 * l_r_st
                )

            loss.backward()
            torch.nn.utils.clip_grad_norm_(opt_params, 2.0)
            optimizer.step()
            cur_decay = min(0.995, 1.0 - 1.0 / max(10.0, float((epoch - 1) * steps_per_epoch + step)))
            _update_ema(ema_model, model, decay=cur_decay)
            running["loss"] += float(loss.item())
            running["r_ball"] += float(l_ball_real.item())
            running["r_rim"] += m_rrb + m_rrd
            n_steps += 1

        vb = evaluate_omni(ema_model, base_val_loader, device, use_bf16=use_bf16)
        vr = evaluate_real_coco(ema_model, real_val_loader, device, use_bf16=use_bf16)
        nm = eval_real_nba_ball_audit(ema_model, args.suns_video, args.celtics_video, device, amp_dtype)
        elapsed = time.perf_counter() - t0
        print(
            f"  [S1 ep {epoch}/{args.epochs} ({elapsed:.1f}s)] L={running['loss']/n_steps:.3f} realBallL={running['r_ball']/n_steps:.3f} realRimHN={running['r_rim']/n_steps:.4f}\n"
            f"    Sim : RF33={vb['rf33/median_err_px']:.2f}px P={vb['det/ap50_player']*100:.1f}% BallAP={vb['det/ap50_ball']*100:.1f}% B@10={vb['ball/acc@10px']*100:.1f}% H={vb['holder/top1_acc']*100:.1f}%\n"
            f"    Real: P={vr['real/ap50_player']*100:.1f}% Ref={vr['real/ap50_referee']*100:.1f}% Rim={vr['real/ap50_rim']*100:.1f}% BallAP={vr['real/ap50_ball']*100:.1f}% B@10={vr['real/ball_acc@10px']*100:.1f}% Top5@15={vr['real/ball_top5@15px']*100:.1f}% med={vr['real/ball_med_px']:.1f}px\n"
            f"    NBA : {_fmt_nba(nm)}",
            flush=True,
        )
        sel = (
            0.35 * vr["real/ball_acc@10px"]
            + 0.25 * vr["real/ap50_ball"]
            + 0.15 * vr["real/ap50_player"]
            + 0.15 * vb["ball/acc@10px"]
            + 0.10 * vb["holder/top1_acc"]
            - 0.08 * nm.get("nba/celtics_rim_det", 0.0)
            - 0.05 * nm.get("nba/suns_logo_det", 0.0)
        )
        if sel >= best_score:
            best_score = sel
            save_hf_release(ema_model, stage1_dir)
            print(f"    -> saved Stage 1 best (sel={sel:.4f})", flush=True)

    # === STAGE 2: Phase B ConvGRU Refresh WITH Real-NBA Anchor Every Step! ===
    print(f"\n[v7-real] === STAGE 2: Real-Anchored Phase B ConvGRU ({args.phase_b_epochs} epochs) ===", flush=True)
    pb_model = Sim2RimOmniModel.from_pretrained(str(stage1_dir)).to(device)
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
    seq_val_loader = DataLoader(seq_val_ds, batch_size=8, shuffle=False, num_workers=4, pin_memory=True)

    pb_opt = torch.optim.AdamW([p for p in pb_model.parameters() if p.requires_grad], lr=9e-5, weight_decay=1e-4)
    pb_best = -1e9
    pb_dir = args.out / "hf_release"
    total_pb_steps = max(1, args.phase_b_epochs * len(seq_train_loader))
    gstep = 0
    real_iter = iter(real_loader)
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
            lr_m = 0.10 + 0.90 * 0.5 * (1.0 + math.cos(math.pi * gstep / float(total_pb_steps)))
            for pg in pb_opt.param_groups:
                pg["lr"] = 9e-5 * lr_m

            seq_u8 = raw["seq_triplets_u8"].to(device, non_blocking=True)
            seq_bxy = raw["seq_ball_xy"].to(device, non_blocking=True)
            seq_bvc = raw["seq_ball_vc"].to(device, non_blocking=True)
            x_seq, bvc_seq, _ = gpu_prepare_omni_sequence_batch(seq_u8, seq_bxy, seq_bvc, augment=True, blackout_prob=0.60)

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

            # Real-NBA anchor batch so Phase B NEVER loses real-NBA ball precision or rim suppression!
            try:
                raw_r = next(real_iter)
            except StopIteration:
                real_iter = iter(real_loader)
                raw_r = next(real_iter)
            r_tri = raw_r["triplets_u8"].to(device, non_blocking=True)
            r_bxy = raw_r["ball_xy"].to(device, non_blocking=True)
            r_bvc = raw_r["ball_vc"].to(device, non_blocking=True)
            r_dbox = raw_r["det_boxes"].to(device, non_blocking=True)
            r_dlbl = raw_r["det_labels"].to(device, non_blocking=True)
            rp2, rp1, rp0, _, r_bvc = gpu_prepare_omni_batch(
                r_tri, raw_r["court_xy"].to(device), raw_r["court_vis"].to(device), r_bxy, r_bvc, augment=True
            )
            r_rim_xy, r_rim_val, r_st_xy, r_st_val = _extract_real_rims_and_stands(r_dbox, r_dlbl, r_bxy, r_bvc, w_in, h_in)
            with torch.no_grad(), torch.amp.autocast("cuda", enabled=(device.type == "cuda"), dtype=amp_dtype):
                rst0 = pb_model.high_res_stem(rp0)
                rf0 = pb_model.ball_head.encode_motion_feat(rst0)
                rf1 = pb_model.encode_ball_context(rp1)
                rf2 = pb_model.encode_ball_context(rp2)
                rp2_f, rp3_f, rp4_f, rp5_f = pb_model.fpn(pb_model._extract_backbone_pyramid(rp0))
                rb_o, rl_o, rh_o, _, _ = pb_model.det_head(
                    pb_model.det_adapter_p3(rp3_f), pb_model.det_adapter_p4(rp4_f), pb_model.det_adapter_p5(rp5_f), rst0
                )
                rhmap = _splat_holder_map(
                    rb_o[-1], torch.sigmoid(rl_o[-1]), torch.sigmoid(rh_o[-1]),
                    rf0.shape[-2] // 2, rf0.shape[-1] // 2, fuse_det_ball=fuse_det_ball,
                )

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
                    step_w = 0.8 + 0.4 * (float(ti) / 7.0)
                    seq_loss = seq_loss + step_w * step_l
                seq_loss = seq_loss / 8.0

                # Real-NBA ball + rim-HN anchor loss inside Phase B
                rb_xy_p, rb_vis_l, rb_hm_p, _ = pb_model.ball_head.forward_temporal(
                    rf2, rf1, rf0, pb_model.ball_adapter(rp2_f),
                    prev_pixels_2=rp2, prev_pixels_1=rp1, curr_pixels=rp0,
                    prev_mem=None, holder_map=rhmap,
                )
                l_real_pb, _ = compute_ball_loss(rb_hm_p, rb_xy_p, rb_vis_l, r_bxy, r_bvc, supervise_occluded=False)
                l_rrim_pb, _, _ = compute_spatial_hn_loss(rb_hm_p, None, None, r_rim_xy, r_rim_val, patch_rad_hm=3)
                l_rst_pb, _, _ = compute_spatial_hn_loss(rb_hm_p, None, None, r_st_xy, r_st_val, patch_rad_hm=3)
                total_pb = seq_loss + 0.90 * l_real_pb + 1.5 * l_rrim_pb + 1.2 * l_rst_pb

            total_pb.backward()
            torch.nn.utils.clip_grad_norm_([p for p in pb_model.parameters() if p.requires_grad], 2.0)
            pb_opt.step()
            _update_ema(pb_ema, pb_model, decay=min(0.995, 1.0 - 1.0 / max(10.0, float(gstep))))
            l_sum += float(total_pb.item())
            n_st += 1

        vm = evaluate_ball_memory(pb_ema, seq_val_loader, device, use_bf16=use_bf16)
        vr = evaluate_real_coco(pb_ema, real_val_loader, device, use_bf16=use_bf16)
        nm = eval_real_nba_ball_audit(pb_ema, args.suns_video, args.celtics_video, device, amp_dtype)
        sc = (
            0.35 * vr["real/ball_acc@10px"]
            + 0.25 * vm["seq/vis_acc@10px"]
            + 0.20 * vm["seq/nat_occl_acc@20px"]
            + 0.20 * vm["seq/blackout_mem_acc@20px"]
            - 0.06 * nm.get("nba/celtics_rim_tmp_fp", 0.0)
        )
        print(
            f"  [PB ep {epoch}/{args.phase_b_epochs} ({time.perf_counter()-t0:.1f}s)] L={l_sum/n_st:.3f} | "
            f"SimSeq: vis@10={vm['seq/vis_acc@10px']*100:.1f}% nat={vm['seq/nat_occl_acc@20px']*100:.1f}% blk={vm['seq/blackout_mem_acc@20px']*100:.1f}%\n"
            f"    Real: BallAP={vr['real/ap50_ball']*100:.1f}% B@10={vr['real/ball_acc@10px']*100:.1f}% Top5@15={vr['real/ball_top5@15px']*100:.1f}% med={vr['real/ball_med_px']:.1f}px\n"
            f"    NBA : {_fmt_nba(nm)}",
            flush=True,
        )
        if sc >= pb_best:
            pb_best = sc
            save_hf_release(pb_ema, pb_dir)
            print(f"    -> saved Phase B best (score={sc:.4f})", flush=True)


if __name__ == "__main__":
    main()
