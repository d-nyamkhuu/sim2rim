"""Zero-shot real-footage evaluation suite for Sim2Rim-Omni.

Evaluates ALL 3 heads on unseen real NBA / pro basketball benchmarks:
  1. Court 57->33 keypoints on Roboflow-33 v22 (valid/test splits).
  2. Player / Referee / Rim / Ball detection AP@50 on Roboflow basketball-player-detection-2
     (or any YOLO-format real basketball detection dataset).
  3. Streaming video inference on real NBA broadcast footage (e.g. suns_mavs_full.mp4),
     measuring continuous ball tracking recall, player/ref counts, court lock rate, and
     saving visual diagnostic contact sheets.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch

from tools.court_kp.calibration import evaluate_keypoints, solve_camera_3d
from tools.court_kp.schema import ext57_to_roboflow33

from .dataset import IMAGENET_MEAN, IMAGENET_STD
from .hf_model import DEFAULT_DET_CLASSES, Sim2RimOmniModel
from .losses import cxcywh_to_xyxy
from .train import _compute_ap50_per_class


def _preprocess_bgr(bgr: np.ndarray, width: int, height: int, device: torch.device) -> torch.Tensor:
    rgb = cv2.cvtColor(cv2.resize(bgr, (width, height), interpolation=cv2.INTER_LINEAR), cv2.COLOR_BGR2RGB)
    arr = (rgb.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
    return torch.from_numpy(arr.transpose(2, 0, 1)).unsqueeze(0).to(device)


@torch.no_grad()
def eval_roboflow33_court(model: Sim2RimOmniModel, rf_root: Path, device: torch.device) -> dict[str, float]:
    """Evaluate Head 1 (57->33 court keypoints) zero-shot on Roboflow-33 v22."""
    w_in, h_in = model.config.input_width, model.config.input_height
    out_summary: dict[str, float] = {}
    for split in ("valid", "test"):
        img_dir = rf_root / split / "images"
        lbl_dir = rf_root / split / "labels"
        if not img_dir.is_dir():
            continue
        p33_all, c33_all, g33_all, v33_all = [], [], [], []
        for ip in sorted(img_dir.glob("*.jpg")):
            lp = lbl_dir / f"{ip.stem}.txt"
            if not lp.is_file():
                continue
            lines = [ln.strip() for ln in lp.read_text().splitlines() if ln.strip()]
            if not lines:
                continue
            parts = [float(x) for x in lines[0].split()]
            if len(parts) < 5 + 33 * 3:
                continue
            kp_raw = np.array(parts[5 : 5 + 33 * 3], dtype=np.float32).reshape(33, 3)
            bgr = cv2.imread(str(ip))
            if bgr is None:
                continue
            oh, ow = bgr.shape[:2]
            x = _preprocess_bgr(bgr, w_in, h_in, device)
            out = model(x)
            p57 = out.court_coords[0].float().cpu().numpy() * np.array([1280.0, 720.0], dtype=np.float32)
            c57 = out.court_scores[0].float().cpu().numpy()
            p33, c33 = ext57_to_roboflow33(p57), ext57_to_roboflow33(c57)
            g33 = np.stack([kp_raw[:, 0] * 1280.0, kp_raw[:, 1] * 720.0], axis=-1)
            v33 = kp_raw[:, 2].astype(np.int64)
            p33_all.append(p33)
            c33_all.append(c33)
            g33_all.append(g33)
            v33_all.append(v33)
        if p33_all:
            m = evaluate_keypoints(
                np.stack(p33_all),
                np.stack(c33_all),
                np.stack(g33_all),
                np.stack(v33_all),
                image_size=(1280, 720),
            )
            for k, v in m.items():
                out_summary[f"rf33_{split}/{k}"] = round(float(v), 4)
            out_summary[f"rf33_{split}/n_images"] = float(len(p33_all))
    return out_summary


@torch.no_grad()
def eval_yolo_det_dataset(
    model: Sim2RimOmniModel,
    ds_root: Path,
    device: torch.device,
    *,
    class_name_map: dict[str, int] | None = None,
    score_thresh: float = 0.05,
) -> dict[str, float]:
    """Zero-shot AP@50 evaluation on a real YOLO-format basketball detection dataset."""
    import yaml

    yaml_p = ds_root / "data.yaml"
    if not yaml_p.is_file():
        return {}
    cfg = yaml.safe_load(yaml_p.read_text())
    raw_names = cfg.get("names", {})
    if isinstance(raw_names, list):
        raw_names = {i: n for i, n in enumerate(raw_names)}
    default_map = {
        "player": 0,
        "player-in-possession": 0,
        "player-jump-shot": 0,
        "player-layup-dunk": 0,
        "player-shot-block": 0,
        "referee": 1,
        "rim": 2,
        "hoop": 2,
        "ball": 3,
        "basketball": 3,
    }
    cmap = class_name_map or default_map
    src_to_omni: dict[int, int] = {}
    for sid, sname in raw_names.items():
        key = str(sname).strip().lower().replace("_", "-")
        if key in cmap:
            src_to_omni[int(sid)] = cmap[key]

    w_in, h_in = model.config.input_width, model.config.input_height
    results: dict[str, float] = {}
    for split in ("valid", "test"):
        img_dir = ds_root / split / "images"
        lbl_dir = ds_root / split / "labels"
        if not img_dir.is_dir():
            continue
        preds_by_cls: dict[int, list[tuple[int, float, np.ndarray]]] = defaultdict(list)
        gts_by_cls: dict[int, dict[int, np.ndarray]] = defaultdict(dict)
        img_id = 0
        for ip in sorted(img_dir.glob("*.jpg")) + sorted(img_dir.glob("*.png")):
            lp = lbl_dir / f"{ip.stem}.txt"
            if not lp.is_file():
                continue
            bgr = cv2.imread(str(ip))
            if bgr is None:
                continue
            gt_per_c: dict[int, list[list[float]]] = defaultdict(list)
            for ln in lp.read_text().splitlines():
                parts = ln.strip().split()
                if len(parts) < 5:
                    continue
                sid = int(float(parts[0]))
                if sid not in src_to_omni:
                    continue
                cx, cy, bw, bh = [float(v) for v in parts[1:5]]
                gt_per_c[src_to_omni[sid]].append([cx - 0.5 * bw, cy - 0.5 * bh, cx + 0.5 * bw, cy + 0.5 * bh])
            for c_id, blist in gt_per_c.items():
                gts_by_cls[c_id][img_id] = np.asarray(blist, dtype=np.float32)

            x = _preprocess_bgr(bgr, w_in, h_in, device)
            out = model(x)
            det_xyxy = cxcywh_to_xyxy(out.det_boxes[0].float()).cpu().numpy()
            det_sc = out.det_scores[0].float().cpu().numpy()
            for c_id in range(det_sc.shape[1]):
                for qi in np.flatnonzero(det_sc[:, c_id] >= score_thresh):
                    preds_by_cls[c_id].append((img_id, float(det_sc[qi, c_id]), det_xyxy[qi]))
            img_id += 1

        if img_id > 0:
            ap = _compute_ap50_per_class(preds_by_cls, gts_by_cls, num_classes=4)
            for k, v in ap.items():
                results[f"rf_det_{split}/{k}"] = round(float(v), 4) if not np.isnan(v) else float("nan")
            results[f"rf_det_{split}/n_images"] = float(img_id)
    return results


@torch.no_grad()
def eval_real_nba_video(
    model: Sim2RimOmniModel,
    video_path: Path,
    out_dir: Path,
    device: torch.device,
    *,
    max_frames: int = 540,
    det_thresh: float = 0.35,
    sheet_stride: int = 20,
) -> dict[str, float]:
    """Run true streaming inference (1 backbone pass/frame) on real NBA video + save visual sheet."""
    out_dir.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")
    w_in, h_in = model.config.input_width, model.config.input_height
    prev_f1: torch.Tensor | None = None
    prev_f2: torch.Tensor | None = None
    prev_mem: torch.Tensor | None = None

    colors = {
        0: (60, 220, 255),   # player: cyan/yellow
        1: (255, 160, 40),   # referee: blue-orange
        2: (80, 255, 120),   # rim: green
        3: (0, 120, 255),    # det ball: orange
    }
    n_frames = 0
    n_court_locked = 0
    n_ball_temporal = 0
    n_ball_occl = 0
    n_ball_det = 0
    n_ball_union = 0
    n_holder_locked = 0
    player_counts: list[int] = []
    ref_counts: list[int] = []
    tiles: list[np.ndarray] = []

    while n_frames < max_frames:
        ok, bgr = cap.read()
        if not ok:
            break
        oh, ow = bgr.shape[:2]
        x = _preprocess_bgr(bgr, w_in, h_in, device)
        out = model(x, prev_feat_1=prev_f1, prev_feat_2=prev_f2, prev_mem=prev_mem)
        prev_f2 = prev_f1 if prev_f1 is not None else out.curr_ball_feat
        prev_f1 = out.curr_ball_feat
        # Update long-horizon ConvGRU memory at 3 Hz (every 10th frame at 30fps) to match training stride-10 cadence!
        if getattr(out, "curr_ball_mem", None) is not None and (prev_mem is None or n_frames % 10 == 0):
            prev_mem = out.curr_ball_mem

        # 1. Court check
        p57 = out.court_coords[0].float().cpu().numpy() * np.array([ow, oh], dtype=np.float32)
        c57 = out.court_scores[0].float().cpu().numpy()
        cal = solve_camera_3d(p57, c57, (ow, oh), league="nba", min_conf=0.45)
        locked = bool(cal.ok)
        if locked:
            n_court_locked += 1

        # 2. Detections + Ball-Holder
        det_xyxy = cxcywh_to_xyxy(out.det_boxes[0].float()).cpu().numpy()
        det_sc = out.det_scores[0].float().cpu().numpy()
        det_h = (
            out.det_holder_scores[0].float().cpu().numpy()
            if getattr(out, "det_holder_scores", None) is not None
            else np.zeros((det_sc.shape[0],), dtype=np.float32)
        )
        max_sc = det_sc.max(axis=1)
        max_cls = det_sc.argmax(axis=1)
        keep = np.flatnonzero(max_sc >= det_thresh)
        n_pl = int(np.sum(max_cls[keep] == 0))
        n_rf = int(np.sum(max_cls[keep] == 1))
        has_det_ball = bool(np.any(max_cls[keep] == 3))
        holder_comb = det_sc[:, 0] * det_h
        top_holder_q = int(np.argmax(holder_comb))
        top_holder_p = float(holder_comb[top_holder_q])
        if locked:
            player_counts.append(n_pl)
            ref_counts.append(n_rf)
            if top_holder_p >= 0.30:
                n_holder_locked += 1

        # 3. Temporal ball (visible + occluded)
        b_xy = out.ball_xy[0].float().cpu().numpy() * np.array([ow, oh], dtype=np.float32)
        b_vp = out.ball_vis_probs[0].float().cpu().numpy()
        p_ball_present = float(b_vp[1] + b_vp[2])  # clear + hard_blur
        p_ball_occl = float(b_vp[3])
        has_tmp_ball = p_ball_present >= 0.45
        has_occl_ball = (not has_tmp_ball) and ((p_ball_present + p_ball_occl) >= 0.55)
        if locked:
            if has_tmp_ball:
                n_ball_temporal += 1
            if has_occl_ball:
                n_ball_occl += 1
            if has_det_ball:
                n_ball_det += 1
            if has_tmp_ball or has_det_ball or has_occl_ball:
                n_ball_union += 1

        if n_frames % sheet_stride == 0 and len(tiles) < 16:
            vis = bgr.copy()
            for ki in range(57):
                if c57[ki] >= 0.45:
                    cv2.circle(vis, (int(p57[ki, 0]), int(p57[ki, 1])), 3, (255, 255, 0), -1)
            for qi in keep:
                cid = int(max_cls[qi])
                x0, y0, x1, y1 = (
                    int(det_xyxy[qi, 0] * ow),
                    int(det_xyxy[qi, 1] * oh),
                    int(det_xyxy[qi, 2] * ow),
                    int(det_xyxy[qi, 3] * oh),
                )
                cv2.rectangle(vis, (x0, y0), (x1, y1), colors[cid], 2)
                cv2.putText(
                    vis,
                    f"{DEFAULT_DET_CLASSES[cid][:3]} {max_sc[qi]:.2f}",
                    (x0, max(12, y0 - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.42,
                    colors[cid],
                    1,
                )
            if top_holder_p >= 0.30:
                hx0, hy0, hx1, hy1 = (
                    int(det_xyxy[top_holder_q, 0] * ow),
                    int(det_xyxy[top_holder_q, 1] * oh),
                    int(det_xyxy[top_holder_q, 2] * ow),
                    int(det_xyxy[top_holder_q, 3] * oh),
                )
                cv2.rectangle(vis, (hx0, hy0), (hx1, hy1), (0, 215, 255), 3)
                cv2.putText(vis, f"HOLD {top_holder_p:.2f}", (hx0, min(oh - 6, hy1 + 14)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 215, 255), 2)
            if has_tmp_ball or has_occl_ball:
                bcol = (0, 60, 255) if has_tmp_ball else (0, 180, 255)
                blbl = f"BALL {p_ball_present:.2f}" if has_tmp_ball else f"OCCL {p_ball_occl:.2f}"
                cv2.circle(vis, (int(b_xy[0]), int(b_xy[1])), 10, bcol, 3)
                cv2.putText(
                    vis,
                    blbl,
                    (int(b_xy[0]) + 12, int(b_xy[1])),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    bcol,
                    2,
                )
            hdr = f"f={n_frames} lock={int(locked)} pl={n_pl} ref={n_rf} ball_p={p_ball_present:.2f}"
            cv2.rectangle(vis, (0, 0), (420, 26), (0, 0, 0), -1)
            cv2.putText(vis, hdr, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
            tiles.append(cv2.resize(vis, (480, 270), interpolation=cv2.INTER_AREA))

        n_frames += 1

    cap.release()
    if tiles:
        cols = 4
        rows = (len(tiles) + cols - 1) // cols
        blank = np.zeros_like(tiles[0])
        while len(tiles) < rows * cols:
            tiles.append(blank)
        grid = np.vstack([np.hstack(tiles[r * cols : (r + 1) * cols]) for r in range(rows)])
        cv2.imwrite(str(out_dir / f"sheet_{video_path.stem}.jpg"), grid, [int(cv2.IMWRITE_JPEG_QUALITY), 90])

    denom = max(1, n_court_locked)
    return {
        "video/frames": float(n_frames),
        "video/court_lock_rate": round(n_court_locked / max(1, n_frames), 4),
        "video/ball_temporal_recall_locked": round(n_ball_temporal / denom, 4),
        "video/ball_occl_recall_locked": round(n_ball_occl / denom, 4),
        "video/ball_det_recall_locked": round(n_ball_det / denom, 4),
        "video/ball_union_recall_locked": round(n_ball_union / denom, 4),
        "video/holder_rate_locked": round(n_holder_locked / denom, 4),
        "video/mean_players_locked": round(float(np.mean(player_counts)) if player_counts else 0.0, 2),
        "video/mean_refs_locked": round(float(np.mean(ref_counts)) if ref_counts else 0.0, 2),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Zero-shot real-footage evaluation for Sim2Rim-Omni.")
    ap.add_argument("--model", type=Path, required=True, help="HF release dir")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--rf33-dir", type=Path, default=None)
    ap.add_argument("--rf-det-dir", type=Path, default=None)
    ap.add_argument("--video", type=Path, default=None)
    ap.add_argument("--max-video-frames", type=int, default=540)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = Sim2RimOmniModel.from_pretrained(str(args.model)).to(device).eval()
    args.out.mkdir(parents=True, exist_ok=True)
    report: dict[str, float] = {}

    if args.rf33_dir and args.rf33_dir.is_dir():
        r = eval_roboflow33_court(model, args.rf33_dir, device)
        report.update(r)
        print("[eval_real] Roboflow-33 Court:", json.dumps(r, indent=2))

    if args.rf_det_dir and args.rf_det_dir.is_dir():
        r = eval_yolo_det_dataset(model, args.rf_det_dir, device)
        report.update(r)
        print("[eval_real] Real Basketball Det:", json.dumps(r, indent=2))

    if args.video and args.video.is_file():
        r = eval_real_nba_video(model, args.video, args.out, device, max_frames=args.max_video_frames)
        report.update(r)
        print("[eval_real] Real NBA Video:", json.dumps(r, indent=2))

    (args.out / "real_eval_report.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
