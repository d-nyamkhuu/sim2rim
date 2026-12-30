"""Evaluate a 57-keypoint DINOv3 court model on real pro FIBA games (DeepSportradar).

Reads ``deepsportradar/basketball-instants-dataset`` (728 calibrated real arena camera
views across 15 French pro basketball arenas), converts DeepSportradar's corner-origin
centimetre Z-down calibration into canonical Sim2Rim FIBA centre-origin metre Z-up
coordinates, projects all 57 landmarks (and 33 Roboflow subset) through the ground-truth
distorted camera model, and scores:
  - 57-keypoint & 33-keypoint Roboflow subset PCK@5/10/20px (at 720p normalized scale)
  - 2D floor Homography IoU_part / IoU_whole & floor reprojection error
  - Full 3D PnP camera calibration (camera position error in m, focal length rel error)
  - Per-arena breakdown across all 15 real arenas + visual QA overlay PNGs.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

from .calibration import (
    evaluate_homography_iou,
    evaluate_keypoints,
    floor_homography_from_camera,
    solve_camera_3d,
    solve_homography,
)
from .dataset import IMAGENET_MEAN, IMAGENET_STD
from .eval_real import CourtPredictor, draw_court_overlay
from .schema import (
    canonicalize_ext57,
    court_world_xyz,
    ext57_to_roboflow33,
    wireframe_segments_3d,
)

_DSR_TO_SIM_DIAG = np.diag([1.0, -1.0, -1.0])
_DSR_ORIGIN_CM = np.array([1400.0, 750.0, 0.0], dtype=np.float64)
_ROT180_H = np.diag([-1.0, -1.0, 1.0])


def dsr_to_sim2rim_camera(cal: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Convert DeepSportradar calibration dict (cm, corner-origin, z-down) to Sim2Rim FIBA (m, center, z-up)."""
    K = np.asarray(cal["KK"], dtype=np.float64).reshape(3, 3)
    R_dsr = np.asarray(cal["R"], dtype=np.float64).reshape(3, 3)
    T_dsr = np.asarray(cal["T"], dtype=np.float64).reshape(3)
    kc = np.asarray(cal.get("kc", [0.0] * 5), dtype=np.float64).reshape(-1)
    if len(kc) < 5:
        kc = np.pad(kc, (0, 5 - len(kc)))
    R_sim = R_dsr @ _DSR_TO_SIM_DIAG
    t_sim = (R_dsr @ _DSR_ORIGIN_CM + T_dsr) / 100.0
    return K, R_sim, t_sim, kc[:5]


def project_cv2(
    K: np.ndarray,
    R: np.ndarray,
    t: np.ndarray,
    kc: np.ndarray,
    xyz: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Project (N, 3) world points using OpenCV full radial+tangential distortion model."""
    Xc = np.atleast_2d(xyz) @ R.T + t.reshape(1, 3)
    z = Xc[:, 2]
    rvec, _ = cv2.Rodrigues(R)
    pts, _ = cv2.projectPoints(np.asarray(xyz, dtype=np.float64), rvec, t.reshape(3, 1), K, kc)
    return pts.reshape(-1, 2), z


def predict_with_mode(
    predictor: CourtPredictor,
    rgb: np.ndarray,
    mode: str = "letterbox",
) -> tuple[np.ndarray, np.ndarray]:
    """Run inference with either direct resize or aspect-preserving letterbox."""
    if mode == "stretch":
        return predictor.predict_rgb(rgb)

    h, w = rgb.shape[:2]
    tw, th = predictor.input_width, predictor.input_height
    scale = min(tw / float(w), th / float(h))
    nw, nh = round(w * scale), round(h * scale)
    resized = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_LINEAR)
    pad_x = (tw - nw) // 2
    pad_y = (th - nh) // 2
    canvas = np.full((th, tw, 3), 114, dtype=np.uint8)
    canvas[pad_y : pad_y + nh, pad_x : pad_x + nw] = resized

    x = (canvas.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
    x = np.ascontiguousarray(x.transpose(2, 0, 1))[None]

    if predictor.is_onnx:
        coords_norm, scores, _ = predictor.session.run(None, {"pixel_values": x})
        c_norm, sc = coords_norm[0], scores[0]
    else:
        import torch

        with torch.inference_mode():
            out = predictor.model(pixel_values=torch.from_numpy(x).to(predictor.device))
            c_norm = out.coords[0].float().cpu().numpy()
            sc = out.scores[0].float().cpu().numpy()

    xy_canvas = c_norm * np.array([tw, th], dtype=np.float64)
    xy_orig = np.column_stack([
        (xy_canvas[:, 0] - pad_x) / scale,
        (xy_canvas[:, 1] - pad_y) / scale,
    ])
    return xy_orig.astype(np.float64), sc.astype(np.float64)


def discover_deepsportradar_views(root: Path, *, max_per_arena: int | None = None) -> list[dict[str, Any]]:
    """Collect calibrated DeepSportradar views (using offset 0 PNG matching each camcourt JSON)."""
    views: list[dict[str, Any]] = []
    per_arena: dict[str, int] = defaultdict(int)
    for jp in sorted(root.glob("*/*/camcourt*.json")):
        arena = jp.parent.parent.name
        if max_per_arena is not None and per_arena[arena] >= max_per_arena:
            continue
        img_p = jp.with_name(f"{jp.stem}_0.png")
        if not img_p.is_file():
            continue
        data = json.loads(jp.read_text())
        cal = data.get("calibration")
        if not cal or "KK" not in cal:
            continue
        views.append({"arena": arena, "game": jp.parent.name, "image_path": img_p, "cal": cal})
        per_arena[arena] += 1
    return views


def draw_gt_vs_pred_overlay(
    rgb: np.ndarray,
    K_gt: np.ndarray,
    R_gt: np.ndarray,
    t_gt: np.ndarray,
    kc_gt: np.ndarray,
    pred_xy: np.ndarray,
    pred_sc: np.ndarray,
    cal_pred,
    *,
    conf_thresh: float = 0.35,
) -> np.ndarray:
    """Render side-by-side GT FIBA wireframe (left) vs Model 3D PnP prediction (right)."""
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    h, w = bgr.shape[:2]

    # Left: GT wireframe
    gt_img = bgr.copy()
    for seg in wireframe_segments_3d("fiba"):
        uv, z = project_cv2(K_gt, R_gt, t_gt, kc_gt, seg)
        valid = z > 0.2
        for a, b in zip(range(len(seg) - 1), range(1, len(seg))):
            if valid[a] and valid[b]:
                p1 = (round(float(uv[a, 0])), round(float(uv[a, 1])))
                p2 = (round(float(uv[b, 0])), round(float(uv[b, 1])))
                if (-w < p1[0] < 2 * w) and (-h < p1[1] < 2 * h) and (-w < p2[0] < 2 * w) and (-h < p2[1] < 2 * h):
                    color = (0, 215, 255) if seg[a, 2] > 0.1 else (0, 255, 0)
                    cv2.line(gt_img, p1, p2, color, 3, cv2.LINE_AA)
    cv2.rectangle(gt_img, (10, 10), (360, 48), (0, 0, 0), -1)
    cv2.putText(gt_img, "Ground Truth (FIBA 3D)", (18, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2, cv2.LINE_AA)

    # Right: Model prediction
    pred_img = draw_court_overlay(bgr, pred_xy, pred_sc, cal_pred, conf_thresh=conf_thresh)

    # Downscale to 960px per panel for clean side-by-side QA image
    tw = 960
    th = round(h * (tw / float(w)))
    return np.hstack([cv2.resize(gt_img, (tw, th)), cv2.resize(pred_img, (tw, th))])


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate DINOv3 57-kp model on real DeepSportradar arenas.")
    ap.add_argument("--model", type=Path, required=True, help="HF checkpoint dir OR model.onnx")
    ap.add_argument("--deepsport-root", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--resize-mode", choices=["letterbox", "stretch"], default="letterbox")
    ap.add_argument("--conf-thresh", type=float, default=0.35)
    ap.add_argument("--max-per-arena", type=int, default=None)
    ap.add_argument("--save-overlays", type=int, default=15, help="Number of visual QA overlays (1 per arena)")
    ap.add_argument("--device", type=str, default="cuda")
    args = ap.parse_args()

    predictor = CourtPredictor(args.model, device=args.device)
    views = discover_deepsportradar_views(args.deepsport_root, max_per_arena=args.max_per_arena)
    if not views:
        raise RuntimeError(f"No DeepSportradar camcourt views found under {args.deepsport_root}")

    xyz_fiba = court_world_xyz("fiba")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    overlays_dir = args.out_dir / "overlays"
    overlays_dir.mkdir(exist_ok=True)

    all_p57, all_c57, all_g57, all_v57 = [], [], [], []
    iou_parts, iou_wholes, floor_errs, pos_errs, focal_errs, ok_pnp = [], [], [], [], [], []
    arena_stats: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    saved_arenas: set[str] = set()

    for idx, vw in enumerate(views):
        with Image.open(vw["image_path"]) as im:
            rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)
        h, w = rgb.shape[:2]

        K_gt, R_gt, t_gt, kc_gt = dsr_to_sim2rim_camera(vw["cal"])
        pos_gt = -R_gt.T @ t_gt
        uv_gt_raw, z_gt = project_cv2(K_gt, R_gt, t_gt, kc_gt, xyz_fiba)
        in_frame = (z_gt > 0.5) & (uv_gt_raw[:, 0] >= 0) & (uv_gt_raw[:, 0] < w) & (uv_gt_raw[:, 1] >= 0) & (uv_gt_raw[:, 1] < h)
        vis_raw = np.where(in_frame, 2, 0).astype(np.int64)

        # Canonicalize opposite-sideline cameras via 180-deg Z-rotation (matching training convention)
        uv_gt, vis_gt, rotated = canonicalize_ext57(uv_gt_raw, vis_raw, cam_pos=pos_gt, cam_R=R_gt)
        R_can = (R_gt @ _ROT180_H) if rotated else R_gt
        H_gt = floor_homography_from_camera(K_gt, R_can, t_gt)

        pred_xy, pred_sc = predict_with_mode(predictor, rgb, mode=args.resize_mode)

        scale = np.array([1280.0 / w, 720.0 / h], dtype=np.float64)
        all_p57.append(pred_xy * scale)
        all_c57.append(pred_sc)
        all_g57.append(uv_gt * scale)
        all_v57.append(vis_gt)

        cal_pred = solve_camera_3d(pred_xy, pred_sc, (w, h), league="fiba", min_conf=args.conf_thresh, estimate_distortion=True)
        h_pred = cal_pred.H_floor_to_image if cal_pred.ok else None
        if h_pred is None:
            h_res = solve_homography(pred_xy, pred_sc, league="fiba", min_conf=args.conf_thresh)
            h_pred = h_res.H_floor_to_image if h_res.ok else None

        hm = evaluate_homography_iou(h_pred, H_gt, league="fiba", image_size=(w, h))
        iou_parts.append(hm["iou_part"])
        iou_wholes.append(hm["iou_whole"])
        arena_stats[vw["arena"]]["iou_part"].append(hm["iou_part"])
        arena_stats[vw["arena"]]["iou_whole"].append(hm["iou_whole"])

        if np.isfinite(hm["floor_reproj_err_px"]):
            floor_errs.append(hm["floor_reproj_err_px"] * (720.0 / h))
        ok_pnp.append(1.0 if (cal_pred.ok and cal_pred.K is not None) else 0.0)
        if cal_pred.ok and cal_pred.camera_position is not None and cal_pred.K is not None:
            pos_can = -R_can.T @ t_gt
            d1 = float(np.linalg.norm(cal_pred.camera_position - pos_can))
            d2 = float(np.linalg.norm(cal_pred.camera_position - np.array([-pos_can[0], -pos_can[1], pos_can[2]])))
            pos_errs.append(min(d1, d2))
            focal_errs.append(abs(float(cal_pred.K[0, 0]) - float(K_gt[0, 0])) / max(1.0, float(K_gt[0, 0])))

        # Save 1 side-by-side visual QA overlay per unseen real arena
        if len(saved_arenas) < args.save_overlays and vw["arena"] not in saved_arenas:
            ov = draw_gt_vs_pred_overlay(rgb, K_gt, R_can, t_gt, kc_gt, pred_xy, pred_sc, cal_pred, conf_thresh=args.conf_thresh)
            cv2.imwrite(str(overlays_dir / f"{vw['arena']}_{vw['image_path'].stem}.jpg"), ov, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
            saved_arenas.add(vw["arena"])

        if (idx + 1) % 100 == 0 or (idx + 1) == len(views):
            print(f"  [deepsportradar] scored {idx + 1}/{len(views)} real arena views", flush=True)

    p57, c57, g57, v57 = np.stack(all_p57), np.stack(all_c57), np.stack(all_g57), np.stack(all_v57)
    m57 = evaluate_keypoints(p57, c57, g57, v57, image_size=(1280, 720), norm_size=(1280, 720), conf_thresh=args.conf_thresh)
    m33 = evaluate_keypoints(
        ext57_to_roboflow33(p57), ext57_to_roboflow33(c57), ext57_to_roboflow33(g57), ext57_to_roboflow33(v57),
        image_size=(1280, 720), norm_size=(1280, 720), conf_thresh=args.conf_thresh,
    )

    per_arena_summary = {
        arena: {
            "n_views": len(st["iou_part"]),
            "iou_part": round(float(np.mean(st["iou_part"])), 4),
            "iou_whole": round(float(np.mean(st["iou_whole"])), 4),
        }
        for arena, st in sorted(arena_stats.items())
    }

    report = {
        "dataset": "deepsportradar/basketball-instants-dataset",
        "resize_mode": args.resize_mode,
        "n_views": len(views),
        "n_arenas": len(per_arena_summary),
        "ext57": m57,
        "roboflow33_subset": m33,
        "calibration": {
            "pnp_success_rate": float(np.mean(ok_pnp)),
            "iou_part_mean": float(np.mean(iou_parts)),
            "iou_part_median": float(np.median(iou_parts)),
            "iou_whole_mean": float(np.mean(iou_wholes)),
            "iou_whole_median": float(np.median(iou_wholes)),
            "floor_reproj_median_px_720p": float(np.median(floor_errs)) if floor_errs else float("nan"),
            "cam_pos_err_median_m": float(np.median(pos_errs)) if pos_errs else float("nan"),
            "focal_rel_err_median": float(np.median(focal_errs)) if focal_errs else float("nan"),
        },
        "per_arena": per_arena_summary,
    }
    out_json = args.out_dir / f"deepsportradar_{args.resize_mode}.json"
    out_json.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "per_arena"}, indent=2))
    print(f"[deepsportradar] Saved full report -> {out_json} (+ {len(saved_arenas)} visual QA overlays)")


if __name__ == "__main__":
    main()
