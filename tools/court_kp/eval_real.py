"""Evaluate a 57-keypoint DINOv3 court model on real-world basketball footage & benchmarks.

Supports three evaluation modes:
  1. ``roboflow33``: Evaluates on Roboflow ``basketball-court-detection-2`` (YOLO pose
     labels or COCO keypoints JSON). Slices the 33 Roboflow landmarks from the 57
     model outputs via ``ROBOFLOW33_FROM_EXT57`` and ignores the remaining 24.
  2. ``calibrated``: Evaluates full 3D PnP camera calibration ``(K, R, t)`` and floor
     homography ``H`` against real calibrated datasets (e.g. DeepSportradar or custom
     JSON manifests with ``K, R, t, league``).
  3. ``video``: Runs frame-by-frame inference + 3D calibration on any unlabeled real
     MP4 video (or folder of images) and renders a visual QA overlay video showing
     projected 3D court lines, hoops, and detected keypoints.

Both Hugging Face PyTorch checkpoints AND exported ``model.onnx`` files are supported.
"""
from __future__ import annotations

import argparse
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

from .calibration import (
    auto_select_league,
    evaluate_homography_iou,
    evaluate_keypoints,
    floor_homography_from_camera,
    project_world_points,
    solve_camera_3d,
    solve_homography,
)
from .schema import (
    NUM_KEYPOINTS,
    ROBOFLOW33_FROM_EXT57,
    court_world_xyz,
    ext57_to_roboflow33,
    wireframe_segments_3d,
)

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


class CourtPredictor:
    """Unified inference wrapper supporting either HF PyTorch checkpoint or ONNX model."""

    def __init__(self, model_path: Path, *, device: str = "cuda") -> None:
        self.model_path = Path(model_path)
        self.is_onnx = self.model_path.is_file() and self.model_path.suffix.lower() == ".onnx"

        if self.is_onnx:
            import onnxruntime as ort

            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if device != "cpu" else ["CPUExecutionProvider"]
            self.session = ort.InferenceSession(str(self.model_path), providers=providers)
            inp = self.session.get_inputs()[0]
            self.input_height = int(inp.shape[2])
            self.input_width = int(inp.shape[3])
            self.model = None
            self.device = None
        else:
            import torch

            from .hf_model import DINOv3CourtKeypointModel

            self.device = torch.device("cuda" if torch.cuda.is_available() and device != "cpu" else "cpu")
            self.model = DINOv3CourtKeypointModel.from_pretrained(self.model_path).to(self.device).eval()
            self.input_width = int(self.model.config.input_width)
            self.input_height = int(self.model.config.input_height)
            self.session = None

    def _preprocess(self, img_rgb: np.ndarray) -> np.ndarray:
        resized = cv2.resize(img_rgb, (self.input_width, self.input_height), interpolation=cv2.INTER_LINEAR)
        x = (resized.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
        return np.ascontiguousarray(x.transpose(2, 0, 1))[None]

    def predict_rgb(self, img_rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Run inference on an RGB uint8 image -> ``(xy_57 [57,2] px, scores_57 [57])``."""
        h, w = img_rgb.shape[:2]
        x = self._preprocess(img_rgb)
        if self.is_onnx:
            coords_norm, scores, _ = self.session.run(None, {"pixel_values": x})
            xy = coords_norm[0] * np.array([w, h], dtype=np.float32)
            return xy.astype(np.float64), scores[0].astype(np.float64)

        import torch

        with torch.inference_mode():
            px = torch.from_numpy(x).to(self.device)
            out = self.model(pixel_values=px)
            xy = out.coords[0].float().cpu().numpy() * np.array([w, h], dtype=np.float32)
            sc = out.scores[0].float().cpu().numpy()
        return xy.astype(np.float64), sc.astype(np.float64)


# ---------------------------------------------------------------------------
# Roboflow 33-point dataset parsers (YOLO pose txt & COCO keypoints json)
# ---------------------------------------------------------------------------

def load_roboflow33_yolo(images_dir: Path, labels_dir: Path) -> list[dict[str, Any]]:
    """Parse Roboflow ``basketball-court-detection-2`` YOLO-pose ``.txt`` annotations."""
    items: list[dict[str, Any]] = []
    exts = {".jpg", ".jpeg", ".png", ".webp"}
    for img_path in sorted(p for p in images_dir.iterdir() if p.suffix.lower() in exts):
        lbl_path = labels_dir / f"{img_path.stem}.txt"
        if not lbl_path.is_file():
            continue
        lines = [ln.strip() for ln in lbl_path.read_text().splitlines() if ln.strip()]
        if not lines:
            continue
        parts = [float(v) for v in lines[0].split()]
        # Format: cls cx cy bw bh (x0 y0 v0 ... x32 y32 v32)
        kp_vals = parts[5:]
        if len(kp_vals) == 33 * 3:
            arr = np.asarray(kp_vals, dtype=np.float64).reshape(33, 3)
            vis = arr[:, 2].astype(np.int64)
            xy_norm = arr[:, :2]
        elif len(kp_vals) == 33 * 2:
            xy_norm = np.asarray(kp_vals, dtype=np.float64).reshape(33, 2)
            vis = ((xy_norm[:, 0] > 0) | (xy_norm[:, 1] > 0)).astype(np.int64) * 2
        else:
            continue
        with Image.open(img_path) as im:
            w, h = im.size
        xy = xy_norm * np.array([w, h], dtype=np.float64)
        items.append({"image_path": img_path, "width": w, "height": h, "xy33": xy, "vis33": vis})
    return items


def load_roboflow33_coco(images_dir: Path, coco_json: Path) -> list[dict[str, Any]]:
    """Parse COCO keypoints JSON with 33 Roboflow court landmarks."""
    data = json.loads(coco_json.read_text())
    imgs = {int(im["id"]): im for im in data.get("images", [])}
    anns_by_img: dict[int, dict] = {}
    for ann in data.get("annotations", []):
        kps = ann.get("keypoints")
        if kps and len(kps) == 33 * 3:
            anns_by_img[int(ann["image_id"])] = ann
    items: list[dict[str, Any]] = []
    for img_id, ann in anns_by_img.items():
        info = imgs.get(img_id)
        if not info:
            continue
        img_path = images_dir / info["file_name"]
        if not img_path.is_file():
            img_path = images_dir / Path(info["file_name"]).name
        if not img_path.is_file():
            continue
        arr = np.asarray(ann["keypoints"], dtype=np.float64).reshape(33, 3)
        items.append({
            "image_path": img_path,
            "width": int(info["width"]),
            "height": int(info["height"]),
            "xy33": arr[:, :2],
            "vis33": arr[:, 2].astype(np.int64),
        })
    return items


def evaluate_roboflow33_items(
    items: list[dict[str, Any]],
    predict_fn: Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]],
    *,
    league: str = "nba",
    conf_thresh: float = 0.35,
) -> dict[str, Any]:
    """Run 57-kp predictor on Roboflow-33 items, slicing the 33 matching points & scoring."""
    all_p33, all_c33, all_g33, all_v33 = [], [], [], []
    iou_parts, iou_wholes = [], []
    rf_idx = np.asarray(ROBOFLOW33_FROM_EXT57, dtype=np.int64)
    world_33 = court_world_xyz(league)[rf_idx, :2]

    for it in items:
        with Image.open(it["image_path"]) as im:
            rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)
        h, w = rgb.shape[:2]
        pred_xy57, pred_sc57 = predict_fn(rgb)
        p33 = ext57_to_roboflow33(pred_xy57)
        c33 = ext57_to_roboflow33(pred_sc57)

        scale = np.array([1280.0 / w, 720.0 / h], dtype=np.float64)
        all_p33.append(p33 * scale)
        all_c33.append(c33)
        all_g33.append(it["xy33"] * scale)
        all_v33.append(it["vis33"])

        # Compute GT homography from GT 33 keypoints if >= 4 visible
        gt_vis_mask = it["vis33"] > 0
        if int(gt_vis_mask.sum()) >= 4:
            H_gt, _ = cv2.findHomography(world_33[gt_vis_mask], it["xy33"][gt_vis_mask], cv2.RANSAC, 5.0)
            if H_gt is not None and np.isfinite(H_gt).all():
                h_res = solve_homography(pred_xy57, pred_sc57, league=league, min_conf=conf_thresh)
                hm = evaluate_homography_iou(
                    h_res.H_floor_to_image if h_res.ok else None, H_gt, league=league, image_size=(w, h)
                )
                iou_parts.append(hm["iou_part"])
                iou_wholes.append(hm["iou_whole"])

    if not all_p33:
        raise ValueError("No Roboflow-33 samples were evaluated.")

    kp_metrics = evaluate_keypoints(
        np.stack(all_p33), np.stack(all_c33), np.stack(all_g33), np.stack(all_v33),
        image_size=(1280, 720), norm_size=(1280, 720), conf_thresh=conf_thresh,
    )
    return {
        "n_images": len(all_p33),
        "league": league,
        **kp_metrics,
        "iou_part": float(np.mean(iou_parts)) if iou_parts else float("nan"),
        "iou_whole": float(np.mean(iou_wholes)) if iou_wholes else float("nan"),
        "n_homography_scored": len(iou_parts),
    }


def evaluate_calibrated_manifest(
    manifest_path: Path,
    predict_fn: Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]],
    *,
    default_league: str = "fiba",
    conf_thresh: float = 0.35,
) -> dict[str, Any]:
    """Evaluate full 3D calibration ``(K, R, t, H)`` against a real calibrated JSON manifest.

    Manifest format: JSON list of ``{"image": "rel/or/abs.jpg", "K": [9], "R": [9], "t": [3],
    "league": "fiba"|"nba"|"ncaa"}`` (compatible with DeepSportradar exports).
    """
    rows = json.loads(manifest_path.read_text())
    root = manifest_path.parent
    iou_parts, iou_wholes, floor_errs, pos_errs, focal_errs, pnp_ok = [], [], [], [], [], []

    for row in rows:
        img_p = Path(row["image"])
        if not img_p.is_absolute():
            img_p = root / img_p
        with Image.open(img_p) as im:
            rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)
        h, w = rgb.shape[:2]
        league = str(row.get("league", default_league)).lower()
        K_gt = np.asarray(row["K"], dtype=np.float64).reshape(3, 3)
        R_gt = np.asarray(row["R"], dtype=np.float64).reshape(3, 3)
        t_gt = np.asarray(row["t"], dtype=np.float64).reshape(3)
        H_gt = floor_homography_from_camera(K_gt, R_gt, t_gt)
        pos_gt = -R_gt.T @ t_gt

        pred_xy57, pred_sc57 = predict_fn(rgb)
        cal = solve_camera_3d(pred_xy57, pred_sc57, (w, h), league=league, min_conf=conf_thresh)
        pnp_ok.append(1.0 if cal.ok and cal.K is not None else 0.0)
        hm = evaluate_homography_iou(cal.H_floor_to_image if cal.ok else None, H_gt, league=league, image_size=(w, h))
        iou_parts.append(hm["iou_part"])
        iou_wholes.append(hm["iou_whole"])
        if np.isfinite(hm["floor_reproj_err_px"]):
            floor_errs.append(hm["floor_reproj_err_px"])
        if cal.ok and cal.camera_position is not None and cal.K is not None:
            # Handle 180-deg court symmetry when comparing camera position on symmetric courts
            d_direct = float(np.linalg.norm(cal.camera_position - pos_gt))
            pos_rot180 = np.array([-pos_gt[0], -pos_gt[1], pos_gt[2]])
            pos_errs.append(min(d_direct, float(np.linalg.norm(cal.camera_position - pos_rot180))))
            focal_errs.append(abs(float(cal.K[0, 0]) - float(K_gt[0, 0])) / max(1.0, float(K_gt[0, 0])))

    return {
        "n_images": len(rows),
        "calib_success_rate": float(np.mean(pnp_ok)) if pnp_ok else 0.0,
        "iou_part": float(np.mean(iou_parts)) if iou_parts else 0.0,
        "iou_whole": float(np.mean(iou_wholes)) if iou_wholes else 0.0,
        "median_floor_reproj_px": float(np.median(floor_errs)) if floor_errs else float("nan"),
        "median_cam_pos_err_m": float(np.median(pos_errs)) if pos_errs else float("nan"),
        "median_focal_rel_err": float(np.median(focal_errs)) if focal_errs else float("nan"),
    }


def draw_court_overlay(
    img_bgr: np.ndarray,
    xy_57: np.ndarray,
    scores_57: np.ndarray,
    cal,
    *,
    conf_thresh: float = 0.35,
) -> np.ndarray:
    """Render detected 57 keypoints + projected 3D court & hoop wireframe onto a BGR frame."""
    vis = img_bgr.copy()
    h, w = vis.shape[:2]

    if cal.ok and cal.K is not None and cal.R is not None and cal.t is not None:
        for seg in wireframe_segments_3d(cal.league):
            uv, z = project_world_points(cal.K, cal.R, cal.t, seg, cal.dist_coeffs)
            valid = z > 0.2
            for a, b in zip(range(len(seg) - 1), range(1, len(seg))):
                if valid[a] and valid[b]:
                    p1 = (round(float(uv[a, 0])), round(float(uv[a, 1])))
                    p2 = (round(float(uv[b, 0])), round(float(uv[b, 1])))
                    if (-w < p1[0] < 2 * w) and (-h < p1[1] < 2 * h) and (-w < p2[0] < 2 * w) and (-h < p2[1] < 2 * h):
                        color = (0, 215, 255) if seg[a, 2] > 0.1 else (0, 255, 128)
                        cv2.line(vis, p1, p2, color, 2, cv2.LINE_AA)

    for i in range(NUM_KEYPOINTS):
        if scores_57[i] >= conf_thresh:
            px, py = round(float(xy_57[i, 0])), round(float(xy_57[i, 1]))
            if 0 <= px < w and 0 <= py < h:
                is_hoop = i in (29, 30, 31, 32, 33, 52, 53, 54, 55, 56)
                color = (0, 140, 255) if is_hoop else (255, 100, 50)
                cv2.circle(vis, (px, py), 4, color, -1, cv2.LINE_AA)

    label = (
        f"{cal.league.upper()} | {cal.mode} | inl={cal.n_inliers} (hoop={cal.n_hoop_inliers}) | "
        f"reproj={cal.reproj_error_px:.1f}px"
        if cal.ok
        else "calibration failed"
    )
    cv2.rectangle(vis, (10, 10), (540, 42), (0, 0, 0), -1)
    cv2.putText(vis, label, (18, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2, cv2.LINE_AA)
    return vis


def render_video_overlay(
    video_path: Path,
    out_path: Path,
    predict_fn: Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]],
    *,
    league: str = "auto",
    conf_thresh: float = 0.35,
    max_frames: int | None = None,
) -> dict[str, Any]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

    n_frames = 0
    ok_count = 0
    reprojs = []
    try:
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            xy57, sc57 = predict_fn(rgb)
            cal = (
                auto_select_league(xy57, sc57, (w, h), min_conf=conf_thresh)
                if league == "auto"
                else solve_camera_3d(xy57, sc57, (w, h), league=league, min_conf=conf_thresh)
            )
            if cal.ok:
                ok_count += 1
                reprojs.append(cal.reproj_error_px)
            writer.write(draw_court_overlay(bgr, xy57, sc57, cal, conf_thresh=conf_thresh))
            n_frames += 1
            if max_frames is not None and n_frames >= max_frames:
                break
    finally:
        cap.release()
        writer.release()

    return {
        "n_frames": n_frames,
        "calib_success_rate": ok_count / max(1, n_frames),
        "median_reproj_px": float(np.median(reprojs)) if reprojs else float("nan"),
        "out_video": str(out_path),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate 57-kp DINOv3 court model on real basketball footage.")
    ap.add_argument("--model", type=Path, required=True, help="HF checkpoint dir OR exported model.onnx")
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--conf-thresh", type=float, default=0.35)
    ap.add_argument("--out-json", type=Path, default=None)
    sub = ap.add_subparsers(dest="mode", required=True)

    p_rf = sub.add_parser("roboflow33", help="Score on Roboflow 33-kp YOLO or COCO validation split")
    p_rf.add_argument("--images", type=Path, required=True)
    p_rf.add_argument("--labels", type=Path, default=None, help="YOLO pose labels directory")
    p_rf.add_argument("--coco", type=Path, default=None, help="COCO keypoints JSON path")
    p_rf.add_argument("--league", type=str, default="nba")

    p_cal = sub.add_parser("calibrated", help="Score 3D PnP calibration on real calibrated JSON manifest")
    p_cal.add_argument("--manifest", type=Path, required=True)
    p_cal.add_argument("--league", type=str, default="fiba")

    p_vid = sub.add_parser("video", help="Render 3D court wireframe overlay on a real MP4 video")
    p_vid.add_argument("--input", type=Path, required=True)
    p_vid.add_argument("--output", type=Path, required=True)
    p_vid.add_argument("--league", type=str, default="auto")
    p_vid.add_argument("--max-frames", type=int, default=None)

    args = ap.parse_args()
    predictor = CourtPredictor(args.model, device=args.device)

    if args.mode == "roboflow33":
        if args.coco is not None:
            items = load_roboflow33_coco(args.images, args.coco)
        elif args.labels is not None:
            items = load_roboflow33_yolo(args.images, args.labels)
        else:
            raise ValueError("Provide either --labels (YOLO txt dir) or --coco (COCO json).")
        res = evaluate_roboflow33_items(items, predictor.predict_rgb, league=args.league, conf_thresh=args.conf_thresh)
    elif args.mode == "calibrated":
        res = evaluate_calibrated_manifest(
            args.manifest, predictor.predict_rgb, default_league=args.league, conf_thresh=args.conf_thresh
        )
    else:
        res = render_video_overlay(
            args.input, args.output, predictor.predict_rgb,
            league=args.league, conf_thresh=args.conf_thresh, max_frames=args.max_frames,
        )

    print(json.dumps(res, indent=2))
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(res, indent=2) + "\n")


if __name__ == "__main__":
    main()
