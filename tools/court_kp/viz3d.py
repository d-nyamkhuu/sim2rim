"""Python GPU backend for 3D basketball court & player billboard visualization.

Processes any real basketball MP4 video (or directory of images) using:
  1. Batched BF16 DINOv3 57-keypoint court & 3D hoop detection (PyTorch CUDA or ONNX)
  2. Batched FP16 YOLO11-seg instance segmentation for players + basketball
  3. Full 3D PnP camera calibration (K, R, t, H) with scene-cut-aware temporal smoothing
  4. Player-masked full-court hardwood mosaic unwarping via H^-1
  5. Compact per-frame RGBA player billboard sprite atlases (WebP)

Outputs a self-contained bundle (manifest.json + floor_mosaic.jpg + sprites/ + source.mp4)
consumed directly by the shared Three.js frontend in ``tools/court_kp/viewer/``.
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .calibration import (
    CalibrationResult,
    auto_select_league,
    floor_homography_from_camera,
    refine_calibration_with_court_lines,
    solve_camera_3d,
)
from .schema import (
    NUM_KEYPOINTS,
    court_bounds,
    court_world_xyz,
)

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


class BatchedCourtPredictor:
    """High-throughput batched BF16 PyTorch (or ONNX) predictor for the 57-kp DINOv3 model."""

    def __init__(
        self,
        model_path: Path,
        *,
        device: str = "cuda",
        use_bf16: bool = True,
        letterbox: bool = False,
    ) -> None:
        self.model_path = Path(model_path)
        self.letterbox = letterbox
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
            self.use_bf16 = False
        else:
            import torch

            from .hf_model import DINOv3CourtKeypointModel

            self.device = torch.device("cuda" if torch.cuda.is_available() and device != "cpu" else "cpu")
            self.use_bf16 = bool(use_bf16 and self.device.type == "cuda")
            self.model = DINOv3CourtKeypointModel.from_pretrained(self.model_path).to(self.device).eval()
            if self.device.type == "cuda":
                self.model = self.model.to(memory_format=torch.channels_last)
            self.input_width = int(self.model.config.input_width)
            self.input_height = int(self.model.config.input_height)
            self.session = None

    def _prep_frame(self, rgb: np.ndarray) -> tuple[np.ndarray, tuple[float, float, float, float]]:
        """Resize/letterbox a single RGB uint8 frame; returns ``(uint8 HxWx3, (scale, pad_x, pad_y, is_lb))``."""
        h, w = rgb.shape[:2]
        tw, th = self.input_width, self.input_height
        if not self.letterbox:
            resized = cv2.resize(rgb, (tw, th), interpolation=cv2.INTER_LINEAR)
            return resized, (1.0, 0.0, 0.0, 0.0)
        scale = min(tw / w, th / h)
        nw, nh = round(w * scale), round(h * scale)
        resized = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_LINEAR)
        canvas = np.zeros((th, tw, 3), dtype=np.uint8)
        px = (tw - nw) // 2
        py = (th - nh) // 2
        canvas[py : py + nh, px : px + nw] = resized
        return canvas, (scale, float(px), float(py), 1.0)

    def predict_batch_rgb(self, frames_rgb: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
        """Run batched inference on RGB uint8 frames -> ``(xy [B, 57, 2] px, scores [B, 57])``."""
        if not frames_rgb:
            return np.zeros((0, NUM_KEYPOINTS, 2), dtype=np.float64), np.zeros((0, NUM_KEYPOINTS), dtype=np.float64)

        prepped = [self._prep_frame(f) for f in frames_rgb]
        imgs = np.stack([p[0] for p in prepped], axis=0)  # (B, H, W, 3) uint8
        metas = [p[1] for p in prepped]
        orig_wh = np.array([[f.shape[1], f.shape[0]] for f in frames_rgb], dtype=np.float64)

        if self.is_onnx:
            x = (imgs.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
            x = np.ascontiguousarray(x.transpose(0, 3, 1, 2))
            # Handle fixed batch=1 ONNX gracefully
            if self.session.get_inputs()[0].shape[0] == 1 and len(frames_rgb) > 1:
                cs, ss = [], []
                for i in range(len(frames_rgb)):
                    c, s, _ = self.session.run(None, {"pixel_values": x[i : i + 1]})
                    cs.append(c[0])
                    ss.append(s[0])
                coords_norm = np.stack(cs, axis=0)
                scores = np.stack(ss, axis=0)
            else:
                coords_norm, scores, _ = self.session.run(None, {"pixel_values": x})
        else:
            import torch

            with torch.inference_mode():
                t = torch.from_numpy(imgs).to(self.device, non_blocking=True)
                t = t.permute(0, 3, 1, 2).contiguous(memory_format=torch.channels_last).float().div_(255.0)
                mean = torch.tensor(IMAGENET_MEAN, device=self.device).view(1, 3, 1, 1)
                std = torch.tensor(IMAGENET_STD, device=self.device).view(1, 3, 1, 1)
                t = (t - mean) / std
                if self.use_bf16:
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        out = self.model(pixel_values=t)
                else:
                    out = self.model(pixel_values=t)
                coords_norm = out.coords.float().cpu().numpy()
                scores = out.scores.float().cpu().numpy()

        xy_out = np.empty((len(frames_rgb), NUM_KEYPOINTS, 2), dtype=np.float64)
        tw, th = float(self.input_width), float(self.input_height)
        for i, (scale, px, py, is_lb) in enumerate(metas):
            if is_lb > 0.5:
                u = (coords_norm[i, :, 0] * tw - px) / scale
                v = (coords_norm[i, :, 1] * th - py) / scale
                xy_out[i, :, 0] = u
                xy_out[i, :, 1] = v
            else:
                xy_out[i, :, 0] = coords_norm[i, :, 0] * orig_wh[i, 0]
                xy_out[i, :, 1] = coords_norm[i, :, 1] * orig_wh[i, 1]
        return xy_out, scores.astype(np.float64)


def _rotation_geodesic_deg(R1: np.ndarray, R2: np.ndarray) -> float:
    tr = float(np.trace(R1.T @ R2))
    c = max(-1.0, min(1.0, (tr - 1.0) * 0.5))
    return math.degrees(math.acos(c))


def _slerp_rot(R1: np.ndarray, R2: np.ndarray, alpha: float) -> np.ndarray:
    """Smooth geodesic interpolation between two SO(3) rotation matrices."""
    dR = R1.T @ R2
    rvec, _ = cv2.Rodrigues(dR)
    dR_step, _ = cv2.Rodrigues(rvec * float(alpha))
    return R1 @ dR_step


def smooth_calibrations(
    cals: list[CalibrationResult],
    *,
    alpha: float = 0.35,
    cut_pos_m: float = 3.5,
    cut_rot_deg: float = 18.0,
) -> list[CalibrationResult]:
    """Two-pass (forward + backward) scene-cut-aware temporal smoothing of ``(K, R, t)``."""
    n = len(cals)
    if n <= 1:
        return cals

    def smooth_pass(seq: list[CalibrationResult]) -> list[CalibrationResult]:
        out: list[CalibrationResult] = []
        prev: CalibrationResult | None = None
        for cur in seq:
            if not cur.ok or cur.K is None or cur.R is None or cur.t is None or cur.camera_position is None:
                out.append(cur)
                continue
            if prev is None or not prev.ok or prev.K is None or prev.R is None or prev.t is None or prev.camera_position is None:
                out.append(cur)
                prev = cur
                continue
            d_pos = float(np.linalg.norm(cur.camera_position - prev.camera_position))
            d_rot = _rotation_geodesic_deg(prev.R, cur.R)
            if d_pos > cut_pos_m or d_rot > cut_rot_deg:
                # Hard camera cut — reset filter cleanly
                out.append(cur)
                prev = cur
                continue
            f_sm = (1.0 - alpha) * float(prev.K[0, 0]) + alpha * float(cur.K[0, 0])
            K_sm = cur.K.copy()
            K_sm[0, 0] = f_sm
            K_sm[1, 1] = f_sm
            R_sm = _slerp_rot(prev.R, cur.R, alpha)
            pos_sm = (1.0 - alpha) * prev.camera_position + alpha * cur.camera_position
            t_sm = -R_sm @ pos_sm
            H_sm = floor_homography_from_camera(K_sm, R_sm, t_sm)
            sm = CalibrationResult(
                ok=True,
                league=cur.league,
                K=K_sm,
                R=R_sm,
                t=t_sm,
                dist_coeffs=cur.dist_coeffs,
                H_floor_to_image=H_sm,
                camera_position=pos_sm,
                reproj_error_px=cur.reproj_error_px,
                n_inliers=cur.n_inliers,
                n_hoop_inliers=cur.n_hoop_inliers,
                mode=cur.mode,
            )
            out.append(sm)
            prev = sm
        return out

    fwd = smooth_pass(cals)
    bwd = smooth_pass(list(reversed(fwd)))
    return list(reversed(bwd))


def _unproject_to_floor(H_floor_to_img: np.ndarray, uv: np.ndarray) -> np.ndarray | None:
    """Map pixel ``(u, v)`` onto court floor ``(X, Y)`` in metres via ``H^-1``."""
    try:
        H_inv = np.linalg.inv(H_floor_to_img)
    except np.linalg.LinAlgError:
        return None
    p = H_inv @ np.array([float(uv[0]), float(uv[1]), 1.0], dtype=np.float64)
    if abs(p[2]) < 1e-8:
        return None
    return p[:2] / p[2]


def _estimate_height_m(
    K: np.ndarray,
    R: np.ndarray,
    t: np.ndarray,
    foot_xy: np.ndarray,
    top_v: float,
) -> float:
    """Estimate vertical world height ``Z`` (metres) of a standing player from top pixel ``top_v``."""
    # Solve projection v(Z) = top_v along vertical ray (foot_x, foot_y, Z)
    X0 = np.array([float(foot_xy[0]), float(foot_xy[1]), 0.0], dtype=np.float64)
    ez = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    P = K @ np.column_stack([R, t.reshape(3, 1)])
    p0 = P @ np.append(X0, 1.0)
    pz = P @ np.append(ez, 0.0)
    # (p0[1] + Z * pz[1]) / (p0[2] + Z * pz[2]) = top_v
    denom = pz[1] - top_v * pz[2]
    if abs(denom) < 1e-6:
        return 1.95
    z = (top_v * p0[2] - p0[1]) / denom
    if not np.isfinite(z):
        return 1.95
    return float(np.clip(z, 1.45, 2.35))


def _unproject_ball_3d(
    K: np.ndarray,
    R: np.ndarray,
    t: np.ndarray,
    uv: np.ndarray,
    assumed_z: float = 1.6,
) -> np.ndarray | None:
    """Intersect camera ray for pixel ``(u, v)`` with horizontal plane ``z = assumed_z``."""
    try:
        K_inv = np.linalg.inv(K)
    except np.linalg.LinAlgError:
        return None
    ray_cam = K_inv @ np.array([float(uv[0]), float(uv[1]), 1.0], dtype=np.float64)
    ray_world = R.T @ ray_cam
    cam_pos = -R.T @ t.reshape(3)
    if abs(ray_world[2]) < 1e-6:
        return None
    s = (assumed_z - cam_pos[2]) / ray_world[2]
    if s <= 0.5 or s > 80.0:
        return None
    return cam_pos + s * ray_world


def _world_to_mosaic_matrix(league: str, ppm: float = 50.0, pad_m: float = 1.5) -> tuple[np.ndarray, int, int]:
    """Return affine ``M_world_to_mosaic`` mapping ``(X, Y, 1) [m] -> mosaic pixels`` and ``(W, H)``.

    Mosaic top-left corresponds to ``(-L - pad_m, +W + pad_m)`` so ``+Y`` (far sideline)
    is at the top of the texture and ``-Y`` (near sideline) is at the bottom.
    """
    L, W = court_bounds(league)
    mw = round((2.0 * L + 2.0 * pad_m) * ppm)
    mh = round((2.0 * W + 2.0 * pad_m) * ppm)
    M = np.array([
        [ppm, 0.0, (L + pad_m) * ppm],
        [0.0, -ppm, (W + pad_m) * ppm],
        [0.0, 0.0, 1.0],
    ], dtype=np.float64)
    return M, mw, mh


def _pack_player_sprites(
    bgr: np.ndarray,
    players: list[dict[str, Any]],
    out_path: Path,
    *,
    sprite_h: int = 128,
) -> tuple[int, int]:
    """Pack per-frame RGBA player cutouts into a single horizontal WebP atlas."""
    if not players:
        return 0, 0
    strips: list[np.ndarray] = []
    x_cursor = 0
    for pl in players:
        rgba = pl.pop("_rgba")
        sh, sw = rgba.shape[:2]
        scale = sprite_h / max(1.0, float(sh))
        nw = max(16, min(192, round(sw * scale)))
        resized = cv2.resize(rgba, (nw, sprite_h), interpolation=cv2.INTER_AREA)
        pl["sprite_rect"] = [x_cursor, 0, nw, sprite_h]
        x_cursor += nw
        strips.append(resized)
    atlas = np.concatenate(strips, axis=1)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    # OpenCV expects BGRA for WebP/PNG
    bgra = cv2.cvtColor(atlas, cv2.COLOR_RGBA2BGRA)
    cv2.imwrite(str(out_path), bgra, [int(cv2.IMWRITE_WEBP_QUALITY), 82])
    return int(atlas.shape[1]), int(atlas.shape[0])


def _extract_player_and_ball(
    bgr: np.ndarray,
    yolo_res,
    cal: CalibrationResult,
    *,
    league: str,
    court_margin_m: float = 0.85,
    person_conf: float = 0.22,
    ball_conf: float = 0.18,
) -> tuple[list[dict[str, Any]], dict[str, Any] | None, np.ndarray]:
    """Extract standing player RGBA billboards + 3D positions + player mask for mosaic exclusion."""
    h, w = bgr.shape[:2]
    L, W = court_bounds(league)
    player_mask = np.zeros((h, w), dtype=np.uint8)
    players: list[dict[str, Any]] = []
    ball_out: dict[str, Any] | None = None

    if yolo_res is None or yolo_res.boxes is None or len(yolo_res.boxes) == 0:
        return players, ball_out, player_mask

    boxes = yolo_res.boxes.xyxy.cpu().numpy()
    clss = yolo_res.boxes.cls.cpu().numpy().astype(int)
    confs = yolo_res.boxes.conf.cpu().numpy()
    masks = yolo_res.masks.data.cpu().numpy() if yolo_res.masks is not None else None
    mh_mask, mw_mask = (masks.shape[1], masks.shape[2]) if masks is not None else (0, 0)

    best_ball_conf = 0.0
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    for i in range(len(boxes)):
        cls_id = int(clss[i])
        conf = float(confs[i])
        x1, y1, x2, y2 = [float(v) for v in boxes[i]]
        if cls_id == 32 and conf > max(ball_conf, best_ball_conf):  # sports ball
            cx_b, cy_b = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
            if cal.ok and cal.K is not None and cal.R is not None and cal.t is not None:
                pos3 = _unproject_ball_3d(cal.K, cal.R, cal.t, np.array([cx_b, cy_b]), assumed_z=1.7)
                if pos3 is not None and abs(pos3[0]) <= L + 3.0 and abs(pos3[1]) <= W + 3.0:
                    best_ball_conf = conf
                    ball_out = {
                        "x": round(float(pos3[0]), 3),
                        "y": round(float(pos3[1]), 3),
                        "z": round(float(pos3[2]), 3),
                        "uv": [round(cx_b, 1), round(cy_b, 1)],
                        "conf": round(conf, 3),
                    }
            continue

        if cls_id != 0 or conf < person_conf:  # person
            continue
        bw, bh = x2 - x1, y2 - y1
        if bw < 8 or bh < 18:
            continue

        ix1, iy1 = max(0, math.floor(x1)), max(0, math.floor(y1))
        ix2, iy2 = min(w, math.ceil(x2)), min(h, math.ceil(y2))
        cw_box, ch_box = ix2 - ix1, iy2 - iy1
        if cw_box <= 4 or ch_box <= 4:
            continue

        # Fast crop in low-res mask space first (~50x faster than resizing full frame per player)
        if masks is not None and i < len(masks):
            mx1 = max(0, min(mw_mask - 1, math.floor(ix1 * mw_mask / w)))
            my1 = max(0, min(mh_mask - 1, math.floor(iy1 * mh_mask / h)))
            mx2 = max(mx1 + 1, min(mw_mask, math.ceil(ix2 * mw_mask / w)))
            my2 = max(my1 + 1, min(mh_mask, math.ceil(iy2 * mh_mask / h)))
            m_small = masks[i, my1:my2, mx1:mx2]
            m_crop = np.clip(cv2.resize(m_small, (cw_box, ch_box), interpolation=cv2.INTER_LINEAR), 0.0, 1.0)
            m_bin = (m_crop > 0.45).astype(np.uint8)
            player_mask[iy1:iy2, ix1:ix2] = np.maximum(player_mask[iy1:iy2, ix1:ix2], m_bin * 255)
            alpha = (np.clip((m_crop - 0.46) / 0.28, 0.0, 1.0) * 255.0).astype(np.uint8)
            ys_m, xs_m = np.where(m_bin > 0)
            if len(ys_m) >= 12:
                y_max_m = int(ys_m.max())
                foot_xs = xs_m[ys_m >= y_max_m - max(2, int(0.08 * ch_box))]
                foot_u = float(ix1 + np.median(foot_xs))
                foot_v = float(iy1 + y_max_m)
            else:
                foot_u, foot_v = 0.5 * (x1 + x2), y2
        else:
            alpha = np.full((ch_box, cw_box), 255, dtype=np.uint8)
            player_mask[iy1:iy2, ix1:ix2] = 255
            foot_u, foot_v = 0.5 * (x1 + x2), y2

        if not cal.ok or cal.H_floor_to_image is None:
            continue
        xy_m = _unproject_to_floor(cal.H_floor_to_image, np.array([foot_u, foot_v]))
        if xy_m is None:
            continue
        # Keep only people physically on the court (strict near-sideline clip excludes courtside fans)
        if abs(xy_m[0]) > L + court_margin_m or xy_m[1] > W + court_margin_m or xy_m[1] < -W + 0.25:
            continue
        box_aspect = float((ix2 - ix1) / max(1.0, float(iy2 - iy1)))
        # Reject cropped standing front-row fan torsos near the near sideline
        if xy_m[1] < -W + 2.2 and box_aspect > 0.62 and foot_v > 0.72 * h:
            continue

        if cal.K is not None and cal.R is not None and cal.t is not None:
            height_m = _estimate_height_m(cal.K, cal.R, cal.t, xy_m, y1)
        else:
            height_m = 1.95

        rgba = np.dstack([rgb[iy1:iy2, ix1:ix2], alpha])
        players.append({
            "x": round(float(xy_m[0]), 3),
            "y": round(float(xy_m[1]), 3),
            "height_m": round(float(height_m), 3),
            "aspect": round(float((ix2 - ix1) / max(1.0, float(iy2 - iy1))), 3),
            "bbox": [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)],
            "foot_uv": [round(foot_u, 1), round(foot_v, 1)],
            "conf": round(conf, 3),
            "_rgba": rgba,
        })

    return players, ball_out, player_mask


def process_video_to_bundle(
    input_path: Path,
    model_path: Path,
    out_dir: Path,
    *,
    league: str = "auto",
    yolo_model: str = "yolo26l-seg.pt",
    yolo_imgsz: int = 1280,
    yolo_conf: float = 0.20,
    device: str = "cuda",
    batch_size: int = 16,
    conf_thresh: float = 0.35,
    letterbox: bool = False,
    max_frames: int | None = None,
    stride: int = 1,
    mosaic_ppm: float = 50.0,
    mosaic_pad_m: float = 1.5,
    smooth_alpha: float = 0.35,
    enable_players: bool = True,
    line_refine: bool = True,
) -> dict[str, Any]:
    """Run full GPU pipeline on a video (or image folder) and write a Three.js bundle."""
    t_start = time.perf_counter()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    sprites_dir = out_dir / "sprites"
    sprites_dir.mkdir(exist_ok=True)

    # 1. Load frames (supports MP4 video OR directory of images)
    frames_bgr: list[np.ndarray] = []
    is_dir = input_path.is_dir()
    if is_dir:
        exts = {".jpg", ".jpeg", ".png", ".webp"}
        img_paths = sorted(p for p in input_path.iterdir() if p.suffix.lower() in exts)[:: max(1, stride)]
        if max_frames is not None:
            img_paths = img_paths[:max_frames]
        for p in img_paths:
            im = cv2.imread(str(p))
            if im is not None:
                frames_bgr.append(im)
        fps = 4.0
    else:
        cap = cv2.VideoCapture(str(input_path))
        if not cap.isOpened():
            raise RuntimeError(f"Could not open video: {input_path}")
        fps = (cap.get(cv2.CAP_PROP_FPS) or 30.0) / max(1, stride)
        idx = 0
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            if idx % max(1, stride) == 0:
                frames_bgr.append(bgr)
                if max_frames is not None and len(frames_bgr) >= max_frames:
                    break
            idx += 1
        cap.release()

    if not frames_bgr:
        raise ValueError(f"No frames loaded from {input_path}")

    # Normalize frame size if directory had mixed sizes
    h0, w0 = frames_bgr[0].shape[:2]
    frames_bgr = [
        f if f.shape[:2] == (h0, w0) else cv2.resize(f, (w0, h0), interpolation=cv2.INTER_LINEAR)
        for f in frames_bgr
    ]
    n_frames = len(frames_bgr)
    t_load = time.perf_counter() - t_start

    # 2. Batched GPU court keypoint inference (separate model load from steady-state GPU time)
    t_m0 = time.perf_counter()
    predictor = BatchedCourtPredictor(model_path, device=device, use_bf16=True, letterbox=letterbox)
    # Warm up 1 dummy batch so cuDNN kernels are compiled before timing
    _ = predictor.predict_batch_rgb([cv2.cvtColor(frames_bgr[0], cv2.COLOR_BGR2RGB)])
    t_court_load = time.perf_counter() - t_m0

    t0 = time.perf_counter()
    all_xy = np.zeros((n_frames, NUM_KEYPOINTS, 2), dtype=np.float64)
    all_sc = np.zeros((n_frames, NUM_KEYPOINTS), dtype=np.float64)
    for start in range(0, n_frames, batch_size):
        chunk_rgb = [cv2.cvtColor(f, cv2.COLOR_BGR2RGB) for f in frames_bgr[start : start + batch_size]]
        xy_b, sc_b = predictor.predict_batch_rgb(chunk_rgb)
        all_xy[start : start + len(chunk_rgb)] = xy_b
        all_sc[start : start + len(chunk_rgb)] = sc_b
    t_court = time.perf_counter() - t0

    # 3. Lock league once (if auto) + parallel 3D PnP calibration + two-pass temporal smoothing
    t0 = time.perf_counter()
    if league == "auto":
        sample_idx = np.linspace(0, n_frames - 1, min(12, n_frames), dtype=int)
        votes: dict[str, int] = {}
        for si in sample_idx:
            c_try = auto_select_league(all_xy[si], all_sc[si], (w0, h0), min_conf=conf_thresh)
            if c_try.ok:
                votes[c_try.league] = votes.get(c_try.league, 0) + 1
        resolved_league = max(votes.items(), key=lambda kv: kv[1])[0] if votes else "nba"
    else:
        resolved_league = league.lower()

    def _calib_one(i: int) -> CalibrationResult:
        return solve_camera_3d(all_xy[i], all_sc[i], (w0, h0), league=resolved_league, min_conf=conf_thresh)

    with ThreadPoolExecutor(max_workers=min(8, max(1, n_frames))) as pool:
        raw_cals = list(pool.map(_calib_one, range(n_frames)))

    # Fixed-tripod second pass: estimate dominant broadcast tripod position from high-confidence 3D locks
    # and re-solve sparse / 0-hoop frames (e.g. midcourt transitions) with a soft tripod camera prior!
    if not is_dir and n_frames >= 6:
        strong_pos = np.array([
            c.camera_position for c in raw_cals
            if c.ok and c.camera_position is not None and c.n_inliers >= 12 and c.reproj_error_px <= 5.5
        ], dtype=np.float64)
        if len(strong_pos) >= 4:
            tripod_pos = np.median(strong_pos, axis=0)
            sparse_idxs = [
                i for i, c in enumerate(raw_cals)
                if (not c.ok) or c.mode == "homography_only" or c.n_hoop_inliers == 0 or c.n_inliers < 12
            ]
            if sparse_idxs:
                def _recalib_sparse(i: int) -> tuple[int, CalibrationResult]:
                    c_new = solve_camera_3d(
                        all_xy[i], all_sc[i], (w0, h0),
                        league=resolved_league, min_conf=conf_thresh, cam_pos_prior=tripod_pos,
                    )
                    return i, c_new
                with ThreadPoolExecutor(max_workers=min(8, len(sparse_idxs))) as pool:
                    for i, c_new in pool.map(_recalib_sparse, sparse_idxs):
                        if c_new.ok:
                            raw_cals[i] = c_new

    if line_refine:
        def _snap_one(i: int) -> CalibrationResult:
            return refine_calibration_with_court_lines(frames_bgr[i], raw_cals[i], all_xy[i], all_sc[i]) if raw_cals[i].ok else raw_cals[i]
        with ThreadPoolExecutor(max_workers=min(8, max(1, n_frames))) as pool:
            raw_cals = list(pool.map(_snap_one, range(n_frames)))

    cals = smooth_calibrations(raw_cals, alpha=smooth_alpha) if (not is_dir and smooth_alpha < 1.0) else raw_cals
    t_calib = time.perf_counter() - t0

    # 4. Batched GPU YOLO26-seg player + ball segmentation at high resolution
    t0 = time.perf_counter()
    yolo_results: list[Any] = [None] * n_frames
    if enable_players:
        from ultralytics import YOLO

        yolo = YOLO(yolo_model)
        seg_bs = max(1, min(batch_size, 8 if yolo_imgsz >= 1024 else batch_size))
        for start in range(0, n_frames, seg_bs):
            batch_imgs = frames_bgr[start : start + seg_bs]
            res_b = yolo.predict(
                batch_imgs,
                imgsz=yolo_imgsz,
                classes=[0, 32],
                conf=yolo_conf,
                iou=0.55,
                device=0 if device != "cpu" else "cpu",
                verbose=False,
            )
            for j, r in enumerate(res_b):
                yolo_results[start + j] = r
    t_seg = time.perf_counter() - t0

    # 5. Parallel player billboard extraction & WebP packing + hardwood mosaic accumulation
    t0 = time.perf_counter()
    M_w2m, mw, mh = _world_to_mosaic_matrix(resolved_league, ppm=mosaic_ppm, pad_m=mosaic_pad_m)
    mosaic_acc = np.zeros((mh, mw, 3), dtype=np.float32)
    mosaic_w = np.zeros((mh, mw), dtype=np.float32)
    dilate_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21))

    yy, xx = np.mgrid[0:h0, 0:w0].astype(np.float32)
    edge_w = (
        np.minimum(xx / (0.12 * w0), (w0 - 1 - xx) / (0.12 * w0)).clip(0.05, 1.0)
        * np.minimum(yy / (0.12 * h0), (h0 - 1 - yy) / (0.12 * h0)).clip(0.05, 1.0)
    )
    edge_w[int(0.87 * h0) :, :] *= 0.05
    mosaic_step = max(1, n_frames // 90)

    def _process_one_frame(i: int):
        cal = cals[i]
        bgr = frames_bgr[i]
        players, ball, pmask = _extract_player_and_ball(bgr, yolo_results[i], cal, league=resolved_league)
        atlas_w, atlas_h = 0, 0
        sprite_rel = None
        if players:
            sprite_rel = f"sprites/f_{i:04d}.webp"
            atlas_w, atlas_h = _pack_player_sprites(bgr, players, out_dir / sprite_rel)
        warp_pair = None
        if cal.ok and cal.H_floor_to_image is not None and (i % mosaic_step == 0):
            try:
                bgr_warp = bgr
                pmask_warp = pmask
                if cal.K is not None and cal.dist_coeffs is not None and abs(float(cal.dist_coeffs[0])) > 1e-5:
                    bgr_warp = cv2.undistort(bgr, cal.K, cal.dist_coeffs)
                    pmask_warp = cv2.undistort(pmask, cal.K, cal.dist_coeffs)
                M_img2mos = M_w2m @ np.linalg.inv(cal.H_floor_to_image)
                warped_bgr = cv2.warpPerspective(bgr_warp, M_img2mos, (mw, mh), flags=cv2.INTER_LINEAR)
                clean_mask = 1.0 - (cv2.dilate(pmask_warp, dilate_kernel) > 0).astype(np.float32)
                warped_w = cv2.warpPerspective(edge_w * clean_mask, M_img2mos, (mw, mh), flags=cv2.INTER_LINEAR)
                warp_pair = (warped_bgr, warped_w)
            except np.linalg.LinAlgError:
                warp_pair = None
        rec: dict[str, Any] = {
            "i": i,
            "ok": bool(cal.ok),
            "mode": cal.mode,
            "n_inliers": int(cal.n_inliers),
            "n_hoop_inliers": int(cal.n_hoop_inliers),
            "reproj_px": round(float(cal.reproj_error_px), 2) if np.isfinite(cal.reproj_error_px) else None,
            "K": np.round(cal.K, 4).tolist() if cal.K is not None else None,
            "R": np.round(cal.R, 6).tolist() if cal.R is not None else None,
            "t": np.round(cal.t, 5).tolist() if cal.t is not None else None,
            "H": np.round(cal.H_floor_to_image, 6).tolist() if cal.H_floor_to_image is not None else None,
            "cam_pos": np.round(cal.camera_position, 3).tolist() if cal.camera_position is not None else None,
            "kp57": [
                [round(float(all_xy[i, k, 0]), 1), round(float(all_xy[i, k, 1]), 1), round(float(all_sc[i, k]), 3)]
                for k in range(NUM_KEYPOINTS)
            ],
            "sprite_sheet": sprite_rel,
            "sprite_size": [atlas_w, atlas_h],
            "players": players,
            "ball": ball,
        }
        return rec, warp_pair

    with ThreadPoolExecutor(max_workers=min(8, max(1, n_frames))) as pool:
        results_per_frame = list(pool.map(_process_one_frame, range(n_frames)))

    frame_records: list[dict[str, Any]] = []
    n_ok = 0
    for rec, warp_pair in results_per_frame:
        frame_records.append(rec)
        if rec["ok"]:
            n_ok += 1
        if warp_pair is not None:
            warped_bgr, warped_w = warp_pair
            valid_pix = (warped_w > 0.02) & (warped_bgr.sum(axis=2) > 15)
            wv = np.where(valid_pix, warped_w, 0.0).astype(np.float32)
            mosaic_acc += warped_bgr.astype(np.float32) * wv[:, :, None]
            mosaic_w += wv

    # Finalize clean hardwood floor mosaic, clipped neatly to court apron to exclude courtside fans
    mosaic_bgr = np.zeros((mh, mw, 3), dtype=np.uint8)
    cov = mosaic_w > 0.05
    if np.any(cov):
        mosaic_bgr[cov] = np.clip(mosaic_acc[cov] / mosaic_w[cov, None], 0, 255).astype(np.uint8)
    # Clip strictly to court boundary (+0.4m far/end apron, 0.0m near sideline so zero courtside fans bleed onto floor!)
    pad_x = max(0, round((mosaic_pad_m - 0.45) * mosaic_ppm))
    pad_top = max(0, round((mosaic_pad_m - 0.45) * mosaic_ppm))
    pad_bot = max(0, round(mosaic_pad_m * mosaic_ppm))
    apron_mask = np.zeros((mh, mw), dtype=np.uint8)
    apron_mask[pad_top : mh - pad_bot, pad_x : mw - pad_x] = 255
    alpha_ch = np.minimum((cov.astype(np.uint8) * 255), apron_mask)
    alpha_ch = cv2.GaussianBlur(alpha_ch, (9, 9), 2.0)
    mosaic_bgra = np.dstack([mosaic_bgr, alpha_ch])
    cv2.imwrite(str(out_dir / "floor_mosaic.png"), mosaic_bgra)
    t_mosaic = time.perf_counter() - t0

    # Write browser-playable H.264 source.mp4 for side-by-side sync
    src_mp4 = out_dir / "source.mp4"
    if not is_dir and stride == 1 and max_frames is None and input_path.suffix.lower() == ".mp4":
        shutil.copy2(input_path, src_mp4)
    else:
        tmp_mp4 = out_dir / "_tmp_source.mp4"
        writer = cv2.VideoWriter(str(tmp_mp4), cv2.VideoWriter_fourcc(*"mp4v"), float(fps), (w0, h0))
        for f in frames_bgr:
            writer.write(f)
        writer.release()
        if shutil.which("ffmpeg"):
            subprocess.run(
                [
                    "ffmpeg", "-y", "-loglevel", "error",
                    "-i", str(tmp_mp4), "-c:v", "libx264", "-pix_fmt", "yuv420p",
                    "-crf", "23", "-movflags", "+faststart", str(src_mp4),
                ],
                check=False,
            )
            if src_mp4.is_file() and src_mp4.stat().st_size > 0:
                tmp_mp4.unlink(missing_ok=True)
            else:
                tmp_mp4.rename(src_mp4)
        else:
            tmp_mp4.rename(src_mp4)

    L, W = court_bounds(resolved_league)
    total_s = time.perf_counter() - t_start
    timing = {
        "n_frames": n_frames,
        "load_s": round(t_load, 3),
        "court_load_warmup_s": round(t_court_load, 3),
        "court_gpu_s": round(t_court, 3),
        "court_ms_per_frame": round(t_court * 1000.0 / n_frames, 2),
        "calib_s": round(t_calib, 3),
        "calib_ms_per_frame": round(t_calib * 1000.0 / n_frames, 2),
        "seg_gpu_s": round(t_seg, 3),
        "seg_ms_per_frame": round(t_seg * 1000.0 / n_frames, 2),
        "mosaic_sprites_s": round(t_mosaic, 3),
        "mosaic_sprites_ms_per_frame": round(t_mosaic * 1000.0 / n_frames, 2),
        "total_s": round(total_s, 3),
        "steady_fps": round(n_frames / max(1e-6, t_court + t_calib + t_seg + t_mosaic), 2),
    }

    manifest = {
        "version": 1,
        "backend": "python_gpu",
        "league": resolved_league,
        "court_half_length_m": L,
        "court_half_width_m": W,
        "court_xyz_57": np.round(court_world_xyz(resolved_league), 4).tolist(),
        "video": {
            "path": "source.mp4",
            "width": w0,
            "height": h0,
            "fps": round(float(fps), 3),
            "n_frames": n_frames,
            "is_image_sequence": is_dir,
        },
        "mosaic": {
            "path": "floor_mosaic.png",
            "width": mw,
            "height": mh,
            "ppm": mosaic_ppm,
            "pad_m": mosaic_pad_m,
            "coverage_pct": round(float(cov.mean() * 100.0), 1),
        },
        "stats": {
            "calib_success_rate": round(n_ok / max(1, n_frames), 4),
            "timing": timing,
        },
        "frames": frame_records,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest))
    return manifest["stats"]


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate a 3D interactive court visualization bundle from basketball video.")
    ap.add_argument("--input", type=Path, required=True, help="Input MP4 video or directory of frames")
    ap.add_argument("--model", type=Path, required=True, help="HF checkpoint directory or model.onnx")
    ap.add_argument("--out", type=Path, required=True, help="Output bundle directory")
    ap.add_argument("--league", type=str, default="auto", choices=["auto", "nba", "wnba", "ncaa", "fiba"])
    ap.add_argument("--yolo", type=str, default="yolo26l-seg.pt")
    ap.add_argument("--yolo-imgsz", type=int, default=1280)
    ap.add_argument("--yolo-conf", type=float, default=0.20)
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--conf-thresh", type=float, default=0.35)
    ap.add_argument("--letterbox", action="store_true")
    ap.add_argument("--max-frames", type=int, default=None)
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--smooth-alpha", type=float, default=0.35)
    ap.add_argument("--no-players", action="store_true")
    ap.add_argument("--no-line-refine", action="store_true")
    args = ap.parse_args()

    stats = process_video_to_bundle(
        args.input,
        args.model,
        args.out,
        league=args.league,
        yolo_model=args.yolo,
        yolo_imgsz=args.yolo_imgsz,
        yolo_conf=args.yolo_conf,
        device=args.device,
        batch_size=args.batch_size,
        conf_thresh=args.conf_thresh,
        letterbox=args.letterbox,
        max_frames=args.max_frames,
        stride=args.stride,
        smooth_alpha=args.smooth_alpha,
        enable_players=not args.no_players,
        line_refine=not args.no_line_refine,
    )
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
