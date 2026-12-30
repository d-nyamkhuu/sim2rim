"""High-throughput 3-frame triplet dataset & GPU sim-to-real augmentations for Sim2Rim-Omni.

Reads Sim2Rim clip directories produced by ``tools/omni/prepare_triplets.py`` and emits
fixed-shape pinned tensors with zero Python dict collation overhead:
  - ``triplets_u8``:   ``(B, 3, H, W, 3)`` uint8 RGB frames ``[t-2, t-1, t]``
  - ``court_xy``:      ``(B, 57, 2)`` normalized ``[0, 1]`` canonical court keypoints
  - ``court_vis``:     ``(B, 57)`` int64 (0=oob, 1=occluded, 2=visible)
  - ``det_boxes``:     ``(B, M, 4)`` normalized ``(cx, cy, w, h)`` in ``[0, 1]``
  - ``det_labels``:    ``(B, M)`` int64 (0=player, 1=referee, 2=rim, 3=ball, -1=pad)
  - ``ignore_boxes``:  ``(B, G, 4)`` normalized ``(x0, y0, x1, y1)`` bench/coach ignore boxes
  - ``ball_xy``:       ``(B, 2)`` normalized ``[0, 1]`` ball center
  - ``ball_vc``:       ``(B,)`` int64 (0=out, 1=clear, 2=hard/blur, 3=occluded)
"""
from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from examples.clip_data import clip_dirs
from tools.court_kp.schema import EXT57_HFLIP, NUM_KEYPOINTS, canonicalize_ext57

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

DET_CLASS_MAP: dict[str, int] = {"player": 0, "referee": 1, "rim": 2, "ball": 3}
MAX_DET_BOXES = 32
MAX_IGNORE_BOXES = 16


@dataclass
class OmniSample:
    img_t2: str
    img_t1: str
    img_t0: str
    orig_w: int
    orig_h: int
    court_xy: np.ndarray  # (57, 2) float32 in orig pixel coords
    court_vis: np.ndarray  # (57,) int8
    det_boxes_xyxy: np.ndarray  # (N, 4) float32 in orig pixel coords
    det_labels: np.ndarray  # (N,) int8
    ignore_boxes_xyxy: np.ndarray  # (G, 4) float32 in orig pixel coords
    ball_uv: np.ndarray  # (2,) float32 in orig pixel coords
    ball_vc: int  # 0=out, 1=clear, 2=blur/hard, 3=occluded
    camera_cut: bool = False
    det_has_ball: np.ndarray | None = None  # (N,) int8 0/1 exact ball-holder label
    clip_id: str = ""
    frame_idx: int = 0


def _clip_box_xyxy(box: list[float] | np.ndarray, w: float, h: float) -> tuple[float, float, float, float] | None:
    if box is None or len(box) != 4:
        return None
    x0 = max(0.0, min(w, float(box[0])))
    y0 = max(0.0, min(h, float(box[1])))
    x1 = max(0.0, min(w, float(box[2])))
    y1 = max(0.0, min(h, float(box[3])))
    if (x1 - x0) < 4.0 or (y1 - y0) < 4.0:
        return None
    return x0, y0, x1, y1


def _index_one_clip(args: tuple[Path, bool]) -> list[OmniSample]:
    clip_dir, canonicalize = args
    master_path = clip_dir / "labels" / "master.jsonl"
    frames_dir = clip_dir / "frames"
    if not master_path.is_file() or not frames_dir.is_dir():
        return []
    existing = {p.name for p in frames_dir.glob("rgb_*.jpg")}
    if len(existing) < 3:
        return []

    clip_meta_path = clip_dir / "labels" / "clip.json"
    scene_path = clip_dir / "scene.json"
    clip_meta = json.loads(clip_meta_path.read_text()) if clip_meta_path.is_file() else {}
    scene_meta = json.loads(scene_path.read_text()) if scene_path.is_file() else {}
    orig_w = int(clip_meta.get("width") or scene_meta.get("width") or 1280)
    orig_h = int(clip_meta.get("height") or scene_meta.get("height") or 720)

    # Track shot_id across frames to flag camera cuts cleanly
    prev_shots: dict[int, int] = {}
    out: list[OmniSample] = []

    with master_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            # Ultra-fast prefilter on frame index before json.loads
            head = line[:260]
            pos = head.find("rgb_")
            if pos != -1:
                img_name = head[pos : pos + 12]
                if img_name.endswith(".jpg") and img_name not in existing:
                    continue
            rec = json.loads(line)
            fidx = int(rec["frame"])
            shot_id = int(rec.get("camera", {}).get("shot_id", 0))
            prev_shots[fidx] = shot_id
            if fidx < 2:
                continue

            name_t2 = f"rgb_{fidx - 1:04d}.jpg"
            name_t1 = f"rgb_{fidx:04d}.jpg"
            name_t0 = f"rgb_{fidx + 1:04d}.jpg"
            if name_t0 not in existing or name_t1 not in existing or name_t2 not in existing:
                continue

            # 1. Court 57-kp
            ck = rec.get("court_kp_extended")
            if not ck or len(ck.get("vis", ())) != NUM_KEYPOINTS:
                continue
            xy = np.asarray(ck["xy"], dtype=np.float32).reshape(NUM_KEYPOINTS, 2)
            vis = np.asarray(ck["vis"], dtype=np.int64).reshape(NUM_KEYPOINTS)
            cam = rec.get("camera", {})
            if canonicalize:
                cam_pos = np.asarray(cam["position"], dtype=np.float64) if "position" in cam else None
                cam_R = np.asarray(cam["R"], dtype=np.float64).reshape(3, 3) if "R" in cam else None
                xy, vis, _ = canonicalize_ext57(xy, vis, cam_pos=cam_pos, cam_R=cam_R)

            # 2. Detection boxes (player, referee, rim, ball) + exact has_ball label
            boxes_list: list[list[float]] = []
            labels_list: list[int] = []
            has_ball_list: list[int] = []
            game_holder = (rec.get("game") or {}).get("ball_holder")
            for obj in rec.get("objects", ()):
                cat = obj.get("category")
                if cat not in ("player", "referee"):
                    continue
                if not obj.get("in_view", True):
                    continue
                if float(obj.get("occlusion", 0.0) or 0.0) >= 0.96:
                    continue
                raw_b = obj.get("bbox_visible") or obj.get("bbox")
                cb = _clip_box_xyxy(raw_b, float(orig_w), float(orig_h))
                if cb is None:
                    continue
                boxes_list.append(list(cb))
                labels_list.append(DET_CLASS_MAP[cat])
                is_holder = bool(obj.get("has_ball", False)) or (
                    cat == "player" and game_holder is not None and obj.get("track_id") == game_holder
                )
                has_ball_list.append(1 if is_holder else 0)

            for hoop in rec.get("hoops", ()):
                if hoop.get("category") != "rim":
                    continue
                if float(hoop.get("occlusion", 0.0) or 0.0) >= 0.96:
                    continue
                raw_b = hoop.get("bbox_visible") or hoop.get("bbox")
                cb = _clip_box_xyxy(raw_b, float(orig_w), float(orig_h))
                if cb is None:
                    continue
                boxes_list.append(list(cb))
                labels_list.append(DET_CLASS_MAP["rim"])
                has_ball_list.append(0)

            # 3. Ball target & optional single-frame ball box
            ball = rec.get("ball") or {}
            in_frame = bool(ball.get("in_frame", False))
            vc = int(ball.get("tracknet_vc", 0) or 0)
            vc = max(0, min(3, vc))
            uv_raw = ball.get("uv")
            if in_frame and uv_raw is not None and len(uv_raw) == 2:
                bx, by = float(uv_raw[0]), float(uv_raw[1])
                if 0.0 <= bx < orig_w and 0.0 <= by < orig_h:
                    ball_uv = np.array([bx, by], dtype=np.float32)
                    if vc == 0:
                        vc = 1
                else:
                    ball_uv = np.array([-1.0, -1.0], dtype=np.float32)
                    vc = 0
            else:
                ball_uv = np.array([-1.0, -1.0], dtype=np.float32)
                vc = 0

            if vc in (1, 2):
                raw_bb = ball.get("bbox_visible") or ball.get("bbox")
                if raw_bb is None or len(raw_bb) != 4:
                    r = max(6.0, float(ball.get("radius_px", 8.0) or 8.0))
                    raw_bb = [ball_uv[0] - r, ball_uv[1] - r, ball_uv[0] + r, ball_uv[1] + r]
                cb = _clip_box_xyxy(raw_bb, float(orig_w), float(orig_h))
                if cb is not None:
                    # Enforce minimum 10px side at 720p so single-frame DETR box loss is stable
                    cx_b, cy_b = 0.5 * (cb[0] + cb[2]), 0.5 * (cb[1] + cb[3])
                    hw = max(5.0, 0.5 * (cb[2] - cb[0]))
                    hh = max(5.0, 0.5 * (cb[3] - cb[1]))
                    boxes_list.append([max(0.0, cx_b - hw), max(0.0, cy_b - hh), min(float(orig_w), cx_b + hw), min(float(orig_h), cy_b + hh)])
                    labels_list.append(DET_CLASS_MAP["ball"])
                    has_ball_list.append(0)

            # 4. Ignore regions (bench players / coaches)
            ig_list: list[list[float]] = []
            for ig in rec.get("ignore_regions", ()):
                cb = _clip_box_xyxy(ig.get("bbox"), float(orig_w), float(orig_h))
                if cb is not None:
                    ig_list.append(list(cb))

            cam_cut = bool(rec.get("game", {}).get("camera_cut", False)) or (
                prev_shots.get(fidx - 1, shot_id) != shot_id or prev_shots.get(fidx - 2, shot_id) != shot_id
            )

            det_arr = (
                np.asarray(boxes_list[:MAX_DET_BOXES], dtype=np.float32)
                if boxes_list
                else np.zeros((0, 4), dtype=np.float32)
            )
            lbl_arr = (
                np.asarray(labels_list[:MAX_DET_BOXES], dtype=np.int8)
                if labels_list
                else np.zeros((0,), dtype=np.int8)
            )
            ig_arr = (
                np.asarray(ig_list[:MAX_IGNORE_BOXES], dtype=np.float32)
                if ig_list
                else np.zeros((0, 4), dtype=np.float32)
            )

            hb_arr = (
                np.asarray(has_ball_list[:MAX_DET_BOXES], dtype=np.int8)
                if has_ball_list
                else np.zeros((0,), dtype=np.int8)
            )
            out.append(
                OmniSample(
                    img_t2=str(frames_dir / name_t2),
                    img_t1=str(frames_dir / name_t1),
                    img_t0=str(frames_dir / name_t0),
                    orig_w=orig_w,
                    orig_h=orig_h,
                    court_xy=xy,
                    court_vis=vis.astype(np.int8),
                    det_boxes_xyxy=det_arr,
                    det_labels=lbl_arr,
                    ignore_boxes_xyxy=ig_arr,
                    ball_uv=ball_uv,
                    ball_vc=vc,
                    camera_cut=cam_cut,
                    det_has_ball=hb_arr,
                    clip_id=clip_dir.name,
                    frame_idx=fidx,
                )
            )
    return out


def _save_cache(path: Path, samples: list[OmniSample]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = len(samples)
    det_boxes = np.zeros((n, MAX_DET_BOXES, 4), dtype=np.float32)
    det_labels = np.full((n, MAX_DET_BOXES), -1, dtype=np.int8)
    det_has_ball = np.zeros((n, MAX_DET_BOXES), dtype=np.int8)
    ig_boxes = np.zeros((n, MAX_IGNORE_BOXES, 4), dtype=np.float32)
    ig_counts = np.zeros((n,), dtype=np.int16)
    for i, s in enumerate(samples):
        nd = min(len(s.det_labels), MAX_DET_BOXES)
        if nd > 0:
            det_boxes[i, :nd] = s.det_boxes_xyxy[:nd]
            det_labels[i, :nd] = s.det_labels[:nd]
            if s.det_has_ball is not None and len(s.det_has_ball) >= nd:
                det_has_ball[i, :nd] = s.det_has_ball[:nd]
        ng = min(len(s.ignore_boxes_xyxy), MAX_IGNORE_BOXES)
        if ng > 0:
            ig_boxes[i, :ng] = s.ignore_boxes_xyxy[:ng]
            ig_counts[i] = ng
    np.savez(
        path,
        img_t2=np.array([s.img_t2 for s in samples], dtype=object),
        img_t1=np.array([s.img_t1 for s in samples], dtype=object),
        img_t0=np.array([s.img_t0 for s in samples], dtype=object),
        orig_w=np.array([s.orig_w for s in samples], dtype=np.int32),
        orig_h=np.array([s.orig_h for s in samples], dtype=np.int32),
        court_xy=np.stack([s.court_xy for s in samples], axis=0),
        court_vis=np.stack([s.court_vis for s in samples], axis=0),
        det_boxes=det_boxes,
        det_labels=det_labels,
        det_has_ball=det_has_ball,
        ig_boxes=ig_boxes,
        ig_counts=ig_counts,
        ball_uv=np.stack([s.ball_uv for s in samples], axis=0),
        ball_vc=np.array([s.ball_vc for s in samples], dtype=np.int8),
        camera_cut=np.array([s.camera_cut for s in samples], dtype=bool),
        clip_id=np.array([s.clip_id for s in samples], dtype=object),
        frame_idx=np.array([s.frame_idx for s in samples], dtype=np.int32),
    )


def _load_cache(path: Path) -> list[OmniSample]:
    d = np.load(path, allow_pickle=True)
    orig_w = d["orig_w"]
    orig_h = d["orig_h"]
    img_t2 = d["img_t2"]
    img_t1 = d["img_t1"]
    img_t0 = d["img_t0"]
    court_xy = d["court_xy"]
    court_vis = d["court_vis"]
    det_boxes = d["det_boxes"]
    det_labels = d["det_labels"]
    ig_boxes = d["ig_boxes"]
    ig_counts = d["ig_counts"]
    ball_uv = d["ball_uv"]
    ball_vc = d["ball_vc"]
    camera_cut = d["camera_cut"]
    det_has_ball = d["det_has_ball"] if "det_has_ball" in d else None
    clip_id = d["clip_id"] if "clip_id" in d else None
    frame_idx = d["frame_idx"] if "frame_idx" in d else None
    n = len(orig_w)
    out: list[OmniSample] = []
    for i in range(n):
        lbl = det_labels[i]
        valid = lbl >= 0
        ng = int(ig_counts[i])
        hb = det_has_ball[i][valid].astype(np.int8) if det_has_ball is not None else np.zeros(int(valid.sum()), dtype=np.int8)
        out.append(
            OmniSample(
                img_t2=str(img_t2[i]),
                img_t1=str(img_t1[i]),
                img_t0=str(img_t0[i]),
                orig_w=int(orig_w[i]),
                orig_h=int(orig_h[i]),
                court_xy=court_xy[i].astype(np.float32),
                court_vis=court_vis[i].astype(np.int8),
                det_boxes_xyxy=det_boxes[i][valid].astype(np.float32),
                det_labels=lbl[valid].astype(np.int8),
                ignore_boxes_xyxy=ig_boxes[i, :ng].astype(np.float32),
                ball_uv=ball_uv[i].astype(np.float32),
                ball_vc=int(ball_vc[i]),
                camera_cut=bool(camera_cut[i]),
                det_has_ball=hb,
                clip_id=str(clip_id[i]) if clip_id is not None else "",
                frame_idx=int(frame_idx[i]) if frame_idx is not None else i,
            )
        )
    return out


def discover_omni_samples(
    data_root: Path,
    split: str,
    *,
    canonicalize: bool = True,
    max_samples: int | None = None,
    cache_path: Path | None = None,
    index_workers: int = 8,
    single_split_only: bool = False,
) -> list[OmniSample]:
    """Index all decoded 3-frame triplets with court, detection, ignore, and ball labels."""
    if cache_path is not None and cache_path.is_file():
        samples = _load_cache(cache_path)
        return samples[:max_samples] if max_samples else samples

    if single_split_only:
        split_dir = data_root / "clips" / split
        cdirs = sorted(p for p in split_dir.iterdir() if p.is_dir() and (p / "labels" / "master.jsonl").is_file())
    else:
        cdirs = clip_dirs(data_root, split)
    tasks = [(c, canonicalize) for c in cdirs]
    samples: list[OmniSample] = []

    if index_workers > 1 and len(tasks) >= 8 and max_samples is None:
        with ProcessPoolExecutor(max_workers=min(index_workers, len(tasks))) as pool:
            for chunk in pool.map(_index_one_clip, tasks, chunksize=4):
                samples.extend(chunk)
    else:
        for t in tasks:
            samples.extend(_index_one_clip(t))
            if max_samples is not None and len(samples) >= max_samples:
                samples = samples[:max_samples]
                break

    if cache_path is not None and max_samples is None and samples:
        _save_cache(cache_path, samples)
    return samples


def _read_rgb(path: str) -> np.ndarray:
    bgr = cv2.imread(path, cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def _transform_boxes_affine(
    boxes_xyxy: np.ndarray,
    M: np.ndarray,
    out_w: int,
    out_h: int,
    min_side: float = 4.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Warp ``(N, 4)`` axis-aligned boxes through 2x3 affine matrix ``M`` -> valid mask + clipped boxes."""
    if len(boxes_xyxy) == 0:
        return np.zeros((0, 4), dtype=np.float32), np.zeros((0,), dtype=bool)
    x0, y0, x1, y1 = boxes_xyxy[:, 0], boxes_xyxy[:, 1], boxes_xyxy[:, 2], boxes_xyxy[:, 3]
    corners = np.stack(
        [
            np.stack([x0, y0], axis=-1),
            np.stack([x1, y0], axis=-1),
            np.stack([x1, y1], axis=-1),
            np.stack([x0, y1], axis=-1),
        ],
        axis=1,
    )  # (N, 4, 2)
    ones = np.ones((len(boxes_xyxy), 4, 1), dtype=np.float32)
    pts = np.concatenate([corners, ones], axis=-1) @ M.T  # (N, 4, 2)
    nx0 = np.clip(pts[..., 0].min(axis=1), 0.0, float(out_w))
    ny0 = np.clip(pts[..., 1].min(axis=1), 0.0, float(out_h))
    nx1 = np.clip(pts[..., 0].max(axis=1), 0.0, float(out_w))
    ny1 = np.clip(pts[..., 1].max(axis=1), 0.0, float(out_h))
    valid = ((nx1 - nx0) >= min_side) & ((ny1 - ny0) >= min_side)
    out = np.stack([nx0, ny0, nx1, ny1], axis=-1).astype(np.float32)
    return out[valid], valid


class Sim2RimOmniDataset:
    """High-throughput PyTorch dataset emitting uint8 triplets + fixed-padded multi-task targets."""

    def __init__(
        self,
        samples: list[OmniSample],
        *,
        width: int = 640,
        height: int = 384,
        augment: bool = True,
        seed: int = 42,
    ) -> None:
        self.samples = samples
        self.width = int(width)
        self.height = int(height)
        self.augment = augment
        self.base_seed = int(seed)
        self._hflip_perm = np.asarray(EXT57_HFLIP, dtype=np.int64)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, np.ndarray]:
        import torch

        s = self.samples[idx]
        # Avoid thread contention inside OpenCV when DataLoader uses multi-process workers
        cv2.setNumThreads(0)

        imgs = [_read_rgb(s.img_t2), _read_rgb(s.img_t1), _read_rgb(s.img_t0)]
        in_h, in_w = imgs[2].shape[:2]
        sx_img = float(in_w) / float(s.orig_w)
        sy_img = float(in_h) / float(s.orig_h)

        # Map original-res annotations into loaded JPEG pixel coords
        court_xy = s.court_xy.copy()
        court_xy[:, 0] *= sx_img
        court_xy[:, 1] *= sy_img
        court_vis = s.court_vis.astype(np.int64).copy()

        det_xyxy = s.det_boxes_xyxy.copy()
        if len(det_xyxy):
            det_xyxy[:, [0, 2]] *= sx_img
            det_xyxy[:, [1, 3]] *= sy_img
        det_lbl = s.det_labels.astype(np.int64).copy()
        det_hb = (
            s.det_has_ball.astype(np.float32).copy()
            if s.det_has_ball is not None and len(s.det_has_ball) == len(det_lbl)
            else np.zeros((len(det_lbl),), dtype=np.float32)
        )

        ig_xyxy = s.ignore_boxes_xyxy.copy()
        if len(ig_xyxy):
            ig_xyxy[:, [0, 2]] *= sx_img
            ig_xyxy[:, [1, 3]] *= sy_img

        ball_uv = s.ball_uv.copy()
        ball_vc = int(s.ball_vc)
        if ball_vc > 0:
            ball_uv[0] *= sx_img
            ball_uv[1] *= sy_img

        if self.augment:
            rng = np.random.default_rng()
            # 1. Triplet-consistent horizontal flip (50%)
            if rng.random() < 0.5:
                imgs = [np.ascontiguousarray(im[:, ::-1]) for im in imgs]
                court_xy = court_xy[self._hflip_perm]
                court_vis = court_vis[self._hflip_perm]
                court_xy[:, 0] = float(in_w) - court_xy[:, 0]
                if len(det_xyxy):
                    x0 = float(in_w) - det_xyxy[:, 2]
                    x1 = float(in_w) - det_xyxy[:, 0]
                    det_xyxy[:, 0], det_xyxy[:, 2] = x0, x1
                if len(ig_xyxy):
                    x0 = float(in_w) - ig_xyxy[:, 2]
                    x1 = float(in_w) - ig_xyxy[:, 0]
                    ig_xyxy[:, 0], ig_xyxy[:, 2] = x0, x1
                if ball_vc > 0:
                    ball_uv[0] = float(in_w) - ball_uv[0]

            # 2. Triplet-consistent scale / shift / subtle rotation affine warp
            sx = (self.width / float(in_w)) * float(rng.uniform(0.86, 1.18))
            sy = sx * float(rng.uniform(0.95, 1.05))
            angle_deg = float(rng.uniform(-4.5, 4.5)) if rng.random() < 0.55 else 0.0
            rad = np.deg2rad(angle_deg)
            ca, sa = float(np.cos(rad)), float(np.sin(rad))
            cx_in, cy_in = in_w * 0.5, in_h * 0.5
            cx_out = self.width * (0.5 + float(rng.uniform(-0.07, 0.07)))
            cy_out = self.height * (0.5 + float(rng.uniform(-0.07, 0.07)))
            M = np.array(
                [
                    [sx * ca, -sy * sa, cx_out - (sx * ca * cx_in - sy * sa * cy_in)],
                    [sx * sa, sy * ca, cy_out - (sx * sa * cx_in + sy * ca * cy_in)],
                ],
                dtype=np.float32,
            )
            imgs = [
                cv2.warpAffine(
                    im,
                    M,
                    (self.width, self.height),
                    flags=cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_CONSTANT,
                    borderValue=(114, 114, 114),
                )
                for im in imgs
            ]
            # Warp keypoints
            ones_k = np.ones((NUM_KEYPOINTS, 1), dtype=np.float32)
            court_xy = (np.hstack([court_xy, ones_k]) @ M.T).astype(np.float32)
            oob_k = (
                (court_xy[:, 0] < 0)
                | (court_xy[:, 0] >= self.width)
                | (court_xy[:, 1] < 0)
                | (court_xy[:, 1] >= self.height)
            )
            court_vis[oob_k] = 0
            # Warp detection & ignore boxes
            det_xyxy, keep_d = _transform_boxes_affine(det_xyxy, M, self.width, self.height, min_side=4.0)
            det_lbl = det_lbl[keep_d]
            det_hb = det_hb[keep_d]
            ig_xyxy, _ = _transform_boxes_affine(ig_xyxy, M, self.width, self.height, min_side=4.0)
            # Warp ball center
            if ball_vc > 0:
                buv = np.array([ball_uv[0], ball_uv[1], 1.0], dtype=np.float32) @ M.T
                if 0.0 <= buv[0] < self.width and 0.0 <= buv[1] < self.height:
                    ball_uv = buv.astype(np.float32)
                else:
                    ball_uv = np.array([-1.0, -1.0], dtype=np.float32)
                    ball_vc = 0
        else:
            imgs = [cv2.resize(im, (self.width, self.height), interpolation=cv2.INTER_LINEAR) for im in imgs]
            rx = self.width / float(in_w)
            ry = self.height / float(in_h)
            court_xy[:, 0] *= rx
            court_xy[:, 1] *= ry
            oob_k = (
                (court_xy[:, 0] < 0)
                | (court_xy[:, 0] >= self.width)
                | (court_xy[:, 1] < 0)
                | (court_xy[:, 1] >= self.height)
            )
            court_vis[oob_k] = 0
            if len(det_xyxy):
                det_xyxy[:, [0, 2]] *= rx
                det_xyxy[:, [1, 3]] *= ry
            if len(ig_xyxy):
                ig_xyxy[:, [0, 2]] *= rx
                ig_xyxy[:, [1, 3]] *= ry
            if ball_vc > 0:
                ball_uv[0] *= rx
                ball_uv[1] *= ry

        # Normalize coordinates to [0, 1] and pack fixed-shape arrays (fast pinned collation!)
        inv_w = 1.0 / float(self.width)
        inv_h = 1.0 / float(self.height)
        court_norm = np.stack(
            [np.clip(court_xy[:, 0] * inv_w, 0.0, 1.0), np.clip(court_xy[:, 1] * inv_h, 0.0, 1.0)],
            axis=-1,
        ).astype(np.float32)

        det_cxcywh = np.zeros((MAX_DET_BOXES, 4), dtype=np.float32)
        det_lbl_pad = np.full((MAX_DET_BOXES,), -1, dtype=np.int64)
        det_hb_pad = np.zeros((MAX_DET_BOXES,), dtype=np.float32)
        nd = min(len(det_lbl), MAX_DET_BOXES)
        if nd > 0:
            x0, y0, x1, y1 = (
                det_xyxy[:nd, 0] * inv_w,
                det_xyxy[:nd, 1] * inv_h,
                det_xyxy[:nd, 2] * inv_w,
                det_xyxy[:nd, 3] * inv_h,
            )
            det_cxcywh[:nd, 0] = 0.5 * (x0 + x1)
            det_cxcywh[:nd, 1] = 0.5 * (y0 + y1)
            det_cxcywh[:nd, 2] = np.clip(x1 - x0, 1e-4, 1.0)
            det_cxcywh[:nd, 3] = np.clip(y1 - y0, 1e-4, 1.0)
            det_lbl_pad[:nd] = det_lbl[:nd]
            if det_hb is not None and len(det_hb) >= nd:
                det_hb_pad[:nd] = det_hb[:nd].astype(np.float32)

        ig_norm = np.zeros((MAX_IGNORE_BOXES, 4), dtype=np.float32)
        ig_valid = np.zeros((MAX_IGNORE_BOXES,), dtype=bool)
        ng = min(len(ig_xyxy), MAX_IGNORE_BOXES)
        if ng > 0:
            ig_norm[:ng, 0] = ig_xyxy[:ng, 0] * inv_w
            ig_norm[:ng, 1] = ig_xyxy[:ng, 1] * inv_h
            ig_norm[:ng, 2] = ig_xyxy[:ng, 2] * inv_w
            ig_norm[:ng, 3] = ig_xyxy[:ng, 3] * inv_h
            ig_valid[:ng] = True

        if ball_vc > 0:
            ball_norm = np.array(
                [np.clip(ball_uv[0] * inv_w, 0.0, 1.0), np.clip(ball_uv[1] * inv_h, 0.0, 1.0)],
                dtype=np.float32,
            )
        else:
            ball_norm = np.array([-1.0, -1.0], dtype=np.float32)

        triplets = np.stack(imgs, axis=0)  # (3, H, W, 3) uint8
        return {
            "triplets_u8": torch.from_numpy(triplets),
            "court_xy": torch.from_numpy(court_norm),
            "court_vis": torch.from_numpy(court_vis),
            "det_boxes": torch.from_numpy(det_cxcywh),
            "det_labels": torch.from_numpy(det_lbl_pad),
            "det_has_ball": torch.from_numpy(det_hb_pad),
            "ignore_boxes": torch.from_numpy(ig_norm),
            "ignore_valid": torch.from_numpy(ig_valid),
            "ball_xy": torch.from_numpy(ball_norm),
            "ball_vc": torch.tensor(ball_vc, dtype=torch.int64),
        }


def gpu_prepare_omni_batch(
    triplets_u8,
    court_xy,
    court_vis,
    ball_xy,
    ball_vc,
    *,
    augment: bool = True,
):
    """Ultra-fast BF16/FP32 vectorized GPU photometric randomization (zero CUDA syncs, ~10ms).

    Applies identical color/gamma/blur/noise/cutout shifts across all 3 frames of each triplet
    so temporal differences isolate true object motion rather than random aug jitter.
    """
    import torch
    import torch.nn.functional as F

    # Convert to BF16 on CUDA immediately (2x lower memory bandwidth & VRAM!)
    compute_dtype = torch.bfloat16 if (triplets_u8.is_cuda and torch.cuda.is_bf16_supported()) else torch.float32
    x = triplets_u8.permute(0, 1, 4, 2, 3).to(dtype=compute_dtype).mul_(1.0 / 255.0)
    b, t_len, _, h, w = x.shape
    device = x.device
    c_vis = court_vis
    b_vc = ball_vc

    if augment:
        # 1. Per-triplet brightness, contrast & arena white-balance shift
        alpha = torch.empty((b, 1, 1, 1, 1), device=device, dtype=compute_dtype).uniform_(0.72, 1.32)
        wb = torch.empty((b, 1, 3, 1, 1), device=device, dtype=compute_dtype).uniform_(0.86, 1.15)
        beta = torch.empty((b, 1, 1, 1, 1), device=device, dtype=compute_dtype).uniform_(-0.11, 0.11)
        x = x.mul_(alpha * wb).add_(beta).clamp_(0.0, 1.0)

        # 2. Fast quadratic contrast/exposure curve (approximates gamma 0.7..1.4 without slow FP32 pow!)
        g_coef = torch.empty((b, 1, 1, 1, 1), device=device, dtype=compute_dtype).uniform_(-0.28, 0.28)
        g_on = (torch.rand((b, 1, 1, 1, 1), device=device) < 0.50).to(compute_dtype)
        x = (x + (g_coef * g_on) * x * (1.0 - x)).clamp_(0.0, 1.0)

        # 3. Saturation shift (70%)
        sat = torch.where(
            torch.rand((b, 1, 1, 1, 1), device=device) < 0.70,
            torch.empty((b, 1, 1, 1, 1), device=device, dtype=compute_dtype).uniform_(0.55, 1.45),
            torch.ones((b, 1, 1, 1, 1), device=device, dtype=compute_dtype),
        )
        luma = 0.299 * x[:, :, 0:1] + 0.587 * x[:, :, 1:2] + 0.114 * x[:, :, 2:3]
        x = (luma + (x - luma) * sat).clamp_(0.0, 1.0)

        # 4. Broadcast horizontal pan blur (25% of triplets, vectorized blend)
        do_blur = (torch.rand((b, 1, 1, 1, 1), device=device) < 0.25).to(compute_dtype)
        xb_blur = F.avg_pool2d(x.reshape(-1, 3, h, w), kernel_size=(1, 5), stride=1, padding=(0, 2)).reshape(
            b, t_len, 3, h, w
        )
        x = x * (1.0 - do_blur) + xb_blur * do_blur

        # 5. Sensor / H.264 compression noise (40%)
        sigma = torch.where(
            torch.rand((b, 1, 1, 1, 1), device=device) < 0.40,
            torch.empty((b, 1, 1, 1, 1), device=device, dtype=compute_dtype).uniform_(0.008, 0.032),
            torch.zeros((b, 1, 1, 1, 1), device=device, dtype=compute_dtype),
        )
        x = x.add_(torch.randn_like(x).mul_(sigma)).clamp_(0.0, 1.0)

        # 6. Fully vectorized GPU broadcast scorebug cutout (35%, ZERO CPU syncs!)
        cut_on = torch.rand((b,), device=device) < 0.35
        rw = torch.empty((b,), device=device).uniform_(0.06, 0.22)
        rh = torch.empty((b,), device=device).uniform_(0.06, 0.18)
        rx0 = torch.empty((b,), device=device).uniform_(0.0, 1.0) * (1.0 - rw)
        ry0 = torch.empty((b,), device=device).uniform_(0.0, 1.0) * (1.0 - rh)
        rx1 = rx0 + rw
        ry1 = ry0 + rh

        gx = torch.linspace(0.0, 1.0, w, device=device, dtype=torch.float32).view(1, 1, 1, 1, w)
        gy = torch.linspace(0.0, 1.0, h, device=device, dtype=torch.float32).view(1, 1, 1, h, 1)
        in_rect = (
            cut_on.view(b, 1, 1, 1, 1)
            & (gx >= rx0.view(b, 1, 1, 1, 1))
            & (gx <= rx1.view(b, 1, 1, 1, 1))
            & (gy >= ry0.view(b, 1, 1, 1, 1))
            & (gy <= ry1.view(b, 1, 1, 1, 1))
        )
        col = torch.rand((b, 1, 3, 1, 1), device=device, dtype=compute_dtype)
        x = torch.where(in_rect, col, x)

        # Update court vis (2 -> 1) and ball vc (1/2 -> 3) cleanly on GPU
        cov_k = (
            cut_on.view(b, 1)
            & (court_xy[:, :, 0] >= rx0.view(b, 1))
            & (court_xy[:, :, 0] <= rx1.view(b, 1))
            & (court_xy[:, :, 1] >= ry0.view(b, 1))
            & (court_xy[:, :, 1] <= ry1.view(b, 1))
        )
        c_vis = torch.where(cov_k & (c_vis == 2), torch.ones_like(c_vis), c_vis)
        cov_b = (
            cut_on
            & ((b_vc == 1) | (b_vc == 2))
            & (ball_xy[:, 0] >= rx0)
            & (ball_xy[:, 0] <= rx1)
            & (ball_xy[:, 1] >= ry0)
            & (ball_xy[:, 1] <= ry1)
        )
        b_vc = torch.where(cov_b, torch.full_like(b_vc, 3), b_vc)

        # 7. Temporal cut robustness (12%): vectorized zero-sync frame repeat
        t_drop = torch.rand((b,), device=device)
        drop_both = (t_drop < 0.06).view(b, 1, 1, 1)
        drop_t2 = ((t_drop >= 0.06) & (t_drop < 0.12)).view(b, 1, 1, 1)
        x1 = torch.where(drop_both, x[:, 2], x[:, 1])
        x0 = torch.where(drop_both, x[:, 2], torch.where(drop_t2, x[:, 1], x[:, 0]))
        x2 = x[:, 2]
    else:
        x0, x1, x2 = x[:, 0], x[:, 1], x[:, 2]

    mean = torch.tensor(IMAGENET_MEAN, device=device, dtype=compute_dtype).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=device, dtype=compute_dtype).view(1, 3, 1, 1)
    x0 = (x0 - mean) / std
    x1 = (x1 - mean) / std
    x2 = (x2 - mean) / std
    return x0, x1, x2, c_vis, b_vc


class Sim2RimOmniSequenceDataset:
    """Consecutive stride-10 triplet sequence dataset (T=8 -> 2.67s) for Phase B ConvGRU BPTT.

    Groups indexed ``OmniSample`` items by ``clip_id`` ordered by ``frame_idx`` and slices
    non-cut windows of length ``seq_len`` (default 8, spaced ~10 frames = 0.33s apart).
    Applies sequence-consistent horizontal flip so temporal motion and possession continuity
    remain physically valid across all T steps.
    """

    def __init__(
        self,
        samples: list[OmniSample],
        *,
        seq_len: int = 8,
        window_stride: int = 4,
        target_step_gap: int = 10,
        min_step_gap: int = 8,
        max_step_gap: int = 12,
        width: int = 640,
        height: int = 384,
        augment: bool = True,
        chest_logo_prob: float = 0.0,
    ) -> None:
        from bisect import bisect_left

        self.seq_len = int(seq_len)
        self.width = int(width)
        self.height = int(height)
        self.augment = augment
        self.chest_logo_prob = float(chest_logo_prob)

        by_clip: dict[str, list[OmniSample]] = {}
        for s in samples:
            cid = s.clip_id or str(Path(s.img_t0).parent.parent.name)
            by_clip.setdefault(cid, []).append(s)

        t_gap = max(1, int(target_step_gap))
        lo_gap = max(1, int(min_step_gap))
        hi_gap = max(lo_gap, int(max_step_gap))
        self.windows: list[list[OmniSample]] = []

        for cid in sorted(by_clip.keys()):
            seq = sorted(by_clip[cid], key=lambda item: item.frame_idx)
            n = len(seq)
            if n < self.seq_len:
                continue
            fidxs = [int(item.frame_idx) for item in seq]
            # Prefix sum of camera_cut flags so intermediate frames in dense 30fps clips are checked too
            cut_prefix = [0] * (n + 1)
            for k, item in enumerate(seq):
                cut_prefix[k + 1] = cut_prefix[k] + (1 if item.camera_cut else 0)

            clip_span = fidxs[-1] - fidxs[0]
            # Stride window starts in frame units so 30fps clips and stride-10 clips share uniform cadence,
            # while short 5s (~150f) clips still yield ~8 balanced windows per clip.
            if clip_span <= 240:
                start_frame_stride = max(t_gap, int(window_stride) * 3)
            else:
                start_frame_stride = max(t_gap, int(window_stride) * t_gap)

            last_start_frame = -10**9
            for start_pos in range(n):
                sf = fidxs[start_pos]
                if sf - last_start_frame < start_frame_stride:
                    continue
                win = [seq[start_pos]]
                cur_pos = start_pos
                ok = True
                for _ in range(1, self.seq_len):
                    cur_f = fidxs[cur_pos]
                    want_f = cur_f + t_gap
                    ins = bisect_left(fidxs, want_f, lo=cur_pos + 1)
                    best_pos = -1
                    best_err = 10**9
                    for cand in (ins - 1, ins):
                        if cur_pos < cand < n:
                            gap = fidxs[cand] - cur_f
                            if lo_gap <= gap <= hi_gap:
                                err = abs(gap - t_gap)
                                if err < best_err:
                                    best_err = err
                                    best_pos = cand
                    if best_pos < 0:
                        ok = False
                        break
                    # Reject if ANY sample in (cur_pos, best_pos] marks a camera cut
                    if cut_prefix[best_pos + 1] - cut_prefix[cur_pos + 1] > 0:
                        ok = False
                        break
                    win.append(seq[best_pos])
                    cur_pos = best_pos
                if ok:
                    self.windows.append(win)
                    last_start_frame = sf

    def __len__(self) -> int:
        return len(self.windows)

    def __getitem__(self, idx: int) -> dict[str, np.ndarray]:
        import torch

        cv2.setNumThreads(0)
        win = self.windows[idx]
        do_flip = self.augment and (np.random.random() < 0.5)

        t_triplets = np.empty((self.seq_len, 3, self.height, self.width, 3), dtype=np.uint8)
        t_ball_xy = np.full((self.seq_len, 2), -1.0, dtype=np.float32)
        t_ball_vc = np.zeros((self.seq_len,), dtype=np.int64)

        for ti, s in enumerate(win):
            imgs = [_read_rgb(s.img_t2), _read_rgb(s.img_t1), _read_rgb(s.img_t0)]
            in_h, in_w = imgs[2].shape[:2]
            sx_img = float(in_w) / float(s.orig_w)
            sy_img = float(in_h) / float(s.orig_h)
            buv = s.ball_uv.copy()
            bvc = int(s.ball_vc)
            if bvc > 0:
                buv[0] *= sx_img
                buv[1] *= sy_img
            if do_flip:
                imgs = [np.ascontiguousarray(im[:, ::-1]) for im in imgs]
                if bvc > 0:
                    buv[0] = float(in_w) - buv[0]
            for k in range(3):
                t_triplets[ti, k] = cv2.resize(imgs[k], (self.width, self.height), interpolation=cv2.INTER_LINEAR)
            if self.augment and self.chest_logo_prob > 0.0:
                from .hard_negatives import inject_hard_negatives_triplet

                sx_o = float(self.width) / float(s.orig_w)
                sy_o = float(self.height) / float(s.orig_h)
                db = s.det_boxes_xyxy.copy()
                if len(db) > 0:
                    db[:, [0, 2]] *= sx_o
                    db[:, [1, 3]] *= sy_o
                    if do_flip:
                        x0n = float(self.width) - db[:, 2]
                        x1n = float(self.width) - db[:, 0]
                        db[:, 0], db[:, 2] = x0n, x1n
                buv_s = np.array(
                    [float(buv[0]) * float(self.width) / float(in_w), float(buv[1]) * float(self.height) / float(in_h)],
                    dtype=np.float32,
                ) if bvc > 0 else np.array([-1.0, -1.0], dtype=np.float32)
                step_imgs = [t_triplets[ti, 0], t_triplets[ti, 1], t_triplets[ti, 2]]
                inject_hard_negatives_triplet(
                    step_imgs, db, s.det_labels, s.det_has_ball, buv_s, bvc,
                    chest_logo_prob=self.chest_logo_prob, arena_distractor_prob=self.chest_logo_prob * 0.7,
                )
            if bvc > 0:
                nx = float(buv[0]) / float(in_w)
                ny = float(buv[1]) / float(in_h)
                if 0.0 <= nx <= 1.0 and 0.0 <= ny <= 1.0:
                    t_ball_xy[ti, 0] = nx
                    t_ball_xy[ti, 1] = ny
                    t_ball_vc[ti] = bvc

        return {
            "seq_triplets_u8": torch.from_numpy(t_triplets),  # (T, 3, H, W, 3) uint8
            "seq_ball_xy": torch.from_numpy(t_ball_xy),       # (T, 2) float32
            "seq_ball_vc": torch.from_numpy(t_ball_vc),       # (T,) int64
        }


def gpu_prepare_omni_sequence_batch(
    seq_triplets_u8,
    seq_ball_xy,
    seq_ball_vc,
    *,
    augment: bool = True,
    blackout_prob: float = 0.65,
    blackout_min_steps: int = 3,
    blackout_max_steps: int = 6,
    force_blackout_span: tuple[int, int] | None = None,
):
    """Prepare ``(B, T, 3, H, W, 3)`` sequence batch on GPU with TOTNet long-occlusion blackout.

    Applies sequence-consistent photometric shifts + masks a local 48x48 patch centered on
    the ground-truth ball across ``3..6`` consecutive steps (1.0-2.0s) so the recurrent
    ConvGRU must rely on ``holder_map`` + memory propagation rather than local ball texture.
    """
    import torch

    compute_dtype = torch.bfloat16 if (seq_triplets_u8.is_cuda and torch.cuda.is_bf16_supported()) else torch.float32
    x = seq_triplets_u8.permute(0, 1, 2, 5, 3, 4).to(dtype=compute_dtype).mul_(1.0 / 255.0)
    b, t_len, _, _, h, w = x.shape
    device = x.device
    b_vc = seq_ball_vc.clone()
    blackout_mask = torch.zeros((b, t_len), device=device, dtype=torch.bool)

    if augment:
        alpha = torch.empty((b, 1, 1, 1, 1, 1), device=device, dtype=compute_dtype).uniform_(0.78, 1.24)
        wb = torch.empty((b, 1, 1, 3, 1, 1), device=device, dtype=compute_dtype).uniform_(0.88, 1.12)
        beta = torch.empty((b, 1, 1, 1, 1, 1), device=device, dtype=compute_dtype).uniform_(-0.08, 0.08)
        x = x.mul_(alpha * wb).add_(beta).clamp_(0.0, 1.0)

    # Synthetic multi-step ball blackout (simulates 1.0-2.0s behind-the-back / screen occlusion)
    if force_blackout_span is not None or (augment and blackout_prob > 0.0):
        gx = torch.linspace(0.0, 1.0, w, device=device, dtype=torch.float32).view(1, 1, 1, 1, 1, w)
        gy = torch.linspace(0.0, 1.0, h, device=device, dtype=torch.float32).view(1, 1, 1, 1, h, 1)
        if force_blackout_span is not None:
            t_s, t_e = force_blackout_span
            do_bo = torch.ones((b,), device=device, dtype=torch.bool)
            t_idx = torch.arange(t_len, device=device).view(1, t_len)
            step_bo = do_bo.view(b, 1) & (t_idx >= t_s) & (t_idx < t_e)
        else:
            do_bo = torch.rand((b,), device=device) < blackout_prob
            max_len = min(blackout_max_steps, max(1, t_len - 2))
            min_len = min(blackout_min_steps, max_len)
            bo_len = torch.randint(min_len, max_len + 1, (b,), device=device)
            # Start after step 0 or 1 so ConvGRU has initial context before occlusion hits!
            max_start = (t_len - bo_len).clamp_min(1)
            bo_start = (torch.rand((b,), device=device) * max_start.float()).long().clamp(min=1)
            t_idx = torch.arange(t_len, device=device).view(1, t_len)
            step_bo = do_bo.view(b, 1) & (t_idx >= bo_start.view(b, 1)) & (t_idx < (bo_start + bo_len).view(b, 1))

        # Only black out steps where ball is in-frame
        step_bo = step_bo & (b_vc > 0)
        blackout_mask = step_bo
        bx = seq_ball_xy[:, :, 0].view(b, t_len, 1, 1, 1, 1)
        by = seq_ball_xy[:, :, 1].view(b, t_len, 1, 1, 1, 1)
        # Shortcut-proof occluder: large random-size & random-offset box covering the ball
        # (never centered on the ball!) PLUS a matching distractor box elsewhere on court.
        if force_blackout_span is not None:
            rad_x = torch.full((b, t_len, 1, 1, 1, 1), 65.0 / float(w), device=device)
            rad_y = torch.full((b, t_len, 1, 1, 1, 1), 75.0 / float(h), device=device)
            off_x = torch.full((b, t_len, 1, 1, 1, 1), 34.0 / float(w), device=device)
            off_y = torch.full((b, t_len, 1, 1, 1, 1), -32.0 / float(h), device=device)
            dist_x = (1.0 - bx).clamp(0.15, 0.85)
            dist_y = (1.0 - by).clamp(0.20, 0.80)
        else:
            rad_x = torch.empty((b, 1, 1, 1, 1, 1), device=device).uniform_(48.0 / float(w), 88.0 / float(w))
            rad_y = torch.empty((b, 1, 1, 1, 1, 1), device=device).uniform_(52.0 / float(h), 96.0 / float(h))
            # Offset up to +-65% of radius so the ball is strictly covered yet anywhere inside the box
            off_x = (torch.rand((b, 1, 1, 1, 1, 1), device=device) * 2.0 - 1.0) * (rad_x * 0.65)
            off_y = (torch.rand((b, 1, 1, 1, 1, 1), device=device) * 2.0 - 1.0) * (rad_y * 0.65)
            dist_x = torch.empty((b, 1, 1, 1, 1, 1), device=device).uniform_(0.12, 0.88)
            dist_y = torch.empty((b, 1, 1, 1, 1, 1), device=device).uniform_(0.15, 0.85)

        cx_occ = (bx + off_x).clamp(0.0, 1.0)
        cy_occ = (by + off_y).clamp(0.0, 1.0)
        in_ball_occ = (
            step_bo.view(b, t_len, 1, 1, 1, 1)
            & ((gx - cx_occ).abs() <= rad_x)
            & ((gy - cy_occ).abs() <= rad_y)
        )
        in_dist_occ = (
            step_bo.view(b, t_len, 1, 1, 1, 1)
            & ((gx - dist_x).abs() <= rad_x)
            & ((gy - dist_y).abs() <= rad_y)
        )
        in_patch = in_ball_occ | in_dist_occ
        fill_col = x.mean(dim=(-2, -1), keepdim=True)
        x = torch.where(in_patch, fill_col, x)
        b_vc = torch.where(step_bo, torch.full_like(b_vc, 3), b_vc)

    mean = torch.tensor(IMAGENET_MEAN, device=device, dtype=compute_dtype).view(1, 1, 1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=device, dtype=compute_dtype).view(1, 1, 1, 3, 1, 1)
    x = (x - mean) / std
    return x, b_vc, blackout_mask
