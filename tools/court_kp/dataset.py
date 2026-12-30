"""Dataset indexing, canonicalization, and sim-to-real augmentations for 57-kp court training.

Reads standard Sim2Rim clip directories (produced by ``sim2rim bulk`` or
``examples/prepare_hf_subset.py``) directly from ``labels/master.jsonl`` and
``labels/clip.json``, preserving all 57 extended court + 3D hoop landmarks and
camera calibration matrices.
"""
from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

from examples.clip_data import clip_dirs

from .schema import EXT57_HFLIP, NUM_KEYPOINTS, canonicalize_ext57

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

_ROT180_H = np.diag([-1.0, -1.0, 1.0])


@dataclass
class CourtSample:
    image_path: str
    width: int
    height: int
    league: str
    xy: np.ndarray  # (57, 2) float32 in original pixel coordinates (canonicalized)
    vis: np.ndarray  # (57,) int64 (0=outside, 1=occluded, 2=visible)
    H_gt: np.ndarray  # (3, 3) float64 canonical floor-to-image homography
    rotated_180: bool = False


def _index_one_clip(args: tuple[Path, int, bool]) -> list[CourtSample]:
    clip_dir, frame_stride, canonicalize = args
    master_path = clip_dir / "labels" / "master.jsonl"
    frames_dir = clip_dir / "frames"
    if not master_path.is_file() or not frames_dir.is_dir():
        return []
    existing_imgs = {p.name for p in frames_dir.glob("rgb_*.jpg")}
    if not existing_imgs:
        return []

    clip_meta_path = clip_dir / "labels" / "clip.json"
    scene_path = clip_dir / "scene.json"
    clip_meta = json.loads(clip_meta_path.read_text()) if clip_meta_path.is_file() else {}
    scene_meta = json.loads(scene_path.read_text()) if scene_path.is_file() else {}

    league = (
        clip_meta.get("court", {}).get("name")
        or scene_meta.get("court", {}).get("name")
        or scene_meta.get("court_name")
        or "nba"
    )
    width = int(clip_meta.get("width") or scene_meta.get("width") or 1280)
    height = int(clip_meta.get("height") or scene_meta.get("height") or 720)

    out: list[CourtSample] = []
    with master_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            head = line[:260]
            pos = head.find("rgb_")
            if pos != -1:
                img_name = head[pos : pos + 12]
                if img_name.endswith(".jpg") and img_name not in existing_imgs:
                    continue
            rec = json.loads(line)
            frame_idx = int(rec["frame"])
            if frame_stride > 1 and (frame_idx % frame_stride) != 0:
                continue
            rel_img = rec.get("image") or f"frames/rgb_{frame_idx + 1:04d}.jpg"
            img_path = clip_dir / rel_img
            if not img_path.is_file():
                continue
            ck = rec.get("court_kp_extended")
            if not ck or len(ck.get("vis", ())) != NUM_KEYPOINTS:
                continue

            xy = np.asarray(ck["xy"], dtype=np.float32).reshape(NUM_KEYPOINTS, 2)
            vis = np.asarray(ck["vis"], dtype=np.int64).reshape(NUM_KEYPOINTS)
            cam = rec.get("camera", {})
            cam_pos = np.asarray(cam["position"], dtype=np.float64) if "position" in cam else None
            cam_R = np.asarray(cam["R"], dtype=np.float64).reshape(3, 3) if "R" in cam else None
            H_raw = (
                np.asarray(cam["H_floor_to_image"], dtype=np.float64).reshape(3, 3)
                if "H_floor_to_image" in cam
                else np.eye(3, dtype=np.float64)
            )

            if canonicalize:
                xy, vis, rotated = canonicalize_ext57(xy, vis, cam_pos=cam_pos, cam_R=cam_R)
                H_gt = (H_raw @ _ROT180_H) if rotated else H_raw
            else:
                rotated = False
                H_gt = H_raw

            if int((vis > 0).sum()) < 4:
                continue

            out.append(
                CourtSample(
                    image_path=str(img_path),
                    width=width,
                    height=height,
                    league=str(league).lower(),
                    xy=xy,
                    vis=vis,
                    H_gt=H_gt,
                    rotated_180=rotated,
                )
            )
    return out


def discover_court_samples(
    data_root: Path,
    split: str,
    *,
    frame_stride: int = 1,
    canonicalize: bool = True,
    max_samples: int | None = None,
    cache_path: Path | None = None,
    index_workers: int = 10,
) -> list[CourtSample]:
    """Index all decoded frames with 57-point ``court_kp_extended`` annotations.

    Uses a fast pre-filter + parallel per-clip parsing and optionally reads/writes a
    ``.npz`` cache so multi-run training over 100k+ frames loads in < 1 second.
    """
    if cache_path is not None and cache_path.is_file():
        samples = _load_cache(cache_path)
        return samples[:max_samples] if max_samples else samples

    cdirs = clip_dirs(data_root, split)
    tasks = [(c, frame_stride, canonicalize) for c in cdirs]
    samples: list[CourtSample] = []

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


def _save_cache(path: Path, samples: list[CourtSample]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        image_path=np.array([s.image_path for s in samples], dtype=object),
        width=np.array([s.width for s in samples], dtype=np.int32),
        height=np.array([s.height for s in samples], dtype=np.int32),
        league=np.array([s.league for s in samples], dtype=object),
        xy=np.stack([s.xy for s in samples], axis=0),
        vis=np.stack([s.vis for s in samples], axis=0),
        H_gt=np.stack([s.H_gt for s in samples], axis=0),
        rotated_180=np.array([s.rotated_180 for s in samples], dtype=bool),
    )


def _load_cache(path: Path) -> list[CourtSample]:
    data = np.load(path, allow_pickle=True)
    n = len(data["width"])
    return [
        CourtSample(
            image_path=str(data["image_path"][i]),
            width=int(data["width"][i]),
            height=int(data["height"][i]),
            league=str(data["league"][i]),
            xy=data["xy"][i].astype(np.float32),
            vis=data["vis"][i].astype(np.int64),
            H_gt=data["H_gt"][i].astype(np.float64),
            rotated_180=bool(data["rotated_180"][i]),
        )
        for i in range(n)
    ]


# ---------------------------------------------------------------------------
# Sim-to-real geometric & photometric augmentations
# ---------------------------------------------------------------------------

def _apply_hflip(
    img: np.ndarray,
    xy: np.ndarray,
    vis: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    _h, w = img.shape[:2]
    img_f = np.ascontiguousarray(img[:, ::-1])
    perm = np.asarray(EXT57_HFLIP, dtype=np.int64)
    xy_f = xy[perm].copy()
    vis_f = vis[perm].copy()
    xy_f[:, 0] = float(w) - xy_f[:, 0]
    return img_f, xy_f, vis_f


def _apply_affine(
    img: np.ndarray,
    xy: np.ndarray,
    vis: np.ndarray,
    out_w: int,
    out_h: int,
    rng: np.random.Generator,
    *,
    augment: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    in_h, in_w = img.shape[:2]
    if not augment:
        resized = cv2.resize(img, (out_w, out_h), interpolation=cv2.INTER_LINEAR)
        xy_out = xy.copy()
        xy_out[:, 0] *= out_w / float(in_w)
        xy_out[:, 1] *= out_h / float(in_h)
        vis_out = vis.copy()
        oob = (xy_out[:, 0] < 0) | (xy_out[:, 0] >= out_w) | (xy_out[:, 1] < 0) | (xy_out[:, 1] >= out_h)
        vis_out[oob] = 0
        return resized, xy_out, vis_out

    # Base scale mapping input -> output, perturbed by scale, slight aspect jitter, rotation & shift
    sx = (out_w / float(in_w)) * float(rng.uniform(0.85, 1.22))
    sy = sx * float(rng.uniform(0.95, 1.05))
    angle_deg = float(rng.uniform(-7.0, 7.0)) if rng.random() < 0.7 else 0.0
    rad = np.deg2rad(angle_deg)
    ca, sa = float(np.cos(rad)), float(np.sin(rad))

    cx_in, cy_in = in_w * 0.5, in_h * 0.5
    cx_out = out_w * (0.5 + float(rng.uniform(-0.08, 0.08)))
    cy_out = out_h * (0.5 + float(rng.uniform(-0.08, 0.08)))

    # M maps (x_in, y_in, 1) -> (x_out, y_out)
    M = np.array(
        [
            [sx * ca, -sy * sa, cx_out - (sx * ca * cx_in - sy * sa * cy_in)],
            [sx * sa, sy * ca, cy_out - (sx * sa * cx_in + sy * ca * cy_in)],
        ],
        dtype=np.float32,
    )
    warped = cv2.warpAffine(
        img, M, (out_w, out_h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(114, 114, 114)
    )

    ones = np.ones((len(xy), 1), dtype=np.float32)
    xy_out = (np.hstack([xy, ones]) @ M.T).astype(np.float32)
    vis_out = vis.copy()
    oob = (xy_out[:, 0] < 0) | (xy_out[:, 0] >= out_w) | (xy_out[:, 1] < 0) | (xy_out[:, 1] >= out_h)
    vis_out[oob] = 0
    return warped, xy_out, vis_out


def _apply_photometric_sim2real(
    img: np.ndarray,
    xy: np.ndarray,
    vis: np.ndarray,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Aggressive photometric, broadcast-compression, blur, and occlusion randomization."""
    out = img.astype(np.float32)

    # 1. Brightness, contrast, per-channel white-balance / arena color-temp shift
    if rng.random() < 0.85:
        alpha = float(rng.uniform(0.70, 1.35))  # contrast
        beta = float(rng.uniform(-28.0, 28.0))  # brightness
        wb = rng.uniform(0.86, 1.15, size=(1, 1, 3)).astype(np.float32)
        out = out * alpha * wb + beta

    # 2. Gamma / exposure curve (simulates bright LED arenas vs dim high-school gyms)
    if rng.random() < 0.5:
        gamma = float(rng.uniform(0.72, 1.38))
        out = np.power(np.clip(out, 0.0, 255.0) / 255.0, gamma) * 255.0

    out_u8 = np.clip(out, 0.0, 255.0).astype(np.uint8)

    # 3. HSV hue & saturation shift (breaks Blender hardwood/paint color overfitting)
    if rng.random() < 0.75:
        hsv = cv2.cvtColor(out_u8, cv2.COLOR_RGB2HSV).astype(np.float32)
        hsv[..., 0] = (hsv[..., 0] + float(rng.uniform(-12.0, 12.0))) % 180.0
        hsv[..., 1] = np.clip(hsv[..., 1] * float(rng.uniform(0.55, 1.45)), 0.0, 255.0)
        out_u8 = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)

    # 4. Broadcast pan motion blur OR lens defocus blur
    r_blur = rng.random()
    if r_blur < 0.25:
        k = int(rng.choice([3, 5, 7]))
        kernel = np.zeros((k, k), dtype=np.float32)
        kernel[k // 2, :] = 1.0 / k  # horizontal camera pan blur
        out_u8 = cv2.filter2D(out_u8, -1, kernel)
    elif r_blur < 0.45:
        k = int(rng.choice([3, 5]))
        out_u8 = cv2.GaussianBlur(out_u8, (k, k), sigmaX=float(rng.uniform(0.5, 1.5)))

    # 5. Sensor noise
    if rng.random() < 0.35:
        sigma = float(rng.uniform(2.0, 10.0))
        noise = rng.normal(0.0, sigma, size=out_u8.shape).astype(np.float32)
        out_u8 = np.clip(out_u8.astype(np.float32) + noise, 0.0, 255.0).astype(np.uint8)

    # 6. Broadcast / YouTube JPEG re-compression artifacts
    if rng.random() < 0.45:
        quality = int(rng.integers(38, 92))
        ok, enc = cv2.imencode(".jpg", cv2.cvtColor(out_u8, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), quality])
        if ok:
            dec = cv2.imdecode(enc, cv2.IMREAD_COLOR)
            if dec is not None:
                out_u8 = cv2.cvtColor(dec, cv2.COLOR_BGR2RGB)

    # 7. Random rectangular cutouts (simulates TV scorebugs, graphics, and player occlusions)
    vis_out = vis.copy()
    if rng.random() < 0.50:
        h, w = out_u8.shape[:2]
        for _ in range(int(rng.integers(1, 4))):
            rw = int(rng.uniform(0.05, 0.22) * w)
            rh = int(rng.uniform(0.06, 0.25) * h)
            x0 = int(rng.integers(0, max(1, w - rw)))
            y0 = int(rng.integers(0, max(1, h - rh)))
            color = tuple(int(c) for c in rng.integers(0, 256, size=3))
            out_u8[y0 : y0 + rh, x0 : x0 + rw] = color
            covered = (xy[:, 0] >= x0) & (xy[:, 0] <= x0 + rw) & (xy[:, 1] >= y0) & (xy[:, 1] <= y0 + rh)
            vis_out[covered & (vis_out == 2)] = 1

    return out_u8, vis_out


class CourtKeypointDataset:
    """PyTorch-compatible dataset yielding compact uint8 images (or normalized float32) and 57-kp targets.

    When ``gpu_augment=True``, workers perform only fast JPEG decode + geometric H-flip/affine
    and emit compact ``uint8 (H, W, 3)`` tensors (4x smaller IPC & H2D bandwidth), while
    photometric domain randomization and ImageNet normalization run vectorized on the GPU.
    """

    def __init__(
        self,
        samples: list[CourtSample],
        *,
        input_width: int = 640,
        input_height: int = 384,
        augment: bool = False,
        gpu_augment: bool = True,
        seed: int = 42,
    ) -> None:
        self.samples = samples
        self.input_width = int(input_width)
        self.input_height = int(input_height)
        self.augment = bool(augment)
        self.gpu_augment = bool(gpu_augment)
        self.seed = int(seed)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        import torch

        s = self.samples[idx]
        bgr = cv2.imread(s.image_path, cv2.IMREAD_COLOR)
        if bgr is not None:
            img = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        else:
            with Image.open(s.image_path) as im:
                img = np.asarray(im.convert("RGB"), dtype=np.uint8)

        in_h, in_w = img.shape[:2]
        xy = s.xy.copy()
        if in_w != s.width or in_h != s.height:
            xy[:, 0] *= in_w / float(s.width)
            xy[:, 1] *= in_h / float(s.height)
        vis = s.vis.copy()

        # Worker-safe per-call RNG when augmenting
        rng = np.random.default_rng() if self.augment else np.random.default_rng(self.seed + idx)
        if self.augment and rng.random() < 0.5:
            img, xy, vis = _apply_hflip(img, xy, vis)

        img, xy, vis = _apply_affine(img, xy, vis, self.input_width, self.input_height, rng, augment=self.augment)

        coords_norm = np.stack(
            [xy[:, 0] / float(self.input_width), xy[:, 1] / float(self.input_height)],
            axis=-1,
        ).astype(np.float32)

        if self.gpu_augment:
            pixel_out = torch.from_numpy(np.ascontiguousarray(img))  # uint8 (H, W, 3)
        else:
            if self.augment:
                img, vis = _apply_photometric_sim2real(img, xy, vis, rng)
            x = (img.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
            pixel_out = torch.from_numpy(np.ascontiguousarray(x.transpose(2, 0, 1)))

        return {
            "pixel_values": pixel_out,
            "coords_norm": torch.from_numpy(coords_norm),
            "vis": torch.from_numpy(vis.astype(np.int64)),
            "orig_size": torch.tensor([s.width, s.height], dtype=torch.int64),
            "H_gt": torch.from_numpy(s.H_gt.astype(np.float64)),
            "league": s.league,
        }


def gpu_prepare_batch(
    images_hwc_u8,
    coords_norm,
    vis,
    *,
    augment: bool,
    channels_last: bool = True,
):
    """Vectorized GPU photometric sim-to-real augmentations + ImageNet normalization.

    Takes compact ``uint8 (B, H, W, 3)`` on GPU and returns normalized ``float32 (B, 3, H, W)``
    plus updated ``vis`` (downgrading ``2 -> 1`` under synthetic cutout occlusions).
    Runs in < 0.5 ms per batch on L4, eliminating ~20 ms/img of CPU work.
    """
    import torch
    import torch.nn.functional as F

    x = images_hwc_u8.permute(0, 3, 1, 2).contiguous().float().mul_(1.0 / 255.0)
    b, _c, h, w = x.shape
    device = x.device

    if augment:
        # 1. Contrast + per-channel arena white-balance + brightness
        mask_cb = (torch.rand((b, 1, 1, 1), device=device) < 0.85).float()
        alpha = 0.72 + 0.60 * torch.rand((b, 1, 1, 1), device=device)
        wb = 0.86 + 0.29 * torch.rand((b, 3, 1, 1), device=device)
        beta = -0.11 + 0.22 * torch.rand((b, 1, 1, 1), device=device)
        x_cb = x * (alpha * wb) + beta
        x = torch.where(mask_cb > 0.5, x_cb, x).clamp_(0.0, 1.0)

        # 2. Gamma / exposure curve (bright arena LEDs vs dim gyms)
        mask_g = (torch.rand((b, 1, 1, 1), device=device) < 0.50).float()
        gamma = 0.72 + 0.66 * torch.rand((b, 1, 1, 1), device=device)
        x = torch.where(mask_g > 0.5, x.clamp_min(1e-5).pow(gamma), x)

        # 3. Saturation jitter (breaks synthetic hardwood/paint color bias)
        mask_s = (torch.rand((b, 1, 1, 1), device=device) < 0.75).float()
        luma = 0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]
        sat = 0.55 + 0.90 * torch.rand((b, 1, 1, 1), device=device)
        x = torch.where(mask_s > 0.5, (luma + (x - luma) * sat).clamp_(0.0, 1.0), x)

        # 4. Horizontal broadcast pan blur (25%) or Gaussian defocus blur (20%)
        r_blur = torch.rand(b, device=device)
        pan_mask = r_blur < 0.25
        if pan_mask.any():
            k_pan = torch.ones((3, 1, 1, 5), device=device, dtype=x.dtype) / 5.0
            blurred = F.conv2d(x[pan_mask], k_pan, padding=(0, 2), groups=3)
            x[pan_mask] = blurred
        def_mask = (r_blur >= 0.25) & (r_blur < 0.45)
        if def_mask.any():
            k1d = torch.tensor([1.0, 2.0, 1.0], device=device, dtype=x.dtype) / 4.0
            k2d = (k1d[:, None] * k1d[None, :]).view(1, 1, 3, 3).repeat(3, 1, 1, 1)
            x[def_mask] = F.conv2d(x[def_mask], k2d, padding=1, groups=3)

        # 5. Sensor noise + broadcast quantization noise
        mask_n = (torch.rand((b, 1, 1, 1), device=device) < 0.45).float()
        sigma = (0.008 + 0.032 * torch.rand((b, 1, 1, 1), device=device)) * mask_n
        x = (x + torch.randn_like(x) * sigma).clamp_(0.0, 1.0)

        # 6. Fully vectorized GPU occlusion cutouts (scorebugs / player clusters, zero host sync)
        vis = vis.clone()
        cx = coords_norm[..., 0]  # (B, 57)
        cy = coords_norm[..., 1]  # (B, 57)
        cut_mask = torch.rand(b, device=device) < 0.50
        yy = torch.linspace(0.0, 1.0, h, device=device).view(1, 1, h, 1)
        xx = torch.linspace(0.0, 1.0, w, device=device).view(1, 1, 1, w)
        for _ in range(2):
            rw = 0.06 + 0.16 * torch.rand(b, device=device)
            rh = 0.07 + 0.18 * torch.rand(b, device=device)
            x0 = torch.rand(b, device=device) * (1.0 - rw)
            y0 = torch.rand(b, device=device) * (1.0 - rh)
            x1 = x0 + rw
            y1 = y0 + rh
            box = (
                cut_mask.view(b, 1, 1, 1)
                & (xx >= x0.view(b, 1, 1, 1)) & (xx <= x1.view(b, 1, 1, 1))
                & (yy >= y0.view(b, 1, 1, 1)) & (yy <= y1.view(b, 1, 1, 1))
            )
            fill = torch.rand((b, 3, 1, 1), device=device, dtype=x.dtype)
            x = torch.where(box, fill, x)
            covered = (
                cut_mask[:, None]
                & (cx >= x0[:, None]) & (cx <= x1[:, None])
                & (cy >= y0[:, None]) & (cy <= y1[:, None])
            )
            vis = torch.where(covered & (vis == 2), torch.ones_like(vis), vis)

    mean = torch.tensor([0.485, 0.456, 0.406], device=device, dtype=x.dtype).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device, dtype=x.dtype).view(1, 3, 1, 1)
    x = (x - mean) / std
    if channels_last:
        x = x.to(memory_format=torch.channels_last)
    return x, vis
