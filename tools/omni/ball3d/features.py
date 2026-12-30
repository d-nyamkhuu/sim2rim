"""Canonical court-normalized 3D geometric features for the Temporal Ball 3D Lifter.

All inputs are expressed in canonical court coordinates (meters, normalized by court dims)
so the model transfers zero-shot across any real NBA/NCAA/FIBA broadcast camera without
any RGB appearance sim-to-real gap.

The exact same feature math is implemented in tools/court_kp/viewer/webgpu_backend.js.
"""

from __future__ import annotations

import math
import numpy as np

SEQ_LEN = 32
FEATURE_DIM = 44
Z_SCALE = 6.0
STATE_NAMES = ("held", "pass", "shot", "loose")

NBA_HALF_L = 28.6512 * 0.5  # 14.3256 m
NBA_HALF_W = 15.24 * 0.5    # 7.62 m
NBA_RIM_X = NBA_HALF_L - 1.5748  # 12.7508 m
NBA_RIM_Z = 3.048


def _clamp(v: float, lo: float, hi: float) -> float:
    return lo if v < lo else (hi if v > hi else v)


def build_frame_features(
    cam_pos: np.ndarray,
    ray_dir: np.ndarray | None,
    vis_flag: float,
    ball_conf: float,
    is_consensus: float,
    dt_sec: float,
    players: list[tuple[float, float, float, float]],
    *,
    half_l: float = NBA_HALF_L,
    half_w: float = NBA_HALF_W,
    rim_x: float = NBA_RIM_X,
    rim_z: float = NBA_RIM_Z,
    last_xy: tuple[float, float] | None = None,
) -> np.ndarray:
    """Build the 44-dim canonical court feature vector for a single frame.

    Args:
        cam_pos: (3,) camera position in court meters [Cx, Cy, Cz].
        ray_dir: (3,) unit camera ray direction [dx, dy, dz] pointing from camera through
            the undistorted 2D ball pixel, or None when ball is occluded/missing.
        vis_flag: 1.0 if 2D ball ray is observed, 0.0 otherwise.
        ball_conf: [0, 1] detector/temporal confidence.
        is_consensus: 1.0 if DET + TMP heads agree, else 0.0.
        dt_sec: frame delta in seconds (clamped to [0.008, 0.20]).
        players: list of (px, py, height_m, holder_conf) for active court players.
        last_xy: fallback (x, y) for sorting players when ball ray is missing.
    """
    feat = np.zeros(FEATURE_DIM, dtype=np.float32)
    cx, cy, cz = float(cam_pos[0]), float(cam_pos[1]), float(cam_pos[2])
    has_ray = vis_flag > 0.5 and ray_dir is not None

    if has_ray:
        dx, dy, dz = float(ray_dir[0]), float(ray_dir[1]), float(ray_dir[2])
        nrm = math.sqrt(dx * dx + dy * dy + dz * dz)
        if nrm > 1e-6:
            dx /= nrm
            dy /= nrm
            dz /= nrm
        else:
            has_ray = False
            dx = dy = dz = 0.0
    else:
        dx = dy = dz = 0.0

    # 1. Camera & ray geometry (14 dims)
    feat[0] = 1.0 if has_ray else 0.0
    feat[1] = _clamp(float(ball_conf), 0.0, 1.0) if has_ray else 0.0
    feat[2] = 1.0 if (has_ray and is_consensus > 0.5) else 0.0
    feat[3] = _clamp(float(dt_sec) / 0.0333333, 0.1, 4.0)
    feat[4] = _clamp(cx / 20.0, -2.5, 2.5)
    feat[5] = _clamp(cy / 25.0, -2.5, 2.5)
    feat[6] = _clamp(cz / 15.0, 0.0, 3.0)
    feat[7] = dx
    feat[8] = dy
    feat[9] = dz

    if has_ray and dz < -1e-4:
        lam0 = (0.0 - cz) / dz
        if 0.5 < lam0 < 120.0:
            feat[10] = _clamp((cx + lam0 * dx) / half_l, -2.0, 2.0)
            feat[11] = _clamp((cy + lam0 * dy) / half_w, -2.0, 2.0)
        lam2 = (2.0 - cz) / dz
        if 0.5 < lam2 < 120.0:
            feat[12] = _clamp((cx + lam2 * dx) / half_l, -2.0, 2.0)
            feat[13] = _clamp((cy + lam2 * dy) / half_w, -2.0, 2.0)

    # 2. Both 3D rim anchors (6 dims = 2 rims * 3)
    rims = ((-rim_x, 0.0, rim_z), (rim_x, 0.0, rim_z))
    dxy2 = dx * dx + dy * dy
    for ri, (rx, ry, rz) in enumerate(rims):
        base = 14 + ri * 3
        if has_ray:
            vx, vy, vz = rx - cx, ry - cy, rz - cz
            lam_r = vx * dx + vy * dy + vz * dz
            if lam_r > 0.5:
                px_r = cx + lam_r * dx
                py_r = cy + lam_r * dy
                pz_r = cz + lam_r * dz
                d3_r = math.sqrt((px_r - rx) ** 2 + (py_r - ry) ** 2 + (pz_r - rz) ** 2)
                feat[base] = math.exp(-d3_r / 2.0)
                feat[base + 1] = _clamp(lam_r / 40.0, 0.0, 2.5)
                # Ray height at horizontal closest point to rim
                if dxy2 > 1e-6:
                    lam_h = ((rx - cx) * dx + (ry - cy) * dy) / dxy2
                    z_h = cz + lam_h * dz
                    feat[base + 2] = _clamp(z_h / Z_SCALE, -0.5, 1.5)
                else:
                    feat[base + 2] = _clamp(pz_r / Z_SCALE, -0.5, 1.5)

    # 3. Top-4 nearest players to the ball ray (or last_xy / holder when missing) (24 dims = 4 * 6)
    scored_players: list[tuple[float, float, float, float, float, float, float]] = []
    for px, py, ph, hconf in players:
        if has_ray and dxy2 > 1e-6:
            lam_p = ((px - cx) * dx + (py - cy) * dy) / dxy2
            if lam_p < 0.5:
                lam_p = 0.5
            qx = cx + lam_p * dx
            qy = cy + lam_p * dy
            z_at_p = cz + lam_p * dz
            d_perp = math.hypot(qx - px, qy - py)
            z_lo = 0.0
            z_hi = ph + 0.45
            if z_at_p < z_lo:
                d_z = z_lo - z_at_p
            elif z_at_p > z_hi:
                d_z = z_at_p - z_hi
            else:
                d_z = 0.0
            d3 = math.hypot(d_perp, d_z)
            sort_key = d3 - 0.55 * float(hconf)
            prox = math.exp(-d3 / 1.5)
            scored_players.append((
                sort_key,
                _clamp(px / half_l, -1.5, 1.5),
                _clamp(py / half_w, -1.5, 1.5),
                prox,
                _clamp(z_at_p / Z_SCALE, -0.3, 1.6),
                _clamp(float(hconf), 0.0, 1.0),
                _clamp(lam_p / 40.0, 0.0, 2.5),
            ))
        else:
            if last_xy is not None:
                d2 = math.hypot(px - last_xy[0], py - last_xy[1])
                sort_key = d2 - 2.2 * float(hconf)
                prox = math.exp(-d2 / 2.0) * 0.5
            else:
                sort_key = -float(hconf)
                prox = 0.0
            scored_players.append((
                sort_key,
                _clamp(px / half_l, -1.5, 1.5),
                _clamp(py / half_w, -1.5, 1.5),
                prox,
                0.20,  # nominal waist height (~1.2m / 6.0)
                _clamp(float(hconf), 0.0, 1.0),
                0.0,
            ))

    scored_players.sort(key=lambda item: item[0])
    for pi, sp in enumerate(scored_players[:4]):
        base = 20 + pi * 6
        feat[base] = sp[1]
        feat[base + 1] = sp[2]
        feat[base + 2] = sp[3]
        feat[base + 3] = sp[4]
        feat[base + 4] = sp[5]
        feat[base + 5] = sp[6]

    return feat


def make_broadcast_camera_sequence(
    ball_xyz: np.ndarray,
    rng: np.random.Generator,
    img_w: float = 1280.0,
    img_h: float = 720.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate a realistic panning/zooming NBA broadcast camera sequence for a clip.

    Returns:
        cam_pos: (N, 3) camera positions in court meters
        R_seq:   (N, 3, 3) world-to-camera OpenCV rotation matrices
        f_seq:   (N,) focal lengths in pixels (for img_w x img_h)
    """
    n = len(ball_xyz)
    # Randomize broadcast arena mount (both near -Y and occasional far +Y cameras)
    side_y = -1.0 if rng.random() < 0.85 else 1.0
    cam_x = float(rng.uniform(-5.5, 5.5))
    cam_y = side_y * float(rng.uniform(15.5, 29.0))
    cam_z = float(rng.uniform(6.5, 16.5))
    base_pos = np.array([cam_x, cam_y, cam_z], dtype=np.float64)

    # Smooth low-frequency tripod/calibration jitter
    pos_drift = np.zeros((n, 3), dtype=np.float64)
    cam_pos = base_pos[None, :] + pos_drift

    # Focal length (telephoto NBA broadcast: 1.0W .. 3.0W) with optional slow zoom
    f0 = float(rng.uniform(0.95, 2.85)) * img_w
    f_slope = float(rng.uniform(-0.08, 0.08)) * img_w / max(1, n)
    f_seq = np.clip(f0 + np.arange(n, dtype=np.float64) * f_slope, 0.75 * img_w, 3.5 * img_w)

    # Smooth camera look-at target tracking the play (with realistic operator lag!)
    tgt = np.zeros((n, 3), dtype=np.float64)
    cur = np.array([ball_xyz[0, 0] * 0.75, ball_xyz[0, 1] * 0.35, 1.0], dtype=np.float64)
    alpha = float(rng.uniform(0.05, 0.14))
    for i in range(n):
        des = np.array([
            np.clip(ball_xyz[i, 0] * 0.82, -12.5, 12.5),
            np.clip(ball_xyz[i, 1] * 0.40, -5.0, 5.0),
            1.1,
        ], dtype=np.float64)
        cur = cur * (1.0 - alpha) + des * alpha
        tgt[i] = cur

    # Build OpenCV world-to-camera rotation matrices (x right, y down, z forward)
    R_seq = np.zeros((n, 3, 3), dtype=np.float64)
    up_w = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    for i in range(n):
        fwd = tgt[i] - cam_pos[i]
        fwd /= max(1e-8, float(np.linalg.norm(fwd)))
        right = np.cross(fwd, up_w)
        rn = float(np.linalg.norm(right))
        if rn < 1e-6:
            right = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        else:
            right /= rn
        down = np.cross(fwd, right)
        R_seq[i, 0] = right
        R_seq[i, 1] = down
        R_seq[i, 2] = fwd

    return cam_pos, R_seq, f_seq
