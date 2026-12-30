"""Virtual camera operators. Pure numpy: produce per-frame camera pose + focal length from game state.

Conventions: World z-up metres (see court.py); pinhole camera + optional radial distortion;
OpenCV extrinsics X_cam = R_cv @ X_world + t_cv; Blender rotation columns = [right, up, -forward].
"""
from __future__ import annotations

import math
import zlib
from dataclasses import dataclass

import numpy as np

from .core.geom import unit as _u
from .core.rng import U, sample_spec

UP = np.array([0.0, 0.0, 1.0])
CAMERA_TYPES = [
    "broadcast_main", "broadcast_left", "broadcast_right", "broadcast_opposite",
    "broadcast_high", "tactical_wide", "baseline_low", "baseline_high",
    "corner_high", "courtside_handheld", "skycam", "bleacher_phone", "tripod_static",
]
_BROADCAST_TRACK_KINDS = frozenset({"broadcast_main", "broadcast_left", "broadcast_right", "broadcast_opposite"})


def look_rotation(pos, target, roll=0.0):
    """Return (right, up, forward) unit vectors for a camera at pos looking at target."""
    f = _u(np.asarray(target, float) - np.asarray(pos, float))
    r = np.cross(f, UP)
    r = _u(np.array([1.0, 0.0, 0.0]) if np.linalg.norm(r) < 1e-6 else r)
    u = np.cross(r, f)
    if roll:
        c, s = math.cos(roll), math.sin(roll)
        r, u = c * r + s * u, -s * r + c * u
    return r, u, f


def opencv_extrinsics(pos, r, u, f):
    R = np.stack([r, -u, f], 0)
    return R, -R @ pos


def intrinsics(f_mm, sensor_w_mm, width, height):
    fx = f_mm / sensor_w_mm * width
    return np.array([[fx, 0, width / 2.0], [0, fx, height / 2.0], [0, 0, 1.0]])


def sample_distortion(cam, seed):
    """Per-frame radial distortion ``[k1, k2, 0, 0, 0]`` with a fixed image-space lens strength per shot.

    Each shot draws a seeded, FOV-independent radial coefficient ``kappa`` (first-order fractional shift
    at the horizontal border ``x = +/- W/2``; with ``k2`` the net border shift is ``kappa + q*kappa^2``)
    and ratio ``q = k2 / k1^2``, then scales ``k1[t] = kappa / r_edge[t]^2`` and ``k2[t] = q * k1[t]^2``
    per frame so zooming shots keep realistic, bounded edge bow and modest barrel overscan across every
    focal length. Because ``q >= 0.55 > 9/20`` for barrel (``k1 < 0``) and ``k2 >= 0`` for pincushion
    (``k1 >= 0``), the radial polynomial is globally strictly monotone everywhere on the sensor.
    """
    wide_kinds = frozenset({"courtside_handheld", "bleacher_phone", "baseline_low", "tactical_wide", "skycam"})
    kinds = cam["kind"]
    shot_ids = cam["shot_id"]
    Ks = cam.get("K")
    n = len(kinds)
    coeffs = np.zeros((n, 5), dtype=np.float64)
    if n == 0:
        return coeffs

    # Seed per view kind so synchronized multi-view cameras draw independent lenses.
    view_salt = zlib.crc32(str(kinds[0]).encode("utf-8")) & 0xFFFFFFFF
    rng = np.random.default_rng([seed, 1706, view_salt])

    i = 0
    while i < n:
        j = i + 1
        while j < n and shot_ids[j] == shot_ids[i]:
            j += 1
        kind = kinds[i]
        # Classify wide vs telephoto from the shot's opening focal length (causal & clip-length independent).
        if Ks is not None and len(Ks) > i:
            k_start = np.asarray(Ks[i], dtype=np.float64)
            r_edge_start = float(k_start[0, 2] / max(k_start[0, 0], 1.0))
            is_wide = (kind in wide_kinds) or (r_edge_start > 0.45)
        else:
            is_wide = kind in wide_kinds

        if is_wide:
            # Wide / mobile / courtside / short-focal lenses: predominantly barrel, occasionally rectilinear
            kappa = float(rng.uniform(-0.11, -0.015) if rng.random() < 0.90 else rng.uniform(-0.015, 0.015))
        else:
            # Telephoto broadcast box lenses: predominantly positive pincushion (+0.5%..+7.5% real NBA bow)
            # with a 25% mix of mild barrel / near-rectilinear for wider arena/FIBA lenses.
            kappa = float(rng.uniform(0.005, 0.075) if rng.random() < 0.75 else rng.uniform(-0.045, 0.005))

        q = float(rng.uniform(0.55, 0.95)) if kappa < 0.0 else float(rng.uniform(0.0, 0.25))

        for t in range(i, j):
            if Ks is not None and len(Ks) > t:
                Kt = np.asarray(Ks[t], dtype=np.float64)
                r_edge = float(Kt[0, 2] / max(Kt[0, 0], 1.0))
            else:
                r_edge = 0.65 if is_wide else 0.25
            inv_r2 = 1.0 / max(r_edge * r_edge, 1e-4)
            k1 = kappa * inv_r2
            k2 = q * k1 * k1
            coeffs[t] = [k1, k2, 0.0, 0.0, 0.0]
        i = j
    return coeffs


def distort_pixels(K, uv, coeffs):
    if coeffs is None or not np.any(coeffs):
        return uv
    delta = uv - K[:2, 2]
    r2 = np.sum((delta / np.array([K[0, 0], K[1, 1]])) ** 2, axis=-1, keepdims=True)
    return K[:2, 2] + delta * (1 + r2 * (coeffs[0] + coeffs[1] * r2))


def _inverse_radial_scale(rd, coeffs):
    """Invert the calibrated, monotone radial polynomial on the sensor."""
    k1, k2 = coeffs[:2]
    radius = rd.copy()
    for _ in range(8):
        r2 = radius ** 2
        radius -= (radius * (1 + r2 * (k1 + k2 * r2)) - rd) / (1 + r2 * (3 * k1 + 5 * k2 * r2))
    return np.divide(radius, rd, out=np.ones_like(rd), where=rd > 0)


def undistort_pixels(K, uv, coeffs):
    """Recover pinhole UVs for triangulation with the exported K, R and t."""
    if coeffs is None or not np.any(coeffs):
        return uv
    delta = np.asarray(uv) - K[:2, 2]
    rd = np.linalg.norm(delta / [K[0, 0], K[1, 1]], axis=-1, keepdims=True)
    return K[:2, 2] + delta * _inverse_radial_scale(rd, coeffs)


def overscan_padding(shape, K):
    """Symmetric border (px, py) by which a raster exceeds the W x H frame that K describes (cx = W/2, cy = H/2).

    Overscanned pinhole renders keep K for the central crop; any other shape is treated as unpadded (0, 0)."""
    height, width = shape[:2]
    out_w, out_h = int(round(2.0 * float(K[0, 2]))), int(round(2.0 * float(K[1, 2])))
    px, py = width - out_w, height - out_h
    if px < 0 or py < 0 or px % 2 or py % 2 or abs(2.0 * float(K[0, 2]) - out_w) > 1e-6 or abs(2.0 * float(K[1, 2]) - out_h) > 1e-6:
        return 0, 0
    return px // 2, py // 2


def overscan_margin(Ks, coeffs, width, height, *, pad=2):
    """Pinhole border (mx, my) in pixels so `warp_radial` never samples outside an overscanned render.

    `Ks`/`coeffs` are per-frame intrinsics and radial coefficients; the result covers every frame."""
    if coeffs is None:
        return 0, 0
    xs = np.arange(width, dtype=np.float64) + 0.5
    ys = np.arange(height, dtype=np.float64) + 0.5
    border = np.concatenate([np.c_[xs, np.full(width, ys[0])], np.c_[xs, np.full(width, ys[-1])],
                             np.c_[np.full(height, xs[0]), ys], np.c_[np.full(height, xs[-1]), ys]])
    need_x = need_y = 0.0
    seen = set()
    for K, c in zip(np.asarray(Ks, np.float64), np.asarray(coeffs, np.float64)):
        if not np.any(c):
            continue
        key = (K.tobytes(), c.tobytes())
        if key in seen:
            continue
        seen.add(key)
        fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
        x, y = (border[:, 0] - cx) / fx, (border[:, 1] - cy) / fy
        ratio = _inverse_radial_scale(np.hypot(x, y)[:, None], c)[:, 0]
        u, v = cx + fx * x * ratio, cy + fy * y * ratio
        need_x = max(need_x, -float(u.min()), float(u.max()) - width)
        need_y = max(need_y, -float(v.min()), float(v.max()) - height)
    if need_x <= 0 and need_y <= 0:
        return 0, 0
    return int(math.ceil(max(need_x, 0.0))) + pad, int(math.ceil(max(need_y, 0.0))) + pad


def warp_radial(pixels, K, coeffs, *, nearest=False):
    """Sample the pinhole raster at inverse-distorted output pixel centres (corner-origin UV).

    `pixels` may be an overscanned render (symmetric border around the W x H frame of K, see `overscan_padding`):
    the output is always the W x H frame, sampled from the border where the barrel lens reaches beyond the frame."""
    ox, oy = overscan_padding(pixels.shape, K)
    if coeffs is None or not np.any(coeffs):
        return pixels if not (ox or oy) else pixels[oy:pixels.shape[0] - oy, ox:pixels.shape[1] - ox]
    import cv2
    full_h, full_w = pixels.shape[:2]
    height, width = full_h - 2 * oy, full_w - 2 * ox
    fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
    x = (np.arange(width, dtype=np.float64) + 0.5 - cx) / fx
    y = (np.arange(height, dtype=np.float64)[:, None] + 0.5 - cy) / fy
    rd_max = math.hypot(max(abs(x[0]), abs(x[-1])), max(abs(float(y[0, 0])), abs(float(y[-1, 0])))) * 1.001
    rd_lut = np.linspace(0.0, rd_max, 2048)
    ratio = np.interp(np.hypot(x, y), rd_lut, _inverse_radial_scale(rd_lut, coeffs))
    u, v = cx + fx * x * ratio + ox, cy + fy * y * ratio + oy
    valid = (u >= 0) & (u < full_w) & (v >= 0) & (v < full_h)
    if nearest:
        mx, my = np.where(valid, np.floor(u), -1.0).astype(np.float32), np.where(valid, np.floor(v), -1.0).astype(np.float32)
        return cv2.remap(pixels, mx, my, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    mx = np.where(valid, np.clip(u - 0.5, 0.0, full_w - 1.0), -1.0).astype(np.float32)
    my = np.where(valid, np.clip(v - 0.5, 0.0, full_h - 1.0), -1.0).astype(np.float32)
    return cv2.remap(pixels, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)


def project(K, R, t, X, dist_coeffs=None):
    """Project Nx3 world points; returns Nx2 pixels and Nx1 depth (z_cam)."""
    Xc = np.atleast_2d(X) @ R.T + t
    z = Xc[:, 2:3]
    uv = (Xc[:, :2] / np.where(np.abs(z) < 1e-9, 1e-9, z)) @ K[:2, :2].T + K[:2, 2]
    return distort_pixels(K, uv, dist_coeffs), z[:, 0]


def floor_homography(K, R, t):
    """Homography mapping court floor (x, y, 1) [metres] -> image pixels."""
    Hm = K @ np.stack([R[:, 0], R[:, 1], t], 1)
    # Hm[2, 2] is the depth of the court origin; when it is ~0 (origin on the camera's focal plane) normalise by
    # the matrix norm instead of dividing by ~0 (a homography is only defined up to scale).
    return Hm / Hm[2, 2] if abs(Hm[2, 2]) > 1e-6 else Hm / np.linalg.norm(Hm)


class Spring:
    """Critically damped spring smoother (per component)."""

    def __init__(self, x0, omega):
        self.x = np.array(x0, float)
        self.v = np.zeros_like(self.x)
        self.w = omega

    def __call__(self, target, dt):
        w = self.w
        v_new = (self.v - dt * w * w * (self.x - target)) / (1.0 + 2.0 * dt * w + dt * dt * w * w)
        self.x = self.x + dt * v_new
        self.v = v_new
        return self.x


@dataclass
class CamFrame:
    pos: np.ndarray
    right: np.ndarray
    up: np.ndarray
    fwd: np.ndarray
    f_mm: float
    kind: str
    shot_id: int
    sensor_w: float = 36.0


class CameraOperator:
    """Generates a camera track for a recorded game (list of snapshot frames)."""

    def __init__(self, court, rng, kind="broadcast_main", width=1280, height=720, sensor_w=36.0, fps=30.0, params=None):
        self.c, self.rng, self.kind = court, rng, kind
        self.W, self.H, self.sensor_w, self.fps = width, height, sensor_w, fps
        self.p = dict(params or {})
        self.shot_id = 0

    def _rig(self, kind):
        r, L, W = self.rng, self.c.half_length, self.c.half_width
        side = self.p.get("side", int(r.choice([-1, 1])))
        base = dict(track=True, fov_fit=True, shake=0.0, dolly=False)
        specs = {
            "broadcast_main": dict(pos=lambda r: np.array([r.uniform(-1.5, 1.5), -(W + r.uniform(10, 20)), r.uniform(6.0, 10.5)]), zoom_pad=U((1.10, 1.32)), pan_omega=U((1.6, 2.6)), f_range=(22, 140)),
            "broadcast_left": dict(pos=lambda r: np.array([r.uniform(-11.0, -5.0), -(W + r.uniform(10, 18)), r.uniform(6.0, 10.5)]), zoom_pad=U((1.10, 1.32)), pan_omega=U((1.6, 2.6)), f_range=(22, 140)),
            "broadcast_right": dict(pos=lambda r: np.array([r.uniform(5.0, 11.0), -(W + r.uniform(10, 18)), r.uniform(6.0, 10.5)]), zoom_pad=U((1.10, 1.32)), pan_omega=U((1.6, 2.6)), f_range=(22, 140)),
            "broadcast_opposite": dict(pos=lambda r: np.array([r.uniform(-1.5, 1.5), W + r.uniform(10, 20), r.uniform(6.0, 10.5)]), zoom_pad=U((1.10, 1.32)), pan_omega=U((1.6, 2.6)), f_range=(22, 140)),
            "broadcast_high": dict(pos=lambda r: np.array([r.uniform(-2, 2), -(W + r.uniform(18, 30)), r.uniform(14, 22)]), zoom_pad=U((1.6, 2.2)), pan_omega=1.5, f_range=(25, 160)),
            "tactical_wide": dict(pos=lambda r: np.array([0.0, -(W + r.uniform(12, 20)), r.uniform(12, 20)]), track=False, target=np.array([0, 0, 0.0]), fov_fit=False, fixed_fov="full", f_range=(10, 80)),
            "baseline_low": dict(pos=lambda r: np.array([side * (L + r.uniform(2.0, 4.5)), r.choice([-1, 1]) * r.uniform(1.4, 3.0), r.uniform(0.6, 1.6)]), zoom_pad=1.3, pan_omega=2.2, shake=0.002, f_range=(16, 70)),
            "baseline_high": dict(pos=lambda r: np.array([side * (L + r.uniform(4, 9)), r.uniform(-3, 3), r.uniform(6, 11)]), zoom_pad=1.35, pan_omega=1.8, f_range=(18, 90)),
            "corner_high": dict(pos=lambda r: (sy := int(r.choice([-1, 1]))) and np.array([side * (L + r.uniform(3, 7)), sy * (W + r.uniform(3, 7)), r.uniform(5, 10)]), zoom_pad=1.4, pan_omega=1.8, f_range=(18, 100)),
            "courtside_handheld": dict(pos=lambda r: np.array([r.uniform(-L * 0.7, L * 0.7), -(W + r.uniform(1.0, 2.5)), r.uniform(1.0, 1.7)]), zoom_pad=1.25, pan_omega=3.0, shake=0.006, f_range=(16, 70), dolly=True),
            "skycam": dict(pos=lambda r: np.array([0.0, -r.uniform(3, 8), r.uniform(9, 14)]), zoom_pad=1.3, pan_omega=1.4, shake=0.0005, f_range=(16, 60), dolly=True, sky=True),
            "bleacher_phone": dict(pos=lambda r: np.array([r.uniform(-L * 0.6, L * 0.6), -(W + r.uniform(4, 11)), r.uniform(2.5, 7.0)]), zoom_pad=U((1.4, 2.4)), pan_omega=U((1.0, 2.0)), shake=U((0.004, 0.012)), f_range=(4.2, 9.5), sensor_w=6.4),
        }
        if kind in specs:
            return {**base, **sample_spec(r, specs[kind])}
        if kind == "tripod_static":
            half = bool(r.random() < 0.75)
            tx = side * L * 0.5 if half else 0.0
            return dict(base, pos=np.array([tx * 0.6, -(W + r.uniform(4.5, 9.5)), r.uniform(2.8, 6.0)]), track=False, target=np.array([tx, 0.5, 0.5]), fov_fit=False, fixed_fov="half" if half else "full", f_range=(10, 60))
        raise ValueError(kind)

    def _fit_f(self, pos, r, u, f, pts, pad, frange, sensor_w):
        """Focal length so that `pts` (world) fit inside the frame with padding."""
        rel = pts - pos
        z = rel @ f
        ok = z > 0.5
        if not np.any(ok):
            return frange[0]
        tan_x = max(float(np.max(np.abs(rel[ok] @ r) / z[ok])) * pad, 1e-3)
        tan_y = max(float(np.max(np.abs(rel[ok] @ u) / z[ok])) * pad, 1e-3)
        return float(np.clip(sensor_w / (2 * max(tan_x, tan_y * (self.W / self.H))), *frange))

    def _focus(self, fr, rig):
        """Point of interest: ball + nearby players (weighted)."""
        bp, P = np.asarray(fr["ball_pos"], float), np.asarray(fr["pos"], float)[:10]
        w = np.exp(-np.linalg.norm(P - bp[:2], axis=1) / 6.0)
        cen = (P * w[:, None]).sum(0) / w.sum()
        return np.array([0.6 * bp[0] + 0.4 * cen[0], 0.6 * bp[1] + 0.4 * cen[1], 1.0 + 0.25 * min(bp[2], 4.0)])

    def track(self, frames, cut_frames=(), events=()):
        """Return list[CamFrame] for every frame. A cut (new shot) re-places the rig."""
        dt, out, rig = 1.0 / self.fps, [], None
        spring_t = spring_f = spring_p = receiver = None
        shake_state, cut_frames = np.zeros(3), set(cut_frames)
        passes = {e["frame"]: e["other"] for e in events if e["type"] == "pass"
                  and e.get("other") in range(10) and e.get("attrs", {}).get("intended_outcome", "complete") == "complete"}
        for i, fr in enumerate(frames):
            new_shot = rig is None or i in cut_frames or fr.get("cut", False)
            if new_shot:
                shake_state.fill(0)
                kind = self._director_pick(i) if self.kind == "director" else self.kind
                rig = dict(self._rig(kind), kind=kind)
                if i > 0:
                    self.shot_id += 1
                spring_t = Spring(self._focus(fr, rig) if rig.get("track") else rig["target"], rig.get("pan_omega", 2.0))
                spring_p, spring_f = Spring(rig["pos"], 0.8), None
            in_flight = fr.get("ball_state") == "flight"
            if new_shot or not in_flight:
                receiver = None
            if i in passes:
                receiver = passes[i]
            interest = None
            if rig["kind"] in _BROADCAST_TRACK_KINDS:
                if receiver is not None and in_flight:
                    interest = np.r_[fr["pos"][receiver] + 0.20 * fr["vel"][receiver], 1.4]
                elif fr.get("attack_side") in (-1, 1) and not fr.get("dead", False):
                    rim = self.c.rim_center(fr["attack_side"])
                    to_rim, holder = rim[:2] - fr["ball_pos"][:2], fr.get("ball_holder", -1)
                    driving = holder >= 0 and np.dot(fr["vel"][holder], to_rim) > np.linalg.norm(to_rim)
                    if np.linalg.norm(to_rim) < 7 and (driving or in_flight):
                        interest = rim
            sensor_w = rig.get("sensor_w", self.sensor_w)
            if rig.get("track"):
                target = self._focus(fr, rig)
                spring_t.w = rig.get("pan_omega", 2.0)
                if interest is not None:
                    target = 0.68 * target + 0.32 * interest
                    if receiver is not None and in_flight and "ball_vel" in fr:
                        spring_t.w += float(np.clip((np.linalg.norm(fr["ball_vel"][:2]) - 10.0) * 0.55, 0.0, 4.0))
                if new_shot:
                    spring_t.x = target.copy()
                foc = spring_t(target, dt)
            else:
                foc = rig["target"]
            pos = rig["pos"].copy()
            if rig.get("dolly"):
                want = pos.copy()
                if rig.get("sky"):
                    want[0] = np.clip(foc[0] - np.sign(foc[0] + 1e-6) * 3.0, -self.c.half_length, self.c.half_length)
                    want[1] = foc[1] - 6.0
                else:
                    want[0] = np.clip(foc[0], -self.c.half_length * 0.85, self.c.half_length * 0.85)
                if new_shot:
                    spring_p.x = want.copy()
                pos = spring_p(want, dt)
            roll = 0.0
            if rig.get("shake", 0) > 0:
                shake_state = shake_state * 0.92 + self.rng.normal(0, rig["shake"], 3)
                foc = foc + shake_state * np.linalg.norm(foc - pos)
                roll = float(shake_state[0] * 2.0)
            r, u, f = look_rotation(pos, foc, roll)
            if rig.get("fov_fit"):
                bp, P = np.asarray(fr["ball_pos"], float), np.asarray(fr["pos"], float)[:10]
                near = P[np.argsort(np.linalg.norm(P - bp[:2], axis=1))[:6]]
                pts = np.concatenate([np.c_[near, np.zeros(len(near))], np.c_[near, np.full(len(near), 2.2)],
                                      bp[None], foc[None]])
                if interest is not None:
                    pts = np.vstack((pts, interest))
                fmm = self._fit_f(pos, r, u, f, pts, rig["zoom_pad"], rig["f_range"], sensor_w)
                if rig["kind"] in _BROADCAST_TRACK_KINDS:
                    # Keep broadcast framing tight enough that on-court players stay realistic TV scale (never zooming out to full-stadium ants).
                    f_floor = sensor_w * float(np.linalg.norm(foc - pos)) / 24.0
                    fmm = float(np.clip(max(fmm, f_floor), *rig["f_range"]))
            else:
                L, W = self.c.half_length, self.c.half_width
                xs = [0, (np.sign(rig["target"][0]) or 1) * (L + 1)] if rig.get("fixed_fov") == "half" else [-L - 1, L + 1]
                pts = np.array([[x, y, z] for x in xs for y in (-W - 0.5, W + 0.5) for z in (0, 2.0)])
                fmm = self._fit_f(pos, r, u, f, pts, 1.05, rig["f_range"], sensor_w)
            if spring_f is None:
                spring_f = Spring(np.array([fmm]), 1.2)
            fmm = float(spring_f(np.array([fmm]), dt)[0])
            out.append(CamFrame(pos.copy(), r, u, f, fmm, rig["kind"], self.shot_id, sensor_w))
        return out

    def _director_pick(self, i):
        # Keep `broadcast_opposite` out of live director cuts to obey the 180-degree broadcast axis rule;
        # `broadcast_left` and `broadcast_right` act as NBA "slash" wing cuts on the main broadcast sideline.
        opts = ["broadcast_main"] * 5 + ["broadcast_left", "broadcast_right", "baseline_high", "corner_high", "baseline_low", "courtside_handheld", "skycam", "broadcast_high"]
        return opts[int(self.rng.integers(len(opts)))]


def camera_arrays(cams, width, height):
    """Stack camera frames into arrays used by the label exporter / renderer."""
    R, t = np.zeros((len(cams), 3, 3)), np.zeros((len(cams), 3))
    for i, c in enumerate(cams):
        R[i], t[i] = opencv_extrinsics(c.pos, c.right, c.up, c.fwd)
    return dict(
        K=np.stack([intrinsics(c.f_mm, c.sensor_w, width, height) for c in cams]), R=R, t=t,
        pos=np.stack([c.pos for c in cams]),
        R_blender=np.stack([np.stack([c.right, c.up, -c.fwd], 1) for c in cams]),
        f_mm=np.array([c.f_mm for c in cams]), sensor_w=np.array([c.sensor_w for c in cams]),
        shot_id=np.array([c.shot_id for c in cams]), kind=[c.kind for c in cams],
    )
