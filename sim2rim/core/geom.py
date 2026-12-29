"""Shared 3D math, rotation, color, and physical constants."""
from __future__ import annotations

import math
import numpy as np

G = 9.81


def unit(v, axis: int = -1, eps: float = 1e-9) -> np.ndarray:
    """Normalize vector(s) along `axis` with fast paths for 1D vectors."""
    if isinstance(v, np.ndarray) and v.ndim == 1:
        if v.shape[0] == 3:
            n = math.sqrt(float(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]))
            return v * (1.0 / (n if n > eps else eps))
        n = np.linalg.norm(v)
        return v / n if n > eps else v * 0.0
    arr = np.asarray(v, dtype=float)
    n = np.linalg.norm(arr, axis=axis, keepdims=True)
    return arr / np.maximum(n, eps)


def normalized(v) -> np.ndarray:
    """Normalize rows of any array-like. `unit` rounds single vectors differently, so the rig keeps this form."""
    v = np.asarray(v, dtype=float)
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


def ang(v) -> float:
    """2D heading angle in radians (0 = +x, pi/2 = +y)."""
    return math.atan2(float(v[1]), float(v[0]))


def wrap_angle(a: float) -> float:
    """Wrap angle in radians to [-pi, pi]."""
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def perp2(v) -> np.ndarray:
    """2D 90-degree counter-clockwise perpendicular vector (-y, x)."""
    return np.array([-float(v[1]), float(v[0])], dtype=float)


def rot_z(yaw: float) -> np.ndarray:
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def rot_axis(axis, angle: float) -> np.ndarray:
    """Rodrigues rotation matrix for `angle` (rad) about `axis`."""
    from scipy.spatial.transform import Rotation

    return Rotation.from_rotvec(unit(np.asarray(axis, dtype=float)) * float(angle)).as_matrix()


def orthonormal_frame(z_axis, x_hint) -> np.ndarray:
    """Build right-handed [..., 3, 3] rotation matrices with columns (X, Y, Z)."""
    z = unit(np.asarray(z_axis, dtype=float))
    x = np.asarray(x_hint, dtype=float)
    x = x - (x * z).sum(-1, keepdims=True) * z
    bad = np.linalg.norm(x, axis=-1) < 1e-6
    if np.any(bad):
        alt = np.zeros_like(z)
        alt[..., 0] = 1.0
        alt = np.where(np.abs(z[..., :1]) > 0.9, np.array([0.0, 1.0, 0.0]), alt)
        x = np.where(bad[..., None], alt - (alt * z).sum(-1, keepdims=True) * z, x)
    x = unit(x)
    y = np.cross(z, x)
    return np.stack([x, y, z], axis=-1)


def rot_to_quat(R: np.ndarray) -> np.ndarray:
    """Rotation matrices [T, 3, 3] -> sign-continuous quaternions [T, 4] (w, x, y, z)."""
    from scipy.spatial.transform import Rotation

    R = np.asarray(R, dtype=float)
    single = R.ndim == 2
    q = Rotation.from_matrix(R[None] if single else R).as_quat(scalar_first=True)
    if not single and len(q) > 1:
        flips = np.cumsum(np.r_[0, (np.sum(q[1:] * q[:-1], axis=1) < 0).astype(int)]) % 2
        q = np.where(flips[:, None], -q, q)
    return q[0] if single else q


def quat_mul(a, b) -> np.ndarray:
    """Multiply quaternions (w, x, y, z)."""
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ], dtype=float)


def srgb_to_linear(c) -> tuple[float, ...]:
    """Convert sRGB color tuple/array in [0, 1] to linear RGB tuple."""
    arr = np.asarray(c, dtype=float)
    return tuple(np.where(arr <= 0.04045, arr / 12.92, ((arr + 0.055) / 1.055) ** 2.4).round(5).tolist())


def kelvin_rgb(k: float) -> tuple[float, ...]:
    """Approximate normalized linear RGB blackbody color for temperature `k` (Kelvin)."""
    t = k / 100.0
    r = 255.0 if t <= 66 else 329.7 * (t - 60.0) ** -0.1332
    g = 99.47 * math.log(t) - 161.12 if t <= 66 else 288.12 * (t - 60.0) ** -0.0755
    b = 255.0 if t >= 66 else (0.0 if t <= 19 else 138.52 * math.log(t - 10.0) - 305.04)
    lin = np.asarray(srgb_to_linear(np.clip(np.array([r, g, b]) / 255.0, 0.0, 1.0)), dtype=float)
    return tuple((lin / max(float(lin.max()), 1e-6)).round(4).tolist())
