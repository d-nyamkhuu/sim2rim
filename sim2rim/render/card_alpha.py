"""Texture-alpha helpers for alpha-cut hair/eyebrow/eyelash cards (pure NumPy, no `bpy`).

Alpha images use Blender's pixel order: row 0 is the bottom of the image (v = 0), so `alpha[int(v * H), int(u * W)]`.
"""
from __future__ import annotations

import numpy as np

ALPHA_CUT = 0.5  # same 50% split a dithered/stochastic alpha averages to

# Barycentric sample pattern per triangle (centroid + 2 rings), fixed so coverage is deterministic.
_BARY = np.array([(1, 1, 1), (4, 1, 1), (1, 4, 1), (1, 1, 4), (2, 2, 1), (2, 1, 2), (1, 2, 2),
                  (7, 1, 1), (1, 7, 1), (1, 1, 7)], np.float64)
_BARY /= _BARY.sum(1, keepdims=True)


def sample_alpha(alpha: np.ndarray, uv) -> np.ndarray:
    """Nearest-texel alpha at UV(s) with REPEAT wrapping (Blender image texture default)."""
    uv = np.asarray(uv, np.float64)
    h, w = alpha.shape[:2]
    u, v = uv[..., 0] - np.floor(uv[..., 0]), uv[..., 1] - np.floor(uv[..., 1])
    return alpha[np.minimum((v * h).astype(np.int64), h - 1), np.minimum((u * w).astype(np.int64), w - 1)]


def face_alpha_coverage(alpha: np.ndarray, counts, loop_uv) -> np.ndarray:
    """Mean texture alpha over each polygon (fan-triangulated, UV-area weighted), in [0, 1]."""
    counts = np.asarray(counts, np.int64)
    loop_uv = np.asarray(loop_uv, np.float64).reshape(-1, 2)
    starts = np.r_[0, np.cumsum(counts)[:-1]].astype(np.int64)
    cov = np.zeros(len(counts))
    if not len(counts):
        return cov
    wsum = np.zeros(len(counts))
    for k in range(1, int(counts.max()) - 1):  # fan triangle (0, k, k + 1) of every polygon with > k + 1 corners
        faces = np.flatnonzero(counts > k + 1)
        a, b, c = loop_uv[starts[faces]], loop_uv[starts[faces] + k], loop_uv[starts[faces] + k + 1]
        area = 0.5 * np.abs((b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0]))
        area = np.maximum(area, 1e-12)
        pts = _BARY[None, :, :1] * a[:, None] + _BARY[None, :, 1:2] * b[:, None] + _BARY[None, :, 2:] * c[:, None]
        cov[faces] += area * sample_alpha(alpha, pts).mean(1)
        wsum[faces] += area
    return np.divide(cov, wsum, out=np.ones_like(cov), where=wsum > 0)


def polygon_uv_at(P: np.ndarray, uv: np.ndarray, point) -> np.ndarray:
    """UV at a point on (or next to) a polygon: barycentric in the fan triangle that contains it best."""
    P, uv, q = np.asarray(P, np.float64), np.asarray(uv, np.float64), np.asarray(point, np.float64)
    best, best_uv = -np.inf, uv[0]
    for k in range(1, len(P) - 1):
        a, b, c = P[0], P[k], P[k + 1]
        v0, v1, v2 = b - a, c - a, q - a
        d00, d01, d11, d20, d21 = v0 @ v0, v0 @ v1, v1 @ v1, v2 @ v0, v2 @ v1
        den = d00 * d11 - d01 * d01
        if abs(den) < 1e-18:
            continue
        wb, wc = (d11 * d20 - d01 * d21) / den, (d00 * d21 - d01 * d20) / den
        wa = 1.0 - wb - wc
        score = min(wa, wb, wc)
        if score > best:
            best, best_uv = score, wa * uv[0] + wb * uv[k] + wc * uv[k + 1]
    return best_uv
