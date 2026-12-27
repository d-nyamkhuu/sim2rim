"""Geometric measurements of posed actors, shared with replay and contact projection."""

import numpy as np

from ..core.skeleton import J

# Torso of the rendered (MPFB) bodies around the pelvis->neck line, in units of body height, fitted to posed meshes of
# 13 players (98th percentile of trunk-weighted vertices): (fraction of pelvis->neck, half width, front, back). The
# trunk sits forward of the joint line (front ~0.08 H, back ~0.04-0.05 H).
TORSO_PROFILE = np.array(
    [
        (0.00, 0.070, 0.074, 0.040),
        (0.27, 0.084, 0.075, 0.036),
        (0.47, 0.087, 0.078, 0.047),
        (0.67, 0.077, 0.082, 0.052),
        (0.90, 0.066, 0.074, 0.048),
        (1.00, 0.050, 0.060, 0.040),
    ]
)
UPPER_ARM_R, FOREARM_R = 0.024, 0.019  # limb radii, x body height
_ARM_SAMPLES = (
    (0.55, UPPER_ARM_R),
    (0.8, UPPER_ARM_R),
    (1.0, 0.021),
    (1.25, FOREARM_R),
    (1.5, FOREARM_R),
    (1.75, FOREARM_R),
)  # 0-1 shoulder->elbow, 1-2 elbow->wrist


def _torso_ellipse(joints, points, radius, height):
    """Points in the torso frame: (a = fraction along pelvis->neck, x, y, half width, half depth, centre y, frame)."""
    pel, neck = joints[..., J["pelvis"], :], joints[..., J["neck"], :]
    up = neck - pel
    L = np.linalg.norm(up, axis=-1, keepdims=True)
    up = up / np.maximum(L, 1e-9)
    lr = joints[..., J["l_shoulder"], :] - joints[..., J["r_shoulder"], :]
    lr = lr - up * np.sum(lr * up, -1, keepdims=True)
    lr = lr / np.maximum(np.linalg.norm(lr, axis=-1, keepdims=True), 1e-9)
    fw = np.cross(lr, up)
    d = points - pel[..., None, :]
    a = np.sum(d * up[..., None, :], -1) / L
    x, y = np.sum(d * lr[..., None, :], -1), np.sum(d * fw[..., None, :], -1)
    Hh = np.asarray(height, float)[..., None] if np.ndim(height) else float(height)
    prof = [np.interp(a, TORSO_PROFILE[:, 0], TORSO_PROFILE[:, k]) * Hh for k in (1, 2, 3)]
    rad = np.asarray(radius, float) * Hh
    hw, hd = prof[0] + rad, 0.5 * (prof[1] + prof[2]) + rad
    yc = 0.5 * (prof[1] - prof[2])
    return a, x, y, hw, hd, yc, (lr, fw)


def torso_depth(joints, points, radius, height):
    """How far (m) each point's limb surface (radius x height) reaches into the owner's torso; 0 outside.
    joints [..., 29, 3], points [..., K, 3], radius [K] or scalar, height scalar or [...]."""
    a, x, y, hw, hd, yc, _ = _torso_ellipse(joints, points, radius, height)
    r = np.sqrt((x / hw) ** 2 + ((y - yc) / hd) ** 2)
    inside = (a > -0.05) & (a < 1.0) & (r < 1.0)
    return np.where(inside, (1.0 - r) * np.minimum(hw, hd), 0.0)


def _arm_points(sh, el, wr):
    return np.stack(
        [sh + (el - sh) * t if t <= 1 else el + (wr - el) * (t - 1) for t, _ in _ARM_SAMPLES], -2
    )


def encounter_parts():
    """Collision spheres along each segment, in units of actor height."""
    parts = [("pelvis", "neck", (0.078, 0.076, 0.076, 0.077, 0.060)), ("head", "head", (0.065,))]
    for s in ("l_", "r_"):
        parts.extend(
            [
                (s + "shoulder", s + "elbow", (0.034, 0.032, 0.03, 0.027)),
                (s + "elbow", s + "hand", (0.026, 0.026, 0.023, 0.023, 0.028)),
                (s + "hip", s + "knee", (0.05, 0.048, 0.044, 0.036)),
                (s + "knee", s + "ankle", (0.035, 0.033, 0.029, 0.025)),
                (s + "heel", s + "toe", (0.032, 0.035, 0.035, 0.028)),
            ]
        )
    return parts


def _encounter_shape(p):
    """Sample the torso, head and limbs of the keyed skeleton."""
    points, radii = [], []
    for a, b, r in encounter_parts():
        start, end = p[:, J[a]], p[:, J[b]]
        u = np.linspace(0.0, 1.0, len(r))[None, :, None]
        points.append(start[:, None] + u * (end - start)[:, None])
        radii.extend(r)
    return np.concatenate(points, axis=1), np.asarray(radii)


# Head and leg radii, x body height, from the rendered (MPFB) meshes: median distance of each bone's vertices from
# the sim's joint line, by position along it (fitted with export_bodies.py on two full clips). The thigh is thick
# near the hip (hanging hands sank into it).
HEAD_R = 0.054
THIGH_PROFILE = np.array(
    [(0.0, 0.044), (0.25, 0.050), (0.45, 0.045), (0.65, 0.036), (0.9, 0.029), (1.0, 0.026)]
)
CALF_PROFILE = np.array(
    [(0.0, 0.029), (0.3, 0.030), (0.55, 0.024), (0.75, 0.019), (0.9, 0.016), (1.0, 0.016)]
)
THIGH_R, CALF_R = 0.040, 0.024  # leg sample radii (the profiles' means)
_LEG_SAMPLES = (
    (0.3, THIGH_R),
    (0.55, THIGH_R),
    (0.8, THIGH_R),
    (1.0, 0.026),
    (1.25, CALF_R),
    (1.5, CALF_R),
    (1.75, CALF_R),
)  # 0-1 hip->knee, 1-2 knee->ankle


def _leg_points(hip, knee, ankle):
    return np.stack(
        [hip + (knee - hip) * t if t <= 1 else knee + (ankle - knee) * (t - 1) for t, _ in _LEG_SAMPLES],
        -2,
    )


def _capsule_depth(pts, rad, a, b, r, push=False):
    """pts [T, K, 3] with radii rad [K] (m) vs the segment a-b [T, 3] of radius r (m, or a (t, r x H) profile with
    r = (profile, H)) -> depth [T, K] (and the push out, radially from the segment, if push)."""
    ab = b - a
    t = np.clip(
        np.sum((pts - a[:, None]) * ab[:, None], -1) / np.maximum(np.sum(ab * ab, -1), 1e-9)[:, None],
        0,
        1,
    )
    if isinstance(r, tuple):
        prof, H = r
        r = np.interp(t, prof[:, 0], prof[:, 1]) * np.asarray(H)[..., None]
    u = pts - (a[:, None] + ab[:, None] * t[..., None])
    dist = np.linalg.norm(u, axis=-1)
    d = (rad + r) - dist
    if not push:
        return d
    return d, u / np.maximum(dist, 1e-9)[..., None] * np.maximum(d, 0)[..., None]


WRIST_MAX_BEND = np.radians(
    85.0
)  # hand vs forearm: wrist flexion / extension range (extension holding a ball overhead ~85)


def _volumes(joints, heights):
    xyz, radii = _encounter_shape(joints.reshape(-1, *joints.shape[-2:]))
    x = xyz.reshape(*joints.shape[:2], -1, 3)
    return x, np.asarray(heights)[:, None] * radii


def _encounters(joints, heights):
    """Deepest opposing sphere pair per actor pair per tick."""
    yield from _pairs(*_volumes(joints, heights))


def _pairs(x, r):
    """Cull separated axis-aligned bounds before comparing individual spheres."""
    lo = (x - r[None, :, :, None]).min(2)
    hi = (x + r[None, :, :, None]).max(2)
    test = (hi[:, :, None] >= lo[:, None]).all(-1)
    ticks, first, second = np.where(np.triu(test & test.swapaxes(1, 2), k=1))
    for i in range(0, len(ticks), 128):
        t, p, q = (v[i : i + 128] for v in (ticks, first, second))
        diff = x[t, p, :, None] - x[t, q, None, :]
        depth = r[p, :, None] + r[q, None, :] - np.linalg.norm(diff, axis=-1)
        idx = depth.reshape(len(t), -1).argmax(-1)
        a, b = np.unravel_index(idx, depth.shape[1:])
        for k, d in enumerate(depth[np.arange(len(t)), a, b]):
            if d > 0:
                yield t[k], p[k], q[k], a[k], b[k], diff[k, a[k], b[k]], d
