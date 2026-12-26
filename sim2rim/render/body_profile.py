"""Clearance profiles fitted to the skinned player rig."""
import numpy as np

from sim2rim.core.skeleton import J

HEAD_R = 0.054
THIGH_PROFILE = np.array([(0.0, 0.044), (0.25, 0.050), (0.45, 0.045), (0.65, 0.036), (0.9, 0.029), (1.0, 0.026)])

# Torso of the rendered (MPFB) bodies around the pelvis->neck line, in units of body height, fitted to posed meshes of
# 13 players (98th percentile of trunk-weighted vertices): (fraction of pelvis->neck, half width, front, back). The
# trunk sits forward of the joint line (front ~0.08 H, back ~0.04-0.05 H).
TORSO_PROFILE = np.array([(0.00, 0.070, 0.074, 0.040), (0.27, 0.084, 0.075, 0.036), (0.47, 0.087, 0.078, 0.047),
                          (0.67, 0.077, 0.082, 0.052), (0.90, 0.066, 0.074, 0.048), (1.00, 0.050, 0.060, 0.040)])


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


def fit_build(data, build):
    """Fit the rest mesh and its bind skeleton before constructing clothing.

    Scale the torso sideways about the midline. Taper through the calves and
    neck so fitted shoes and facial attachments retain their original fit.
    Translate the outstretched hands without widening individual fingers.
    """
    if not np.isfinite(build) or build <= 0:
        raise ValueError("build must be finite and positive")
    if build == 1:
        return data
    fitted = type(data)(data)
    height = float(data["height"])
    for key in ("verts", "bone_heads", "bone_tails"):
        positions = fitted[key] = data[key].copy()
        x = positions[:, 0]
        z = positions[:, 2] / height
        taper = np.interp(z, (0.12, 0.45, 0.82, 0.89), (0, 1, 1, 0))
        x += (build - 1) * taper * np.clip(x, -0.12 * height, 0.12 * height)
    return fitted
