"""Trunk motion around the transverse axis of the hips."""

import numpy as np

from .timeline import J


def hinge(p, front, tilt):
    """Rotate the upper body in place while preserving segment lengths."""
    root = p[:, J["pelvis"]]
    upper = p[:, J["spine"] : J["l_hip"]]
    rel = upper - root[:, None]
    x = np.sum(rel * front[:, None], axis=2)
    z = rel[:, :, 2].copy()
    c, s = np.cos(tilt[:, None]), np.sin(tilt[:, None])
    upper += ((c - 1) * x + s * z)[:, :, None] * front[:, None]
    upper[:, :, 2] += (c - 1) * z - s * x
