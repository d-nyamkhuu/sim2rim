"""Analytic geometry for the common preview body, in metres with Z up.

These are design proportions, not a calibration for a particular skin. The
ankle is above the sole. The hand landmark represents a palm contact surface.
"""
from dataclasses import dataclass

import numpy as np

UP = np.array([0., 0., 1.])


def norm(v):
    return np.linalg.norm(v, axis=-1)


def unit(v, fallback=UP):
    """Normalize along the last axis, including degenerate pole vectors."""
    length = norm(v)[..., None]
    return np.where(length > 1e-9, v / np.maximum(length, 1e-9), fallback)


def smooth(u):
    u = np.clip(u, 0, 1)
    return u*u*(3 - 2*u)


def xyz(xy):
    return np.column_stack((xy, np.zeros(len(xy))))


def axes(forward):
    length = norm(forward)
    if np.any(length <= 1e-9):
        raise ValueError("Every facing direction must be nonzero")
    forward = xyz(forward/length[:, None])
    return forward, np.cross(UP, forward)


def limb(start, target, pole, a, b, limits):
    """Fit two rigid segments, with flexion measured from straight in degrees.

    Project the target to the permitted annulus first. Intersecting the two
    length spheres then gives a circle. The pole selects a point on it.
    """
    low, high = np.sqrt(a*a + b*b + 2*a*b*np.cos(np.deg2rad(limits[::-1])))
    delta = target - start
    radius = norm(delta)
    d = np.clip(radius, low, high)
    axis = unit(delta, -UP)
    radial = pole - axis * (pole * axis).sum(axis=-1, keepdims=True)
    ambiguous = norm(radial) < 1e-9
    if np.any(ambiguous):
        direction = axis[ambiguous]
        basis = np.eye(3)[np.argmin(abs(direction), axis=-1)]
        radial[ambiguous] = np.cross(direction, basis)
    along = ((a*a - b*b) / d + d) / 2
    perpendicular = np.sqrt(np.maximum(a*a - along**2, 0))
    middle = start + axis*along[:, None] + unit(radial)*perpendicular[:, None]
    return middle, start + axis*d[:, None], abs(radius-d)


@dataclass(frozen=True)
class Rig:
    height: float

    def __post_init__(self):
        if not np.isfinite(self.height) or self.height <= 0:
            raise ValueError("Height must be positive")

    @property
    def leg(self):
        return .245*self.height, .245*self.height

    @property
    def arm(self):
        return .177*self.height, .146*self.height, .047*self.height

    @property
    def hip(self):
        return .533*self.height

    @property
    def shoe(self):
        # Distances behind and ahead of ankle projection, and sole thickness
        # plus distance from the insole to the ankle joint.
        return .041*self.height, .109*self.height, .043*self.height

    def foot(self, center, forward, roll):
        """A positive pitch pivots about the toe. Negative pivots at heel."""
        back, front, rise = self.shoe
        axis = np.where(roll >= 0, front, -back)[:, None]
        cosine, sine = np.cos(roll)[:, None], np.sin(roll)[:, None]
        tangent = cosine*forward - sine*UP
        normal = sine*forward + cosine*UP
        base = center + (forward - tangent)*axis
        return base + rise*normal, base - back*tangent, base + front*tangent
