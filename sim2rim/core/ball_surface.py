"""UV-space basketball panel layout and shared equirectangular sphere grid."""
from __future__ import annotations

import numpy as np


def sphere_grid(width: int, height: int, *, bottom_up: bool = True) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Unit-sphere (x, y, z) coordinates on a (height, width) equirectangular grid."""
    lon = ((np.arange(width) + 0.5) / width * 2.0 - 1.0) * np.pi
    if bottom_up:
        lat = (((np.arange(height) + 0.5) / height - 0.5) * np.pi)[:, None]
    else:
        lat = (0.5 * np.pi - (np.arange(height) + 0.5) / height * np.pi)[:, None]
    clat = np.cos(lat)
    return clat * np.cos(lon), clat * np.sin(lon), np.broadcast_to(np.sin(lat), (height, width))


def panels(x, y, z):
    """Eight continuous gores between two poles; paired channels bow out at the equator."""
    angle = 0.46 + 0.60 * x ** 2
    curved = np.abs(z) * np.cos(angle) - np.abs(y) * np.sin(angle)
    distance = np.minimum(np.minimum(np.abs(y), np.abs(z)), np.abs(curved))
    quadrant = np.floor(np.mod(np.arctan2(z, y), 2.0 * np.pi) / (0.5 * np.pi)).astype(int) % 4
    sector = quadrant * 2 + ((curved > 0) ^ (quadrant % 2 == 1))
    return sector, distance


def panel_height(width: int, height: int, seam_width: float) -> np.ndarray:
    """Blender UV-space channel height map (bottom-up rows)."""
    x, y, z = sphere_grid(width, height, bottom_up=True)
    d = panels(x, y, z)[1]
    ramp = np.clip((d / seam_width - 0.34) / 1.03, 0.0, 1.0)
    return (ramp * ramp * (3.0 - 2.0 * ramp)).astype(np.float32)
