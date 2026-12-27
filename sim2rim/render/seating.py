"""Court-relative spectator layout shared by all cameras of a production scene."""
from __future__ import annotations

import math

import numpy as np

# A scaled seated spectator can extend 0.70 m forward of the hip. Keep
# the shoes on the tread and clear of the preceding row's chair backs.
ARENA_ROW_DEPTH = 1.04
SEAT_FROM_REAR = 0.32


def stand_frame(nm: str, L: float, W: float):
    """Origin on court edge, u along the stand, v away from the court."""
    o, u, v = {
        "far": ((0, W, 0), (1, 0, 0), (0, 1, 0)),
        "near": ((0, -W, 0), (-1, 0, 0), (0, -1, 0)),
        "left": ((-L, 0, 0), (0, 1, 0), (-1, 0, 0)),
        "right": ((L, 0, 0), (0, -1, 0), (1, 0, 0)),
    }[nm]
    return np.array(o, float), np.array(u, float), np.array(v, float)


class Sightlines:
    """Union of camera-to-court sightlines in stand coordinates."""

    def __init__(self, nm, L, W, cameras):
        self.o, self.u, self.v = stand_frame(nm, L, W)
        self.extent = L if nm in ("far", "near") else W
        rel = np.unique(np.asarray(cameras, float).reshape(-1, 3), axis=0) - self.o
        self.cameras = np.column_stack([rel @ self.u, rel @ self.v, rel[:, 2]])

    def holes(self, front, z_top, *, margin=0.15):
        """Reserve a corridor from each lens to the playing surface.

        At the front edge the lowest court ray is the one to the near boundary.
        Between that edge and the lens, all rays lie inside the lateral span of
        that projected boundary and the camera. Include a buffer at the lens.
        """
        s, d, h = self.cameras.T
        active = (d + 0.20 >= front) & (d > 0)
        s, d, h = s[active], d[active], h[active]
        f = np.minimum(front / d, 1)
        blocked = f * h <= z_top + 0.08
        half = (self.extent + 0.15) * (1 - f)
        a = np.minimum(s, s * f - half) - margin
        b = np.maximum(s, s * f + half) + margin
        return sorted(zip(a[blocked], b[blocked]))

    def spans(self, half, front, z_top, *, gates=()):
        """Continuous buildable lengths across a riser or a fascia."""
        start = -half
        for a, b in sorted([*self.holes(front, z_top), *gates]):
            if min(a, half) > start + 0.05:
                yield start, min(a, half)
            start = max(start, b)
            if start >= half:
                return
        if half > start + 0.05:
            yield start, half

    def clear(self, s, front, z_top, *, margin=0.40):
        s = np.asarray(s)
        keep = np.ones(len(s), bool)
        for a, b in self.holes(front, z_top, margin=margin):
            keep &= (s < a) | (s > b)
        return keep

    def P(self, s, d, z):
        s, d, z = np.broadcast_arrays(s, d, z)
        return self.o + s[..., None] * self.u + d[..., None] * self.v + z[..., None] * [0.0, 0.0, 1.0]


def lower_bowl_profile(cameras, width, depth):
    """Keep the rake below low sideline cameras, with a shared profile at the corners."""
    setback = abs(cameras[:, 1]) - width
    above_floor = setback > 4.2
    slope = np.min(cameras[above_floor, 2] / setback[above_floor], initial=0.38)
    # Very low handheld/phone views still need a local opening.
    slope = max(0.30, slope)
    rise = min(0.38, slope * depth)
    z0 = min(0.46, 1.6 * slope - 0.14)
    # The first head is 32 cm from the back of its tread. Allow for the
    # forward silhouette (38 cm) and 8 cm of sightline clearance.
    apron = max(0.98, (z0 + 1.59) / slope - (4.2 + depth - SEAT_FROM_REAR - 0.38))
    return z0, apron, rise


class Tier:
    """Rows widen outwards so adjacent stands meet at stepped corners."""

    def __init__(self, nm, sight, half, d0, z0, rows, depth, riser, *, seats=True, apron=0.0, aisle_every=8.4):
        self.nm, self.sight, self.half = nm, sight, half
        self.d0, self.z0, self.apron = d0 + apron, z0, apron
        self.rows, self.depth, self.riser, self.seats = rows, depth, riser, seats
        self.yaw = math.atan2(-sight.v[1], -sight.v[0])
        self.pitch = 0.60
        extent = self.half_span(rows - 1)
        self.aisles = np.arange(-math.floor(extent / aisle_every), math.floor(extent / aisle_every) + 1) * aisle_every
        s = (np.arange(-math.ceil(extent / self.pitch), math.ceil(extent / self.pitch)) + 0.5) * self.pitch
        self.s = s[np.min(abs(s[:, None] - self.aisles), axis=1) >= 0.89]

    def half_span(self, i):
        if not self.seats:
            return self.half
        # Sidelines cover the square at each corner, baselines run between them.
        side = self.nm in ("far", "near")
        if not side and i == 0:
            return self.half
        return self.half + self.apron + (i + int(side)) * self.depth

    def top(self):
        return self.d0 + self.rows * self.depth, self.z0 + self.rows * self.riser

    def positions(self, *, head=1.50):
        """Foot plane below the pelvis, oriented toward the court.

        The next wooden tread doubles as the seat in a retractable bleacher.
        Leave a seat's width at the corner so neighbouring sections never share it.
        """
        rows = []
        for i in range(self.rows - int(not self.seats)):
            s = self.s[abs(self.s) <= self.half_span(i) - 0.40]
            d = self.d0 + (i + 1) * self.depth + (-SEAT_FROM_REAR if self.seats else 0.12)
            z = self.z0 + i * self.riser
            # The cut through the tread can be wider than the one at the
            # seat. Require the pedestal (or the next wooden bench) to remain.
            front = self.d0 + i * self.depth - (0 if i else self.apron)
            supported = self.sight.clear(s, front, z, margin=0.45)
            if not self.seats:
                supported &= self.sight.clear(s, d - 0.12, z + self.riser, margin=0.45)
            s = s[supported & self.sight.clear(s, d - 0.38, z + head)]
            rows.append((s, np.full(len(s), i), self.sight.P(s, d, z)))
        if not rows:
            return np.empty((0, 3)), np.empty(0), np.empty(0, int), np.empty(0)
        s, i, pos = (np.concatenate(values) for values in zip(*rows))
        return pos, np.full(len(s), self.yaw), i, s


def occupancy(s, rows, fill: float, rng):
    """Sample a fixed attendance with local groups and a preference for lower rows."""
    if not len(s):
        return np.zeros(0, bool)
    phase, offset = rng.uniform(0, 2 * math.pi, 2)
    group = np.sin(1.7 * s + phase + rows) + np.cos(0.76 * s - offset - rows * 0.6)
    rank = rng.random(len(s)) + 0.095 * group + 0.24 * rows / max(1, rows.max())
    count = round(np.clip(fill, 0, 1) * len(s))
    occupied = np.zeros(len(s), bool)
    occupied[np.argsort(rank)[:count]] = True
    return occupied


def choose_spectator(seated, standing, kind, stand_frac, recent, rng):
    """Avoid nearby duplicates while keeping one selection draw per occupied seat."""
    pool = standing if standing and (kind in ("stand", "coach") or rng.random() < stand_frac) else seated
    if recent and len(pool) > 1:
        # The same face is easy to spot even with one empty seat between
        # fans. Sparse custom libraries can still alternate two variants.
        previous = recent[-1]
        # With fewer than five choices, use the longest gap possible.
        history = list(recent)[1 - len(pool):]
        candidates = [mesh for mesh in pool if mesh not in history]
        pool = [mesh for mesh in candidates if mesh["crowd_pose"] != previous["crowd_pose"]] or candidates
    mesh = pool[int(rng.integers(len(pool)))]
    recent.append(mesh)
    return mesh
