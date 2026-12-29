"""A small procedural skin for inspecting basketball poses.

Each row of a limb is a ring of vertices. Between anatomical landmarks, the
ring's center and cross section blend the adjacent bone frames. Skin, kit and
shoes share the same vertices at seams. Topology is constant across poses.
"""

from functools import lru_cache

import numpy as np

from ..engine.physics import RADIUS
from ..engine.timeline import J

UP = np.array((0.0, 0.0, 1.0))
FORWARD = np.array((1.0, 0.0, 0.0))


def unit(vector, fallback=UP):
    length = np.linalg.norm(vector)
    return vector / length if length > 1e-7 else fallback


def cross(a, b):
    return np.array(
        (
            a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0],
        )
    )


def axes(axis, hint):
    """Return two transverse unit vectors, right handed about axis."""
    y = cross(axis, hint)
    if y @ y < 1.0e-8:
        y = cross(axis, UP if abs(axis[2]) < 0.9 else FORWARD)
    y = unit(y)
    return cross(y, axis), y


@lru_cache(None)
def circle(n):
    theta = 2 * np.pi * np.arange(n)[:, None] / n
    return np.cos(theta), np.sin(theta)


class Surface:
    def __init__(self, build):
        self.build = build
        self.rows, self.faces, self.materials = [], [], []
        self.count = 0

    def loft(self, rings, n=16):
        """Rings hold center, two scaled radial vectors and incoming fabric."""
        x, y = circle(n)
        first = self.count
        for i, (p, a, b, mat) in enumerate(rings):
            self.rows.append(p + x * a + y * b)
            if self.build and i:
                start = self.count - n
                for k in range(n):
                    j, k1 = start + k, start + (k + 1) % n
                    self.faces.append((j, k1, k1 + n, j + n))
                    self.materials.append(mat[k] if isinstance(mat, list) else mat)
            self.count += n
        if self.build:
            self.faces.extend(
                [
                    tuple(reversed(range(first, first + n))),
                    tuple(range(self.count - n, self.count)),
                ]
            )
            self.materials.extend((rings[0][-1], rings[-1][-1]))

    def oval(self, p, a, b, c, mat, n=10):
        self.loft(
            [
                (p + z * c, a * r, b * r, mat)
                for z, r in [
                    (-0.98, 0.20),
                    (-0.71, 0.71),
                    (0, 1),
                    (0.71, 0.71),
                    (0.98, 0.2),
                ]
            ],
            n,
        )

    def vertices(self):
        return np.concatenate(self.rows).astype("f")


def skin(joints, actor, build=True, *, ball=None, ball_radius=RADIUS):
    m = Surface(build)

    def j(name):
        return joints[J[name]]

    size = actor["height"] / 1.94
    pelvis, spine, chest, neck = map(j, ("pelvis", "spine", "chest", "neck"))
    shoulders = j("l_shoulder") - j("r_shoulder")
    hips = j("l_hip") - j("r_hip")
    up = unit(neck - pelvis)
    left, back = axes(up, shoulders)
    front = -back
    # Waistband, baggy torso, broad shoulders and ribbed neck opening.
    rows = []
    for center, twist, width, depth, color in [
        (pelvis - 0.103 * size * up, 0, 0.205, 0.127, "kit"),
        (pelvis - 0.03 * size * up, 0, 0.218, 0.14, "kit"),
        (pelvis + 0.04 * size * up, 0, 0.182, 0.122, "kit"),
        (pelvis + 0.052 * size * up, 0, 0.182, 0.122, "stripe"),
        (pelvis + 0.067 * size * up, 0, 0.181, 0.121, "ink"),
        (pelvis + 0.071 * size * up, 0, 0.195, 0.132, "kit"),
        (0.4 * pelvis + 0.6 * spine, 0.35, 0.188, 0.125, "kit"),
        (spine, 0.6, 0.181, 0.122, "kit"),
        (0.45 * spine + 0.55 * chest, 0.8, 0.207, 0.134, "kit"),
        (chest, 1, 0.227, 0.143, "kit"),
        ((j("l_shoulder") + j("r_shoulder")) * 0.5, 1, 0.230, 0.119, "kit"),
        (neck - 0.018 * size * up, 1, 0.147, 0.093, "kit"),
        (neck - 0.012 * size * up, 1, 0.104, 0.085, "kit"),
        (neck - 0.006 * size * up, 1, 0.088, 0.080, "stripe"),
    ]:
        lateral, posterior = axes(up, (1 - twist) * hips + twist * shoulders)
        rows.append(
            (center, -posterior * (depth * size), lateral * (width * size), color)
        )
    m.loft(rows, 24)
    # The face follows the recorded nose and ears independently of the chest.
    head = j("head")
    z = unit(j("head_top") - head, up)
    f, lateral = axes(z, unit(j("nose") - head, front))
    X, Y, Z = f * size, lateral * size, z * size
    m.loft(
        [
            (p, a * size * front, a * size * left, "skin")
            for p, a in (
                (neck - 0.06 * up, 0.082),
                (neck + 0.04 * up, 0.065),
                (head, 0.070),
            )
        ]
    )
    m.loft(
        [
            (head + Z * h + X * dx, X * a, Y * b, c)
            for h, dx, a, b, c in [
                (-0.12, 0.044, 0.037, 0.04, "skin"),
                (-0.108, 0.024, 0.067, 0.059, "skin"),
                (-0.067, 0.011, 0.09, 0.08, "skin"),
                (-0.017, 0.003, 0.098, 0.088, "skin"),
                (0.045, 0, 0.099, 0.089, "skin"),
                (0.065, -0.003, 0.099, 0.09, "hair"),
                (0.074, -0.003, 0.105, 0.094, "hair"),
                (0.107, -0.004, 0.093, 0.082, "hair"),
                (0.134, 0, 0.065, 0.059, "hair"),
                (0.145, 0.002, 0.029, 0.028, "hair"),
            ]
        ],
        20,
    )
    m.landmarks = joints.copy()
    m.landmarks[J["head_top"]] = head + 0.145 * Z + 0.002 * X
    m.landmarks[J["nose"]] = head - 0.018 * Z + 0.100 * X
    m.oval(m.landmarks[J["nose"]], 0.015 * X, 0.014 * Y, 0.024 * Z, "skin")
    m.oval(head - 0.062 * Z + 0.101 * X, 0.003 * X, 0.023 * Y, 0.004 * Z, "lip")
    m.oval(head - 0.034 * X + 0.029 * Z, 0.076 * X, 0.091 * Y, 0.092 * Z, "hair", 16)
    for label, s in (("r", -1), ("l", 1)):
        ear = J[label + "_ear"]
        eye = J[label + "_eye"]
        m.landmarks[ear] = head + s * 0.086 * Y - 0.012 * Z
        m.landmarks[eye] = head + s * 0.036 * Y + 0.014 * Z + 0.093 * X
        m.oval(m.landmarks[ear], 0.018 * X, 0.013 * Y, 0.029 * Z, "skin")
        m.oval(
            m.landmarks[eye],
            0.005 * X,
            0.011 * Y,
            0.006 * Z,
            "hair",
        )
        m.oval(
            head + s * 0.036 * Y + 0.029 * Z + 0.092 * X,
            0.005 * X,
            0.019 * Y,
            0.004 * Z,
            "hair",
        )
    # Two-digit block numbers bend with the chest on the front and back.
    digits = (
        "abcdef",
        "bc",
        "abged",
        "abgcd",
        "fgbc",
        "afgcd",
        "afgecd",
        "abc",
        "abcdefg",
        "abfgcd",
    )
    jersey = actor.get("number", (12 + actor["id"] * 19) % 100)
    number = f"{int(jersey) % 100:02}" if actor.get("team") != -1 else ""
    for side in (-1, 1):
        for i, digit in enumerate(number):
            for segment in digits[int(digit)]:
                a, b = {
                    "a": (0, 1),
                    "g": (0, 0),
                    "d": (0, -1),
                    "b": (1, 0.5),
                    "c": (1, -0.5),
                    "e": (-1, -0.5),
                    "f": (-1, 0.5),
                }[segment]
                dx = (0.044 * (2 * i - 1) + a * 0.030) * side
                origin = (
                    chest
                    + (
                        left * dx
                        + up * (b * 0.061 - 0.046)
                        + front * (0.145 - 1.45 * dx * dx) * side
                    )
                    * size
                )
                tangent = (left - 2.9 * dx * side * front) * size
                hx, hy = (0.033, 0.008) if not a else (0.008, 0.029)
                m.loft(
                    [
                        (
                            origin + up * h * size,
                            front * 0.005 * size,
                            tangent * hx,
                            "number",
                        )
                        for h in (-hy, hy)
                    ],
                    4,
                )

    for label, sign in [("l", 1), ("r", -1)]:

        def point(key):
            return j(label + "_" + key)

        for leg, names in [
            (True, ("hip", "knee", "ankle")),
            (False, ("shoulder", "elbow", "wrist")),
        ]:
            a, b, c = map(point, names)
            ab, bc = unit(b - a), unit(c - b)
            # Transport the radial frame around the flexion axis. Adjacent
            # rings share a bisector at the knee/elbow, avoiding a rigid gap.
            u, v = axes(ab, front if leg else sign * left)
            w = unit(ab + bc, ab)

            def transport(direction):
                t = (u @ direction) / max(1.0e-6, 1 + ab @ direction)
                x = unit(u - t * (ab + direction), u)
                return x, cross(direction, x)

            end = transport(bc)
            mid = transport(w)
            rings = []
            for t, r, hue in (
                [
                    (-0.05, 0.097, "kit"),
                    (0.08, 0.126, "kit"),
                    (0.31, 0.131, "kit"),
                    (0.48, 0.122, "kit"),
                    (0.52, 0.122, "stripe"),
                    (0.54, 0.121, "ink"),
                    (0.57, 0.120, "kit"),
                    (0.571, 0.094, "kit"),
                    (0.74, 0.084, "skin"),
                    (0.91, 0.068, "skin"),
                    (1, 0.066, "skin"),
                    (1.11, 0.062, "skin"),
                    (1.28, 0.077, "skin"),
                    (1.42, 0.073, "skin"),
                    (1.62, 0.053, "skin"),
                    (1.63, 0.056, "sock"),
                    (1.67, 0.057, "sock"),
                    (1.69, 0.056, "kit"),
                    (1.72, 0.055, "sock"),
                    (1.74, 0.054, "kit"),
                    (1.87, 0.046, "sock"),
                    (2.06, 0.046, "sock"),
                ]
                if leg
                else [
                    (-0.16, 0.036, "skin"),
                    (-0.09, 0.073, "skin"),
                    (0.03, 0.088, "skin"),
                    (0.16, 0.084, "skin"),
                    (0.33, 0.071, "skin"),
                    (0.53, 0.072, "skin"),
                    (0.74, 0.062, "skin"),
                    (0.93, 0.049, "skin"),
                    (1, 0.048, "skin"),
                    (1.13, 0.054, "skin"),
                    (1.29, 0.055, "skin"),
                    (1.51, 0.046, "skin"),
                    (1.81, 0.034, "skin"),
                    (2, 0.030, "skin"),
                ]
            ):
                if t == 1:
                    p, (x, y) = b, mid
                elif t < 1:
                    p, (x, y) = a + t * (b - a), (u, v)
                else:
                    p, (x, y) = b + (t - 1) * (c - b), end
                if leg and t < 0.57 and hue == "kit" and t > 0:
                    hue = [
                        "stripe" if i in ((11, 12) if sign > 0 else (3, 4)) else "kit"
                        for i in range(16)
                    ]
                rings.append(
                    (p, x * r * size, y * r * size * (0.9 if leg else 0.94), hue)
                )
            m.loft(rings)
        wrist, hand = point("wrist"), point("hand")
        normal = unit(hand - wrist, bc)
        x, y = axes(normal, end[0])
        # The hand landmark is a surface contact. Orient the palm toward a
        # nearby ball, fading toward the natural handed curl on release.
        first_hand_row = len(m.rows)
        grip = 0.0
        if ball is not None:
            delta = ball - hand
            t = np.clip(1.0 - (np.linalg.norm(delta) - ball_radius) / 0.13, 0.0, 1.0)
            grip = t * t * (3.0 - 2.0 * t)
            if grip:
                angle = grip * np.arctan2(sign * (delta @ x), sign * (delta @ y))
                x, y = (
                    np.cos(angle) * x - np.sin(angle) * y,
                    np.cos(angle) * y + np.sin(angle) * x,
                )
        x, y = x * size, y * size
        palm = sign * y
        m.loft(
            [
                (
                    wrist + (hand - wrist) * t - grip * palm * b * np.clip(t, 0.0, 1.0),
                    x * a,
                    y * b,
                    "skin",
                )
                for t, a, b in [
                    (-0.08, 0.028, 0.029),
                    (0.3, 0.032, 0.024),
                    (0.87, 0.045, 0.025),
                    (1.1, 0.042, 0.018),
                ]
            ]
        )
        for finger in range(4):
            lateral = (finger - 1.5) * 0.021
            base = hand + x * lateral - 0.017 * grip * palm
            tip = (0.085 - 0.010 * abs(finger - 2)) * normal * size
            m.loft(
                [
                    (
                        base
                        + t * tip
                        + x * lateral * t * 0.21
                        + palm * (0.021 + 0.014 * grip) * t**2,
                        x * r,
                        y * r,
                        "skin",
                    )
                    for t, r in [(0, 0.011), (0.6, 0.010), (1, 0.006)]
                ],
                8,
            )
        m.oval(
            0.36 * wrist + 0.64 * hand + 0.043 * x - 0.010 * grip * palm,
            0.017 * x,
            0.017 * y,
            0.044 * normal * size,
            "skin",
        )
        if grip:
            # Keep fingertips on the leather even at steep wrist angles.
            for row in m.rows[first_hand_row:]:
                radial = row - ball
                radii = np.linalg.norm(radial, axis=-1, keepdims=True)
                row += radial * np.maximum(
                    0.0, (ball_radius + 0.00065) / np.maximum(radii, 1e-7) - 1.0
                )
        heel, toe = point("heel"), point("toe")
        travel = unit(toe - heel, front)
        vertical, negative_left = axes(travel, UP)
        # Heel and toe are floor contacts. Keep each row inside their
        # longitudinal span, including during rolls about either end.
        length = np.linalg.norm(toe - heel)
        rows = []
        for h, rx, ry, shift, mat in [
            (0.0, 0.50, 0.057, 0.50, "ink"),
            (0.009, 0.50, 0.062, 0.50, "ink"),
            (0.019, 0.50, 0.064, 0.50, "sock"),
            (0.027, 0.50, 0.061, 0.50, "sock"),
            (0.035, 0.48, 0.060, 0.48, "stripe"),
            (0.058, 0.46, 0.056, 0.46, "shoe"),
            (0.077, 0.32, 0.054, 0.32, "shoe"),
            (0.115, 0.205, 0.056, 0.205, "shoe"),
            (0.129, 0.20, 0.054, 0.20, "kit"),
            (0.13, 0.17, 0.045, 0.20, "sock"),
        ]:
            rows.append(
                (
                    heel + shift * length * travel + h * size * vertical,
                    rx * length * travel,
                    -negative_left * ry * size,
                    mat,
                )
            )
        m.loft(rows)
    return m
