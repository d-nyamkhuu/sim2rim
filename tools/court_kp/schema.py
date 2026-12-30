"""Canonical 57-point basketball court landmark schema, permutations, and 3D geometry.

All 57 landmarks match ``sim2rim.core.court.CourtSpec.keypoints()`` across NBA,
WNBA, NCAA, and FIBA courts:
  - Indices 0..10: corners, midcourt, center circle (11 floor points)
  - Indices 11..28: left half-court floor markings (18 floor points)
  - Indices 29..33: left 3D hoop (rim center + 4 backboard corners; z > 0)
  - Indices 34..51: right half-court floor markings (18 floor points)
  - Indices 52..56: right 3D hoop (rim center + 4 backboard corners; z > 0)

All 33 Roboflow ``basketball-court-detection-2`` landmarks form an exact 1-to-1
subset indexed by ``ROBOFLOW33_FROM_EXT57``.
"""
from __future__ import annotations

import math

import numpy as np

FT = 0.3048

EXT57_NAMES: tuple[str, ...] = (
    "corner_near_L",
    "corner_far_L",
    "corner_near_R",
    "corner_far_R",
    "midcourt_near",
    "midcourt_far",
    "center",
    "center_circle_near",
    "center_circle_far",
    "center_circle_L",
    "center_circle_R",
    "baseline_center_L",
    "lane_baseline_near_L",
    "lane_baseline_far_L",
    "elbow_near_L",
    "elbow_far_L",
    "ft_line_center_L",
    "ft_circle_top_L",
    "three_corner_baseline_near_L",
    "three_corner_baseline_far_L",
    "three_arc_start_near_L",
    "three_arc_start_far_L",
    "three_top_L",
    "three_wing_near_L",
    "three_wing_far_L",
    "restricted_top_L",
    "basket_floor_L",
    "sideline_hash_near_L",
    "sideline_hash_far_L",
    "rim_center_L",
    "backboard_top_near_L",
    "backboard_top_far_L",
    "backboard_bottom_near_L",
    "backboard_bottom_far_L",
    "baseline_center_R",
    "lane_baseline_near_R",
    "lane_baseline_far_R",
    "elbow_near_R",
    "elbow_far_R",
    "ft_line_center_R",
    "ft_circle_top_R",
    "three_corner_baseline_near_R",
    "three_corner_baseline_far_R",
    "three_arc_start_near_R",
    "three_arc_start_far_R",
    "three_top_R",
    "three_wing_near_R",
    "three_wing_far_R",
    "restricted_top_R",
    "basket_floor_R",
    "sideline_hash_near_R",
    "sideline_hash_far_R",
    "rim_center_R",
    "backboard_top_near_R",
    "backboard_top_far_R",
    "backboard_bottom_near_R",
    "backboard_bottom_far_R",
)

NUM_KEYPOINTS = 57
assert len(EXT57_NAMES) == NUM_KEYPOINTS

# Exact 1-to-1 index mapping verified against Roboflow ``basketball-court-detection-2`` v22:
# ext57[ROBOFLOW33_FROM_EXT57] == roboflow33 (indexed top-to-bottom in broadcast image
# coordinates, i.e., far/+y sideline first, near/-y sideline second).
ROBOFLOW33_FROM_EXT57: tuple[int, ...] = (
    1, 19, 13, 12, 18, 0, 26, 21, 20, 15, 16, 14, 28, 22, 27,
    5, 6, 4,
    51, 45, 50, 38, 39, 37, 44, 43, 49, 3, 42, 36, 35, 41, 2,
)

# 47 planar floor landmarks (z == 0) vs. 10 elevated 3D hoop landmarks (z > 0).
HOOP_INDICES: tuple[int, ...] = (29, 30, 31, 32, 33, 52, 53, 54, 55, 56)
FLOOR_INDICES: tuple[int, ...] = tuple(i for i in range(NUM_KEYPOINTS) if i not in HOOP_INDICES)


def _swap_name(name: str, *, swap_lr: bool, swap_nf: bool) -> str:
    out = name
    if swap_lr:
        if out.endswith("_L"):
            out = out[:-2] + "_R"
        elif out.endswith("_R"):
            out = out[:-2] + "_L"
    if swap_nf:
        if "_near" in out:
            out = out.replace("_near", "_far")
        elif "_far" in out:
            out = out.replace("_far", "_near")
    return out


_NAME_TO_IDX = {name: i for i, name in enumerate(EXT57_NAMES)}

# Horizontal image flip (u -> W - u): swaps L <-> R, keeps near/far fixed.
EXT57_HFLIP: tuple[int, ...] = tuple(
    _NAME_TO_IDX[_swap_name(n, swap_lr=True, swap_nf=False)] for n in EXT57_NAMES
)

# 180-degree court rotation around Z ((x, y, z) -> (-x, -y, z)): swaps L <-> R AND near <-> far.
# Used to canonicalize opposite-sideline cameras (e.g. broadcast_opposite) so left-of-image
# is always L and bottom-of-image is always near, eliminating 180-deg symmetry ambiguity.
EXT57_ROT180: tuple[int, ...] = tuple(
    _NAME_TO_IDX[_swap_name(n, swap_lr=True, swap_nf=True)] for n in EXT57_NAMES
)

# Standalone rulebook parameters (mirrors sim2rim.core.court.COURTS) so exported
# Hugging Face checkpoints have zero runtime dependency on sim2rim.
_LEAGUE_SPECS: dict[str, dict[str, float]] = {
    "nba": {
        "length": 94 * FT, "width": 50 * FT, "lane_width": 16 * FT, "ft_line_from_baseline": 19 * FT,
        "basket_from_baseline": 5.25 * FT, "backboard_from_baseline": 4 * FT,
        "backboard_width": 6 * FT, "backboard_height": 3.5 * FT, "backboard_bottom": 9.5 * FT,
        "rim_height": 10 * FT, "ft_circle_radius": 6 * FT, "restricted_radius": 4 * FT,
        "center_circle_radius": 6 * FT, "three_radius": 23.75 * FT, "three_corner_dist": 22 * FT,
        "hash_from_baseline": 28 * FT,
    },
    "wnba": {
        "length": 94 * FT, "width": 50 * FT, "lane_width": 16 * FT, "ft_line_from_baseline": 19 * FT,
        "basket_from_baseline": 5.25 * FT, "backboard_from_baseline": 4 * FT,
        "backboard_width": 6 * FT, "backboard_height": 3.5 * FT, "backboard_bottom": 9.5 * FT,
        "rim_height": 10 * FT, "ft_circle_radius": 6 * FT, "restricted_radius": 4 * FT,
        "center_circle_radius": 6 * FT, "three_radius": 22.146 * FT, "three_corner_dist": 22 * FT,
        "hash_from_baseline": 28 * FT,
    },
    "ncaa": {
        "length": 94 * FT, "width": 50 * FT, "lane_width": 12 * FT, "ft_line_from_baseline": 19 * FT,
        "basket_from_baseline": 5.25 * FT, "backboard_from_baseline": 4 * FT,
        "backboard_width": 6 * FT, "backboard_height": 3.5 * FT, "backboard_bottom": 9.5 * FT,
        "rim_height": 10 * FT, "ft_circle_radius": 6 * FT, "restricted_radius": 4 * FT,
        "center_circle_radius": 6 * FT, "three_radius": 6.75, "three_corner_dist": 6.60,
        "hash_from_baseline": 28 * FT,
    },
    "fiba": {
        "length": 28.0, "width": 15.0, "lane_width": 4.9, "ft_line_from_baseline": 5.8,
        "basket_from_baseline": 1.575, "backboard_from_baseline": 1.2,
        "backboard_width": 1.8, "backboard_height": 1.05, "backboard_bottom": 2.90,
        "rim_height": 10 * FT, "ft_circle_radius": 1.8, "restricted_radius": 1.25,
        "center_circle_radius": 1.8, "three_radius": 6.75, "three_corner_dist": 6.60,
        "hash_from_baseline": 8.325,
    },
}

SUPPORTED_LEAGUES: tuple[str, ...] = tuple(_LEAGUE_SPECS.keys())


def court_world_xyz(league: str = "nba") -> np.ndarray:
    """Return ``(57, 3)`` float64 3D world coordinates (metres, z-up) in ``EXT57_NAMES`` order."""
    key = league.lower()
    if key not in _LEAGUE_SPECS:
        raise ValueError(f"Unknown league {league!r}; expected one of {SUPPORTED_LEAGUES}")
    s = _LEAGUE_SPECS[key]
    L, W = s["length"] / 2.0, s["width"] / 2.0
    r = s["center_circle_radius"]
    lw = s["lane_width"] / 2.0
    r3, c3 = s["three_radius"], s["three_corner_dist"]
    pts: list[list[float]] = [
        [-L, -W, 0.0],
        [-L, W, 0.0],
        [L, -W, 0.0],
        [L, W, 0.0],
        [0.0, -W, 0.0],
        [0.0, W, 0.0],
        [0.0, 0.0, 0.0],
        [0.0, -r, 0.0],
        [0.0, r, 0.0],
        [-r, 0.0, 0.0],
        [r, 0.0, 0.0],
    ]
    for side in (-1, 1):
        base = side * L
        bx = side * (L - s["basket_from_baseline"])
        bbx = side * (L - s["backboard_from_baseline"])
        ftx = side * (L - s["ft_line_from_baseline"])
        inward = -side
        xc = bx + inward * math.sqrt(max(0.0, r3 * r3 - c3 * c3))
        wx = bx + inward * r3 * math.cos(math.radians(45.0))
        wy = r3 * math.sin(math.radians(45.0))
        hw = s["backboard_width"] / 2.0
        bot = s["backboard_bottom"]
        top = bot + s["backboard_height"]
        pts.extend([
            [base, 0.0, 0.0],
            [base, -lw, 0.0],
            [base, lw, 0.0],
            [ftx, -lw, 0.0],
            [ftx, lw, 0.0],
            [ftx, 0.0, 0.0],
            [ftx + inward * s["ft_circle_radius"], 0.0, 0.0],
            [base, -c3, 0.0],
            [base, c3, 0.0],
            [xc, -c3, 0.0],
            [xc, c3, 0.0],
            [bx + inward * r3, 0.0, 0.0],
            [wx, -wy, 0.0],
            [wx, wy, 0.0],
            [bx + inward * s["restricted_radius"], 0.0, 0.0],
            [bx, 0.0, 0.0],
            [side * (L - s["hash_from_baseline"]), -W, 0.0],
            [side * (L - s["hash_from_baseline"]), W, 0.0],
            [bx, 0.0, s["rim_height"]],
            [bbx, -hw, top],
            [bbx, hw, top],
            [bbx, -hw, bot],
            [bbx, hw, bot],
        ])
    arr = np.asarray(pts, dtype=np.float64)
    assert arr.shape == (NUM_KEYPOINTS, 3)
    return arr


def court_bounds(league: str = "nba") -> tuple[float, float]:
    """Return ``(half_length_m, half_width_m)`` for ``league``."""
    s = _LEAGUE_SPECS[league.lower()]
    return s["length"] / 2.0, s["width"] / 2.0


def should_rotate_180(
    cam_pos: np.ndarray | None = None,
    cam_R: np.ndarray | None = None,
    xy: np.ndarray | None = None,
    vis: np.ndarray | None = None,
) -> bool:
    """Decide whether a view is on the opposite (+y) sideline and should be 180-deg canonicalized.

    In canonical broadcast orientation, the camera sits on the ``-y`` sideline looking
    toward ``+y`` so world ``+x`` points right in the image (``R[0, 0] > 0``).
    When ``cam_pos``/``cam_R`` are available, we rotate 180 degrees iff the camera's
    horizontal image axis points toward ``-x`` (``R[0, 0] < -0.25``) or the camera sits
    clearly on the ``+y`` side (``cam_pos[1] > 1.0`` and ``|cam_pos[1]| > |cam_pos[0]|``).
    """
    if cam_R is not None:
        R = np.asarray(cam_R, dtype=np.float64).reshape(3, 3)
        # R[0] is the camera right-axis in world coordinates.
        if abs(R[0, 0]) > 0.25:
            return bool(R[0, 0] < 0.0)
    if cam_pos is not None:
        pos = np.asarray(cam_pos, dtype=np.float64).reshape(3)
        if abs(pos[1]) > 0.5:
            return bool(pos[1] > 0.0)
    if xy is not None and vis is not None:
        # Fallback purely from 2D landmarks: compare mean u of left vs right half-court points.
        pts = np.asarray(xy, dtype=np.float64).reshape(NUM_KEYPOINTS, 2)
        v = np.asarray(vis) > 0
        l_idx = [0, 1, 9, *range(11, 34)]
        r_idx = [2, 3, 10, *range(34, 57)]
        lv = [i for i in l_idx if v[i]]
        rv = [i for i in r_idx if v[i]]
        if lv and rv:
            return bool(pts[lv, 0].mean() > pts[rv, 0].mean())
    return False


def canonicalize_ext57(
    xy: np.ndarray,
    vis: np.ndarray,
    *,
    cam_pos: np.ndarray | None = None,
    cam_R: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, bool]:
    """Optionally apply ``EXT57_ROT180`` so broadcast views always have L on image-left."""
    xy_arr = np.asarray(xy, dtype=np.float32).reshape(NUM_KEYPOINTS, 2)
    vis_arr = np.asarray(vis, dtype=np.int64).reshape(NUM_KEYPOINTS)
    rot = should_rotate_180(cam_pos=cam_pos, cam_R=cam_R, xy=xy_arr, vis=vis_arr)
    if not rot:
        return xy_arr, vis_arr, False
    perm = np.asarray(EXT57_ROT180, dtype=np.int64)
    return xy_arr[perm], vis_arr[perm], True


def ext57_to_roboflow33(arr: np.ndarray) -> np.ndarray:
    """Slice ``(..., 57, ...)`` along the keypoint axis into Roboflow 33-point order."""
    idx = np.asarray(ROBOFLOW33_FROM_EXT57, dtype=np.int64)
    a = np.asarray(arr)
    if a.ndim == 1 and a.shape[0] == NUM_KEYPOINTS:
        return a[idx]
    if a.ndim >= 2 and a.shape[-2] == NUM_KEYPOINTS:
        return np.take(a, idx, axis=-2)
    if a.ndim >= 2 and a.shape[-1] == NUM_KEYPOINTS:
        return np.take(a, idx, axis=-1)
    raise ValueError(f"Expected an array with a 57-keypoint axis, got shape {a.shape}")


def wireframe_segments_3d(league: str = "nba") -> list[np.ndarray]:
    """Return 3D polylines ``[(N, 3), ...]`` for court lines + hoops for visual overlays."""
    s = _LEAGUE_SPECS[league.lower()]
    L, W = s["length"] / 2.0, s["width"] / 2.0
    lw = s["lane_width"] / 2.0
    r3, c3 = s["three_radius"], s["three_corner_dist"]
    segs: list[np.ndarray] = []

    def arc_xy(cx: float, cy: float, rad: float, a0: float, a1: float, n: int = 36) -> np.ndarray:
        th = np.linspace(math.radians(a0), math.radians(a1), n)
        return np.column_stack([cx + rad * np.cos(th), cy + rad * np.sin(th), np.zeros(n)])

    # Outer boundary + half-court line + center circle
    segs.append(np.array([[-L, -W, 0], [L, -W, 0], [L, W, 0], [-L, W, 0], [-L, -W, 0]], float))
    segs.append(np.array([[0, -W, 0], [0, W, 0]], float))
    segs.append(arc_xy(0.0, 0.0, s["center_circle_radius"], 0.0, 360.0, 48))

    for side in (-1, 1):
        base = side * L
        ftx = side * (L - s["ft_line_from_baseline"])
        bx = side * (L - s["basket_from_baseline"])
        bbx = side * (L - s["backboard_from_baseline"])
        inward = -side
        # Key / paint rectangle
        segs.append(np.array([
            [base, -lw, 0], [ftx, -lw, 0], [ftx, lw, 0], [base, lw, 0],
        ], float))
        # Free-throw circle
        segs.append(arc_xy(ftx, 0.0, s["ft_circle_radius"], 0.0, 360.0, 36))
        # 3-point line
        ac = 0.0 if inward > 0 else 180.0
        beta = math.degrees(math.asin(min(1.0, c3 / r3)))
        arc = arc_xy(bx, 0.0, r3, ac - beta, ac + beta, 40)
        if arc[0, 1] > arc[-1, 1]:
            arc = arc[::-1]
        segs.append(np.vstack([[base, -c3, 0], arc, [base, c3, 0]]))
        # Backboard rectangle + rim circle
        hw = s["backboard_width"] / 2.0
        bot, top = s["backboard_bottom"], s["backboard_bottom"] + s["backboard_height"]
        segs.append(np.array([
            [bbx, -hw, bot], [bbx, hw, bot], [bbx, hw, top], [bbx, -hw, top], [bbx, -hw, bot],
        ], float))
        rim_th = np.linspace(0.0, 2.0 * math.pi, 24)
        segs.append(np.column_stack([
            bx + 0.2286 * np.cos(rim_th),
            0.2286 * np.sin(rim_th),
            np.full(24, s["rim_height"]),
        ]))
    return segs
