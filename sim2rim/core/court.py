"""Court geometry for NBA / WNBA / NCAA / FIBA courts.

World frame (meters): origin at center court on the floor, +x toward the RIGHT basket (along the
sidelines), +y toward the far sideline (away from the main broadcast camera), +z up.
Baskets sit at x = -/+ (length/2 - basket_from_baseline).

Pure Python/NumPy so it can be used by the engine, Blender renderer, and label exporters.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, asdict, replace

import numpy as np

FT = 0.3048
IN = 0.0254


@dataclass(frozen=True)
class CourtSpec:
    name: str
    length: float                             # baseline to baseline
    width: float                              # sideline to sideline
    rim_height: float = 10 * FT
    rim_radius: float = 9 * IN                # inner radius (18" diameter)
    rim_tube: float = 0.01                    # rim tube radius
    basket_from_baseline: float = 5.25 * FT   # rim center to baseline
    backboard_from_baseline: float = 4 * FT   # backboard face to baseline
    backboard_width: float = 6 * FT
    backboard_height: float = 3.5 * FT
    backboard_bottom: float = 9.5 * FT        # bottom edge height (rim at 10 ft, 6" above bottom)
    backboard_thickness: float = 0.05
    lane_width: float = 16 * FT
    ft_line_from_baseline: float = 19 * FT    # FT line (far edge) distance from baseline
    ft_circle_radius: float = 6 * FT
    restricted_radius: float = 4 * FT
    center_circle_radius: float = 6 * FT
    inner_circle_radius: float = 2 * FT       # NBA has the 2 ft inner circle; 0 = none
    three_radius: float = 23.75 * FT
    three_corner_dist: float = 22 * FT        # distance of the corner three line from basket center (y)
    line_width: float = 2 * IN
    ball_radius: float = 0.1194               # size 7 (29.5" circumference)
    ball_mass: float = 0.62
    hash_marks: bool = True
    hash_from_baseline: float = 28 * FT       # sideline throw-in / hash mark distance from baseline
    shot_clock: float = 24.0
    board_shape: str = "rect"

    def fan_profile(self):
        """Convex perimeter in the (y, z) plane, starting with the flat bottom edge."""
        z0 = self.backboard_bottom
        a = np.linspace(-0.35, math.pi + 0.35, 13)
        arc = np.column_stack((self.backboard_width / 2 * np.cos(a),
                               z0 + 0.38 + (self.backboard_height - 0.38) * np.sin(a)))
        return np.vstack(([[-0.33, z0], [0.33, z0]], arc))

    # ------------------------------------------------------------------ derived values
    @property
    def half_length(self) -> float:
        return self.length / 2

    @property
    def half_width(self) -> float:
        return self.width / 2

    def basket_x(self, side: int) -> float:
        """side = -1 (left basket) or +1 (right basket)."""
        return side * (self.half_length - self.basket_from_baseline)

    def rim_center(self, side: int) -> np.ndarray:
        return np.array([self.basket_x(side), 0.0, self.rim_height])

    def backboard_x(self, side: int) -> float:
        return side * (self.half_length - self.backboard_from_baseline)

    @property
    def three_corner_x_len(self) -> float:
        """Length (from baseline) of the straight corner-three segment."""
        dy = self.three_corner_dist
        if dy >= self.three_radius:
            return self.basket_from_baseline
        return self.basket_from_baseline + math.sqrt(self.three_radius ** 2 - dy ** 2)

    @property
    def shot_clock_reset(self) -> float:
        """Shot clock after the shooting team rebounds a shot that touched the rim: 14 s (NBA, WNBA, FIBA), 20 s with
        the NCAA 30 s clock."""
        return 20.0 if self.shot_clock >= 30.0 else 14.0

    def offensive_rebound_clock(self, frontcourt: bool = True) -> float:
        """Shot clock when the shooting team regains a missed shot that touched the rim, whatever the clock showed:
        NBA (Rule 7 IV.4), WNBA and FIBA reset to 14 s anywhere on the floor; the NCAA resets to 20 s in the shooting
        team's frontcourt and to the full 30 s in its backcourt (2019-20 NCAA shot-clock reset rules). The NCAA's
        "20 s or the time remaining, whichever is greater" applies to frontcourt fouls and kicked balls, not rim
        rebounds."""
        if self.shot_clock >= 30.0 and not frontcourt:
            return self.shot_clock
        return self.shot_clock_reset

    @property
    def lane_marks(self) -> tuple[tuple[float, ...], float]:
        """Free-throw lane marks: (distance of each mark from the baseline, length outward from the lane line).
        NBA-style: the block (7-8 ft) and the 3 ft spaces after it. FIBA (Official Basketball Rules, Diagram 3): marks
        0.10 m long at 1.75 m, the 0.40 m neutral zone (2.60-3.00 m), then 0.85 m rebound places to 3.85 m and 4.70 m."""
        if self.name == "fiba":
            return (1.75, 2.60, 3.00, 3.85, 4.70), 0.10
        return (7 * FT, 8 * FT, 11 * FT, 14 * FT), 0.5 * FT

    def is_three(self, xy, side: int) -> bool:
        """Is a shot from floor point xy toward basket `side` (-1/+1) a three pointer?"""
        bx = self.basket_x(side)
        dist = math.hypot(xy[0] - bx, xy[1])
        from_baseline = self.half_length - side * xy[0]
        if from_baseline <= self.three_corner_x_len:     # beside the straight corner line only that line counts
            return abs(xy[1]) > self.three_corner_dist + self.line_width / 2
        return dist > self.three_radius + self.line_width / 2

    def three_line_distance(self, xy, side: int) -> float:
        """Signed shoe clearance from the outside edge of the corner line or arc."""
        x, y = self.basket_x(side) * side - side * xy[0], abs(xy[1])
        r, corner = self.three_radius, self.three_corner_dist
        junction = self.three_corner_x_len - self.basket_from_baseline
        along = min(junction, max(-self.basket_from_baseline, x))
        straight = math.hypot(x - along, y - corner)
        angle = min(math.atan2(corner, junction), math.atan2(y, x))
        arc = math.hypot(x - r * math.cos(angle), y - r * math.sin(angle))
        outside = y > corner if x <= junction else math.hypot(x, y) > r
        return (1 if outside else -1) * min(straight, arc) - self.line_width / 2

    def in_bounds(self, xy, margin: float = 0.0) -> bool:
        return abs(xy[0]) <= self.half_length - margin and abs(xy[1]) <= self.half_width - margin

    def to_dict(self) -> dict:
        return asdict(self)

    # ------------------------------------------------------------------ painted lines
    def line_polylines(self, arc_step_deg: float = 2.0):
        """Court markings as a list of (name, Nx2 polyline, closed, dashed) in world xy."""
        L, W = self.half_length, self.half_width
        out = []

        def arc(cx, cy, r, a0, a1, step=arc_step_deg):
            n = max(2, int(abs(a1 - a0) / step) + 1)
            a = np.radians(np.linspace(a0, a1, n))
            return np.stack([cx + r * np.cos(a), cy + r * np.sin(a)], 1)

        out.append(("boundary", np.array([[-L, -W], [L, -W], [L, W], [-L, W]]), True, False))
        out.append(("midcourt", np.array([[0, -W], [0, W]]), False, False))
        out.append(("center_circle", arc(0, 0, self.center_circle_radius, 0, 360), True, False))
        if self.inner_circle_radius > 0:
            out.append(("center_inner_circle", arc(0, 0, self.inner_circle_radius, 0, 360), True, False))
        lw = self.lane_width / 2
        r3, c3 = self.three_radius, self.three_corner_dist
        for side in (-1, 1):
            s = "L" if side < 0 else "R"
            bx, base = self.basket_x(side), side * L
            ftx = side * (L - self.ft_line_from_baseline)
            a_c = 180.0 if side > 0 else 0.0
            out.append((f"lane_{s}", np.array([[base, -lw], [ftx, -lw], [ftx, lw], [base, lw]]), False, False))
            out.append((f"ft_circle_outer_{s}", arc(ftx, 0, self.ft_circle_radius, a_c - 90, a_c + 90), False, False))
            out.append((f"ft_circle_inner_{s}", arc(ftx, 0, self.ft_circle_radius, a_c + 90, a_c + 270), False, True))
            ra, bbx = self.restricted_radius, self.backboard_x(side)
            semi = arc(bx, 0, ra, a_c + 90, a_c - 90) if side > 0 else arc(bx, 0, ra, a_c - 90, a_c + 90)
            if semi[0, 1] > semi[-1, 1]:
                semi = semi[::-1]
            out.append((f"restricted_{s}", np.vstack([[bbx, -ra], semi, [bbx, ra]]), False, False))
            if c3 < r3:
                beta = math.degrees(math.asin(c3 / r3))
                arcpts = arc(bx, 0, r3, a_c + beta, a_c - beta) if side > 0 else arc(bx, 0, r3, a_c - beta, a_c + beta)
            else:
                arcpts = arc(bx, 0, r3, a_c - 90, a_c + 90)
            if arcpts[0, 1] > arcpts[-1, 1]:
                arcpts = arcpts[::-1]
            out.append((f"three_{s}", np.vstack([[base, arcpts[0, 1]], arcpts, [base, arcpts[-1, 1]]]), False, False))
            k = 0
            mark_dists, mark_len = self.lane_marks
            for d in mark_dists:
                mx = side * (L - d)
                for sy in (-1, 1):
                    out.append((f"lane_mark_{s}{k}", np.array([[mx, sy * lw], [mx, sy * (lw + mark_len)]]), False, False))
                    k += 1
            if self.hash_marks:
                hx = side * (L - self.hash_from_baseline)
                out.append((f"hash_far_{s}", np.array([[hx, W], [hx, W - 3 * FT]]), False, False))
                out.append((f"hash_near_{s}", np.array([[hx, -W], [hx, -W + 3 * FT]]), False, False))
        return out

    # ------------------------------------------------------------------ landmarks
    def keypoints(self) -> list[tuple[str, np.ndarray]]:
        """Named 3D court landmarks (meters). Order defines keypoint indices in exported labels."""
        L, W = self.half_length, self.half_width
        kps: list[tuple[str, np.ndarray]] = []

        def add(name, x, y, z=0.0):
            kps.append((name, np.array([x, y, z], dtype=float)))

        add("corner_near_L", -L, -W)
        add("corner_far_L", -L, W)
        add("corner_near_R", L, -W)
        add("corner_far_R", L, W)
        add("midcourt_near", 0, -W)
        add("midcourt_far", 0, W)
        add("center", 0, 0)
        r = self.center_circle_radius
        add("center_circle_near", 0, -r)
        add("center_circle_far", 0, r)
        add("center_circle_L", -r, 0)
        add("center_circle_R", r, 0)
        lw = self.lane_width / 2
        r3, c3 = self.three_radius, self.three_corner_dist
        for side in (-1, 1):
            s = "L" if side < 0 else "R"
            base, bx = side * L, self.basket_x(side)
            ftx = side * (L - self.ft_line_from_baseline)
            inward = -side
            add(f"baseline_center_{s}", base, 0)
            add(f"lane_baseline_near_{s}", base, -lw)
            add(f"lane_baseline_far_{s}", base, lw)
            add(f"elbow_near_{s}", ftx, -lw)
            add(f"elbow_far_{s}", ftx, lw)
            add(f"ft_line_center_{s}", ftx, 0)
            add(f"ft_circle_top_{s}", ftx + inward * self.ft_circle_radius, 0)
            add(f"three_corner_baseline_near_{s}", base, -c3)
            add(f"three_corner_baseline_far_{s}", base, c3)
            if c3 < r3:
                xc = bx + inward * math.sqrt(r3 ** 2 - c3 ** 2)
                add(f"three_arc_start_near_{s}", xc, -c3)
                add(f"three_arc_start_far_{s}", xc, c3)
            add(f"three_top_{s}", bx + inward * r3, 0)
            add(f"three_wing_near_{s}", bx + inward * r3 * math.cos(math.radians(45)), -r3 * math.sin(math.radians(45)))
            add(f"three_wing_far_{s}", bx + inward * r3 * math.cos(math.radians(45)), r3 * math.sin(math.radians(45)))
            add(f"restricted_top_{s}", bx + inward * self.restricted_radius, 0)
            add(f"basket_floor_{s}", bx, 0)
            add(f"sideline_hash_near_{s}", side * (L - self.hash_from_baseline), -W)
            add(f"sideline_hash_far_{s}", side * (L - self.hash_from_baseline), W)
            add(f"rim_center_{s}", bx, 0, self.rim_height)
            bbx, hw = self.backboard_x(side), self.backboard_width / 2
            if self.board_shape == "fan":
                corners = self.fan_profile()[[-4, 5, 0, 1]]
            else:
                bot, top = self.backboard_bottom, self.backboard_bottom + self.backboard_height
                corners = [(-hw, top), (hw, top), (-hw, bot), (hw, bot)]
            for key, (y, z) in zip(("top_near", "top_far", "bottom_near", "bottom_far"), corners):
                add(f"backboard_{key}_{s}", bbx, y, z)
        return kps

    def roboflow33(self) -> list[tuple[str, np.ndarray]]:
        """33-landmark order of Roboflow `basketball-court-detection-2`, derived from `keypoints()`."""
        by = dict(self.keypoints())
        c3 = min(self.three_corner_dist, self.half_width)
        jx = self.half_length - self.three_corner_x_len

        def side_pts(side: int) -> list[tuple[str, np.ndarray]]:
            s, pref = ("L", "left") if side < 0 else ("R", "right")
            j_near = by.get(f"three_arc_start_near_{s}", np.array([side * jx, -c3, 0.0]))
            j_far = by.get(f"three_arc_start_far_{s}", np.array([side * jx, c3, 0.0]))
            return [
                (f"{pref}_corner_near", by[f"corner_near_{s}"]),
                (f"{pref}_baseline_three_near", np.array([side * self.half_length, -c3, 0.0])),
                (f"{pref}_baseline_lane_near", by[f"lane_baseline_near_{s}"]),
                (f"{pref}_baseline_lane_far", by[f"lane_baseline_far_{s}"]),
                (f"{pref}_baseline_three_far", np.array([side * self.half_length, c3, 0.0])),
                (f"{pref}_corner_far", by[f"corner_far_{s}"]),
                (f"{pref}_basket_floor", by[f"basket_floor_{s}"]),
                (f"{pref}_three_junction_near", j_near),
                (f"{pref}_three_junction_far", j_far),
                (f"{pref}_elbow_near", by[f"elbow_near_{s}"]),
                (f"{pref}_ft_center", by[f"ft_line_center_{s}"]),
                (f"{pref}_elbow_far", by[f"elbow_far_{s}"]),
                (f"{pref}_hash_near", by[f"sideline_hash_near_{s}"]),
                (f"{pref}_three_apex", by[f"three_top_{s}"]),
                (f"{pref}_hash_far", by[f"sideline_hash_far_{s}"]),
            ]

        left = side_pts(-1)
        mid = [("mid_near", by["midcourt_near"]), ("center", by["center"]), ("mid_far", by["midcourt_far"])]
        right_raw = dict(side_pts(1))
        right_order = [
            "right_hash_near", "right_three_apex", "right_hash_far",
            "right_elbow_near", "right_ft_center", "right_elbow_far",
            "right_three_junction_near", "right_three_junction_far", "right_basket_floor",
            "right_corner_near", "right_baseline_three_near", "right_baseline_lane_near",
            "right_baseline_lane_far", "right_baseline_three_far", "right_corner_far",
        ]
        return left + mid + [(n, right_raw[n]) for n in right_order]


ROBOFLOW33_FLIP = [27, 28, 29, 30, 31, 32, 26, 24, 25, 21, 22, 23, 18, 19, 20, 15, 16, 17, 12, 13, 14, 9, 10, 11,
                   7, 8, 6, 0, 1, 2, 3, 4, 5]

COURTS = {
    "nba": CourtSpec(name="nba", length=94 * FT, width=50 * FT),
    "wnba": CourtSpec(name="wnba", length=94 * FT, width=50 * FT, three_radius=22.146 * FT,
                      three_corner_dist=22 * FT, ball_radius=0.1155, ball_mass=0.567),
    "ncaa": CourtSpec(name="ncaa", length=94 * FT, width=50 * FT, lane_width=12 * FT,
                      three_radius=6.75, three_corner_dist=6.60, restricted_radius=4 * FT,
                      inner_circle_radius=0.0, shot_clock=30.0),
    "fiba": CourtSpec(name="fiba", length=28.0, width=15.0, lane_width=4.9, ft_line_from_baseline=5.8,
                      basket_from_baseline=1.575, backboard_from_baseline=1.2, backboard_width=1.8,
                      backboard_height=1.05, backboard_bottom=2.90, ft_circle_radius=1.8,
                      restricted_radius=1.25, center_circle_radius=1.8, inner_circle_radius=0.0,
                      three_radius=6.75, three_corner_dist=6.60, line_width=0.05, hash_from_baseline=8.325),
}


def get_court(name: str, board_shape: str = "rect") -> CourtSpec:
    court = COURTS[name.lower()]
    if board_shape == "fan":
        return replace(court, board_shape="fan", backboard_width=1.37,
                       backboard_bottom=court.rim_height - 0.22, backboard_height=0.99)
    return court
