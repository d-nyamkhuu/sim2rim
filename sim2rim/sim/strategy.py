"""Opt-in possession policy. All observations come from the current game state."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from ..core.geom import unit


@dataclass(frozen=True)
class Tendencies:
    perimeter: float
    drive: float
    pass_bias: float


# Role priors, not fitted player statistics. Individual variation uses a separate
# stream so enabling the policy doesn't change the initial layout or roster.
_PRIORS = {
    "PG": (0.78, 0.70, 0.88),
    "SG": (0.90, 0.50, 0.50),
    "SF": (0.68, 0.78, 0.52),
    "PF": (0.38, 0.65, 0.45),
    "C": (0.16, 0.54, 0.35),
}


def _clearance(start, end, defenders):
    """Distance in metres to the nearest defender along the passing/driving lane."""
    path = end - start
    offsets = defenders - start
    fraction = np.clip(offsets @ path / max(1e-6, path @ path), 0, 1)
    return float(np.linalg.norm(offsets - fraction[:, None] * path, axis=1).min())


def _tick(g):
    return g.step_i - round(g.warmup * g.fps) * g.k


class Strategy:
    def __init__(self, players, rng):
        self.rng = np.random.Generator(rng.bit_generator.jumped(2))
        self.traits = {p.pid: Tendencies(*np.clip(_PRIORS[p.role] + self.rng.uniform(-0.14, 0.14, 3), 0, 1).tolist()) for p in players}
        self.active = False
        self.decisions = []
        self.off_ball = []

    def report(self):
        return {
            "tendencies": {str(pid): asdict(t) for pid, t in self.traits.items()},
            "decisions": self.decisions,
            "off_ball": self.off_ball,
        }

    def space_floor(self, g, handler):
        """Relocate covered players first, reserving each destination for one teammate."""
        team = handler.team
        spots = g.spots(team)
        defense = np.array([p.pos for p in g.team(1 - team)])
        mates = [p for p in g.team(team) if p is not handler]
        reserved = {p.pid: p.pos for p in g.team(team)}
        # A covered wing can shake a defender by moving to an adjacent open spot.
        # Keep a travel cost so players don't chase an opening across the court.
        for p in sorted(mates, key=lambda p: np.linalg.norm(defense - p.pos, axis=1).min()):
            reserved.pop(p.pid)
            others = np.array(list(reserved.values()))
            outside = self.traits[p.pid].perimeter
            # Use a short cut against tight coverage unless already in motion.
            cut_ready = np.linalg.norm(defense - p.pos, axis=1).min() < 2.25 and np.linalg.norm(p.vel) < 1
            values = {}
            for name, xy in spots.items():
                space = np.linalg.norm(others - xy, axis=1).min()
                gap = np.linalg.norm(defense - xy, axis=1).min()
                lane = _clearance(handler.pos, xy, defense)
                range_fit = outside if g.c.is_three(xy, g.side(team)) else 1 - outside
                travel = g.dist(p.pos, xy)
                cut = min(3.5, travel) if cut_ready else 0
                values[name] = (
                    0.64 * min(5, space)
                    + 0.90 * min(3, gap)
                    + 0.50 * min(1.5, lane)
                    + range_fit
                    + 0.85 * cut
                    - 0.24 * travel
                    + 0.50 * (name == p.spot)
                )

            name = max(values, key=values.get)
            reserved[p.pid] = spots.pop(name)
            if name != p.spot and _tick(g) >= 0:
                self.off_ball.append(
                    {"tick": _tick(g), "player": p.pid, "handler": handler.pid, "spot": name, "travel_m": g.dist(p.pos, reserved[p.pid])}
                )
            p.spot = name

    def shot_quality(self, g, p):
        """Return an estimated make probability and the nearest defender's distance."""
        dist = g.dist(p.pos, g.basket_xy(p.team))
        gap = float(g.nearest(p.pos, g.team(1 - p.team))[1])
        profile = self.traits[p.pid]
        if dist < 2.5:
            base = 0.74 + 0.10 * profile.drive
        elif g.c.is_three(p.pos, g.side(p.team)):
            base = 0.25 + 0.21 * profile.perimeter - 0.095 * max(0, dist - g.c.three_radius - 0.5)
        else:
            base = 0.59 - 0.032 * (dist - 2.5)
        pressure = max(0, 2.25 - gap) * 0.115
        return max(0.02, base - pressure), gap

    def read(self, g, h):
        """Compare shooting now with the best available pass and a drive to space."""
        rim = g.basket_xy(h.team)
        distance = g.dist(h.pos, rim)
        traits = self.traits[h.pid]
        defenders = np.array([p.pos for p in g.team(1 - h.team)])
        probability, gap = self.shot_quality(g, h)
        # Value actions on an expected-points scale. The diminishing time budget
        # progressively favors shooting and leaves time to gather and release.
        urgency = max(0, 1 - g.shot_clock / 8)
        shoot = probability * g.shot_kind_points("jump_shot", h) + urgency
        passes = []
        for mate in g.team(h.team):
            length = g.dist(mate.pos, h.pos)
            if mate is h or not 2.0 <= length <= 12.0 or mate.act_locked:
                continue
            quality, _ = self.shot_quality(g, mate)
            lane = _clearance(h.pos, mate.pos, defenders)
            value = quality * g.shot_kind_points("jump_shot", mate) - 0.025 * length
            value += 0.22 * traits.pass_bias - 0.45 * max(0, 0.95 - lane)
            if g.last_pass and g.last_pass[0] == mate.pid and g.t - g.last_pass[2] < 2.0:
                value -= 0.40
            passes.append((value, mate.pid, lane))
        best = max(passes, default=(0, None, None))

        # Probe around a closeout. Favor lanes clear of defenders and teammates.
        forward = unit(rim - h.pos)
        lateral = np.array([-forward[1], forward[0]])
        bounds = np.array([g.c.half_length, g.c.half_width]) - 0.9
        teammates = np.array([p.pos for p in g.team(h.team) if p is not h])
        lanes = []
        for offset in (0, -1.9, 1.9):
            target = np.clip(h.pos + forward * min(3.4, distance - 1.3) + offset * lateral, -bounds, bounds)
            room = min(_clearance(h.pos, target, defenders), np.linalg.norm(teammates - target, axis=1).min())
            lanes.append((room - 0.05 * abs(offset), target))
        room, target = max(lanes, key=lambda x: x[0])
        drive = 0.64 + 0.38 * traits.drive + 0.18 * min(room, 1.5)
        if g.shot_clock <= 2.2 or distance < 2.5 or shoot >= max(drive, best[0]):
            action = "shoot"
        elif best[0] > drive:
            action = "pass"
        else:
            action = "drive"
        decision = {
            "tick": _tick(g),
            "player": h.pid,
            "action": action,
            "clock_s": float(g.shot_clock),
            "distance_m": distance,
            "defender_gap_m": gap,
            "make_probability": probability,
            "best_receiver": best[1],
            "pass_lane_m": best[2],
            "target_xy": target.tolist(),
            "scores": {"shoot": shoot, "drive": float(drive), "pass": best[0]},
        }
        if _tick(g) >= 0:
            self.decisions.append(decision)
        return decision
