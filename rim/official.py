"""Evidence checks for staged basketball calls. All times are 120 Hz ticks."""

import numpy as np

from .gait import runs
from .physics import RADIUS
from .timeline import HZ


def out_of_bounds(xy, court):
    """The painted boundary itself is out. Supply grounded contact points."""
    return (np.abs(xy) >= [court.length / 2, court.width / 2]).any(axis=-1)


def arc_distance(xy, court, sign=1):
    """Signed three-point clearance from the shooter to the nearer line."""
    offset = xy - np.asarray(court.rim[:2]) * sign
    return np.maximum(
        np.linalg.norm(offset, axis=-1) - court.arc,
        np.abs(offset[..., 1]) - court.corner,
    )


def lane_expiry(xy, controlled, court, sign=1):
    """First tick beyond three uninterrupted seconds of live frontcourt control.

    XY is the player's centre. This simplified lane count is for stationary
    off-ball players. The moving shot attempt and exit exceptions are excluded.
    """
    depth = court.length / 2 - sign * xy[:, 0]
    inside = (
        (depth > 0)
        & (depth <= court.free_throw)
        & (abs(xy[:, 1]) <= court.lane_width / 2)
    )
    for start, stop in runs(inside & controlled):
        tick = start + HZ * 3 + 1
        if tick < stop:
            return int(tick)


def travel(feet, controlled):
    """Find the third plant in a continuous gather. Paired landings count once."""
    for start, stop in runs(controlled):
        plants = np.any(feet[start + 1 : stop] & ~feet[start : stop - 1], axis=1)
        which = np.flatnonzero(plants)
        if len(which) >= 3:
            tick = start + which[2] + 1
            pivot = np.flatnonzero(feet[start + which[0] + 1])
            return int(tick), int(pivot[0])


def backcourt(xy, ball, controlled, sign=1):
    """Dribbler retreats after establishing both feet and ball in the frontcourt."""
    front = (xy[..., 0] * sign > 0).all(axis=1) & (ball[:, 0] * sign > 0)
    behind = (xy[..., 0] * sign <= 0).any(axis=1)
    for start, stop in runs(controlled):
        established = np.maximum.accumulate(front[start:stop])
        returns = np.flatnonzero(established & behind[start:stop])
        if len(returns):
            return int(start + returns[0])


def goaltending(before, touch, rim):
    """A defender redirects a descending try above the hoop near its cylinder."""
    return bool(
        touch[2] > rim[2]
        and before[2] > touch[2]
        and np.linalg.norm(touch[:2] - np.asarray(rim[:2])) < 0.45
    )


def collision(incoming, opponent, *, limit=0.65):
    """Closest approach between two bodies, with relative closing speed before contact."""
    gap = np.linalg.norm(incoming - opponent, axis=1)
    i = int(gap.argmin())
    if i and gap[i] <= limit:
        start = max(0, i - 18)
        speed = (gap[start] - gap[i]) * HZ / (i - start)
        if speed > 0.2:
            return i, float(gap[i]), float(speed)


def out_bounce(events, court):
    """A pass sailing beyond the sideline is still playable until it touches down."""
    for event in events:
        if event["type"] == "bounce":
            x, y, z = event["position"]
            if abs(z - RADIUS) < 1e-5 and out_of_bounds([x, y], court):
                return event["tick"]
