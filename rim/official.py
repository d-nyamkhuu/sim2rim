"""Evidence checks for staged basketball calls. All times are 120 Hz ticks."""

import numpy as np

from .body import solve
from .gait import blur, runs
from .timeline import HZ, J


def out_of_bounds(xy, court):
    """The painted boundary itself is out. Supply grounded contact points."""
    return (np.abs(xy) >= [court.length / 2, court.width / 2]).any(axis=-1)


def arc_distance(xy, court, sign=1):
    """Signed distance to the painted centreline including the straight corners."""
    values = np.asarray(xy)
    flat = values.reshape(-1, 2)
    distance = [court.three_line_distance(point, sign) + court.line_width / 2 for point in flat]
    return np.asarray(distance).reshape(values.shape[:-1])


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
            first = start + which[0] + 1
            pivot = np.flatnonzero(feet[first] & ~feet[first - 1])
            return int(tick), int(pivot[0])


def backcourt(xy, ball, controlled, sign=1, line_width=0.0):
    """Dribbler retreats after establishing both feet and ball in the frontcourt."""
    edge = line_width / 2
    front = (xy[..., 0] * sign > edge).all(axis=1) & (ball[:, 0] * sign > edge)
    behind = (xy[..., 0] * sign <= edge).any(axis=1)
    for start, stop in runs(controlled):
        established = np.maximum.accumulate(front[start:stop])
        returns = np.flatnonzero(established & behind[start:stop])
        if len(returns):
            return int(start + returns[0])


def goaltending(before, touch, rim, ball_radius=0.12):
    """A defender redirects a descending try above the hoop near its cylinder."""
    return bool(
        touch[2] - ball_radius > rim[2]
        and before[2] > touch[2]
        and np.linalg.norm(touch[:2] - np.asarray(rim[:2])) < 0.45
    )


def collision(incoming, opponent, *, limit=0.65, require_set=False):
    """First contact caused by the incoming player, with approach in m/s."""
    gap = np.linalg.norm(incoming - opponent, axis=1)
    crossed = np.flatnonzero((gap[1:] <= limit) & (gap[:-1] > limit))
    if len(crossed):
        i = int(crossed[0]) + 1
        start = max(0, i - 18)
        seconds = (i - start) / HZ
        direction = (opponent[start] - incoming[start]) / gap[start]
        speed = np.dot(incoming[i] - incoming[start], direction) / seconds
        other = np.dot(opponent[start] - opponent[i], direction) / seconds
        if (
            require_set
            and np.linalg.norm(opponent[i] - opponent[start]) / seconds > 0.2
        ):
            return
        if speed > max(0.2, other) and speed + other > 0.2:
            return i, float(gap[i]), float(speed + other)


def out_bounce(events, court):
    """A pass sailing beyond the sideline is still playable until it touches down."""
    for event in events:
        if event["type"] == "bounce":
            x, y, z = event["position"]
            if abs(z - court.ball_radius) < .001 and out_of_bounds([x, y], court):
                return event["tick"]


def _motion(game, actor):
    n = game.t + 1
    motion = solve(
        game.actors[actor]["height"],
        game.floor.xy[:n, actor],
        game.floor.facing[:n, actor],
        game.ball[:n],
        game.hands[:n, actor],
        jump=game.floor.jump[:n, actor],
        phase=game.style[actor, 0],
        cadence=game.style[actor, 1],
        side=game.side,
        defender=blur(game.floor.defend[:n, actor], 56),
    )
    return motion


def grounded_soles(game, actor):
    """Each heel and toe retains its last grounded point during swing."""
    motion = _motion(game, actor)
    shoes = motion.joints[:, [J["l_toe"], J["r_toe"], J["l_heel"], J["r_heel"]]]
    contact = np.tile(motion.feet, (1, 2)) & (shoes[..., 2] < 0.025)
    previous = np.maximum.accumulate(np.arange(len(shoes))[:, None] * contact, axis=0)
    return shoes[previous, np.arange(4), :2]


def steps(game, actor):
    motion = _motion(game, actor)
    return motion.feet, motion.joints[:, [J["l_toe"], J["r_toe"]], :2]


def shot_points(game, release, actor):
    """Use last grounded soles for jump shots near the arc or corner stripe."""
    sign = 1 - 2 * (actor % 2)
    jump = game.floor.jump[: release + 1, actor]
    ground = np.flatnonzero(jump <= 0)
    takeoff = int(ground[-1]) if len(ground) else 0
    here = game.floor.xy[takeoff, actor]
    clearance = arc_distance(here, game.court, sign)
    # The shoe cannot reach a stripe farther than a leg plus a shoe away.
    if abs(clearance) > 0.67 * game.actors[actor]["height"]:
        return 3 if clearance > 0 else 2
    motion = _motion(game, actor)
    support = np.flatnonzero(motion.feet[: release + 1].any(axis=1))
    if not len(support):
        from .rules import Infeasible

        raise Infeasible("Cannot locate last plant before release")
    tick = support[-1]
    shoes = motion.joints[tick, [J["l_toe"], J["r_toe"], J["l_heel"], J["r_heel"]]]
    contact = shoes[np.tile(motion.feet[tick], 2) & (shoes[:, 2] < 0.025)]
    if not len(contact):
        from .rules import Infeasible

        raise Infeasible("Supporting sole absent at release")
    return 3 if all(game.court.three_line_distance(p, sign) > 0 for p in contact) else 2
