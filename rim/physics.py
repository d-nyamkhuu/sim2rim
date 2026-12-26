"""Ball centre dynamics in metres. Free flight is independent of pose solving."""

from dataclasses import dataclass

import numpy as np

from .timeline import HZ

GRAVITY = 9.81
RADIUS = 0.12
RING_RADIUS = 0.2286  # clear inside radius
FLOOR_RESTITUTION = .78
_G = np.array([0., 0., -GRAVITY])


def aim(start, target, ticks):
    """Velocity that intersects a proposed contact point after an integer interval."""
    if ticks <= 0:
        raise ValueError("The next contact must be after launch")
    time = ticks / HZ
    return (np.subtract(target, start) - .5 * _G * time**2) / time


def ballistic(start, velocity, ticks):
    """Evaluate arbitrary elapsed ticks directly, avoiding integration drift."""
    t = np.asanyarray(ticks)[..., None] / HZ
    return np.asarray(start) + np.asarray(velocity) * t + .5 * _G * t**2


def downward_time(height, vz, plane):
    """Positive downward crossing of a horizontal plane, in seconds."""
    discriminant = vz * vz + 2 * GRAVITY * (height - plane)
    if discriminant <= 0:
        return np.inf
    time = (vz + np.sqrt(discriminant)) / GRAVITY
    return time if time > 0 else np.inf


@dataclass
class Flight:
    positions: np.ndarray
    events: list[dict]


def flight(start, velocity, intervals, *, rim=None):
    """Generate launch through the last sample, inclusive.

    Event ticks are relative to launch. Floor contacts occur at the exact
    fractional time and are announced at the first tick at or after contact.
    The prototype admits clean shots only. Ring and board intersections reject
    an arc during planning, never redirect a committed shot.
    """
    point = np.asarray(start, float)
    v = np.array(velocity, float)
    if point[2] < RADIUS or intervals < 0:
        raise ValueError("Invalid start of flight")
    samples = np.arange(intervals + 1)
    path = ballistic(point, v, samples)
    events = []
    impact = downward_time(point[2], v[2], RADIUS) * HZ
    if point[2] == RADIUS and v[2] <= 0:
        impact = 0.

    if rim is not None:
        rim = np.asarray(rim)
        through = downward_time(point[2], v[2], rim[2]) * HZ
        # Conservative swept test. Over a subinterval of 1/8 tick a point
        # can move at most max_speed / (16 HZ) from the nearest sample.
        duration = min(impact, intervals)
        end_velocity = v + _G * duration / HZ
        pad = max(np.linalg.norm(v), np.linalg.norm(end_velocity)) / (16 * HZ)
        sweep = ballistic(point, v, np.linspace(0, duration, int(np.ceil(duration * 8)) + 1))
        dx, dy, dz = (sweep - rim).T
        ring = np.hypot(np.hypot(dx, dy) - (RING_RADIUS + .009), dz)
        # Simple rectangular board, .381 m behind hoop centre, normal to X.
        board = np.hypot(np.abs(dx - np.copysign(.381, rim[0])),
                         np.hypot(np.maximum(0, abs(dy) - .915),
                                  np.maximum(0, abs(dz - .38) - .535)))
        if np.min(ring) < RADIUS + .009 + pad or np.min(board) < RADIUS + pad:
            raise ValueError("Ring or board collision")
        if through <= duration + 1e-9:
            crossing = ballistic(point, v, through)
            if np.linalg.norm(crossing[:2] - rim[:2]) + RADIUS <= RING_RADIUS:
                events.append(dict(tick=int(np.ceil(through - 1e-9)), type="score"))

    elapsed = 0.
    while impact <= intervals:
        point = ballistic(point, v, impact - elapsed)
        point[2] = RADIUS
        v[2] = -FLOOR_RESTITUTION * (v[2] - GRAVITY * (impact - elapsed) / HZ)
        v[:2] *= .93
        tick = int(np.ceil(impact))
        if v[2] < .1:  # stop resolving sub-millimetre hops
            v[:] = 0
        events.append(dict(tick=tick, type="bounce", contact_tick=float(impact),
                           position=point.tolist(), velocity=v.tolist()))
        if v[2] == 0:
            path[tick:] = point
            break
        path[tick:] = ballistic(point, v, samples[tick:] - impact)
        elapsed = impact
        impact += 2 * v[2] * HZ / GRAVITY
    return Flight(path, events)


def bounce_aim(start, target, ticks):
    """Solve a one-bounce pass, catching on the rise.

    Bisect the impact time using the vertical endpoint residual. Then account
    for the loss of horizontal speed across the floor in the range equation.
    """
    if ticks <= 0 or min(start[2], target[2]) <= RADIUS:
        raise ValueError("Invalid bounce contacts")
    total = ticks / HZ
    lo, hi = 0., total
    for _ in range(48):
        before = (lo + hi) * .5
        after = total - before
        vz = (RADIUS - start[2]) / before + .5 * GRAVITY * before
        rebound = FLOOR_RESTITUTION * (GRAVITY * before - vz)
        height = RADIUS + after * (rebound - .5 * GRAVITY * after)
        if height > target[2]:
            lo = before
        else:
            hi = before
    if rebound < GRAVITY * after or abs(height - target[2]) > 1e-6:
        raise ValueError("No rising bounce reception")
    horizontal = np.subtract(target[:2], start[:2]) / (before + .93 * after)
    return np.r_[horizontal, vz]
