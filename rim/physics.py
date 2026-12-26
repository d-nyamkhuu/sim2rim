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


def _obstacle_offset(position, rim, ring):
    """Vector from the nearest point on the hoop centreline or board."""
    offset = position - rim
    if ring:
        flat = offset[..., :2]
        radius = np.linalg.norm(flat, axis=-1, keepdims=True)
        direction = np.where(radius < 1e-12, [1., 0.], flat/np.maximum(radius, 1e-12))
        flat -= (RING_RADIUS + .009)*direction
    else:
        offset[..., 0] -= np.copysign(.381, rim[0])
        offset[..., 1] -= np.clip(offset[..., 1], -.915, .915)
        offset[..., 2] -= np.clip(offset[..., 2], -.155, .915)
    return offset


def _first_hit(point, velocity, duration, rim):
    """Bracket contacts at sub-tick resolution, bisect to the sphere surface."""
    times = np.linspace(0., duration, int(np.ceil(duration*8))+1)
    samples = ballistic(point, velocity, times)
    hits = []
    for ring, radius in ((True, RADIUS+.009), (False, RADIUS)):
        offsets = _obstacle_offset(samples, rim, ring)
        inside = np.linalg.norm(offsets, axis=-1) < radius - 1e-9
        entries = np.flatnonzero(inside[1:] & ~inside[:-1])
        if not len(entries):
            continue
        k = entries[0]
        lo, hi = times[k:k+2]
        for _ in range(26):
            middle = (lo+hi)*.5
            offset = _obstacle_offset(ballistic(point, velocity, middle), rim, ring)
            if np.linalg.norm(offset) < radius:
                hi = middle
            else:
                lo = middle
        hits.append((lo, "rim_hit" if ring else "board_hit", offset/np.linalg.norm(offset)))
    return min(hits, default=(np.inf, None, None))


def shot(start, velocity, intervals, rim):
    """Resolve rim and board rebounds, net drag and subsequent floor bounces.

    Contact normals use the tube of the rim and rectangular board, including
    its edges. The net is a dissipative impulse below a made basket. Each
    impulse records the outgoing velocity at its fractional contact tick.
    """
    point, v, rim = (np.asarray(x, float) for x in (start, velocity, rim))
    if intervals < 0 or point[2] < RADIUS:
        raise ValueError("Invalid start of shot")
    path = np.empty((intervals+1, 3))
    events = []
    elapsed = 0.
    scored = net = grounded = False
    for _ in range(128):
        remaining = intervals-elapsed
        floor = downward_time(point[2], v[2], RADIUS)*HZ
        if point[2] == RADIUS and v[2] <= 0:
            floor = 0.
        dt, kind, normal = _first_hit(point, v, min(floor, remaining), rim)
        if floor < dt:
            dt, kind = floor, "bounce"
        if not grounded and not scored:
            crossing = downward_time(point[2], v[2], rim[2])*HZ
            if crossing <= min(remaining, dt)+1e-9:
                location = ballistic(point, v, crossing)
                if np.linalg.norm(location[:2]-rim[:2]) <= RING_RADIUS-RADIUS:
                    scored = True
                    events.append(dict(tick=int(np.ceil(elapsed+crossing-1e-9)), type="score"))
        if scored and not net:
            drag = downward_time(point[2], v[2], rim[2]-.17)*HZ
            if drag < dt:
                dt, kind = drag, "net"

        first = int(np.ceil(elapsed))
        end = int(np.floor(elapsed+min(remaining, dt)))
        path[first:end+1] = ballistic(point, v, np.arange(first, end+1)-elapsed)
        if dt > remaining:
            return Flight(path, events)
        point = ballistic(point, v, dt)
        v = v + _G*dt/HZ
        elapsed += dt
        if kind == "bounce":
            grounded = True
            point[2] = RADIUS
            v *= [.93, .93, -FLOOR_RESTITUTION]
            if v[2] < .1:
                v[:] = 0.
        elif kind == "net":
            net = True
            v *= [.18, .18, .7]
        else:
            restitution = .68 if kind == "rim_hit" else .76
            radial = np.dot(v, normal)*normal
            v = .95*(v-radial) - restitution*radial
        tick = int(np.ceil(elapsed))
        events.append(dict(type=kind, tick=tick, contact_tick=float(elapsed),
                           position=point.tolist(), velocity=v.tolist()))
        if kind == "bounce" and v[2] == 0:
            path[tick:] = point
            return Flight(path, events)
    raise ValueError("Too many repeated contacts during shot")
