"""Ball centre dynamics in metres. Free flight is independent of pose solving."""

from dataclasses import dataclass

import numpy as np

from .dimensions import COURTS
from .timeline import HZ

GRAVITY = 9.81
NBA = COURTS["nba"]
RADIUS = NBA.ball_radius
RING_RADIUS = NBA.rim_radius
FLOOR_RESTITUTION = .78
FLOOR_TANGENTIAL = .93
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


def flight(start, velocity, intervals, *, rim=None, court=NBA):
    """Pass or clean-arc probe, with floor and venue wall collisions."""
    return shot(start, velocity, intervals, rim, court=court, clean=True)


def bounce_aim(start, target, ticks, *, court=NBA):
    """Solve a one-bounce pass, catching on the rise.

    Bisect the impact time using the vertical endpoint residual. Then account
    for the loss of horizontal speed across the floor in the range equation.
    """
    if ticks <= 0 or min(start[2], target[2]) <= court.ball_radius:
        raise ValueError("Invalid bounce contacts")
    total = ticks / HZ
    lo, hi = 0., total
    for _ in range(48):
        before = (lo + hi) * .5
        after = total - before
        vz = (court.ball_radius - start[2]) / before + .5 * GRAVITY * before
        rebound = FLOOR_RESTITUTION * (GRAVITY * before - vz)
        height = court.ball_radius + after * (rebound - .5 * GRAVITY * after)
        if height > target[2]:
            lo = before
        else:
            hi = before
    if rebound < GRAVITY * after or abs(height - target[2]) > 1e-6:
        raise ValueError("No rising bounce reception")
    horizontal = np.subtract(target[:2], start[:2]) / (before + FLOOR_TANGENTIAL * after)
    return np.r_[horizontal, vz]


def _obstacle_offset(position, rim, ring, court):
    """Vector from the nearest point on the hoop centreline or board."""
    offset = position - rim
    if ring:
        flat = offset[..., :2]
        radius = np.linalg.norm(flat, axis=-1, keepdims=True)
        direction = np.where(radius < 1e-12, [1., 0.], flat/np.maximum(radius, 1e-12))
        flat -= (court.rim_radius + court.rim_tube)*direction
    else:
        # The surveyed X coordinate is the front face. Extrude away from
        # the playing surface. For fan boards project onto the nearest
        # perimeter segment only when outside the convex profile.
        side = np.copysign(1., rim[0])
        x = offset[..., 0]*side - court.setback
        offset[..., 0] = side*(x - np.clip(x, 0., court.backboard_thickness))
        yz = offset.reshape(-1, 3)[:, 1:]
        yz[:, 1] += court.rim_height
        if court.board_shape == "fan":
            # Always project scalar bisection probes, including points just
            # outside the surface. Their offsets determine the impulse normal.
            near = (np.ones(1, dtype=bool) if offset.ndim == 1 else
                    abs(offset[..., 0]).reshape(-1) <= court.ball_radius)
            outline = court.board_profile()
            edges = np.roll(outline, -1, axis=0)-outline
            delta = yz[near, None] - outline
            outside = np.any(edges[:, 0]*delta[:, :, 1] < edges[:, 1]*delta[:, :, 0], axis=1)
            u = np.sum(delta*edges, axis=-1)/np.sum(edges*edges, axis=-1)
            normal = delta - edges*np.clip(u, 0., 1.)[..., None]
            nearest = np.argmin(np.sum(normal*normal, axis=2), axis=1)
            yz[near] = normal[np.arange(len(nearest)), nearest]*outside[:, None]
        else:
            width = court.backboard_width / 2
            yz[:, 0] -= np.clip(yz[:, 0], -width, width)
            bottom = court.backboard_bottom
            yz[:, 1] -= np.clip(yz[:, 1], bottom, bottom + court.backboard_height)
    return offset


def _first_hit(point, velocity, duration, rim, court):
    """Bracket contacts at sub-tick resolution, bisect to the sphere surface."""
    hits = []
    for axis, extent in enumerate(court.walls):
        if velocity[axis]:
            wall = np.copysign(extent-court.ball_radius, velocity[axis])
            dt = (wall-point[axis])*HZ / velocity[axis]
            if -1e-8 <= dt <= duration:
                hits.append((max(0., dt), "wall_hit", -np.sign(wall)*np.eye(3)[axis]))
    if rim is None:
        return min(hits, key=lambda item: item[0], default=(np.inf, None, None))
    times = np.linspace(0., duration, int(np.ceil(duration*8))+1)
    samples = ballistic(point, velocity, times)
    for ring, radius in ((True, court.ball_radius+court.rim_tube), (False, court.ball_radius)):
        offsets = _obstacle_offset(samples, rim, ring, court)
        inside = np.linalg.norm(offsets, axis=-1) < radius - 1e-9
        entries = np.flatnonzero(inside[1:] & ~inside[:-1])
        if not len(entries):
            continue
        k = entries[0]
        lo, hi = times[k:k+2]
        for _ in range(26):
            middle = (lo+hi)*.5
            offset = _obstacle_offset(ballistic(point, velocity, middle), rim, ring, court)
            if np.linalg.norm(offset) < radius:
                hi = middle
            else:
                lo = middle
        hits.append((lo, "rim_hit" if ring else "board_hit", offset/np.linalg.norm(offset)))
    return min(hits, key=lambda item: item[0], default=(np.inf, None, None))


def shot(start, velocity, intervals, rim, *, court=NBA, clean=False):
    """Resolve rim and board rebounds, net drag and subsequent floor bounces.

    Contact normals use the tube of the rim and extruded board, including
    its edges. The net is a dissipative impulse below a made basket. Each
    impulse records the outgoing velocity at its fractional contact tick.
    """
    point, v = np.asarray(start, float), np.asarray(velocity, float)
    if rim is not None:
        rim = np.asarray(rim, float)
    if intervals < 0 or point[2] < court.ball_radius:
        raise ValueError("Invalid start of shot")
    path = np.empty((intervals+1, 3))
    events = []
    elapsed = 0.
    scored = net = grounded = False
    for _ in range(128):
        remaining = intervals-elapsed
        floor = downward_time(point[2], v[2], court.ball_radius)*HZ
        if point[2] == court.ball_radius and v[2] <= 0:
            floor = 0.
        dt, kind, normal = _first_hit(point, v, min(floor, remaining), rim, court)
        if floor < dt:
            dt, kind = floor, "bounce"
        if rim is not None and not grounded and not scored:
            crossing = downward_time(point[2], v[2], rim[2])*HZ
            if crossing <= min(remaining, dt)+1e-9:
                location = ballistic(point, v, crossing)
                if np.linalg.norm(location[:2]-rim[:2]) <= court.rim_radius-court.ball_radius:
                    scored = True
                    events.append(dict(tick=int(np.ceil(elapsed+crossing-1e-9)), type="score"))
        if scored and not net and not clean:
            drag = downward_time(point[2], v[2], rim[2]-.17)*HZ
            if drag < dt:
                dt, kind = drag, "net"

        first = int(np.ceil(elapsed))
        end = int(np.floor(elapsed+min(remaining, dt)))
        path[first:end+1] = ballistic(point, v, np.arange(first, end+1)-elapsed)
        if dt > remaining:
            return Flight(path, events)
        if clean and kind in ("board_hit", "rim_hit"):
            raise ValueError("Ring or board collision")
        point = ballistic(point, v, dt)
        v = v + _G*dt/HZ
        elapsed += dt
        incoming = v.copy()
        if kind == "bounce":
            normal = np.array([0., 0., 1.])
            grounded = True
            point[2] = court.ball_radius
            v *= [FLOOR_TANGENTIAL, FLOOR_TANGENTIAL, -FLOOR_RESTITUTION]
            if v[2] < .1:
                v[:] = 0.
        elif kind == "net":
            net = True
            v *= [.18, .18, .7]
        else:
            restitution = {"rim_hit": .68, "board_hit": .76, "wall_hit": .55}[kind]
            radial = np.dot(v, normal)*normal
            v = .95*(v-radial) - restitution*radial
        tick = int(np.ceil(elapsed))
        event = dict(type=kind, tick=tick, contact_tick=float(elapsed),
                     position=point.tolist(), velocity=v.tolist())
        if kind != "net":
            # Angular impulse r x m*dv divided by I = 2*m*r^2/3 for a
            # hollow sphere. The radial part of dv produces no torque.
            event["spin_delta"] = (-1.5/court.ball_radius*np.cross(normal, v-incoming)).tolist()
        events.append(event)
        if kind == "bounce" and v[2] == 0:
            path[tick:] = point
            return Flight(path, events)
    raise ValueError("Too many repeated contacts during shot")
