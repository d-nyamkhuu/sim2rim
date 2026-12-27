"""World-space angular motion shared by the native and production viewers."""

import math

import numpy as np

from .timeline import HZ


def launch_spin(event):
    """Approximate release spin in radians per second from the delivery."""
    x, y, _ = event["velocity"]
    speed = math.hypot(x, y)
    axis = np.array([y, -x, 0.]) / max(1., speed)
    if event["type"] == "release":
        # Longer jumpshots carry more backspin than touch finishes.
        rate = min(18., 8. + 1.1 * speed)
        if event.get("kind") in ("dunk", "alley_oop"):
            rate = 2.
    elif event["type"] == "dribble":
        rate = -min(6., 1.5 + .7 * speed)
    else:
        rate = -min(9., 3. + .4 * speed)
    return rate * axis


def _advance(q, omega, ticks):
    """Integrate an exponentially decaying angular rate over a tick fraction."""
    dt = ticks / HZ
    decay = math.exp(-.02*dt)
    speed = math.sqrt(omega @ omega)
    if not speed or not dt:
        return q, omega
    half = speed * (1.-decay) / .04
    x, y, z = omega * (math.sin(half) / speed)
    a, b, c, d = q
    # World angular velocity left-multiplies the current orientation.
    q = math.cos(half)*q + [
        -x*b-y*c-z*d, x*a+y*d-z*c, y*a+z*b-x*d, z*a+x*c-y*b,
    ]
    return q, omega*decay


def rotation_track(replay):
    """Return scalar-first unit quaternions and angular velocities at 120 Hz.

    Impulses are applied at the fractional impact, before the sample at
    which the contact is announced. A release recorded with hand support
    still owns the next interval. A catch stops further free rotation.
    """
    q = np.empty((len(replay), 4))
    rates = np.empty((len(replay), 3))
    supported = replay.hands.any((1, 2))
    cuts = set(replay.meta.get("cuts", []))
    actions = {}
    for event in replay.events:
        if "velocity" in event:
            actions.setdefault(event["tick"], []).append(event)
    orientation = np.array([1., 0., 0., 0.])
    omega = np.zeros(3)
    free = False
    for k in range(len(replay)):
        before = k-1
        if k == 0 or k in cuts:
            orientation = np.array([1., 0., 0., 0.])
            omega = np.zeros(3)
            free = False
            before = k
        released = False
        for event in actions.get(k, ()):
            contact = min(k, max(before, event.get("contact_tick", k)))
            orientation, omega = _advance(orientation, omega, contact-before)
            before = contact
            if event["type"] == "net":
                omega *= .6
            elif event["type"] in ("bounce", "rim_hit", "board_hit", "wall_hit"):
                omega += event.get("spin_delta", [0., 0., 0.])
                if not any(event["velocity"]):
                    omega[:] = 0.
            else:
                omega = launch_spin(event)
                released = True
            free = True
        orientation, omega = _advance(orientation, omega, k-before)
        if supported[k] and not released:
            omega = np.zeros(3)
            free = False
        elif not free and k+1 < len(replay) and k+1 not in cuts:
            # Older archives can start mid-flight without a launch event.
            omega = launch_spin(dict(type="release", velocity=(replay.ball[k+1]-replay.ball[k])*HZ))
            free = True
        q[k] = orientation
        rates[k] = omega
    return q, rates


def matrices(quaternions):
    w, x, y, z = quaternions.T
    return np.stack((1-2*(y*y+z*z), 2*(x*y-w*z), 2*(x*z+w*y),
                     2*(x*y+w*z), 1-2*(x*x+z*z), 2*(y*z-w*x),
                     2*(x*z-w*y), 2*(y*z+w*x), 1-2*(x*x+y*y)), axis=-1).reshape(-1, 3, 3)
