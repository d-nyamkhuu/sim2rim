"""Half-court reads in metres and seconds. IDs alternate home and away."""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from .routes import right, unit
from .timeline import HZ


DEFENSES = ("man", "switch", "press", "trap", "zone_23", "zone_32")


def sides(handler):
    """Return the ball side first. Officials 10-12 are never eligible."""
    return np.arange(handler % 2, 10, 2), np.arange(1-handler % 2, 10, 2)


def distance(a, b):
    return np.linalg.norm(a-b, axis=-1)


def pass_timing(start, finish, pace, *, contested=False, bounce=False, skip=False):
    """Return preparation ticks, flight ticks and the committed skip flag."""
    across = start[1]*finish[1] < 0 and abs(start[1]-finish[1]) >= 8.
    skip = bool(skip or (contested and across and not bounce))
    seconds = float(distance(start, finish))/(11.5 if skip else 12.8)
    return round(42/pace), round(HZ*np.clip(seconds, .29, 1.25)), skip


def shot_ticks(pace):
    return round(69/np.sqrt(pace))


def clearance(start, finish, opponents):
    """Narrowest open radius along a finite lane, excluding its endpoints."""
    span = finish - start
    u = np.clip((opponents-start) @ span / max(.001, span @ span), .06, .94)
    return float(distance(opponents, start + u[:, None]*span).min())


@dataclass(frozen=True)
class Read:
    action: str
    target: int
    goal: tuple[float, float]
    value: float
    space: float
    lane: float

    def record(self):
        return asdict(self)


def evaluate(xy, velocity, handler, hoop, clock, fatigue, stream, *,
             passes=0, previous=-1, drives=0, pace=1.):
    """Rank the shot, two driving seams and each teammate's projected catch.

    A possession remembers who just passed, and how long the ball has been
    moving. The late-clock reserve includes preparation and release time.
    """
    home, away = sides(handler)
    here = xy[handler]
    front = unit(hoop - here)
    span = float(distance(hoop, here))
    markers = xy[away] + .14*velocity[away]
    open_space = float(distance(markers, here).min())
    pressure = float(np.clip(1.9-open_space, 0., 1.))
    urgency = max(0., 1. - clock/5.)
    options = []

    def offer(action, target, goal, value, space, lane):
        noise = stream.normal(0, .12)
        options.append(Read(action, int(target), tuple(map(float, goal)),
                            float(value + noise), float(space), float(lane)))

    # A clean catch outside the arc can be preferable to a crowded runner.
    close = max(0., 1.-span/4.)
    range_cost = .67 * max(0., span-7.7)
    shot = (.55 + 1.04*close + .57*(1.-pressure) - range_cost
            - .25*fatigue[handler] + .15*passes + .085*drives + 1.6*urgency)
    offer("shoot", handler, hoop, shot, open_space, open_space)
    # Budget the actual two-cycle drive and reserve the launch interval.
    # Rounding to ticks prevents floating point clock drift at the buzzer.
    remaining = round(clock*HZ) - shot_ticks(pace)
    if remaining <= 2*(15+round(47/np.sqrt(pace))):
        return options

    # A recovery behind the board needs a change of angle before the
    # next attempt. Move around it toward the nearest open shoulder.
    if np.sign(hoop[0])*(here[0]-hoop[0]) > -.45 and abs(here[1]) < 2.2:
        for side in (-1, 1):
            goal = hoop + np.array([-2.25*np.sign(hoop[0]), side*2.45])
            lane = clearance(here, goal, markers)
            same_side = .62*(side*here[1] > 0.)
            offer("drive", handler, goal, 2.6+same_side+.35*lane, open_space, lane)
    for sign in (-1, 1):
        depth = min(4.8, max(0., span-.95))
        goal = here + depth*front + sign*right(front)*min(.45*depth, 1.6)
        lane = clearance(here, goal, markers)
        drive = (.46 + .48*min(lane, 1.7) + .49*(span > 8.)
                 - .23*drives - .31*fatigue[handler] - .8*close - .6*urgency)
        offer("drive", handler, goal, drive, open_space, lane)

    for mate in home[home != handler]:
        prep, flight, _ = pass_timing(here, xy[mate], pace, contested=True)
        if remaining <= prep + flight:
            continue
        reach = distance(xy[mate], here)
        lead = min(.55, reach/16.)
        goal = xy[mate] + lead*velocity[mate]
        space = distance(markers, goal).min()
        lane = clearance(here, goal, markers)
        gain = span - distance(goal, hoop)
        # A defender with time to step into the lane greatly devalues the pass.
        value = (.20 + .32*min(2.6, space) + .36*pressure + .12*np.clip(gain, -3., 6.)
                 + .21*min(lane, 1.4) - 1.7*max(0., .85-lane)
                 - .065*max(0., reach-10.) - .16*passes - .34*(mate == previous)
                 - .1*fatigue[mate] - .58*urgency - .36*(reach < 1.6))
        offer("pass", mate, goal, value, space, lane)
    return sorted(options, key=lambda read: read.value, reverse=True)
