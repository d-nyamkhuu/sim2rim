"""Dead-ball court choreography and transitions back to the live game."""

import numpy as np

from .routes import curve, headings, unit
from .vocabulary import Infeasible
from .timeline import HZ, rng


def _walk(g, actor, stop, goal, look, wait=0):
    """Enter a walk after a short stagger, turn to face the final activity."""
    t = g.t
    x = g.xy[actor].copy()
    v = g.floor.velocity[actor]
    destination = np.asarray(goal)
    face = unit(np.asarray(look) - destination)
    f = g.floor.facing[t, actor]
    if np.linalg.norm(face) < 0.1:
        face = f
    knots = [(t, x, v)]
    if wait:
        knots.append((t + wait, x + v * wait / (3 * HZ), np.zeros(2)))
    knots.append((stop, destination, np.zeros(2)))
    ticks = np.arange(t, stop + 1)
    basis = [(t, f)]
    if np.linalg.norm(destination - x) > 0.4 and stop - t > 66:
        travel = unit(destination - x)
        basis.extend([(t + 30, travel), (stop - 33, travel)])
    basis.append((stop, face))
    g.floor.xy[ticks, actor] = curve(ticks, knots)
    g.floor.facing[ticks, actor] = headings(ticks, basis)
    g.floor.locked[actor] = stop


def _bench_frame(g, xy):
    """Keep X in attacking coordinates and benches on the venue's +Y sideline."""
    return np.asarray(xy) * [1, g.meta.get("attack_sign", 1)]


def _bench(g):
    targets = []
    for actor in range(10):
        sign = 2 * (actor % 2) - 1
        center = np.array([sign * 5.85, g.court.width / 2 + 0.74])
        angle = (actor // 2 - 2) * 0.82
        targets.append((_bench_frame(g, center + 1.34 * np.array([sign * np.sin(angle), -np.cos(angle)])), _bench_frame(g, center)))
    return targets


def _clear_paths(paths):
    """Separate crossing routes before locking the movement and any held grip.

    Each closest approach induces a smooth sidestep with zero endpoint
    displacement and velocity. Keep the fixed handoff and greeting spots.
    """
    i, j = np.triu_indices(paths.shape[1], 1)
    steps = np.arange(len(paths))
    for attempt in range(41):
        delta = paths[:, i] - paths[:, j]
        squared = np.einsum("tij,tij->ti", delta, delta)
        k, pair = np.unravel_index(squared.argmin(), squared.shape)
        d = np.sqrt(squared[k, pair])
        if d >= 0.77:
            return
        if k in (0, len(paths) - 1) or attempt == 40:
            raise Infeasible(f"Phase route conflict between actors {i[pair]} and {j[pair]}")
        direction = delta[k, pair] / d if d > 0.001 else np.array([1.0, 0.0])
        width = np.where(steps <= k, min(k, 108), min(len(paths) - 1 - k, 108))
        bump = 0.5 * (1.0 + np.cos(np.pi * np.minimum(1.0, abs(steps - k) / width)))
        shift = 0.5 * (0.84 - d) * bump[:, None] * direction
        paths[:, i[pair]] += shift
        paths[:, j[pair]] -= shift


def _wait(g, stop, paused=True):
    t = g.t
    _clear_paths(g.floor.xy[t : stop + 1, :11])
    g.hold(stop - t, paused=paused)
    if paused:
        g.floor.defend[t : stop + 1] = 0.0


def _take_ball(g, disperse=False):
    """Give the center official a chest pass. This is a dead-ball exchange."""
    who = g.handler
    length = 180
    for actor in range(10):
        dest = g.xy[actor]
        look = g.xy[10]
        if disperse and actor != who:
            spot, _ = _bench(g)[actor]
            dest = dest + unit(spot - dest) * (0.14 + 0.18 * (actor % 4))
            look = spot if actor % 3 else g.xy[who]
        _walk(g, actor, g.t + length, dest, look)
    _walk(g, 10, g.t + length, g.xy[10], g.xy[who])
    at = g.t
    g.pass_to(10, inbound=True)
    g.floor.defend[at : g.t + 1] = 0.0


def _gather(g, until, stagger=False):
    stream = rng(g.seed, "bench_arrivals")
    for actor, (spot, center) in enumerate(_bench(g)):
        delay, early = actor % 4 * 5, 0
        if stagger:
            # Shorter routes allow time for a reaction before setting off.
            distance = np.linalg.norm(g.xy[actor] - spot)
            spare = int(np.clip(until - g.t - 57 * distance, 6, 145))
            delay = int(stream.integers(0, spare // 2))
            early = int(stream.integers(spare // 3, spare - delay))
        arrive = until - early
        _walk(g, actor, arrive, spot, center, delay)
        if early:
            g.floor.xy[arrive : until + 1, actor] = spot
            g.floor.facing[arrive : until + 1, actor] = g.floor.facing[arrive, actor]
            g.floor.locked[actor] = until
    _walk(g, 10, until, _bench_frame(g, [0.0, g.court.width / 2 + 0.25]), [0.0, 0.0])
    _wait(g, until)


def _return(g, team):
    stop = g.t + 327
    # The passer stays outside. Send a receiver to the wing, a player
    # toward the corner and a pair across the lane to space the restart.
    spots = [
        [-2.95, g.court.width / 2 + 0.50],
        [0.64, 5.72],
        [-2.42, 4.33],
        [1.29, 2.61],
        [-4.65, 2.23],
        [4.40, 1.50],
        [-6.73, 4.01],
        [6.21, 3.78],
        [-8.23, 1.40],
        [7.79, 1.04],
    ]
    for actor, spot in enumerate(spots):
        heading = spots[team] if actor != team else spots[team + 2]
        _walk(g, actor, stop, _bench_frame(g, spot), _bench_frame(g, heading), wait=(actor * 17) % 45)
    _walk(g, 10, stop, g.xy[10], _bench_frame(g, spots[team]))
    _wait(g, stop)
    if g.t >= g.end:
        return
    for actor in (10, team, team + 2):
        _walk(g, actor, g.t + 165, g.xy[actor], g.xy[team if actor != team else team + 2])
    g.pass_to(team, inbound=True)
    g.event("inbound", team, target=team + 2, sideline=True)
    g.pass_to(team + 2, inbound=True)
    g.drives = g.passes = 0
    g.previous = -1
    g.event("possession", team=team, number=g.possession)


def _recess(g, start):
    stream = rng(g.seed, "huddle")
    xy = g.xy.copy()
    xy[10] = _bench_frame(g, [0.0, g.court.width / 2 + 0.45])
    if start == "break":
        for j, (spot, _) in enumerate(_bench(g)):
            xy[j] = spot
        xy[6] += _bench_frame(g, [0.34, -2.8])
        xy[9] += _bench_frame(g, [-0.1, -3.4])
        g.set_start(xy, 10)
        g.event(
            "break",
            actor=-1,
            kind=str(stream.choice(["halftime", "quarter_break"])),
        )
        _gather(g, 162)
    else:
        # Start in motion with defenders facing the ball, spread across
        # both lanes. Leave a lane from the guard to the sideline official.
        xy[:10] = _bench_frame(
            g,
            [
                [-2.55, 4.8],
                [-0.75, 4.3],
                [-3.6, 2.35],
                [3.28, 3.45],
                [-5.2, 3.42],
                [4.8, 2.3],
                [-6.7, 1.95],
                [5.95, 3.95],
                [-8.65, 4.7],
                [8.3, 2.7],
            ],
        )
        xy[:10] += stream.uniform(-0.10, 0.10, (10, 2))
        g.set_start(xy, 0)
        ticks = 2 * (15 + round(47.0 / np.sqrt(g.pace)))
        for actor in range(11):
            dest = xy[actor].copy()
            look = xy[0]
            if actor == 0:
                dest += _bench_frame(g, [1.0, 0.24])
                look = xy[1]
            elif actor == 1:
                dest += _bench_frame(g, [0.75, 0.57])
            elif actor != 10:
                dest += stream.uniform(-0.29, 0.29, 2)
            _walk(g, actor, ticks, dest, look)
        _clear_paths(g.floor.xy[: ticks + 1, :11])
        g.drive(g.floor.xy[ticks, 0], cycles=2)
        g.event("whistle", 10, kind="timeout")
        g.event("timeout", team=0)
        _take_ball(g, disperse=True)
        _gather(g, g.t + 383, stagger=True)
    until = g.t + int(stream.integers(145, 224))
    for actor, (spot, center) in enumerate(_bench(g)):
        _walk(g, actor, until, spot + stream.uniform(-0.07, 0.07, 2), center)
    _walk(g, 10, until, g.xy[10], [0.0, 0.0])
    begin = g.t
    _wait(g, until)
    # A few players catch their breath while the others stay upright.
    resting = rng(g.seed, "resting")
    for team in range(2):
        actor = 2 * int(resting.integers(1, 5)) + team
        start_tick = begin + int(resting.integers(2, 25))
        stop_tick = until - int(resting.integers(3, 17))
        g.floor.defend[start_tick:stop_tick, actor] = 0.76
        g.event("action", actor, start_tick, kind="hands_on_knees", end_tick=stop_tick)
    if g.t < g.end:
        g.event("timeout_end" if start == "timeout" else "period_start", actor=-1, team=0)
        _return(g, 0)


def _buzzer(g, start):
    xy = g.xy.copy()
    for actor in range(10):
        side = 1 if actor % 2 else -1
        xy[actor] = [side * (3.25 + 0.24 * (actor // 2)), (actor // 2 - 2) * 1.68]
    xy[10] = [0.0, -5.4]
    g.set_start(xy, 0)
    ticks = 2 * (15 + round(47.0 / np.sqrt(g.pace)))
    g.game_clock = ticks / HZ
    for actor in range(11):
        dest = xy[actor] + ([1.0, 0.0] if not actor else [0.0, 0.0])
        _walk(g, actor, ticks, dest, [0.0, 0.0])
    g.drive(xy[0] + [1.0, 0.0], 2)
    g.game_clock = 0.0
    g.event("buzzer", actor=-1, kind=start)
    g.event("whistle", actor=10, kind=start)
    g.event(start, actor=-1, buzzer=True)
    _take_ball(g)
    if start == "game_end":
        ready = g.t + 224
        until = ready + 153
        pairs = []
        for i in range(5):
            y = (i - 2) * 1.68
            for actor, sign in ((i * 2, -1), (i * 2 + 1, 1)):
                _walk(g, actor, ready, [sign * 0.455, y], [0.0, y], i * 5)
            pairs.append((i * 2, i * 2 + 1))
        _walk(g, 10, ready, g.xy[10], [0.0, 0.0])
        _wait(g, ready)
        for a, b in pairs:
            _walk(g, a, until, g.xy[a], g.xy[b])
            _walk(g, b, until, g.xy[b], g.xy[a])
            g.event("handshake", actor=a, target=b, tick=ready + 44 + (a // 2) * 9)
        _walk(g, 10, until, g.xy[10], [0.0, 0.0])
        _wait(g, until)
    if g.t < g.end:
        _gather(g, g.t + 480)
        if g.t < g.end:
            for j, (spot, center) in enumerate(_bench(g)):
                _walk(g, j, g.end, spot, center)
            _walk(g, 10, g.end, g.xy[10], [0.0, 0.0])
            _wait(g, g.end)


def walk_on(g, formation):
    """Open at the two benches with the official carrying the game ball."""
    starters = formation.copy()
    for j, (spot, _) in enumerate(_bench(g)):
        starters[j] = spot
    starters[10] = _bench_frame(g, [0.0, g.court.width / 2 + 0.22])
    starters[11] = _bench_frame(g, [-2.0, g.court.width / 2 + 0.7])
    g.set_start(starters, 10)
    g.event("period_start", actor=-1, period=1)
    for actor in range(11):
        _walk(g, actor, 425, formation[actor], [0.0, 0.0], (actor % 4) * 6)
    _wait(g, 425)


def opening(g, start):
    if start in ("timeout", "break"):
        _recess(g, start)
    elif start in ("period_end", "game_end"):
        _buzzer(g, start)
    else:
        raise ValueError(f"Unexpected phase {start}")
