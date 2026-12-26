"""Predeclared starts and contact-conditioned movement proposals."""

from dataclasses import dataclass
import numpy as np

from .physics import GRAVITY
from .timeline import HZ, rng

SCENARIOS = ("layup", "stepback", "outlet")


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


def right(v):
    return np.stack((v[..., 1], -v[..., 0]), axis=-1)


def request(scenario="layup", seed=1, pace=1., hand="right"):
    """Independent development starts. Speed, build and pressure vary separately."""
    if scenario not in SCENARIOS or hand not in ("right", "left") or pace not in (1., 1.5):
        raise ValueError("Unknown scenario, hand or pace")
    sign = 1 if hand == "right" else -1
    speed = float(rng(seed, "approach").uniform(3.2, 4.7))
    gap = float(rng(seed, "pressure").uniform(.95, 1.35))
    players = []

    def add(role, xy, velocity, facing):
        i = len(players)
        reflect = np.array([1., sign])
        players.append(dict(id=i, team=int(i == 1), role=role,
                            height=float(rng(seed, f"height-{i}").uniform(1.82, 2.1)),
                            xy=(xy * reflect).tolist(), velocity=(velocity * reflect).tolist(),
                            facing=unit(facing * reflect).tolist()))

    if scenario == "layup":
        add("shooter", [7.8, -1.6], [speed, -.65], [1, -.2])
        add("defender", [8.6, -1.6 + gap], [2.3, -.1], [-.3, -1])
        add("passer", [8., 3.1], [0, 0], [.64, -1])
        windows = {"pass": [48, 85], "catch": [116, 158], "release": [179, 213]}
    elif scenario == "outlet":
        add("receiver", [-4., 3.4], [speed, -.7], [1, -.25])
        add("defender", [-4.9 - gap, 2.5], [3., -.4], [1, .2])
        add("passer", [-13.7, 1.], [0, 0], [1, .16])
        windows = {"pass": [42, 76], "catch": [180, 226]}
    else:
        add("shooter", [6.4, -1.35], [0, 0], [1, .22])
        add("defender", [6.4 + gap, -1.1], [-.35, 0], [-1, -.22])
        windows = dict(gather=[169, 211], release=[236, 273])
    owner = 0 if scenario == "stepback" else 2
    p = players[owner]
    facing = np.array(p["facing"])
    center = p["xy"] + (.4 if owner == 0 else .49)*facing
    if owner == 0:
        center += .24*sign*right(facing)
    # Event density changes. Initial speed, gravity and playback rate do not.
    windows = {name: [round(t / pace) for t in bounds] for name, bounds in windows.items()}
    return dict(scenario=scenario, seed=seed, hand=hand, pace=pace, actors=players,
                ticks={"layup": 360, "stepback": 456, "outlet": 276}[scenario], rim=[12.7254, 0, 3.048],
                ball=[*center.tolist(), p["height"]*(.48 if owner == 0 else .72)],
                ball_velocity=[0., 0., 0.], owner=owner, windows=windows)


def curve(t, knots):
    """Piecewise cubic Hermite. Knot velocities use metres per second."""
    ticks, points, velocities = map(np.asarray, zip(*knots))
    if np.any(np.diff(ticks) <= 0):
        raise ValueError("Not enough time between actions")
    t = np.clip(t, ticks[0], ticks[-1])
    i = np.clip(np.searchsorted(ticks, t) - 1, 0, len(ticks)-2)
    d = (ticks[i+1] - ticks[i])[:, None]
    u = (t - ticks[i])[:, None] / d
    w = u*u*(3-2*u)
    return ((1-w)*points[i] + w*points[i+1]
            + d/HZ*u*(1-u)*((1-u)*velocities[i] - u*velocities[i+1]))


def headings(t, keys):
    ticks, vectors = zip(*keys)
    x, y = np.asarray(vectors).T
    angles = np.unwrap(np.arctan2(y, x))
    a = curve(t, [(i, [angle], [0.]) for i, angle in zip(ticks, angles)])[:, 0]
    return np.stack([np.cos(a), np.sin(a)], axis=-1)


@dataclass
class Route:
    xy: np.ndarray
    facing: np.ndarray
    jump: np.ndarray


def routes(req, choice):
    """Plan relative to the requested rim. Keep horizontal momentum while airborne."""
    t = np.arange(req["ticks"])
    last = t[-1]
    p, d, *others = req["actors"]
    scenario = req["scenario"]
    side = 1 if req["hand"] == "right" else -1
    rim = np.array(req["rim"][:2])
    x, v = np.array(p["xy"]), np.array(p["velocity"])
    f = unit(rim - x)
    r = right(f) * side
    timing = choice["times"]
    jump = np.zeros(len(t))
    contest = jump.copy()
    step = choice["step"]
    events = []
    if scenario == "outlet":
        c = timing["catch"]
        run = f*np.clip(np.linalg.norm(v), 3.25, 4.65)
        receive = x + run*c/HZ + r*step
        xy = curve(t, [(0, x, v), (c, receive, run), (last, receive + run*(last-c)/HZ, run)])
        look = unit(np.asarray(others[0]["xy"]) - receive)
        facing = headings(t, [(0, p["facing"]), (c-55, f), (c-4, look + 1.35*r),
                              (min(c+47, last), f)])
        target, final_v = xy[-1] - f*1.3 - r*.8, run
        opposition = [(last, target, final_v)]
    else:
        release = timing["release"]
        takeoff = release - choice["rise"]
        airborne = choice["air"]
        land = takeoff + airborne
        if takeoff <= 0 or land >= last:
            raise ValueError("Landing outside clip")
        jump = np.maximum(0., .5*GRAVITY*(t-takeoff)*(land-t)/HZ**2)
        events.extend([dict(type="takeoff", actor=0, tick=takeoff),
                       dict(type="land", actor=0, tick=land)])
        zero = np.zeros(2)
        delay = choice["reaction"]
        challenge = takeoff + delay
        recover = land + delay - 8
        if recover >= last:
            raise ValueError("Defender landing outside clip")
        if scenario == "layup":
            c = timing["catch"]
            # Cut to the strong side. Approach the return pass with the
            # shoulders open to the wing, then turn to face the hoop.
            plant = rim - f*1.59 + r*(.81+step)
            launch_v = 1.85*f - .44*r
            gap = (takeoff-c) / HZ
            receive = plant - gap * (2.3*f - .56*r)
            approach = [(c, receive, 2.75*f - .68*r)]
            look = np.asarray(others[0]["xy"]) - receive
            turn = unit(look) + 1.15*f
            orient = [(max(1, c-8), turn), (takeoff+3, unit(rim-plant))]
            mark = plant + f*.53 - r*1.04
            # Land beside the hoop, leaving the downward scoring column clear.
            drift = .42*f - .1*r
            opposition = [(takeoff, mark, .98*f)]
            mark = mark + delay*.7*f/HZ
        else:
            gather = timing["gather"]
            plant = x - f*(1.06+step) + .25*r
            launch_v = -.26*f
            drive = x + .41*f + .2*r
            approach = [(gather-34, drive, zero), (gather, .55*plant+.45*drive, -3.35*f)]
            orient = [(gather-32, f+.27*r), (takeoff, f)]
            mark = plant + f*1.31 - r*.18
            drift = -.55*f
            opposition = [(gather-28, drive + f*1.03, zero)]
        end = mark + drift*(recover-challenge)/HZ
        opposition.extend([(challenge, mark, drift), (recover, end, drift),
                           (min(last, recover+48), end + drift*.15, zero)])
        touch = plant + launch_v*airborne/HZ
        recovery = min(last, land+55)
        xy = curve(t, [(0, x, v), *approach, (takeoff, plant, launch_v),
                       (land, touch, launch_v),
                       (recovery, touch + launch_v*(recovery-land)/HZ*.45, zero)])
        facing = headings(t, [(0, p["facing"]), *orient, (last, unit(rim - xy[-1]))])
        contest = np.maximum(0., .5*GRAVITY*(t-challenge)*(recover-t)/HZ**2)

    defender_xy = curve(t, [(0, d["xy"], d["velocity"]), *opposition])
    defender_facing = unit(xy - defender_xy)
    blend = np.minimum(1., t/38)[:, None]
    defender_facing = unit(defender_facing*blend + (1-blend)*d["facing"])
    group = [Route(xy, facing, jump), Route(defender_xy, defender_facing, contest)]
    if others:
        passer = others[0]
        send = timing["pass"]
        direction = unit(xy[timing["catch"]] - passer["xy"])
        step_out = np.array(passer["xy"]) + direction*.24
        track = curve(t, [(0, passer["xy"], passer["velocity"]),
                          (send, step_out, direction*.65),
                          (last, step_out + direction*.65, np.zeros(2))])
        turn = headings(t, [(0, passer["facing"]), (send-6, direction),
                            (last, xy[-1] - track[-1])])
        group.append(Route(track, turn, np.zeros(len(t))))
    return group, events


def proposals(req, attempts):
    """Low-discrepancy timing shifts, crossed with long and short final steps."""
    windows = req["windows"]
    stream = rng(req["seed"], "footwork")
    phase, style = stream.random(), stream.uniform(-.07, .07)
    for i in range(attempts):
        timing = {}
        for j, name in enumerate(sorted(windows)):
            a, b = windows[name]
            if a > b or a < 1 or b >= req["ticks"]:
                raise ValueError(f"Invalid {name} window")
            # A nominal proposal first, then offsets decorrelated across events.
            u = .5 + style if not i else (phase + i*(.618, .414, .732)[j % 3]) % 1
            timing[name] = int(round(a + u*(b-a)))
        yield dict(times=timing, phase=float((phase+i*.38) % 1),
                   cadence=float(stream.uniform(.94, 1.09)), step=[0., -.19, .17][i % 3],
                   rise=int(stream.integers(19, 27)), air=int(stream.integers(57, 69)),
                   reaction=int(stream.integers(10, 22)))
