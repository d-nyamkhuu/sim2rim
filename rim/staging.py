"""Opening formations, restarts, and half-court sets for the live game."""

import numpy as np

from .physics import GRAVITY, aim, ballistic
from .routes import curve, unit
from .rules import PHASES, SETS, Infeasible
from .timeline import HZ


def route(game, actor, ticks, to, look=None, *, velocity=(0, 0)):
    """Reserve one player's floor route during a choreographed interaction."""
    floor = game.floor
    t = floor.t
    sl = slice(t, t + ticks + 1)
    start = floor.xy[t, actor]
    xy = curve(
        np.arange(ticks + 1), [(0, start, floor.velocity[actor]), (ticks, to, velocity)]
    )
    floor.xy[sl, actor] = xy
    target = np.asarray(look) if look is not None else game.rim()[:2]
    floor.facing[sl, actor] = unit(target - xy)
    floor.locked[actor] = t + ticks


def formation(game, **changes):
    xy = game.floor.xy[0].copy()
    for label, point in changes.items():
        xy[int(label[1:])] = point
    game.set_start(xy, 0)


def stopped_shot(game, kind, *, restart=True):
    """Shoot and recover a dead-clock ball without charging live time."""
    old_len = len(game.clocks)
    clock, shot = game.game_clock, game.shot_clock
    game.shot(kind, make=True, restart=restart)
    for entry in game.clocks[old_len:]:
        entry.update(game=clock, shot=shot, paused=True)
    game.game_clock = clock
    if not restart:
        game.shot_clock = shot


def _phase(game, start):
    if start == "pregame_warmup":
        formation(game, p0=(8.0, -2.0), p1=(-8.0, 2.0))
        for j in range(1, 10):
            target = np.array([9.0, 0.0]) * (1 - 2 * (j % 2))
            if j % 2:
                game.floor.xy[0, j] = -game.floor.xy[0, j - 1]
            route(
                game,
                j,
                min(game.end + 1, HZ * 5),
                game.floor.xy[0, j] * 0.8 + target * 0.2,
                target,
            )
        game.event("warmup")
        while game.t < game.end:
            stopped_shot(game, "jumper", restart=False)
            if game.t < game.end:
                game.hold(
                    min(100, game.end - game.t), goal=np.array([8.0, -2.0]), paused=True
                )
        for e in game.events:
            if e["type"] == "score":
                e.update(type="practice_basket")
                for key in ("score", "outcome", "points"):
                    e.pop(key, None)
        game.score = [0, 0]
        return
    if start in ("period_end", "game_end"):
        game.game_clock = 1.0
        game.hold(HZ)
        game.event("buzzer", actor=-1, kind=start)
    else:
        game.event("whistle", actor=10, kind=start)
    if game.floor.t >= game.end:
        return
    ticks = game.end - game.floor.t
    for j in range(10):
        side = 1 - 2 * (j % 2)
        if start == "game_end":
            target = np.array([0.0, 1.28 * (j // 2 - 2)])
            point = target - np.array([side * 0.56, 0.0])
        else:
            target = np.array([-side * 5.0, game.court.width / 2 + 1.0])
            if start == "timeout":
                theta = 2 * np.pi * (j // 2) / 5.0
                point = target + 1.2 * np.array([np.cos(theta), np.sin(theta)])
            else:
                point = target + [1.25 * (j // 2 - 2), 0.65]
        here = game.floor.xy[game.floor.t, j]
        travel = max(1.0, 1.5 * np.linalg.norm(here - point) * HZ / 4.0)
        route(game, j, ticks, here + min(1.0, ticks / travel) * (point - here), target)
    game.event(start, actor=-1)
    game.hold(ticks, paused=True)


def _tip(game, start):
    """Toss from the centre official to two jumpers, tip down to the guard."""
    xy = np.zeros((13, 2))
    xy[:10:2] = [[-3.0, -1.0], [-1.7, 3.0], [2.0, 3.0], [1.0, -3.0], [-0.54, 0]]
    xy[1:10:2] = -xy[:10:2]
    xy[10:] = [[0, -0.66], [-4, 8.0], [4, -8.0]]
    game.set_start(xy, 10)
    game.event(start, actor=10)
    toss = 46 if start == "jump_ball" else 100
    tip = toss + 70
    catch = tip + 44
    for j in range(10):
        route(game, j, catch, xy[j], (0.0, 0.0))
    route(game, 10, toss, xy[10], (0.0, 0.0))
    game.hold(toss, paused=True)
    game.advance(catch, xy[10], "inbound", paused=True)
    for j, air in ((8, 89), (9, 76)):
        dt = (np.arange(catch + 1) - tip + air / 2) / HZ
        game.floor.jump[: catch + 1, j] = np.maximum(
            0.0, 0.5 * GRAVITY * dt * (air / HZ - dt)
        )
    reach = game.actors[8]["height"] * 1.08 + game.floor.jump[tip, 8]
    target = np.array([-0.14, 0, reach])
    goal = np.r_[xy[0] + unit(-xy[0]) * 0.46, 1.41]
    launch = np.array([0.0, -0.18, 1.75])
    arm = np.linspace(0.0, 1.0, 17)[:, None]
    game.ball[toss - 16 : toss + 1] += arm * (launch - game.ball[toss])
    game.owner[toss:catch] = -1
    game.hands[toss + 1 : catch] = False
    for a, b, p, q, action, who in (
        (toss, tip, launch, target, "pass", 10),
        (tip, catch, target, goal, "tip", 8),
    ):
        v = aim(p, q, b - a)
        game.ball[a : b + 1] = ballistic(p, v, np.arange(b - a + 1))
        game.event(action, actor=who, tick=a, kind="jump_ball", velocity=v.tolist())
    game.hands[tip, 8, 1] = True
    game.targets[tip, 8, 1] = target + [0.0, -0.06, -0.104]
    game.give(0)
    game.hands[catch, 0] = True
    game.event("catch", actor=0)


def free_throw(game):
    key = game.court.length / 2 - game.court.free_throw
    formation(
        game,
        p0=(key - 0.32, 0),
        p1=(12.0, 2.94),
        p2=(10.8, 2.94),
        p3=(12.0, -2.94),
        p4=(10.8, -2.94),
        p5=(9.55, 2.94),
        p6=(4.0, -4.0),
        p7=(9.55, -2.94),
        p8=(4.0, 4.0),
        p9=(4.0, 0.0),
    )
    for j in range(1, 10):
        route(game, j, 140, game.floor.xy[0, j], game.rim()[:2])
    game.event("free_throw")
    game.hold(62, paused=True)
    stopped_shot(game, "free_throw")


def _set(game, start):
    if start in ("pnr", "pindown", "horns_split"):
        formation(
            game,
            p0=(5.0, 0.0),
            p1=(6.1, 0.48),
            p8=(6.8, 1.55),
            p6=(7.7, -2.1),
            p2=(7.0, 5.0),
            p3=(7.7, 4.1),
        )
        if start == "pindown":
            formation(game, p8=(7.3, 3.45), p2=(10.0, 4.7), p3=(9.05, 4.0))
            route(game, 8, 132, [7.3, 3.45], (6.0, 5.0))
            route(game, 2, 132, [5.85, 4.55], (5.0, 0.0))
            game.hold(125)
            game.event("screen", actor=8, kind=start)
            game.pass_to(2)
        elif start == "horns_split":
            formation(game, p8=(8.15, 2.25), p6=(8.15, -2.25))
            game.pass_to(8)
            route(game, 0, 124, [9.0, -0.48], (8.15, 2.25))
            route(game, 6, 124, [6.0, 1.0], (8.15, 2.25))
            game.event("cut", actor=0, kind=start)
            game.hold(112)
            game.pass_to(0, bounce=True)
        else:
            route(game, 8, 92, [6.05, 1.42], [5.0, 2.0])
            game.hold(86)
            game.event("screen", actor=8, kind=start)
            route(game, 8, 161, [10.0, 1.0], (6.5, 2.0))
            game.drive(np.array([6.8, 2.3]), cycles=2)
            game.pass_to(8)
    elif start == "dho":
        formation(game, p0=(6.0, 1.0), p2=(5.8, 4.1), p1=(7.1, -0.12))
        route(game, 2, 96, [6.0, 1.96], [6.0, 1.0])
        route(game, 0, 96, [6.0, 1.0], [6.0, 2.0])
        game.hold(94)
        game.ball[78:95] += np.linspace(0.0, 1.0, 17)[:, None] * np.array(
            [0.0, 0.09, 0.0]
        )
        game.event("pass", kind="handoff", target=2)
        game.owner[94] = -1
        game.advance(95, game.xy[0], "pass", target=2)
        game.ball[95] = game.ball[94]
        game.give(2)
        game.event("catch")
        game.event("handoff", kind="dho")
    elif start == "post_iso":
        formation(game, p8=(10.55, -2.1), p9=(11.52, -1.92), p0=(6.8, -4.0))
        game.pass_to(8)
        game.event("post_up")
        game.drive(np.array([11.35, -1.65]), cycles=1)
    elif start == "drive_kick":
        game.drive(np.array([8.4, 0.75]), cycles=3)
        game.pass_to(4)
    elif start == "zone_offense":
        game.floor.defense = "zone_23"
        game.pass_to(2)
        game.pass_to(6)
    elif start == "fullcourt_press":
        game.floor.defense = "press"
        game.set_start(
            game.floor.xy[0] - np.array([[15.0, 0.0]] * 10 + [[0.0, 0.0]] * 3), 0
        )
        game.pass_to(2)
        game.drive(np.array([-2.0, 3.0]), cycles=3)


def finish(game, outcome):
    if not outcome:
        return
    verb, kind = outcome.split("_")
    if kind not in ("jumper", "layup", "three"):
        raise ValueError(f"Unexpected finish {kind}")
    rim = game.rim()[:2]
    direction = unit(rim)
    depth = {"jumper": 4.4, "layup": 1.55, "three": game.court.arc + 0.89}[kind]
    goal = rim - depth * direction + [0.0, 0.64]
    if not game.floor.t:
        formation(game, p0=goal, p1=goal + [0.5, -1.35])
    else:
        here = game.floor.xy[game.floor.t, game.handler]
        # Brake at the shooting spot. A steering goal alone can be missed
        # under pressure or overshot before the shooter's last plant.
        cycle = 15 + round(47.0 / np.sqrt(game.pace))
        distance = np.linalg.norm(here - goal)
        count = max(1, int(np.ceil(1.5 * distance * HZ / (5.6 * cycle))))
        route(game, game.handler, count * cycle, goal)
        game.drive(goal, cycles=count)
    if game.floor.t < game.end:
        first = len(game.events)
        game.shot(kind, make=verb == "make")
        if not any(e.get("outcome") == outcome for e in game.events[first:]):
            raise Infeasible(f"Could not reach a legal {kind} release")


def opening(game, start, outcome):
    if start in PHASES and start != "tipoff":
        if outcome:
            raise ValueError(f"{start} does not accept a possession outcome")
        return _phase(game, start)
    if start == "free_throw":
        if outcome:
            raise ValueError("Free throws have no field goal outcome")
        return free_throw(game)
    if start in ("jump_ball", "tipoff"):
        _tip(game, start)
    elif start == "inbound":
        formation(game, p0=(4.0, game.side * (game.court.width / 2 + 0.41)))
        route(game, 0, 46, game.xy[0], game.xy[2])
        game.event("inbound")
        game.pass_to(2, bounce=True, inbound=True)
    elif start == "transition":
        xy = game.floor.xy[0].copy()
        xy[:10, 0] -= 8.0
        game.set_start(xy, 0)
        game.drive(np.array([4.0, -0.4]), cycles=4)
    elif start in SETS:
        _set(game, start)
    if game.floor.t < game.end:
        finish(game, outcome)
