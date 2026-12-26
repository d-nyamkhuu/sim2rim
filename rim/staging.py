"""Opening formations, restarts, and half-court sets for the live game."""

import numpy as np

from .physics import GRAVITY, aim, ballistic
from .routes import curve, unit
from .rules import PHASES, SETS, Infeasible
from .strategy import shot_ticks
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
    # Author a starting direction at tick zero. Once the game has moved,
    # respect the committed heading and turn along the shortest angular path.
    view = target - xy
    desired = np.arctan2(view[:, 1], view[:, 0])
    valid = np.linalg.norm(view, axis=1) > 1e-8
    yaw = np.empty(ticks + 1)
    facing = floor.facing[t, actor]
    yaw[0] = desired[0] if not t and valid[0] else np.arctan2(facing[1], facing[0])
    for i in range(1, ticks + 1):
        delta = (desired[i] - yaw[i - 1] + np.pi) % (2 * np.pi) - np.pi
        yaw[i] = (
            yaw[i - 1] + max(-6.0 / HZ, min(6.0 / HZ, delta))
            if valid[i]
            else yaw[i - 1]
        )
    floor.facing[sl, actor] = np.column_stack((np.cos(yaw), np.sin(yaw)))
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
    from . import phases

    phases.opening(game, start)


def _tip(game, start):
    """Toss from the centre official to two jumpers, tip down to the guard."""
    xy = np.zeros((13, 2))
    xy[:10:2] = [[-3.0, -1.0], [-1.92, 3.35], [2.0, 3.0], [1.0, -3.0], [-0.54, 0]]
    xy[1:10:2] = -xy[:10:2]
    xy[10:] = [[0, -0.66], [-4, 8.0], [4, -8.0]]
    if start == "tipoff":
        from .phases import walk_on

        walk_on(game, xy)
    else:
        game.set_start(xy, 10)
    game.event("jump_ball", actor=10)
    toss = game.t + 46
    tip = toss + 70
    catch = tip + 44
    for j in range(10):
        route(game, j, catch - game.t, xy[j], (0.0, 0.0))
    route(game, 10, toss - game.t, xy[10], (0.0, 0.0))
    game.hold(toss - game.t, paused=True)
    game.advance(tip, xy[10], "inbound", paused=True)
    game.advance(catch, xy[10], "inbound")
    game.shot_clock = game.reset_clock
    for j, air in ((8, 89), (9, 76)):
        dt = (np.arange(catch + 1) - tip + air / 2) / HZ
        game.floor.jump[: catch + 1, j] = np.maximum(
            0.0, 0.5 * GRAVITY * dt * (air / HZ - dt)
        )
    reach = game.actors[8]["height"] * 1.08 + game.floor.jump[tip, 8]
    target = np.array([-0.14, -0.12, reach])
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
    game.event("possession", team=0, number=0)


def free_throw(game, *, make=True):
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
    game.shot("free_throw", make=make)


def finish(game, outcome, *, set_shot=False):
    if not outcome:
        return
    verb, kind = outcome.split("_")
    if kind not in ("jumper", "layup", "three"):
        raise ValueError(f"Unexpected finish {kind}")
    rim = game.rim()[:2]
    direction = unit(rim)
    depth = {"jumper": 4.4, "layup": 1.55, "three": game.court.arc + 0.89}[kind]
    goal = rim - depth * direction + [0.0, 0.64]
    # The layup spot is a release location. Approach along the side of
    # the lane so momentum carries the scorer clear of the net on landing.
    velocity = np.zeros(2)
    cycle = 15 + round(47.0 / np.sqrt(game.pace))
    if kind == "layup":
        speed = 2.05
        if game.t:
            # A catch already inside the paint can leave less than a
            # stride of runway. Shorten the steps instead of reversing.
            runway = max(0., (goal - game.xy[game.handler]) @ direction)
            speed = min(speed, runway * HZ / (shot_ticks(game.pace) + cycle * .5))
        velocity = speed * direction
        goal = goal - velocity * shot_ticks(game.pace) / HZ
    if not game.floor.t:
        lead = 1.20 if kind == "layup" else 0.50
        formation(game, p0=goal, p1=goal + [lead, -1.35])
        if kind == "layup":
            game.floor.velocity[0] = velocity
            game.actors[0]["velocity"] = velocity.tolist()
    else:
        here = game.floor.xy[game.floor.t, game.handler]
        # A steering goal alone can be missed under defensive pressure.
        distance = np.linalg.norm(here - goal)
        count = max(1, int(np.ceil(1.5 * distance * HZ / (5.6 * cycle))))
        route(game, game.handler, count * cycle, goal, velocity=velocity)
        game.drive(goal, cycles=count)
    if game.floor.t < game.end:
        if kind == "layup":
            gather = shot_ticks(game.pace) - 23
            route(game, game.handler, gather, goal + velocity * gather / HZ, velocity=velocity)
        first = len(game.events)
        release = "set_shot" if set_shot and kind == "jumper" else kind
        game.shot(release, make=verb == "make")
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
        from .moves import set_play

        set_play(game, start)
    if game.floor.t < game.end:
        finish(game, outcome, set_shot=start == "zone_offense")
