"""Directed live turnovers, stopped-clock fouls and restart decisions."""

import numpy as np

from . import charge, official, shooting
from .physics import GRAVITY, aim, ballistic, flight
from .routes import unit
from .rules import CALLS, OUTCOMES, Infeasible
from .staging import formation, route, stopped_shot
from .strategy import sides
from .timeline import HZ


def _whistle(game, reason, actor, tick, *, foul=False, **details):
    outcome = {"outcome": reason} if reason in OUTCOMES else {}
    game.event(
        "foul" if foul else "violation", actor, tick, kind=reason, **outcome, **details
    )
    game.event("whistle", 10, tick, kind=reason)


def _stop_clock(game, tick):
    """Split the action at the whistle without losing its lineup or target."""
    i = max(i for i, c in enumerate(game.clocks) if c["tick"] <= tick)
    state = game.clocks[i].copy()
    elapsed = 0 if state["paused"] else (tick - state["tick"]) / HZ
    game.game_clock = max(0.0, state["game"] - elapsed)
    game.shot_clock = max(0.0, state["shot"] - elapsed)
    if tick > state["tick"]:
        i += 1
        state["tick"] = tick
        game.clocks.insert(i, state)
    for c in game.clocks[i:]:
        c.update(game=game.game_clock, shot=game.shot_clock, paused=True)


def _turnover(game, reason, actor, tick, **details):
    offensive = reason in ("tov_charge", "moving_screen")
    _whistle(game, reason, actor, tick, foul=offensive, **details)
    game.event("turnover", actor, tick, kind="offensive_foul" if offensive else reason)
    _stop_clock(game, tick)
    if game.t < game.end:
        wait = tick + charge.DURATION - game.t if reason == "tov_charge" else 30
        game.hold(wait, paused=True)
        if reason == "tov_charge":
            game.floor.defend[tick : game.t + 1, details["opponent"]] = 0.
        if game.t >= game.end:
            return
        game.inbound(team=1 - game.handler % 2, sideline=True)


def _violation(g, reason):
    actor = g.handler
    t = g.t
    evidence = {}
    if reason == "shot_clock_violation":
        g.shot_clock = 1.5
        g.hold(180)
        if g.shot_clock > 0:
            raise Infeasible("Shot clock still running")
        tick = g.t
        evidence["released_before_buzzer"] = any(
            e["type"] == "release" and t <= e["tick"] < tick for e in g.events
        )
        g.event("buzzer", actor=-1, kind="shot_clock")
    elif reason == "double_dribble":
        g.drive(g.xy[actor] + [1.0, 0], cycles=1)
        end = g.t
        g.hold(40)
        held = np.flatnonzero(g.hands[end : g.t + 1, actor].all(axis=1))
        if not len(held):
            raise Infeasible("No two-hand gather")
        g.event("gather", tick=end + int(held[0]))
        g.drive(g.xy[actor] + [1.0, 0], cycles=1)
        tick = next(e["tick"] for e in reversed(g.events) if e["type"] == "dribble")
        # Ball remains in the player's hands through the push preparation.
        g.clocks[-1]["action"] = "hold"
    elif reason == "three_seconds":
        actor = 8
        player = np.array([g.court.rim[0] - 1.0, 1.1])
        formation(g, p8=player)
        route(g, 8, 380, player, g.xy[0])
        g.hold(362)
        live = (g.owner[: g.t + 1] == 0) & (g.ball[: g.t + 1, 0] > 0)
        tick = official.lane_expiry(g.floor.xy[: g.t + 1, 8], live, g.court)
    elif reason == "backcourt_violation":
        formation(g, p0=(-1.4, 0.5))
        cycle = 15 + round(47.0 / np.sqrt(g.pace))
        for dest, count in (([1.90, 0.5], 2), ([-1.6, 0.5], 3)):
            route(g, 0, count * cycle, dest)
            g.drive(np.array(dest), cycles=count)
        tick = official.backcourt(
            official.grounded_soles(g, 0), g.ball[: g.t + 1],
            g.owner[: g.t + 1] == 0, line_width=g.court.line_width
        )
    elif reason == "tov_step_out":
        edge = g.court.width / 2
        if not t:
            formation(g, p0=(7.0, edge - 1.6))
        dest = [g.xy[actor, 0], edge + 0.53]
        length = max(132, round(abs(g.xy[actor, 1] - dest[1]) * HZ / 3.0))
        cycle = 15 + round(47.0 / np.sqrt(g.pace))
        count = int(np.ceil(length / cycle))
        route(g, actor, count * cycle, dest)
        g.drive(np.array(dest), cycles=count)
        feet, toes = official.steps(g, actor)
        out = np.flatnonzero(
            np.any(official.out_of_bounds(toes, g.court) & feet, axis=1)
            & (g.owner[: g.t + 1] == actor)
            & (np.arange(g.t + 1) > t)
        )
        tick = int(out[0]) if len(out) else None
    elif reason == "tov_travel":
        g.event("gather")
        dest = g.xy[actor] + unit(g.rim()[:2] - g.xy[actor]) * 4.6
        route(g, actor, 178, dest)
        g.hold(178)
        feet, _ = official.steps(g, actor)
        result = official.travel(feet[t:], g.hands[t : g.t + 1, actor].all(axis=1))
        if result is None:
            raise Infeasible("Not enough post-gather footfalls")
        tick = t + result[0]
        evidence.update(steps=3, pivot="LR"[result[1]])
    else:
        raise ValueError(f"Unknown violation {reason}")
    if tick is None:
        raise Infeasible(f"No evidence of {reason}")
    _turnover(g, reason, actor, tick, **evidence)


def _contact(g, reason):
    actor = g.handler
    if reason == "moving_screen":
        formation(g, p0=[5.0, -0.9], p1=[6.0, 0.0], p8=[6.0, 2.35])
        offender = 8
        opponent = 1
        aim = np.array([6.0, 0.57])
        setup = g.event("screen", offender, target=actor, kind="pnr")
    else:
        offender = actor
        opponent = int(sides(actor)[1][0])
        if not g.t:
            formation(g, p0=[7.0, 0.0], p1=[9.65, 0.0])
        direction = unit(g.rim()[:2] - g.xy[actor])
        point = g.xy[actor] + 2.65 * direction
        if g.t:
            # Give the defender time to establish position before the drive.
            length = max(80, round(HZ * np.linalg.norm(g.xy[opponent] - point) / 3.0))
            route(g, opponent, length, point, g.xy[actor])
            g.hold(length)
        aim = g.xy[opponent] - 0.57 * direction
    start = g.t
    length = 2 * (15 + round(47.0 / np.sqrt(g.pace)))
    route(g, offender, length, aim, g.xy[opponent])
    route(g, opponent, length, g.xy[opponent], g.xy[offender])
    g.drive(aim if offender == actor else g.xy[actor] + [0.85, -0.5])
    xy = g.floor.xy[start : g.t + 1]
    hit = official.collision(
        xy[:, offender], xy[:, opponent], require_set=reason == "tov_charge"
    )
    if hit is None:
        raise Infeasible("No illegal contact")
    at, gap, speed = hit
    if reason == "tov_charge":
        charge.recoil(g, at + start, opponent, offender)
    else:
        setup["end_tick"] = at + start
    _turnover(
        g, reason, offender, at + start, opponent=opponent, gap=gap, closing_speed=speed
    )


def _steal(g, reason):
    actor = g.handler
    attack, guard = sides(actor)
    mate = int(next(j for j in attack if j != actor))
    defender = int(guard[0])
    # Place a receiver down a passing lane and let the guard close across it.
    if not g.t:
        formation(g, p0=(5.0, -2.4), p1=(6.9, 2.0), p2=(6.0, 4.5))
    origin = g.xy[actor]
    direction = unit(g.xy[mate] - origin)
    if reason == "steal_dribble":
        direction = unit(g.rim()[:2] - origin)
        contact = origin + direction * 0.83
        approach = contact + 0.45 * direction
    else:
        contact = (origin + g.xy[mate]) * 0.5
        approach = contact + 0.43 * unit(np.array([direction[1], -direction[0]]))
    ticks = max(78, round(HZ * np.linalg.norm(g.xy[defender] - approach) / 3.8))
    route(g, defender, ticks, approach, contact)
    route(g, actor, ticks, origin, origin + direction)
    route(g, mate, ticks, g.xy[mate], origin)
    send = g.t + ticks - 33
    start = g.t
    g.advance(send, origin, "pass", target=mate)
    g.carry(start, 0.48)
    g.advance(send + 33, origin, "pass", target=mate)
    target = g.grip(defender, g.t, 0.43, 0.0, 0.68)
    if reason == "steal_dribble":
        from .physics import bounce_aim

        v = bounce_aim(g.ball[send], target, 33, court=g.court)
        g.event("dribble", actor, send, velocity=v.tolist())
        g.owner[send : g.t] = actor
    else:
        g.owner[send : g.t] = -1
        v = aim(g.ball[send], target, 33)
        g.event("pass", actor, send, target=mate, kind="chest", velocity=v.tolist())
    g._trace(flight(g.ball[send], v, 33, court=g.court), send, g.t)
    if reason == "deflection":
        touch = g.t
        g.hands[touch, defender, g.primary] = True
        g.advance(touch + 47, g.xy[actor], "pass", target=mate)
        v = aim(target, g.grip(mate, g.t), 47)
        g._trace(flight(target, v, 47, court=g.court), touch, g.t)
        g.event("tip", defender, touch, velocity=v.tolist(), outcome=reason)
        g.give(mate)
    else:
        g.give(defender)
        g.event(
            "steal",
            kind=reason.removeprefix("steal_"),
            outcome=reason,
            from_actor=actor,
        )
        g.event("turnover", actor, kind=reason)
    g.event("catch")


def _bad_pass(g):
    actor = g.handler
    team = actor % 2
    aim_at = np.array(
        [g.xy[actor, 0], np.copysign(g.court.width / 2 + 0.8, g.xy[actor, 1]), g.court.ball_radius]
    )
    mate = int(next(j for j in sides(actor)[0] if j != actor))
    start = g.t
    route(g, actor, 65, g.xy[actor], aim_at[:2])
    g.advance(start + 64, g.xy[actor], "pass", target=mate)
    g.carry(start, 0.47)
    launch = g.t
    v = aim(g.ball[launch], aim_at, 89)
    g.event("pass", kind="chest", target=mate, velocity=v.tolist())
    trace = flight(g.ball[launch], v, 114, court=g.court)
    out = official.out_bounce(trace.events, g.court)
    if out is None:
        raise Infeasible("Unresolved boundary pass")
    g.advance(launch + out, g.xy[actor], "pass", target=mate)
    g._trace(trace, launch, g.t)
    g.owner[launch : g.t + 1] = -1
    g.event("out_of_bounds")
    _whistle(g, "tov_bad_pass_oob", actor, g.t)
    g.event("turnover", kind="tov_bad_pass_oob")
    if g.t >= g.end:
        return
    # Bridge dead time after the ball leaves play with an explicit edit.
    g.advance(g.t + 1, g.xy[actor], "hold", paused=True)
    g.meta.setdefault("cuts", []).append(g.t)
    defenders = sides(actor)[1]
    receiver = int(
        defenders[np.linalg.norm(g.xy[defenders] - aim_at[:2], axis=1).argmin()]
    )
    g.give(receiver)
    g.ball[g.t] = g.grip(receiver, g.t)
    g.event("restart", kind="dead_ball")
    g.inbound(1 - team, sideline=True)


def _shooting_foul(g, reason):
    actor = g.handler
    if not g.t:
        formation(g, p0=(8.15, 0), p1=(9.4, 0.55))
    if np.linalg.norm(g.xy[actor] - g.rim()[:2]) > 6.0:
        goal = g.rim()[:2] - 4.6 * unit(g.rim()[:2])
        n = int(np.ceil(np.linalg.norm(goal - g.xy[actor]) / 1.75))
        g.drive(goal, cycles=n)
    defenders = sides(actor)[1]
    defender = int(
        defenders[np.linalg.norm(g.xy[defenders] - g.xy[actor], axis=1).argmin()]
    )
    to = g.xy[actor] + 0.59 * unit(g.xy[defender] - g.xy[actor])
    wait = max(0, round(HZ * np.linalg.norm(to - g.xy[defender]) / 3.7) - 42)
    if wait:
        route(g, actor, wait, g.xy[actor])
        route(g, defender, wait, to + 0.66 * unit(to - g.xy[actor]), g.xy[actor])
        g.hold(wait)
    start = g.t
    release = round(69 / np.sqrt(g.pace))
    route(g, actor, release, g.xy[actor])
    route(g, defender, release, to, g.xy[actor])
    if reason == "foul_reach":
        g.hold(release)
    else:
        g.shot("jumper", make=reason == "and_one", restart=False)
    xy = g.floor.xy[start : start + release + 1]
    hit = official.collision(xy[:, defender], xy[:, actor])
    if not hit:
        raise Infeasible("No body contact during reach")
    tick, gap, speed = hit
    at = start + tick
    foul = "foul_reach" if reason == "foul_reach" else "foul_shooting"
    _whistle(
        g, foul, defender, at, foul=True, victim=actor, gap=gap, closing_speed=speed
    )
    _stop_clock(g, at)
    if reason == "foul_reach":
        if g.t < g.end:
            g.inbound(team=actor % 2, sideline=True)
        return
    make = next((e for e in g.events if e["type"] == "score" and e["tick"] >= at), None)
    if make:
        g.event("and_one", actor, make["tick"], outcome="and_one")
    count = 1 if make else 2
    g.event(
        "award", actor, make["tick"] if make else at, kind="free_throw", attempts=count
    )
    for attempt in range(count):
        if g.t >= g.end:
            break
        mark = unit(g.rim()[:2]) * (g.court.length / 2 - g.court.free_throw - 0.29)
        ticks = round((0.8 + np.linalg.norm(g.xy[actor] - mark) / 3.1) * HZ)
        route(g, actor, ticks, mark)
        g.hold(ticks, paused=True)
        if g.t >= g.end:
            break
        g.event("free_throw", attempt=attempt + 1)
        stopped_shot(g, "free_throw", restart=attempt == count - 1)


def _edge(g, reason):
    if reason == "buzzer_beater":
        tick = round(69 / np.sqrt(g.pace)) + round(0.20 * HZ)
        g.game_clock = tick / HZ
        g.shot("three", make=True, restart=False, period_end=True)
        release = next(e for e in g.events if e["type"] == "release")
        score = next(e for e in g.events if e["type"] == "score")
        if not release["tick"] < tick < score["tick"]:
            raise Infeasible("Shot outside buzzer window")
        _stop_clock(g, tick)
        margin = (tick - release["tick"]) / HZ
        release.update(buzzer_remaining=margin, released_before_buzzer=margin > 0)
        g.event("buzzer", actor=-1, tick=tick, kind="period_end")
        g.event(
            "buzzer_beater", actor=release["actor"], tick=score["tick"],
            points=score["points"], released_before_buzzer=margin > 0, margin_s=margin,
        )
        g.event("whistle", actor=10, tick=score["tick"], kind="period_end")
        g.event("period_end", actor=-1, tick=score["tick"], buzzer=True)
        if g.t < g.end:
            g.hold(g.end - g.t, paused=True)
    else:
        # Place the near toe on the stripe, with both heels outside it.
        x = g.court.rim[0] - g.court.arc - 0.103 * g.actors[0]["height"]
        xy = g.xy.copy()
        xy[[0, 1, 2]] = [[x, 0], [x + 1.35, 1.0], [x + 2.1, -2.2]]
        g.set_start(xy, 2)
        # A short kick-out reaches the planted shooter before the gather.
        send, catch = 22, 57
        route(g, 0, catch + round(69 / np.sqrt(g.pace)) - 23, [x, 0])
        route(g, 2, catch, xy[2], xy[0])
        g.ball[0] = g.grip(2, 0)
        g.advance(send, xy[2], "pass", target=0)
        g.carry(0, 0.46)
        g.advance(catch, xy[2], "pass", target=0)
        v = aim(g.ball[send], g.grip(0, catch), catch - send)
        g.event("pass", 2, send, kind="chest", target=0, velocity=v.tolist())
        g.ball[send : catch + 1] = ballistic(g.ball[send], v, np.arange(catch - send + 1))
        g.owner[send:catch] = -1
        g.give(0)
        g.event("catch")
        g.shot("jumper", make=True)
        takeoff = next(e["tick"] for e in g.events if e["type"] == "takeoff")
        feet, toes = official.steps(g, 0)
        dist = official.arc_distance(toes[takeoff, feet[takeoff]], g.court)
        if not len(dist) or abs(min(dist)) > g.court.line_width / 2:
            raise Infeasible("Shoes outside line tolerance")
        g.event(
            "toe_on_line", actor=0, tick=takeoff, distance_m=float(min(dist)),
            foot_to_3pt_line_m=float(min(dist) - g.court.line_width / 2),
        )
        score = next(e for e in g.events if e["type"] == "score")
        if score["points"] != 2:
            raise Infeasible("Award inconsistent with shooter plant")


def _swat(g):
    rim = g.rim()
    formation(g, p0=rim[:2] - [3.1, 0], p1=rim[:2] + [-0.24, 0.48])
    launch = 69
    touch = launch + 93
    goal = rim + [-0.11, 0, 0.15]
    route(g, 0, launch, g.xy[0])
    route(g, 1, touch + 60, g.xy[1], goal[:2])
    air = round(np.sqrt(8 * (goal[2] - 1.08 * g.actors[1]["height"]) / GRAVITY) * HZ)
    elapsed = np.arange(touch + 61) - touch
    g.floor.jump[: touch + 61, 1] = np.maximum(
        0.0, 0.5 * GRAVITY * ((air / 2) ** 2 - elapsed**2) / HZ**2
    )
    g.event("gather")
    g.advance(launch, g.xy[0], "shoot")
    shooting.gather(g, 0, launch, "set_shot")
    v = aim(g.ball[launch], goal, touch - launch)
    shooting.push(g.ball, launch, v, g.targets[:, 0])
    g.event("release", kind="jumper", velocity=v.tolist())
    g.advance(touch, g.xy[0], "shoot")
    g.owner[launch] = -1
    g.ball[launch : touch + 1] = ballistic(
        g.ball[launch], v, np.arange(touch - launch + 1)
    )
    if not official.goaltending(g.ball[touch - 1], g.ball[touch], rim, g.court.ball_radius):
        raise Infeasible("No descending attempt above basket")
    g.hands[touch, 1, 1] = True
    g.targets[touch, 1, 1] = goal + [0.0, 0.07, -0.098]
    _whistle(
        g, "goaltending", 1, touch, other=g.handler,
        ball_vz=float(v[2] - GRAVITY * (touch - launch) / HZ),
    )
    g.score[0] += 2
    g.event(
        "score", kind="jumper", team=0, points=2, score=g.score.copy(), awarded=True
    )
    # The ball never passed through the hoop. Continue the swat to a real catch.
    focus = g.xy[0] + 0.56 * unit(goal[:2] - g.xy[0])
    g.advance(touch + 56, g.xy[0], "retrieve", paused=True, focus=focus, chase=0)
    v = aim(goal, g.grip(0, g.t), 56)
    g.ball[touch : g.t + 1] = ballistic(goal, v, np.arange(57))
    g.event("tip", 1, touch, velocity=v.tolist())
    g.give(0)
    g.event("catch")
    if g.t < g.end:
        g.inbound(team=1)


def opening(game, start, outcome):
    if start in CALLS and outcome and outcome != start:
        raise ValueError(f"{start} has its own ruling. Omit the outcome.")
    reason = outcome or start
    if reason in ("buzzer_beater", "toe_on_line"):
        return _edge(game, reason)
    if reason == "goaltending":
        return _swat(game)
    if reason in ("foul_shooting", "and_one", "foul_reach"):
        return _shooting_foul(game, reason)
    if reason in ("steal_pass", "steal_dribble", "deflection"):
        return _steal(game, reason)
    if reason in ("moving_screen", "tov_charge"):
        return _contact(game, reason)
    if reason == "tov_bad_pass_oob":
        return _bad_pass(game)
    return _violation(game, reason)
