"""Possession-level generator coroutines and Play DSL driving a `Game`."""
from __future__ import annotations

import math
from dataclasses import replace

import numpy as np

from .game import Ball, DUNK_HIP_OFFSET, Game, Person, PossessionPlan, _u, ang, mirror_for
from .motion import A as ACTIONS, DUNKS, LAYUPS
from ..core.skeleton import J

FINISH_KIND = {
    "make_jumper": ("jump_shot", True), "miss_jumper": ("jump_shot", False), "make_three": ("jump_shot", True),
    "miss_three": ("jump_shot", False), "make_layup": ("layup", True), "miss_layup": ("layup", False),
    "dunk": ("dunk", True), "make_floater": ("floater", True), "miss_floater": ("floater", False),
    "make_hook": ("hook_shot", True), "alley_oop": ("dunk", True), "putback": ("jump_shot", False),
}
PLAY_STARTS = ("stepback_three", "running_bank", "outlet_break")
SET_SPOTS = {
    "pnr": ("top", "corner_l", "wing_r", "elbow_l", "block_r"),
    "dho": ("slot_r", "wing_l", "corner_r", "block_r", "elbow_l"),
    "pindown": ("slot_r", "corner_l", "corner_r", "short_corner_l", "block_r"),
    "horns": ("top", "wing_r", "corner_l", "elbow_r", "elbow_l"),
    "post_iso": ("wing_l", "corner_r", "wing_r", "elbow_r", "block_l"),
    "drive_kick": ("top", "wing_l", "corner_r", "corner_l", "block_l"),
}
_APPROACH_DIST = {**dict.fromkeys(LAYUPS, 1.6), **dict.fromkeys(DUNKS, 1.10), "euro_step": 2.25, "finger_roll": 2.15, "floater": 3.6}
_REF_SIGNALS = {"travel": "ref_travel", "offensive_foul": "ref_charge", "personal_foul": "ref_foul", "shooting_foul": "ref_foul", "out_of_bounds": "ref_point"}
_SET_CHOICES = {"three": ("drive_kick", "pnr", "pindown", "post_iso", "horns", "dho"), "jumper": ("dho", "pnr", "pindown", "post_iso"),
                "hook": ("post_iso",), "inside": ("pnr", "dho", "horns")}

_perp = lambda v: np.array([-v[1], v[0]])
clamp_court = lambda g, xy, margin=0.5: np.array([np.clip(xy[0], -g.c.half_length + margin, g.c.half_length - margin),
                                                  np.clip(xy[1], -g.c.half_width + margin, g.c.half_width - margin)])
defender_of = lambda g, p: next((d for d in g.team(1 - p.team) if d.mark == p.pid), g.nearest(p.pos, g.team(1 - p.team))[0])


def assign_marks(g: Game):
    for a, b in zip(g.team(0), g.team(1)):
        a.mark, b.mark = b.pid, a.pid


def dead_from_state(g):
    if not g.dead_ball:
        return None
    last = g.people[g.ball.last_touch] if g.ball.last_touch is not None else None
    team = 1 - last.team if last is not None and last.team is not None else 1 - g.possession
    return dict(kind="dead", reason="out_of_bounds", team=team, spot=g.ball.st.pos[:2].copy())


def recover_or_dead(g: Game, off: int, *, prefer_team=None, kind: str = "recovery", same_kind: str = "rebound_off", other_kind: str = "steal"):
    rec = yield from g.chase_loose_ball(prefer_team=prefer_team, kind=kind)
    return dead_from_state(g) if rec is None else dict(kind=same_kind if rec.team == off else other_kind, team=rec.team, player=rec.pid)


def set_pass(g, source, target, kind):
    if (yield from g.do_pass(source, target, kind=kind)) != "complete":
        return False
    g.last_pass = (source.pid, target.pid, g.t)
    return True


def _resume_after(g, res):
    yield from play_loop(g, fast=(yield from after_result(g, res)) if res is not None else False)


def _call_tov(g: Game, off: int, actor: Person, kind: str, other=None, *, foul: bool = False, dead_reason: str | None = None, **attrs):
    """Emit whistle + foul/violation + turnover and return dead-ball result."""
    reason = dead_reason or ("offensive_foul" if foul else kind)
    g.whistle(kind, off, actor.pid)
    g.event("foul" if foul else "violation", off, actor.pid, other, xy=actor.pos, kind=kind, **attrs)
    g.event("turnover", off, actor.pid, other, xy=actor.pos, kind=reason)
    return dict(kind="dead", reason=reason, team=1 - off, spot=actor.pos.copy())


def _pull_help(g: Game, helper: Person, anchor, weak: Person, face, *, dist=1.2, speed=5.5, cond=None, tol=None, timeout=1.5):
    """Pull help defender off `weak` toward `anchor` and wait for condition or arrival."""
    tgt = anchor + _u(weak.pos - anchor) * dist
    if tol is not None:
        yield from g.move_wait(helper, tgt, speed, face=face, tol=tol, timeout=timeout)
    else:
        g.move(helper, tgt, speed, face=face)
        if cond is not None:
            yield from g.wait_until(cond, timeout)


def _plant_screen(g: Game, screener: Person, beneficiary: Person, face, *, speed=0.0, **attrs):
    screener.set_action("screen", g.t, lock=False)
    g.move(screener, screener.pos.copy(), speed, face=face)
    g.event("screen", screener.team, screener.pid, beneficiary.pid, xy=screener.pos, **attrs)


# ============================================================================ openings & officiating
def stepback(g, handler):
    rim = g.basket_xy(handler.team)
    outward = _u(handler.pos - rim)
    lateral = _perp(outward) * (-1 if handler.pos[1] * outward[0] > 0 else 1)
    g.start_dribble(handler, protect=True)
    g.ball.request_crossover = True
    yield from g.move_wait(handler, clamp_court(g, handler.pos - outward * 0.85 + lateral * 0.7), 5.2, face=rim, tol=0.24, timeout=0.75)
    plant = handler.pos.copy()
    yield from g.move_wait(handler, clamp_court(g, plant + outward * 1.55 - lateral * 0.5), 6.0, face=rim, tol=0.28, timeout=0.95)
    if (sep := float((handler.pos - plant) @ outward)) > 0.35:
        g.event("stepback", handler.team, handler.pid, xy=handler.pos, retreat_m=sep)
        return True
    return False


def play_opening(g, start):
    off = int(g.rng.integers(2))
    g.place_halfcourt(off)
    team, rim, side, lane = g.team(off), g.basket_xy(off), g.side(off), float(g.rng.choice([-1, 1]))
    handler = team[0]
    if start == "stepback_three":
        handler.pos = rim + np.array([-side * (g.c.three_radius + 0.1), lane * 1.5])
        g.people[handler.mark].pos = handler.pos + _u(rim - handler.pos) * 1.5
    elif start == "running_bank":
        lane = -lane
        handler.pos = g.to_court(off, g.c.length - 4.4, lane * (g.c.half_width - 1.6))
        g.people[handler.mark].pos = handler.pos + np.array([side * 2.4, -lane * side * 0.45])
    else:
        passer = team[-1]
        for mate in team[1:]:
            mate.pos[0] *= -0.7
            g.people[mate.mark].pos = mate.pos + np.array([side * 1.5, 0.0])
        passer.pos, handler.pos = g.to_court(off, g.c.length + 0.4, lane * 1.5), g.to_court(off, g.c.half_length + 4.4, lane * 4.4)
        g.people[handler.mark].pos = handler.pos - np.array([side * 1.5, lane * side])
        g.move(passer, passer.pos.copy(), 0, face=handler.pos)
    handler.yaw = ang(rim - handler.pos)
    if start == "outlet_break":
        g.give_hold(passer, lock=True)
        g.move(handler, g.to_court(off, 0.8, lane * 2.1), 6.4)
    else:
        g.give_dribble(handler)
    yield from g.wait_until_t(getattr(g, "warmup", 0.0) + 0.15, 3.0)
    if start == "outlet_break":
        g.event("inbound", off, passer.pid, handler.pid, xy=passer.pos)
        ok = (yield from g.do_pass(passer, handler, kind="outlet")) == "complete"
        g.release(passer)
        if not ok:
            return (yield from recover_or_dead(g, off, prefer_team=off, same_kind="change", other_kind="change"))
        g.last_pass = (passer.pid, handler.pid, g.t)
        g.move(handler, handler.pos + _u(handler.vel) * 1.6, 3.8, face=rim)
        yield from g.wait_until(lambda: not handler.act_locked, ACTIONS[handler.act.name].duration)
        return (yield from finish(g, handler, PossessionPlan("outlet_finish"), "jump_shot", True))
    if start == "stepback_three":
        return (yield from finish(g, handler, PossessionPlan("stepback_three"), "jump_shot", True))
    g.event("drive", off, handler.pid, xy=handler.pos)
    yield from g.move_wait(handler, g.to_court(off, 8.0, lane * (g.c.lane_width / 2 + 2.6)), 6.4, tol=1.0, timeout=4.6)
    g.move(handler, g.to_court(off, 0.4, lane * (g.c.lane_width / 2 + 1.8)), 6.4)
    yield from g.wait_until(lambda: g.dist(handler.pos, rim) < 8.6, 4.0)
    handler.speed_cap = 4.6
    yield from g.wait_until(lambda: g.dist(handler.pos, rim) < 7.2, 1.0)
    return (yield from finish(g, handler, PossessionPlan("running_bank"), "floater", True, bank=True))


def goaltend(g, shooter, defender):
    b, rim = g.ball, g.c.rim_center(g.side(shooter.team))
    path, vel, _, _ = g.phys.simulate(b.st, 2., g.dt)
    descent = np.flatnonzero((vel[:, 2] < 0) & (path[:, 2] > rim[2]) & (path[:, 2] < min(rim[2] + 0.25, defender.body.reach + 0.70))
                             & (np.linalg.norm(path[:, :2] - rim[:2], axis=1) < 0.4))
    if not len(descent):
        return
    aim, contact_t = path[descent[0]], g.t + descent[0] * g.dt
    yield from g.wait_until_t(contact_t - ACTIONS["rim_swat"].duration * 0.58, 2.)
    defender.set_action("rim_swat", g.t, aim=aim, mirror=mirror_for(defender, aim[:2]))
    contact, _ = yield from g.await_contact(
        defender, contact_t + 0.15, keep=lambda: not b.made_flag and b.state == Ball.FLIGHT,
        accept=lambda pt: b.st.vel[2] < 0 and pt[2] > rim[2] and g.dist(pt[:2], rim[:2]) <= 0.48)
    if contact is None:
        return
    vz = float(b.st.vel[2])
    g.deflect_ball(contact, np.r_[_u(shooter.pos - rim[:2]) * 4.0, -0.55], defender)
    g.whistle("goaltending", defender.team, defender.pid)
    g.event("violation", defender.team, defender.pid, shooter.pid, xy=contact[:2], kind="goaltending",
            contact_xyz=contact.tolist(), ball_vz=vz,
            hand_ball_distance=float(np.linalg.norm(g._hand_pads(defender.joints) - contact, axis=1).min()))
    g.score[shooter.team] += 2
    g.event("made", shooter.team, shooter.pid, xy=shooter.pos, points=2, kind="floater", awarded=True)
    g.signal_ref(rim[:2], "ref_point", event_kind="goaltending", hold_pos=False)


def officiating_shot(g, start, shooter, passer, protector):
    off = shooter.team
    if start == "toe_on_line" and (yield from g.do_pass(passer, shooter, "chest")) != "complete":
        return
    yield from g.do_shot(shooter, "floater" if start == "goaltending" else "jump_shot")
    if start == "goaltending":
        yield from goaltend(g, shooter, protector)
        if g.dead_ball:
            yield from g.wait(1.4)
            g.release_all()
            yield from sideline_inbound(g, 1 - off, spot=g.basket_xy(off) + [g.side(off) * 1.5, 1.], cut=True)
            yield from play_loop(g)
        return
    shot = next(e for e in reversed(g.events) if e.type == "shot")
    if start == "buzzer_beater":
        margin = g.buzzer_deadline - shot.t
        shot.attrs.update(buzzer_remaining=max(0., margin), released_before_buzzer=margin > 0)
    yield from g.wait_until(lambda: g.ball.made_flag, 3.)
    if not g.ball.made_flag:
        return
    if start == "buzzer_beater":
        if margin > 0 and g.t >= g.buzzer_deadline:
            g.event("buzzer_beater", off, shooter.pid, xy=shooter.pos, released_before_buzzer=True, margin_s=margin, points=shot.attrs["points"])
        g.whistle("period_end")
        g.event("period_end", buzzer=True)
        return
    if -0.14 <= (clearance := shot.attrs["foot_to_3pt_line_m"]) <= -0.005:
        g.event("toe_on_line", off, shooter.pid, points=2, foot_to_3pt_line_m=clearance)
    g.release_all()
    yield from _resume_after(g, dict(kind="made", team=off))


def officiating_showcase(g, start):
    off = int(g.rng.integers(2))
    g.place_halfcourt(off)
    rim, side = g.basket_xy(off), g.side(off)
    h, passer, _, _, big = g.team(off)
    guard, protector = g.people[h.mark], max(g.team(1 - off), key=lambda p: p.body.reach)
    for player, defender, (depth, y) in zip(g.team(off), g.team(1 - off), ((6., 0.), (3., 3.6), (4., -5.6), (1., 6.), (2., -3.))):
        player.pos, defender.pos = rim + [-side * depth, y], rim + [-side * depth + side * 1.45, y]
    holder = h
    if start == "toe_on_line":
        h.pos, passer.pos, holder = rim - [side * (g.c.three_radius + h.body.foot_fwd - 0.040), 0.], rim + [-side * 3., 0.55], passer
        h.set_action("call_for_ball", g.t)
    elif start == "goaltending":
        h.pos, protector.pos = rim - [side * 3.6, 0.], rim + [-side * 0.18, 0.25]
    elif start == "backcourt_violation":
        h.pos = np.array([-side * 1.5, 1.6])
    elif start == "moving_screen":
        big.pos, g.screen_contact = guard.pos + [0., -1.55], (big.pid, guard.pid)
    elif start == "three_seconds":
        big.pos = rim + [-side * 1.2, -0.75]
    elif start == "tov_charge":
        guard.pos = h.pos + [side * 3.5, 0.]
    for p in g.players:
        face = rim if p.team == off else h.pos
        p.yaw = ang(face - p.pos)
        g.move(p, p.pos.copy(), 0., face=face.copy())
    opening = g.warmup + 0.40
    if start in ("moving_screen", "double_dribble", "backcourt_violation", "tov_charge"):
        g.give_dribble(h)
    else:
        g.give_hold(holder, lock=True)
    if start in ("buzzer_beater", "shot_clock_violation"):
        g.buzzer_deadline = opening + (h.anim.shot.duration * h.anim.shot.release + 0.20 if start == "buzzer_beater" else 0.95)
    g.event("possession_start", off, holder.pid, play_type="pnr" if start == "moving_screen" else "halfcourt")
    yield from g.wait_until_t(opening, opening + g.dt)
    if start in ("buzzer_beater", "toe_on_line", "goaltending"):
        yield from officiating_shot(g, start, h, passer, protector)
        return
    if start == "tov_charge":
        if result := (yield from finish(g, h, PossessionPlan(start), "", False)):
            yield from dead_ball(g, result)
            yield from play_loop(g)
        return
    actor, other, attrs = h, None, {}
    if start == "shot_clock_violation":
        yield from g.wait_until_t(g.buzzer_deadline, 2.)
        kind, attrs = "shot_clock", dict(released_before_buzzer=False)
    elif start == "double_dribble":
        yield from g.gather(h)
        gathered = g.t
        yield from g.wait_until_t(gathered + 0.45, 0.5)
        g.start_dribble(h)
        kind, attrs = start, dict(hold_s=g.t - gathered)
    elif start == "three_seconds":
        entered = g.t
        while g.t - entered <= 3.0:
            if not (0 <= g.c.half_length - side * big.pos[0] <= g.c.ft_line_from_baseline and abs(big.pos[1]) <= g.c.lane_width / 2):
                entered = g.t
            yield
        kind, actor, attrs = start, big, dict(lane_s=g.t - entered)
    elif start == "backcourt_violation":
        g.move(h, [side * 2.2, h.pos[1]], 4.2)
        yield from g.wait_until(lambda: min(side * h.pos[0], side * g.ball.st.pos[0]) >= 1., 10.)
        g.move(h, [-side * 2., h.pos[1]], 4.5)
        yield from g.wait_until(lambda: max(side * h.pos[0], side * g.ball.st.pos[0]) < 0., 10.)
        kind = "backcourt"
    else:
        big.set_action("screen", g.t)
        g.move(guard, big.pos.copy(), 4., face=h.pos.copy())
        g.move(h, guard.pos + [side * 1.5, -1.7], 3.8, face=rim)
        yield from g.wait_until(lambda: g.dist(big.pos, guard.pos) <= g.MIN_SEP + 0.005, 10.)
        g.event("screen", off, big.pid, h.pid, kind="pick", defender=guard.pid)
        plant, across = big.pos.copy(), _u(guard.pos - big.pos)
        big.set_action("ready", g.t)
        g.move(big, plant + across * 1.5, 4., face=h.pos.copy())
        yield from g.wait_until(lambda: (big.pos - plant) @ across >= 0.18 and g.dist(big.pos, guard.pos) <= 0.82, 10.)
        g.screen_contact, kind, actor, other = None, "illegal_screen", big, guard.pid
        attrs = dict(step_m=float((big.pos - plant) @ across), body_distance=g.dist(big.pos, guard.pos))
    dead = _call_tov(g, off, actor, kind, other, foul=(kind == "illegal_screen"), **attrs)
    if start == "double_dribble":
        yield from g.wait_until(lambda: g.ball.dribble_phase >= 0.55, 2.)
    yield from dead_ball(g, dead)
    yield from play_loop(g)


def game_script(g: Game):
    assign_marks(g)
    rng, start = g.rng, g.start
    if start in PLAY_STARTS:
        yield from _resume_after(g, (yield from play_opening(g, start)))
        return
    if start == "jump_ball":
        yield from jump_ball(g)
    elif start == "inbound":
        yield from sideline_inbound(g, team=int(rng.integers(2)), frontcourt=bool(rng.random() < 0.5), cut=False)
    elif start == "free_throw":
        team = int(rng.integers(2))
        g.possession = team
        yield from after_result(g, (yield from free_throws(g, rng.choice(g.team(team)), n=2, makes=[bool(rng.random() < 0.78) for _ in range(2)], cut=False)))
    else:
        team = int(rng.integers(2))
        g.place_halfcourt(team)
        if start == "transition":
            for p in g.players:
                p.pos, p.anim.feet = np.array([-p.pos[0] * 0.6, p.pos[1] * 0.9]) + rng.normal(0, 0.5, 2), None
            g.place_refs()
        g.give_dribble(g.team(team)[0], opening_return=getattr(g, "warmup", 0))
    yield from play_loop(g, fast=start == "transition", hold=getattr(g, "warmup", 0.0) if start in ("halfcourt", "transition") else 0.0)


def shot_clock_violation(g: Game):
    """The shot clock ran out in live play: the same whistle / violation / turnover as the officiating showcase."""
    off, h = g.shot_clock_team, g.holder()
    actor = h if h is not None and h.team == off else g.nearest(g.ball.st.pos[:2], g.team(off))[0]
    return _call_tov(g, off, actor, "shot_clock", released_before_buzzer=False)


def _clocked(g: Game, gen):
    """Run a live possession; a shot clock that runs out (no shot in the air) ends it in a violation."""
    try:
        while True:
            try:
                next(gen)
            except StopIteration as stop:
                return stop.value
            if g.shot_clock_expired():
                gen.close()
                return shot_clock_violation(g)
            yield
    finally:
        gen.close()


def play_loop(g: Game, fast=False, hold=0.0):
    if hold > 0:
        yield from g.wait_until_t(g.t + hold, 5.0)
    while True:
        res = yield from _clocked(g, possession(g, fast=fast))
        fast = False
        if res is None:
            yield
            continue
        fast = yield from after_result(g, res)


def after_result(g: Game, res):
    kind = res.get("kind")
    if kind == "made":
        if g.rng.random() < min(0.8, max(0.0, (g.director.pace - 1.0) * 1.2)) and g.defense_scheme != "press":
            yield from g.wait(g.rng.uniform(0.9, 1.6))
            yield from skip_to_halfcourt(g, 1 - res["team"])
        else:
            yield from inbound_after_make(g, res["team"])
        return False
    if kind == "dead":
        yield from dead_ball(g, res)
        return False
    if kind in ("change", "rebound_def", "steal"):
        g.possession = res["team"]      # the shot clock was reset when the team gained control (Game._update_shot_clock)
        g.event("possession_change", res["team"], res.get("player"), kind=kind)
        return kind == "steal" or g.rng.random() < 0.25
    return False


# ============================================================================ possession & sets
def choose_set(g, outcome):
    key = ("three" if outcome.endswith("three") else "jumper" if outcome.endswith("jumper")
           else "hook" if outcome.endswith("hook") else "inside" if (outcome.endswith(("layup", "floater")) or outcome == "dunk") else None)
    return str(g.tactics_rng.choice(_SET_CHOICES[key])) if key else None


def press_break(g, handler):
    off = handler.team
    wing = next(p for p in g.team(off) if p is not handler and p.role in ("SG", "SF"))
    lane = -math.copysign(1., g.side(off) * handler.pos[1])
    g.move(wing, g.to_court(off, g.c.half_length + 0.8, lane * 4.4), 5.0, face=handler.pos)
    g.start_dribble(handler)
    yield from g.move_wait(handler, g.to_court(off, g.c.half_length + 2.6, -lane * 2.8), 4.6, tol=0.8, timeout=2.4)
    ok = yield from set_pass(g, handler, wing, "chest")
    g.release_all((handler, wing))
    return wing if ok else None


def autonomous_possession(g: Game, h: Person):
    """Run live reads between basketball actions, leaving clock enforcement to _clocked."""
    policy, off = g.strategy, h.team
    rim = g.basket_xy(off)
    g.event("possession_start", off, h.pid, xy=h.pos, plan=None, play_type="autonomous",
            defense_scheme=g.defense_scheme, pnr_coverage=None)
    g.last_pass = None
    g.release_all(g.people)
    policy.active = True
    try:
        while not g.dead_ball and g.holder() is h:
            policy.space_floor(g, h)
            # Let the ball handler face up and let teammates start their cuts.
            if g.shot_clock > 3 and g.dist(h.pos, rim) < 10:
                g.move(h, h.pos.copy(), 1.5, face=rim)
                yield from g.wait(0.35 if g.last_pass else 0.7)
            decision = policy.read(g, h)
            if decision["action"] == "pass":
                mate = g.people[decision["best_receiver"]]
                ok = yield from set_pass(g, h, mate, "chest" if g.dist(h.pos, mate.pos) < 9 else "overhead")
                g.release(h)
                if not ok:
                    return dead_from_state(g) if g.dead_ball else (yield from recover_or_dead(g, off))
                h = mate
            elif decision["action"] == "drive":
                g.event("drive", off, h.pid, xy=h.pos)
                yield from g.dribble_to(h, decision["target_xy"], 5.5, timeout=1.2)
            else:
                distance = decision["distance_m"]
                kind = "layup" if distance < 2.5 else "floater" if distance < 4 else "jump_shot"
                make = policy.rng.random() < decision["make_probability"]
                return (yield from shoot_and_rebound(g, h, kind, make))
        return dead_from_state(g)
    finally:
        policy.active = False
        g.release_all()


def possession(g: Game, plan=None, fast=False, play_type=None, coverage=None, reversal=False):
    rng, b, off = g.rng, g.ball, g.possession
    side, rim = g.side(off), g.c.rim_center(g.side(off))
    if (h := g.holder()) is None:
        h = None if g.dead_ball else (yield from g.chase_loose_ball(kind="recovery"))
        if h is None:
            return dead_from_state(g)
    if h.team != off:
        return dict(kind="change", team=h.team, player=h.pid)
    if h.act.name == "pickup" and b.state == Ball.HELD:
        yield from g.wait_until(lambda: b.st.pos[2] >= 0.4 * h.body.height or not h.act_locked, ACTIONS["pickup"].duration)
    if g.strategy is not None and plan is None and play_type is None:
        return (yield from autonomous_possession(g, h))
    plan = plan or g.director.next_plan(fast_break=fast)
    if play_type is None and plan.vary_moves and not plan.fast_break and not g.director.directed_sequence:
        play_type = choose_set(g, plan.outcome)
    legacy_screen = play_type is None and plan.pick_and_roll and plan.n_passes > 0 and h.role in ("PG", "SG") and not plan.fast_break
    tag = play_type or ("transition" if plan.fast_break else "pnr" if legacy_screen else "halfcourt")
    coverage = (coverage or str(g.tactics_rng.choice(("drop", "switch", "hedge")))) if (tag == "pnr" and g.defense_scheme == "man") else None
    g.event("possession_start", off, h.pid, xy=h.pos, plan=plan.outcome, play_type=tag, defense_scheme=g.defense_scheme, pnr_coverage=coverage)
    offense, defense = g.team(off), g.team(1 - off)
    g.release_all(g.people)
    finish_kind, make = FINISH_KIND.get(plan.outcome, ("jump_shot", True))
    special_pass, in_front = plan.outcome in ("steal_pass", "deflection", "tov_bad_pass_oob", "alley_oop"), np.linalg.norm(h.pos - rim[:2]) < 9.5
    if plan.vary_moves and finish_kind == "dunk" and h.anim.move_rng.random() < 0.5:
        finish_kind = "dunk_onehand"
    elif plan.vary_moves and plan.outcome in ("make_layup", "miss_layup"):
        finish_kind = str(h.anim.move_rng.choice(LAYUPS))
    if plan.fast_break and plan.outcome in ("make_layup", "miss_layup", "dunk", "block", "foul_shooting", "and_one"):
        g.event("fast_break", off, h.pid, xy=h.pos)
        yield from g.dribble_to(h, rim[:2] + _u(h.pos - rim[:2]) * 3.2, h.max_speed * 0.92, timeout=6.0)
        return (yield from finish(g, h, plan, finish_kind if finish_kind in (*DUNKS, *LAYUPS) else "layup", plan.outcome != "miss_layup"))
    if g.defense_scheme == "press" and side * h.pos[0] < 0:
        if (h := (yield from press_break(g, h))) is None:
            return None
        in_front = g.dist(h.pos, rim[:2]) < 9.5
    if not in_front:
        yield from g.dribble_to(h, g.spots(off)["top"] + rng.normal(0, 1.0, 2), rng.uniform(4.0, 6.5), timeout=8.0)
    g.release(h)
    if play_type is not None:
        try:
            finisher = yield from run_set(g, h, play_type, plan, coverage, reversal)
            if finisher is None or g.holder() is not finisher:
                return None
            g.release_all(defense + [finisher])
            if plan.outcome.endswith("three") and play_type in ("horns", "post_iso") and g.dist(finisher.pos, rim[:2]) < 4.5:
                finish_kind = "layup" if play_type == "horns" else "hook_shot"
                plan = replace(plan, outcome=("make_" if make else "miss_") + ("layup" if play_type == "horns" else "hook"))
            return (yield from finish(g, finisher, plan, finish_kind, make, fadeaway=play_type == "post_iso" and plan.outcome.endswith("jumper")))
        finally:
            g.release_all()

    did_pnr, last_pass = False, None
    for i in range(plan.n_passes):
        if (h := g.holder()) is None or h.team != off:
            break
        if plan.pick_and_roll and not did_pnr and h.role in ("PG", "SG") and i == 0:
            did_pnr = True
            yield from pick_and_roll(g, h, coverage=coverage)
            if (h := g.holder()) is None:
                break
        elif rng.random() < 0.55 / g.director.pace:
            g.start_dribble(h)
            d = g.basket_xy(off) - h.pos
            g.move(h, clamp_court(g, h.pos + _u(d) * rng.uniform(0.5, 2.5) + _perp(d) / max(np.linalg.norm(d), 1) * rng.uniform(-3, 3), 0.8), rng.uniform(2.0, 4.5))
            if plan.vary_moves and h.anim.move_rng.random() < 0.42:
                yield from g.dribble_move(h, str(h.anim.move_rng.choice(("behind_back", "hesitation", "spin_move"))))
            yield from g.wait_arrive(h, 0.6, 2.5)
        last = special_pass and i == plan.n_passes - 1
        mates = [min([p for p in offense if p.pid != h.pid], key=lambda p: p.pos[1])] if last and plan.outcome == "tov_bad_pass_oob" else [p for p in offense if p.pid != h.pid]
        weights = np.array([1.0 / (1 + abs(np.linalg.norm(p.pos - h.pos) - 6.0)) for p in mates])
        if plan.outcome in ("make_three", "miss_three") and i == plan.n_passes - 1:
            weights *= np.array([3.0 if g.c.is_three(p.pos, side) else 0.4 for p in mates])
        r = mates[rng.choice(len(mates), p=weights / weights.sum())]
        if last and plan.outcome in ("steal_pass", "deflection"):
            thief = next((d for d in defense if d.mark == r.pid), g.people[r.mark] if r.mark is not None else g.nearest(r.pos, defense)[0])
            if (yield from g.do_pass(h, r, outcome="intercepted" if plan.outcome == "steal_pass" else "deflected", thief=thief)) == "intercepted":
                return dict(kind="steal", team=thief.team, player=thief.pid)
            return (yield from recover_or_dead(g, off, prefer_team=1 - off))
        if last and plan.outcome == "tov_bad_pass_oob":
            g.oob_check = True
            yield from g.do_pass(h, r, outcome="oob")
            yield from g.wait_until(lambda: g.dead_ball or b.state in (Ball.HELD, Ball.DRIBBLE), 3.0)
            if g.dead_ball:
                g.event("turnover", off, h.pid, xy=h.pos, kind="bad_pass")
                return dict(kind="dead", reason="out_of_bounds", team=1 - off, spot=b.st.pos[:2].copy())
            return (yield from recover_or_dead(g, off))
        if last and plan.outcome == "alley_oop":
            return (yield from alley_oop(g, h, r))
        if (yield from g.do_pass(h, r)) != "complete":
            if g.dead_ball:
                return dict(kind="dead", reason="out_of_bounds", team=1 - off, spot=b.st.pos[:2].copy())
            if (rec := (yield from g.chase_loose_ball(prefer_team=None, kind="recovery"))) is None:
                return dead_from_state(g)
            if rec.team != off:
                return dict(kind="steal", team=rec.team, player=rec.pid)
        else:
            last_pass = (h.pid, r.pid, g.t)
        if (h := g.holder()) is None:
            break
        if rng.random() < 0.5 / g.director.pace:
            if plan.vary_moves and g.dist(h.pos, rim[:2]) > 4. and h.anim.move_rng.random() < 0.35:
                yield from g.pump_fake(h)
            h.set_action("triple_threat", g.t, lock=False)
            h.face = rim[:2].copy()
            yield from g.wait(rng.uniform(0.3, 0.9))
            h.face = None
    if (h := g.holder()) is None or h.team != off:
        return dict(kind="change", team=h.team, player=h.pid) if h is not None else None
    g.last_pass = last_pass
    return (yield from finish(g, h, plan, finish_kind, make))


def run_set(g, handler, play, plan, coverage, reversal):
    team = g.team(handler.team)
    if handler.role in ("PF", "C"):
        if not (yield from set_pass(g, handler, team[0], "chest")):
            return None
        handler = team[0]
    h = handler
    shooter, weak, four, big = (p for p in team if p is not h)
    off, sp, rim = h.team, g.spots(h.team), g.basket_xy(h.team)
    roles = (h, shooter, weak, four, big)
    for p, spot in zip(roles, SET_SPOTS[play]):
        p.spot = spot
        g.move(p, sp[spot], 4.5, face=rim if p is h else h.pos)
    if g.ball.state == Ball.HELD:
        g.start_dribble(h)
    yield from g.wait_until(lambda: all(g.dist(p.pos, p.target) < 0.8 for p in roles), 3.2)
    g.last_pass, three = None, plan.outcome.endswith("three")

    if play == "pnr":
        read = "kickout" if three else ("roller" if (plan.outcome.endswith(("layup", "floater")) or plan.outcome == "dunk") and coverage != "drop" else "handler")
        if (yield from pick_and_roll(g, h, coverage, four, read)) is None or read == "handler":
            return h
        if read == "roller":
            g.move(four, sp["block_l"], 4.8)
            return four if (yield from set_pass(g, h, four, "bounce")) else None
        helper = defender_of(g, weak)
        yield from _pull_help(g, helper, four.pos, weak, h.pos, cond=lambda: g.dist(helper.pos, weak.pos) > 3., timeout=1.25)
        return weak if (yield from set_pass(g, h, weak, "skip")) else None
    if play == "dho":
        if not (yield from set_pass(g, h, big, "chest")):
            return None
        g.move(big, big.pos.copy(), 0., face=shooter.pos)
        yield from g.move_wait(shooter, big.pos + _u(shooter.pos - big.pos) * 1.15, 4.5, face=big.pos, tol=0.45, timeout=2.2)
        return shooter if (yield from set_pass(g, big, shooter, "handoff")) else None
    if play == "pindown":
        plant = sp["corner_l"] + 0.38 * (sp["wing_l"] - sp["corner_l"]) - g.side(off) * np.array([0., 0.75])
        yield from g.move_wait(four, plant, 4.8, face=shooter.pos, tol=0.45, timeout=2.4)
        _plant_screen(g, four, shooter, shooter.pos, kind="pindown")
        yield from g.move_wait(shooter, plant + np.array([0., g.side(off) * 0.9]), 4.6, tol=0.55, timeout=1.8)
        yield from g.move_wait(shooter, sp["wing_l"] if three else sp["elbow_l"], 4.7, tol=0.35, timeout=2.5)
        return shooter if (yield from set_pass(g, h, shooter, "chest")) else None
    if play == "horns":
        if not (yield from set_pass(g, h, big, "chest")):
            return None
        g.move(big, big.pos.copy(), 0., face=rim)
        g.move(h, sp["block_r"], 5.4)
        g.event("backdoor_cut", off, h.pid, big.pid, xy=h.pos)
        yield from g.wait_until(lambda: g.dist(h.pos, rim) < 4.0, 2.2)
        if three:
            help_def = defender_of(g, weak)
            yield from _pull_help(g, help_def, sp["block_r"], weak, big.pos, dist=1.0, cond=lambda: g.dist(help_def.pos, h.pos) < 2.3, timeout=1.5)
            if g.dist(help_def.pos, weak.pos) > 3.:
                return weak if (yield from set_pass(g, big, weak, "skip")) else None
        return h if (yield from set_pass(g, big, h, "bounce")) else None
    if play == "post_iso":
        big.set_action("post_up", g.t, lock=False)
        g.move(big, sp["block_l"], 1., face=h.pos)
        yield from g.wait(0.35)
        if not (yield from set_pass(g, h, big, "chest")):
            return None
        if not three:
            return big
        primary, helper = defender_of(g, big), defender_of(g, weak)
        if helper is primary:
            helper, _ = g.nearest(weak.pos, g.team(1 - off), exclude=(primary.pid,))
        g.move(big, big.pos.copy(), 0., face=weak.pos)
        yield from _pull_help(g, helper, big.pos, weak, big.pos, dist=1.1, speed=6.0, tol=0.65, timeout=3.4)
        if g.dist(helper.pos, big.pos) > 2.0 or g.dist(primary.pos, big.pos) > 2.4:
            return big
        orig_mark, helper.mark = helper.mark, big.pid
        g.event("double_team", helper.team, helper.pid, big.pid, xy=helper.pos, on_ball_defender=primary.pid)
        try:
            ok = yield from set_pass(g, big, weak, "skip")
        finally:
            helper.mark = orig_mark
        return weak if ok else None

    if reversal:
        if not (yield from set_pass(g, h, shooter, "chest")):
            return None
        h, shooter = shooter, h
        g.start_dribble(h)
    helper, lane = defender_of(g, weak), rim + _u(h.pos - rim) * 3.1
    move = str(g.tactics_rng.choice(("hesitation", "behind_back", "spin_move")))
    fake = move == "hesitation" and g.tactics_rng.random() < 0.4
    if fake:
        yield from g.gather(h)
        yield from g.pump_fake(h)
        g.start_dribble(h)
    g.move(h, lane, 4.3)
    g.event("drive", off, h.pid, xy=h.pos, kind="pump_fake" if fake else move)
    if not fake:
        yield from g.dribble_move(h, move)
    g.move(helper, lane + _u(weak.pos - lane) * 1.2, 5.5, face=h.pos)
    yield from g.wait_arrive(h, 0.65, 1.8)
    yield from g.wait_arrive(helper, 0.9, 1.1)
    if not (yield from set_pass(g, h, weak, "skip")):
        return None
    if reversal or g.tactics_rng.random() < 0.45:
        return shooter if (yield from set_pass(g, weak, shooter, "chest")) else None
    return weak


# ============================================================================ finishes & actions
def _finish_non_shot(g: Game, h: Person, out: str, rim):
    rng, b, off = g.rng, g.ball, h.team
    if out == "steal_dribble":
        return (yield from strip(g, h))
    if out == "tov_travel":
        yield from g.gather(h, "hold")
        g.move(h, h.pos + _u((-h.pos if g.dist(h.pos, rim[:2]) < 4.0 else rim[:2]) - h.pos) * 4.0, 2.2)
        yield from g.wait_until(lambda: g.footwork.holder == h.pid and g.footwork.steps >= 3, 3.0)
        if g.footwork.steps < 3 or g.dead_ball:
            g.release(h)
            return None
        yield from g.wait(1 / g.fps)
        return _call_tov(g, off, h, "travel")
    if out == "tov_step_out":
        W = g.c.half_width
        tgt = np.array([np.clip(h.pos[0] + rng.uniform(-2, 2), -g.c.half_length + 1, g.c.half_length - 1), -(W + 0.12)])
        g.start_dribble(h)
        g.move(h, tgt, 3.5)
        yield from g.wait_until(lambda: h.pos[1] < -W - 0.05, 3.0 + g.dist(h.pos, tgt) / 3.0)
        if h.pos[1] >= -W - 0.05:
            g.release(h)
            return None
        g.whistle("out_of_bounds", off, h.pid, how="stepped_out")
        g.event("turnover", off, h.pid, xy=h.pos, kind="stepped_out_of_bounds")
        return dict(kind="dead", reason="out_of_bounds", team=1 - off, spot=h.pos.copy())
    d = defender_of(g, h)
    g.start_dribble(h)
    if out == "tov_charge":
        spot = h.pos + _u(rim[:2] - h.pos) * np.clip(np.linalg.norm(rim[:2] - h.pos) - 1.5, 0.9, 4.0)
        g.move(h, h.pos.copy(), 0.0, face=spot)
        yield from g.move_wait(d, spot, d.max_speed, face=h.pos, tol=0.45, timeout=1.6)
        g.move(d, d.pos.copy(), 0.0, face=h.pos)
        g.event("drive", off, h.pid, xy=h.pos)
        deadline = g.t + 3.0
        while g.dist(h.pos, d.pos) > 0.75 and g.t < deadline:
            g.move(h, d.pos.copy(), 6.0)
            yield
        if (contact := g.dist(h.pos, d.pos)) > 0.75:
            h.target = h.pos.copy()
            g.release_all((h, d))
            return None
        normal = _u(d.pos - h.pos)
        closing = max(0., float((h.vel - d.vel) @ normal))
        # Share the normal impulse, then let the attacker brake and take a
        # short recovery step. Preserve tangential momentum on glancing hits.
        impulse = 0.58 * closing * normal
        h.vel -= impulse
        d.vel += impulse
        g.move(h, h.pos - normal * min(0.20, 0.10 * closing), 1.8, face=d.pos.copy())
        slide = min(0.89, 0.69 + 0.09 * closing)
        g.move(d, d.pos + normal * slide, 2.0, face=h.pos.copy())
        d.set_action("charge_fall", g.t)
        res = _call_tov(g, off, h, "offensive_charge", d.pid, foul=True, dead_reason="offensive_foul", body_distance=contact)
        # Preserve exact whistle kind = "offensive_foul" on the emitted whistle event.
        next(e for e in reversed(g.events) if e.type == "whistle").attrs["kind"] = "offensive_foul"
        yield from g.gather(h, "hold")
        return res
    g.move(d, h.pos + _u(rim[:2] - h.pos) * 0.88, d.max_speed, face=h.pos)
    yield from g.wait(0.5)
    d.set_action("steal_reach", g.t, aim=b.st.pos.copy())
    yield from g.wait(0.3)
    g.whistle("personal_foul", 1 - off, d.pid)
    g.event("foul", 1 - off, d.pid, h.pid, xy=h.pos, kind="reach_in")
    yield from g.gather(h, "hold")
    return dict(kind="dead", reason="personal_foul", team=off, spot=h.pos.copy())


def finish(g: Game, h: Person, plan, kind, make, bank=False, fadeaway=False):
    rng, b, off, out = g.rng, g.ball, h.team, plan.outcome
    side, rim = g.side(off), g.c.rim_center(g.side(off))
    if out in ("steal_dribble", "tov_travel", "tov_step_out", "tov_charge", "foul_reach"):
        return (yield from _finish_non_shot(g, h, out, rim))

    if out in ("make_three", "miss_three", "stepback_three"):
        if out == "stepback_three" or (b.state == Ball.DRIBBLE and g.c.is_three(h.pos, side)
                                      and g.dist(defender_of(g, h).pos, h.pos) < 1.8 and rng.random() < 0.30):
            fadeaway = yield from stepback(g, h)
        if not g.c.is_three(h.pos, side):
            fadeaway = False
            tgt = rim[:2] + _u(h.pos - rim[:2]) * (g.c.three_radius + rng.uniform(0.4, 1.2))
            if abs(tgt[1]) > g.c.three_corner_dist - 0.2 and g.c.half_length - side * tgt[0] < g.c.three_corner_x_len:
                tgt[1] = np.sign(tgt[1]) * (g.c.half_width - 0.6)
            yield from g.dribble_to(h, clamp_court(g, tgt, 0.5), 4.0, timeout=3.5)
    elif kind == "jump_shot" and not fadeaway and out not in ("putback", "outlet_finish"):
        dist = np.linalg.norm(h.pos - rim[:2])
        if dist > g.c.three_radius - 0.4 or dist < 3.5:
            d, a_off = _u(h.pos - rim[:2]), rng.uniform(-0.6, 0.6)
            ca, sa = math.cos(a_off), math.sin(a_off)
            tgt = rim[:2] + np.array([d[0] * ca - d[1] * sa, d[0] * sa + d[1] * ca]) * rng.uniform(4.0, g.c.three_radius - 1.0)
            if dist > 7:
                g.event("drive", off, h.pid, xy=h.pos)
            yield from g.dribble_to(h, clamp_court(g, tgt, 0.8), rng.uniform(4.0, 6.0), timeout=3.5)
    elif kind == "hook_shot":
        block = rim[:2] + 1.8 * np.array([-0.8 * side, math.copysign(0.6, h.pos[1])])
        g.event("drive", off, h.pid, xy=h.pos)
        g.start_dribble(h)
        yield from g.move_wait(h, block, 3.4, face=rim[:2], tol=0.45, timeout=3.0 + g.dist(h.pos, block) / 3.4)
        if g.dist(h.pos, block) > 0.65:
            g.release(h)
            return None
    elif kind == "reverse_layup":
        lane = math.copysign(1.0, h.pos[1])
        g.event("drive", off, h.pid, xy=h.pos)
        yield from g.dribble_to(h, rim[:2] + np.array([-side * 0.92, lane * 2.2]), 4.6, timeout=4.0)
        far = rim[:2] + np.array([-side * 1.08, -lane * 1.65])
        g.move(h, far, 3.4, face=far)
        yield from g.wait_until(lambda: h.pos[1] * lane < 1.05, 2.0)
    elif not bank and kind in (*LAYUPS, *DUNKS, "floater"):
        approach_d = _APPROACH_DIST[kind]
        g.event("drive", off, h.pid, xy=h.pos, **({"kind": "pump_fake"} if g.t - h.last_fake < 1.2 else {}))
        ang0 = math.atan2(h.pos[1] - rim[1], h.pos[0] - rim[0])
        g.start_dribble(h)
        g.move(h, rim[:2] + np.array([math.cos(ang0), math.sin(ang0)]) * approach_d, rng.uniform(5.0, 7.0))
        if plan.vary_moves and g.dist(h.pos, rim[:2]) > 6 and h.anim.move_rng.random() < 0.32:
            yield from g.dribble_move(h, str(h.anim.move_rng.choice(("behind_back", "hesitation", "spin_move"))))
        yield from g.wait_until(lambda: g.dist(h.pos, rim[:2]) < approach_d + (0.25 if kind in DUNKS else 1.4), 4.0)

    return (yield from shoot_and_rebound(g, h, kind, make, plan, bank, fadeaway))


def shoot_and_rebound(g: Game, h: Person, kind, make, plan=None, bank=False, fadeaway=False):
    """Shared shot mechanics. Unscripted rebounds go to the first successful chaser."""
    rng, b, off, out = g.rng, g.ball, h.team, plan.outcome if plan is not None else None
    side, rim, defense = g.side(off), g.c.rim_center(g.side(off)), g.team(1 - off)
    blocker = fouler = None
    if out == "block":
        blocker = min([d for d in defense if d.role in ("C", "PF")] + [defender_of(g, h)], key=lambda d: np.linalg.norm(d.pos - h.pos))
        make, kind = False, (kind if kind in ("jump_shot", "layup") else "layup")
    if out in ("foul_shooting", "and_one"):
        fouler, make = defender_of(g, h), (out == "and_one")
    if not bank and kind in ("layup", "finger_roll", "floater"):
        h.target, h.speed_cap = rim[:2] + _u(h.pos - rim[:2]) * (1.65 if kind == "finger_roll" else 0.6), 3.0
    if (yield from g.do_shot(h, kind=kind, make=make, blocker=blocker, fouler=fouler, bank=bank, fadeaway=fadeaway)) is None:
        return None
    pts = b.shot_info["points"]
    if fouler is not None:
        g.whistle("shooting_foul", 1 - off, fouler.pid, keep_ball_live=True)
        g.event("foul", 1 - off, fouler.pid, h.pid, xy=h.pos, kind="shooting")
        g.signal_ref(h.pos, "ref_foul", delay=0.15)

    yield from g.wait_until(lambda: (
        (out == "putback" and not b.shot_info["planned_make"] and b.shot_info.get("rim_contact") and g.dist(b.shot_info["xy"], rim[:2]) < 3.0)
        or (out != "putback" and not b.shot_info["planned_make"] and b.shot_info.get("rim_contact")
            and (g.dist(b.st.pos[:2], rim[:2]) > 0.45 or b.st.vel[2] < 0))
        or b.made_flag or b.flight_kind == "deflect" or b.state != Ball.FLIGHT
        or (b.shot_info and g.t - b.shot_info["t"] > 0.25 and b.st.pos[2] < 2.2 and b.st.vel[2] < 0)
    ), 3.0)
    if b.made_flag:
        if g.last_pass is not None and g.last_pass[1] == h.pid and g.t - g.last_pass[2] < 4.0:
            g.event("assist", off, g.last_pass[0], h.pid)
        if fouler is not None:
            g.event("and_one", off, h.pid, fouler.pid, xy=h.pos)
            yield from g.wait(0.8)
            return dict(kind="dead", reason="shooting_foul", team=off, shooter=h.pid, n_ft=1)
        if rng.random() < 0.35:
            cel = rng.choice(["fist_pump", "celebrate"]) if kind not in DUNKS else "celebrate"
            yield from g.wait_until(lambda: not h.airborne, 2.0)
            h.set_action(cel, g.t)
        return dict(kind="made", team=off, player=h.pid, points=pts)
    if not (b.shot_info or {}).get("blocked"):
        g.event("missed", off, h.pid, xy=h.pos, kind=b.shot_info["kind"], points=pts, miss_type=b.shot_info.get("miss_type"))
    if fouler is not None:
        yield from g.wait(0.6)
        return dict(kind="dead", reason="shooting_foul", team=off, shooter=h.pid, n_ft=3 if pts == 3 else 2)
    if plan is None:
        return (yield from recover_or_dead(g, off, kind="rebound", other_kind="rebound_def"))
    rec = (yield from g.chase_loose_ball(kind="recovery")) if (b.shot_info or {}).get("blocked") else (
        yield from g.chase_loose_ball(prefer_team=off if plan.rebound_team == "off" or out == "putback" else 1 - off))
    if rec is None:
        return dead_from_state(g)
    if rec.team == off and (out == "putback" or (rng.random() < 0.4 and np.linalg.norm(rec.pos - rim[:2]) < 2.5)):
        g.event("putback_attempt", off, rec.pid, xy=rec.pos)
        gather = rim[:2] + np.array([-side, math.copysign(0.8, rec.pos[1])])
        g.move(rec, gather, 5.5, face=rim[:2])
        helper, _ = g.nearest(rec.pos, [d for d in defense if not d.act_locked])
        if helper is not None:
            shoulder = _perp(_u(gather - rec.pos))
            g.move(helper, gather + (-shoulder if (helper.pos - rec.pos) @ shoulder < 0 else shoulder), helper.max_speed, face=rec.pos)
        yield from g.wait_until(lambda: g.dist(rec.pos, gather) < 1.15, 0.65)
        if helper is not None:
            g.release(helper)
        res2 = yield from g.do_shot(rec, kind="layup", make=True)
        g.release(rec)
        yield from g.wait_until(lambda: b.made_flag or b.state != Ball.FLIGHT, 2.5)
        if b.made_flag:
            return dict(kind="made", team=off, player=rec.pid, points=2)
        if res2 is not None:
            g.event("missed", off, rec.pid, xy=rec.pos, kind="layup", points=2, miss_type=(b.shot_info or {}).get("miss_type"))
        return (yield from recover_or_dead(g, off, prefer_team=1 - off, kind="rebound", other_kind="change"))
    return dict(kind="rebound_off" if rec.team == off else "rebound_def", team=rec.team, player=rec.pid)


def _strip_direction(g, h, d):
    outward, origin = _u(d.pos - h.pos), g.ball.st.pos[:2]
    flank = _perp(outward)
    lanes = [end for sign in (-1, 1) if g.c.in_bounds(end := origin + 1.6 * outward + sign * 3.0 * flank, margin=0.65)]
    if not lanes:
        lanes = [end for step in ((3.6, 0), (-3.6, 0), (0, 3.6), (0, -3.6)) if g.dist(origin, end := clamp_court(g, origin + step, 0.9)) >= 3.5]
    others = [p for p in g.players if p is not d]
    def _score(end):
        u = _u(end - origin)
        # Keep the initial strip trajectory clear of the defender's own legs while favoring open court
        clr_d = min(g.dist(d.pos, origin + s * u) for s in (0.25, 0.50, 0.75))
        clr_o = min(g.dist(p.pos, pt) for p in others for pt in ((origin + end) / 2, end))
        return (clr_d >= 0.42, clr_o)
    return _u(max(lanes, key=_score) - origin) if lanes else _u(-origin)


def strip(g: Game, h: Person):
    rng, b, d = g.rng, g.ball, defender_of(g, h)
    g.start_dribble(h)
    rim = g.c.rim_center(g.side(h.team))
    g.move(h, clamp_court(g, h.pos + _u(rim[:2] - h.pos) * 2.0 + rng.normal(0, 1, 2), 0.8), 3.0)
    deadline = g.t + 2.5
    while g.t < deadline:
        g.move(d, h.pos + 0.22 * h.vel + _u(b.st.pos[:2] - h.pos) * 0.75, d.max_speed, face=b.st.pos[:2])
        if g.dist(d.pos, h.pos) < 1.10 and 0.25 < b.dribble_phase < 0.35:
            break
        yield
    lead = g.action_lead("steal_reach")
    aim = np.array([b.st.pos[0] + h.vel[0] * lead, b.st.pos[1] + h.vel[1] * lead,
                    b.dribble_height((b.dribble_phase + lead / b.dribble_period) % 1, g.c.ball_radius)])
    d.set_action("steal_reach", g.t, aim=aim, mirror=(g.dist(d.joints[J["l_shoulder"]], aim) < g.dist(d.joints[J["r_shoulder"]], aim)) != d.left_handed)

    def _track():
        d.act.aim = b.st.pos + np.r_[h.vel * max(0.0, d.act.t0 + lead - g.t), 0.0]
        g.move(d, h.pos + _u(b.st.pos[:2] - h.pos) * 0.72, d.max_speed, face=b.st.pos[:2])

    contact, _ = yield from g.await_contact(d, d.act.t0 + lead + 0.16, keep=lambda: b.holder == h.pid, tick=_track)
    g.release_all((d, h))
    if contact is None:
        return None
    g.deflect_ball(b.st.pos, np.r_[_strip_direction(g, h, d) * rng.uniform(2.4, 3.8), -rng.uniform(2.5, 3.8)], d, spin=rng.normal(0, 10, 3))
    g.event("deflection", d.team, d.pid, h.pid, xy=b.st.pos[:2], kind="strip")
    for p in (d, h):
        p.set_action("idle", g.t, lock=False)
    g.oob_check, rec = True, None
    while rec is None and not g.dead_ball:
        rec = yield from g.chase_loose_ball(prefer_team=d.team, kind="recovery")
    if rec is None:
        return dead_from_state(g)
    if rec.team == h.team:
        return dict(kind="rebound_off", team=rec.team, player=rec.pid)
    g.event("steal", d.team, d.pid, h.pid, xy=d.pos, kind="strip")
    g.event("turnover", h.team, h.pid, d.pid, xy=h.pos, kind="lost_ball")
    return dict(kind="steal", team=rec.team, player=rec.pid)


def pick_and_roll(g: Game, h: Person, coverage=None, screener=None, read="handler"):
    rng, off = g.rng, h.team
    screener = screener or next(p for p in g.team(off) if p.role in ("C", "PF") and p is not h)
    d, rim, side_sgn = defender_of(g, h), g.c.rim_center(g.side(off)), rng.choice([-1, 1])
    toward = _u(rim[:2] - h.pos)
    lat = _perp(toward) * side_sgn
    g.start_dribble(h)
    g.move(h, h.pos - lat * 0.8, 1.5)
    deadline = g.t + 3.5
    while g.t < deadline:
        spot = d.pos + 0.15 * d.vel + lat * 0.80 + toward * 0.15
        g.move(screener, spot, 5.0, face=h.pos)
        if g.dist(screener.pos, spot) < 0.55 and g.dist(screener.pos, d.pos) < 1.35:
            break
        yield
    else:
        g.release_all((screener, h))
        return
    _plant_screen(g, screener, h, h.pos, speed=0.3, read=read, coverage=coverage)
    yield from g.wait(0.15)
    yield from g.wait_until(lambda: g.ball.dribble_phase > 0.90 or g.ball.dribble_phase < 0.08, 0.8)
    g.move(h, clamp_court(g, screener.pos + lat * 1.4 + toward * 2.5, 0.8), 5.5)
    d.move_locked, d.target, d.speed_cap = True, screener.pos - lat * 0.9 - toward * 0.6, 3.0
    big_def = defender_of(g, screener)
    if coverage == "switch":
        big_def.mark, d.mark = h.pid, screener.pid
        g.release(d)
        g.event("switch", d.team, d.pid, big_def.pid, xy=screener.pos, guarding_pid=d.mark, other_guarding_pid=big_def.mark)
    elif coverage == "drop":
        g.move(big_def, rim[:2] + _u(h.pos - rim[:2]) * 2.6, 5.2, face=h.pos)
    elif coverage == "hedge":
        g.move(big_def, screener.pos + lat * 1.3 + toward * 0.7, 6., face=h.pos)
    yield from g.wait(0.9)
    g.release_all((big_def, d))
    screener.set_action("idle", g.t, lock=False)
    g.move(screener, rim[:2] + _u(screener.pos - rim[:2]) * 2.0, 5.5)
    g.event("roll", off, screener.pid, xy=screener.pos)
    yield from g.wait_arrive(h, 0.8, 1.5)
    g.release_all((screener, h))
    return screener


def alley_oop(g: Game, passer: Person, receiver: Person):
    b, off, side = g.ball, passer.team, g.side(passer.team)
    rim = g.c.rim_center(side)
    yield from g.gather(passer)
    clamp_rel = lambda lim_y: (r if -side * (r := receiver.pos - rim[:2])[0] >= 0.45 else np.array([-side * 0.75, np.clip(r[1], -lim_y, lim_y)]))
    approach = rim[:2] + _u(clamp_rel(1.4)) * 1.4
    g.move(receiver, approach, min(receiver.max_speed, 4.5))
    g.event("cut", off, receiver.pid, xy=receiver.pos)
    yield from g.wait_arrive(receiver, 2.0, 3.0)
    passer.face = rim[:2]
    passer.set_action("pass_overhead", g.t)
    passer.act.pass_target = receiver.pid
    yield from g.wait_until_t(g.t + g.action_lead("pass_overhead", "release"), 1.0)
    T = max(0.75, g.dist(passer.pos, approach) / 9.0, 0.45 + g.dist(receiver.pos, approach) / 3.5)
    meet = np.r_[rim[:2] + _u(clamp_rel(1.2)) * 0.58, min(g.c.rim_height + 0.16, receiver.body.reach + 0.83)]
    src = b.st.pos.copy()
    v, T = g.plan_pass_velocity(src, meet, "lob", T)
    g.set_ball_flight("pass", src, v)
    g.event("pass", off, passer.pid, receiver.pid, xy=passer.pos, kind="lob")
    t_meet = g.t + T
    g.move(receiver, meet[:2] + _u(receiver.pos - meet[:2]) * 0.20, receiver.max_speed, face=rim[:2])
    yield from g.wait_until_t(t_meet - ACTIONS["dunk"].duration * 0.60, 2.0)
    receiver.set_action("dunk", g.t, aim=rim + np.array([0, 0, 0.24]) + np.r_[_u(receiver.pos - rim[:2]) * 0.06, 0])
    receiver.act.lob_target, receiver.target = meet, rim[:2] + _u(receiver.pos - rim[:2]) * DUNK_HIP_OFFSET
    release = receiver.act.t0 + g.action_lead("dunk", "release")
    g.schedule_catch(receiver, t_meet, deadline=release)
    yield from g.contest_dunk(receiver)
    yield from g.wait_until(lambda: b.catch_by is None or g.dead_ball, max(0, release - g.t) + g.dt)
    b.catch_by = None
    if g.holder() is not receiver:
        g.release(receiver)
        return (yield from recover_or_dead(g, off, other_kind="change"))
    g.event("catch", off, receiver.pid, passer.pid, xy=receiver.pos, kind="alley_oop")
    yield from g.wait_until_t(release, 1.0)
    src = b.st.pos.copy()
    eff, res = g.plan_dunk_or_shot(src, side, "dunk", True)
    fin_kind = "alley_oop_dunk" if eff in DUNKS else "alley_oop_layup"
    g.launch_shot(receiver, src, res["vel"], res["spin"], fin_kind, 2, True, {} if eff in DUNKS else res)
    yield from g.wait_until(lambda: b.made_flag, 1.2)
    if b.made_flag:
        g.event("assist", off, passer.pid, receiver.pid)
        return dict(kind="made", team=off, player=receiver.pid, points=2)
    g.event("missed", off, receiver.pid, xy=receiver.pos, kind=fin_kind, points=2)
    return (yield from recover_or_dead(g, off, prefer_team=1 - off, kind="rebound", other_kind="rebound_def"))


# ============================================================================ restarts
def camera_cut(g: Game, reason):
    g.event("camera_cut", None, None, kind=reason)
    g.cut_flag = True
    for p in g.people:
        p.turn_rate, p.anim.feet, p.vel = 0.0, None, np.zeros(2)


def inbound_after_make(g: Game, scored_team):
    rng, new = g.rng, 1 - scored_team
    g.possession, g.oob_check = new, False
    g.event("possession_change", new, None, kind="made_basket")
    side_def, L = g.side(scored_team), g.c.half_length
    inb, pg, defenders = [p for p in g.team(new) if p.role in ("C", "PF")][rng.integers(2)], g.team(new)[0], g.team(scored_team)
    for d, tgt in zip(defenders, g._zone_spots(scored_team, g.basket_xy(new))):
        g.release(d) if g.defense_scheme == "press" else g.move(d, tgt, 4.6)
        if not d.airborne and not d.act_locked:
            d.set_action("idle", g.t, lock=False)
    yield from g.wait(rng.uniform(0.2, 0.6))
    if (yield from g.chase_loose_ball(kind="recovery", candidates=[inb], timeout=4.0)) is None:
        camera_cut(g, "inbound_retrieval")
        g.give_hold(inb)
    g.move(pg, np.array([side_def * (L - rng.uniform(3.5, 6.0)), rng.choice([-1, 1]) * rng.uniform(2.5, 5.5)]), 5.0)
    yield from g.move_wait(inb, np.array([side_def * (L + 0.7), np.clip(inb.pos[1], -2.5, 2.5) + rng.uniform(-1, 1)]), 3.5, tol=0.5, timeout=3.0)
    inb.face = pg.pos.copy()
    yield from g.wait(rng.uniform(0.2, 0.6))
    g.event("inbound", new, inb.pid, pg.pid, xy=inb.pos)
    g.oob_check = True
    g.release_all(defenders)
    yield from g.do_pass(inb, pg, kind="chest")
    g.release(inb)
    g.reset_shot_clock(team=new)
    if (h := g.holder()) is not None:
        g.start_dribble(h)


def dead_ball(g: Game, res):
    rng, reason, h, focus_xy = g.rng, res.get("reason"), g.holder(), g.ball.st.pos[:2].copy()
    for p in g.players:
        if p.act.name != "charge_fall" and (p is not h or reason != "out_of_bounds"):
            mr = p.anim.move_rng
            drift = p.vel * 0.4 if np.linalg.norm(p.vel) > 0.35 else _u(focus_xy - p.pos) * float(mr.uniform(0.25, 0.65))
            g.move(p, clamp_court(g, p.pos + drift, 0.55), float(mr.uniform(0.9, 1.5)), face=focus_xy)
    if not any(e.type == "referee_signal" and e.t >= (g.whistle_t or 0.0) - 1e-6 for e in g.events):
        g.signal_ref(focus_xy, _REF_SIGNALS.get(reason, "ref_whistle"), delay=0.22)
    if h is not None:
        if g.ball.state == Ball.DRIBBLE:
            yield from g.gather(h, "hold")
        else:
            h.set_action("hold", g.t, lock=False)
    yield from g.wait(rng.uniform(1.6, 2.4))
    yield from g.wait_until(lambda: not any(p.act.name == "charge_fall" for p in g.players), 5.0)
    g.release_all(g.people)
    if reason == "shooting_foul":
        n = res.get("n_ft", 2)
        yield from after_result(g, (yield from free_throws(g, g.people[res["shooter"]], n, [bool(rng.random() < 0.77) for _ in range(n)], cut=True)))
        return
    yield from sideline_inbound(g, res.get("team", 1 - g.possession), spot=res.get("spot"), cut=True)


def skip_to_halfcourt(g: Game, team):
    camera_cut(g, "next_possession")
    g.possession, g.dead_ball, g.ball.live, g.oob_check = team, False, True, True
    g.reset_shot_clock(g.c.shot_clock - float(g.rng.uniform(4, 8)), team)
    g.place_halfcourt(team)
    g.place_refs()
    for p in g.people:
        p.anim.feet = None
        p.set_action("idle", g.t, lock=False)
    h = g.team(team)[0]
    g.give_dribble(h)
    g.event("possession_change", team, h.pid, kind="made_basket")
    yield


def sideline_inbound(g: Game, team, spot=None, frontcourt=None, cut=True):
    rng, side, L, W = g.rng, g.side(team), g.c.half_length, g.c.half_width
    g.dead_ball, g.ball.live, g.possession = False, True, team
    if g.start == "shot_clock_violation" and hasattr(g, "buzzer_deadline"):
        del g.buzzer_deadline
        g.shot_clock = g.c.shot_clock
    # a new team gets a full clock, the same team keeps what is left; stopped until the throw-in is touched
    g.reset_shot_clock(g.shot_clock if team == g.shot_clock_team else None, team, hold="inbound")
    spot = np.asarray(spot if spot is not None else [(side if frontcourt else -side) * rng.uniform(1, L - 3), rng.choice([-1, 1]) * W], float)
    out = (np.array([np.sign(spot[0]) * (L + 0.6), np.clip(spot[1], -W + 1, W - 1)]) if abs(spot[0]) > L - 1.0 and abs(spot[1]) < W - 1
           else np.array([np.clip(spot[0], -L + 1, L - 1), np.sign(spot[1] if abs(spot[1]) > 0.1 else 1) * (W + 0.6)]))
    g.place_halfcourt(team)
    if side * out[0] < 0:
        for p in g.players:
            p.pos[0] = p.pos[0] * 0.35 + out[0] * 0.5
    inb = g.team(team)[int(rng.integers(1, 5))]
    recv = g.team(team)[0] if inb is not g.team(team)[0] else g.team(team)[1]
    inb.pos = out.copy()
    recv.pos = clamp_court(g, out + np.array([rng.uniform(-3, 3), -np.sign(out[1]) * 3.5 if abs(out[1]) > W else 0])
                           + (np.array([-np.sign(out[0]) * 3.5, 0]) if abs(out[0]) > L else 0), 1.0)
    for p in g.players:
        p.pos, p.anim.feet, p.vel = (clamp_court(g, p.pos, 1.0) if p is not inb else out.copy()), None, np.zeros(2)
    g.place_refs()
    if g.refs and side * out[0] < 0:
        g.place_refs_at((np.array([-side * (L + 0.85), -W * 0.45]),
                         np.array([np.clip(out[0] + 2.2 * side, -L + 1.5, L - 1.5), -(W + 0.75)]),
                         np.array([np.clip(out[0] + 5.5 * side, -L + 1.5, L - 1.5), W + 0.75])), face=inb.pos)
    g.setup_person(inb, out, yaw=ang(-out), face=-out, speed=0.0)
    g.give_ball(inb)
    g.ball.st.pos = np.r_[inb.pos, 1.2]
    if cut:
        camera_cut(g, "inbound")
    g.event("inbound_setup", team, inb.pid, xy=inb.pos)
    inb.set_action("hold", g.t, lock=False)
    yield from g.wait(rng.uniform(0.8, 1.6))
    g.oob_check = True
    g.event("inbound", team, inb.pid, recv.pid, xy=inb.pos)
    yield from g.do_pass(inb, recv, kind=rng.choice(["chest", "overhead", "bounce"]))
    if g.shot_clock_hold == "inbound":
        g.shot_clock_hold = None
    if (h := g.holder()) is not None and h.team == team:
        g.start_dribble(h)


def free_throws(g: Game, shooter: Person, n, makes, cut=True):
    rng, b, off, c = g.rng, g.ball, shooter.team, g.c
    side, L = g.side(off), c.half_length
    ftx, lw, rim2 = side * (L - c.ft_line_from_baseline), c.lane_width / 2 + 0.45, c.rim_center(side)[:2]
    g.possession, g.dead_ball, b.live = off, True, True
    lane = [np.array([side * (L - d), sy * lw]) for d in (2.4, 3.4, 4.4) for sy in (-1, 1)]
    offense, defense = [p for p in g.team(off) if p is not shooter], g.team(1 - off)
    order = [defense[4], defense[3], offense[3], offense[2], defense[2], offense[1]]
    for p, s in zip(order, lane):
        g.setup_person(p, s, yaw=ang(np.array([ftx if rng.random() < 0.5 else side * L, 0]) - s), face=rim2, speed=0.6, action="ready")
    for i, p in enumerate([p for p in g.players if p not in order and p is not shooter]):
        pos = np.array([side * (L - c.ft_line_from_baseline - c.ft_circle_radius - 1.5 - rng.uniform(0, 3)), (-1) ** i * rng.uniform(2, 6)])
        g.setup_person(p, pos, yaw=ang(np.array([side * L, 0]) - pos), face=rim2, speed=0.6, action="idle")
    s_pos = np.array([ftx - side * 0.35, rng.normal(0, 0.08)])
    g.setup_person(shooter, s_pos, yaw=ang(np.array([side * L, 0]) - s_pos), face=rim2, speed=0.6, action="idle")
    g.place_refs_at((np.array([side * (L + 1.05), -4.35 + 0.05 * rng.uniform(-3, 3)]),
                     np.array([ftx - side * 1.0, -(c.half_width + 0.6)]), np.array([ftx - side * 6.0, c.half_width + 0.6])),
                    face=shooter.pos, speed=0.5)
    if cut:
        camera_cut(g, "free_throw")
    g.give_ball(shooter)
    g.event("free_throw_setup", off, shooter.pid, xy=shooter.pos, n=n)
    for k in range(n):
        shooter.set_action("hold", g.t, lock=False)
        g.move(shooter, shooter.pos, 0.3, face=rim2)
        yield from g.wait(rng.uniform(0.5, 1.0))
        g.start_dribble(shooter)
        yield from g.wait(rng.uniform(0.9, 1.8))
        yield from g.gather(shooter)
        yield from g.wait(rng.uniform(0.3, 0.7))
        last = k == n - 1
        yield from g.do_shot(shooter, kind="free_throw", make=makes[k])
        if last:
            g.dead_ball, g.oob_check = False, True
            for p in order:
                g.move(p, p.pos + np.array([0.25 * side, -math.copysign(1.10, p.pos[1])]), 1.5, face=rim2)
                p.set_action("box_out" if p.team != off else "ready", g.t, lock=False)
        ev = g.event("free_throw", off, shooter.pid, xy=shooter.pos, attempt=k + 1, of=n)
        yield from g.wait_until(lambda: b.made_flag or (b.state == Ball.FLIGHT and b.st.pos[2] < 2.0 and b.st.vel[2] < 0), 3.0)
        ev.attrs["made"] = bool(b.made_flag)
        if not b.made_flag:
            g.event("missed", off, shooter.pid, xy=shooter.pos, kind="free_throw", points=1)
        if not last:
            yield from g.wait(0.6)
            b.state = Ball.LOOSE
            yield from g.wait(0.8)
            if g.refs:
                yield from g.chase_loose_ball(kind="recovery", candidates=[g.refs[0]], timeout=3.0)
                if g.holder() is g.refs[0]:
                    yield from g.do_pass(g.refs[0], shooter, kind="bounce")
            if g.holder() is not shooter:
                camera_cut(g, "free_throw_reset")
                g.give_ball(shooter)
            continue
        for p in g.people:
            g.release(p)
            if p.act.name == "box_out":
                p.set_action("ready", g.t, lock=False)
        if b.made_flag:
            return dict(kind="made", team=off, player=shooter.pid, points=1)
        rec = yield from g.chase_loose_ball(prefer_team=1 - off if rng.random() < 0.85 else off)
        return (dead_from_state(g) or dict(kind="dead", reason="out_of_bounds", team=1 - off)) if rec is None else dict(
            kind="rebound_off" if rec.team == off else "rebound_def", team=rec.team, player=rec.pid)
    return None


def jump_ball_positions(g: Game):
    rng, t0, t1, s0 = g.rng, g.team(0), g.team(1), g.side(0)
    out = {t0[4].pid: np.array([-s0 * 0.45, 0.0]), t1[4].pid: np.array([s0 * 0.45, 0.0])}
    ring = (g.c.center_circle_radius + 0.6) * 1.25
    angles0 = np.radians([110, 160, 200, 250] if s0 > 0 else [70, 20, -20, -70])
    for p, a in zip(t0[:4], angles0):
        out[p.pid] = np.array([math.cos(a) * ring, math.sin(a) * ring])
    for p, a in zip(t1[:4], angles0):
        out[p.pid] = -np.array([math.cos(a) * ring, math.sin(a) * ring]) + rng.normal(0, 0.3, 2)
    return out


def jump_ball(g: Game, place=True):
    rng, b, c, t0, t1, s0 = g.rng, g.ball, g.c, g.team(0), g.team(1), g.side(0)
    if place:
        spots = jump_ball_positions(g)
        for p in g.players:
            p.pos, p.anim.feet = spots[p.pid], None
            p.yaw = ang(-p.pos) if np.linalg.norm(p.pos) > 0.1 else 0.0
        t0[4].yaw, t1[4].yaw = ang(np.array([s0, 0])), ang(np.array([-s0, 0]))
    for p in g.players:
        g.move(p, p.pos, 1.0, face=np.zeros(2))
        if p not in (t0[4], t1[4]):
            p.set_action("ready", g.t, lock=False)
    ref = g.refs[0] if g.refs else None
    if ref is not None:
        ref_spots = (np.array([0.0, -1.0]), np.array([-s0 * 6, -(c.half_width + 0.75)]), np.array([0, c.half_width + 0.75]))
        g.place_refs_at(ref_spots, face=np.zeros(2), speed=0.5 if place else 2.5, teleport=place)
        if not place:
            g.move(ref, ref.pos, 0.5, face=np.zeros(2))
        g.give_hold(ref)
    g.possession = 0
    yield from g.wait(rng.uniform(0.6, 1.0))
    if ref is not None:
        ref.set_action("pass_overhead", g.t)
        yield from g.wait_until_t(g.t + g.action_lead("pass_overhead", "release"), ACTIONS["pass_overhead"].duration)
    src, jumpers = b.st.pos.copy(), [t0[4], t1[4]]
    nearer, middle = jumpers[int(rng.integers(2))], (jumpers[0].pos + jumpers[1].pos) * 0.5
    meet = np.r_[nearer.pos + _u(middle - nearer.pos) * 0.32, nearer.body.reach + 0.45]
    apex = max(rng.uniform(3.85, 4.15), meet[2] + 0.45)
    vel, dur = g.plan_pass_velocity(src, meet, "lob", math.sqrt(2 * (apex - src[2]) / 9.81) + math.sqrt(2 * (apex - meet[2]) / 9.81))
    g.set_ball_flight("toss", src, vel)
    if ref is not None:
        g.move(ref, np.array([0, -3.6]), 3.0, face=np.zeros(2))
    g.event("jump_ball", None, ref.pid if ref else None, xy=middle)
    arrival = g.t + dur
    yield from g.wait_until_t(arrival - g.action_lead("jump_ball"), dur)
    for j in jumpers:
        j.set_action("jump_ball", g.t, aim=meet)
    winner = None
    while g.t <= arrival + 0.16:
        gaps = [np.linalg.norm(g._hand_pads(j.joints) - b.st.pos, axis=1).min() for j in jumpers]
        first = int(np.argmin(gaps))
        if b.st.vel[2] < 0 and gaps[first] <= c.ball_radius + 0.018:
            winner = jumpers[first]
            break
        yield
    g.release_all([p for p in g.people if p is not ref])
    if winner is not None:
        tgt = min([p for p in g.team(winner.team) if p is not winner], key=lambda p: np.linalg.norm(p.pos - winner.pos) + rng.uniform(0, 3))
        g.move(tgt, tgt.pos.copy(), 1.0, face=b.st.pos[:2].copy())
        dst = np.r_[tgt.pos + 0.35 * _u(b.st.pos[:2] - tgt.pos), 0.66 * tgt.body.height]
        vel, dur = g.plan_pass_velocity(b.st.pos, dst, "chest", max(0.50, g.dist(dst[:2], b.st.pos[:2]) / 7.0))
        g.set_ball_flight("tip", b.st.pos, vel, last_touch=winner.pid)
        g.event("tip", winner.team, winner.pid, tgt.pid, xy=winner.pos, hand_ball_distance=float(gaps[first]))
        arr = g.t + dur
        g.schedule_catch(tgt, arr)
        yield from g.wait_until_t(arr - g.action_lead("catch"), dur)
        tgt.set_action("catch", g.t, aim=dst)
        yield from g.wait_until(lambda: b.catch_by is None, dur + 0.12)
        g.release(tgt)
        if g.holder() is tgt:
            g.event("recovery", tgt.team, tgt.pid, xy=tgt.pos, kind="tip")
    if g.holder() is None:
        yield from g.chase_loose_ball(kind="recovery")
    if ref is not None:
        g.release(ref)
    if (h := g.holder()) is None:
        return
    g.possession, g.oob_check = h.team, True
    g.event("possession_change", h.team, h.pid, kind="jump_ball")
    yield from g.wait(0.4)
    if g.holder() is h:
        g.start_dribble(h)
