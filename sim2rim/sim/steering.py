"""Crowd steering, predictive collision avoidance, overlap resolution, yaw turning, and locomotion labels."""
from __future__ import annotations

import math
import numpy as np

from ..core.geom import ang, unit as _u, wrap_angle as wrap
from .motion import A as ACTIONS, DUNKS, smooth

MIN_SEP = 0.71
SPIN_DURATION = 1.55


def resolve_overlaps(game) -> None:
    pl = game.people
    for _ in range(4):
        P = np.array([p.pos for p in pl])
        dd = np.linalg.norm(P[:, None] - P[None], axis=-1)
        np.fill_diagonal(dd, 9.0)
        ii, jj = np.where(np.triu(dd < MIN_SEP, 1))
        if not len(ii):
            return
        for i, j in zip(ii, jj):
            sep = pl[i].pos - pl[j].pos
            if (d := float(np.linalg.norm(sep))) >= MIN_SEP:
                continue
            n = sep / d if d > 1e-6 else np.array([1.0, 0.0])
            wi, wj = float(not pl[i].airborne), float(not pl[j].airborne)
            if wi and wj:
                wi = float(pl[i].act.name not in DUNKS or game.t > pl[i].act.takeoff)
                wj = float(pl[j].act.name not in DUNKS or game.t > pl[j].act.takeoff)
            if wi + wj == 0:
                wi = wj = 1.0
            corr = n * ((MIN_SEP - d) / (wi + wj))
            for p, w in ((pl[i], wi), (pl[j], -wj)):
                delta = w * corr
                p.pos = p.pos + delta
                if p.anim.feet is not None:
                    p.vel = p.vel + delta / game.dt


def move_people(game, *, dribble_impact: float, ball_dribble: str, ball_held: str) -> None:
    dt, pl, holder = game.dt, game.people, game.holder()
    P, velocities = np.array([p.pos for p in pl]), np.array([p.vel for p in pl])
    offset, relative = P[:, None] - P[None], velocities[:, None] - velocities[None]
    approach = np.clip(-(offset * relative).sum(axis=2) / np.maximum((relative * relative).sum(axis=2), 1e-6), 0, 0.28)
    nearest = offset + approach[:, :, None] * relative
    distance = np.linalg.norm(nearest, axis=2)
    lateral = np.stack((-relative[:, :, 1], relative[:, :, 0]), axis=2)
    lateral /= np.maximum(np.linalg.norm(lateral, axis=2, keepdims=True), 1e-6)
    normal = np.where((distance < 0.08)[:, :, None], lateral, nearest / np.maximum(distance[:, :, None], 1e-6))
    clearance = np.array([0.32 * p.body.height for p in pl])
    spacing = clearance[:, None] + clearance[None]
    if game.dead_ball:
        np.minimum(spacing, 0.95, out=spacing)
    if holder is not None:
        for i, p in enumerate(pl):
            if p.team is not None and p.team != holder.team and p.mark == holder.pid:
                spacing[i, holder.pid] = spacing[holder.pid, i] = 0.85
            if p.move_locked and p.target is not None:
                to_h = np.linalg.norm(p.target - holder.pos)
                if holder.move_locked and holder.target is not None:
                    to_h = min(to_h, np.linalg.norm(holder.target - p.pos))
                spacing[i, holder.pid] = spacing[holder.pid, i] = np.clip(to_h, MIN_SEP, spacing[i, holder.pid])
    if game.screen_contact is not None:
        i, j = game.screen_contact
        spacing[i, j] = spacing[j, i] = MIN_SEP
    avoid = (normal * (np.maximum(spacing - distance, 0) * (1 - approach))[:, :, None]).sum(axis=1)

    for i, p in enumerate(pl):
        desired = np.zeros(2)
        if p.target is not None:
            d = p.target - p.pos
            if (dist := np.linalg.norm(d)) > 0.05:
                desired = d / dist * (p.speed_cap * min(1.0, dist / (1.2 + 0.15 * p.speed_cap)))
        if (p is holder and game.ball.state == ball_dribble and game.ball.dribble_floor is not None
                and 0.16 < game.ball.dribble_phase < 0.88 and np.linalg.norm(p.vel) < 0.6):
            launch = np.linalg.norm(game.ball.dribble_floor - game.ball.dribble_push) / (dribble_impact * game.ball.dribble_period)
            if launch < 0.35 and np.linalg.norm(desired) > 1.0:
                desired = p.vel.copy()
        if not p.move_locked and not p.airborne and p is not holder and p.kind == "player":
            # Brake into an obstructed lane before the overlap solver has to
            # move either player. Keep the lateral escape component intact.
            closing = max(0., -float(avoid[i] @ p.vel))
            desired *= 1.0 - 0.4 * smooth((closing - 3.0) / 3.0)
        desired += avoid[i] * (2.0 if p is holder else 8.0)
        if p.airborne:
            desired = p.vel
        elif p.act.name in DUNKS and game.t <= p.act.takeoff + dt and p.target is not None:
            dunk = ACTIONS[p.act.name]
            desired = (p.target - p.pos) / ((dunk.release - p.act.tn(game.t)) * dunk.duration / p.act.speed + 0.18)
        elif p.act_locked and ACTIONS[p.act.name].stance == "planted":
            desired = (1.40 * _u(p.pos - game.basket_xy(p.team))
                       if p.act.fadeaway and p.act.tn(game.t) <= ACTIONS[p.act.name].jump[0] else np.zeros(2))
        if p.act.name == "charge_fall" and p.target is not None:
            age = game.t - p.act.t0
            # The initial collision has already supplied the velocity.
            # Decelerate through the slide instead of starting from rest.
            rem, after = max(0., 1 - age / 1.05) ** 2, max(0., 1 - (age + dt) / 1.05) ** 2
            desired = (p.target - p.pos) * ((rem - after) / max(rem * dt, 1e-8))
        dv = desired - p.vel
        lim = (11.0 if p.act.name == "euro_step" and not p.airborne else
               p.accel if np.dot(desired, p.vel) >= np.dot(p.vel, p.vel) * 0.9 else p.decel) * dt
        if (n := np.linalg.norm(dv)) > lim:
            dv = dv / n * lim
        p.vel = p.vel + dv
        if (sp := np.linalg.norm(p.vel)) > p.max_speed:
            p.vel *= p.max_speed / sp
        p.pos = p.pos + p.vel * dt

    resolve_overlaps(game)
    if not game.dead_ball:
        lo_edge, hi_edge = game.c.half_width + 0.45, game.c.half_width + 0.90
        for ref in game.refs[1:]:
            if not ref.move_locked:
                side = 1.0 if ref.pos[1] >= 0 else -1.0
                if abs(ref.pos[1]) > hi_edge:
                    ref.pos[1], ref.vel[1] = side * hi_edge, side * min(side * ref.vel[1], 0.0)
                elif abs(ref.pos[1]) < lo_edge:
                    ref.pos[1], ref.vel[1] = side * lo_edge, side * max(side * ref.vel[1], 0.0)

    for p in pl:
        sp = np.linalg.norm(p.vel)
        if p.act.fadeaway or (p.airborne and p.act.name in ("jump_shot", "floater", "layup", "euro_step", "finger_roll")):
            yaw_t = ang(game.basket_xy(p.team) - p.pos)
        elif p.face is not None and np.linalg.norm(p.face - p.pos) > 0.3:
            yaw_t = ang(p.face - p.pos)
        else:
            yaw_t = ang(p.vel) if sp > 0.8 else p.yaw
        limit = 2.0 if p.airborne else 7.0
        if p is holder and game.ball.state == ball_held:
            limit = min(limit, 6.5)
        if (p.kind == "player" and p is not holder and not p.move_locked and not p.airborne
                and (ACTIONS[p.act.name].loop or p.act.contest_target is not None)):
            limit = 5.5 / (1.0 + 0.10 * sp)
        if p.act.name == "spin_move":
            age, sign = game.t - p.act.t0, (1 if p.act.mirror != p.left_handed else -1)
            desired_turn = sign * 2 * math.pi / dt * (smooth((age + dt) / SPIN_DURATION) - smooth(age / SPIN_DURATION))
        else:
            desired_turn = float(np.clip(7.0 * wrap(yaw_t - p.yaw), -limit, limit))
        p.turn_rate += float(np.clip(desired_turn - p.turn_rate, -24.0 * dt, 24.0 * dt))
        p.yaw = wrap(p.yaw + p.turn_rate * dt)
        rel = abs(wrap(ang(p.vel) - p.yaw)) if sp > 0.3 else 0.0
        p.loco = ("airborne" if p.airborne else "stand" if sp < 0.3 else "backpedal" if rel > 2.2
                  else "shuffle" if rel > 0.9 else "walk" if sp < 1.9 else "jog" if sp < 4.5
                  else "run" if sp < 6.5 else "sprint")
