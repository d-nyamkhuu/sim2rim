"""Off-ball spacing, defensive schemes (man / 2-3 / 3-2 / press), and referee positioning."""
from __future__ import annotations

import math
import numpy as np

from ..core.geom import ang, unit as _u, wrap_angle as wrap
from .motion import DUNKS, LAYUPS, smooth


def step_chance(p: float, dt: float) -> float:
    """A per-step chance `p` tuned at the 60 Hz step rate, rescaled to give the same per-second rate at step `dt`
    (exactly `p` at 60 Hz, so 30 / 60 fps clips are unchanged)."""
    n = dt * 60.0
    return p if abs(n - 1.0) < 1e-9 else 1.0 - (1.0 - p) ** n


def approach_face(p, focus, distance: float):
    if distance >= 4.0:
        return None
    travel = ang(p.vel) if np.linalg.norm(p.vel) > 0.5 else p.yaw
    heading = travel + wrap(ang(focus - p.pos) - travel) * smooth((4.0 - distance) / 3.0)
    return p.pos + np.array([math.cos(heading), math.sin(heading)])


def zone_spots(game, def_team: int, ball_xy) -> list[np.ndarray]:
    off = 1 - def_team
    base = ([(8.2, 0.0), (6.0, -4.2), (6.0, 4.2), (2.0, -2.6), (2.0, 2.6)] if game.defense_scheme == "zone_32"
            else [(4.9, 2.2), (4.9, -2.2), (1.6, 3.2), (1.6, -3.2), (1.4, 0.0)])
    pts = [p + (ball_xy - p) * 0.18 for p in (game.to_court(off, u, v) for u, v in base)]
    if game.defense_scheme in ("zone_23", "zone_32"):
        close = min(range(5), key=lambda i: game.dist(pts[i], ball_xy))
        target = ball_xy + _u(game.basket_xy(off) - ball_xy) * 1.05
        pts[close] += _u(target - pts[close]) * min(3.6, game.dist(target, pts[close]))
    return pts


def update_refs(game, off_team: int) -> None:
    s, L, W, bx = game.side(off_team), game.c.half_length, game.c.half_width, game.ball.st.pos[0]
    lead_goal = np.array([s * (L + 0.85), -W * 0.50 + 0.55 * np.clip(game.ball.st.pos[1] / W, -1, 1)])
    if game.refs and abs(game.refs[0].pos[0] - lead_goal[0]) > 2.2:
        r0 = game.refs[0]
        lane_y = -(W + 0.70) if r0.pos[1] <= 0 else (W + 0.70)
        lead_goal = np.array([r0.pos[0] if abs(r0.pos[1]) < W + 0.45 else s * (L + 0.85), lane_y])
    goals = [lead_goal,
             np.array([np.clip(bx - s * 4.0, -L + 2, L - 2), -(W + 0.70)]),
             np.array([np.clip(bx + s * 1.5, -L + 2, L - 2), W + 0.70])]
    for r, g in zip(game.refs, game.ref_spots(goals)):
        if not r.move_locked:
            r.target, r.face = g, game.ball.st.pos[:2].copy()
            r.speed_cap = 5.5 if np.linalg.norm(g - r.pos) > 3 else 2.0


def update_tactics(game, off_team: int, ball_flight_state: str) -> None:
    """Update off-ball offensive spacing, defensive matchups/coverages, and referee lanes."""
    rng, def_team, hb = game.rng, 1 - off_team, game.holder()
    ball_xy, side, basket, sp, offense = game.ball.st.pos[:2], game.side(off_team), game.basket_xy(off_team), game.spots(off_team), game.team(off_team)

    if not game.dead_ball:
        shooter = (hb if hb is not None and hb.act.name in ("jump_shot", "set_shot", *LAYUPS, "floater", "hook_shot", *DUNKS)
                   else game.people[game.ball.shooter] if game.ball.state == ball_flight_state and game.ball.flight_kind == "shot" and game.ball.shooter is not None else None)
        taken = {p.spot for p in offense if p.spot}
        inb_lim = np.array([game.c.half_length - 0.45, game.c.half_width - 0.45])
        for p in offense:
            if p.move_locked or (hb is not None and hb.pid == p.pid):
                continue
            if p.spot is None or p.spot not in sp:
                p.spot = rng.choice([s for s in sp if s not in taken])
                taken.add(p.spot)
            if game.t > p.spot_t and (shooter is None or hb is None) and not (game.strategy and game.strategy.active):
                free = [s for s in sp if s not in taken]
                if p.role in ("PF", "C"):
                    free = [s for s in free if any(k in s for k in ("block", "elbow", "short", "dunker", "top"))] or free
                else:
                    free = [s for s in free if not any(k in s for k in ("block", "dunker"))] or free
                taken.discard(p.spot)
                p.spot = rng.choice(free)
                taken.add(p.spot)
                p.spot_t = game.t + rng.uniform(2.0, 5.0)
            tgt = sp[p.spot]
            if hb is not None and np.linalg.norm(tgt - hb.pos) < 3.0:
                tgt = np.clip(tgt + _u(tgt - hb.pos) * 2.0, -inb_lim, inb_lim)
            if shooter is not None and p is not shooter:
                path, to_shot = tgt - p.pos, shooter.pos - p.pos
                direction = _u(path)
                along = float(to_shot @ direction)
                across = to_shot - along * direction
                if along > 0 and (csq := 2.8 ** 2 - float(across @ across)) > 0:
                    entry = max(0.0, along - math.sqrt(csq))
                    if entry < np.linalg.norm(path):
                        tgt = p.pos + direction * entry
            p.target = tgt
            d = np.linalg.norm(tgt - p.pos)
            p.speed_cap = float(np.interp(d, [0, 2, 6, 8], [2.0, 2.5, 4.5, 5.5]))
            p.face = approach_face(p, ball_xy, d)
            if not p.act_locked and p.act.name not in ("idle", "ready", "call_for_ball"):
                p.set_action("idle", game.t, lock=False)

    defense = game.team(def_team)
    zonal = game.defense_scheme in ("zone_23", "zone_32")
    pressing = game.defense_scheme == "press" and side * ball_xy[0] < 0
    zone = zone_spots(game, def_team, ball_xy) if zonal else None
    rim_threat = game.ball.state == ball_flight_state and game.ball.flight_kind == "shot"
    if hb is not None and hb.team == off_team:
        to_rim = basket - hb.pos
        rim_threat = hb.act.name in (*LAYUPS, *DUNKS) or (np.linalg.norm(to_rim) < 5.0 and hb.vel @ _u(to_rim) > 1.0)
    press_lim = np.array([game.c.half_length, game.c.half_width]) - 0.65
    for idx, d in enumerate(defense):
        if rim_threat and d.act.name == "deny":
            d.set_action("defense" if game.dist(d.pos, basket) < 3.0 else "ready", game.t, lock=False)
        if game.dead_ball or d.move_locked:
            continue
        if d.act.contest_target is not None:
            shooter = game.people[d.act.contest_target]
            if shooter.act.name in DUNKS:
                d.face, d.speed_cap = basket.copy(), 4.5
            else:
                lead = shooter.pos + 0.22 * shooter.vel
                d.target = lead + (d.act.flyby_offset if d.act.flyby_offset is not None else _u(d.pos - lead))
                d.speed_cap, d.face = 5.6, shooter.pos.copy()
            continue
        man = game.people[d.mark] if d.mark is not None else None
        if man is None or man.team == d.team:
            continue
        if zonal:
            tgt = zone[idx]
            man, _ = game.nearest(tgt, offense)
            d.mark = man.pid
        elif pressing:
            tgt = np.clip(man.pos + (_u(basket - man.pos) * 0.78 if man is hb else _u(ball_xy - man.pos) * 0.85), -press_lim, press_lim)
        else:
            to_b = basket - man.pos
            if hb is not None and hb.pid == man.pid:
                tgt = man.pos + _u(to_b) * float(np.clip(0.85 + 0.08 * (np.linalg.norm(to_b) - 6), 0.85, 2.0))
            else:
                tgt = man.pos + _u(to_b) * float(np.clip(1.2 + 0.25 * np.linalg.norm(man.pos - ball_xy) / 3, 1.2, 3.6))
                tgt = tgt + _u(ball_xy - tgt) * min(1.2, 0.15 * np.linalg.norm(ball_xy - tgt))
        on_ball = hb is not None and hb.pid == man.pid
        d.help_side = not on_ball and not pressing and np.linalg.norm(d.pos - ball_xy) > 2.3
        d.target = tgt
        dd = np.linalg.norm(tgt - d.pos)
        d.speed_cap = 4.0 + (d.max_speed - 4.0) * smooth((dd - 2.0) / 2.0)
        d.face = approach_face(d, ball_xy if rim_threat else man.pos, dd)
        if not d.act_locked:
            near_ball = np.linalg.norm(d.pos - ball_xy) < 3.0
            want = "defense" if (near_ball and dd < 2.5) else ("deny" if dd < 2.0 and rng.random() < step_chance(0.002, game.dt) else None)
            if want == "deny" and rim_threat:
                want = None
            if want and d.act.name != want:
                d.set_action(want, game.t, lock=False)
            elif not near_ball and d.act.name == "defense" and rng.random() < step_chance(0.02, game.dt):
                d.set_action("idle", game.t, lock=False)

    update_refs(game, off_team)
