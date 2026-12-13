"""Realism scorecard: every sim action scored on joint-level gates (no Blender, all cores).

    python tools/realism/scorecard.py                       # default job set -> out/_dev/realism/scorecard.{json,md}
    python tools/realism/scorecard.py --seeds 6 --out out/_dev/realism/new --compare out/_dev/realism/scorecard.json
    python tools/realism/scorecard.py --only euro_step,layup   # only print these actions

Each worker runs one simulation and returns per (frame, player) metric rows; the parent groups them by the
player's action label and checks the gates below. All maths is vectorised over [frames, players].
Gate thresholds come from the euro step pilot (elbow flare caps, wrist limits, flight tilt, skate, ...).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from multiprocessing import get_context

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

# metric columns per (frame, player); arm metrics per side are folded in as two rows (side flag)
ARM = ("flex", "swivel", "elev", "flip", "hand_bend")
BODY = ("trunk_pitch", "head_bend", "flight_tilt", "skate", "floor_pen", "pop", "stretch", "knee_back", "arm_in",
        "ball_in", "arm_ball", "other_in", "hip_dip", "slip", "crossed", "takeoff", "contact_gap", "ball_jump")
PALM = ("lat", "gap")
ROM = ("rom_joint", "rom_pose")   # rom_check.py: worst joint excess (deg) and limb-pose distance ratio per (frame, player)
ROM_JOINT_DEG, ROM_POSE_RATIO = 5.0, 1.0

R_BALL = 0.12
# palm latitude on the ball: (lo, hi) allowed p50 band and the max share of frames past +-35 deg
# expected hand-on-ball grip per action. "under": the shooting / finishing hand may sit under the ball (set point,
# finger roll, hook), only a palm on top is wrong. "top": picking the ball up, only under is wrong. "skip": dribbling.
# Anything else is a two-hand hold or a push from behind: both extremes are wrong.
GRIP = {**{a: "under" for a in ("jump_shot", "set_shot", "free_throw", "pump_fake", "hook_shot", "finger_roll",
                                "reverse_layup", "layup", "floater", "tip_in", "pass_bounce")},
        "pickup": "top", **{a: "skip" for a in ("dribble", "dribble_protect", "behind_back", "hesitation", "spin_move")}}
# gates that do not apply to an action by design
EXEMPT = {"charge_fall": {"trunk_back", "skate", "slip"}}

GATES = {  # name: (metric, statistic, op, threshold, help)
    "elbow_flips":    ("flip_rate", None, "<=", 0.0, "elbow turning >30 deg in one frame, per 1000 arm-frames"),
    "flare_raised":   ("swivel_raised", 95, "<=", 62.0, "elbow out-angle with the hand above the shoulder (p95 deg)"),
    "flare_mid":      ("swivel_mid", 95, "<=", 82.0, "elbow out-angle with the hand at chest height (p95 deg)"),
    "hand_bend":      ("hand_bend", 99, "<=", 86.0, "hand vs forearm bend (p99 deg)"),
    "trunk_back":     ("trunk_pitch", 1, ">=", -12.0, "trunk leaning back (p1 deg, - = back)"),
    "head_bend":      ("head_bend", 99, "<=", 50.0, "head vs trunk bend (p99 deg)"),
    "flight_tilt":    ("flight_tilt", 95, "<=", 18.0, "ankles-to-head tilt while airborne (p95 deg)"),
    "skate":          ("skate", 90, "<=", 0.35, "planted-foot slide (p90 m/s)"),
    "slip":           ("slip", None, "<=", 0.001, "share of planted frames slipping >5 cm"),
    "hip_dip":        ("hip_dip", None, "<=", 0.001, "share of moving frames dipping >6 cm below both neighbours"),
    "crossed":        ("crossed", None, "<=", 0.001, "share of grounded frames with reversed ankle order"),
    "takeoff":        ("takeoff", 50, "<=", 30., "straighter knee at final ground contact (median degrees)"),
    "contact_gap":    ("contact_gap", None, "<=", 0.01, "share of catches and releases missing the ball by >6 cm"),
    "ball_jump":      ("ball_jump", None, "<=", 0., "share of post-score flight frames with unexplained >5 cm jumps"),
    "floor_pen":      ("floor_pen", None, "<=", 0.002, "share of frames with a foot >2 cm under the floor"),
    "pops":           ("pop", None, "<=", 0.002, "share of frames with a joint jumping >14 m/s vs the pelvis"),
    "bone_stretch":   ("stretch", 99, "<=", 0.04, "limb length change vs the person's median (p99 ratio)"),
    "knee_back":      ("knee_back", None, "<=", 0.01, "share of frames with the knee bent backwards"),
    "arm_in_body":    ("arm_in", None, "<=", 0.01, "share of frames with an arm or hand >2 cm inside its own trunk"),
    "ball_in_body":   ("ball_in", None, "<=", 0.02, "share of frames with the ball >2 cm inside the player's head, trunk or legs"),
    "arm_in_ball":    ("arm_ball", None, "<=", 0.01, "share of frames with an upper arm / forearm / wrist >2 cm inside the ball"),
    "limb_in_other":  ("other_in", None, "<=", 0.01, "share of frames with an arm or leg >2 cm inside another player's trunk / head"),
    "palm_extreme":   ("palm_extreme", None, "<=", 0.15, "held frames with the palm >35 deg above/below the ball centre"),
    "palm_gap":       ("gap", 50, "<=", 4.0, "palm to ball surface (p50 cm)"),
    # range of motion vs real motion (rom_check.py; skipped when its gitignored Studio33 envelope is missing).
    # Held-out Studio33 frames trip these at 1.7 % and 0.55 %: the caps are about twice that.
    "rom_joint":      ("rom_joint_out", None, "<=", 0.035, "share of frames with a joint angle >5 deg outside the real range "
                       "for where that limb points (upper-arm rotation, elbow, hip rotation, knee, spine twist, neck turn)"),
    "rom_pose":       ("rom_pose_out", None, "<=", 0.01, "share of frames with an arm / leg / trunk / neck pose farther from "
                       "any real pose than 99.9 % of held-out real frames are"),
}

_ENV = None


def _rom():
    """(rom_check module, Envelope) or (module, None) when the envelope has not been built."""
    global _ENV
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import rom_check
    if _ENV is None:
        _ENV = rom_check.Envelope() if rom_check.available() else False
    return rom_check, (_ENV or None)


def rom_metrics(frames, acts=None, job=None):
    """[T, P, 2] (worst joint excess deg, worst pose ratio) and the flagged runs (action, kind, value, what, job,
    pid, first, last, worst frame); nan / [] without the envelope."""
    rc, env = _rom()
    jt = np.stack([f["joints"] for f in frames]).astype(np.float64)
    T, P = jt.shape[:2]
    out = np.full((T, P, 2), np.nan)
    runs = []
    if env is None:
        return out, runs
    fs = rc.frame_scores(env, jt)
    out[..., 0], out[..., 1] = fs["joint"], fs["pose"]
    for pid in range(P):
        for k, (key, lim, what) in enumerate((("joint", ROM_JOINT_DEG, "joint_what"), ("pose", ROM_POSE_RATIO, "pose_what"))):
            v = fs[key][:, pid]
            for a, b in rc._runs(v > lim):
                w = a + int(np.argmax(v[a:b + 1]))
                runs.append((str(acts[w, pid]) if acts is not None else "", key, round(float(v[w]), 2), str(fs[what][w, pid]),
                             list(job) if job else None, pid, a, b, w))
    return out, runs


def _unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


def _dot(a, b):
    return np.einsum("...i,...i->...", a, b)


def _ang(a, b):
    return np.degrees(np.arccos(np.clip(_dot(_unit(a), _unit(b)), -1.0, 1.0)))


def flight_error(start, end, v0, v1, fps):
    """Horizontal displacement unexplained even by an impact anywhere in the frame."""
    residual = (end - start)[:2] - v0[:2] / fps
    change = (v1 - v0)[:2] / fps
    fraction = np.clip((residual @ change) / max(change @ change, 1e-12), 0., 1.)
    return np.linalg.norm(residual - fraction * change)


def frame_metrics(frames, fps, heights=None, events=(), radius=R_BALL):
    """Vectorised metrics. Returns (body [T,P,len(BODY)], arms [T,P,2,len(ARM)], palm [T,P,2,len(PALM)])."""
    from sim2rim.core.skeleton import J
    jt = np.stack([f["joints"] for f in frames]).astype(np.float64)              # [T,P,29,3]
    T, P = jt.shape[:2]
    g = lambda n: jt[:, :, J[n]]
    yaw = np.stack([f["yaw"] for f in frames]).astype(np.float64)
    air = np.stack([f["airborne"] for f in frames]).astype(bool)
    fc = np.stack([f["foot_contact"] for f in frames]).astype(bool)              # [T,P,2]
    cut = np.array([bool(f["cut"]) for f in frames])
    ball = np.stack([f["ball_pos"] for f in frames]).astype(np.float64)
    hold = np.array([f["ball_holder"] for f in frames])
    newseg = cut.copy(); newseg[0] = True                                         # no differences across cuts

    up = _unit(g("neck") - g("pelvis"))
    left = g("l_shoulder") - g("r_shoulder"); left = _unit(left - up * _dot(left, up)[..., None])
    fwd = np.cross(left, up)
    heading = np.stack([np.cos(yaw), np.sin(yaw), np.zeros_like(yaw)], -1)

    body = np.full((T, P, len(BODY)), np.nan)
    body[..., 0] = np.degrees(np.arctan2(_dot(up, heading), up[..., 2]))          # + forward lean, - back
    body[..., 1] = _ang(g("head_top") - g("neck"), up)
    ank = (g("l_ankle") + g("r_ankle")) / 2
    ax = g("head_top") - ank
    tilt = np.degrees(np.arctan2(np.linalg.norm(ax[..., :2], axis=-1), ax[..., 2]))
    body[..., 2] = np.where(air, tilt, np.nan)
    # planted-foot slide: slower of toe and heel horizontal speed, foot flagged in contact on both frames
    sk = np.full((T, P), np.nan)
    if T > 1:
        sp = []
        for s in "lr":
            sp.append(np.minimum(*(np.linalg.norm(np.diff(g(f"{s}_{k}")[..., :2], axis=0), axis=-1) * fps
                                   for k in ("toe", "heel"))))
        sp = np.stack(sp, -1)                                                       # [T-1,P,2]
        ok = fc[1:] & fc[:-1] & ~air[1:, :, None] & ~air[:-1, :, None] & ~newseg[1:, None, None]
        s = np.where(ok, sp, -np.inf).max(-1)
        sk[1:] = np.where(np.isfinite(s), s, np.nan)
    body[..., 3] = sk
    # High-percentile speeds alone miss rare, single-frame failures.
    body[..., BODY.index("slip")] = np.where(np.isfinite(sk), sk / fps > 0.05, np.nan)
    span = g("l_ankle") - g("r_ankle")
    width = span[..., 1] * heading[..., 0] - span[..., 0] * heading[..., 1]
    body[..., BODY.index("crossed")] = np.where(air, np.nan, width < 0)
    acts = np.stack([f["action"] for f in frames])
    speed = np.linalg.norm(np.stack([f["vel"] for f in frames]), axis=-1)
    moving = ~air & (speed > 1.) & np.isin(acts, ("idle", "ready", "defense", "deny"))
    valid = moving[:-2] & moving[1:-1] & moving[2:] & ~newseg[1:-1, None] & ~newseg[2:, None]
    z = g("pelvis")[..., 2]
    dip = np.minimum(z[:-2], z[2:]) - z[1:-1]
    body[1:-1, :, BODY.index("hip_dip")] = np.where(valid, dip > 0.06, np.nan)
    takeoff = air[1:] & ~air[:-1] & ~newseg[1:, None] & np.isin(acts[1:], ("jump_shot", "dunk", "dunk_onehand"))
    knees = np.minimum(*(_ang(g(s + "_knee") - g(s + "_hip"), g(s + "_ankle") - g(s + "_knee")) for s in "lr"))
    body[1:, :, BODY.index("takeoff")] = np.where(takeoff, knees[:-1], np.nan)
    from sim2rim.sim.game import Game
    for e in events:
        t, p = e["frame"], e["player"]
        if p is None or not 0 <= t < T:
            continue
        if e["type"] in ("catch", "shot", "pass"):
            window = (t,) if newseg[t] else (t - 1, t)
            gap = min(np.linalg.norm(Game._hand_pads(jt[i, p]) - ball[i], axis=1).min() for i in window) - radius
            body[t, p, BODY.index("contact_gap")] = gap > 0.06
        elif e["type"] == "made":
            for i in range(t + 1, min(t + 1 + round(0.7 * fps), T)):
                if newseg[i] or frames[i]["ball_state"] != "flight":
                    break
                err = flight_error(ball[i-1], ball[i], frames[i-1]["ball_vel"], frames[i]["ball_vel"], fps)
                body[i, p, BODY.index("ball_jump")] = err > 0.05
    low = np.min(jt[:, :, [J["l_toe"], J["r_toe"], J["l_heel"], J["r_heel"]], 2], -1)
    body[..., 4] = (low < -0.02).astype(float)
    loc = jt - jt[:, :, :1]
    pop = np.zeros((T, P))
    if T > 1:
        v = np.linalg.norm(np.diff(loc, axis=0), axis=-1).max(-1) * fps
        pop[1:] = np.where(newseg[1:, None], 0.0, v > 14.0)
    body[..., 5] = pop
    limbs = [("l_shoulder", "l_elbow"), ("l_elbow", "l_wrist"), ("r_shoulder", "r_elbow"), ("r_elbow", "r_wrist"),
             ("l_hip", "l_knee"), ("l_knee", "l_ankle"), ("r_hip", "r_knee"), ("r_knee", "r_ankle")]
    L = np.stack([np.linalg.norm(g(b) - g(a), axis=-1) for a, b in limbs], -1)   # [T,P,8]
    body[..., 6] = np.abs(L / np.median(L, 0, keepdims=True) - 1).max(-1)
    kb = np.zeros((T, P))
    for s in "lr":
        hip, kn, an = g(f"{s}_hip"), g(f"{s}_knee"), g(f"{s}_ankle")
        line = an - hip
        t = np.clip(_dot(kn - hip, line) / np.maximum(_dot(line, line), 1e-9), 0, 1)
        off = kn - (hip + line * t[..., None])
        flex = _ang(kn - hip, an - kn)
        kb = np.maximum(kb, ((_dot(off, heading) < -0.03) & (flex > 10)).astype(float))
    body[..., 7] = kb
    from sim2rim.sim.action_capture import _ARM_SAMPLES, _arm_points, torso_depth
    Hs = np.asarray(heights if heights is not None else [1.95] * P, float)[None, :P]
    rad = np.array([r for _, r in _ARM_SAMPLES] + [0.012, 0.012])
    deep = np.zeros((T, P))
    for s in "lr":
        pts = np.concatenate([_arm_points(g(f"{s}_shoulder"), g(f"{s}_elbow"), g(f"{s}_wrist")),
                              np.stack([g(f"{s}_wrist"), g(f"{s}_hand")], -2)], -2)
        deep = np.maximum(deep, torso_depth(jt, pts, rad, np.broadcast_to(Hs, (T, P))).max(-1))
    body[..., 8] = (deep > 0.02).astype(float)
    from sim2rim.sim.action_capture import (CALF_PROFILE, HEAD_R, THIGH_PROFILE, _LEG_SAMPLES, _capsule_depth,
                                            _leg_points)
    RB = float(frames[0].get("ball_radius", radius))
    HH = np.broadcast_to(Hs, (T, P))
    JJ, hh = jt.reshape(T * P, 29, 3), HH.reshape(-1)
    bt = np.repeat(ball, P, axis=0)[:, None]
    bin_ = torso_depth(JJ, bt, np.zeros(1), hh)[:, 0]
    bin_ = np.maximum(bin_, RB + HEAD_R * hh - np.linalg.norm(bt[:, 0] - JJ[:, J["head"]], axis=1))
    for s in "lr":
        for a_, b_, prof in ((f"{s}_hip", f"{s}_knee", THIGH_PROFILE), (f"{s}_knee", f"{s}_ankle", CALF_PROFILE)):
            bin_ = np.maximum(bin_, _capsule_depth(bt, np.array([RB]), JJ[:, J[a_]], JJ[:, J[b_]], (prof, hh))[:, 0])
    body[..., 9] = (bin_.reshape(T, P) > 0.02).astype(float)
    ab = np.full((T, P), -1.0)
    for s in "lr":
        pts = np.concatenate([_arm_points(g(f"{s}_shoulder"), g(f"{s}_elbow"), g(f"{s}_wrist")), g(f"{s}_wrist")[..., None, :]], -2)
        r_ = np.concatenate([rad[:6], [0.016]])[None, None] * HH[..., None]
        ab = np.maximum(ab, ((RB + r_) - np.linalg.norm(pts - ball[:, None, None], axis=-1)).max(-1))
    body[..., 10] = (ab > 0.02).astype(float)
    oth = np.full((T, P), -1.0)
    lrad = np.array([r for _, r in _LEG_SAMPLES])
    pel = g("pelvis")[..., :2]
    for i in range(P):
        limbs = np.concatenate([_arm_points(g(f"{s}_shoulder")[:, i], g(f"{s}_elbow")[:, i], g(f"{s}_wrist")[:, i]) for s in "lr"]
                               + [_leg_points(g(f"{s}_hip")[:, i], g(f"{s}_knee")[:, i], g(f"{s}_ankle")[:, i]) for s in "lr"], -2)
        lr_ = np.concatenate([rad[:6], rad[:6], lrad, lrad]) * Hs[0, i]
        for k in range(P):
            if k == i:
                continue
            near = np.linalg.norm(pel[:, i] - pel[:, k], axis=-1) < 1.6
            if not near.any():
                continue
            t_ = np.flatnonzero(near)
            d = torso_depth(jt[t_, k], limbs[t_], lr_ / Hs[0, k], Hs[0, k]).max(-1)
            d = np.maximum(d, ((lr_[None] + HEAD_R * Hs[0, k]) - np.linalg.norm(limbs[t_] - jt[t_, k, None, J["head"]], axis=-1)).max(-1))
            oth[t_, i] = np.maximum(oth[t_, i], d)
    body[..., 11] = (oth > 0.02).astype(float)

    arms = np.full((T, P, 2, len(ARM)), np.nan)
    palm = np.full((T, P, 2, len(PALM)), np.nan)
    Bc = np.stack([fwd, left, up], -2)                                              # [T,P,3,3] rows
    for k, s in enumerate("lr"):
        sh, el, wr, hd = g(f"{s}_shoulder"), g(f"{s}_elbow"), g(f"{s}_wrist"), g(f"{s}_hand")
        ua, fa = el - sh, wr - el
        arms[..., k, 0] = _ang(ua, fa)
        axis = _unit(wr - sh)
        e = _unit(ua - axis * _dot(ua, axis)[..., None])
        out_dir = left if s == "l" else -left
        sw = np.degrees(np.arcsin(np.clip(_dot(e, out_dir), -1, 1)))                # flare, as steady_elbows
        straight = arms[..., k, 0] < 12                                             # swivel undefined
        arms[..., k, 1] = np.where(straight, np.nan, sw)
        arms[..., k, 2] = _dot(axis, up)
        if T > 1:
            ec = np.einsum("tpij,tpj->tpi", Bc, e)
            prev = np.einsum("tpji,tpj->tpi", Bc[1:], ec[:-1])
            prev = _unit(prev - axis[1:] * _dot(prev, axis[1:])[..., None])
            fj = np.degrees(np.arccos(np.clip(_dot(prev, e[1:]), -1, 1)))
            moved = np.linalg.norm(jt[1:, :, 0, :2] - jt[:-1, :, 0, :2], axis=-1) < 0.5
            ok = ~newseg[1:, None] & moved & ~straight[1:] & ~straight[:-1]
            arms[1:, :, k, 3] = np.where(ok, (fj > 30).astype(float), np.nan)
        arms[..., k, 4] = _ang(fa, hd - wr)
        pc = wr + (hd - wr) * 0.45
        d = pc - ball[:, None]
        dist = np.linalg.norm(d, axis=-1)
        held = (hold[:, None] == np.arange(P)[None]) & (dist < 0.30)
        palm[..., k, 0] = np.where(held, np.degrees(np.arcsin(np.clip(d[..., 2] / np.maximum(dist, 1e-9), -1, 1))), np.nan)
        palm[..., k, 1] = np.where(held, (dist - R_BALL) * 100, np.nan)
    return body, arms, palm


def run_job(job):
    start, seed, event, dur = job
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    from sim2rim.sim.runner import simulate
    from sim2rim.sim.events import EventNotFound
    t0 = time.time()
    try:
        r = simulate(duration=dur, fps=30, seed=seed, start=start, required_event=event, max_event_attempts=3 if event else 1)
    except EventNotFound:
        return dict(job=job, ok=False, sec=time.time() - t0)
    except Exception as e:                                                          # keep the batch going
        return dict(job=job, ok=False, err=f"{type(e).__name__}: {e}", sec=time.time() - t0)
    fr = r["frames"]
    body, arms, palm = frame_metrics(fr, 30, [p.body.height for p in r["game"].people], r["events"], r["game"].c.ball_radius)
    acts = np.array([[str(a) for a in f["action"]] for f in fr])
    rom, rom_runs = rom_metrics(fr, acts, job)
    kinds = [p.kind for p in r["game"].people]
    return dict(job=job, ok=True, acts=acts, kinds=kinds, body=body.astype(np.float32), arms=arms.astype(np.float32),
                palm=palm.astype(np.float32), rom=rom.astype(np.float32), rom_runs=rom_runs, sec=time.time() - t0)


def default_jobs(seeds=4, dur=8.0):
    from sim2rim.sim.scenarios import SCENARIO_STARTS
    jobs = []
    for s in range(seeds * 4):
        jobs.append(("halfcourt", s, None, dur))
    for st in ("transition", "inbound", "jump_ball", "free_throw"):
        jobs += [(st, s, None, dur) for s in range(seeds)]
    for st in SCENARIO_STARTS:
        jobs += [(st, s, None, dur) for s in range(max(2, seeds // 2))]
    for ev in ("dunk", "alley_oop", "make_hook", "make_floater", "make_layup", "block", "steal_pass", "steal_dribble",
               "putback", "rebound", "pass:bounce", "pass:overhead", "pass:skip", "pump_fake", "contest", "deflection"):
        jobs += [(None, s, ev, dur) for s in range(max(2, seeds // 2))]
    return jobs


def aggregate(results):
    per = {}
    for r in results:
        if not r.get("ok"):
            continue
        acts, body, arms, palm = r["acts"], r["body"], r["arms"], r["palm"]
        for a in np.unique(acts):
            m = acts == a
            d = per.setdefault(a, dict(body=[], arms=[], palm=[], rom=[], runs=[], n=0))
            d["body"].append(body[m]); d["arms"].append(arms[m].reshape(-1, len(ARM))); d["n"] += int(m.sum())
            d["palm"].append(palm[m].reshape(-1, len(PALM)))
            d["rom"].append(r["rom"][m] if "rom" in r else np.full((int(m.sum()), 2), np.nan))
        for run in r.get("rom_runs", ()):
            per.setdefault(run[0], dict(body=[], arms=[], palm=[], rom=[], runs=[], n=0))["runs"].append(run)
    total = sum(d["n"] for d in per.values())
    out = {}
    for a, d in per.items():
        if not d["n"]:
            continue
        B, A, Pm = np.concatenate(d["body"]), np.concatenate(d["arms"]), np.concatenate(d["palm"])
        col = lambda X, names, n: X[:, names.index(n)]
        sw, el = col(A, ARM, "swivel"), col(A, ARM, "elev")
        v = {"frames": d["n"], "share": d["n"] / total}
        v["flip_rate"] = float(np.nansum(col(A, ARM, "flip")) / max(1, np.sum(~np.isnan(col(A, ARM, "flip")))) * 1000)
        v["flips"] = int(np.nansum(col(A, ARM, "flip")))
        series = {"swivel_raised": sw[el > 0.35], "swivel_mid": sw[(el > -0.45) & (el <= 0.35)], "swivel": sw,
                  "flex": col(A, ARM, "flex"), "hand_bend": col(A, ARM, "hand_bend")}
        for n in BODY:
            series[n] = col(B, BODY, n)
        lat, gap = col(Pm, PALM, "lat"), col(Pm, PALM, "gap")
        series["lat"], series["gap"] = lat, gap
        lat_ok = lat[~np.isnan(lat)]
        v["held_hand_frames"] = int(lat_ok.size)
        v["palm_extreme"] = float(np.mean(np.abs(lat_ok) > 35)) if lat_ok.size >= 20 else None
        v["palm_bottom"] = float(np.mean(lat_ok < -35)) if lat_ok.size >= 20 else None
        v["palm_top"] = float(np.mean(lat_ok > 35)) if lat_ok.size >= 20 else None
        for n in ("floor_pen", "pop", "knee_back", "arm_in", "ball_in", "arm_ball", "other_in",
                  "slip", "hip_dip", "crossed", "contact_gap", "ball_jump"):
            x = series[n][~np.isnan(series[n])]
            v[n] = float(x.mean()) if x.size else None
        Rm = np.concatenate(d["rom"])
        for k, (n, lim) in enumerate((("rom_joint", ROM_JOINT_DEG), ("rom_pose", ROM_POSE_RATIO))):
            x = Rm[:, k][~np.isnan(Rm[:, k])]
            v[f"{n}_out"] = float((x > lim).mean()) if x.size else None
            series[n] = Rm[:, k]
        worst = []
        for kind in ("joint", "pose"):
            worst += sorted((x for x in d["runs"] if x[1] == kind), key=lambda x: -x[2])[:3]
        v["rom_worst"] = worst
        for n, x in series.items():
            x = x[~np.isnan(x)]
            v[f"{n}_pct"] = {str(q): float(np.percentile(x, q)) for q in (1, 5, 50, 90, 95, 99)} if x.size >= 10 else None
        out[a] = v
    return out


def check(a, v):
    fails = {}
    for name, (metric, pct, op, thr, _) in GATES.items():
        if name in EXEMPT.get(a, ()):
            continue
        if metric.startswith("palm") or metric == "gap":
            if GRIP.get(a) == "skip" or v.get("held_hand_frames", 0) < 20:
                continue
            if name == "palm_extreme" and GRIP.get(a) in ("under", "top"):
                metric = "palm_top" if GRIP[a] == "under" else "palm_bottom"
        if pct is None:
            x = v.get(metric)
        else:
            p = v.get(f"{metric}_pct")
            x = None if p is None else p[str(pct)]
        if x is None:
            continue
        bad = x > thr if op == "<=" else x < thr
        if bad:
            fails[name] = round(float(x), 3)
    return fails


def report(score, only=None, compare=None):
    rows = sorted(score.items(), key=lambda kv: -kv[1]["frames"])
    lines = ["| action | share | fails | " + " | ".join(GATES) + " |", "|" + "---|" * (len(GATES) + 3)]
    for a, v in rows:
        if only and a not in only:
            continue
        f = v["fails"]
        cells = []
        for name, (metric, pct, *_ ) in GATES.items():
            x = f.get(name)
            cur = v.get(metric) if pct is None else (v.get(f"{metric}_pct") or {}).get(str(pct))
            txt = "-" if cur is None else (f"{cur:.2f}" if abs(cur) < 10 else f"{cur:.0f}")
            if compare and a in compare:
                cv = compare[a]
                old = cv.get(metric) if pct is None else (cv.get(f"{metric}_pct") or {}).get(str(pct))
                if old is not None and cur is not None and abs(old - cur) > 1e-6:
                    txt = f"{(f'{old:.2f}' if abs(old) < 10 else f'{old:.0f}')}→{txt}"
            cells.append(f"**{txt}**" if x is not None else txt)
        lines.append(f"| {a} | {v['share']*100:.1f}% | {len(f)} | " + " | ".join(cells) + " |")
    worst = [(a, v) for a, v in rows if v.get("rom_worst") and (not only or a in only)]
    if worst:
        lines += ["", "## Worst range-of-motion flags", "",
                  "Per action, the worst runs of flagged frames (joint: degrees outside the real range; pose: distance "
                  "over the threshold). Re-run a job with `simulate(start=..., seed=..., required_event=...)` and look "
                  "at the player and frame given, or `rom_check.py clip` on its render.", "",
                  "| action | kind | value | what | job | player | frames (worst) |", "|---|---|---|---|---|---|---|"]
        for a, v in sorted(worst, key=lambda kv: -(kv[1].get("rom_joint_out") or 0) - (kv[1].get("rom_pose_out") or 0)):
            for (_, kind, val, what, job, pid, f0, f1, w) in v["rom_worst"]:
                unit = " deg" if kind == "joint" else "x"
                lines.append(f"| {a} | {kind} | {val}{unit} | {what} | {job} | p{pid} | {f0}-{f1} ({w}) |")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=4)
    ap.add_argument("--dur", type=float, default=8.0)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--out", default=os.path.join(ROOT, "out/_dev/realism/scorecard"))
    ap.add_argument("--compare")
    ap.add_argument("--only")
    a = ap.parse_args()
    jobs = default_jobs(a.seeds, a.dur)
    t0 = time.time()
    if _rom()[1] is None:
        print("rom_check envelope missing (python tools/realism/rom_check.py build ...): rom gates skipped")
    with get_context("fork").Pool(a.workers, maxtasksperchild=8) as pool:
        results = pool.map(run_job, jobs, chunksize=1)
    okn = sum(r["ok"] for r in results)
    errs = [r for r in results if r.get("err")]
    score = aggregate(results)
    for act, v in score.items():
        v["fails"] = check(act, v)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out + ".json", "w") as f:
        json.dump(dict(jobs=len(jobs), ok=okn, errors=[(list(r["job"]), r["err"]) for r in errs], gates={k: v[4] for k, v in GATES.items()},
                       actions=score), f, indent=1, default=float)
    cmp = json.load(open(a.compare))["actions"] if a.compare else None
    md = report(score, set(a.only.split(",")) if a.only else None, cmp)
    gate_help = "\n".join(f"- **{k}**: {v[4]} ({v[2]} {v[3]})" for k, v in GATES.items())
    with open(a.out + ".md", "w") as f:
        f.write(f"# Realism scorecard\n\n{okn}/{len(jobs)} sims, {time.time()-t0:.0f}s. Bold = gate failed.\n\n{md}\n\n## Gates\n{gate_help}\n")
    print(md)
    nfail = sum(bool(v["fails"]) for v in score.values())
    print(f"\n{okn}/{len(jobs)} sims ok, {len(errs)} errors, {len(score)} actions, {nfail} with failed gates, {time.time()-t0:.0f}s -> {a.out}.md")
    for r in errs[:5]:
        print("error", r["job"], r["err"])


if __name__ == "__main__":
    main()
