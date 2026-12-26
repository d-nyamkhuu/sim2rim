"""Motion quality metrics over a batch of engine runs (no rendering):
foot skate (horizontal speed of grounded ankles), hip collapse, min pairwise pelvis distance.
python tools/motion_metrics.py [n_seeds] [pace]
python tools/motion_metrics.py --showcases 0 2 15
python tools/motion_metrics.py --tactics 15"""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import itertools

from sim2rim.bridge import simulate
from sim2rim.core.skeleton import J, unit
from sim2rim.sim.diagnostics import hand_pads


def _local(jt):
    """Joints in each person's pelvis frame (x = facing from the hip line, z = up): [T, P, NJ, 3]."""
    pel = jt[:, :, J["pelvis"]]
    lv = jt[:, :, J["l_hip"]] - jt[:, :, J["r_hip"]]
    lv[..., 2] = 0
    lv /= np.maximum(np.linalg.norm(lv, axis=-1, keepdims=True), 1e-9)
    fw = np.stack([lv[..., 1], -lv[..., 0], np.zeros_like(lv[..., 0])], -1)
    d = jt - pel[:, :, None]
    return np.stack([(d * fw[:, :, None]).sum(-1), (d * lv[:, :, None]).sum(-1), d[..., 2]], -1)


def continuity(frames, players, fps):
    """Measure adjacent exported poses, including entry to and exit from receiving actions."""
    jt = np.stack([f["joints"][players] for f in frames]).astype(float)
    live_step = ~np.array([f["cut"] for f in frames[1:]])
    step = np.linalg.norm(np.diff(_local(jt), axis=0), axis=-1)
    # The ear line gives the head's left axis even when the player looks up.
    ears = jt[:, :, J["l_ear"]] - jt[:, :, J["r_ear"]]
    left = unit(jt[:, :, J["l_shoulder"]] - jt[:, :, J["r_shoulder"]])
    up = unit(jt[:, :, J["neck"]] - jt[:, :, J["chest"]])
    yaw = np.arctan2(-(ears * np.cross(left, up)).sum(-1), (ears * left).sum(-1))
    world = np.arctan2(-ears[..., 0], ears[..., 1])
    world_step = np.abs(np.degrees(np.diff(np.unwrap(world, axis=0), axis=0)))
    yaw_step = np.abs(np.degrees(np.diff(np.unwrap(yaw, axis=0), axis=0)))
    actions = np.array([f["action"] for f in frames])[:, players]
    receiving = np.isin(actions, ("catch", "running_catch", "rebound", "pickup", "free_throw", "pass_handoff"))
    hands = step[:, :, [J["l_hand"], J["r_hand"]]][live_step[:, None] & (receiving[:-1] | receiving[1:])]

    spin, yaw_error = [], []
    for prev, curr in itertools.pairwise(frames):
        holder = curr["ball_holder"]
        if curr["cut"] or curr["ball_state"] != "held" or prev["ball_state"] != "held" or holder < 0 or holder != prev["ball_holder"]:
            continue
        before, after = (unit(f["ball_quat"].astype(float)) for f in (prev, curr))
        dyaw = float(curr["yaw"][holder]) - float(prev["yaw"][holder])
        w, x, y, z = before
        expected = np.cos(dyaw / 2) * before + np.sin(dyaw / 2) * np.array([-z, -y, x, w])
        for sample, reference in ((spin, before), (yaw_error, expected)):
            angle = 2 * np.arccos(np.clip(abs(after @ reference), 0.0, 1.0))
            sample.append(angle * fps)
    return {
        "max_held_spin_rad_s": max(spin, default=None),
        "max_held_yaw_error_rad_s": max(yaw_error, default=None),
        "max_rel_head_step_m": step[live_step, :, J["head"]].max(),
        "max_world_head_yaw_step_deg": world_step[live_step].max(),
        "max_head_yaw_step_deg": yaw_step[live_step].max(),
        "max_rel_hand_step_m": hands.max() if hands.size else None,
    }


def showcase_metrics(result):
    """Measure exported player poses and ball positions, including each impact with a moving handler."""
    impacts = {e["frame"] for e in result["events"] if e["type"] == "floor_bounce"}
    frames, fps = result["frames"], result["fps"]
    players = [p["pid"] for p in result["people"] if p["team"] >= 0]
    metrics = continuity(frames, players, fps)
    joints = np.stack([f["joints"][players] for f in frames]).astype(float)
    yaw = np.stack([f["yaw"][players] for f in frames]).astype(float)
    speed = np.linalg.norm(np.stack([f["vel"][players] for f in frames]), axis=-1)
    running = (speed > 2) & ~np.stack([f["airborne"][players] for f in frames])
    high = joints[:, :, [J["l_ankle"], J["r_ankle"]], 2].min(-1) > 0.16
    metrics["both_high"] = int((running & high).sum())
    metrics["running_samples"] = int(running.sum())
    twists, elbows = [], []
    for side in ("l", "r"):
        toe, heel, sh, el, wr = [joints[:, :, J[f"{side}_{part}"]] for part in ("toe", "heel", "shoulder", "elbow", "wrist")]
        foot = toe - heel
        angle = (np.arctan2(foot[..., 1], foot[..., 0]) - yaw + np.pi) % (2 * np.pi) - np.pi
        twists.append(np.abs(np.degrees(angle)).max())
        cosine = (unit(sh - el) * unit(wr - el)).sum(-1)
        elbows.append(np.degrees(np.arccos(np.clip(cosine.min(), -1, 1))))
    metrics.update(max_foot_twist_deg=max(twists), max_elbow_angle_deg=max(elbows))
    ratios, gravities = [], []
    for i in range(1, len(frames)):
        curr, prev = frames[i], frames[i - 1]
        ph, old = curr["dribble_phase"], prev["dribble_phase"]
        pid = curr["ball_holder"]
        if ph is None or old is None or curr["cut"] or prev["ball_holder"] != pid:
            continue
        v = np.linalg.norm(curr["vel"][pid])
        if i in impacts and v > 1e-6:
            ratios.append(fps * np.linalg.norm(curr["ball_pos"][:2] - prev["ball_pos"][:2]) / v)
        if i >= 2 and frames[i - 2]["ball_holder"] == pid and not prev["cut"]:
            first = frames[i - 2]["dribble_phase"]
            if (
                first is not None
                and first < old < ph
                and i not in impacts
                and i - 1 not in impacts
                and curr["ball_pos"][2] > prev["ball_pos"][2]
            ):
                heights = [float(f["ball_pos"][2]) for f in frames[i - 2 : i + 1]]
                gravities.append((2 * heights[1] - heights[0] - heights[2]) * fps**2 / 9.81)
    metrics.update(
        moving_impacts=len(ratios),
        min_bounce_ratio=min(ratios, default=None),
        min_rise_g=min(gravities, default=None),
        max_rise_g=max(gravities, default=None),
    )
    return metrics


def stiffness(jt, cut, fps=30):
    """Stiffness measures on body-local motion (lower = livelier):
    frozen_upper_pct  person-frames where wrists, elbows, shoulders and head all move < 2 cm/s
    wrist_stop_per_s  times per person-second a wrist comes to a dead stop (< 3 cm/s) from > 0.5 m/s
                      within the previous 0.2 s (linear-ease keyframes do this at every key)
    shoulder_roll_deg std of the shoulder-line roll against the hip line while moving > 2 m/s"""
    L = _local(jt)
    ok = ~cut[1:]
    v = np.linalg.norm(L[1:] - L[:-1], axis=-1) * fps  # [T-1, P, NJ]
    up = [J[n] for n in ("l_wrist", "r_wrist", "l_elbow", "r_elbow", "l_shoulder", "r_shoulder", "head")]
    frozen = (v[:, :, up].max(-1) < 0.02)[ok]
    stops, secs = 0, 0.0
    k = int(0.2 * fps)
    for w in ("l_wrist", "r_wrist"):
        s = np.where(ok[:, None], v[:, :, J[w]], np.nan)
        for t in range(k, s.shape[0]):
            hit = (s[t] < 0.03) & (s[t - 1] >= 0.03) & (np.nanmax(s[t - k : t], axis=0) > 0.5)
            stops += int(hit.sum())
        secs += s.shape[0] * s.shape[1] / fps
    sh = L[:, :, J["l_shoulder"]] - L[:, :, J["r_shoulder"]]
    roll = np.degrees(np.arctan2(sh[..., 2], np.abs(sh[..., 1])))
    pv = np.linalg.norm(jt[1:, :, J["pelvis"], :2] - jt[:-1, :, J["pelvis"], :2], axis=-1) * fps
    mv = (pv > 2.0) & ok[:, None]
    return frozen, stops, secs, roll[1:][mv]


def contact_skate(jt, air, cut, fps=30):
    """Horizontal speed of the foot's ground contact point: the foot rolls heel -> flat -> toe, so the ankle
    legitimately moves while the toe (push-off) or heel (strike) is planted. Per grounded foot-frame the
    slower of toe and heel, among those on the floor in both frames."""
    out = []
    for s in ("l", "r"):
        v, g = [], []
        for part in ("toe", "heel"):
            A = jt[:, :, J[f"{s}_{part}"]]
            z0 = np.percentile(A[..., 2], 5)
            g.append((A[1:, :, 2] < z0 + 0.012) & (A[:-1, :, 2] < z0 + 0.012))
            v.append(np.linalg.norm(A[1:, :, :2] - A[:-1, :, :2], axis=-1) * fps)
        vv = np.where(g[0], v[0], np.inf)
        vv = np.minimum(vv, np.where(g[1], v[1], np.inf))
        ok = (g[0] | g[1]) & ~air[1:] & ~air[:-1] & ~cut[1:, None]
        out.append(vv[ok])
    return np.concatenate(out)


def slide_stats(jt, frames, air):
    """Sideways movement (velocity mostly along the body's left-right axis, > 1 m/s, on the ground):
    fraction of person-frames with the feet crossed along that axis (left ankle right of the right ankle)."""
    yaw = np.stack([f["yaw"] for f in frames])
    vel = np.stack([f["vel"] for f in frames])
    left = np.stack([-np.sin(yaw), np.cos(yaw)], -1)
    sp = np.linalg.norm(vel, axis=-1)
    m = (sp > 1.0) & (np.abs((vel * left).sum(-1)) > 0.8 * sp) & ~air
    d = ((jt[:, :, J["l_ankle"], :2] - jt[:, :, J["r_ankle"], :2]) * left).sum(-1)
    return int((d[m] < 0.0).sum()), int(m.sum()), float(np.abs(d[m]).max()) if m.any() else 0.0


def metrics(n=6, pace=1.5, dur=10.0):
    skate, low, sep, n_pf = [], 0, [], 0
    cskate, n_cross, n_lat, spread = [], 0, 0, 0.0
    fro, stops, secs, rolls = [], 0, 0.0, []
    for seed in range(n):
        r = simulate(duration=dur, fps=30, seed=seed, start=["halfcourt", "transition", "inbound"][seed % 3], pace=pace)
        jt = np.stack([f["joints"] for f in r["frames"]])
        cut = np.array([f.get("cut", False) for f in r["frames"]])
        air = np.stack([f["airborne"] for f in r["frames"]])
        cskate.append(contact_skate(jt, air, cut))
        c_, l_, w_ = slide_stats(jt, r["frames"], air)
        n_cross += c_
        n_lat += l_
        spread = max(spread, w_)
        f_, s_, t_, r_ = stiffness(jt, cut)
        fro.append(f_.ravel())
        stops += s_
        secs += t_
        rolls.append(r_)
        for a in ("l_ankle", "r_ankle"):
            A = jt[:, :, J[a]]
            z0 = np.percentile(A[..., 2], 5)
            grounded = (A[1:, :, 2] < z0 + 0.012) & (A[:-1, :, 2] < z0 + 0.012) & ~air[1:] & ~air[:-1] & ~cut[1:, None]
            v = np.linalg.norm(A[1:, :, :2] - A[:-1, :, :2], axis=-1) * 30
            skate.append(v[grounded])
        standing = np.array([f["action"] for f in r["frames"]]) != "charge_fall"
        low += int((jt[:, :, J["pelvis"], 2][standing] < 0.6).sum())
        n_pf += int(standing.sum())
        P = jt[:, :, J["pelvis"], :2]
        D = np.linalg.norm(P[:, :, None] - P[:, None], axis=-1)
        D[:, range(P.shape[1]), range(P.shape[1])] = 9
        sep.append(D.min(axis=(1, 2)))
    sk = np.concatenate(skate)
    sp = np.concatenate(sep)
    return {
        "skate_mean_mps": round(float(sk.mean()), 3),
        "skate_p95_mps": round(float(np.percentile(sk, 95)), 3),
        "skate_frac_gt_0p5": round(float((sk > 0.5).mean()), 4),
        "pelvis_below_0p6_pct": round(100 * low / n_pf, 3),
        "min_pelvis_sep": round(float(sp.min()), 3),
        "frames_sep_lt_0p38_pct": round(100 * float((sp < 0.38).mean()), 2),
        "frozen_upper_pct": round(100 * float(np.concatenate(fro).mean()), 2),
        "wrist_stop_per_s": round(stops / max(secs, 1e-9), 3),
        "shoulder_roll_deg": round(float(np.concatenate(rolls).std()), 2),
        "contact_skate_mean_mps": round(float(np.concatenate(cskate).mean()), 3),
        "contact_skate_frac_gt_0p5": round(float((np.concatenate(cskate) > 0.5).mean()), 4),
        "slide_feet_crossed_pct": round(100 * n_cross / max(n_lat, 1), 2),
        "slide_max_feet_apart_m": round(spread, 2),
    }


def showcase_sweep(seeds):
    """Reproduce the seven-second, full-team sweep without rendering or candidate retries."""
    from sim2rim.sim.events import SHOWCASES

    rows = []
    for seed in seeds:
        for start in SHOWCASES:
            result = simulate(start=start, seed=seed, fps=24, duration=7)
            events = result["events"]
            gather, shot = (next(e for e in events if e["type"] == kind) for kind in ("shot_start", "shot"))
            shooter = shot["player"]
            contact = [
                np.linalg.norm(hand_pads(f["joints"][shooter]) - f["ball_pos"], axis=1).min()
                for f in result["frames"][gather["frame"] : shot["frame"]]
                if f["ball_holder"] == shooter
            ]
            rows.append(
                dict(
                    seed=seed,
                    start=start,
                    **showcase_metrics(result),
                    max_finish_pad_distance_m=float(max(contact)),
                    events=[
                        {k: e[k] for k in ("frame", "type", "player", "other")}
                        | ({"kind": e["attrs"]["kind"]} if "kind" in e["attrs"] else {})
                        for e in events
                    ],
                )
            )
    return {"fps": 24, "seconds": 7, "court": "nba", "frame_origin": 0, "seeds": seeds, "results": rows}


# Include the complete opening possession and landing. A press break also
# needs time for the throw-in, advance, and subsequent half-court finish.
TACTIC_SECONDS = {"dho": 8, "pindown": 8, "horns_split": 6, "post_iso": 7, "drive_kick": 8, "zone_offense": 10, "fullcourt_press": 16}


def tactical_metrics(result):
    frames, spec = result["frames"], result["court"]
    players = [p["pid"] for p in result["people"] if p["team"] >= 0]
    m = showcase_metrics(result)
    joints = np.stack([f["joints"] for f in frames])
    local = _local(joints[:, players].astype(float))
    hand_step = np.linalg.norm(np.diff(local[:, :, [J["l_hand"], J["r_hand"]]], axis=0), axis=-1)
    m["max_all_hand_step_m"] = float(hand_step[[not f["cut"] for f in frames[1:]]].max())
    pelvis = joints[:, :, J["pelvis"], :2]
    i, j = np.triu_indices(len(result["people"]), 1)
    m["min_pelvis_sep_m"] = float(np.linalg.norm(pelvis[:, i] - pelvis[:, j], axis=2).min())
    # Minimum gym wall distances in render/arena.py. A camera or an
    # environment draw may place a wall farther from the court.
    walls = [spec.half_length + 3.0, spec.half_width + 6.4]
    ball = np.stack([f["ball_pos"][:2] for f in frames])
    m["min_wall_clearance_m"] = float(min((walls - abs(joints[..., :2])).min(), (walls - abs(ball) - spec.ball_radius).min()))
    court = [spec.half_length, spec.half_width]
    outside = np.any(abs(np.stack([f["pos"][players] for f in frames])) > court, axis=2)
    ball_out = np.any(abs(ball) > court, axis=1)
    # A thrower starts outside the baseline and runs back onto the floor.
    # Exempt only that opening excursion and the ball entering on the throw.
    for event in result["events"]:
        if event["frame"] == 0 and event["type"] == "inbound_setup":
            thrower = players.index(event["player"])
            for samples in (outside[:, thrower], ball_out):
                inside = np.flatnonzero(~samples)
                samples[: inside[0] if inside.size else len(samples)] = False
    m["player_oob_samples"] = int(outside.sum())
    m["ball_oob_samples"] = int(ball_out.sum())
    m["out_of_bounds_events"] = sum(e["type"] == "out_of_bounds" for e in result["events"])
    return m


def tactical_sweep(seeds):
    rows = []
    for seed in seeds:
        for start, duration in TACTIC_SECONDS.items():
            result = simulate(start=start, seed=seed, fps=24, duration=duration, environment="gym")
            rows.append(
                {
                    "start": start,
                    "seconds": duration,
                    "seed": seed,
                    "frames": len(result["frames"]),
                    "defense": result["replay_metadata"]["defense_scheme"],
                    "metrics": tactical_metrics(result),
                    "events": result["events"],
                }
            )
    return {"fps": 24, "court": "nba", "environment": "gym", "seeds": seeds, "results": rows}


def officiating_sweep(seeds):
    from sim2rim.sim.events import OFFICIATING_STARTS, event_selector, matching_event

    rows = []
    for seed in seeds:
        for start in OFFICIATING_STARTS:
            result = simulate(start=start, seed=seed, fps=24, duration=6, court="nba", environment="arena")
            events, frames = result["events"], result["frames"]
            ruling = matching_event(events, event_selector(start))
            if ruling is None:
                raise ValueError(f"Missing {start} for seed {seed}")
            metrics = showcase_metrics(result)
            metrics["ruling_frame"] = ruling["frame"]
            if start in ("buzzer_beater", "shot_clock_violation"):
                horn = next(i for i, f in enumerate(frames) if f["buzzer_remaining"] == 0)
                metrics.update(horn_frame=horn, horn_ball_state=frames[horn]["ball_state"], horn_holder=frames[horn]["ball_holder"])
            if start == "tov_charge":
                pid = ruling["other"]
                fallen = [f for f in frames if f["action"][pid] == "charge_fall"]
                metrics["fall_frames"] = len(fallen)
            if start == "tov_charge" and len(fallen) > 1:
                pose = np.stack([f["joints"][pid] for f in fallen])
                pelvis = pose[:, J["pelvis"]]
                metrics.update(
                    fall_frames=len(pose),
                    min_fall_pelvis_m=float(pelvis[:, 2].min()),
                    recovered_pelvis_m=float(pelvis[-1, 2]),
                    min_joint_z_m=float(pose[..., 2].min()),
                    fall_slide_m=float(np.linalg.norm(pelvis[-1, :2] - pelvis[0, :2])),
                    max_fall_head_speed_mps=float(24 * np.linalg.norm(np.diff(pose[:, J["head"]], axis=0), axis=-1).max()),
                    max_fall_hand_speed_mps=float(24 * np.linalg.norm(np.diff(pose[:, [J["r_hand"], J["l_hand"]]], axis=0), axis=-1).max()),
                )
            rows.append({"start": start, "seed": seed, "frames": len(frames), "metrics": metrics, "events": events})
    return {"fps": 24, "seconds": 6, "court": "nba", "environment": "arena", "seeds": seeds, "results": rows}


if __name__ == "__main__":
    if sys.argv[1:2] in (["--showcases"], ["--tactics"], ["--officiating"]):
        sweep = {"--tactics": tactical_sweep, "--showcases": showcase_sweep, "--officiating": officiating_sweep}[sys.argv[1]]
        print(json.dumps(sweep([int(a) for a in sys.argv[2:]] or [15]), default=float, indent=2))
        sys.exit(0)
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 6
    pace = float(sys.argv[2]) if len(sys.argv) > 2 else 1.5
    print(metrics(n, pace))
