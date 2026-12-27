"""Development screens on neutral landmarks. No skin or investment verdict."""
from collections import Counter

import numpy as np

from .physics import GRAVITY
from .timeline import HZ, J, event_metadata


def summary(samples, ticks=None):
    samples = np.asarray(samples)
    result = {"n": int(samples.size)}
    if samples.size:
        result.update(p50=float(np.median(samples)), p95=float(np.percentile(samples, 95)),
                      max=float(samples.max()))
        if ticks is not None:
            result["worst_tick"] = int(np.asarray(ticks).flat[samples.argmax()])
    return result


def plant_slide(r):
    """Longer of two contact paths per plant. A rolling heel may leave the floor."""
    paths = []
    for actor, side in np.ndindex(r.feet.shape[1:]):
        support = r.feet[:, actor, side]
        sole = r.joints[:, actor, [J["l_heel"] + side, J["l_toe"] + side]]
        grounded = sole[..., 2] <= .025
        distance = np.linalg.norm(np.diff(sole[..., :2], axis=0), axis=-1)
        distance *= grounded[1:] & grounded[:-1]
        split = np.flatnonzero(np.diff(support)) + 1
        boundaries = np.union1d(split, r.meta.get("cuts", [])).astype(int)
        for run in np.split(np.arange(len(r)), boundaries):
            if len(run) and support[run[0]]:
                travel = distance[run[:-1]].sum(axis=0)
                observed = np.any(grounded[run[1:]] & grounded[run[:-1]])
                paths.append(dict(tick=int(run[0]), end=int(run[-1]), actor=actor,
                                  side="LR"[side], cm=float(100*max(travel)) if observed else None))
    known = [x for x in paths if x["cm"] is not None]
    return dict(summary([x["cm"] for x in known]), unobserved=len(paths)-len(known),
                worst=max(known, key=lambda x: x["cm"], default=None))


def palm_distance(r):
    """Signed distance from wrist-hand segments to the ball surface, in metres."""
    # Replay files that predate league-specific sizing used a 12 cm sphere.
    wrist = r.joints[:, :, J["l_wrist"]:J["r_wrist"]+1].astype(float)
    segment = r.joints[:, :, J["l_hand"]:J["r_hand"]+1] - wrist
    delta = r.ball[:, None, None] - wrist
    ratio = (delta*segment).sum(-1) / np.maximum((segment**2).sum(-1), 1e-12)
    return (np.linalg.norm(delta - ratio.clip(0, 1)[..., None]*segment, axis=-1)
            - r.meta.get("ball_radius", .12))


def ownership(r):
    """Pilot conventions. Catch announcements on imported tracks can lag one tick."""
    launches = {(e["tick"], e["actor"]) for e in r.events if e["type"] in ("pass", "release")}
    catches = {(e["tick"], e["actor"]) for e in r.events if e["type"] == "catch"}
    tips = {(e["tick"], e["actor"]) for e in r.events if e["type"] in ("tip", "block")}
    strips = {(e["tick"], e.get("from_actor"), e["actor"]) for e in r.events
              if e["type"] == "steal" and e.get("kind") == "dribble"}
    invalid = set()
    lag = int("source_start" in r.meta)
    cuts = set(r.meta.get("cuts", []))
    for tick in np.flatnonzero(np.diff(r.owner)) + 1:
        old, new = r.owner[tick-1:tick+1]
        if tick in cuts:
            continue
        if old >= 0 and (tick, old) not in launches and (tick, old, new) not in strips:
            invalid.add(int(tick))
        if new >= 0 and not any((tick+i, new) in catches and tick+i not in cuts
                                for i in range(lag+1)):
            invalid.add(int(tick))
    for t, actor in launches:
        if actor < 0 or r.owner[t] != -1 or (t and t not in cuts and r.owner[t-1] != actor):
            invalid.add(t)
    for t, actor in catches:
        separate = any(t-i in cuts for i in range(lag+1))
        previous = r.owner[t-lag-1] if t > lag and not separate else -1
        if actor < 0 or r.owner[t] != actor or (previous != -1 and (t, previous, actor) not in strips):
            invalid.add(t)
    for t, actor in zip(*np.nonzero(r.hands.any(-1))):
        tip = r.owner[t] == -1 and (t, actor) in tips
        if r.owner[t] != actor and (t, actor) not in launches and not tip:
            invalid.add(int(t))
    return sorted(invalid)


def flight_residual(r, continuous):
    # Change of velocity, corrected for gravity. Only compare three consecutive
    # free samples. Fractional impacts disturb two adjacent second differences.
    free = r.owner == -1
    ends = [e["tick"] for e in r.events if e["type"] in ("receive", "catch")]
    bounds = np.sort([*ends, *r.meta.get("cuts", []), len(r)])
    for start in (e["tick"] for e in r.events if e["type"] == "dribble"):
        end = bounds[np.searchsorted(bounds, start, side="right")]
        free[start:end] = True
    valid = free[2:] & free[1:-1] & free[:-2] & continuous
    for e in r.events:
        if e["type"] in ("bounce", "rim_hit", "board_hit", "wall_hit", "tip", "block", "net"):
            valid[max(0, e["tick"]-2):e["tick"]] = False
    error = np.diff(r.ball.astype(float), n=2, axis=0)*HZ
    error[:, 2] += GRAVITY/HZ
    residual = np.linalg.norm(error, axis=-1)
    return dict(summary(residual[valid], np.flatnonzero(valid)+1),
                over_005_mps_ticks=(np.flatnonzero(valid & (residual > .05))+1).tolist())


def common_frames(r):
    events = [event_metadata(event) for event in r.events]
    for fps in (24, 30, 60):
        sampled = r.sample(fps)
        if [{k: v for k, v in e.items() if k != "frame"}
                for e in sampled["events"]] != events:
            return False
        for key in ("joints", "ball", "hands", "feet", "owner"):
            if not np.array_equal(getattr(r, key)[::HZ//fps], sampled[key]):
                return False
    return True


def locked_differences(reference, test):
    changed = [key for key in ("feet", "ball", "owner")
               if not np.array_equal(getattr(reference, key), getattr(test, key))]
    for key in ("actors", "events"):
        if getattr(reference, key) != getattr(test, key):
            changed.append(key)
    for key in ("xy", "yaw"):
        if key not in reference.meta or reference.meta[key] != test.meta.get(key):
            changed.append(key)
    return changed


def audit(r):
    r.validate()
    request = r.meta.get("request", {})
    windows = r.meta.get("windows") or request.get("windows", {})
    missed = [name for name, (low, high) in windows.items()
              if not any(e["type"] == name and low <= e["tick"] <= high
                         and e["actor"] == (2 if name == "pass" else 0)
                         for e in r.events)]
    attempts = r.meta.get("attempts", [])
    cut = np.isin(np.arange(len(r)), r.meta.get("cuts", []))
    continuous = ~(cut[2:] | cut[1:-1])
    jumps = np.linalg.norm(np.diff(r.joints.astype(float), n=2, axis=0), axis=-1)
    jumps = jumps[continuous].max(axis=-1)*HZ
    flags = np.zeros_like(r.feet[..., 0])
    for side in ("l_", "r_"):
        for limb in (("hip", "knee", "ankle"), ("shoulder", "elbow", "wrist")):
            chain = r.joints[:, :, [J[side+k] for k in limb]]
            lengths = np.linalg.norm(np.diff(chain, axis=2), axis=-1)
            typical = np.median(lengths, axis=0)
            flags |= ((abs(lengths-typical) > .03*typical) | (lengths < .01)).any(-1)
    palm = palm_distance(r)
    # The support masks on imported clips are distance-thresholded. Also show
    # every requested touch, including ones with no marked support.
    touches = [e for e in r.events if e["type"] in ("catch", "gather", "pass", "release")
               and e["actor"] >= 0]
    touch_gaps = [float(abs(palm[e["tick"], e["actor"]]).min()*100) for e in touches]
    xy = np.asarray(r.meta.get("xy", r.joints[:, :, J["pelvis"], :2]), dtype=float)
    speed = np.linalg.norm(np.diff(xy[:, 0], axis=0), axis=1)*HZ
    return dict(
        scenario=r.meta["scenario"], seed=r.meta["seed"], pace=r.meta.get("pace"),
        source=r.meta.get("source"), ticks=len(r), actors=len(r.actors),
        source_start=r.meta.get("source_start"), events=r.events,
        matched=r.meta.get("matched"), windows=windows, missed=missed,
        in_window=not missed if windows else None,
        planning_candidates=len(attempts) or None,
        rejections=dict(Counter(str(a["rejected"]) for a in attempts if a.get("rejected"))),
        speed_source="path" if "xy" in r.meta else "pelvis",
        initial_speed_mps=float(speed[0]) if len(speed) else None, speed_mps=summary(speed[~cut[1:]]),
        slide_cm=plant_slide(r), hands_from=r.meta.get("hands_from", "replay contact labels"),
        supporting_gap_cm=summary(100*abs(palm[r.hands]), np.nonzero(r.hands)[0]),
        event_gap_cm=summary(touch_gaps, [e["tick"] for e in touches]),
        hand_overlap_cm=summary(100*np.maximum(0, -palm[r.hands]), np.nonzero(r.hands)[0]),
        joint_velocity_jump_mps=summary(jumps, np.repeat(np.flatnonzero(continuous)+1, len(r.actors))),
        length_flags_per_actor_second=float(flags.mean()*HZ),
        ownership_flags=ownership(r), flight_delta_mps=flight_residual(r, continuous),
        common_frames=common_frames(r), skinned_metrics=None,
    )
