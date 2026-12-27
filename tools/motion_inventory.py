"""Measure exported 120 Hz poses by start, outcome and observed action.

Run python -m tools.motion_inventory out/native.json. For production pose
stages, add --motion-catalog PATH --solve-contacts. Pose landmarks are
proxies for the rendered surfaces, so inspect flagged moments on the skin.
"""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from sim2rim.engine.anatomy import norm, unit
from sim2rim.engine.rules import OUTCOMES, STARTS
from sim2rim.engine.timeline import HZ, J, JOINTS
from sim2rim.bridge import simulate


def _summary(values):
    values = values[np.isfinite(values)]
    if not values.size:
        return {"n": 0}
    return dict(n=values.size, min=float(values.min()), p95=float(np.percentile(values, 95)),
                max=float(values.max()))


def _flexion(a, b, c):
    cosine = (unit(b-a)*unit(c-b)).sum(-1)
    return np.degrees(np.arccos(np.clip(cosine, -1, 1)))


def measure(result):
    """Keep transition spikes at entry to an action. Exclude edits at cuts."""
    if result["fps"] != HZ:
        raise ValueError("Use 120 Hz output to measure adjacent simulation ticks")
    frames = result["frames"]

    def stack(key):
        return np.stack([f[key] for f in frames])

    joints = stack("joints").astype(float)
    actions = stack("action")
    categories = np.where(actions == "idle", stack("loco"), actions)
    feet, hands = stack("foot_contact"), stack("hand_contact")
    ball = stack("ball_pos")
    radius = result["court"].ball_radius
    valid = ~stack("cut")
    valid[0] = False
    continuous = valid & np.roll(valid, 1)

    def pair(name):
        return joints[:, :, [J["l_"+name], J["r_"+name]]]

    def difference(data):
        return np.diff(data, axis=0, prepend=data[:1])*HZ

    velocity = difference(joints)
    speed = norm(velocity)
    jump = norm(difference(velocity))/HZ
    speed[~valid] = np.nan
    jump[~continuous] = np.nan
    head = joints[:, :, J["head"]]
    root = joints[:, :, J["pelvis"]]
    left = unit(pair("hip")[:, :, 0]-pair("hip")[:, :, 1])
    facing = np.cross(left, [0., 0., 1.])
    # Ignore translation and rotation when checking for a frozen pose.
    local = joints-root[:, :, None]
    body = np.stack(((local*left[:, :, None]).sum(-1),
                     (local*facing[:, :, None]).sum(-1), local[..., 2]), -1)
    moving = norm(difference(body)).max(-1)
    moving[~valid] = np.nan
    v = velocity[:, :, J["pelvis"]]
    lateral = ((abs((left*v).sum(-1)) > .8*norm(v)) & (norm(v) > 1.) & feet.any(-1))
    ankle = pair("ankle")
    width = ((ankle[:, :, 0]-ankle[:, :, 1])*left).sum(-1)
    palm = abs(norm(pair("hand")-ball[:, None, None])-radius)

    def centerline(start, end, lift=0.):
        axis = pair(end)-pair(start)
        delta = ball[:, None, None]-pair(start)-[0., 0., lift]
        u = (delta*axis).sum(-1)/np.maximum((axis*axis).sum(-1), 1e-12)
        return norm(delta-np.clip(u, 0., 1.)[..., None]*axis)

    hand_overlap = np.maximum(0., radius-centerline("wrist", "hand"))
    lower_leg = np.minimum(centerline("ankle", "knee"), centerline("heel", "toe", .053))
    # Both frames must show the same landmark in support. Ignore legitimate
    # heel lift and forefoot rotation when measuring grounded slide speed.
    skid = np.full(feet.shape, np.inf)
    for name in ("heel", "toe"):
        point = pair(name)
        down = feet & (point[..., 2] < .025)
        mask = down & np.roll(down, 1, axis=0) & valid[:, None, None]
        skid = np.minimum(skid, np.where(mask, norm(difference(point[..., :2])), np.inf))

    chest = joints[:, :, J["chest"]]
    gap = norm(chest[:, :, None]-chest[:, None])
    indexes = np.arange(chest.shape[1])
    gap[:, indexes, indexes] = np.inf
    alignment = {
        "speed_mps": speed.max(-1),
        "velocity_change_mps": jump.max(-1),
        "elbow_flexion_deg": _flexion(pair("shoulder"), pair("elbow"), pair("wrist")),
        "wrist_flexion_deg": _flexion(pair("elbow"), pair("wrist"), pair("hand")),
        "grounded_slide_mps": skid,
        "palm_landmark_error_m": np.where(hands, palm, np.nan),
        "free_hand_overlap_m": np.where(hands, np.nan, hand_overlap),
        "ball_to_shin_or_shoe_axis_m": lower_leg,
        "nearest_chest_m": gap.min(-1),
        "ball_to_head_center_m": norm(head-ball[:, None]),
        "ankle_width_during_slide_m": np.where(lateral, width, np.nan),
    }

    def summarize(labels):
        result = {name: _summary(array[labels]) for name, array in alignment.items()}
        result.update(actor_ticks=int(labels.sum()),
                      stationary_pose_ticks=int((labels & (moving < .002)).sum()),
                      lateral_ticks=int((labels & lateral).sum()),
                      crossed_ticks=int((labels & lateral & (width < 0)).sum()))
        return result

    peaks = {}
    for name, array in (("velocity_change", jump), ("speed", speed)):
        if np.isfinite(array).any():
            t, i, j = np.unravel_index(np.nanargmax(array), array.shape)
            peaks[name] = dict(tick=int(t), actor=int(i), joint=JOINTS[j],
                               mps=float(array[t, i, j]), action=str(categories[t, i]))
    return dict(overall=summarize(np.ones_like(actions, bool)), peaks=peaks,
                by_action={str(k): summarize(categories == k) for k in np.unique(categories)})


def _case(task):
    key, options = task
    kind, name = key.split(":")
    request = {"start": name} if kind == "start" else {"start": "halfcourt", "outcomes": [name]}
    return key, measure(simulate(**request, **options, fps=HZ))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--motion-catalog")
    parser.add_argument("--solve-contacts", action="store_true")
    parser.add_argument("--seconds", type=float, default=6.)
    parser.add_argument("--pace", type=float, default=1.)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    options = dict(seed=args.seed, pace=args.pace, duration=args.seconds,
                   motion_catalog=args.motion_catalog, solve_contacts=args.solve_contacts)
    keys = [f"start:{name}" for name in STARTS] + [f"outcome:{name}" for name in OUTCOMES]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        report = dict(pool.map(_case, [(key, options) for key in keys]))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(dict(hz=HZ, options=options, cases=report),
                                     indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
