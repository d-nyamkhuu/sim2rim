"""Sample elbow swivel and palm placement by action, with a log of abrupt elbow turns."""

import argparse
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np


def dot(a, b):
    return (a * b).sum(axis=-1)


def samples(result):
    from sim2rim.core.skeleton import J, unit
    from sim2rim.scorecard import frame_metrics

    frames = result["frames"]
    peaks = {}
    _, arms, palms = frame_metrics(frames, result["fps"], radius=result["court"].ball_radius, peaks=peaks)
    pose = np.stack([f["joints"] for f in frames]).astype(float)
    ball = np.stack([f["ball_pos"] for f in frames])
    actions = np.array([f["action"] for f in frames])
    up = unit(pose[:, :, J["neck"]] - pose[:, :, J["pelvis"]])
    left = pose[:, :, J["l_shoulder"]] - pose[:, :, J["r_shoulder"]]
    left = unit(left - dot(left, up)[..., None] * up)
    forward = np.cross(left, up)
    rows = defaultdict(list)
    flips = []
    for k, side in enumerate("lr"):
        out = left if k == 0 else -left
        shoulder, elbow, wrist, hand = (pose[:, :, J[f"{side}_{part}"]] for part in ("shoulder", "elbow", "wrist", "hand"))
        axis = unit(wrist - shoulder)
        # Measure swivel around the shoulder-wrist axis from projected down.
        down = -up + dot(up, axis)[..., None] * axis
        bend = elbow - shoulder
        bend -= dot(bend, axis)[..., None] * axis
        swivel = np.degrees(np.arccos(np.clip(dot(unit(down), unit(bend)), -1, 1)))
        swivel *= np.where(dot(bend, out) >= 0, 1, -1)
        flex = arms[..., k, 0]
        swivel[(flex < 12) | (np.linalg.norm(down, axis=-1) < 1e-6)] = np.nan
        arm = np.stack((flex, swivel, arms[..., k, 2] > 0.35), axis=-1)
        offset = wrist + 0.45 * (hand - wrist) - ball[:, None]
        azimuth = np.degrees(np.arctan2(dot(offset, out), -dot(offset, forward)))
        palm = np.stack((palms[..., k, 0], azimuth, palms[..., k, 1], np.full_like(flex, k)), axis=-1)
        for action in np.unique(actions):
            mask = actions == action
            rows[f"arm_{action}"].append(arm[mask])
            held = mask & np.isfinite(palm[..., 0])
            if held.any():
                rows[f"palm_{action}"].append(palm[held])
        for t, pid in np.argwhere(peaks["flip_rate"][..., k] > 30):
            flips.append((int(pid), int(t), side, str(actions[t, pid]), round(peaks["flip_rate"][t, pid, k]), round(flex[t, pid])))
    flips.sort(key=lambda row: (row[1], row[0], row[2]))
    return {key: np.concatenate(parts) for key, parts in rows.items()}, flips


def percentiles(values, q):
    valid = values[np.isfinite(values)]
    return "/".join(f"{v:.1f}" for v in np.percentile(valid, q)) if valid.size else "-"


def palm_sectors(azimuth):
    names = ("behind", "outside", "front", "inside")
    sectors = ((azimuth + 45) % 360 // 90).astype(int)
    return " ".join(f"{name} {(sectors == i).mean():.1%}" for i, name in enumerate(names))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("jobs", nargs="+", metavar="event:seed")
    args = parser.parse_args(argv)
    sys.path.insert(0, str(args.repo.resolve()))
    from sim2rim import simulate

    data = defaultdict(list)
    for job in args.jobs:
        event, seed = job.rsplit(":", 1)
        result = simulate(required_event=None if event == "none" else event, duration=7, seed=int(seed), fps=30, max_event_attempts=1)
        arrays, flips = samples(result)
        for key, array in arrays.items():
            data[key].append(array)
        print(job, len(flips), "flips (player, frame, side, action, degrees, flex)", flips[:25])
    archive = {key: np.concatenate(parts) for key, parts in data.items()}
    for key, a in sorted(archive.items()):
        if key.startswith("arm_"):
            print(
                key,
                len(a),
                "flex p50",
                percentiles(a[:, 0], [50]),
                "swivel p50/p95",
                percentiles(a[:, 1], [50, 95]),
                "raised",
                percentiles(a[a[:, 2] > 0, 1], [50, 95]),
            )
        else:
            lat = a[:, 0]
            print(
                key,
                len(a),
                "latitude p10/p50/p90",
                percentiles(lat, [10, 50, 90]),
                f"top {(lat > 35).mean():.1%} bottom {(lat < -35).mean():.1%}",
                palm_sectors(a[:, 1]),
                "gap cm p50",
                percentiles(a[:, 2], [50]),
            )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.output, **archive)


if __name__ == "__main__":
    main()
