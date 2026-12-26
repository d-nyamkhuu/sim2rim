"""Compare pitch of rendered pelvis, lumbar and chest regions with simulated trunk lean."""

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from sim2rim.core.skeleton import J
from tools.realism.rig_data import joint_tracks, rotation, validate


def kabsch(rest, posed):
    """Fit a rigid transform from corresponding vertices, excluding translation."""
    return rotation((posed - posed.mean(axis=0)).T @ (rest - rest.mean(axis=0)))


def pitch_of(matrix):
    # Rest bodies face -Y. Pitch is positive when the forward axis tips down.
    x, y, z = -matrix[:, 1]
    return np.degrees(np.arctan2(-z, np.hypot(x, y)))


def measure(clip, path):
    rows = []
    joints, tracks = joint_tracks(clip)
    with np.load(path) as data:
        players, _ = validate(clip, data)
        groups = list(data["groups"])
        for pid in players:
            k = tracks[pid]
            rest, weights = data[f"p{pid}_rest"], data[f"p{pid}_w"]
            masks = [
                weights[:, groups.index(name)] > threshold for name, threshold in (("pelvis", 0.5), ("spine_01", 0.6), ("spine_03", 0.9))
            ]
            for f in data["frames"]:
                points = data[f"p{pid}_f{f}"]
                jt = joints[f, k]
                hip = jt[J["l_hip"]] - jt[J["r_hip"]]
                yaw = np.arctan2(-hip[0], hip[1])
                trunk = jt[J["neck"]] - jt[J["pelvis"]]
                lean = np.degrees(np.arctan2(trunk @ [np.cos(yaw), np.sin(yaw), 0], trunk[2]))
                values = [pitch_of(kabsch(rest[m], points[m])) if m.sum() >= 20 else np.nan for m in masks]
                rows.append((f, pid, lean, *values))
    return np.array(sorted(rows), float)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo", type=Path, help="Project root (retained for compatibility)")
    parser.add_argument("clip", type=Path)
    parser.add_argument("archives", type=Path, nargs="+")
    args = parser.parse_args()
    for path in args.archives:
        print(f"== {path.name}")
        rows = measure(args.clip, path)
        for frame, pid, lean, pelvis, lumbar, chest in rows:
            print(
                f"  f{int(frame):3d} pid {int(pid):2d}  sim trunk lean {lean:+5.1f} | rendered pitch: pelvis {pelvis:+5.1f}  "
                f"lumbar {lumbar:+5.1f}  chest {chest:+5.1f}  (pelvis - chest {pelvis - chest:+5.1f})"
            )
        lean, pelvis, lumbar, chest, diff = [
            v[np.isfinite(v)].mean() if np.any(np.isfinite(v)) else np.nan for v in (*rows[:, 2:].T, rows[:, 3] - rows[:, 5])
        ]
        print(f"  MEAN  sim lean {lean:+.1f} | pelvis {pelvis:+.1f}  lumbar {lumbar:+.1f}  chest {chest:+.1f}  pelvis-chest {diff:+.1f}")


if __name__ == "__main__":
    main()
