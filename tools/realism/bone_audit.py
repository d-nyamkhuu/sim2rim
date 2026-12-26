"""Measure gaps, stretch, twist and bend between anatomical segments from export_bones.py."""

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.realism.rig_data import rotation

PAR = {
    "spine_01": "pelvis",
    "spine_02": "spine_01",
    "spine_03": "spine_02",
    "neck_01": "spine_03",
    "head": "neck_01",
    "clavicle_l": "spine_03",
    "clavicle_r": "spine_03",
    "upperarm_l": "clavicle_l",
    "upperarm_r": "clavicle_r",
    "lowerarm_l": "upperarm_l",
    "lowerarm_r": "upperarm_r",
    "hand_l": "lowerarm_l",
    "hand_r": "lowerarm_r",
    "thigh_l": "pelvis",
    "thigh_r": "pelvis",
    "calf_l": "thigh_l",
    "calf_r": "thigh_r",
    "foot_l": "calf_l",
    "foot_r": "calf_r",
    "ball_l": "foot_l",
    "ball_r": "foot_r",
}
EXTRA = {"upperarm_l@": "spine_03", "upperarm_r@": "spine_03", "neck_01@": "spine_02"}  # skip-a-bone rows
PAR.update(EXTRA)


def measure(parent, child, parent_rest, child_rest):
    """Decompose the child's swing and twist relative to its anatomical parent."""
    predicted = (parent @ np.linalg.inv(parent_rest) @ child_rest)[:3, 3]
    gap = (child[:3, 3] - predicted) * 100
    rp, rc = rotation(parent[:3, :3]), rotation(child[:3, :3])
    delta = child_rest[:3, :3].T @ parent_rest[:3, :3] @ rp.T @ rc
    # Twist about local Y is twice atan2(q_y, q_w). At a 180 degree
    # swing the twist axis is undefined.
    bend = np.degrees(np.arccos(np.clip(delta[1, 1], -1, 1)))
    twist = np.degrees(np.arctan2(delta[0, 2] - delta[2, 0], delta[0, 0] + delta[2, 2])) if bend < 179.999 else np.nan
    return (*rp.T @ gap, np.linalg.norm(gap), np.linalg.norm(child[:3, 1]), twist, bend)


def audit(path):
    rows = {c: [] for c in PAR}
    with np.load(path) as data:
        for pid in data["pids"]:
            idx = {n: i for i, n in enumerate(data[f"p{pid}_names"])}
            rest = data[f"p{pid}_rest"]
            for frame in data["frames"]:
                pose = data[f"p{pid}_f{frame}"]
                for child, parent in PAR.items():
                    p, c = idx[parent], idx[child.rstrip("@")]
                    rows[child].append((pid, frame, *measure(pose[p], pose[c], rest[p], rest[c])))
    return {name: np.array(values) for name, values in rows.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bones", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    rows = audit(args.bones)
    output = args.out or args.bones.with_name(args.bones.stem + "_audit.npy")
    if output.suffix not in (".npy", ".npz") or output.resolve() == args.bones.resolve():
        parser.error("Choose a separate .npy or .npz result")
    if output.suffix == ".npz":
        np.savez_compressed(output, **rows)
    else:
        np.save(output, rows)
    print("joint | gap cm mean / p95 / max | mean gap xyz (cm) | stretch min-max | twist p5..p95 (deg) | bend p95")
    for c, r in rows.items():
        g = r[:, 5]
        twist = r[:, 7][np.isfinite(r[:, 7])]
        low, high = np.percentile(twist, [5, 95]) if len(twist) else (np.nan, np.nan)
        print(
            f"{PAR[c] + ' -> ' + c:24s} {g.mean():7.2f} / {np.percentile(g, 95):6.2f} / {g.max():6.2f}  "
            f"{r[:, 2].mean():+6.2f} {r[:, 3].mean():+6.2f} {r[:, 4].mean():+6.2f}  {r[:, 6].min():6.3f}-{r[:, 6].max():5.3f}  "
            f"{low:+8.1f} .. {high:+6.1f}  {np.percentile(r[:, 8], 95):7.1f}"
        )


if __name__ == "__main__":
    main()
