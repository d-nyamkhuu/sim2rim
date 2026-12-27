"""Report contact runs and displacement in each local joint track's starting frame."""

import argparse
import sys
from pathlib import Path

import numpy as np


def steps(joints, fps):
    from sim2rim.core.skeleton import J

    if not np.isfinite(fps) or fps <= 0:
        raise ValueError("Expected a positive frame rate")
    if joints.ndim != 3 or joints.shape[1:] != (len(J), 3) or not len(joints) or not np.isfinite(joints).all():
        raise ValueError("Expected finite [frame, 29, 3] joint positions")
    hips = joints[:, J["pelvis"], :2]
    left = joints[0, J["l_hip"], :2] - joints[0, J["r_hip"], :2]
    if np.linalg.norm(left) < 1e-8:
        raise ValueError("Cannot infer the initial heading from coincident hips")
    x, y = left / np.linalg.norm(left)
    basis = np.array([[y, x], [-x, y]])
    soles = joints[:, [J[f"{s}_{part}"] for s in "lr" for part in ("heel", "toe")]].reshape(len(joints), 2, 2, 3)
    xy = soles[..., :2].mean(axis=2)
    speed = np.linalg.norm(np.diff(xy, axis=0, prepend=xy[:1]), axis=-1) * fps
    low = soles[..., 2].min(axis=2) < soles[..., 2].min() + 0.035
    contacts = []
    for side, mask in zip("LR", (low & (speed < 0.9)).T):
        edges = np.flatnonzero(np.diff(mask, prepend=False, append=False))
        for first, end in edges.reshape(-1, 2):
            if end - first < 2:
                continue
            center = xy[first:end, "LR".index(side)].mean(axis=0)
            contacts.append((first / fps, (end - 1) / fps, side, (center - hips[0]) @ basis))
    return (hips[-1] - hips[0]) @ basis, sorted(contacts)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo", type=Path)
    parser.add_argument("clips", type=Path, nargs="+")
    args = parser.parse_args(argv)
    sys.path.insert(0, str(args.repo.resolve()))
    for path in args.clips:
        with np.load(path) as data:
            joints, fps = data["joints"].astype(float), float(data["fps"])
        (x, y), contacts = steps(joints, fps)
        print(f"{path.stem}: {len(joints) / fps:.2f}s, pelvis ends at fwd {x:+.2f} m, left {y:+.2f} m")
        for first, last, side, (x, y) in contacts:
            print(f"  {side} foot down {first:.2f}-{last:.2f}s at fwd {x:+.2f} m, left {y:+.2f} m")


if __name__ == "__main__":
    main()
