"""Compare canonical joint tracks for copies, trims, mirrors and near variants."""

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree


def describe(pose):
    """Remove pelvis translation, yaw and floor offset while retaining jump height."""
    from sim2rim.core.skeleton import J
    from tools.motion_metrics import _local

    if pose.ndim != 3 or pose.shape[1:] != (len(J), 3) or not len(pose) or not np.isfinite(pose).all():
        raise ValueError("Expected finite [frame, 29, 3] joint positions")
    local = _local(pose[:, None])[:, 0]
    floor = pose[:, [J[f"{side}_{part}"] for side in "lr" for part in ("heel", "toe")], 2].min()
    local[..., 2] = pose[..., 2] - floor
    ids = [J[name] for name in ("pelvis", "neck", "head_top")]
    ids += [J[f"{side}_{part}"] for part in ("shoulder", "elbow", "wrist", "knee", "ankle", "toe") for side in "lr"]
    return local[:, ids]


def overlap(frames, tree, owners, ticks, query_id, tolerance):
    """Count distinct query frames near the most frequent time offset of each match."""
    hits = defaultdict(list)
    limit = tolerance * np.sqrt(frames.shape[1])
    for t, indices in enumerate(tree.query_ball_point(frames.reshape(len(frames), -1), limit)):
        for idx in indices:
            other = int(owners[idx])
            if other != query_id:
                hits[other].append((t, ticks[idx] - t))
    matches = {}
    for other, pairs in hits.items():
        source, delta = np.array(pairs).T
        offsets, counts = np.unique(delta, return_counts=True)
        offset = int(offsets[counts.argmax()])
        fraction = len(np.unique(source[np.abs(delta - offset) <= 2])) / len(frames)
        if fraction >= 0.5:
            matches[other] = (round(fraction, 3), offset)
    return matches


def compare(directory):
    names, tracks = [], []
    for path in sorted(directory.glob("*.npz")):
        with np.load(path) as data:
            tracks.append(describe(data["joints"].astype(float)))
        names.append(path.stem)
    if not tracks:
        raise ValueError(f"No NPZ tracks in {directory}")
    lengths = list(map(len, tracks))
    owners = np.repeat(np.arange(len(names)), lengths)
    ticks = np.concatenate([np.arange(n) for n in lengths])
    tree = cKDTree(np.concatenate(tracks).reshape(len(owners), -1))
    dynamics = [float(np.linalg.norm(np.diff(t, axis=0), axis=-1).mean()) if len(t) > 1 else 0.0 for t in tracks]
    result = dict(names=names, lens=lengths, dyn=dynamics, same={}, near={}, mir={}, mir_near={})
    for i, track in enumerate(tracks):
        # Central landmarks first, then contiguous left/right pairs.
        mirror = track * np.array([1, -1, 1])
        mirror[:, 3::2], mirror[:, 4::2] = mirror[:, 4::2].copy(), mirror[:, 3::2].copy()
        for prefix, sample in (("", track), ("mir", mirror)):
            for name, distance in (("mir" if prefix else "same", 0.015), ("mir_near" if prefix else "near", 0.05)):
                found = overlap(sample, tree, owners, ticks, None if prefix else i, distance)
                if found:
                    result[name][i] = found
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo", type=Path)
    parser.add_argument("directory", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args(argv)
    sys.path.insert(0, str(args.repo.resolve()))
    data = compare(args.directory)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(data))
    print(len(data["names"]), "clips,", sum(data["lens"]), "frames")


if __name__ == "__main__":
    main()
