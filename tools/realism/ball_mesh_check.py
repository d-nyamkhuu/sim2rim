"""Measure upper arm, forearm, hand and finger penetration into the rendered ball."""

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.realism.rig_data import rotation, validate

PARTS = {"upperarm": ("upperarm",), "forearm": ("lowerarm",), "hand": ("hand",), "fingers": ("thumb", "index", "middle", "ring", "pinky")}


def part_of(name):
    return next((part for part, prefixes in PARTS.items() if name.startswith(prefixes)), None)


def check(clip, bodies, min_cm=0.5, radius=None):
    """Yield (frame, player, side, part, maximum penetration in metres)."""
    with np.load(bodies) as z, np.load(Path(clip) / "gt.npz") as gt:
        players, rendered_radius = validate(clip, z)
        if radius is None:
            radius = rendered_radius
        if not np.isfinite(radius) or radius <= 0 or not np.isfinite(min_cm) or min_cm < 0:
            raise ValueError("Expected a positive ball radius and nonnegative threshold")
        centers = gt["ball_pos"]
        regions = {}
        for pid in players:
            dom, bones = z[f"p{pid}_dom"], z[f"p{pid}_bones"]
            for part in PARTS:
                for side in "lr":
                    indices = [i for i, name in enumerate(bones) if part_of(name) == part and name.endswith("_" + side)]
                    mask = np.flatnonzero(np.isin(dom, indices))
                    if len(mask):
                        regions[pid, side, part] = mask
        for frame in z["frames"]:
            depth = {pid: radius - np.linalg.norm(z[f"p{pid}_f{frame}"] - centers[frame], axis=-1) for pid in players}
            for (pid, side, part), mask in regions.items():
                peak = float(depth[pid][mask].max())
                if peak > 0 and peak * 100 >= min_cm:
                    yield int(frame), pid, side, part, peak


def hand_steps(bodies, pid, side):
    """Change in hand rotation relative to the forearm between successive exported samples."""
    with np.load(bodies) as z:
        names = list(z[f"p{pid}_posebones"])
        hand, forearm = names.index(f"hand_{side}"), names.index(f"lowerarm_{side}")
        frames = z["frames"].tolist()
        matrices = np.stack([z[f"p{pid}_bonemat_f{f}"][[forearm, hand]] for f in frames])
    rotations = rotation(matrices)
    relative = rotations[:, 0].transpose(0, 2, 1) @ rotations[:, 1]
    trace = np.sum(relative[:-1] * relative[1:], axis=(1, 2))
    return frames[1:], np.degrees(np.arccos(np.clip((trace - 1) / 2, -1, 1)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("clip", type=Path)
    parser.add_argument("bodies", type=Path)
    parser.add_argument("--radius", type=float)
    parser.add_argument("--min-cm", type=float, default=0.5)
    args = parser.parse_args()
    worst = {}
    rows = {}
    for f, pid, side, part, depth in check(args.clip, args.bodies, args.min_cm, args.radius):
        label = f"p{pid} {side} {part}"
        worst[label] = max(worst.get(label, 0), depth)
        rows.setdefault(f, []).append(f"{label} {depth * 100:.1f}cm")
    for frame, values in rows.items():
        print(f"frame {frame}: " + ", ".join(values))
    print("worst:", {label: round(depth * 100, 1) for label, depth in sorted(worst.items(), key=lambda pair: -pair[1])})


if __name__ == "__main__":
    main()
