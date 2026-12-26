"""Render-level collision check on posed body meshes (an export_bodies.py dump): vertices of one body part inside
another part's surface, for each player against itself, other players and the ball.

A vertex of one part is inside another part when it lies inside the convex hull of that part's vertices (parts are
vertices grouped by dominant bone; trunk sections, head, thigh, calf, upper arm and forearm are close to convex);
depth = distance to the nearest hull face. Adjacent parts (sharing a joint) are not tested against each other.

usage: python mesh_collisions.py <clip_dir> <bodies.npz> [--min-cm 1.0] [--frames-only] [--json out.json]"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import ConvexHull

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.realism.rig_data import validate

GROUPS = {
    "trunk": ("pelvis", "spine_01", "spine_02", "spine_03"),
    "head": ("head", "neck_01"),
    "upperarm": ("upperarm_l", "upperarm_r"),
    "forearm": ("lowerarm_l", "lowerarm_r"),
    "hand": ("hand_l", "hand_r"),
    "fingers": tuple(f"{f}_0{j}_{s}" for f in ("thumb", "index", "middle", "ring", "pinky") for j in (1, 2, 3) for s in "lr"),
    "thigh": ("thigh_l", "thigh_r"),
    "calf": ("calf_l", "calf_r"),
    "foot": ("foot_l", "foot_r", "ball_l", "ball_r"),
}
TARGETS = (
    "pelvis",
    "spine_01",
    "spine_02",
    "spine_03",
    "head",
    "thigh_l",
    "thigh_r",
    "calf_l",
    "calf_r",
    "upperarm_l",
    "upperarm_r",
    "lowerarm_l",
    "lowerarm_r",
)
# bones touching at a joint (or the skin around it) never count as colliding
ADJ = {
    "pelvis": ("spine_01", "spine_02", "thigh_l", "thigh_r"),
    "spine_01": ("pelvis", "spine_02", "spine_03", "thigh_l", "thigh_r"),
    "spine_02": ("pelvis", "spine_01", "spine_03", "clavicle_l", "clavicle_r", "upperarm_l", "upperarm_r"),
    "spine_03": ("spine_01", "spine_02", "neck_01", "clavicle_l", "clavicle_r", "upperarm_l", "upperarm_r", "head"),
    "head": ("neck_01", "spine_03"),
    "thigh_l": ("pelvis", "spine_01", "calf_l", "thigh_r"),
    "thigh_r": ("pelvis", "spine_01", "calf_r", "thigh_l"),
    "calf_l": ("thigh_l", "foot_l"),
    "calf_r": ("thigh_r", "foot_r"),
    "upperarm_l": ("clavicle_l", "spine_02", "spine_03", "lowerarm_l"),
    "upperarm_r": ("clavicle_r", "spine_02", "spine_03", "lowerarm_r"),
    "lowerarm_l": ("upperarm_l", "hand_l"),
    "lowerarm_r": ("upperarm_r", "hand_r"),
}


def group_of(bone):
    for g, names in GROUPS.items():
        if bone in names:
            return g
    return None


def inside_depth(pts, eq, margin=0.004):
    """Depth (m) of each point inside a convex hull (facet equations [F, 4]); <= 0 outside."""
    return -(pts @ eq[:, :3].T + eq[:, 3]).max(axis=1) - margin


def check(clip, bodies, min_cm=1.0):
    """Return sampled contacts (frame, player, bone, target, other player or -1, depth in metres)."""
    if not np.isfinite(min_cm) or min_cm < 0:
        raise ValueError("Expected a nonnegative contact threshold")
    events = []
    with np.load(bodies) as archive, np.load(Path(clip) / "gt.npz") as gt:
        players, radius = validate(clip, archive)
        centers = gt["ball_pos"]
        regions = {}
        for pid in players:
            dom = archive[f"p{pid}_dom"]
            for i, name in enumerate(archive[f"p{pid}_bones"]):
                mask = np.flatnonzero(dom == i)
                if len(mask) and group_of(name):
                    regions[pid, str(name)] = mask
        for f in archive["frames"].tolist():
            bodies_at_frame = {p: archive[f"p{p}_f{f}"] for p in players}
            surfaces = {}
            for (pid, name), mask in regions.items():
                if name not in TARGETS or len(mask) <= 20:
                    continue
                pts = bodies_at_frame[pid][mask]
                if np.linalg.matrix_rank(pts - pts.mean(axis=0)) < 3:
                    continue
                surfaces[pid, name] = (pts.min(axis=0), pts.max(axis=0), ConvexHull(pts).equations)
            for (pid, name), mask in regions.items():
                pts = bodies_at_frame[pid][mask]
                ball_depth = radius - np.linalg.norm(pts - centers[f], axis=1).min()
                if ball_depth > 0 and ball_depth * 100 >= min_cm:
                    events.append((f, pid, name, "ball", -1, float(ball_depth)))
                lo, hi = pts.min(axis=0), pts.max(axis=0)
                for (q, target), (low, high, equations) in surfaces.items():
                    if q == pid:
                        if name == target or name in ADJ.get(target, ()) or target in ADJ.get(name, ()):
                            continue
                        if group_of(name) == group_of(target) == "trunk":
                            continue
                    if np.any(hi < low) or np.any(lo > high):
                        continue
                    candidates = pts[np.all((pts >= low) & (pts <= high), axis=1)]
                    if len(candidates):
                        depth = max(inside_depth(candidates[i : i + 128], equations).max() for i in range(0, len(candidates), 128))
                        if depth > 0 and depth * 100 >= min_cm:
                            events.append((f, pid, name, target, q, float(depth)))
    return events


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("clip", type=Path)
    parser.add_argument("bodies", type=Path)
    parser.add_argument("--min-cm", type=float, default=1)
    parser.add_argument("--json", type=Path)
    parser.add_argument("--frames-only", action="store_true")
    args = parser.parse_args()
    events = check(args.clip, args.bodies, args.min_cm)
    if args.json:
        with args.json.open("x") as output:
            json.dump(events, output)
    if args.frames_only:
        print(*sorted({row[0] for row in events}))
        return
    worst = {}
    for f, pid, bone, target, q, depth in events:
        key = (pid, group_of(bone), "ball" if target == "ball" else ("self " if q == pid else f"p{q} ") + target)
        previous, frames = worst.setdefault(key, (0, set()))
        frames.add(f)
        worst[key] = (max(previous, depth), frames)
    for (pid, group, target), (depth, frames) in sorted(worst.items(), key=lambda pair: -pair[1][0]):
        print(f"p{pid} {group:8s} in {target:22s} max {depth * 100:5.1f} cm  frames {min(frames)}-{max(frames)} ({len(frames)})")


if __name__ == "__main__":
    main()
