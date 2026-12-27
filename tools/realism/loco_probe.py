"""Measure travel and loop closure of animated Bip001 FBX rigs in a fresh Blender process."""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.realism.probe_fbx import frame_range, inspect_directory


def motion(root, side, markers, fps):
    """Compare endpoint poses after removing world translation and horizontal turn."""
    if np.any(np.linalg.norm(side[:, :2], axis=1) < 1e-8):
        raise ValueError("Cannot determine heading from the thigh bones")
    angles = np.unwrap(np.arctan2(side[:, 1], side[:, 0]))
    turn = angles[-1] - angles[0]
    c, s = np.cos(turn), np.sin(turn)
    rotation = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    local = markers - root[:, None]
    error = np.linalg.norm(local[-1] @ rotation - local[0], axis=1)
    length = np.linalg.norm(np.diff(root[:, :2], axis=0), axis=1).sum()
    travel = float(np.linalg.norm(root[-1, :2] - root[0, :2]))
    duration = (len(root) - 1) / fps
    return dict(
        frames=len(root),
        dur=round(duration, 2),
        travel=round(travel, 2),
        speed=round(travel / duration, 2) if duration else 0,
        path=round(float(length), 2),
        turn_deg=round(np.degrees(turn)),
        z_range=round(float(np.ptp(root[:, 2])), 2),
        loop_err_m=round(float(error.mean()), 3),
    )


def analyze(arm):
    import bpy

    if arm is None:
        raise ValueError("Expected a Bip001 armature")
    scene = bpy.context.scene
    first, last = frame_range(arm)
    names = ["Head"] + [f"{side} {part}" for part in ("Hand", "Foot", "Forearm", "Calf") for side in "LR"]
    samples = []
    for frame in range(first, last + 1):
        scene.frame_set(frame)
        samples.append(
            [list(arm.matrix_world @ arm.pose.bones["Bip001 " + name].head) for name in ["Pelvis", "L Thigh", "R Thigh", *names]]
        )
    data = np.array(samples)
    return motion(data[:, 0], data[:, 1] - data[:, 2], data[:, 3:], scene.render.fps / scene.render.fps_base)


if __name__ == "__main__":
    print("LOCO_JSON", json.dumps(inspect_directory(__doc__, analyze)))
