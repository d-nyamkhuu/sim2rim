"""Shared geometry and registration checks for the Blender QA archives."""

import json
from pathlib import Path

import numpy as np

from sim2rim.core.court import get_court


def rotation(matrix):
    """Closest proper rotation, excluding bone stretch and shear."""
    u, _, vt = np.linalg.svd(matrix)
    u[..., :, -1] *= np.sign(np.linalg.det(u @ vt))[..., None]
    return u @ vt


def joint_tracks(clip):
    """Resolve recorded player IDs to columns, including older archives without track_ids."""
    with np.load(Path(clip) / "gt.npz") as gt:
        joints = gt["joints"].astype(float)
        ids = gt["track_ids"].tolist() if "track_ids" in gt else None
    if ids is None:
        scene = Path(clip) / "scene.json"
        ids = [p["pid"] for p in json.loads(scene.read_text())["people"]] if scene.exists() else list(range(joints.shape[1]))
    if len(ids) != joints.shape[1] or len(set(ids)) != len(ids):
        raise ValueError("Expected one unique ID per joint track")
    return joints, {pid: k for k, pid in enumerate(ids)}


def validate(clip, archive):
    """Validate clip alignment when known. Older exports only carry frame and track IDs."""
    scene = json.loads((Path(clip) / "scene.json").read_text())
    frames = archive["frames"]
    if (
        frames.ndim != 1
        or not len(frames)
        or frames.dtype.kind not in "iu"
        or np.any(frames[1:] <= frames[:-1])
        or frames[0] < 0
        or frames[-1] >= scene["n_frames"]
    ):
        raise ValueError("Expected increasing in-range mesh samples")
    if "world_input_key" in archive and str(archive["world_input_key"]) != scene.get("world_input_key", ""):
        raise ValueError("Body archive belongs to a different world")
    if "n_frames" in archive and int(archive["n_frames"]) != scene["n_frames"]:
        raise ValueError("Body archive belongs to a different clip length")
    court = scene["court"]
    radius = float(court["ball_radius"]) if isinstance(court, dict) else get_court(court).ball_radius
    if "ball_radius" in archive and not np.isclose(float(archive["ball_radius"]), radius):
        raise ValueError("Body archive has a different ball radius")
    people = {p["pid"]: i for i, p in enumerate(scene["people"])}
    pids = sorted(int(k[1:].split("_")[0]) for k in archive.files if k.startswith("p") and k.endswith("_dom"))
    if not pids or not set(pids).issubset(people):
        raise ValueError("Expected a body archive with player IDs from this scene")
    return {p: people[p] for p in pids}, radius
