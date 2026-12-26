"""One camera-independent pose and multiple calibrated views of a clip.

Only NumPy and the standard library are required, including inside Blender.
"""
from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from .core.cache import stage_key
from .core.court import get_court
from .core.paths import clip_root_dir
from .core.skeleton import BONES, JOINTS, J

WORLD_VERSION = 1
WORLD_FILE = "world.npz"
CAMERA_FIELDS = ("cam_K", "cam_R", "cam_t", "cam_pos", "cam_R_blender", "cam_f", "cam_sensor", "cam_shot", "dist_coeffs")
_SCENE_FIELDS = ("seed", "start", "fps", "n_frames", "width", "height", "people_meta", "people", "teams", "ball", "hoop",
                 "court_style", "events", "action_labels", "loco_labels", "ball_state", "score", "buzzer_remaining",
                 "clock", "selection", "replay_metadata")


def _bone_frames(points: np.ndarray) -> np.ndarray:
    """Canonical affine frames. Local origin is the head and (0, 1, 0) maps to the tail."""
    head = points[..., [J[a] for a, _ in BONES], :]
    span = points[..., [J[b] for _, b in BONES], :] - head
    y = span / np.maximum(np.linalg.norm(span, axis=-1, keepdims=True), 1e-8)
    # The least-aligned axis fixes roll even for vertical or coincident landmarks.
    ref = np.eye(3, dtype=points.dtype)[np.argmin(np.abs(y), axis=-1)]
    x = np.cross(y, ref)
    x /= np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-8)
    return np.stack([x, span, np.cross(x, y), head], axis=-1)


@dataclass
class WorldTimeline:
    """Dense sampled world, independent of output formats and view-specific masks."""

    meta: dict
    arrays: dict[str, np.ndarray]

    @classmethod
    def prepare(cls, scene: dict, gt: dict, cameras: dict[str, dict]) -> WorldTimeline:
        """Construct from the portable scene, simulation arrays and named camera tracks."""
        meta = {k: scene[k] for k in _SCENE_FIELDS if k in scene}
        court = get_court(scene["court"], scene.get("hoop", {}).get("board_shape", "rect"))
        meta.update(version=WORLD_VERSION, court=court.to_dict(), joints=JOINTS, bones=BONES, pose_source="simulation",
                    cameras={name: track["kind"] for name, track in cameras.items()})
        arrays = {k: v for k, v in gt.items() if k not in CAMERA_FIELDS and k != "rig_positions"}
        arrays["track_ids"] = np.asarray([p["pid"] for p in scene["people_meta"]], np.int32)
        arrays.setdefault("timestamps", np.arange(scene["n_frames"], dtype=float) / scene["fps"])
        # Freeze the sampled world input independently of camera placement, render
        # resolution and the later Blender pass that adds evaluated rig transforms.
        meta["input_key"] = stage_key("sample", {
            "scene": {k: v for k, v in meta.items() if k not in ("cameras", "width", "height")},
            "arrays": {k: hashlib.sha256(v.tobytes()).hexdigest() for k, v in arrays.items()},
        })
        for name, track in cameras.items():
            arrays.update({f"{name}/{key}": track[key] for key in CAMERA_FIELDS if key in track})
        timeline = cls(meta, arrays)
        timeline.set_landmarks(arrays["joints"])
        return timeline

    def set_landmarks(self, points: np.ndarray) -> None:
        """Update anatomical landmarks, canonical bones and hand-to-ball surface distances together."""
        if points.shape != self.arrays["joints"].shape or not np.isfinite(points).all():
            raise ValueError("invalid world landmarks")
        self.arrays["landmarks"] = points
        self.arrays["bone_transforms"] = _bone_frames(points)
        wrist = points[:, :, [J["l_wrist"], J["r_wrist"]]]
        hand = points[:, :, [J["l_hand"], J["r_hand"]]]
        samples = np.stack([wrist, hand, (wrist + hand) / 2], axis=-2)
        distance = np.linalg.norm(samples - self.arrays["ball_pos"][:, None, None, None], axis=-1)
        self.arrays["hand_ball_gap"] = distance.min(axis=-1) - self.meta["court"]["ball_radius"]

    def set_rendered_pose(self, points: np.ndarray, rigs: list[dict], transforms: np.ndarray) -> None:
        """Attach Blender's evaluated world-space 3x4 pose matrices in actor and pose-bone order."""
        if [rig["pid"] for rig in rigs] != self.arrays["track_ids"].tolist():
            raise ValueError("render actors differ from the world track order")
        count = sum(len(rig["bones"]) for rig in rigs)
        if transforms.shape != (self.meta["n_frames"], count, 3, 4) or not np.isfinite(transforms).all():
            raise ValueError("invalid rig transforms")
        self.set_landmarks(points)
        self.meta.update(pose_source="rendered", rigs=rigs)
        self.arrays["rig_transforms"] = transforms

    def view(self, camera: str, *, rendered: bool = False) -> dict:
        """Materialize legacy view arrays. Keep the original pose for repeated rig builds."""
        if camera not in self.meta["cameras"]:
            raise KeyError(camera)
        gt = {k: v for k, v in self.arrays.items()
              if "/" not in k and k not in ("landmarks", "bone_transforms", "hand_ball_gap", "rig_transforms")}
        if rendered:
            gt["joints"] = self.arrays["landmarks"]
        for key in CAMERA_FIELDS:
            if (name := f"{camera}/{key}") in self.arrays:
                gt[key] = self.arrays[name]
        if len(self.meta["cameras"]) > 1:
            gt["rig_positions"] = np.concatenate([self.arrays[f"{cam}/cam_pos"] for cam in self.meta["cameras"]])
        return gt

    def save(self, path: str | Path) -> None:
        """Atomic replacement keeps simultaneous render workers on complete snapshots."""
        path = Path(path)
        with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
            try:
                np.savez_compressed(tmp, metadata=json.dumps(self.meta, default=lambda x: x.tolist()), **self.arrays)
                tmp.close()
                os.replace(tmp.name, path)
            finally:
                Path(tmp.name).unlink(missing_ok=True)

    @classmethod
    def load(cls, path: str | Path) -> WorldTimeline:
        with np.load(path, allow_pickle=False) as archive:
            meta = _metadata(archive)
            return cls(meta, {k: archive[k] for k in archive.files if k != "metadata"})


def _metadata(archive) -> dict:
    meta = json.loads(str(archive["metadata"]))
    if meta.get("version") != WORLD_VERSION:
        raise ValueError(f"unsupported world timeline version {meta.get('version')!r}")
    return meta


def read_world_view(clip_dir, scene: dict, *, rendered=False) -> dict | None:
    """Load one camera without decompressing the rig or canonical bone matrices."""
    path = clip_root_dir(clip_dir) / WORLD_FILE
    if "world_version" not in scene or not path.exists():
        return None
    with np.load(path, allow_pickle=False) as archive:
        meta = _metadata(archive)
        if rendered and meta["pose_source"] != "rendered":
            return None
        camera = scene["camera"]
        if (meta["n_frames"] != scene["n_frames"] or meta["people_meta"] != scene["people_meta"]
                or meta["input_key"] != scene["world_input_key"] or camera not in meta["cameras"]):
            raise ValueError("world timeline does not match the view")
        unused = "joints" if rendered else "landmarks"
        arrays = {k: archive[k] for k in archive.files
                  if k not in ("metadata", unused, "bone_transforms", "rig_transforms", "hand_ball_gap")
                  and ("/" not in k or k.startswith(camera + "/") or k.endswith("/cam_pos"))}
    return WorldTimeline(meta, arrays).view(camera, rendered=rendered)
