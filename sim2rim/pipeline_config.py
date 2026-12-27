"""Clip settings, production presets and content fingerprints."""
from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field

import numpy as np

PHASES = ("all", "prepare", "cpu-build", "render", "finish")
QUALITY = {
    "preview": dict(width=640, height=360, samples=8, motion_blur=False, max_bounces=3),
    "draft": dict(width=960, height=540, samples=12, motion_blur=True, max_bounces=4),
    "default": dict(width=1280, height=720, samples=20, motion_blur=True, max_bounces=4),
    "high": dict(width=1920, height=1080, samples=48, motion_blur=True, max_bounces=6),
}
ENVIRONMENTS = ["arena", "arena", "arena", "gym", "gym", "practice", "outdoor"]


@dataclass
class ClipConfig:
    seed: int = 0
    duration: float = 8.0
    fps: float = 30.0
    court: str | None = None
    start: str | None = None
    outcomes: list | None = None
    outcome_weights: dict | None = None
    defense: str | None = None
    camera: str | None = None
    environment: str | None = None
    quality: str = "draft"
    width: int | None = None
    height: int | None = None
    samples: int | None = None
    motion_blur: bool | None = None
    render: bool = True
    save_blend: bool = False
    keep_frames: bool = True
    prune_intermediates: bool = False
    overlay: bool = True
    hdri_dir: str | None = None
    blender_cmd: str | None = None
    formats: list = field(default_factory=lambda: ["coco", "yolo", "mot", "tracknet", "events", "ava", "court", "crops", "play_by_play"])
    mpfb: bool = True
    pace: float = 1.0
    scenario_share: float = 0.2
    renderer: str = "cycles"
    required_event: str | None = None
    max_event_attempts: int = 8
    video_only: bool = False
    id_pass: bool = True
    lens_distortion: bool = False
    cameras: list[str] | None = None
    fixed_clock: bool = True
    motion_catalog: str | None = None
    solve_contacts: bool = False
    autonomous: bool = False
    cache_dir: str | None = None
    # Set by bulk plans so per-clip labels can name their dataset split.
    split: str | None = None

    def __post_init__(self):
        if self.motion_catalog is not None:
            self.motion_catalog = os.fspath(self.motion_catalog)
        if self.cache_dir is not None:
            self.cache_dir = os.fspath(self.cache_dir)


# Fields that change *how* a clip is produced or stored but not its content; excluded from the resume fingerprint.
# `max_event_attempts` only bounds the candidate search: a clip that matched its required event is identical either way.
_FINGERPRINT_EXCLUDE = frozenset({"blender_cmd", "save_blend", "keep_frames", "prune_intermediates", "overlay",
                                  "formats", "max_event_attempts", "cache_dir", "split"})


def config_fingerprint(cfg: ClipConfig) -> str:
    """Stable hash of every ClipConfig field that affects a clip's rendered content or labels."""
    import hashlib
    d = {k: v for k, v in asdict(cfg).items() if k not in _FINGERPRINT_EXCLUDE}
    # Every recording uses the same 120 Hz clock, including older configurations.
    d.pop("fixed_clock")
    catalog = d.pop("motion_catalog")
    if catalog is not None:
        from .sim.matching import catalog_digest
        d["motion_catalog_sha256"] = catalog_digest(catalog)
    if not d["solve_contacts"]:
        d.pop("solve_contacts")
    d["engine"] = "rim"
    return hashlib.sha256(json.dumps(d, sort_keys=True, default=_json_default).encode()).hexdigest()[:16]


def _json_default(o):
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, np.bool_):
        return bool(o)
    raise TypeError(type(o))
