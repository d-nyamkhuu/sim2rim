"""Explicit render session context replacing import-time globals in `blender_main.py`."""
from __future__ import annotations

from dataclasses import dataclass, field
import json
import os
import time

import numpy as np

from sim2rim.core.court import CourtSpec, get_court
from sim2rim.core.paths import ROOT, clip_root_dir, resolve_scene_paths
from sim2rim.world import read_world_view


# Stages understood by `blender_main.run`; anything else would build the scene, render nothing and exit 0.
STAGES = ("all", "rgb", "id", "labels", "cpu", "rgb_id", "rgb_labels", "build", "build_labels")


def bench_colors(cfg: dict) -> list[tuple]:
    """Assign negative-X and positive-X bench seats once for the entire venue."""
    sign = (cfg.get("replay_metadata") or {}).get("attack_sign", 1)
    order = (1, 0) if sign < 0 else (0, 1)
    jerseys = {}
    for person in cfg["people"]:
        team = person.get("team")
        if team in order:
            jerseys.setdefault(team, tuple(person["jersey_color"]))
    return [jerseys[team] for team in order if team in jerseys]


def validate_stage(stage: str) -> str:
    if stage not in STAGES:
        raise ValueError(f"unknown render stage {stage!r}; expected one of {', '.join(STAGES)}")
    return stage


def smooth_within_shots(x, cuts, k: int = 9) -> np.ndarray:
    """Edge-padded k-tap box filter applied separately to each shot (never averages across a camera cut)."""
    x, out, h = np.asarray(x, float), np.empty(len(x)), k // 2
    bounds = [0, *sorted(c for c in cuts if 0 < c < len(x)), len(x)]
    for a, b in zip(bounds[:-1], bounds[1:]):
        if b > a:
            out[a:b] = np.convolve(np.pad(x[a:b], h, mode="edge"), np.ones(k) / k, mode="valid")
    return out


def _compute_cuts(gt, *, shared_world=False) -> tuple[list[int], list[int], list[int]]:
    game_cuts = sorted(set(np.flatnonzero(gt["cut"])) - {0})
    camera_cuts = sorted(set(np.flatnonzero(np.diff(np.asarray(gt["cam_shot"])) != 0) + 1) | set(game_cuts))
    # A director cut affects only the camera, even for a single camera on the shared timeline.
    return game_cuts, camera_cuts, (game_cuts if shared_world or "rig_positions" in gt else camera_cuts)


@dataclass
class RenderContext:
    """All clip/view state needed by Blender scene builders and render passes."""
    clip_dir: str
    cfg: dict
    gt: object
    court: CourtSpec
    n_frames: int
    rig_positions: np.ndarray
    game_cuts: list[int]
    camera_cuts: list[int]
    cuts: list[int]
    stage: str = "all"
    view_dirs: list[str] = field(default_factory=list)
    frame_start: int | None = None
    frame_end: int | None = None
    load_blend: str | None = None
    glass: set[str] = field(default_factory=set)
    overscan: tuple[int, int] = (0, 0)  # lens-distortion render border (px each side), set per view by blender_main
    root: str = ROOT
    t0: float = field(default_factory=time.time)

    def __post_init__(self) -> None:
        validate_stage(self.stage)

    @classmethod
    def from_dir(cls, clip_dir: str, *, stage: str = "all", view_dirs: list[str] | None = None,
                 frame_start: int | None = None, frame_end: int | None = None,
                 load_blend: str | None = None, root: str = ROOT) -> "RenderContext":
        validate_stage(stage)
        views = [os.path.abspath(v) for v in view_dirs] if view_dirs else [os.path.abspath(clip_dir)]
        clip = views[0]
        with open(os.path.join(clip, "scene.json")) as fh:
            cfg = resolve_scene_paths(json.load(fh), clip)
        gt = read_world_view(clip, cfg) or np.load(os.path.join(clip, "gt.npz"))
        court = get_court(cfg["court"], cfg.get("hoop", {}).get("board_shape", "rect"))
        gc, cc, cuts = _compute_cuts(gt, shared_world="world_version" in cfg)
        return cls(clip, cfg, gt, court, int(cfg["n_frames"]), gt["rig_positions"] if "rig_positions" in gt else gt["cam_pos"],
                   gc, cc, cuts, stage=stage, view_dirs=views, frame_start=frame_start, frame_end=frame_end,
                   load_blend=os.path.abspath(load_blend) if load_blend else None, root=root)

    @classmethod
    def from_argv(cls, argv: list[str]) -> "RenderContext":
        args = argv[argv.index("--") + 1:] if "--" in argv else list(argv)
        opt = lambda flag, default=None: args[args.index(flag) + 1] if flag in args else default
        raw_v = opt("--views")
        views = [os.path.abspath(v) for v in raw_v.split(",") if v.strip()] if raw_v else None
        fs, fe, lb = opt("--frame-start"), opt("--frame-end"), opt("--load-blend")
        return cls.from_dir(os.path.abspath(args[0]), stage=opt("--stage", "all"), view_dirs=views or None,
                            frame_start=int(fs) if fs else None, frame_end=int(fe) if fe else None, load_blend=lb)

    @property
    def clip_root(self) -> str:
        return str(clip_root_dir(self.clip_dir))

    @property
    def quality(self) -> str:
        return self.cfg.get("clip_config", {}).get("quality", "default")

    def log(self, *args) -> None:
        print(f"[sim2rim {time.time() - self.t0:7.1f}s]", *args, flush=True)

    def display_cfgs(self) -> list[tuple[str | None, list]]:
        return [(sec[fn], sec["display_frames"])
                for s, fn in (("env", "scoreboard_texture"), ("hoop", "shot_clock_texture"))
                if (sec := self.cfg.get(s) or {}).get(fn) and sec.get("display_frames")]

    def room_height(self) -> float:
        env = self.cfg["env"]
        if "_Hw" in env:
            return float(env["_Hw"])
        return float(max(env.get("ceiling", 22 if env["type"] == "arena" else 10), float(self.rig_positions[:, 2].max()) + 3))

    def switch_view(self, view_dir: str) -> None:
        self.close()
        self.clip_dir = os.path.abspath(view_dir)
        with open(os.path.join(self.clip_dir, "scene.json")) as fh:
            self.cfg = resolve_scene_paths(json.load(fh), self.clip_dir)
        self.gt = read_world_view(self.clip_dir, self.cfg) or np.load(os.path.join(self.clip_dir, "gt.npz"))
        self.n_frames = int(self.cfg["n_frames"])
        self.game_cuts, self.camera_cuts, self.cuts = _compute_cuts(self.gt, shared_world="world_version" in self.cfg)

    def close(self) -> None:
        if hasattr(self.gt, "close"):
            try:
                self.gt.close()
            except Exception:
                pass
