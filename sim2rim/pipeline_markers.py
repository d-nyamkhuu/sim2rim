"""Progress markers, validation and reuse of previously published clip products."""
from __future__ import annotations

import json
import os
import time
from dataclasses import replace
from pathlib import Path

from .clip import staged_clip, view_dirs
from .clip_cache import clip_keys, product_key, products_match, stage_matches
from .core.paths import clip_root_dir
from .pipeline_config import PHASES, ClipConfig, config_fingerprint

PREPARED_MARKER = "_PREPARED.json"
CPU_READY_MARKER = "_CPU_READY.json"
RENDERED_MARKER = "_RENDERED.json"
DONE_MARKER = "_DONE.json"


def _keep_blend(cfg):
    return cfg.render and cfg.save_blend and not cfg.prune_intermediates


def _scene_available(clip_dir, cfg, marker):
    if not cfg or not _keep_blend(cfg):
        return True
    # A worker can discard a saved scene, but cannot invent one at finish.
    # Legacy markers did not record this flag, so check the file itself.
    return marker.get("keep_blend", True) and (clip_root_dir(clip_dir) / "scene.blend").is_file()


def _can_save_blend(views, cfg):
    """Blender takes its save flag from the first prepared view, irrespective of marker type."""
    if not cfg or not _keep_blend(cfg):
        return True
    try:
        return json.loads(Path(views[0], "scene.json").read_text()).get("save_blend") is True
    except (OSError, ValueError, AttributeError, IndexError):
        return False


def _write_marker(clip_dir: str, marker_name: str, payload: dict) -> str:
    target = os.path.join(clip_dir, marker_name)
    tmp = f"{target}.{os.getpid()}.tmp"
    with open(tmp, "w") as f:
        json.dump(payload, f)
    os.replace(tmp, target)
    return target


def _read_marker(clip_dir: str, marker_name: str) -> dict | None:
    marker = os.path.join(clip_dir, marker_name)
    if not os.path.isfile(marker):
        return None
    try:
        meta = json.loads(Path(marker).read_text())
        if not isinstance(meta, dict) or not all(isinstance(meta.get(k, {}), dict) for k in ("stage_keys", "shared_assets")):
            return None
        if not isinstance(meta.get("formats", []), list) or not all(isinstance(f, str) for f in meta.get("formats", [])):
            return None
        return meta
    except (OSError, ValueError):
        return None


def _marker_matches_cfg(meta: dict, cfg: ClipConfig | None) -> bool:
    if cfg is None:
        return True
    return meta.get("fingerprint") == config_fingerprint(cfg)


def _storage(cfg):
    return {key: getattr(cfg, key) for key in ("save_blend", "keep_frames", "overlay", "prune_intermediates")}


def mark_phase_done(clip_dir: str, marker_name: str, cfg: ClipConfig, extra: dict | None = None) -> str:
    """Atomically record phase completion metadata for resumable decoupled bulk runs."""
    payload = dict(seed=cfg.seed, duration=cfg.duration, fps=cfg.fps, render=cfg.render,
                   video_only=cfg.video_only, id_pass=cfg.id_pass, formats=list(cfg.formats),
                   fingerprint=config_fingerprint(cfg), finished_at=round(time.time(), 3))
    shared = {}
    if marker_name in (DONE_MARKER, RENDERED_MARKER):
        root = clip_root_dir(clip_dir)
        for name in (DONE_MARKER, RENDERED_MARKER, PREPARED_MARKER):
            upstream = _read_marker(root, name)
            if upstream and upstream.get("fingerprint") == payload["fingerprint"]:
                shared.update(upstream.get("shared_assets", {}))
                if name == PREPARED_MARKER:
                    # A fresh Blender render discovers its own spectator set.
                    shared.pop("@assets/crowd", None)
                break
    if keys := clip_keys(clip_dir, payload["fingerprint"], cfg.formats, shared_assets=shared, render=cfg.render,
                         preparing=marker_name == PREPARED_MARKER):
        payload["stage_keys"] = keys
        payload["shared_assets"] = shared
        if marker_name == DONE_MARKER:
            payload["storage"] = _storage(cfg)
        if marker_name == DONE_MARKER or (cfg.render and marker_name == RENDERED_MARKER):
            keep_blend = _keep_blend(cfg)
            payload["keep_blend"] = keep_blend
            product = "finished" if marker_name == DONE_MARKER else "render"
            payload["product_key"] = product_key(clip_dir, product, keep_blend=keep_blend)
        elif cfg.render and marker_name == CPU_READY_MARKER:
            payload["product_key"] = product_key(clip_dir, "build")
    if extra:
        payload.update(extra)
    return _write_marker(clip_dir, marker_name, payload)


def mark_clip_done(clip_dir: str, cfg: ClipConfig) -> str:
    """Atomically record completion metadata for resumable bulk runs."""
    return mark_phase_done(clip_dir, DONE_MARKER, cfg)


def is_clip_done(clip_dir: str, cfg: ClipConfig | None = None, *, env: dict | None = None) -> bool:
    """True when `clip_dir` has a valid completion marker and expected output artifacts."""
    meta = _read_marker(clip_dir, DONE_MARKER)
    if meta is None or not _scene_available(clip_dir, cfg, meta):
        return False
    if cfg and "storage" in meta and meta["storage"] != _storage(cfg):
        return False
    if not _marker_matches_cfg(meta, cfg) or not stage_matches(clip_dir, meta, "export", offline=True, env=env):
        return False
    if not products_match(clip_dir, meta, "finished"):
        return False
    if cfg and not cfg.video_only and not set(cfg.formats) <= set(meta.get("formats") or ()):
        return False
    video_only = cfg.video_only if cfg is not None else bool(meta.get("video_only"))
    render = cfg.render if cfg is not None else bool(meta.get("render", True))
    try:
        views = view_dirs(clip_dir)
    except (ValueError, KeyError, TypeError, OSError):
        return False
    if not views:
        return False
    for v in views:
        if video_only:
            if not os.path.isfile(os.path.join(v, "video.mp4")):
                return False
        elif not os.path.isfile(os.path.join(v, "labels", "clip.json")):
            return False
        if render and not video_only and not os.path.isfile(os.path.join(v, "video.mp4")):
            return False
    return True


def is_phase_done(clip_dir: str, phase: str, cfg: ClipConfig | None = None, *, env: dict | None = None) -> bool:
    """True when `clip_dir` has already completed `phase` for `cfg`."""
    if phase not in PHASES:
        raise ValueError(f"Unknown phase {phase!r}; expected one of {', '.join(PHASES)}")
    if phase in ("all", "finish"):
        return is_clip_done(clip_dir, cfg, env=env)
    # A finished clip has already passed the upstream phases even when
    # additional output formats were requested after the raw passes were pruned.
    if is_clip_done(clip_dir, replace(cfg, formats=[]) if cfg else None, env=env):
        return not cfg or not _needs_rgb(clip_dir, cfg)
    try:
        views = view_dirs(clip_dir)
    except (ValueError, KeyError, TypeError, OSError):
        return False
    if not views or not _can_save_blend(views, cfg):
        return False
    if phase == "prepare":
        meta = _read_marker(clip_dir, PREPARED_MARKER)
        if not _prepared_matches(clip_dir, meta, cfg, phase, env=env):
            return False
        return all(os.path.isfile(os.path.join(v, "scene.json")) and os.path.isfile(os.path.join(v, "gt.npz")) for v in views)
    if phase == "cpu-build":
        meta = _read_marker(clip_dir, CPU_READY_MARKER)
        if meta is None or not _marker_matches_cfg(meta, cfg) or not stage_matches(clip_dir, meta, "render", env=env):
            return False
        if not meta.get("render", True):
            return True
        return products_match(clip_dir, meta, "build") and Path(clip_dir, "scene.blend").is_file() and (
            meta.get("video_only") or all(Path(v, "render_labels.json").is_file() for v in views))
    if phase == "render":
        meta = _read_marker(clip_dir, RENDERED_MARKER)
        if meta is None or not _marker_matches_cfg(meta, cfg) or not stage_matches(clip_dir, meta, "render", offline=True, env=env):
            return False
        if not meta.get("render", True):
            return True
        return _scene_available(clip_dir, cfg, meta) and products_match(clip_dir, meta, "render") and _complete_passes(
            views, meta.get("video_only", False), meta.get("id_pass", True))
    return False


def _complete_passes(views, video_only, id_pass):
    """Require every expected frame and ray record before accepting a render."""
    try:
        for view in views:
            folder = Path(view)
            count = json.loads((folder / "scene.json").read_text())["n_frames"]
            if count <= 0:
                return False
            for sub, stem, ext in (("frames", "rgb", "jpg"), ("frames_id", "id", "png")):
                if sub == "frames_id" and (video_only or not id_pass):
                    continue
                images = {p.name for p in (folder / sub).glob(f"{stem}_*.{ext}") if p.is_file() and p.stat().st_size}
                if images != {f"{stem}_{i + 1:04d}.{ext}" for i in range(count)}:
                    return False
            if not video_only:
                rows = json.loads((folder / "render_labels.json").read_text())["frames"]
                if [row.get("frame", i) for i, row in enumerate(rows)] != list(range(count)):
                    return False
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        return False
    return True


def _prepared_matches(clip_dir, marker, cfg, phase, *, env=None):
    if not marker or not _marker_matches_cfg(marker, cfg):
        return False
    offline = phase == "finish"
    if offline and cfg.render and not Path(clip_dir, RENDERED_MARKER).exists():
        # Direct Blender runs add evaluated poses outside the orchestrator.
        return stage_matches(clip_dir, marker, "cameras", offline=True, env=env)
    # A label pass legitimately replaces world.npz with the evaluated pose.
    # Validate against the most recent snapshot of this same camera rig.
    for name in (RENDERED_MARKER, CPU_READY_MARKER):
        latest = _read_marker(clip_dir, name)
        if latest and latest.get("stage_keys", {}).get("cameras") == marker.get("stage_keys", {}).get("cameras"):
            marker = latest
            break
    return stage_matches(clip_dir, marker, "prepared", offline=offline, env=env)


def _require_prepared(clip_dir: str, phase: str, cfg: ClipConfig) -> list[str]:
    views = view_dirs(clip_dir)
    if not views or not all(os.path.isfile(os.path.join(v, "scene.json")) and os.path.isfile(os.path.join(v, "gt.npz")) for v in views):
        raise FileNotFoundError(f"phase={phase!r} requires a prepared clip at {clip_dir} (run --phase prepare first)")
    if phase in ("cpu-build", "render") and not _can_save_blend(views, cfg):
        raise ValueError(f"phase={phase!r} requires matching inputs and settings. Run --phase prepare with --save-blend.")
    for name in (PREPARED_MARKER, CPU_READY_MARKER, RENDERED_MARKER, DONE_MARKER):
        if Path(clip_dir, name).exists():
            marker = _read_marker(clip_dir, name)
            if not _prepared_matches(clip_dir, marker, cfg, phase):
                raise ValueError(f"phase={phase!r} requires matching inputs and settings. Run --phase prepare again.")
            break
    return views


def _needs_rgb(clip_dir, cfg):
    """Adding crops requires the retained RGB pass, even with a valid master."""
    if not cfg.render or cfg.video_only or "crops" not in cfg.formats:
        return False
    marker = _read_marker(clip_dir, DONE_MARKER) or {}
    return "crops" not in marker.get("formats", ()) and any(
        not Path(v, "frames/rgb_0001.jpg").is_file() for v in view_dirs(clip_dir))


def _extend_exports(cfg: ClipConfig, out_dir, *, phase: str) -> bool:
    """A format-only request reuses the finished master and keeps existing formats."""
    old = _read_marker(out_dir, DONE_MARKER)
    if cfg.video_only or not old or not old.get("stage_keys") or not _marker_matches_cfg(old, cfg):
        return False
    if not is_clip_done(out_dir) or set(cfg.formats) == set(old["formats"]):
        return False
    added = sorted(set(cfg.formats) - set(old["formats"]))
    views = view_dirs(out_dir)
    if old.get("storage") != _storage(cfg):
        return False
    if _needs_rgb(out_dir, cfg):
        if phase == "finish":
            raise FileNotFoundError("Crop export needs the RGB frames. Re-render with --phase all.")
        return False
    if phase not in ("all", "finish") or not added:
        return True
    from .export.formats import export_from_master
    combined = replace(cfg, formats=[*old["formats"], *added])
    with staged_clip(out_dir, reuse=True) as stage:
        for folder in view_dirs(stage):
            export_from_master(folder, added, rendered=cfg.render, id_pass=cfg.id_pass)
            mark_clip_done(folder, combined)
        if len(views) > 1:
            mark_clip_done(stage, combined)
    return True
