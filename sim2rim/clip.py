"""Clip workspace handle: atomic staging, multiview discovery, slicing, relabeling, and verification."""
from __future__ import annotations

import json
import math
import os
import shutil
import tempfile
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .core.paths import clip_root_dir, relocate_paths
from .sim.events import after_last_sample
from .sim.interactions import InteractionState
from .world import CAMERA_FIELDS, WORLD_FILE, WorldTimeline

_CLIP_OUTPUTS = {
    "scene.json", "gt.npz", WORLD_FILE, "assets", "labels", "frames", "frames_id", "render_labels.json",
    "scene.blend", "scene.blend1", "video.mp4", "overlay.mp4", "blender.log", "blender_rgb.log",
    "blender_cpu.log", "blender_build.log", "_overlay", "_meter.png",
    "_PREPARED.json", "_CPU_READY.json", "_RENDERED.json", "_DONE.json",
}
_CLIP_OUTPUT_PREFIXES = ("_meter_", "render_labels.json.")  # per-process temp files (`_meter_<pid>.png`, `*.<pid>.tmp`)
_PER_FRAME_SCENE_KEYS = (
    "action_labels", "loco_labels", "ball_state", "camera_kind_per_frame",
    "score", "display", "buzzer_remaining",
)


def view_dirs(clip_dir: str | os.PathLike) -> list[str]:
    """Return all view directories for a clip (or `[clip_dir]` for single-view clips)."""
    manifest = Path(clip_dir) / "multiview.json"
    if manifest.is_file():
        return [str(Path(clip_dir) / item["path"]) for item in json.loads(manifest.read_text())["views"]]
    return [str(clip_dir)]


@contextmanager
def _publication_lock(parent: Path):
    if os.name == "nt":
        import msvcrt
        with open(parent / ".sim2rim-publish.lock", "a+b") as lock:
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_LOCK, 1)
            yield
    else:
        import fcntl
        fd = os.open(parent, os.O_RDONLY)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            yield
        finally:
            os.close(fd)


@contextmanager
def staged_clip(out_dir: str | os.PathLike, *, reuse=False, discard=()):
    """Build in isolation, retaining the clip basename used by MOT, COCO and symlinks."""
    dest = Path(out_dir).resolve()
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".sim2rim-", dir=dest.parent) as work:
        stage = Path(work) / "new" / dest.name
        stage.mkdir(parents=True)
        if reuse:
            # Start a downstream phase from the preceding snapshot. The worker
            # can rewrite any file in place without changing the published clip.
            generated = _CLIP_OUTPUTS | {"multiview.json", "views"}
            views = {Path(v) for v in view_dirs(dest)}

            def ignore(directory, names):
                folder = Path(directory)
                excluded = set(names) - generated if folder == dest else set()
                if folder == dest or folder in views:
                    excluded.update(set(names).intersection(discard))
                return excluded

            shutil.copytree(dest, stage, symlinks=True, dirs_exist_ok=True, ignore=ignore)
        yield str(stage)
        for path in (Path(view) / rel for view in view_dirs(stage) for rel in ("scene.json", "labels/clip.json")):
            if path.exists():
                relocate_paths(path, stage, dest)
        with _publication_lock(dest.parent):
            if not dest.exists():
                stage.rename(dest)
                return
            if not dest.is_dir():
                raise NotADirectoryError(dest)
            old_multiview = (dest / "multiview.json").is_file()
            if not old_multiview and not (dest / "scene.json").is_file() and (dest / "assets").exists():
                raise FileExistsError(f"Refusing to replace an unrelated assets directory in {dest}")
            backup, preserved = Path(work) / "previous", []
            dest.rename(backup)
            try:
                for entry in backup.iterdir():
                    if (entry.name not in _CLIP_OUTPUTS and not entry.name.startswith(_CLIP_OUTPUT_PREFIXES)
                            and not (old_multiview and entry.name in ("views", "multiview.json"))):
                        entry.rename(stage / entry.name)
                        preserved.append(entry.name)
                stage.rename(dest)
            except BaseException:
                for name in preserved:
                    (stage / name).rename(backup / name)
                backup.rename(dest)
                raise


def _slice_interactions(scene, archive, first, fps):
    """Start with the same live pass, screen, trap and shot as the unsliced export."""
    if not first or not {"action_labels", "ball_state", "people_meta"} <= scene.keys():
        return
    if "ball_holder" not in archive or "dead" not in archive:
        return
    meta = scene.setdefault("replay_metadata", {})
    state = InteractionState(**meta.pop("interaction_state", {}))
    events = [[] for _ in range(first)]
    events[0].extend(meta.pop("interaction_opening", []))
    for event in scene.get("events", []):
        frame = event["frame"]
        if 0 <= frame < first:
            events[frame].append(event)
        elif frame == first and event.get("observed", True) and event.get("t", first / fps) < first / fps - 1e-9:
            # Its tick precedes the cut but the first visible frame is inside it.
            # Preserve the edge without inventing an event at time zero.
            cue = {key: event[key] for key in ("type", "player", "other")}
            meta.setdefault("interaction_opening", []).append(cue)
    players = [p["pid"] for p in scene["people_meta"]]
    holders, dead = archive["ball_holder"], archive["dead"]
    for i, rows in enumerate(events):
        actions = dict(zip(players, scene["action_labels"][i], strict=True))
        for event in rows:
            state.observe(event, actions)
        state.advance(holders[i], dead[i], scene["ball_state"][i], actions)
    if state != InteractionState():
        meta["interaction_state"] = asdict(state)


def _slice_clock(scene, gt, first, last, fps):
    """Keep frame zero at time zero, even if it falls between simulation ticks."""
    clock = scene.get("clock", {})
    hz = clock.get("tick_hz")
    seconds = first / fps
    if hz:
        source_ticks = clock["ticks"]
        offset = clock.get("tick_offset_s", 0.0)
        begin = math.ceil((seconds - offset) * hz - 1e-9)
        end = min(clock["ticks"], math.ceil(((last + 1) / fps - offset) * hz - 1e-9))
        delta = offset + begin / hz - seconds
        clock.update(ticks=end - begin, tick_offset_s=0.0 if abs(delta) < 1e-12 else delta)

    def trim(row):
        frame = row["frame"]
        on_clock = hz and "tick" in row
        if not on_clock and not first <= frame <= last:
            return None
        result = dict(row, frame=min(frame, last) - first)
        if "t" in row:
            if row["t"] < seconds - 1e-9:
                return None  # Its first visible frame rounded into this window.
            result["t"] = max(0.0, row["t"] - seconds)
        if on_clock:
            if not begin <= row["tick"] < end:
                return None
            result["tick"] = row["tick"] - begin
            if "t" in row:
                result["t"] = result["tick"] / hz + clock["tick_offset_s"]
            if frame > last or after_last_sample(result, clock, (last - first) / fps):
                # The last video frame can end after its sole visual sample.
                result["observed"] = False
            for key, value in row.get("attrs", {}).copy().items():
                if key == "end" and row.get("type") == "hesitation":
                    result["attrs"][key] = min(value, end - 1) - begin
                elif (key.endswith("_tick") or (key == "receive" and row.get("type") == "crossover")) and isinstance(value, (int, float)):
                    if begin <= value < end:
                        result["attrs"][key] = value - begin
                    else:
                        del result["attrs"][key]
        return result

    scene["events"] = [event for row in scene.get("events", []) if (event := trim(row))]
    config = scene.get("clip_config", {})
    selection = scene.pop("selection", None)
    if selection:
        selected = trim(selection)
        # Selection guarantees a visible frame. Retain the original request as provenance.
        if selected and selected.get("observed", True):
            scene["selection"] = selected
        else:
            config["required_event"] = None
    if not hz:
        return

    meta = scene.setdefault("replay_metadata", {})
    origin = meta.setdefault("origin", {"ticks": source_ticks, "frames": scene["n_frames"], "first_tick": 0, "first_frame": 0})
    if selection:
        origin.setdefault("selection", selection)
    origin["first_tick"] += begin
    origin["first_frame"] += first
    # Whole-recording diagnostics and hashes cannot describe a shorter window.
    for key in ("stage_keys", "contacts", "matching", "warmup_ticks", "required_events", "event_attempts", "strategy"):
        if key in meta:
            origin.setdefault(key, meta.pop(key))
    if scene.get("selection", {}).get("required_event"):
        meta["required_events"] = [scene["selection"]["required_event"]]
    if scene.get("score"):
        meta["score"] = list(scene["score"][last])
        for event in scene["events"]:
            if event["type"] == "made" and not event.get("observed", True):
                meta["score"][event["team"]] += event["attrs"]["points"]
    for key in ("directed_requests", "decisions", "clocks"):
        if key not in meta:
            continue
        rows = meta[key]
        meta[key] = [dict(row, tick=row["tick"] - begin) for row in rows if begin <= row["tick"] < end]
        if key == "clocks" and end > begin and (not meta[key] or meta[key][0]["tick"]):
            before = next((row for row in reversed(rows) if row["tick"] < begin), None)
            if before is not None:
                elapsed = 0 if before["paused"] else (begin - before["tick"]) / hz
                meta[key].insert(0, dict(before, tick=0, game=max(0, before["game"] - elapsed),
                                         shot=max(0, before["shot"] - elapsed)))
    if "cuts" in meta:
        meta["cuts"] = [t - begin for t in meta["cuts"] if begin <= t < end]
        if "cut" in gt:
            gt["cut"][0] = 0 in meta["cuts"] and clock["tick_offset_s"] == 0


def _slice_images(src, dst, first, last):
    """Keep complete captured passes in sync with one-based image names and zero-based labels."""
    for folder, pattern in (("frames", "rgb_{:04d}.jpg"), ("frames_id", "id_{:04d}.png")):
        inputs = [src / folder / pattern.format(i + 1) for i in range(first, last + 1)]
        if not all(path.is_file() for path in inputs):
            continue
        (dst / folder).mkdir()
        for i, source in enumerate(inputs, 1):
            shutil.copy2(source, dst / folder / pattern.format(i))
    marker = src / "frames/.post.json"
    if marker.is_file() and (dst / "frames").is_dir():
        post = json.loads(marker.read_text(encoding="utf-8"))
        for key in ("scorebug_fields", "scorebug_rects"):
            if key in post:
                post[key] = {str(int(i)-first): value for i, value in post[key].items() if first <= int(i) <= last}
        (dst / "frames/.post.json").write_text(json.dumps(post), encoding="utf-8")


def slice_clip(src_dir: str | os.PathLike, out_dir: str | os.PathLike,
               first: int, last: int, *, camera_hook=None) -> Path:
    """Publish inclusive frames [first, last] from a prepared single view as a new clip."""
    src, dst = Path(src_dir).resolve(), Path(out_dir)
    root, target = clip_root_dir(src), dst.resolve()
    if dst.is_symlink() or root.is_relative_to(target) or target.is_relative_to(root):
        raise ValueError("Slice destination must be separate from the source clip")
    if target.is_dir() and any(target.iterdir()) and not all((target / file).is_file() for file in ("scene.json", "gt.npz")):
        raise FileExistsError(f"Refusing to replace unrelated files in {dst}")
    scene = json.loads((src / "scene.json").read_text(encoding="utf-8"))
    n_total = int(scene["n_frames"])
    if not (0 <= first <= last < n_total):
        raise ValueError(f"Frame slice [{first}, {last}] out of bounds for {n_total} frames")
    count, fps = last - first + 1, float(scene["fps"])
    if not (math.isfinite(fps) and fps > 0):
        raise ValueError("Expected a positive frame rate")
    with np.load(src / "gt.npz", allow_pickle=False) as npz:
        _slice_interactions(scene, npz, first, fps)
        gt = {}
        for key, array in npz.items():
            if key in ("track_ids", "rig_positions"):
                gt[key] = array
                continue
            if array.ndim and len(array) == n_total:
                gt[key] = array[first:last + 1].copy()
            elif "world_version" in scene:
                raise ValueError(f"Expected {n_total} samples in {key}")
            else:
                gt[key] = array  # Legacy archives can also contain static fields.
    if "timestamps" in gt:
        gt["timestamps"] = np.arange(count) / fps
    if "held_footwork" in gt:
        # A hold already in progress starts at frame zero in this clip.
        gather = gt["held_footwork"][:, 0]
        gather[gather >= 0] = np.maximum(0, gather[gather >= 0] - first)
    gt.pop("rig_positions", None)
    _slice_clock(scene, gt, first, last, fps)
    for key in _PER_FRAME_SCENE_KEYS:
        if isinstance(scene.get(key), list):
            if len(scene[key]) != n_total:
                raise ValueError(f"Expected {n_total} labels in {key}")
            scene[key] = scene[key][first:last + 1]
    for section in ("hoop", "env"):
        if isinstance(scene.get(section), dict) and isinstance(scene[section].get("display_frames"), list):
            scene[section]["display_frames"] = scene[section]["display_frames"][first:last + 1]
    scene.update(n_frames=count, duration=count / fps)
    if camera_hook is not None:
        camera_hook(scene, gt, scene["events"], count, fps)
    if "clip_config" in scene:
        scene["clip_config"].update(cameras=None, camera=scene["camera"], duration=count / fps)
    with staged_clip(dst) as work:
        stage = Path(work)
        np.savez_compressed(stage / "gt.npz", **gt)
        if (root / "assets").is_dir():
            shutil.copytree(root / "assets", stage / "assets")
        if camera_hook is None:
            _slice_images(src, stage, first, last)
        scene_file = stage / "scene.json"
        scene_file.write_text(json.dumps(scene), encoding="utf-8")
        relocate_paths(scene_file, root, target)
        if "world_version" in scene:
            scene = json.loads(scene_file.read_text(encoding="utf-8"))
            track = {k: gt[k] for k in CAMERA_FIELDS if k in gt}
            track["kind"] = scene["camera_kind_per_frame"]
            timeline = WorldTimeline.prepare(scene, gt, {scene["camera"]: track})
            scene["world_input_key"] = timeline.meta["input_key"]
            timeline.save(stage / WORLD_FILE)
            scene_file.write_text(json.dumps(scene), encoding="utf-8")
    return dst


def relabel_clip(clip_dir: str | os.PathLike, *, formats: list[str] | None = None,
                 overlay: bool | None = None, blender_cmd: str | None = None) -> Path:
    """Re-run Blender labels pass, label exports, and overlay using the clip's saved config."""
    from .export.formats import export_all
    from .export.viz import overlay_video
    from .pipeline import ClipConfig, run_blender

    root = clip_root_dir(clip_dir)
    views = view_dirs(root)
    valid = set(ClipConfig.__dataclass_fields__)
    saved = json.loads((Path(views[0]) / "scene.json").read_text()).get("clip_config") or {}
    cfg = ClipConfig(**{k: v for k, v in saved.items() if k in valid})
    if blender_cmd is not None:
        cfg.blender_cmd = blender_cmd
    if formats is not None:
        cfg.formats = list(formats)
    if overlay is not None:
        cfg.overlay = overlay
    if cfg.overlay:
        # A prepared view can be labeled from geometry before it has RGB images.
        for view in views:
            size = json.loads((Path(view) / "scene.json").read_text(encoding="utf-8"))["n_frames"]
            available = sum((Path(view) / f"frames/rgb_{i + 1:04d}.jpg").is_file() for i in range(size))
            if available != size and (overlay or available):
                raise FileNotFoundError(f"Overlay requires all {size} RGB frames in {view}")
    run_blender(cfg, views[0], stage="labels", views=views)
    for view in views:
        export_all(view, formats=cfg.formats, rendered=True, id_pass=cfg.id_pass)
        if cfg.overlay and (Path(view) / "frames/rgb_0001.jpg").is_file():
            overlay_video(view)
    return root


@dataclass(frozen=True)
class Clip:
    """Convenient handle for an on-disk sim2rim clip directory."""
    path: Path

    def __init__(self, path: str | os.PathLike):
        object.__setattr__(self, "path", Path(path))

    scene_path = property(lambda self: self.path / "scene.json")
    world_path = property(lambda self: clip_root_dir(self.path) / WORLD_FILE)
    gt_path = property(lambda self: self.path / "gt.npz")
    video_path = property(lambda self: self.path / "video.mp4")
    overlay_path = property(lambda self: self.path / "overlay.mp4")
    is_multiview = property(lambda self: (self.path / "multiview.json").is_file())
    views = property(lambda self: [Clip(v) for v in view_dirs(self.path)])
    scene = property(lambda self: json.loads(self.scene_path.read_text()))

    def load_world(self) -> WorldTimeline:
        return WorldTimeline.load(self.world_path)

    def load_gt(self) -> dict[str, np.ndarray]:
        with np.load(self.gt_path) as z:
            return {k: z[k] for k in z.files}

    def slice(self, first: int, last: int, out_dir: str | os.PathLike, *, camera_hook=None) -> Clip:
        return Clip(slice_clip(self.path, out_dir, first, last, camera_hook=camera_hook))

    def relabel(self, *, formats: list[str] | None = None, overlay: bool | None = None,
                blender_cmd: str | None = None) -> Clip:
        relabel_clip(self.path, formats=formats, overlay=overlay, blender_cmd=blender_cmd)
        return self

    def verify(self, *, redraw_frame: int | None = None, redraw: bool = True, progress=print):
        from .export.verify import verify_clip
        return verify_clip(self.path, redraw_frame=redraw_frame, redraw=redraw, progress=progress)

    def render_overlay(self, out_name: str = "overlay.mp4") -> Path:
        from .export.viz import overlay_video
        return Path(overlay_video(str(self.path), out_name=out_name))

    def __fspath__(self) -> str:
        return str(self.path)

    def __str__(self) -> str:
        return str(self.path)
