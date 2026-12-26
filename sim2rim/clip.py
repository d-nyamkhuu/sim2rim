"""Clip workspace handle: atomic staging, multiview discovery, slicing, relabeling, and verification."""
from __future__ import annotations

import json
import os
import shutil
import tempfile
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .core.paths import clip_root_dir, relocate_paths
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
def staged_clip(out_dir: str | os.PathLike):
    """Build in isolation, retaining the clip basename used by MOT, COCO and symlinks."""
    dest = Path(out_dir).resolve()
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".sim2rim-", dir=dest.parent) as work:
        stage = Path(work) / "new" / dest.name
        stage.mkdir(parents=True)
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


def slice_clip(src_dir: str | os.PathLike, out_dir: str | os.PathLike,
               first: int, last: int, *, camera_hook=None) -> Path:
    """Slice a prepared clip's `gt.npz` and `scene.json` to inclusive frame range `[first, last]`."""
    src, dst = Path(src_dir), Path(out_dir)
    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True, exist_ok=True)
    scene = json.loads((src / "scene.json").read_text())
    n_total = int(scene["n_frames"])
    if not (0 <= first <= last < n_total):
        raise ValueError(f"Frame slice [{first}, {last}] out of bounds for {n_total} frames")
    count, fps = last - first + 1, float(scene["fps"])
    with np.load(src / "gt.npz") as npz:
        gt = {k: (v[first:last + 1].copy() if k != "track_ids" and v.ndim and len(v) == n_total else v)
              for k, v in npz.items()}
    if "timestamps" in gt:
        gt["timestamps"] = np.arange(count) / fps
    gt.pop("rig_positions", None)
    events = [dict(e, frame=int(e["frame"] - first), t=float(e["t"] - first / fps))
              for e in scene.get("events", []) if first <= e["frame"] <= last]
    if camera_hook is not None:
        camera_hook(scene, gt, events, count, fps)
    np.savez_compressed(dst / "gt.npz", **gt)
    for key in _PER_FRAME_SCENE_KEYS:
        if key in scene and isinstance(scene[key], list):
            scene[key] = scene[key][first:last + 1]
    for section in ("hoop", "env"):
        if isinstance(scene.get(section), dict) and isinstance(scene[section].get("display_frames"), list):
            scene[section]["display_frames"] = scene[section]["display_frames"][first:last + 1]
    scene.update(n_frames=count, duration=count / fps, events=events)
    if "world_version" in scene:
        # A slice is a new prepared single view, including any camera hook changes.
        scene["clip_config"].update(cameras=None, camera=scene["camera"], duration=count / fps)
        track = {k: gt[k] for k in CAMERA_FIELDS if k in gt}
        track["kind"] = scene["camera_kind_per_frame"]
        timeline = WorldTimeline.prepare(scene, gt, {scene["camera"]: track})
        scene["world_input_key"] = timeline.meta["input_key"]
        timeline.save(dst / WORLD_FILE)
    (dst / "scene.json").write_text(json.dumps(scene))
    src = clip_root_dir(src)
    if (src / "assets").is_dir():
        try:
            shutil.copytree(src / "assets", dst / "assets", copy_function=os.link)
        except OSError:
            shutil.copytree(src / "assets", dst / "assets")
        relocate_paths(dst / "scene.json", src.resolve(), dst.resolve())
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
    run_blender(cfg, views[0], stage="labels", views=views)
    for view in views:
        export_all(view, formats=cfg.formats, rendered=True, id_pass=cfg.id_pass)
        if cfg.overlay:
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
