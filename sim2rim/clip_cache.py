"""Content keys for the prepared scene, rendered labels and optional training formats."""
from __future__ import annotations

import json
from contextvars import ContextVar
from functools import lru_cache
from pathlib import Path

from .clip import view_dirs
from .core.cache import file_digest, stage_key
from .core.paths import PKG_DIR, clip_root_dir, current_assets_dir, resolve_path, spectator_files
from .world import WORLD_FILE

# Blender may receive an asset root override for just one concurrent job.
render_assets_dir = ContextVar("render_assets_dir", default=None)


@lru_cache(maxsize=2048)
def _digest(path, inode, size, mtime_ns, ctime_ns):
    return file_digest(path)


def _content(path):
    stat = path.stat()
    return _digest(path, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)


def _sources(*patterns):
    pkg = Path(PKG_DIR)
    return {str(p.relative_to(pkg)): _content(p) for pattern in patterns for p in pkg.glob(pattern)}


def _assets(value):
    if isinstance(value, dict):
        for item in value.values():
            yield from _assets(item)
    elif isinstance(value, list):
        for item in value:
            yield from _assets(item)
    elif isinstance(value, str) and value.startswith(("@assets/", "assets/")):
        yield value


def clip_keys(clip_dir, fingerprint, formats, *, shared_assets=None, render=True, env=None, preparing=False):
    """Keys are portable across clip moves. Missing legacy archives use the historical marker."""
    root = clip_root_dir(clip_dir)
    if not (root / WORLD_FILE).is_file():
        return {}
    views = [Path(v) for v in view_dirs(root)]
    scenes = [json.loads((v / "scene.json").read_text()) for v in views]
    for scene in scenes:
        # The postprocessor and exporters read these settings directly. Ignore
        # machine-local paths and output format selections when moving a clip.
        config = scene.get("clip_config", {})
        for key in ("blender_cmd", "cache_dir", "motion_catalog", "formats", "split"):
            config.pop(key, None)
    scene = scenes[0]
    keys = dict(scene.get("replay_metadata", {}).get("stage_keys", {}))
    # Hash the same shared textures and bodies as the Blender subprocess.
    assets = current_assets_dir((env or {}).get("SIM2RIM_ASSETS_DIR", render_assets_dir.get()))
    inputs = {}
    tokens = set(_assets(scenes))
    # A custom HDRI directory may be outside both the clip and asset roots.
    for view in scenes:
        hdri = view.get("env", {}).get("hdri")
        if hdri and Path(hdri).is_absolute():
            tokens.add(hdri)
    for token in tokens:
        path = Path(resolve_path(token, root, assets))
        if preparing and token.startswith("@assets/") and not path.is_file():
            # Fingerprint the host copy until transfer. Later worker checks
            # still require that exact asset to be present on the worker.
            path = Path(resolve_path(token, root, current_assets_dir()))
        external = token.startswith("@assets/") or Path(token).is_absolute()
        if path.is_file():
            inputs[token] = _content(path)
            if external and shared_assets is not None:
                shared_assets[token] = inputs[token]
        elif external and shared_assets and token in shared_assets:
            # A finish or merge host need not have Blender's shared asset library.
            # If an asset *is* present we still check its current content.
            inputs[token] = shared_assets[token]
    import rim
    package = Path(rim.__file__).parent
    simulation = {str(p.relative_to(package)): _content(p) for p in package.rglob("*.py")}
    keys["world"] = stage_key("world", {
        "upstream": keys, "simulation": simulation, "input": scene["world_input_key"], "assets": inputs,
        "code": _sources("core/*.py", "sim/*.py", "bridge.py", "assets/*.py", "pipeline*.py", "world.py", "broadcast.py"),
    })
    keys["cameras"] = stage_key("cameras", {
        "upstream": keys["world"], "views": [_content(v / "gt.npz") for v in views], "code": _sources("camera.py"),
        "scenes": scenes, "rig": json.loads((root / "multiview.json").read_text()) if len(views) > 1 else None,
    })
    keys["prepared"] = stage_key("prepared", {
        "upstream": keys["cameras"], "archive": _content(root / WORLD_FILE),
    })
    render_inputs = {
        "upstream": keys["prepared"], "config": fingerprint,
        "code": _sources("render/*.py", "export/post.py"),
    }
    if render:
        # The arena discovers prototypes at build time, outside scene.json.
        # Hash the effective library, including sparse or legacy overrides,
        # without coupling the keys to a particular worker's filesystem.
        recorded = (shared_assets or {}).get("@assets/crowd")
        # Finish/merge hosts may lack the external library entirely. An
        # available directory, even an empty one, is a new inventory.
        if recorded and assets and not Path(assets, "crowd").is_dir():
            inventory = recorded
        else:
            inventory = {p.name: _content(p) for p in spectator_files(assets_dir=assets)}
        render_inputs["spectators"] = inventory
        if shared_assets is not None:
            shared_assets["@assets/crowd"] = inventory
    keys["render"] = stage_key("render", render_inputs)
    keys["master"] = stage_key("master", {"upstream": keys["render"], "code": _sources("export/master.py")})
    keys["export"] = stage_key("export", {
        "upstream": keys["master"], "formats": sorted(formats), "code": _sources("export/formats.py", "export/narration.py"),
    })
    return keys


def stage_matches(clip_dir, marker, stage, *, offline=False, env=None):
    """Treat missing or damaged inputs as misses. Legacy markers retain their previous behavior."""
    if "stage_keys" not in marker:
        return not (clip_root_dir(clip_dir) / WORLD_FILE).exists()
    try:
        shared = dict(marker.get("shared_assets", {})) if offline else None
        if not marker.get("render", True):
            env = None  # A simulation-only job never uses Blender's asset root.
        render = marker.get("render", True) and stage in ("render", "master", "export")
        current = clip_keys(clip_dir, marker["fingerprint"], marker["formats"], shared_assets=shared, render=render, env=env)
        return current[stage] == marker["stage_keys"][stage]
    except (OSError, KeyError, ValueError, TypeError, IndexError, AttributeError):
        return False


def product_key(clip_dir, product, *, keep_blend=False):
    """Hash actual stage outputs, independently of their locations on a worker.

    Image links are relative and can deliberately dangle after --drop-frames
    or in simulation-only exports. Their targets are checked separately.
    """
    root = Path(clip_dir)
    files = {}
    for view in view_dirs(root):
        folder = Path(view)
        paths = []
        if product == "finished":
            paths.extend(folder / name for name in ("video.mp4", "overlay.mp4", "master.jsonl", "cameras.json"))
            paths.extend((folder / "labels").rglob("*"))
        if product in ("render", "finished"):
            paths.extend((folder / "frames").glob("rgb_*.jpg"))
            paths.append(folder / "frames/.post.json")
        if product == "render":
            paths.extend((folder / "frames_id").glob("id_*.png"))
        if product in ("build", "render"):
            paths.append(folder / "render_labels.json")
        for path in paths:
            if path.is_symlink():
                files[path.relative_to(root).as_posix()] = str(path.readlink())
            elif path.is_file():
                files[path.relative_to(root).as_posix()] = _content(path)
    if product == "build" or keep_blend:
        # A synchronized rig shares a single scene across all its views.
        files["scene.blend"] = _content(clip_root_dir(root) / "scene.blend")
    return stage_key(product, files)


def products_match(clip_dir, marker, product):
    if "product_key" not in marker:
        return "stage_keys" not in marker
    try:
        return marker["product_key"] == product_key(clip_dir, product, keep_blend=marker.get("keep_blend", False))
    except (OSError, KeyError, TypeError, ValueError):
        return False
