"""Repository / asset / clip path resolution and portable relative-path helpers."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

PKG_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(PKG_DIR)
# Wheels keep the shared HDRIs and spectators inside the package. Source and
# editable installs use the same tree as the MakeHuman setup script.
_BUNDLED = Path(PKG_DIR, "_bundled")
_DEFAULT_ASSETS = _BUNDLED if _BUNDLED.is_dir() else Path(ROOT, "assets")
ASSETS_DIR = os.path.abspath(os.environ.get("SIM2RIM_ASSETS_DIR") or _DEFAULT_ASSETS)

SCENE_FILE = "scene.json"
_ASSETS_PREFIX = "@assets/"
_SCENE_DICT_PATHS = {
    "env": ("board_texture", "scoreboard_texture", "banner_texture", "hdri"),
    "floor": ("texture", "roughness_texture", "logo"),
    "hoop": ("shot_clock_texture",),
    "ball": ("texture",),
}
_SCENE_LIST_PATHS = {
    "people": ("human_npz", "skin_texture", "eye_texture", "kit_front_texture", "kit_back_texture", "kit_shorts_texture"),
    "teams": ("logo",),
}


def current_assets_dir(override: str | None = None) -> str:
    """Resolve the active shared assets directory (honouring runtime `SIM2RIM_ASSETS_DIR` overrides)."""
    if override is not None:
        return os.path.abspath(override or _DEFAULT_ASSETS)
    return os.path.abspath(os.environ["SIM2RIM_ASSETS_DIR"]) if os.environ.get("SIM2RIM_ASSETS_DIR") else ASSETS_DIR


_LEGACY_CROWD_BYTES = 2_958_826
_LEGACY_CROWD_SHA256 = "7a067b450ea7c129c9f21b21d08e642c05cc117fb47b8ed58d86b23d07fe154e"


def spectator_files(root: str = ROOT, *, assets_dir: str | None = None) -> tuple[Path, ...]:
    """Prefer a custom crowd, upgrading only an exact copy of the old stock library."""
    bundled = _DEFAULT_ASSETS / "crowd"
    assets = current_assets_dir() if assets_dir is None else assets_dir or _DEFAULT_ASSETS
    if root != ROOT:
        assets = Path(root, "assets")
    local = Path(assets) / "crowd"
    files = tuple(sorted(local.glob("c*.npz")))
    if local == bundled or root != ROOT:
        return files
    # Setup copied the original 60 single-level meshes into external roots.
    # Match the concatenated files in lexical order, never rewriting the copy.
    if (len(files) == 60 and all(p.name == f"c1_{i:02}.npz" for i, p in enumerate(files))
            and sum(p.stat().st_size for p in files) == _LEGACY_CROWD_BYTES):
        digest = hashlib.sha256()
        for path in files:
            digest.update(path.read_bytes())
        if digest.hexdigest() == _LEGACY_CROWD_SHA256:
            return tuple(sorted(bundled.glob("c*.npz"))) or files
    return files or tuple(sorted(bundled.glob("c*.npz")))


def clip_root_dir(clip_or_view_dir: str | os.PathLike) -> Path:
    """Return the clip root for either a single-view clip dir or a multiview `views/<cam>` subdir."""
    p = Path(clip_or_view_dir).resolve()
    if p.parent.name == "views" and (p.parent.parent / "multiview.json").is_file():
        return p.parent.parent
    return p


def read_scene(view_dir: str | os.PathLike) -> dict:
    """Load a view's scene description, with its paths still in portable form."""
    return json.loads(Path(view_dir, SCENE_FILE).read_text(encoding="utf-8"))


def resolve_asset_tex(tex: str | os.PathLike | None) -> str:
    """Resolve a stored asset texture path (absolute, `assets/...`, or relative to `ASSETS_DIR`)."""
    if not tex:
        return ""
    s = str(tex)
    if os.path.isabs(s):
        return s
    norm = s.replace("\\", "/")
    if norm.startswith("assets/"):
        cand = os.path.join(ASSETS_DIR, norm[len("assets/"):])
        if os.path.exists(cand):
            return cand
    cand = os.path.join(ASSETS_DIR, s)
    return cand if os.path.exists(cand) else os.path.join(ROOT, s)


def to_portable_path(path: str | os.PathLike | None, clip_dir: str | os.PathLike,
                     assets_dir: str | os.PathLike = ASSETS_DIR) -> str | None:
    """Convert an absolute clip or shared-asset path into a portable relative token."""
    if not path:
        return path
    p = os.path.abspath(str(path))
    cdir = os.path.abspath(str(clip_dir))
    adir = os.path.abspath(str(assets_dir))
    try:
        if os.path.commonpath((p, cdir)) == cdir:
            return os.path.relpath(p, cdir).replace(os.sep, "/")
    except ValueError:
        pass
    try:
        if os.path.commonpath((p, adir)) == adir:
            return _ASSETS_PREFIX + os.path.relpath(p, adir).replace(os.sep, "/")
    except ValueError:
        pass
    return str(path)


def resolve_path(path: str | os.PathLike | None, clip_dir: str | os.PathLike,
                 assets_dir: str | os.PathLike = ASSETS_DIR) -> str | None:
    """Resolve a portable clip-relative or `@assets/` token back to an absolute path."""
    if not path:
        return path
    s = str(path)
    if s.startswith(_ASSETS_PREFIX):
        return os.path.join(str(assets_dir), s[len(_ASSETS_PREFIX):])
    if os.path.isabs(s):
        return s
    return os.path.join(str(clip_dir), s)


def _transform_scene_paths(meta: dict, fn) -> dict:
    out = dict(meta)
    for sec, keys in _SCENE_DICT_PATHS.items():
        if isinstance(out.get(sec), dict):
            sub = dict(out[sec])
            for k in keys:
                if sub.get(k):
                    sub[k] = fn(sub[k])
            out[sec] = sub
    for sec, keys in _SCENE_LIST_PATHS.items():
        if isinstance(out.get(sec), list):
            items = []
            for item in out[sec]:
                if isinstance(item, dict):
                    sub = dict(item)
                    for k in keys:
                        if sub.get(k):
                            sub[k] = fn(sub[k])
                    items.append(sub)
                else:
                    items.append(item)
            out[sec] = items
    return out


def portabilize_scene(meta: dict, clip_dir: str | os.PathLike,
                      assets_dir: str | os.PathLike | None = None) -> dict:
    """Return a copy of `scene.json` dict with clip-local and `@assets/` paths made machine-portable."""
    root = clip_root_dir(clip_dir)
    adir = current_assets_dir() if assets_dir is None else assets_dir
    return _transform_scene_paths(meta, lambda p: to_portable_path(p, root, adir))


def resolve_scene_paths(meta: dict, clip_dir: str | os.PathLike,
                        assets_dir: str | os.PathLike | None = None) -> dict:
    """Return a copy of `scene.json` dict with portable tokens resolved to absolute paths on this host."""
    root = clip_root_dir(clip_dir)
    adir = current_assets_dir() if assets_dir is None else assets_dir
    return _transform_scene_paths(meta, lambda p: resolve_path(p, root, adir))


def relocate_paths(json_path: str | os.PathLike, source: str | os.PathLike,
                   destination: str | os.PathLike) -> None:
    """Rewrite absolute path prefixes inside a JSON file (preserved for staged/remote clip moves)."""
    src_s = str(source)
    prefixes = (src_s + "/", src_s + os.sep)

    def _replace(value):
        if isinstance(value, dict):
            return {k: _replace(v) for k, v in value.items()}
        if isinstance(value, list):
            return [_replace(v) for v in value]
        if isinstance(value, str) and value.startswith(prefixes):
            return str(Path(destination) / value[len(src_s) + 1:])
        return value

    p = Path(json_path)
    data = _replace(json.loads(p.read_text()))
    p.write_text(json.dumps(data))
