"""Pure Python + NumPy core primitives (safe to import inside Blender without host-only deps)."""
from .geom import (
    G,
    ang,
    kelvin_rgb,
    orthonormal_frame,
    perp2,
    quat_mul,
    rot_axis,
    rot_to_quat,
    rot_z,
    srgb_to_linear,
    unit,
    wrap_angle,
)
from .rng import SeedStreams
from .paths import (
    ASSETS_DIR, PKG_DIR, ROOT, clip_root_dir, current_assets_dir,
    portabilize_scene, relocate_paths, resolve_path, resolve_scene_paths, to_portable_path,
)

__all__ = [
    "ASSETS_DIR",
    "G",
    "PKG_DIR",
    "ROOT",
    "SeedStreams",
    "ang",
    "clip_root_dir",
    "current_assets_dir",
    "kelvin_rgb",
    "orthonormal_frame",
    "perp2",
    "portabilize_scene",
    "quat_mul",
    "relocate_paths",
    "resolve_path",
    "resolve_scene_paths",
    "rot_axis",
    "rot_to_quat",
    "rot_z",
    "srgb_to_linear",
    "to_portable_path",
    "unit",
    "wrap_angle",
]
