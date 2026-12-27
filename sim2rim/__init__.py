"""sim2rim — synthetic basketball footage + multi-task training-label generator.

Quick start::

    import sim2rim as hs

    sim = hs.simulate(duration=8, seed=1, outcomes=["make_three", "block"])
    clip = hs.generate_clip(hs.ClipConfig(seed=1, duration=8, outcomes=["make_three"]), "out/clip1")
    hs.verify_clip(clip)

Submodules are imported lazily so the Blender-side renderer can import pure-NumPy
modules (`sim2rim.core.*`, `sim2rim.camera`) without host-only dependencies (PIL).
"""
from __future__ import annotations

__version__ = "0.4.0"

_EXPORTS = {
    "BulkSpec": (".export.bulk", "BulkSpec"),
    "Clip": (".clip", "Clip"),
    "ClipConfig": (".pipeline", "ClipConfig"),
    "LocalBackend": (".backends.local", "LocalBackend"),
    "PHASES": (".pipeline", "PHASES"),
    "TASKS": (".export.bulk", "TASKS"),
    "export_hf_dataset": (".export.hf", "export_hf_dataset"),
    "export_shards": (".export.bulk", "export_shards"),
    "generate_clip": (".pipeline", "generate_clip"),
    "generate_dataset": (".export.dataset", "generate_dataset"),
    "get_backend": (".backends.base", "get_backend"),
    "plan_bulk": (".export.bulk", "plan_bulk"),
    "relabel_clip": (".clip", "relabel_clip"),
    "run_bulk": (".export.bulk", "run_bulk"),
    "simulate": (".bridge", "simulate"),
    "slice_clip": (".clip", "slice_clip"),
    "verify_clip": (".export.verify", "verify_clip"),
}

__all__ = [  # static list (not computed) so linters and IDEs can read it; must match _EXPORTS
    "BulkSpec", "Clip", "ClipConfig", "LocalBackend", "PHASES", "TASKS", "export_hf_dataset", "export_shards", "generate_clip", "generate_dataset", "get_backend", "plan_bulk", "relabel_clip", "run_bulk", "simulate", "slice_clip", "verify_clip",
]


def __getattr__(name: str):
    target = _EXPORTS.get(name)
    if target is None:
        raise AttributeError(name)
    from importlib import import_module
    mod = import_module(target[0], __name__)
    return getattr(mod, target[1])
