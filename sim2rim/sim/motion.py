"""Optional 120 Hz pose stages, shared by production views and replay recordings."""

from __future__ import annotations

import os
import zipfile
import zlib
from dataclasses import replace
from pathlib import Path

import numpy as np

from ..core.cache import stage_key
from ..engine.timeline import HZ, Replay


def _stage(replay, cache_dir, name, sources, parameters, transform):
    from .. import bridge

    keys = replay.meta["stage_keys"]
    key = stage_key(name, {"upstream": keys, **parameters}, sources=[__file__, *sources])
    path = Path(cache_dir) / name / f"{key}.npz" if cache_dir else None
    if path and path.is_file():
        try:
            cached = Replay.load(path)
            if cached.meta["stage_keys"].get(name) == key:
                return cached
        except (ValueError, KeyError, EOFError, zipfile.BadZipFile, zlib.error):
            pass

    # The sample owns its joint arrays. Commit only the poses and stage report.
    # The original game, events, ball, ownership and contact masks remain intact.
    dense = bridge.sample(replay, HZ)
    report = transform(dense["frames"], dense["events"], dense["people"], dense["court"])
    joints = np.stack([frame["joints"] for frame in dense["frames"]])
    meta = dict(replay.meta, stage_keys={**keys, name: key})
    meta[name] = report
    processed = replace(replay, joints=joints, meta=meta)
    if path:
        processed.save(path)
    return processed


def postprocess(replay, motion_catalog, solve_contacts, cache_dir):
    """Run only requested pose passes, caching before output-rate sampling."""
    from ..core import court, geom, skeleton
    from . import diagnostics, footwork

    cache = cache_dir or os.environ.get("SIM2RIM_CACHE_DIR")
    sources = [m.__file__ for m in (court, geom, skeleton, diagnostics, footwork)]
    if motion_catalog is not None:
        from . import action_capture, constraints, matching

        digest = matching.catalog_digest(motion_catalog)

        def match(frames, events, people, spec):
            return matching.apply_matching(frames, events, people, motion_catalog, HZ, radius=spec.ball_radius)

        replay = _stage(replay, cache, "matching", [*sources, matching.__file__, constraints.__file__, action_capture.__file__], {"catalog": digest}, match)
    if solve_contacts:
        import scipy

        from . import action_capture, constraints

        replay = _stage(
            replay, cache, "contacts", [*sources, action_capture.__file__, constraints.__file__],
            {"scipy": scipy.__version__}, constraints.solve_contacts,
        )
    return replay
