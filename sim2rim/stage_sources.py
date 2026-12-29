"""Source files whose content decides each cached stage.

Editing a listed file repeats its stage and every later one. `tests/test_stage_sources.py` follows the
imports, so a module that a stage starts to use must be added here.
"""
from __future__ import annotations

from pathlib import Path

SIMULATION = (
    "bridge.py", "options.py", "engine/*.py", "core/court.py", "core/frames.py", "sim/events.py",
    # Selection uses sampled events. Downstream pose stages also consume
    # sampled frames and inherit this key from the native recording.
    "sim/replay_events.py", "sim/replay_frames.py", "sim/replay_actions.py", "sim/replay_kinematics.py",
    "sim/footwork.py", "core/geom.py",
)
WORLD = (
    "bridge.py", "options.py", "core/*.py", "engine/*.py", "sim/*.py", "assets/*.py", "world.py", "broadcast.py",
    "pipeline.py", "pipeline_config.py", "pipeline_people.py", "pipeline_scene.py",
)
CAMERAS = ("camera.py",)
RENDER = ("render/*.py", "export/post.py")
MASTER = ("export/master.py", "core/frames.py")
EXPORT = ("export/formats.py", "export/narration.py")

# Matched by a pattern above, but these only inspect or replay finished recordings.
_INSPECTION = frozenset({"engine/__main__.py", "engine/diagnostics.py", "sim/replay.py", "sim/runner.py"})


def source_files(package, patterns) -> list[Path]:
    package = Path(package)
    return [p for pattern in patterns for p in package.glob(pattern) if p.relative_to(package).as_posix() not in _INSPECTION]
