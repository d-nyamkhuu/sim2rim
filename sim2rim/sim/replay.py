"""Record a procedural possession once and sample it independently of output FPS."""

from __future__ import annotations

import inspect
import json
import math
import os
import tempfile
import zipfile
from copy import deepcopy
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

import numpy as np

from ..core.cache import stage_key
from ..core.court import CourtSpec
from ..core.geom import wrap_angle
from .runner import _run

TICK_HZ = 120
VERSION = 1
_RUN_SIGNATURE = inspect.signature(_run)


def sample_count(duration, fps):
    if not (math.isfinite(duration) and math.isfinite(fps) and duration > 0 and fps > 0):
        raise ValueError("Duration and FPS must be positive and finite")
    count = round(duration * fps)
    if count < 1:
        raise ValueError("Duration must span at least one sample")
    return count


def _blend(frame, following, alpha):
    """Only interpolate continuous fields. Never anticipate a camera or scene cut."""
    if not alpha or following["cut"]:
        return
    for key in ("pos", "vel", "joints", "ball_pos", "ball_vel"):
        frame[key] += alpha * (following[key] - frame[key])
    frame["yaw"] += alpha * wrap_angle(following["yaw"] - frame["yaw"])
    # Normalized shortest-arc interpolation between adjacent ticks, including q -> -q.
    q = frame["ball_quat"]
    target = following["ball_quat"]
    if q @ target < 0:
        target = -target
    q += alpha * (target - q)
    q /= np.linalg.norm(q)
    for key in ("shot_clock", "buzzer_remaining"):
        a, b = frame[key], following[key]
        if a is not None and b is not None and 0 <= a - b <= 1.01 / TICK_HZ:
            frame[key] = a + alpha * (b - a)
    a, b = frame["dribble_phase"], following["dribble_phase"]
    if a is not None and b is not None and frame["ball_holder"] == following["ball_holder"]:
        frame["dribble_phase"] = (a + alpha * ((b - a) % 1)) % 1


def _json_value(value):
    if isinstance(value, (np.generic, np.ndarray)):
        return value.tolist()
    raise TypeError(f"Cannot encode {type(value).__name__} in a replay")


@dataclass
class Replay:
    """Tick-indexed states, with a live Game only on a freshly recorded replay."""

    frames: list[dict]
    events: list[dict]
    court: CourtSpec
    people: list[dict]
    start: str
    duration: float
    t0: float
    clock: dict
    selection: dict | None = None
    game: object | None = None
    metadata: dict = field(default_factory=dict)
    baseline: Replay | None = field(default=None, repr=False)  # optional in-memory comparison

    def sample(self, fps):
        n = sample_count(self.duration, fps)

        def output_frame(tick):
            return min(n - 1, math.ceil(tick * fps / TICK_HZ - 1e-9))

        frames = []
        previous = -1
        for i in range(n):
            time = i / fps
            position = min(i * TICK_HZ / fps, len(self.frames) - 1)
            tick = math.floor(position + 1e-9)
            alpha = max(0.0, position - tick)
            frame = deepcopy(self.frames[tick])
            if alpha:
                _blend(frame, self.frames[tick + 1], alpha)
            frame["t"] = time
            # A cut fires once on the first available sample at or after its tick.
            # Cuts beyond the final video sample remain only in the recording.
            frame["cut"] = any(self.frames[j]["cut"] for j in range(previous + 1, tick + 1))
            previous = tick
            gather, pivot, steps = frame["held_footwork"]
            frame["held_footwork"] = (output_frame(gather) if gather >= 0 else -1, pivot, steps)
            frames.append(frame)
        events = deepcopy(self.events)
        for event in events:
            event["frame"] = output_frame(event["tick"])
        result = {"frames": frames, "events": events, "fps": fps, "t0": self.t0, "court": self.court, "clock": self.clock.copy()}
        if self.metadata:
            result["replay_metadata"] = deepcopy(self.metadata)
        result["people"] = deepcopy(self.people)
        if self.game is not None:
            result["game"] = self.game
        if self.selection:
            result["selection"] = dict(self.selection, frame=output_frame(self.selection["tick"]))
        return result

    def save(self, path):
        """Store dense tracks as native arrays, preserving nullable labels in JSON."""
        arrays = {k: np.stack([frame[k] for frame in self.frames]) for k, v in self.frames[0].items() if isinstance(v, np.ndarray)}
        labels = [{k: v for k, v in frame.items() if k not in arrays} for frame in self.frames]
        meta = {
            "version": VERSION,
            "clock": self.clock,
            "duration": self.duration,
            "t0": self.t0,
            "court": asdict(self.court),
            "people": self.people,
            "start": self.start,
            "selection": self.selection,
            "events": self.events,
            "labels": labels,
        }
        if self.metadata:
            meta["metadata"] = self.metadata
        with Path(path).open("wb") as stream:
            np.savez_compressed(stream, metadata=json.dumps(meta, default=_json_value, allow_nan=False), **arrays)

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as archive:
            meta = json.loads(str(archive["metadata"]))
            if meta.pop("version") != VERSION or meta["clock"]["tick_hz"] != TICK_HZ:
                raise ValueError("Unsupported replay version or tick rate")
            frames = meta.pop("labels")
            if len(frames) != meta["clock"]["ticks"] or len(frames) != sample_count(meta["duration"], TICK_HZ):
                raise ValueError("Replay length does not match its clock")
            for key in archive.files:
                if key == "metadata":
                    continue
                for frame, value in zip(frames, archive[key], strict=True):
                    frame[key] = value
        for frame in frames:
            frame["score"] = tuple(frame["score"])
            frame["held_footwork"] = tuple(frame["held_footwork"])
        for event in meta["events"]:
            if event.get("xy") is not None:
                event["xy"] = tuple(event["xy"])
        meta["court"] = CourtSpec(**meta["court"])
        return cls(frames=frames, **meta)


def _record_ticks(duration, seed, **options):
    result = _run(duration=duration, seed=seed, fps=TICK_HZ, procedural_only=True, **options)
    game = result["game"]
    frames = result["frames"]
    # Tick zero is the first visible step after warmup. Events belong to the
    # step that emitted them, as do footwork indices and post-step snapshots.
    for tick, frame in enumerate(frames):
        frame["t"] = tick / TICK_HZ
    for event in result["events"]:
        event["tick"] = event.pop("frame")
        event["t"] = event["tick"] / TICK_HZ
    selection = result.get("selection")
    if selection:
        selection["tick"] = selection.pop("frame")
    clock = {
        "tick_hz": TICK_HZ,
        "ticks": len(frames),
        "initial_seed": seed,
        "simulation_seed": selection["simulation_seed"] if selection else seed,
        "attempts": selection["attempts"] if selection else 1,
    }
    people = [
        {
            "pid": p.pid,
            "team": p.team,
            "number": p.number,
            "role": p.role,
            "kind": p.kind,
            "height": p.body.height,
            "build": p.body.build,
            "left_handed": p.left_handed,
        }
        for p in game.people
    ]
    metadata = {"defense_scheme": game.defense_scheme}
    if options["autonomous"]:
        metadata["strategy"] = game.strategy_report()
    return Replay(frames, result["events"], result["court"], people, game.start, duration, result["t0"], clock,
                  selection, game, metadata)


def _simulation_key(duration, seed, options):
    # Normalize omitted defaults so CLI recordings and pipeline jobs can share ticks.
    args = _RUN_SIGNATURE.bind(duration=duration, seed=seed, fps=TICK_HZ, procedural_only=True, **options)
    args.apply_defaults()
    params = dict(args.arguments)
    params.pop("progress", None)
    here = Path(__file__).parent
    sources = [p for p in here.glob("*.py") if p.stem not in ("matching", "constraints", "diagnostics", "scorecard")]
    sources.extend(here.parent / "core" / f"{name}.py" for name in ("ball_surface", "court", "geom", "skeleton"))
    return stage_key("simulation", {"inputs": params, "numpy": np.__version__}, sources=sources)


def _stage(cache, stage, key, compute):
    """Reuse portable v1 recordings. Concurrent writers publish complete files only."""
    if cache:
        path = Path(cache) / stage / f"{key}.npz"
        if path.is_file():
            try:
                play = Replay.load(path)
                if play.metadata["stage_keys"][stage] == key:
                    return play
            except (ValueError, KeyError, EOFError, zipfile.BadZipFile):
                pass  # Recompute damaged entries without touching the original until publication.
    play = compute()
    play.metadata.setdefault("stage_keys", {})[stage] = key
    if cache:
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
            entry = Path(tmp) / path.name
            play.save(entry)
            entry.replace(path)
    return play


def record(duration=10.0, seed=0, *, motion_catalog=None, solve_contacts=False, autonomous=False,
           cache_dir=None, keep_baseline=False, **options):
    """Select a 120 Hz possession, optionally match and solve it before sampling."""
    sample_count(duration, TICK_HZ)
    # Requested events and explicit outcome plans always retain directed play.
    options["autonomous"] = bool(autonomous and not any(options.get(k) for k in ("required_event", "outcomes", "weights")))
    cache = cache_dir or os.environ.get("SIM2RIM_CACHE_DIR")
    if motion_catalog is not None:
        from . import diagnostics, matching

        digest = matching.catalog_digest(motion_catalog)
    key = _simulation_key(duration, seed, options)
    play = _stage(cache, "simulation", key, lambda: _record_ticks(duration, seed, **options))
    baseline = None
    if keep_baseline and (motion_catalog is not None or solve_contacts):
        baseline = replace(play, frames=deepcopy(play.frames), metadata=deepcopy(play.metadata), game=None)
    if motion_catalog is not None:
        key = stage_key("matching", {"simulation": key, "catalog": digest}, sources=[matching.__file__, diagnostics.__file__])

        def match():
            play.metadata["matching"] = matching.apply_matching(
                play.frames, play.events, play.people, motion_catalog, fps=TICK_HZ, radius=play.court.ball_radius)
            return play

        play = _stage(cache, "matching", key, match)
    if solve_contacts:
        import scipy

        from . import constraints, diagnostics

        key = stage_key("contacts", {"input": key, "scipy": scipy.__version__}, sources=[constraints.__file__, diagnostics.__file__])

        def solve():
            play.metadata["contacts"] = constraints.solve_contacts(
                play.frames, play.events, play.people, play.court, fps=TICK_HZ)
            return play

        play = _stage(cache, "contacts", key, solve)
    play.baseline = baseline
    return play
