"""Record a procedural possession once and sample it independently of output FPS."""

from __future__ import annotations

import json
import math
from copy import deepcopy
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from .. import bridge
from ..core.court import CourtSpec
from ..core.geom import wrap_angle
from ..engine.timeline import FORMAT, sampling_grid
from ..engine.timeline import HZ as TICK_HZ
from ..engine.timeline import Replay as Timeline

VERSION = 1


def sample_count(duration, fps):
    """Validate the nearest-tick recording length used by v1 archives."""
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
    for key in ("shot_clock", "buzzer_remaining", "game_clock"):
        a, b = frame.get(key), following.get(key)
        if a is not None and b is not None and 0 <= a - b <= 1.01 / TICK_HZ:
            frame[key] = a + alpha * (b - a)
    a, b = frame.get("dribble_phase"), following.get("dribble_phase")
    if a is not None and b is not None and frame["ball_holder"] == following["ball_holder"]:
        frame["dribble_phase"] = (a + alpha * ((b - a) % 1)) % 1


def _json_value(value):
    if isinstance(value, (np.generic, np.ndarray)):
        return value.tolist()
    raise TypeError(f"Cannot encode {type(value).__name__} in a replay")


@dataclass
class Replay:
    """Tick-indexed states, with event coordinates independent of the output FPS."""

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

    def sample(self, fps, *, legacy_timing=False):
        """Use the native tick grid, or reproduce the previous v1 sampling times explicitly."""
        rate, step, n = sampling_grid(len(self.frames), fps)
        scale = rate.numerator
        if legacy_timing:
            n = sample_count(self.duration, fps)

        def output_frame(tick):
            if legacy_timing:
                return min(n - 1, math.ceil(tick * fps / TICK_HZ - 1e-9))
            return min(n - 1, (int(tick) * scale + step - 1) // step)

        frames = []
        previous = -1
        for i in range(n):
            if legacy_timing:
                time = i / fps
                position = min(i * TICK_HZ / fps, len(self.frames) - 1)
                tick = math.floor(position + 1e-9)
                alpha = max(0.0, position - tick)
            else:
                time = i * rate.denominator / scale
                tick, remainder = divmod(i * step, scale)
                alpha = remainder / scale if tick + 1 < len(self.frames) else 0.0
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
            if not legacy_timing:
                event["observed"] = int(event["tick"]) * scale <= (n - 1) * step
            elif "observed" in event:
                event["observed"] = event["t"] <= frames[event["frame"]]["t"] + 1e-9
        result = {
            "frames": frames,
            "events": events,
            "fps": fps,
            "t0": self.t0,
            "court": self.court,
            "clock": self.clock.copy(),
        }
        if self.metadata:
            result["replay_metadata"] = deepcopy(self.metadata)
        result["people"] = deepcopy(self.people)
        if self.game is not None:
            result["game"] = self.game
        if self.selection and (legacy_timing or self.selection["tick"] * scale <= (n - 1) * step):
            result["selection"] = dict(self.selection, frame=output_frame(self.selection["tick"]))
        return result

    def save(self, path):
        """Store dense tracks as native arrays, preserving nullable labels in JSON."""
        arrays = {
            k: np.stack([frame[k] for frame in self.frames])
            for k, v in self.frames[0].items()
            if isinstance(v, np.ndarray)
        }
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
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with Path(path).open("wb") as stream:
            np.savez_compressed(
                stream, metadata=json.dumps(meta, default=_json_value, allow_nan=False), **arrays
            )

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as archive:
            meta = json.loads(str(archive["metadata"]))
            if meta.get("format") == FORMAT:
                timeline = Timeline.load(path)
                return _from_ticks(bridge.sample(timeline, TICK_HZ))
            if meta.pop("version", None) != VERSION or meta["clock"]["tick_hz"] != TICK_HZ:
                raise ValueError("Unsupported replay version or tick rate")
            frames = meta.pop("labels")
            if len(frames) != meta["clock"]["ticks"] or len(frames) != sample_count(
                meta["duration"], TICK_HZ
            ):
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


def _from_ticks(result):
    """Publish the production bridge's native samples with v1 event coordinates."""
    frames = result["frames"]
    metadata = result["replay_metadata"]
    events = [dict(e) for e in result["events"]]
    for event in events:
        event.pop("frame", None)
    selection = result.get("selection")
    if selection:
        selection = {key: value for key, value in selection.items() if key != "frame"}
    return Replay(
        frames,
        events,
        result["court"],
        result["people"],
        metadata["start"],
        len(frames) / TICK_HZ,
        result["t0"],
        result["clock"],
        selection,
        metadata=metadata,
    )


def record(
    duration=10.0,
    seed=0,
    *,
    motion_catalog=None,
    solve_contacts=False,
    autonomous=False,
    cache_dir=None,
    keep_baseline=False,
    **options,
):
    """Record once at native resolution, sharing the renderer's stages and seed selection."""
    sample_count(duration, TICK_HZ)
    result = bridge.simulate(
        duration=duration,
        seed=seed,
        fps=TICK_HZ,
        autonomous=autonomous,
        cache_dir=cache_dir,
        motion_catalog=motion_catalog,
        solve_contacts=solve_contacts,
        keep_baseline=keep_baseline,
        **options,
    )
    play = _from_ticks(result)
    if result.get("baseline") is not None:
        play.baseline = _from_ticks(result["baseline"])
    return play
