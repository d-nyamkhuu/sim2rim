"""Portable world-space replay. One tick covers [tick/120, (tick+1)/120) seconds."""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from fractions import Fraction
from numbers import Integral, Real
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

import numpy as np
from numpy.typing import NDArray

HZ = 120
FORMAT = "rim.replay/1"
JOINTS = (
    "pelvis", "spine", "chest", "neck", "head", "head_top", "nose",
    "l_eye", "r_eye", "l_ear", "r_ear", "l_shoulder", "r_shoulder",
    "l_elbow", "r_elbow", "l_wrist", "r_wrist", "l_hand", "r_hand",
    "l_hip", "r_hip", "l_knee", "r_knee", "l_ankle", "r_ankle",
    "l_heel", "r_heel", "l_toe", "r_toe",
)
J = {name: index for index, name in enumerate(JOINTS)}
_ARRAYS = ("joints", "ball", "owner", "feet", "hands")


def rng(seed: int, stream: str) -> np.random.Generator:
    """Return a stable independent stream, unaffected by Python's hash seed."""
    key = f"{int(seed)}:{stream}".encode()
    entropy = int.from_bytes(hashlib.blake2b(key, digest_size=16).digest(), "little")
    return np.random.Generator(np.random.PCG64(entropy))


def _integer(value: Any) -> bool:
    return isinstance(value, Integral) and not isinstance(value, bool)


def _name(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _json_scalar(value: Any) -> Any:
    if isinstance(value, (np.integer, np.floating, np.bool_)):
        return value.item()
    raise TypeError(f"Unsupported replay metadata type {type(value).__name__}")


def sampling_grid(ticks: int, fps: float) -> tuple[Fraction, int, int]:
    """Return rate, scaled tick step and sample count for the half-open recording."""
    if (not isinstance(fps, Real) or isinstance(fps, bool)
            or not np.isfinite(float(fps)) or fps <= 0):
        raise ValueError("fps must be positive and finite")
    rate = Fraction(str(fps)).limit_denominator(1_000_000)
    if not rate:
        raise ValueError("Frame rate is too small")
    scale, step = rate.numerator, HZ * rate.denominator
    count = (ticks * scale + step - 1) // step
    return rate, step, count


def event_metadata(event):
    """Preserve a legacy input frame under source_frame in sampled output."""
    if "frame" not in event:
        return event
    source = event.copy()
    frame = source.pop("frame")
    if "source_frame" in source and source["source_frame"] != frame:
        raise ValueError("Conflicting frame and source_frame on replay event")
    source["source_frame"] = frame
    return source


@dataclass
class Replay:
    """Committed states in metres. Actor IDs are stable indices in the player axis.

    Owner -1 denotes a free ball. Possession can persist without hand contact.
    Feet mark planted support and hands mark ball contact, ordered left then right.
    Simultaneous events retain their original order. A cut starts a new shot at
    the indicated tick.
    """

    joints: NDArray[np.floating]
    ball: NDArray[np.floating]
    owner: NDArray[np.integer]
    feet: NDArray[np.bool_]
    hands: NDArray[np.bool_]
    events: list[dict[str, Any]]
    actors: list[dict[str, Any]]
    meta: dict[str, Any]

    def __post_init__(self) -> None:
        self.validate()

    def __len__(self) -> int:
        return len(self.joints)

    def validate(self) -> None:
        if not isinstance(self.actors, list) or not self.actors:
            raise ValueError("actors must be a nonempty list")
        for i, actor in enumerate(self.actors):
            if not isinstance(actor, dict) or not _integer(actor.get("id")) or actor["id"] != i:
                raise ValueError(f"Expected actor id {i}")
            height = actor.get("height")
            if not _integer(actor.get("team")) or not _name(actor.get("role")):
                raise ValueError(f"Expected team and role for actor {i}")
            if (not isinstance(height, Real) or isinstance(height, bool)
                    or not np.isfinite(height) or height <= 0):
                raise ValueError(f"Expected positive height for actor {i}")

        if not isinstance(self.joints, np.ndarray) or self.joints.ndim != 4 or not len(self):
            raise ValueError("Expected nonempty joints array with four axes")
        t, p = len(self), len(self.actors)
        for name, shape, kinds in (
            ("joints", (t, p, len(JOINTS), 3), "f"),
            ("ball", (t, 3), "f"),
            ("owner", (t,), "iu"),
            ("feet", (t, p, 2), "b"),
            ("hands", (t, p, 2), "b"),
        ):
            data = getattr(self, name)
            if (not isinstance(data, np.ndarray) or data.shape != shape
                    or data.dtype.kind not in kinds):
                raise ValueError(f"Expected {name} with shape {shape} and dtype kind {kinds}")
            if kinds == "f" and not np.isfinite(data).all():
                raise ValueError(f"Nonfinite value in {name}")
        if (self.owner < -1).any() or (self.owner >= p).any():
            raise ValueError("Unknown ball owner")

        if not isinstance(self.events, list):
            raise ValueError("Expected a list of events")
        previous = -1
        for event in self.events:
            if not isinstance(event, dict) or not _name(event.get("type")):
                raise ValueError("Missing event type")
            tick, actor = event.get("tick"), event.get("actor")
            if not _integer(tick) or not 0 <= tick < t or tick < previous:
                raise ValueError("Events must be ordered by in-range tick")
            if not _integer(actor) or not -1 <= actor < p:
                raise ValueError("Unknown event actor")
            event_metadata(event)
            previous = tick

        if (not isinstance(self.meta, dict) or not _name(self.meta.get("scenario"))
                or not _integer(self.meta.get("seed"))):
            raise ValueError("Expected scenario and integer seed in meta")
        cuts = self.meta.get("cuts", [])
        if (not isinstance(cuts, list) or any(not _integer(c) or not 0 <= c < t for c in cuts)
                or cuts != sorted(set(cuts))):
            raise ValueError("Cuts must be unique, increasing ticks within the replay")

    def sample(self, fps: float) -> dict[str, Any]:
        """Sample at frame starts. Each event retains its tick and first frame
        on or after that tick, clamped to the last frame for trailing events.
        Source frame metadata appears as source_frame. The original stored
        events are unchanged, including in archives predating this convention.

        Times are integer ratios until final conversion. Common frames at 24,
        30 and 60 fps therefore read the same stored states. Categorical signals
        hold to the next tick. Positions interpolate except into a cut or past
        the last recorded pose.
        """
        rate, step, count = sampling_grid(len(self), fps)
        scale = rate.numerator
        frames = np.arange(count, dtype=np.int64)
        tick, remainder = np.divmod(frames * step, scale)
        upper = np.minimum(tick + 1, len(self) - 1)
        blend = (remainder != 0) & ~np.isin(upper, self.meta.get("cuts", []))

        def positions(data: NDArray[np.floating]) -> NDArray[np.floating]:
            result = data[tick]
            if blend.any():
                weight = (remainder[blend] / scale).reshape((-1,) + (1,) * (data.ndim - 1))
                result[blend] = result[blend] * (1 - weight) + data[upper[blend]] * weight
            return result

        return {
            "time": frames * rate.denominator / scale,
            "joints": positions(self.joints),
            "ball": positions(self.ball),
            "owner": self.owner[tick],
            "feet": self.feet[tick],
            "hands": self.hands[tick],
            "events": [
                dict(event_metadata(e), frame=min(count - 1, (int(e["tick"]) * scale + step - 1) // step))
                for e in self.events
            ],
        }

    def save(self, path: str | Path) -> None:
        """Atomically write a NumPy archive with a scalar JSON header."""
        self.validate()
        header = dict(format=FORMAT, hz=HZ, actors=self.actors, events=self.events, meta=self.meta)
        metadata = json.dumps(header, sort_keys=True, allow_nan=False, default=_json_scalar,
                              separators=(",", ":"))
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=path.parent, delete=False) as file:
            temporary = Path(file.name)
            try:
                np.savez_compressed(file, metadata=metadata,
                                    **{key: getattr(self, key) for key in _ARRAYS})
                file.close()
                os.replace(temporary, path)
            finally:
                temporary.unlink(missing_ok=True)

    @classmethod
    def load(cls, path: str | Path) -> Replay:
        """Read a v1 replay without executing pickle payloads."""
        with np.load(path, allow_pickle=False) as archive:
            if not set((*_ARRAYS, "metadata")).issubset(archive.files):
                raise ValueError("Incomplete replay archive")
            header = json.loads(archive["metadata"].item())
            if (not isinstance(header, dict) or header.get("format") != FORMAT
                    or header.get("hz") != HZ):
                raise ValueError("Unsupported replay format or tick rate")
            return cls(**{key: archive[key] for key in _ARRAYS}, events=header.get("events"),
                       actors=header.get("actors"), meta=header.get("meta"))
