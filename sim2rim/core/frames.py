"""Single definition of a sampled frame, and the operations derived from it.

A frame is a plain dict holding one video sample of the whole game. Every
stage reads it by key, so a field is described here once: whether it has one
row per person, how it interpolates and where the exported clip stores it.
To add a field, describe it here and set it in sim/replay_frames.py.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .geom import wrap_angle


@dataclass(frozen=True)
class Field:
    """How one frame key is trimmed, interpolated and exported."""

    per_person: bool = False   # the first axis follows the roster order
    blend: str | None = None   # interpolation between ticks: linear, angle, quaternion, clock or phase
    array: str | None = None   # dtype of the gt.npz array with the same name
    label: str | None = None   # name of the per-frame list in scene.json
    since_v1: bool = True      # False if older clips can lack the gt.npz array


# None is stored as -1 in integer arrays.
FIELDS = {
    "t": Field(),
    "joints": Field(per_person=True, blend="linear", array="f4"),
    "pos": Field(per_person=True, blend="linear", array="f4"),
    "vel": Field(per_person=True, blend="linear", array="f4"),
    "yaw": Field(per_person=True, blend="angle", array="f4"),
    "action": Field(per_person=True, label="action_labels"),
    "loco": Field(per_person=True, label="loco_labels"),
    "airborne": Field(per_person=True, array="?"),
    "foot_contact": Field(per_person=True, array="?", since_v1=False),
    "hand_contact": Field(per_person=True, array="?", since_v1=False),
    "pass_target": Field(array="i4", since_v1=False),
    "held_footwork": Field(array="i4", since_v1=False),   # gather frame, pivot foot, steps
    "held_two_foot": Field(),
    "contest_targets": Field(per_person=True, array="i4", since_v1=False),
    "guarding_pid": Field(per_person=True, array="i4", since_v1=False),
    "ball_pos": Field(blend="linear", array="f4"),
    "ball_vel": Field(blend="linear", array="f4"),
    "ball_quat": Field(blend="quaternion", array="f4", since_v1=False),
    "ball_spin": Field(),
    "ball_state": Field(label="ball_state"),
    "dribble_phase": Field(blend="phase"),
    "ball_holder": Field(array="i4"),
    "possession": Field(array="i4"),
    "attack_side": Field(),
    "score": Field(label="score"),
    "buzzer_remaining": Field(blend="clock", label="buzzer_remaining"),
    "shot_clock": Field(blend="clock", array="f8", since_v1=False),
    "game_clock": Field(blend="clock", array="f8", since_v1=False),
    "dead": Field(array="?"),
    "paused": Field(array="?", since_v1=False),
    "cut": Field(array="?"),
}

ARRAY_NAMES = tuple(name for name, field in FIELDS.items() if field.array)
LABEL_NAMES = tuple(field.label for field in FIELDS.values() if field.label)


def check_frame(frame: dict, people: int) -> None:
    """Reject a frame whose keys or per-person lengths differ from the definition."""
    if frame.keys() != FIELDS.keys():
        difference = sorted(frame.keys() ^ FIELDS.keys())
        raise ValueError(f"Frame fields differ from core/frames.py: {', '.join(difference)}")
    for name, field in FIELDS.items():
        if field.per_person and len(frame[name]) != people:
            raise ValueError(f"Expected {people} rows in {name}, got {len(frame[name])}")


def trim_people(frame: dict, count: int) -> None:
    """Keep the first people of the roster, releasing a ball held by anyone removed."""
    for name, field in FIELDS.items():
        if field.per_person:
            frame[name] = frame[name][:count]
    if frame["ball_holder"] >= count:
        frame.update(ball_holder=-1, ball_state="dead", held_footwork=(-1, -1, 0), held_two_foot=False)


def blend_frames(frame: dict, following: dict, alpha: float, tick_hz: float) -> None:
    """Interpolate the continuous fields in place. Never anticipate a camera or scene cut."""
    if not alpha or following["cut"]:
        return
    for name, field in FIELDS.items():
        if field.blend is None:
            continue
        # Older recordings can lack a clock or dribble phase.
        a, b = frame.get(name), following.get(name)
        if field.blend == "linear":
            a += alpha * (b - a)
        elif field.blend == "angle":
            frame[name] += alpha * wrap_angle(b - a)
        elif field.blend == "quaternion":
            # Normalized shortest-arc interpolation between adjacent ticks, including q -> -q.
            target = -b if a @ b < 0 else b
            a += alpha * (target - a)
            a /= np.linalg.norm(a)
        elif a is None or b is None:
            continue
        elif field.blend == "clock":
            # A clock that was reset between the ticks must not slide to its new value.
            if 0 <= a - b <= 1.01 / tick_hz:
                frame[name] = a + alpha * (b - a)
        elif field.blend == "phase" and frame["ball_holder"] == following["ball_holder"]:
            frame[name] = (a + alpha * ((b - a) % 1)) % 1


def frame_arrays(frames: list[dict]) -> dict[str, np.ndarray]:
    """Stack the numeric fields over time, as stored in gt.npz."""
    def stored(value):
        if isinstance(value, list):
            return [stored(v) for v in value]
        return -1 if value is None else value

    return {name: np.array([stored(f[name]) for f in frames], FIELDS[name].array) for name in ARRAY_NAMES}


def frame_labels(frames: list[dict]) -> dict[str, list]:
    """Collect the text and nullable fields over time, as stored in scene.json.

    A label that is None throughout doesn't apply to this clip and is left out."""
    labels = {}
    for name, field in FIELDS.items():
        if field.label:
            values = [list(f[name]) if isinstance(f[name], tuple) else f[name] for f in frames]
            if any(value is not None for value in values):
                labels[field.label] = values
    return labels
