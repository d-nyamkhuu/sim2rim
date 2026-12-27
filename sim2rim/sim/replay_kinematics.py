"""Measure native replay motion and classify player movement at sampled poses."""

from __future__ import annotations

import numpy as np

from ..engine.physics import GRAVITY
from ..engine.spin import rotation_track
from ..engine.timeline import HZ, J, Replay


def velocity(points: np.ndarray, cuts) -> np.ndarray:
    """Differentiate each continuous section independently at native tick rate."""
    result = np.zeros_like(points)
    for part in np.split(np.arange(len(points)), cuts):
        if len(part) > 1:
            result[part] = np.gradient(points[part], axis=0) * HZ
    return result


def ball_motion(replay: Replay):
    """A visual rigid-body spin model driven by launch and contact velocities."""
    vel = velocity(replay.ball, replay.meta["cuts"])
    for e in replay.events:
        if "velocity" not in e:
            continue
        k = e["tick"]
        vel[k] = e["velocity"]
        vel[k, 2] -= GRAVITY * (k - e.get("contact_tick", k)) / HZ
    return vel, *rotation_track(replay)


def dribble_phases(replay: Replay) -> np.ndarray:
    """Count from a recorded push to its return, including touches between cycles."""
    phases = np.full(len(replay), np.nan)
    start = actor = last = None
    for e in replay.events:
        t, p = e["tick"], e["actor"]
        if e["type"] == "dribble":
            start = last if last is not None and actor == p and t - last <= 16 else t
            actor = p
        elif e["type"] == "receive" and start is not None and p == actor:
            phases[start:t] = np.arange(t - start) / (t - start)
            last, start = t, None
        elif e["type"] in ("gather", "pass", "turnover", "steal", "possession", "catch") and (
            e["type"] != "turnover" or e.get("kind") != "double_dribble"
        ):
            # An illegal second dribble still travels from push to return.
            start = last = None
    return phases


def locomotion(joints: np.ndarray, feet: np.ndarray, vel: np.ndarray):
    """Infer facing, support and gait from the pose and native pelvis velocity."""
    left = joints[:, :, J["l_hip"], :2] - joints[:, :, J["r_hip"], :2]
    yaw = np.arctan2(-left[:, :, 0], left[:, :, 1])
    speed = np.linalg.norm(vel, axis=2)
    forward = vel[:, :, 0] * np.cos(yaw) + vel[:, :, 1] * np.sin(yaw)
    air = ~feet.any(axis=2)
    loco = np.select(
        [
            air,
            speed < 0.3,
            forward <= -0.45 * speed,
            abs(forward) < 0.45 * speed,
            speed < 1.8,
            speed < 3.3,
            speed < 5.3,
        ],
        ["airborne", "stand", "backpedal", "shuffle", "walk", "jog", "run"],
        "sprint",
    )
    return yaw, air, loco
