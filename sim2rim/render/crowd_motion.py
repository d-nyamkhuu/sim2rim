"""Pose-aware upper-body movement for seated spectators and sideline staff."""
from __future__ import annotations

import numpy as np


def responses(n_frames, fps, events, cuts):
    """Separate anticipation from celebration and never react through a cut."""
    response = np.zeros((2, n_frames))
    for event in events:
        team, kind = event.get("team"), event.get("type")
        if team not in (0, 1) or kind not in ("shot_start", "made", "steal", "block"):
            continue
        start = int(event["frame"])
        if not 0 <= start < n_frames:
            continue
        end = min((c for c in cuts if c > start), default=n_frames)
        seconds = np.arange(end - start) / fps
        duration, magnitude = {"shot_start": (0.85, 0.50), "made": (1.6, 1.0),
                               "steal": (1.0, 0.70), "block": (1.2, 0.82)}[kind]
        pulse = np.sin(np.pi * np.clip(seconds / duration, 0, 1)) ** 2
        response[team, start:end] = np.maximum(response[team, start:end], magnitude * pulse)
    return response


def gestures(vertices, pose, t, reaction, rng, *, desk=False):
    """Return shape-key deltas and their bounded curves. Local +X faces the court."""
    x, y, z = vertices.T
    seated = pose.startswith("sit")
    hip = 0.60 if seated else 0.96
    active = np.clip((z - hip) / 0.27, 0, 1)
    active *= active * (3 - 2 * active)
    phase, cadence = rng.uniform(0, 2 * np.pi), rng.uniform(0.17, 0.44)
    beat = phase + cadence * 2 * np.pi * t
    idle = 0.28 * np.sin(beat) + 0.12 * np.sin(beat * 1.71)
    # A modest pitch about the trunk. Seated hips, knees and feet have
    # exactly zero delta. Keep staff behind the scorer's desk.
    lean = np.column_stack((z - hip, np.zeros_like(z), -x)) * active[:, None]
    pitch = 0.025 if desk else rng.uniform(0.085, 0.14)
    yield "Lean", pitch * lean, np.clip(idle + reaction * 0.85, -1, 1)

    # Swivel about the spine, attenuated at the widest part of the
    # shoulders to respect the clearance between neighbouring seats.
    turn = np.column_stack((-y, x, np.zeros_like(z))) * active[:, None]
    turn *= np.clip((0.27 - abs(y)) / 0.15, 0, 1)[:, None]
    glance = 0.58 * np.cos(beat * 0.72) + rng.uniform(-0.35, 0.35) * reaction
    yield "Turn", turn * 0.24, glance

    if pose.endswith(("_clap", "_wave", "_cheer")):
        delta = np.zeros_like(vertices)
        if pose.endswith("_clap"):
            # The baked pose has palms together, forward of the chest.
            hands = np.clip((x - 0.17) / 0.13, 0, 1) * active
            delta[:, 1] = 0.065 * np.tanh(100 * y) * hands
            rate = rng.uniform(2.1, 3.6)
        else:
            # Only the raised arm(s) extend above the head.
            hands = np.clip((z - z.max() + 0.26) / 0.26, 0, 1)
            delta[:, 0] = 0.085 * hands
            rate = rng.uniform(1.1, 1.8)
        pulse = 0.5 - 0.5 * np.cos(rate * 2 * np.pi * t + phase)
        yield "Hands", delta, pulse * np.minimum(1, 0.32 + reaction + 0.2 * np.sin(beat))
