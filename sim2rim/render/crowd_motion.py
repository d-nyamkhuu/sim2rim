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
        # Fast onset after a made shot, followed by slower settling.
        phase = np.clip(seconds / duration, 0, 1)
        if kind == "made":
            phase = np.interp(phase, [0, 0.18, 0.55, 1], [0, 0.5, 0.65, 1])
        pulse = np.sin(np.pi * phase) ** 2
        response[team, start:end] = np.maximum(response[team, start:end], magnitude * pulse)
    return response


def sight_angles(ball, center, yaw, seated):
    """Direction towards play from a seat, in local coordinates."""
    ray = ball - np.asarray(center)
    x = ray[:, 0] * np.cos(yaw) + ray[:, 1] * np.sin(yaw)
    y = ray[:, 1] * np.cos(yaw) - ray[:, 0] * np.sin(yaw)
    z = ray[:, 2] - (1.22 if seated else 1.67)
    return np.clip(np.arctan2(y, x), -0.64, 0.64), np.clip(np.arctan2(z, np.hypot(x, y)), -0.36, 0.36)


def gestures(vertices, pose, t, reaction, rng, *, desk=False, gaze=None):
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
    pitch = 0.025 if desk else rng.uniform(0.14, 0.23)
    # Some onlookers sit back when the shot falls. Others pitch forward.
    response = -0.76 if pose == "sit_lean" or rng.random() < 0.27 else 0.95
    backstop = -0.16 if seated and pose != "sit_lean" else -1.0
    yield "Lean", pitch * lean, np.clip(idle + response * reaction, backstop, 1)

    # Swivel about the spine, attenuated at the widest part of the
    # shoulders to respect the clearance between neighbouring seats.
    turn = np.column_stack((-y, x, np.zeros_like(z))) * active[:, None]
    turn *= np.clip((0.27 - abs(y)) / 0.15, 0, 1)[:, None]
    glance = 0.58 * np.cos(beat * 0.72) + rng.uniform(-0.35, 0.35) * reaction
    yield "Turn", turn * 0.24, glance

    if gaze is not None:
        yaw, elevation = gaze
        # Feather into the neck. Exclude raised hands and the palms in
        # front of the face on clapping poses.
        head_top = min(z.max(), 1.36 if seated else 1.79) if pose.endswith(("_wave", "_cheer")) else z.max()
        neck = head_top - 0.24
        band = (z > neck) & (z < head_top) & (abs(y) < 0.09)
        pivot = np.median(x[band]) if band.any() else 0
        head = np.clip((z - neck + 0.06) / 0.11, 0, 1) * np.clip((0.155 - abs(y)) / 0.05, 0, 1)
        head *= np.clip((0.185 - abs(x - pivot)) / 0.045, 0, 1) * np.clip((head_top + 0.08 - z) / 0.09, 0, 1)
        head *= active
        nod = np.column_stack((-(z - neck), np.zeros_like(x), x - pivot))
        look = np.column_stack((-y, x - pivot, np.zeros_like(z)))
        yield "Look", 0.48 * look * head[:, None], np.clip(yaw / 0.64, -1, 1)
        yield "Follow", 0.32 * nod * head[:, None], np.clip(elevation / 0.36 + reaction * 0.34, -1, 1)

    if pose.endswith(("_clap", "_wave", "_cheer")):
        delta = np.zeros_like(vertices)
        if pose.endswith("_clap"):
            # The baked pose has palms together, forward of the chest.
            hands = np.clip((x - 0.17) / 0.13, 0, 1) * active
            delta[:, 1] = 0.088 * np.tanh(100 * y) * hands
            # Begin below the chin, lift the clapping hands as a unit.
            lift = np.column_stack((0.07 * hands, np.zeros_like(y), -0.24 * hands))
            yield "Applaud", lift, np.clip(0.77 - reaction, 0, 1)
            rate = rng.uniform(2.1, 3.6)
        else:
            # Bend the raised forearm forward about the elbow at rest.
            # Only the hand above the crown reaches the full excursion.
            hands = np.clip((z - z.max() + 0.29) / 0.29, 0, 1) * active
            fold = np.column_stack((0.23 * hands, np.zeros_like(y), -0.19 * hands))
            yield "Raise", fold, np.clip(1 - reaction, 0, 1)
            delta[:, 0] = 0.105 * hands
            rate = rng.uniform(1.1, 1.8)
        pulse = 0.5 - 0.5 * np.cos(rate * 2 * np.pi * t + phase)
        yield "Hands", delta, pulse * np.minimum(1, 0.32 + reaction + 0.2 * np.sin(beat))
