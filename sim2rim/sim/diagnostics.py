"""Contact diagnostics shared by the replay inspector and realism scorecard."""

import numpy as np

from ..core.skeleton import J


def hand_pads(joints):
    """Landmarks along each wrist-to-palm segment."""
    wrists, palms = joints[[J["l_wrist"], J["r_wrist"]]], joints[[J["l_hand"], J["r_hand"]]]
    return np.concatenate((wrists, (wrists + palms) * 0.5, palms))


def planted_speed(joints, contact, airborne, cuts, fps):
    """Maximum planted-foot speed per actor in m/s, allowing rotation about heel or toe."""
    speed = np.full(joints.shape[:2], np.nan)
    if len(speed) < 2:
        return speed

    def velocity(side, part):
        xy = joints[:, :, J[f"{side}_{part}"], :2]
        return np.linalg.norm(np.diff(xy, axis=0), axis=-1) * fps

    speeds = [np.minimum(velocity(side, "toe"), velocity(side, "heel")) for side in "lr"]
    grounded = contact & ~airborne[:, :, None]
    valid = grounded[1:] & grounded[:-1] & ~cuts[1:, None, None]
    peak = np.where(valid, np.stack(speeds, -1), -np.inf).max(-1)
    speed[1:] = np.where(np.isfinite(peak), peak, np.nan)
    return speed


def contact_issues(frames, radius, fps):
    """Locate extrema. Hand distances are landmark estimates, not mesh measurements."""
    worst = {}
    for tick, frame in enumerate(frames):
        p = frame["ball_holder"]
        if p < 0 or frame["ball_state"] != "held":
            continue
        pads = hand_pads(frame["joints"][p])
        gap = float(np.linalg.norm(pads - frame["ball_pos"], axis=1).min()) - radius
        kind = "hand_gap" if gap > 0 else "hand_overlap"
        if abs(gap) > worst.get(kind, (0,))[0]:
            worst[kind] = (abs(gap), tick, p)
    joints, feet, airborne, cuts = (
        np.stack([f[key] for f in frames]) for key in ("joints", "foot_contact", "airborne", "cut")
    )
    speeds = planted_speed(joints.astype(float), feet, airborne, cuts, fps)
    if np.isfinite(speeds).any():
        tick, player = np.unravel_index(np.nanargmax(speeds), speeds.shape)
        worst["foot_slide"] = (speeds[tick, player], int(tick), int(player))
    issues = []
    for kind, (value, tick, player) in worst.items():
        if kind == "foot_slide":
            label = f"Foot slide · {value:.2f} m/s"
        else:
            distance = f"{value * 100:.1f} cm" if value >= 0.001 else f"{value * 1000:.3g} mm"
            label = f"{kind.replace('_', ' ').capitalize()} · {distance}"
        issues.append({"type": kind, "label": label, "tick": tick, "player": player, "t": tick / fps})
    return sorted(issues, key=lambda issue: issue["tick"])
