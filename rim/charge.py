"""Charge recoil and recovery fitted to the collision and the player's build."""

import numpy as np

from .anatomy import UP, Rig, limb, smooth, unit
from .timeline import HZ, J

DURATION = round(2.65 * HZ)


def recoil(game, tick, defender, driver):
    """Reserve the defender's slide and give the dribbler room to back off."""
    floor = game.floor
    origin = floor.xy[tick, defender].copy()
    away = unit(origin - floor.xy[tick, driver], fallback=np.array([1.0, 0.0]))
    span = slice(tick, tick + DURATION + 1)
    dt = np.arange(DURATION + 1) / HZ
    floor.xy[span, defender] = origin + 0.76 * smooth(dt[:, None] / 0.76) * away
    floor.facing[span, defender] = -away
    floor.locked[defender] = tick + DURATION
    game.event("action", defender, tick, kind="charge_fall", other=driver, end_tick=tick + DURATION)
    from .staging import route

    route(game, driver, 124, game.xy[driver] - 0.52 * away, origin)


def pose(replay, event):
    """Drop the hips, tip the trunk back, brace, then tuck the feet and stand.

    The floor pass already reserved the horizontal displacement. Preserve
    the solved body dimensions while changing only the defender's posture.
    """
    actor, begin = event["actor"], event["tick"]
    span = slice(begin, min(len(replay), event["end_tick"] + 1))
    p = replay.joints[span, actor]
    dt = np.arange(len(p)) / HZ
    rig = Rig(replay.actors[actor]["height"])
    left = unit(p[:, J["l_hip"]] - p[:, J["r_hip"]])
    front = np.cross(left, UP)
    root = p[:, J["pelvis"]]
    seated = smooth(dt / 0.73) * smooth((2.55 - dt) / 1.04)
    lift = smooth((dt - 1.16) / 0.68) * smooth((2.52 - dt) / 0.65)
    tilt = -0.85 * seated + 0.94 * lift
    upper = p[:, J["spine"] : J["l_hip"]]
    rel = upper - root[:, None]
    x = np.sum(rel * front[:, None], axis=2)
    z = rel[:, :, 2].copy()
    c, s = np.cos(tilt[:, None]), np.sin(tilt[:, None])
    upper += ((c - 1) * x + s * z)[:, :, None] * front[:, None]
    upper[:, :, 2] += (c - 1) * z - s * x
    p[:, : J["r_hip"] + 1, 2] += ((0.155 * rig.height - root[:, 2]) * seated)[:, None]

    for i, prefix in enumerate(("l_", "r_")):
        outward = (1 - 2 * i) * left
        hip, knee, ankle, heel, toe = (J[prefix + k] for k in ("hip", "knee", "ankle", "heel", "toe"))
        # As the pelvis slides, the heels stay down. Draw the feet back
        # separately so that one foot has leverage before the other.
        stretch = smooth(dt / 0.76) * smooth((1.88 - 0.21 * i - dt) / 0.66)
        blend = (smooth(dt / 0.30) * smooth((2.58 - dt) / 0.46))[:, None]
        sole = root.copy()
        sole[:, 2] = 0.0
        sole += (0.18 + 0.06 * seated[:, None]) * outward + ((0.50 * stretch + 0.23 * seated)[:, None]) * front
        shoe = rig.foot(sole, front, -0.31 * stretch)
        target, back, tip = [p[:, j] + blend * (dest - p[:, j]) for j, dest in zip((ankle, heel, toe), shoe)]
        pole = front + 0.22 * outward + 0.65 * stretch[:, None] * UP
        p[:, knee], p[:, ankle], _ = limb(p[:, hip], target, pole, *rig.leg, (6, 146))
        correction = p[:, ankle] - target
        p[:, heel], p[:, toe] = back + correction, tip + correction
        p[:, [heel, toe], 2] = np.maximum(0, p[:, [heel, toe], 2])
        replay.feet[span, actor, i] = np.minimum(p[:, heel, 2], p[:, toe, 2]) < 0.004

        sh, el, wr, hand = (J[prefix + k] for k in ("shoulder", "elbow", "wrist", "hand"))
        a, b, palm = rig.arm
        brace = (smooth(dt / 0.64) * smooth((2.48 - dt) / 0.91))[:, None]
        goal = root + 0.38 * outward - 0.39 * front
        goal[:, 2] = 0.065
        goal = p[:, hand] + brace * (goal - p[:, hand])
        pole = p[:, el] - p[:, sh] + brace * (0.4 * outward - 0.26 * front)
        p[:, el], p[:, hand], _ = limb(p[:, sh], goal, pole, a, b + palm, (10, 146))
        p[:, wr] = p[:, el] + (p[:, hand] - p[:, el]) * (b / (b + palm))
