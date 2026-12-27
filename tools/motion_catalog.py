"""Full single-actor basketball repertoire. Build with python -m tools.motion_catalog."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicHermiteSpline
from scipy.ndimage import gaussian_filter1d

from sim2rim.core.geom import G, unit
from sim2rim.core.skeleton import J, two_bone_ik
from sim2rim.export.master import ACTION_MAP, MOVE_LABELS
from tools.build_synthetic_motion import (
    BODY,
    FPS,
    RADIUS,
    Motion,
    blend,
    curve,
    ease,
    flight,
    generate,
    launch,
    mirror,
    running_finish,
)

GROUPS = {
    "Footwork": "stand walk jog run sprint backpedal shuffle airborne cut backdoor_cut roll stepback pivot",
    "Handling": "hold triple_threat dribble pound_dribble dribble_protect hesitation crossover behind_back spin_move drive pump_fake_drive",
    "Shooting": "pump_fake set_shot free_throw jump_shot classic quick_one_motion high_two_motion set_push fadeaway",
    "Finishing": "layup euro_step reverse_layup finger_roll floater hook_shot dunk dunk_onehand alley_oop_dunk alley_oop_layup tip_in putback",
    "Passing": "pass_chest pass_bounce pass_onehand pass_overhead pass_skip inbound_pass pass_handoff catch running_catch pickup rebound",
    "Defense": "defense deny box_out closeout contest block rim_swat steal_reach deflect jump_ball charge_fall",
    "Off ball": "idle ready screen post_up call_for_ball hands_on_knees handshake clap celebrate fist_pump",
    "Officials": "ref_whistle ref_point ref_count ref_timeout ref_three ref_foul ref_charge ref_travel",
    "Spectators": "sit sit_fwd sit_arms stand_clap",
}
LOCOMOTION = ["stand", "walk", "jog", "run", "sprint", "backpedal", "shuffle", "airborne"]
V2 = {
    "pass_chest": "chest_pass",
    "pass_bounce": "bounce_pass",
    "running_catch": "catch",
    "shuffle": "defensive_slide",
    "fadeaway": "jump_shot",
    **{k: k for k in ("set_shot", "pump_fake", "pound_dribble", "crossover", "layup")},
}
ACTIONS = {a: g for g, names in GROUPS.items() for a in names.split()}


class Fall(Motion):
    def pose(self):
        d = super().pose()
        # As the hips approach the floor the knees fold upward, away from the court.
        for i, joints in enumerate(d["joints"]):
            up = ease(i, 22, 65) * (1 - ease(i, 210, 285))
            for s in ("l", "r"):
                hip, knee, ankle = [J[s + "_" + p] for p in ("hip", "knee", "ankle")]
                joints[knee], joints[ankle] = two_bone_ik(joints[hip], joints[ankle], BODY.thigh, BODY.shank, [1 - up, 0, up + 0.05])
        return d


def base(last=144, height=0.965):
    m = Motion(last)
    m.root[:, 2] = height
    m.lean[:] = 0.105
    for k, s in enumerate((1, -1)):
        m.hands[:, k] = [0.22, 0.306 * s, 0.02]
        m.directions[:, k] = [0.47, 0, -0.88]
    return m


def place(m):
    """Convert hand targets from pelvis-relative to world positions once."""
    m.hands += m.root[:, None]
    return m


def gesture(name):
    m = Fall(318) if name == "charge_fall" else base()
    f = m.f
    phase = f / len(f) * 2 * np.pi
    weight = ease(f, 4, 42) * (1 - ease(f, 107, 142))
    m.root[:, 2] += 0.009 * np.sin(phase)
    m.root[:, 1] = 0.024 * np.sin(phase)
    m.twist = 0.072 * np.sin(phase)
    m.lean += 0.019 * np.cos(phase)
    m.hands[:, :, 0] += (0.026 * np.sin(phase))[:, None] * [1, -1]
    # Left and right hand targets in metres from the pelvis at the key pose.
    targets = {
        "idle": ((0.11, 0.274, -0.117), (0.155, -0.283, -0.1)),
        "ready": ((0.355, 0.35, 0.171), (0.339, -0.306, 0.224)),
        "defense": ((0.441, 0.694, 0.67), (0.445, -0.616, 0.274)),
        "deny": ((0.29, 0.804, 0.602), (0.472, -0.415, 0.382)),
        "box_out": ((-0.112, 0.644, 0.37), (-0.09, -0.591, 0.392)),
        "screen": ((0.312, -0.038, 0.195), (0.325, 0.026, 0.118)),
        "post_up": ((0.194, 0.53, 0.954), (-0.047, -0.589, 0.266)),
        "hands_on_knees": ((0.351, 0.18, -0.338), (0.355, -0.178, -0.33)),
        "call_for_ball": ((0.185, 0.31, 0.08), (0.16, -0.31, 1.197)),
        "fist_pump": ((0.22, 0.31, 0.132), (0.288, -0.309, 1.08)),
        "celebrate": ((0.206, 0.626, 0.978), (0.147, -0.57, 1.054)),
        "ref_whistle": ((0.134, 0.29, -0.057), (0.19, -0.019, 0.729)),
        "ref_timeout": ((0.393, 0.04, 0.795), (0.393, -0.04, 0.73)),
        "ref_three": ((0.122, 0.218, 1.232), (0.122, -0.218, 1.232)),
        "ref_foul": ((0.133, 0.31, -0.083), (0.131, -0.217, 1.227)),
        "ref_point": ((0.161, 0.31, -0.067), (0.139, -0.921, 0.571)),
        "ref_count": ((0.157, 0.31, -0.07), (0.186, -0.831, 0.561)),
        "ref_charge": ((0.096, 0.261, 1.099), (0.727, -0.119, 0.508)),
    }
    if name.startswith("ref_") or name in ("stand", "idle", "handshake"):
        m.root[:, 2] += 0.06
        m.lean *= 0.38
        m.twist *= 0.36
    if name in ("defense", "deny", "box_out", "post_up", "screen", "ready", "hands_on_knees"):
        m.ankles[:, :, 1] *= 1.32
        m.root[:, 2] -= weight * (0.055 if name in ("ready", "screen") else 0.114)
        m.lean += weight * (0.675 if name == "hands_on_knees" else 0.149)
        m.root[:, 1] += weight * 0.082 * np.sin(phase)
    if name in targets:
        for k in range(2):
            m.hands[:, k] = blend(m.hands[:, k], np.array(targets[name][k]), weight)
        m.events["pose"] = 65
    if name == "stand":
        m.root[:, 1] *= 0.25
        m.hands[:, :, 2] -= 0.107
    elif name in ("post_up", "box_out", "deny"):
        m.twist += weight * {"box_out": -0.41, "post_up": 0.36, "deny": 0.46}[name]
        m.sway += 0.08 * weight
    elif name == "call_for_ball":
        m.hands[:, 1, 1] += 0.16 * np.sin(phase * 3) * weight
    elif name == "celebrate":
        m.step(0, 8, 47, 0.26, 0.08, 0.121)
        m.root[:, 0] += 0.138 * ease(f, 13, 64)
        m.twist += 0.18 * np.sin(2 * phase) * weight
    elif name == "fist_pump":
        m.hands[:, 1] += curve(f, (45, 0, 0, 0), (69, -0.092, 0.041, -0.692), (98, -0.066, 0, -0.52), (144, 0, 0, 0))
        m.twist += 0.237 * np.sin(phase) * weight
        m.events = {"pump": 69}
    elif name == "handshake":
        m.hands[:, 1] = curve(
            f,
            (0, 0.216, -0.24, 0.04),
            (40, 0.67, -0.058, 0.25),
            (59, 0.69, -0.051, 0.15),
            (77, 0.672, -0.05, 0.237),
            (96, 0.657, -0.06, 0.146),
            (144, 0.204, -0.255, 0.018),
        )
        m.lean += 0.14 * weight
        m.events = {"meet": 40, "let_go": 96}
    elif name == "clap":
        for k, s in enumerate((1, -1)):
            m.hands[:, k] = curve(
                f,
                *[
                    (t, 0.466, y * s, z)
                    for t, y, z in [(0, 0.253, 0.31), (35, 0.018, 0.445), (62, 0.204, 0.434), (88, 0.018, 0.458), (144, 0.26, 0.115)]
                ],
            )
        m.events = {"clap_1": 35, "clap_2": 88}
    elif name == "ref_count":
        m.hands[:, 1, 2] -= 0.449 * weight * np.sin(phase * 1.33) ** 2
        m.hands[:, 1, 0] += 0.24 * weight * np.sin(phase * 1.33) ** 2
    elif name == "ref_travel":
        for k, s in enumerate((1, -1)):
            m.hands[:, k] = blend(
                m.hands[:, k],
                np.stack(
                    [0.451 + 0.091 * s * np.cos(phase * 2.6), np.full(len(f), s * 0.066), 0.403 + 0.091 * s * np.sin(phase * 2.6)], axis=-1
                ),
                weight,
            )
        m.events = {"signal": 40}
    elif name == "ref_charge":
        m.hands[:, 1] = curve(
            f,
            (0, 0.2, -0.305, 0.09),
            (36, 0.272, -0.23, 0.444),
            (58, 0.742, -0.104, 0.491),
            (102, 0.732, -0.119, 0.507),
            (144, 0.21, -0.278, 0.048),
        )
        m.twist += 0.21 * weight
        m.events = {"punch": 58}
    elif name == "charge_fall":
        m.root[:] = curve(
            f,
            (0, 0, 0, 0.937),
            (35, -0.193, 0, 0.819),
            (82, -0.684, 0, 0.139),
            (121, -0.85, 0, 0.124),
            (165, -0.82, 0.022, 0.173),
            (217, -0.505, 0.097, 0.41),
            (265, -0.185, 0.036, 0.779),
            (318, -0.104, 0, 0.984),
        )
        m.lean = curve(f, (0, 0.084), (36, -0.49), (89, -1.37), (126, -1.24), (175, -0.36), (226, 0.68), (271, 0.41), (318, 0.08))[:, 0]
        m.gaze = -0.48 * m.lean
        m.step(0, 37, 116, -0.248, 0, 0.16)
        m.step(1, 51, 123, -0.189, 0.036, 0.239)
        for k, s in enumerate((1, -1)):
            m.hands[:, k] = curve(
                f,
                (0, 0.31, 0.21 * s, 0.26),
                (44, 0.044, 0.55 * s, 0.572),
                (87, -0.48, 0.558 * s, 0.023),
                (139, -0.331, 0.519 * s, 0.032),
                (194, -0.122, 0.344 * s, -0.148),
                (248, 0.416, 0.244 * s, 0.074),
                (318, 0.199, 0.291 * s, 0.023),
            )
        m.events = {"fall": 35, "floor": 89, "rise": 177}
    if name == "charge_fall":
        m.hands[:, :, 2] += 0.122 * (ease(f, 54, 85) * (1 - ease(f, 137, 170)))[:, None]
    elif (
        name.startswith("ref_")
        and name not in ("ref_count", "ref_point", "ref_travel", "ref_timeout")
        or name in ("fist_pump", "call_for_ball", "celebrate", "post_up")
    ):
        m.hands[:, :, 0] += 0.324 * np.exp(-(((m.hands[:, :, 2] - 0.53) / 0.34) ** 2))
        if name == "ref_whistle":
            m.hands[:, 1, 0] -= 0.17 * weight**5
    m.directions[:] = unit(m.hands - [0.018, 0, 0.45])
    return place(m)


def gait(name):
    # Speed, frames per double stride, stance fraction and toe clearance.
    speed, period, duty, lift = {
        "walk": (1.38, 120, 0.61, 0.105),
        "jog": (2.8, 90, 0.403, 0.183),
        "run": (4.91, 72, 0.288, 0.275),
        "sprint": (6.83, 60, 0.234, 0.353),
        "backpedal": (-1.94, 86, 0.52, 0.133),
    }[name]
    m = base(2 * period)
    f = m.f
    m.root[:, 0] = f * speed / FPS
    m.root[:, 2] = (0.963 if name in ("walk", "backpedal") else 0.916) + 0.034 * np.cos(4 * np.pi * (f / period - duty * 0.5 + 0.25))
    m.root[:, 1] = 0.029 * np.sin(2 * np.pi * f / period)
    m.lean[:] = 0.09 + 0.033 * abs(speed)
    m.twist = 0.175 * np.cos(2 * np.pi * f / period)
    for k, s in enumerate((1, -1)):
        phase = (f / period + 0.5 * k) % 1
        swing = np.clip((phase - duty) / (1 - duty), 0, 1)
        m.ankles[:, k, 0] = m.root[:, 0] + speed * period / FPS * (duty / 2 - phase + ease(swing, 0, 1))
        m.ankles[:, k, 1] = 0.132 * s
        m.ankles[:, k, 2] += lift * np.sin(np.pi * swing) ** 2
        m.pitch[:, k] = np.sin(np.pi * swing) ** 2 * (0.25 + 0.086 * abs(speed)) * np.sign(speed)
        arm = -np.sign(speed) * np.cos(2 * np.pi * (phase - 0.045))
        m.hands[:, k] = np.stack([0.268 + 0.354 * arm, np.full(len(f), s * 0.286), 0.021 + 0.238 * arm + 0.026 * abs(speed)], axis=-1)
        m.directions[:, k] = unit(m.hands[:, k] - [0, 0.22 * s, 0.45])
    # Allow the hips to sink under a long stride instead of pulling a planted foot off the floor.
    limit_height(m)
    return place(m)


def limit_height(m):
    high = m.root[:, 2].copy()
    for k, s in enumerate((1, -1)):
        yaw = 0.32 * m.twist
        offset = BODY.hip_half * s * np.stack([-np.sin(yaw), np.cos(yaw)], -1)
        d2 = np.sum((m.ankles[:, k, :2] - m.root[:, :2] - offset) ** 2, axis=1)
        top = m.ankles[:, k, 2] + np.sqrt(np.maximum(0, (0.985 * BODY.leg_len) ** 2 - d2))
        high = np.minimum(high, top)
    loss = m.root[:, 2] - high
    m.root[:, 2] -= np.maximum(loss, gaussian_filter1d(loss, 2))


def steps(name):
    m = base()
    f = m.f
    if name == "airborne":
        jump(m, 31, 93)
        m.hands[:, 1] += curve(f, (0, 0, 0, 0), (22, -0.42, 0, 0.11), (62, 0.018, 0.015, 1.016), (99, 0.1, 0, 0.46), (144, 0, 0, 0))
        m.hands[:, 0, 2] += 0.622 * ease(f, 25, 59) * (1 - ease(f, 69, 121))
    else:
        # Root and ankle paths are in the court frame. Each planted shoe stays fixed.
        offsets = {
            "cut": [(0.43, 0.31), (0.62, 0.25), (0.72, -0.4), (0.69, -0.44)],
            "backdoor_cut": [(0.085, 0.32), (-0.18, 0.202), (0.701, 0.16), (0.936, 0.244)],
            "roll": [(0.063, -0.308), (0.386, -0.21), (0.717, -0.24), (0.731, -0.323)],
            "stepback": [(0.225, 0.059), (-0.45, -0.105), (-0.916, -0.044), (-0.43, 0.056)],
            "closeout": [(0.83, 0.079), (0.946, -0.052), (0.504, 0.103), (0.344, -0.082)],
        }[name]
        m.root[:, 2] = 0.9 - 0.053 * np.sin(np.pi * f / 36) ** 2
        for i, (dx, dy) in enumerate(offsets):
            m.step(i % 2, 36 * i, 36 * (i + 1), dx, dy, 0.122)
        m.root[:, :2] = gaussian_filter1d(m.ankles[:, :, :2].mean(1), 7, axis=0)
        m.twist = curve(f, (0, 0.12), (44, -0.296), (84, 0.395), (144, -0.09))[:, 0]
        m.lean = 0.194 + 0.079 * np.sin(np.pi * f / 72)
        for k, s in enumerate((1, -1)):
            m.hands[:, k, 0] += 0.218 * s * np.cos(2 * np.pi * f / 72)
            m.hands[:, k, 2] += 0.187 + 0.108 * s * np.cos(2 * np.pi * f / 72)
        if name == "closeout":
            m.hands[:, 1] = curve(f, (0, 0.29, -0.266, 0.132), (71, 0.47, -0.28, 0.722), (133, 0.277, -0.338, 1.11))
            m.hands[:, 0, 1] += 0.318 * ease(f, 35, 111)
        if name == "roll":
            m.hands[:, 0, 2] += 0.604 * ease(f, 40, 85)
        m.events = {"plant": 72}
        limit_height(m)
    m.hands[:, :, 0] += 0.37 * np.exp(-(((m.hands[:, :, 2] - 0.51) / 0.29) ** 2))
    m.directions[:] = unit(m.hands - [0, 0, 0.46])
    place(m)
    if name == "stepback":
        m.ball = m.root + curve(
            f, (0, 0.46, -0.23, 0.27), (51, 0.446, -0.104, 0.219), (99, 0.429, -0.038, 0.389), (144, 0.398, -0.111, 0.581)
        )
        two_hands(m, 0, 144)
    return m


def jump(m, start, stop):
    """Symmetric free flight with a loading dip and a bent-knee landing."""
    f = m.f
    secs = (stop - start) / FPS
    t = np.clip((f - start) / FPS, 0, secs)
    rise = 0.5 * G * t * (secs - t)
    m.root[:, 2] = (
        curve(f, (0, 0.946), (start - 21, 0.832), (start, 1.032), (stop, 1.032), (stop + 18, 0.844), (stop + 44, 0.976))[:, 0] + rise
    )
    m.ankles[:, :, 2] += rise[:, None]
    fold = np.sin(np.pi * t / secs) ** 2
    m.ankles[:, 1, 0] += 0.154 * fold
    m.ankles[:, 0, 0] -= 0.151 * fold
    m.ankles[:, :, 2] += fold[:, None] * [0.14, 0.068]
    m.pitch[:] = fold[:, None] * [0.391, 0.25]
    m.lean = curve(f, (0, 0.161), (start - 16, 0.294), (start + 14, 0.031), (stop, 0.108), (stop + 18, 0.271), (stop + 42, 0.134))[:, 0]
    m.events.update(takeoff=start, landing=stop)


def spectator(name):
    if name == "stand_clap":
        m = gesture("clap")
        lift = 0.047 + 0.025 * np.sin(m.f * np.pi / 53)
        m.root[:, 2] += lift
        m.hands[:, :, 2] += lift[:, None] + 0.17
        return m
    m = base(144, 0.559)
    reaction = np.sin(np.pi * np.clip((m.f - 34) / 94, 0, 1)) ** 2
    m.ankles[:, :, 0] = 0.49
    m.ankles[:, :, 1] = [0.17, -0.17]
    lean, reach, width, height = {
        "sit": (-0.05, 0.33, 0.18, 0.09),
        "sit_fwd": (0.4, 0.542, 0.179, 0.063),
        "sit_arms": (-0.09, 0.268, 0.035, 0.212),
    }[name]
    m.lean = lean + 0.09 * reaction
    m.gaze = -0.75 * m.lean + 0.075 * reaction
    m.twist = 0.074 * np.sin(m.f / 43)
    for k, side in enumerate((1, -1)):
        m.hands[:, k] = [reach, width * side, height]
        m.hands[:, k, 0] += 0.031 * reaction
    m.directions[:] = unit(m.hands - [0, 0, 0.45])
    m.events["reaction"] = 81
    return place(m)


def make(name):
    if ACTIONS[name] == "Spectators":
        return spectator(name)
    if name == "pivot":
        m = distribution("hold")
        m.turn = 1.43 * ease(m.f, 24, 108)
        fixed = m.ankles[:, 0].copy()
        initial = m.root.copy()
        m.root = fixed + rotate(m.root - fixed, m.turn)
        shift = m.root - initial
        m.hands += shift[:, None]
        m.ball += shift
        m.ankles += shift[:, None]
        m.ankles[:, 1, 2] += 0.147 * np.sin(np.pi * np.clip((m.f - 24) / 84, 0, 1)) ** 2
        m.events = {"pivot_start": 24, "plant": 108}
        return m
    if name in V2:
        return generate(V2[name])
    if name in ("walk", "jog", "run", "sprint", "backpedal"):
        return gait(name)
    if name in ("cut", "backdoor_cut", "roll", "stepback", "closeout", "airborne"):
        return steps(name)
    if ACTIONS[name] in ("Off ball", "Officials") or name in ("stand", "charge_fall", "defense", "box_out", "deny"):
        return gesture(name)
    if ACTIONS[name] == "Passing" or name in ("hold", "triple_threat"):
        return distribution(name)
    if ACTIONS[name] == "Defense" or name == "tip_in":
        return challenge(name)
    if ACTIONS[name] == "Shooting":
        return shot(name)
    if ACTIONS[name] == "Finishing":
        return finish(name)
    if ACTIONS[name] == "Handling":
        return dribble_move(name)
    raise ValueError(name)


def bind(m, k, first, last, normal, follow=None):
    """Constrain the hand landmark to the sphere, easing in from the prior free-hand path."""
    n = unit(np.broadcast_to(normal, m.ball.shape))
    target = m.ball + RADIUS * n
    f = m.f
    s = 1 - 2 * k
    m.contact[first : last + 1, k] = True
    m.hands[first : last + 1, k] = target[first : last + 1]
    if first:
        offset = target[first] - m.root[first]
        approach = offset + [0.025, s * 0.113, -0.152 if offset[2] > 0.3 else 0.106]
        if offset[2] > 0.65:
            approach[0] = max(approach[0], 0.422)
        if offset[2] < 0:
            approach[2] = offset[2] + 0.159
        m.hands[:first, k] = m.root[:first] + curve(f[:first], (0, 0.326, 0.31 * s, 0.18), (first * 0.65, *approach), (first, *offset))
    if last < f[-1]:
        offset = target[last] - m.root[last]
        if follow is None:
            follow = offset + [0.049, s * 0.16, -0.064]
        keys = [(last, *offset), (last + 13, *follow)]
        if offset[2] > 0.85 and last + 39 < f[-1]:
            keys.append((last + 34, 0.48, 0.344 * s, 0.59))
        keys.append((f[-1], 0.32, 0.308 * s, 0.153))
        m.hands[last + 1 :, k] = m.root[last + 1 :] + curve(f[last + 1 :], *keys)
    # Orient the wrist toward the grip. Bend the elbow as the ball comes in.
    rel = m.hands[:, k] - m.root
    direction = rel - [0.03, 0.19 * s, 0.415]
    direction[:, 0] = np.maximum(direction[:, 0], 0.05)
    direction[:, 2] += 0.138
    m.directions[:, k] = unit(direction)


def two_hands(m, start, end):
    for k, s in enumerate((1, -1)):
        bind(m, k, start, end, [-0.44, 0.88 * s, -0.17])


def distribution(name):
    m = base()
    f = m.f
    if name in ("hold", "triple_threat"):
        threat = name == "triple_threat"
        m.lean += 0.164 * threat
        m.twist = 0.084 * np.sin(f * 0.055) - 0.193 * threat
        m.root[:, 2] += 0.016 * np.cos(0.04 * f) - 0.097 * threat
        m.root[:, 1] = 0.064 * np.sin(f * 0.044)
        m.ball = m.root + curve(
            f,
            (0, 0.443, -0.04, 0.415),
            (58, 0.46, -0.227 if threat else 0.054, 0.21 if threat else 0.39),
            (91, 0.481, -0.177 if threat else 0.019, 0.236 if threat else 0.452),
            (144, 0.439, -0.049, 0.392),
        )
        two_hands(m, 0, 144)
        return m
    if name in ("pickup", "catch", "rebound"):
        if name == "rebound":
            jump(m, 34, 116)
            t = 75
            m.gaze = 0.34 * (1 - ease(f, 65, 102))
            m.ball = m.root + curve(
                f, (t, 0.35, 0, 1.132), (92, 0.45, -0.025, 0.657), (118, 0.387, -0.15, 0.35), (144, 0.389, -0.139, 0.45)
            )
            m.ball[:t] = flight(m.ball[t], [-1.21, 0.13, -3.53], (f[:t] - t) / FPS)
        elif name == "catch":
            t = 49
            m.root[:, 0] = curve(f, (0, -0.06), (46, 0.064), (76, -0.052), (144, 0.015))[:, 0]
            m.root[:, 2] -= 0.066 * np.sin(np.pi * f / 144) ** 2
            m.ball = m.root + curve(f, (t, 0.716, 0, 0.532), (66, 0.407, 0, 0.376), (89, 0.391, -0.103, 0.314), (144, 0.413, 0, 0.436))
            m.ball[:t] = flight(m.ball[t], [-5.93, 0, -1.41], (f[:t] - t) / FPS)
        else:
            t = 51
            m.root[:, 2] = curve(f, (0, 0.915), (t, 0.519), (65, 0.548), (119, 0.937))[:, 0]
            m.lean = curve(f, (0, 0.235), (t, 1.14), (64, 1.12), (122, 0.131))[:, 0]
            m.ankles[:, :, 1] *= 1.26
            m.ball = curve(
                f, (t, 0.556, -0.072, RADIUS), (66, 0.581, -0.078, 0.264), (101, 0.546, -0.111, 1.12), (144, 0.393, -0.049, 1.34)
            )
        m.events["catch"] = t
        if name == "pickup":
            for k, s in enumerate((1, -1)):
                bind(m, k, t, 144, curve(f, (51, -0.13, s * 0.87, 0.53), (91, -0.47, s * 0.875, -0.146)))
        else:
            two_hands(m, t, 144)
        return m
    # Passes have separate preparation, arm path, launch velocity and receiver direction.
    prep, release, velocity = {
        "pass_onehand": ((0.292, -0.398, 0.282), (0.742, -0.251, 0.414), (7.2, -0.85, 1.735)),
        "pass_overhead": ((0.255, 0, 1.108), (0.647, 0, 0.883), (8.245, 0, 2.107)),
        "pass_skip": ((0.246, -0.286, 0.908), (0.578, -0.178, 0.821), (7.422, 4.11, 3.47)),
        "inbound_pass": ((0.286, 0.059, 1.042), (0.688, 0.081, 0.736), (8.23, 0.785, 2.066)),
        "pass_handoff": ((0.416, -0.105, 0.248), (0.585, -0.242, 0.299), (0, -1.762, 0.287)),
    }[name]
    inbound = name == "inbound_pass"
    handoff = name == "pass_handoff"
    t = 74
    m.twist = curve(f, (0, 0.041), (43, -0.283), (77, 0.191), (144, 0.048))[:, 0]
    m.lean = curve(f, (0, 0.113), (42, -0.048 if prep[2] > 0.8 else 0.19), (76, 0.223), (144, 0.109))[:, 0]
    m.root[:, 0] = curve(f, (0, -0.045), (40, -0.084), (75, 0.07 if inbound else 0.144), (144, 0.066))[:, 0]
    if not inbound:
        m.step(0, 34, 72, 0.353, 0.043, 0.096)
    m.ball = m.root + curve(f, (0, 0.411, 0, 0.982 if inbound else 0.41), (40, *prep), (t, *release))
    if handoff:
        # The receiver carries it out of the frame after handoff. No free flight.
        m.ball[t:] = m.ball[t] + curve(f[t:], (t, 0, 0, 0), (102, 0.127, -0.549, 0.069), (144, 0.596, -1.35, -0.203))
    else:
        launch(m.ball, t, velocity)
    m.events["release"] = t
    if name in ("pass_onehand", "pass_skip"):
        bind(m, 1, 0, t, [-0.826, -0.399, -0.391])
        bind(m, 0, 0, 17, [-0.193, 0.97, -0.119], [0.423, 0.476, 0.411])
        m.events["guide_off"] = 17
    else:
        two_hands(m, 0, t)
        if handoff:
            m.hands[:, 1, 0] -= 0.241 * ease(f, t, t + 13)
            m.hands[:, 1, 1] -= 0.085 * ease(f, t, t + 11)
    return m


def challenge(name):
    if name == "contest":
        m = base()
        jump(m, 39, 91)
        m.hands[:, 1] = curve(
            m.f,
            (0, 0.376, -0.264, 0.23),
            (39, 0.44, -0.231, 0.752),
            (61, 0.277, -0.176, 1.175),
            (94, 0.339, -0.276, 0.981),
            (144, 0.244, -0.316, 0.149),
        )
        m.hands[:, 0, 1] += 0.27 * np.sin(np.pi * m.f / 144) ** 2
        m.directions[:] = unit(m.hands - [0, 0, 0.424])
        return place(m)
    m = base(168)
    f = m.f
    # Upper-body reach and change in ball velocity at a brief contact.
    height, offset, vin, vout = {
        "deflect": (0, (0.766, -0.36, 0.588), (-5.118, 0.618, -2.523), (3.81, -3.02, 2.52)),
        "steal_reach": (0, (0.741, -0.251, 0.046), (-0.313, 0.22, -4.16), (1.082, -1.197, 3.94)),
        "jump_ball": (84, (0.284, -0.19, 1.196), (-0.72, 0, 1.18), (0.56, 4.1, 1.97)),
        "rim_swat": (98, (0.297, -0.179, 1.221), (-1.35, 0.019, -2.84), (3.171, -2.92, 1.63)),
        "block": (88, (0.41, -0.162, 1.058), (-1.47, 0, 2.77), (3.35, -2.11, -0.42)),
        "tip_in": (83, (0.307, -0.191, 1.217), (-1.561, 0.234, -2.51), (1.71, 0.04, 3.671)),
    }[name]
    t = 45 if not height else 38 + height // 2
    if height:
        jump(m, 38, 38 + height)
        m.gaze[:] = 0.303
    else:
        load = ease(f, 0, t) * (1 - ease(f, t, 97))
        m.root[:, 2] -= 0.122 * load
        m.lean += (0.415 if name == "steal_reach" else 0.177) * load
        m.root[:, 0] += 0.114 * load
        m.twist = 0.247 * load
    place(m)
    m.hands[:, 0, 1] += 0.217 * np.sin(np.pi * f / 168) ** 2
    m.ball = flight(m.root[t] + offset, vin, (f - t) / FPS)
    # The unseen shooter or official carries a rising ball up to its launch.
    if vin[2] > 0:
        launch_frame = t - (31 if name == "block" else 49)
        m.ball[:launch_frame] = curve(f[:launch_frame], (0, *(m.ball[launch_frame] - [0, 0, 0.41])), (launch_frame, *m.ball[launch_frame]))
        m.events["incoming_release"] = launch_frame
    m.ball[t:] = flight(m.ball[t], vout, (f[t:] - t) / FPS)
    m.events["contact"] = t
    # Continue with vertical restitution if the deflected ball reaches the floor.
    hits = np.where((f > t) & (m.ball[:, 2] < RADIUS))[0]
    if len(hits):
        b = int(hits[0])
        dt = (b - t) / FPS
        vz = (RADIUS - m.ball[t, 2]) / dt + 0.5 * G * dt
        m.ball[t : b + 1] = flight(m.ball[t], [*vout[:2], vz], (f[t : b + 1] - t) / FPS)
        m.ball[b:] = flight(m.ball[b], [*vout[:2], 0.78 * (G * dt - vz)], (f[b:] - b) / FPS)
        m.events["bounce"] = b
    normal = unit(np.array(vin) - vout)
    if name == "block":
        normal = np.array([-0.94, 0.26, 0.13])
    elif name == "steal_reach":
        normal = np.array([-0.84, 0.27, -0.46])
    bind(m, 1, t, t, normal, [0.598, -0.292, 0.736] if height else [0.538, -0.472, 0.233])
    if name == "block":
        m.hands[t - 20 : t, 1, 0] -= 0.13 * np.sin(np.pi * np.arange(20) / 20) ** 2
        m.hands[t : t + 14, 1, 0] -= 0.102 * np.sin(np.pi * np.arange(14) / 14)
    if name == "tip_in":
        m.events.update(catch=t, release=t)
    return m


def shot(name):
    # Load timing, takeoff and landing ticks, release, set point and release velocity.
    load, up, down, t, high, velocity = {
        "jump_shot": (34, 60, 119, 77, 0.91, (5.125, 0.05, 6.17)),
        "classic": (39, 66, 124, 86, 0.963, (5.76, 0.14, 6.48)),
        "quick_one_motion": (22, 49, 102, 59, 0.844, (5.31, 0.15, 6.24)),
        "high_two_motion": (45, 76, 140, 104, 1.045, (5.57, 0.14, 6.32)),
        "set_push": (37, 62, 105, 71, 0.807, (5.6, 0.154, 6.45)),
        "free_throw": (74, 0, 0, 132, 0.959, (4.05, 0.122, 5.91)),
    }[name]
    m = base(t + 93)
    f = m.f
    if up:
        jump(m, up, down)
    else:
        # Long sighting hold followed by a quiet, balanced rise.
        m.root[:, 2] = curve(f, (0, 0.982), (45, 0.97), (74, 0.862), (131, 1.049), (174, 1.031), (225, 0.981))[:, 0]
        m.lean = curve(f, (0, 0.114), (75, 0.22), (126, 0.011), (206, 0.097))[:, 0]
    m.twist = 0.101 + 0.052 * np.sin(f * 0.057)
    m.gaze = 0.146 + 0.163 * ease(f, load, t)
    low = 0.186 if name == "high_two_motion" else 0.288 if name == "quick_one_motion" else 0.238
    keys = [(0, 0.46, -0.054, 0.433), (load, 0.484, -0.098, low), (t - 13, 0.392, -0.148, high)]
    if name == "high_two_motion":
        keys.insert(2, (t - 29, 0.373, -0.154, high - 0.016))
    m.ball = m.root + curve(f, *keys, (t, 0.404, -0.18, 1.133 if name == "set_push" else 1.191))
    launch(m.ball, t, velocity)
    m.events.update(release=t, guide_off=t - 9)
    bind(m, 0, 0, t - 9, [-0.35, 0.913, -0.14], [0.402, 0.24, 0.917])
    bind(m, 1, 0, t, curve(f, (load, -0.568, -0.641, -0.502), (t - 16, -0.53, -0.125, -0.89)), [0.474, -0.186, 1.12])
    m.directions[:, 1] = blend(m.directions[:, 1], np.array([0.82, 0, -0.63]), ease(f, t, t + 13) * (1 - ease(f, t + 39, t + 77)))
    return m


def finish(name):
    dunk = name in ("dunk", "dunk_onehand", "alley_oop_dunk")
    lob = name.startswith("alley_oop")
    hook = name == "hook_shot"
    m = base(201)
    f = m.f
    if dunk:
        jump(m, 48, 156)
        m.root[:, 0] = curve(f, (0, -0.72), (48, 0), (156, 0.63), (201, 0.733))[:, 0]
        m.root[48:157, 0] = 0.70 * (f[48:157] - 48) / FPS
        m.ankles[:, :, 0] -= 0.72
        m.step(1, 0, 31, 0.752, 0.045, 0.17)
        m.step(0, 14, 46, 0.709, -0.032, 0.175)
        m.ankles[:, :, 0] += 0.63 * ease(f, 48, 156)[:, None]
        m.ankles[:, 0, 0] -= 0.156 * np.sin(np.pi * np.clip((f - 48) / 108, 0, 1)) ** 2
        limit_height(m)
        t = 104
        end = (0.298, -0.158 if name == "dunk_onehand" else 0.0, 1.156)
        velocity = (1.453, 0, -2.86)
    elif hook or name == "putback":
        jump(m, 61, 141)
        t = 101
        if hook:
            m.twist = curve(f, (0, 0), (36, -0.34), (79, -0.217), (113, 0.48), (184, 0.113))[:, 0]
            end = (0.177, -0.276, 1.181)
            velocity = (0.23, 3.44, 4.881)
        else:
            end = (0.356, -0.214, 1.187)
            velocity = (2.21, 0.16, 4.137)
    else:
        running_finish(m)
        end, velocity, t = {
            "floater": ((0.351, -0.216, 1.164), (4.04, 0.085, 5.66), 86),
            "finger_roll": ((0.623, -0.247, 0.976), (3.1, 0.201, 4.858), 104),
            "reverse_layup": ((0.078, -0.562, 1.029), (-1.314, 0.302, 4.976), 110),
            "euro_step": ((0.476, -0.289, 1.092), (3.114, 0.548, 4.44), 96),
            "alley_oop_layup": ((0.412, -0.206, 1.18), (2.877, 0.146, 4.103), 101),
        }[name]
        if name == "reverse_layup":
            m.twist -= 0.796 * ease(f, 48, 103) * (1 - ease(f, 115, 164))
            m.sway -= 0.115 * ease(f, 46, 86) * (1 - ease(f, 128, 162))
        if name == "euro_step":
            m.root[:, 1] = curve(f, (0, 0.014), (22, -0.228), (53, 0.153), (70, 0.324), (130, 0.426), (166, 0.403))[:, 0]
            m.root[70:131, 1] = 0.324 + 0.102 * (f[70:131] - 70) / 60
            m.ankles[:, 0, 1] += curve(f, (0, 0), (40, 0.368), (70, 0.368), (130, 0.405), (201, 0.405))[:, 0]
            m.ankles[:, 1, 1] += curve(f, (0, -0.259), (30, -0.259), (104, 0.321), (145, 0.394), (201, 0.394))[:, 0]
            m.twist += 0.31 * np.sin(f * 0.087) * (1 - ease(f, 45, 83))
            m.events.update(first_step=0, second_step=40)
            limit_height(m)
    m.gaze = 0.137 + 0.26 * ease(f, 27, t)
    start = 0
    if lob:
        start = t - 20
        m.ball = m.root + curve(f, (start, 0.439, -0.074, 0.892), (t - 11, 0.366, -0.079, 0.986), (t, *end))
        m.ball[:start] = flight(m.ball[start], [1.715, -0.617, -1.756], (f[:start] - start) / FPS)
        m.events["catch"] = start
    elif name == "putback":
        start = 24
        m.ball = m.root + curve(f, (start, 0.392, -0.012, 1.002), (46, 0.432, -0.105, 0.353), (81, 0.429, -0.147, 0.744), (t, *end))
        m.ball[:start] = flight(m.ball[start], [-0.932, 0.154, -3.82], (f[:start] - start) / FPS)
        m.events["catch"] = start
    else:
        windup = {
            "hook_shot": (0.319, -0.46, 0.56),
            "reverse_layup": (0.324, -0.393, 0.547),
            "finger_roll": (0.52, -0.204, 0.375),
            "euro_step": (0.453, 0.176, 0.487),
        }.get(name, (0.439, -0.087, 0.494))
        raise_to = (0.441, -0.095, 0.873) if dunk else tuple(np.array(end) * [1.01, 0.99, 0.794])
        m.ball = m.root + curve(f, (0, 0.437, -0.054, 0.393), (22, 0.431, -0.147, 0.273), (47, *windup), (t - 15, *raise_to), (t, *end))
    launch(m.ball, t, velocity)
    m.events["release"] = t
    if dunk:
        # Separate the hands outward just after the downward push.
        m.rim = m.ball[t].copy()
        m.rim[2] = 3.048
        m.rim[0] += 0.064
        hit = int(np.flatnonzero(m.ball[:, 2] < RADIUS)[0])
        dt = (hit - t) / FPS
        vz = (RADIUS - m.ball[t, 2]) / dt + 0.5 * G * dt
        m.ball[t : hit + 1] = flight(m.ball[t], [velocity[0], 0, vz], (f[t : hit + 1] - t) / FPS)
        m.ball[hit:] = flight(m.ball[hit], [velocity[0] * 0.79, 0, 0.77 * (G * dt - vz)], (f[hit:] - hit) / FPS)
        m.events["bounce"] = hit
    if name in ("dunk", "alley_oop_dunk"):
        for k, s in enumerate((1, -1)):
            bind(m, k, start, t, [-0.317, 0.942 * s, -0.114], [0.226, 0.365 * s, 1.068])
    else:
        guide = {"hook_shot": 25, "reverse_layup": 42, "finger_roll": 48, "dunk_onehand": 53}.get(name, t - 24)
        guide = max(start + 5, guide)
        m.events["guide_off"] = guide
        bind(m, 0, start, guide, [-0.31, 0.929, -0.19], [0.359, 0.475, 0.525])
        palm = [-0.374, -0.16, -0.912]
        if hook:
            palm = [-0.11, -0.612, -0.79]
        if name == "finger_roll":
            palm = [-0.157, -0.042, -0.989]
        if dunk:
            palm = [-0.619, -0.77, 0.026]
        normal = curve(f, (start, -0.49, -0.622, -0.547), (max(start + 1, t - 21), *palm))
        bind(m, 1, start, t, normal, [0.193, -0.335, 1.04] if dunk else np.array(end) + [0.01, -0.074, -0.113])
    return m


def rotate(v, angle):
    x, y, z = np.moveaxis(v, -1, 0)
    c, s = np.cos(angle), np.sin(angle)
    return np.stack([c * x - s * y, s * x + c * y, z], axis=-1)


def dribble_move(name):
    spin = name == "spin_move"
    behind = name == "behind_back"
    protect = name == "dribble_protect"
    pause = name == "hesitation"
    fake = name == "pump_fake_drive"
    stride = {"drive": 0.694, "pump_fake_drive": 0.544, "dribble": 0.363, "behind_back": 0.298}.get(name, 0.097)
    beats = 4 if spin else 2
    start = 99 if fake else 0
    m = base(start + beats * 68, 0.91)
    f = m.f
    phase = np.clip((f - start) / 68, 0, beats)
    m.turn = np.zeros(len(f))
    m.root[:, 2] -= 0.047 * np.sin(np.pi * phase) ** 2
    m.lean[:] = 0.253
    m.twist = -0.146 + 0.08 * np.cos(phase * np.pi * 2)
    m.root[:, 1] = -0.055 * np.cos(phase * np.pi)
    if spin:
        # Alternate pivot feet while turning through four quarter turns.
        m.turn = -np.pi * phase / 2
        for k, s in enumerate((1, -1)):
            anchor = np.array([0, 0.214 * s, BODY.ankle_h])
            m.ankles[:, k] = anchor
            for i in range(4):
                if i % 2 == k:
                    end = rotate(np.array([0, 0.214 * s, BODY.ankle_h]), -(i + 1.5) * np.pi / 2)
                    m.step(k, i * 68, (i + 1) * 68, *(end - anchor)[:2], 0.123)
                    m.ankles[:, k, :2] += (
                        np.sin(np.pi * np.clip(phase - i, 0, 1))[:, None] ** 2
                        * rotate(np.array([0.0, 0.304 * s, 0]), -np.pi * (i + 0.5) / 2)[:2]
                    )
                    anchor = end
        m.ankles = rotate(m.ankles - m.root[:, None], -m.turn[:, None]) + m.root[:, None]
    else:
        for i in range(4):
            m.step(i % 2, start + i * 34, start + (i + 1) * 34, stride, 0, 0.099 if stride > 0.2 else 0.046)
        m.root[:, 0] = stride * phase
    if protect:
        m.lean += 0.115
        m.twist -= 0.295
        m.sway[:] = -0.118
        m.root[:, 2] -= 0.084
        m.ankles[:, :, 1] *= 1.34
    if pause:
        rise = ease(f, 29, 61) * (1 - ease(f, 74, 103))
        m.root[:, 2] += 0.102 * rise
        m.lean -= 0.214 * rise
        m.twist += 0.175 * rise
        m.root[:, 0] += 0.19 * ease(f, 71, 116)
    if behind:
        m.lean[:] = 0.104
        m.twist = -0.381 * np.cos(phase * np.pi)
    if fake:
        rise = ease(f, 0, 51) * (1 - ease(f, 53, 95))
        m.root[:, 2] += 0.101 * rise
        m.lean -= 0.188 * rise
        m.events["fake_peak"] = 51
    limit_height(m)
    m.ball = np.zeros_like(m.root)
    lane = 0.547 if protect else 0.449
    # Compute each ballistic segment in the inertial frame even during a spin.
    for i in range(beats):
        a = start + i * 68
        b, c, d, e = a + 15, a + 32, a + 53, a + 68
        source, dest = (1 - i, i) if behind else (1, 1)
        top = 0.899 if protect else 1.057
        z = 0.779 if protect else 0.88
        pos_x = -0.262 if behind else (0.23 if protect else 0.403)

        def pocket(j, k, pos_x=pos_x):
            return m.root[j] + rotate(np.array([pos_x, (1 - 2 * k) * lane, 0]), m.turn[j])

        p, q = pocket(a, source), pocket(e, dest)
        p[2] = top + (0.15 if pause and i == 1 else 0)
        q[2] = top + (0.15 if pause and i == 0 else 0)
        push, receive = pocket(b, source), pocket(d, dest)
        if behind:
            push[1] *= 0.773
            receive[1] *= 0.773
            push[0] -= 0.075
            receive[0] -= 0.075
        push[2] = receive[2] = z
        v = (receive - push) * FPS / (d - b)
        rate = m.root[min(a + 1, len(f) - 1)] - m.root[a]
        rate[2] = 0
        if spin:
            rate[:] = 0
        v[2] = (RADIUS - z) * FPS / (c - b) + G * (c - b) / (2 * FPS)
        m.ball[a:b] = CubicHermiteSpline([a, b], [p, push], [rate, v / FPS])(f[a:b])
        m.ball[b : c + 1] = flight(push, v, (f[b : c + 1] - b) / FPS)
        v[2] = (z - RADIUS) * FPS / (d - c) + G * (d - c) / (2 * FPS)
        m.ball[c : d + 1] = flight(m.ball[c], v, (f[c : d + 1] - c) / FPS)
        v[2] -= G * (d - c) / FPS
        m.ball[d : e + 1] = CubicHermiteSpline([d, e], [receive, q], [v / FPS, rate])(f[d : e + 1])
        m.contact[a : b + 1, source] = m.contact[d : e + 1, dest] = True
        m.events.update({f"push_{i + 1}": b, f"bounce_{i + 1}": c, f"receive_{i + 1}": d})
    if fake:
        m.ball[:start] = curve(
            f[:start], (0, 0.493, 0, 1.277), (51, 0.391, -0.09, 1.917), (72, 0.482, -0.173, 1.486), (start, *m.ball[start])
        )
        m.contact[:start, 1] = True
        m.contact[:78, 0] = True
        m.events["guide_off"] = 77
    m.ball = m.root + rotate(m.ball - m.root, -m.turn)
    for k, s in enumerate((1, -1)):
        active = m.contact[:, k]
        guard = m.root + [0.454, 0.524 * s, 0.29]
        guard[:, 2] += 0.075 * np.cos(phase * np.pi * 2)
        m.hands[:, k] = guard
        if not active.any():
            m.directions[:, k] = [0.848, 0.48 * s, 0.231]
            continue
        hand = m.ball + RADIUS * unit(np.array([0.215 if behind else -0.116, 0.23 * s, 0.961]))
        if fake:
            hand = m.ball + RADIUS * unit(blend(unit(np.array([-0.408, 0.899 * s, -0.148])), (hand - m.ball) / RADIUS, ease(f, 78, 99)))
        keys = {j: hand[j] - m.root[j] for j in f[active]}
        if fake and not k:
            keys[102] = [0.49, 0.497, 0.292]
        for i in np.flatnonzero(active[:-1] != active[1:]):
            j, step = (i, 1) if active[i] else (i + 1, -1)
            keys[j + step * 6] = hand[j] - m.root[j] + 2.48 * (hand[j] - hand[j - step])
        for j in [0, *range(start + 34, len(f), 34)]:
            if j in keys:
                continue
            keys[j] = guard[j] - m.root[j] if min(abs(f[active] - j)) > 27 else [pos_x, 0.461 * s, 0.163]
        m.hands[:, k] = m.root + curve(f, *((i, *keys[i]) for i in sorted(keys)))
        m.directions[:, k] = unit(m.hands[:, k] - m.root - [0.013, 0.214 * s, 0.401])
    return m


def sample(name):
    m = make(name)
    data = m.pose()
    if hasattr(m, "turn"):
        data["joints"] = m.root[:, None] + rotate(data["joints"] - m.root[:, None], m.turn[:, None])
        data["ball_pos"] = m.root + rotate(m.ball - m.root, m.turn)
    if hasattr(m, "rim"):
        data["rim_center"] = m.rim
    return data, m.events


def build(out):
    missing = (set(ACTION_MAP) | set(MOVE_LABELS)) - ACTIONS.keys()
    if missing:
        raise ValueError(f"Missing motion recipes for {sorted(missing)}")
    out.mkdir(parents=True, exist_ok=True)
    manifest = {
        "source": "synthetic",
        "version": 3,
        "fps": FPS,
        "units": "m",
        "height_m": BODY.height,
        "registered_actions": list(ACTION_MAP),
        "locomotion": LOCOMOTION,
        "clips": [],
    }
    for name, group in ACTIONS.items():
        data, events = sample(name)
        for mirrored in (False, True):
            result = mirror(data) if mirrored else data
            if mirrored and "rim_center" in data:
                result["rim_center"] = data["rim_center"] * [1, -1, 1]
            filename = name + ("_mirrored" if mirrored else "") + ".npz"
            np.savez_compressed(out / filename, **result, action=name, source="synthetic", mirrored=mirrored)
            entry = {
                "action": name,
                "group": group,
                "mirrored": mirrored,
                "file": filename,
                "frames": len(data["time_s"]),
                "events": events,
                "basis": V2.get(name, "v3"),
            }
            manifest["clips"].append(entry)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Wrote {len(manifest['clips'])} clips to {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("datasets/synthetic_motion_v3"))
    build(parser.parse_args().out)
