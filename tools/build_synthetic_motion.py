"""Author a standalone basketball motion library from poses, IK and projectile motion.

Run from the repository root with python -m tools.build_synthetic_motion.
See docs/MOTION_DATASET.md for visual references. Generation uses no external motion data.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicHermiteSpline, PchipInterpolator
from scipy.ndimage import distance_transform_edt

from sim2rim.core.geom import G, unit
from sim2rim.core.skeleton import JOINTS, Body, J, PoseParams, arm_ik, assemble

FPS = 120
RADIUS = 0.1194
BODY = Body(1.94)
SIDES = ("l", "r")
ACTIONS = (
    "chest_pass",
    "bounce_pass",
    "catch",
    "pump_fake",
    "set_shot",
    "jump_shot",
    "layup",
    "pound_dribble",
    "crossover",
    "defensive_slide",
)


def curve(frames, *keys):
    """Shape-preserving interpolation of (frame, value...) keys with held endpoints."""
    key = np.array(keys, dtype=float)
    return PchipInterpolator(key[:, 0], key[:, 1:])(np.clip(frames, key[0, 0], key[-1, 0]))


def ease(frames, start, stop):
    u = np.clip((frames - start) / (stop - start), 0, 1)
    return u * u * (3 - 2 * u)


def blend(a, b, weight):
    return a + (b - a) * weight[:, None]


def flight(start, velocity, seconds):
    path = start + seconds[:, None] * np.asarray(velocity)
    path[:, 2] -= 0.5 * G * seconds**2
    return path


def reach(shoulder, target, pole):
    """Slow extension before the arm straightens so the elbow never snaps into lockout."""
    arm = target - shoulder
    length = np.linalg.norm(arm)
    limit = (BODY.upper_arm + BODY.forearm) * 0.993
    soft = 0.03
    if length > limit - soft:
        length_out = limit - soft * np.exp(-(length - limit + soft) / soft)
        target = shoulder + arm * (length_out / length)
    return arm_ik(shoulder, target, BODY.upper_arm, BODY.forearm, pole)


def launch(ball, frame, velocity, bounce=None):
    """Match the last part of the push to the outgoing velocity, then integrate free flight."""
    i = frame - 8
    ball[i:frame] = CubicHermiteSpline([i, frame], ball[[i, frame]], [ball[i] - ball[i - 1], np.array(velocity) / FPS])(np.arange(i, frame))
    ball[frame:] = flight(ball[frame], velocity, np.arange(len(ball) - frame) / FPS)
    if bounce is not None:
        rebound = np.array(velocity, float)
        rebound[2] = -(velocity[2] - G * (bounce - frame) / FPS) * 0.80
        ball[bounce:] = flight(ball[bounce], rebound, np.arange(len(ball) - bounce) / FPS)


class Motion:
    def __init__(self, last):
        self.f = np.arange(last + 1)
        self.root = np.zeros((last + 1, 3))
        self.lean = np.full(last + 1, 0.16)
        self.twist = np.zeros(last + 1)
        self.sway = np.zeros(last + 1)
        self.gaze = np.zeros(last + 1)
        self.pitch = np.zeros((last + 1, 2))
        self.ankles = np.tile([[-0.06, 0.21, BODY.ankle_h], [0.06, -0.21, BODY.ankle_h]], (last + 1, 1, 1))
        self.ball = None
        self.hands = np.zeros_like(self.ankles)
        self.directions = np.zeros_like(self.ankles)
        self.contact = np.zeros((last + 1, 2), bool)
        self.events = {}

    def step(self, side, start, stop, dx, dy, height):
        """Move one foot between stationary plants. Leave horizontal speed zero at both ends."""
        u = np.clip((self.f - start) / (stop - start), 0, 1)
        self.ankles[:, side, :2] += ease(u, 0, 1)[:, None] * np.array([dx, dy])
        self.ankles[:, side, 2] += height * np.sin(np.pi * u) ** 2
        self.pitch[:, side] += 0.19 * np.sin(np.pi * u) ** 2 * np.cos(np.pi * u)

    def pose(self):
        # Endpoints are hand landmarks. Keep the wrist one anatomical hand length behind each.
        poses = []
        free = np.stack(
            [ease(distance_transform_edt(~held), 0, 14) if held.any() else np.ones(len(self.f)) for held in self.contact.T], axis=1
        )
        for i in self.f:
            params = PoseParams(
                self.root[i],
                0.0,
                lean=self.lean[i],
                twist=self.twist[i],
                side_lean=self.sway[i],
                pelvis_rot=0.32 * self.twist[i],
                head_pitch=self.lean[i] + self.gaze[i],
                l_heel_lift=self.pitch[i, 0],
                r_heel_lift=self.pitch[i, 1],
                head_yaw=-self.twist[i],
                l_ankle=self.ankles[i, 0],
                r_ankle=self.ankles[i, 1],
            )
            joints = assemble(BODY, params)
            for k, side in enumerate(SIDES):
                direction = unit(self.directions[i, k])
                target = self.hands[i, k] - BODY.hand * direction
                shoulder = joints[J[side + "_shoulder"]]
                # Keep elbows below the ball through the lift, then bring them forward.
                lift = ease(target[2] - shoulder[2], -0.35, 0.42)
                pole = np.array([-0.85 + 1.17 * lift, (0.42 if k == 0 else -0.42), -0.55 - 0.5 * lift])
                elbow, wrist = reach(shoulder, target, pole)
                direction = unit(direction + 0.31 * unit(wrist - elbow))
                target = self.hands[i, k] - BODY.hand * direction
                elbow, wrist = reach(shoulder, target, pole)
                # Let the hand follow the forearm through recovery. Keep some wrist flexion
                # for the follow-through and keep the hand landmark fixed during a grip.
                direction = unit(direction + 0.85 * free[i, k] * unit(wrist - elbow))
                joints[J[side + "_elbow"]] = elbow
                joints[J[side + "_wrist"]] = wrist
                joints[J[side + "_hand"]] = wrist + BODY.hand * direction
            poses.append(joints)
        joints = np.stack(poses)
        feet = self.ankles[:, :, 2] <= BODY.ankle_h + 1e-6
        result = {
            "joints": joints,
            "foot_contact": feet,
            "hand_contact": self.contact,
            "time_s": self.f / FPS,
            "joint_names": np.array(JOINTS),
            "fps": FPS,
        }
        if self.ball is not None:
            result.update(ball_pos=self.ball, ball_radius=RADIUS)
        return result


def pass_or_catch(action):
    catch = action == "catch"
    m = Motion(144 if catch else 138)
    f = m.f
    if catch:
        # Meet a high pass in stride, then load the front foot and lower the ball.
        m.root[:] = curve(
            f,
            (0, -0.46, 0.015, 0.92),
            (24, -0.205, -0.028, 0.98),
            (42, 0.02, -0.04, 0.99),
            (62, 0.207, 0.01, 0.923),
            (84, 0.31, 0.061, 0.866),
            (110, 0.345, 0.015, 0.922),
            (144, 0.337, 0, 0.96),
        )
        m.ankles[:, :, 0] = [-0.64, -0.18]
        m.step(0, 6, 58, 1.10, -0.04, 0.19)
        m.step(1, 53, 98, 0.44, 0.02, 0.09)
        m.lean = curve(f, (0, 0.21), (41, 0.10), (78, 0.27), (137, 0.137))[:, 0]
        m.twist = curve(f, (0, -0.11), (37, 0.08), (75, 0.155), (122, 0.03))[:, 0]
        m.gaze = 0.14 * (1 - ease(f, 28, 62))
        ball = m.root + curve(
            f,
            (42, 0.68, 0.045, 0.835),
            (56, 0.428, 0.015, 0.57),
            (80, 0.48, -0.11, 0.237),
            (101, 0.45, -0.105, 0.27),
            (141, 0.43, -0.045, 0.42),
        )
        incoming = np.array([-4.7, -0.32, -1.48])
        ball[:42] = flight(ball[42], incoming, (f[:42] - 42) / FPS)
        ball[42:56] = CubicHermiteSpline([42, 56], ball[[42, 56]], [incoming / FPS, ball[57] - ball[56]])(f[42:56])
        m.events = {"catch": 42, "step_plant": 58, "gather": 80}
        m.contact[42:] = True
    else:
        # Load the rear leg, then step toward the receiver through arm extension.
        m.root[:] = curve(
            f,
            (0, -0.03, 0, 0.96),
            (32, -0.07, -0.064, 0.91),
            (56, 0.085, -0.02, 0.936),
            (75, 0.208, 0.046, 0.985),
            (94, 0.235, 0.06, 0.956),
            (138, 0.18, 0.015, 0.968),
        )
        m.twist = curve(f, (0, 0.04), (34, 0.145), (69, -0.06), (95, -0.08), (138, 0))[:, 0]
        m.step(0, 30, 64, 0.46, -0.04, 0.102)
        m.events["step_plant"] = 64
        m.lean += 0.10 * ease(f, 37, 70) - 0.11 * ease(f, 78, 120)
        bounce = action == "bounce_pass"
        ball = m.root + curve(
            f, (0, 0.46, 0, 0.43), (35, 0.37, 0, 0.32), (51, 0.48, 0, 0.46), (70, 0.785 if bounce else 0.85, 0, 0.235 if bounce else 0.53)
        )
        m.events["release"] = 70
        if bounce:
            dt = 38 / FPS
            vz = (RADIUS - ball[70, 2]) / dt + 0.5 * G * dt
            launch(ball, 70, [6.4, 0, vz], bounce=108)
            m.events["bounce"] = 108
        else:
            launch(ball, 70, [7.5, 0, 1.55])
        m.contact[:71] = True
    m.ball = ball
    for k, s in enumerate((1, -1)):
        grip = ball + RADIUS * unit(np.array([-0.57, 0.82 * s, 0.0]))
        m.directions[:, k] = [1, -0.34 * s, 0.0]
        if catch:
            m.directions[:, k] = curve(
                f,
                (0, 1, -0.35 * s, 0.135),
                (37, 0.7, -0.25 * s, 0.74),
                (55, 0.62, -0.25 * s, 0.785),
                (81, 0.98, -0.35 * s, -0.07),
                (121, 0.91, -0.36 * s, 0.24),
            )
            grip[:42] = m.root[:42] + curve(
                f[:42],
                (0, 0.40, 0.30 * s, 0.32),
                (25, 0.52, 0.21 * s, 0.66),
                (36, 0.692, 0.154 * s + 0.045, 0.863),
                (42, *(grip[42] - m.root[42])),
            )
            grip[36:42] = CubicHermiteSpline([36, 42], grip[[36, 42]], [grip[36] - grip[35], 0.86 * (grip[43] - grip[42])])(f[36:42])
        else:
            grip[71:] = m.root[71:] + curve(
                f[71:],
                (70, *(grip[70] - m.root[70])),
                (80, 0.817 if bounce else 0.87, 0.18 * s, 0.187 if bounce else 0.54),
                (101, 0.67, 0.29 * s, 0.27),
                (135, 0.36, 0.29 * s, 0.13),
            )
            grip[71:78] = CubicHermiteSpline([70, 78], grip[[70, 78]], [0.91 * (grip[70] - grip[69]), grip[79] - grip[78]])(f[71:78])
            m.directions[:, k] = curve(
                f, (55, 1, -0.34 * s, 0), (70, 1, -0.25 * s, -0.31 if bounce else 0), (82, 0.82, 0.38 * s, -0.61), (132, 0.45, 0, -0.89)
            )
        m.hands[:, k] = grip
    return m


def airborne(m, takeoff, landing, height, bottom, drift):
    """Continue through takeoff and absorb the landing without easing to a stop in midair."""
    f = m.f
    duration = (landing - takeoff) / FPS
    t = np.clip((f - takeoff) / FPS, 0, duration)
    rise = 0.5 * G * t * (duration - t)
    speed = G * duration / (2 * FPS)
    recover = landing + 23
    m.root[:, 2] = curve(f, (0, 0.961), (bottom, 0.866), (takeoff, height), (landing, height), (recover, 0.886), (186, 0.969))[:, 0]
    for a, b, v0, v1 in ((bottom, takeoff, 0, speed), (landing, recover, -speed, 0)):
        m.root[a:b, 2] = CubicHermiteSpline([a, b], m.root[[a, b], 2], [v0, v1])(f[a:b])
    m.root[:, 2] += rise
    # The feet trail the pelvis briefly at takeoff. Ease the ankles away from
    # their plant instead of giving them full vertical speed on the first tick.
    edge = np.clip(np.minimum(f - takeoff, landing - f), 0, 5) / 5
    m.ankles[:, :, 2] += (rise * (1 - (1 - edge) ** 2))[:, None]
    m.root[takeoff : landing + 1, 0] = m.root[takeoff, 0] + drift * t[takeoff : landing + 1]
    m.events = {"takeoff": takeoff, "landing": landing}


def running_finish(m):
    f = m.f
    m.root[:, 0] = curve(f, (0, -1.57), (40, -0.65), (70, 0), (130, 1.26), (152, 1.51), (186, 1.57))[:, 0]
    airborne(m, 70, 130, 1.029, 44, 2.52)
    m.twist = curve(f, (0, -0.14), (34, 0.21), (65, 0.058), (98, 0.14), (130, -0.12), (171, 0.02))[:, 0]
    m.lean = curve(f, (0, 0.245), (38, 0.30), (71, 0.12), (98, 0.036), (128, 0.1), (151, 0.26), (186, 0.12))[:, 0]
    m.sway = curve(f, (0, -0.06), (50, 0.054), (88, -0.072), (140, 0.05), (186, 0))[:, 0]
    # The left foot drives off, with the opposite knee rising through the finish.
    m.ankles[:, 0, :2] = curve(
        f, (0, -1.84, 0.14), (13, -1.50, 0.14), (40, -0.124, 0.13), (70, -0.124, 0.13), (130, 1.35, 0.14), (186, 1.35, 0.14)
    )
    m.ankles[:, 1, :2] = curve(f, (0, -1.30, -0.14), (30, -1.30, -0.14), (91, 0.66, -0.13), (145, 1.76, -0.14), (186, 1.76, -0.14))
    m.ankles[:, 0, 2] += curve(f, (0, 0.104), (21, 0.21), (40, 0), (70, 0), (98, 0.154), (130, 0))[:, 0]
    m.ankles[:, 1, 2] += curve(f, (30, 0), (56, 0.352), (89, 0.49), (116, 0.29), (145, 0))[:, 0]
    m.pitch[:, 0] = curve(f, (0, 0.3), (29, -0.09), (40, 0), (70, 0), (88, 0.63), (111, 0.31), (130, 0))[:, 0]
    m.pitch[:, 1] = curve(f, (30, 0), (50, 0.59), (90, 0.17), (114, 0.21), (145, 0))[:, 0]


def jumper(m):
    f = m.f
    # A small retreat and split landing. The trailing foot balances the torso.
    m.root[:, 0] = curve(f, (0, 0.08), (47, 0.046), (81, -0.035), (131, -0.235), (155, -0.301), (186, -0.25))[:, 0]
    airborne(m, 81, 131, 1.032, 54, -0.48)
    m.lean = curve(f, (0, 0.16), (47, 0.253), (81, 0.032), (109, -0.132), (131, -0.144), (158, 0.105), (186, 0.09))[:, 0]
    m.ankles[:, 0, 0] -= 0.231 * ease(f, 81, 131)
    m.ankles[:, 1, 0] += curve(f, (81, 0), (111, 0.066), (144, -0.18))[:, 0]
    m.ankles[:, 0, 2] += curve(f, (81, 0), (107, 0.067), (131, 0))[:, 0]
    m.ankles[:, 1, 2] += curve(f, (81, 0), (111, 0.132), (126, 0.126), (144, 0))[:, 0]
    m.pitch[:, 0] = curve(f, (81, 0), (98, 0.422), (131, 0))[:, 0]
    m.pitch[:, 1] = curve(f, (81, 0), (95, 0.29), (126, -0.26), (144, 0))[:, 0]


def shoot(action):
    m = Motion(186)
    f = m.f
    layup, fake = action == "layup", action == "pump_fake"
    m.twist = curve(f, (0, 0.09), (46, 0.16), (89, 0.06), (145, 0.135), (186, 0.08))[:, 0]
    m.gaze = curve(f, (0, 0.104), (51, 0.185), (100, 0.27), (149, 0.2), (186, 0.085))[:, 0]
    if layup:
        running_finish(m)
    elif action == "jump_shot":
        jumper(m)
    else:
        # The set shot and fake begin with the same load and sight line.
        m.lean = curve(f, (0, 0.13), (40, 0.23), (75, 0.035), (124, 0.07), (168, 0.14))[:, 0]
        m.root[:, 0] = curve(f, (0, 0), (36, -0.057), (83, 0.065), (146, 0.013))[:, 0]
        m.root[:, 2] = curve(f, (0, 0.96), (40, 0.88), (83, 1.052), (125, 1.036), (180, 0.97))[:, 0]
        if fake:
            amount = ease(f, 61, 102)
            m.root[:, 2] -= 0.155 * amount * (1 - ease(f, 121, 177))
            m.lean += 0.17 * amount * (1 - ease(f, 128, 180))
            m.twist += 0.21 * ease(f, 77, 116) * (1 - ease(f, 119, 185))
            m.sway = -0.073 * ease(f, 77, 116) * (1 - ease(f, 119, 185))
    release = 94 if "takeoff" in m.events else 84
    lift = [(0, 0.48, -0.03, 0.34), (37, 0.49, -0.09, 0.27), (60, 0.45, -0.12, 0.67)]
    if layup:
        lift = [(0, 0.45, -0.15, 0.29), (35, 0.474, -0.178, 0.34), (59, 0.43, -0.11, 0.52), (75, 0.46, -0.13, 0.78)]
    elif action == "jump_shot":
        lift = [(0, 0.49, -0.04, 0.34), (42, 0.52, -0.1, 0.25), (57, 0.461, -0.13, 0.42), (71, 0.389, -0.138, 0.855)]
    if fake:
        m.ball = m.root + curve(
            f,
            *lift,
            (74, 0.373, -0.137, 0.918),
            (79, 0.36, -0.144, 0.944),
            (110, 0.5, -0.214, 0.278),
            (126, 0.51, -0.19, 0.248),
            (182, 0.44, -0.05, 0.42),
        )
        m.events = {"fake_peak": 79}
        m.contact[:] = True
    else:
        m.ball = m.root + curve(f, *lift, (release - 12, 0.357, -0.166, 0.985), (release, 0.489 if layup else 0.413, -0.18, 1.209))
        launch(m.ball, release, [3.35, 0.13, 4.02] if layup else [5.05, 0.12, 6.0])
        m.events.update(guide_off=release - (23 if layup else 8), release=release)
        m.contact[: release + 1, 1] = True
        m.contact[: m.events["guide_off"] + 1, 0] = True
    for k, s in enumerate((1, -1)):
        # The shooting palm rolls under the ball while the guide hand stays on its side.
        if k:
            normal = curve(
                f, (0, -0.45, -0.81, -0.36), (38, -0.56, -0.61, -0.56), (69, -0.51, -0.21, -0.83), (release, -0.46, -0.13, -0.88)
            )
        else:
            normal = curve(f, (0, -0.4, 0.9, -0.12), (69, -0.21, 0.97, -0.075))
        grip = m.ball + RADIUS * unit(normal)
        direction = curve(f, (0, 1, -0.25 * s, 0.1), (60, 0.93, -0.2 * s, 0.35), (release, 0.64, -0.08 * s, 0.77))
        if not fake:
            end = release if k else m.events["guide_off"]
            first = grip[end] - m.root[end]
            if k:
                # Let the wrist continue rising, then flex and hold before lowering the arm.
                keys = [(end + 7, 0.49, -0.193, 1.15), (end + 21, 0.493, -0.2, 1.065), (133, 0.50, -0.219, 0.97), (157, 0.57, -0.25, 0.56)]
                direction = blend(direction, np.array([0.76, 0.025, -0.66]), ease(f, end, end + 15))
            else:
                keys = [
                    (end + 13, 0.42, 0.204, 0.74 if layup else 1.015),
                    (122, 0.392, 0.388, 0.31 if layup else 0.762),
                    (150, 0.441, 0.346, 0.36),
                ]
                direction = blend(direction, np.array([0.71, 0.21, 0.7]), ease(f, end, end + 12))
                direction = blend(direction, np.array([0.78, 0.18, -0.41]), ease(f, end + 17, 148))
            grip[end + 1 :] = m.root[end + 1 :] + curve(f[end + 1 :], (end, *first), *keys, (186, 0.32, 0.29 * s, 0.13))
            grip[end + 1 : end + 7] = CubicHermiteSpline(
                [end, end + 7], grip[[end, end + 7]], [0.86 * (grip[end] - grip[end - 1]), grip[end + 8] - grip[end + 7]]
            )(f[end + 1 : end + 7])
        m.hands[:, k], m.directions[:, k] = grip, direction
    return m


def dribble(cross):
    m = Motion(144)
    f = m.f
    m.ankles[:, :, 1] *= 1.36
    if cross:
        # Load outside the planted foot, then change direction as the ball crosses.
        m.root[:] = curve(
            f,
            (0, 0, -0.128, 0.902),
            (25, -0.038, -0.157, 0.846),
            (56, 0.038, 0.072, 0.87),
            (77, 0.04, 0.161, 0.918),
            (100, -0.011, 0.13, 0.827),
            (134, 0.031, -0.136, 0.873),
            (144, 0.043, -0.15, 0.901),
        )
        m.twist = curve(f, (0, -0.16), (18, -0.225), (51, 0.085), (79, 0.23), (120, -0.066), (144, -0.19))[:, 0]
        m.sway = curve(f, (0, -0.105), (22, -0.117), (61, 0.079), (94, 0.129), (134, -0.085))[:, 0]
        m.step(0, 18, 50, 0.164, 0.106, 0.062)
        m.step(1, 82, 116, 0.186, -0.074, 0.076)
    else:
        m.root[:, 1] = -0.055
        m.root[:, 2] = curve(f, (0, 0.934), (27, 0.889), (66, 0.928), (96, 0.864), (138, 0.921))[:, 0]
        m.twist = -0.086 - 0.043 * np.sin(2 * np.pi * f / 72)
        m.sway[:] = -0.047
    m.lean = 0.26 + (0.93 - m.root[:, 2]) * 0.88
    m.ball = np.zeros_like(m.root)
    # Vary timing and height while keeping the horizontal velocity continuous at impact.
    lane = 0.405 if cross else 0.427
    peaks = [0.971, 0.912, 0.962] if cross else [1.079, 0.994, 1.035]
    beats = ((0, 15, 32, 53, 68), (68, 85, 104, 127, 144))
    for i, (a, b, c, d, e) in enumerate(beats):
        source, dest = (1 - i, i) if cross else (1, 1)
        start = np.array([0.539, lane * (1 - 2 * source), peaks[i]])
        stop = np.array([0.539, lane * (1 - 2 * dest), peaks[i + 1]])
        speed = (stop[1] - start[1]) * FPS / ((d - b) + 0.5 * (b - a + e - d))
        down, up = (c - b) / FPS, (d - c) / FPS
        z = min(start[2], stop[2]) - 0.117
        v0 = [0, speed, (RADIUS - z) / down + G * down / 2]
        v1 = [0, speed, (z - RADIUS) / up + G * up / 2]
        push = [start[0], start[1] + 0.5 * speed * (b - a) / FPS, z]
        impact = [start[0], push[1] + speed * down, RADIUS]
        m.ball[a:b] = CubicHermiteSpline([a, b], [start, push], [[0, 0, 0], np.array(v0) / FPS])(f[a:b])
        m.ball[b:c] = flight(push, v0, (f[b:c] - b) / FPS)
        m.ball[c : d + 1] = flight(impact, v1, (f[c : d + 1] - c) / FPS)
        m.ball[d : e + 1] = CubicHermiteSpline([d, e], [m.ball[d], stop], [[0, speed / FPS, (v1[2] - G * up) / FPS], [0, 0, 0]])(
            f[d : e + 1]
        )
        m.contact[a : b + 1, source] = m.contact[d : e + 1, dest] = True
        m.events.update({f"push_{i + 1}": b, f"bounce_{i + 1}": c, f"receive_{i + 1}": d})
    for k, s in enumerate((1, -1)):
        held = m.contact[:, k]
        # Roll the wrist down on the push and open it before the return.
        flexion = np.zeros(len(f))
        for a, b, c, d, e in beats:
            if held[b]:
                flexion += ease(f, a, b + 4) * (1 - ease(f, b + 4, c + 7))
        m.directions[:, k] = blend(np.array([0.97, -0.24 * s, -0.06]), np.array([0.53, -0.21 * s, -0.82]), flexion)
        guard = m.root + [0.477, 0.438 * s, 0.35]
        guard[:, 2] += 0.044 * np.sin(f * 0.074)
        if not held.any():
            m.hands[:, k] = guard
            m.directions[:, k] = [0.86, 0.43 * s, 0.26]
            continue
        hand = m.ball + RADIUS * unit(np.array([-0.085, 0.235 * s if cross else 0.075 * s, 1.0]))
        keys = {i: hand[i] for i in f[held]}
        for i in np.flatnonzero(held[:-1] != held[1:]):
            j, step = (i, 1) if held[i] else (i + 1, -1)
            keys[j + step * 6] = hand[j] + 2.5 * (hand[j] - hand[j - step])
        for i in (0, 32, 68, 104, 144):
            if not held[i]:
                keys[i] = guard[i] if np.min(abs(f[held] - i)) > 30 else [0.504, lane * s, 0.982]
        m.hands[:, k] = curve(f, *((i, *keys[i]) for i in sorted(keys)))
    return m


def slide():
    m = Motion(168)
    f = m.f
    # Three short pushes with a trailing foot recovery. Maintain a wide base.
    m.ankles[:, :, 1] *= 1.35
    m.root[:, 2] = 0.846
    m.lean[:] = 0.274
    m.twist = curve(f, (0, 0.08), (65, 0.175), (121, 0.116), (168, 0.203))[:, 0]
    m.sway = curve(f, (0, 0.026), (21, 0.116), (97, 0.065), (142, -0.03), (168, 0.01))[:, 0]
    for i, (a, b, c, distance) in enumerate(((0, 29, 52, 0.424), (52, 77, 103, 0.475), (103, 132, 163, 0.358))):
        m.root[:, 1] += distance * ease(f, a - 8, c + 6)
        m.root[:, 2] += 0.035 * np.sin(np.pi * np.clip((f - a) / (c - a), 0, 1)) ** 2
        m.step(0, a, b, 0, distance, 0.067)
        m.step(1, b, c, 0, distance, 0.052)
        m.events.update({f"plant_{2 * i + 1}": b, f"plant_{2 * i + 2}": c})
    m.hands[:, 0] = m.root + curve(
        f, (0, 0.397, 0.769, 0.411), (70, 0.508, 0.657, 0.579), (138, 0.366, 0.793, 0.46), (168, 0.34, 0.792, 0.399)
    )
    m.hands[:, 1] = m.root + curve(
        f, (0, 0.426, -0.663, 0.749), (91, 0.509, -0.54, 0.62), (135, 0.399, -0.481, 0.869), (168, 0.333, -0.459, 1.01)
    )
    m.directions[:, 0] = [0.36, 0.88, -0.22]
    m.directions[:, 1] = [0.392, -0.61, 0.68]
    return m


def generate(action):
    if action in ("chest_pass", "bounce_pass", "catch"):
        return pass_or_catch(action)
    if action in ("pump_fake", "set_shot", "jump_shot", "layup"):
        return shoot(action)
    if action in ("pound_dribble", "crossover"):
        return dribble(action == "crossover")
    if action == "defensive_slide":
        return slide()
    raise ValueError(action)


def mirror(clip):
    swap = [J[("r_" if name.startswith("l_") else "l_") + name[2:]] if name.startswith(("l_", "r_")) else J[name] for name in JOINTS]
    flip = [1.0, -1.0, 1.0]
    result = dict(
        clip, joints=clip["joints"][:, swap] * flip, foot_contact=clip["foot_contact"][:, ::-1], hand_contact=clip["hand_contact"][:, ::-1]
    )
    if "ball_pos" in clip:
        result["ball_pos"] = clip["ball_pos"] * flip
    return result


def build(out):
    out.mkdir(parents=True, exist_ok=True)
    manifest = {"source": "synthetic", "version": 2, "fps": FPS, "units": "m", "height_m": BODY.height, "clips": []}
    for action in ACTIONS:
        motion = generate(action)
        original = motion.pose()
        for mirrored, data in ((False, original), (True, mirror(original))):
            filename = action + ("_mirrored" if mirrored else "") + ".npz"
            np.savez_compressed(out / filename, **data, action=action, source="synthetic", mirrored=mirrored)
            manifest["clips"].append(
                {"file": filename, "action": action, "mirrored": mirrored, "frames": len(motion.f), "events": motion.events}
            )
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Wrote {len(manifest['clips'])} clips to {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("datasets/synthetic_motion_v2"))
    build(parser.parse_args().out)
