"""Canonical 29-joint skeleton, anthropometric body model, IK, and pose assembly."""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .geom import rot_axis, rot_z, unit

JOINTS = [
    "pelvis", "spine", "chest", "neck", "head", "head_top", "nose",
    "l_eye", "r_eye", "l_ear", "r_ear",
    "l_shoulder", "r_shoulder", "l_elbow", "r_elbow", "l_wrist", "r_wrist", "l_hand", "r_hand",
    "l_hip", "r_hip", "l_knee", "r_knee", "l_ankle", "r_ankle", "l_heel", "r_heel", "l_toe", "r_toe",
]
J = {n: i for i, n in enumerate(JOINTS)}
NJ = len(JOINTS)

COCO17 = ["nose", "l_eye", "r_eye", "l_ear", "r_ear", "l_shoulder", "r_shoulder", "l_elbow", "r_elbow",
          "l_wrist", "r_wrist", "l_hip", "r_hip", "l_knee", "r_knee", "l_ankle", "r_ankle"]
COCO17_NAMES = ["nose", "left_eye", "right_eye", "left_ear", "right_ear", "left_shoulder", "right_shoulder",
                "left_elbow", "right_elbow", "left_wrist", "right_wrist", "left_hip", "right_hip",
                "left_knee", "right_knee", "left_ankle", "right_ankle"]
COCO17_SKELETON = [[16, 14], [14, 12], [17, 15], [15, 13], [12, 13], [6, 12], [7, 13], [6, 7], [6, 8],
                   [7, 9], [8, 10], [9, 11], [2, 3], [1, 2], [1, 3], [2, 4], [3, 5], [4, 6], [5, 7]]
COCO17_FLIP = [0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15]
COCO17_IDX = [J[n] for n in COCO17]

HALPE26 = COCO17 + ["head_top", "neck", "pelvis", "l_toe", "r_toe", "l_toe", "r_toe", "l_heel", "r_heel"]
HALPE26_NAMES = COCO17_NAMES + ["head", "neck", "hip", "left_big_toe", "right_big_toe", "left_small_toe",
                                "right_small_toe", "left_heel", "right_heel"]
HALPE26_IDX = [J[n] for n in HALPE26]

BONES = [
    ("pelvis", "spine"), ("spine", "chest"), ("chest", "neck"), ("neck", "head"), ("head", "head_top"),
    ("chest", "l_shoulder"), ("l_shoulder", "l_elbow"), ("l_elbow", "l_wrist"), ("l_wrist", "l_hand"),
    ("chest", "r_shoulder"), ("r_shoulder", "r_elbow"), ("r_elbow", "r_wrist"), ("r_wrist", "r_hand"),
    ("pelvis", "l_hip"), ("l_hip", "l_knee"), ("l_knee", "l_ankle"), ("l_ankle", "l_toe"),
    ("pelvis", "r_hip"), ("r_hip", "r_knee"), ("r_knee", "r_ankle"), ("r_ankle", "r_toe"),
]

ANKLE_H_FRAC = 0.039
SOLE_CLEARANCE_FRAC = 0.15


@dataclass
class Body:
    """Anthropometric body (Drillis & Contini ratios matched to MakeHuman athletes)."""
    height: float = 2.0
    build: float = 1.0

    def __post_init__(self):
        H, b = self.height, self.build
        self.hip_h = 0.555 * H
        self.knee_h = 0.285 * H
        self.ankle_h = ANKLE_H_FRAC * H
        self.thigh = self.hip_h - self.knee_h
        self.shank = self.knee_h - self.ankle_h
        self.hip_half = 0.054 * H * b
        self.spine_len = 0.090 * H
        self.chest_len = 0.110 * H
        self.neck_len = 0.095 * H
        self.head_len = 0.080 * H
        self.head_top = 0.065 * H
        self.shoulder_half = 0.114 * H * b
        self.shoulder_drop = 0.020 * H
        self.upper_arm = 0.176 * H
        self.forearm = 0.146 * H
        self.hand = 0.060 * H
        self.foot_fwd = 0.105 * H
        self.foot_back = 0.030 * H
        self.reach = (self.hip_h + self.spine_len + self.chest_len + self.neck_len - self.shoulder_drop
                      + self.upper_arm + self.forearm + self.hand)

    @property
    def leg_len(self) -> float:
        return self.thigh + self.shank


def two_bone_ik(root, target, l1, l2, pole, *, max_extension=0.9995):
    """Return (mid, end) joint positions for a 2-bone chain root->mid->end reaching for target."""
    rx, ry, rz = float(root[0]), float(root[1]), float(root[2])
    dx, dy, dz = float(target[0]) - rx, float(target[1]) - ry, float(target[2]) - rz
    dist = math.sqrt(dx * dx + dy * dy + dz * dz)
    dmin = abs(l1 - l2) + 1e-4
    dmax = (l1 + l2) * max_extension
    dist_c = dmin if dist < dmin else (dmax if dist > dmax else dist)
    if dist > 1e-9:
        inv_d = 1.0 / dist
        ux, uy, uz = dx * inv_d, dy * inv_d, dz * inv_d
    else:
        ux, uy, uz = 0.0, 0.0, -1.0
    end_x, end_y, end_z = rx + ux * dist_c, ry + uy * dist_c, rz + uz * dist_c
    a = (l1 * l1 - l2 * l2 + dist_c * dist_c) / (2.0 * dist_c)
    h_sq = l1 * l1 - a * a
    h = math.sqrt(h_sq) if h_sq > 0.0 else 0.0
    px, py, pz = float(pole[0]), float(pole[1]), float(pole[2])
    dot = px * ux + py * uy + pz * uz
    px -= ux * dot
    py -= uy * dot
    pz -= uz * dot
    pn = math.sqrt(px * px + py * py + pz * pz)
    if pn < 1e-6:
        if abs(uz) < 0.9:
            px, py, pz = -ux * uz, -uy * uz, 1.0 - uz * uz
        else:
            px, py, pz = 1.0 - ux * ux, -uy * ux, -uz * ux
        pn = math.sqrt(px * px + py * py + pz * pz)
    inv_p = h / pn
    mid = np.array([rx + ux * a + px * inv_p, ry + uy * a + py * inv_p, rz + uz * a + pz * inv_p])
    end = np.array([end_x, end_y, end_z])
    return mid, end


def arm_ik(shoulder, target, upper, forearm, pole):
    """Leave a small elbow bend even at maximum reach (~167 degrees)."""
    return two_bone_ik(shoulder, target, upper, forearm, pole, max_extension=0.993)


@dataclass
class PoseParams:
    """Per-frame high level pose description produced by the motion module."""
    root: np.ndarray
    yaw: float
    lean: float = 0.0
    side_lean: float = 0.0
    twist: float = 0.0
    pelvis_rot: float = 0.0
    head_yaw: float = 0.0
    head_pitch: float = 0.0
    l_ankle: np.ndarray = None
    r_ankle: np.ndarray = None
    l_foot_yaw: float = None
    r_foot_yaw: float = None
    l_heel_lift: float = 0.0
    r_heel_lift: float = 0.0
    l_wrist: np.ndarray = None
    r_wrist: np.ndarray = None
    l_hand_dir: np.ndarray = None
    r_hand_dir: np.ndarray = None
    seated: float = 0.0


def foot_rest(body: Body, part: str):
    if part == "toe":
        return body.foot_fwd, -0.8 * body.ankle_h
    return -body.foot_back, -0.85 * body.ankle_h


def ankle_pivot_offset(body: Body, lift: float):
    x, z = foot_rest(body, "toe" if lift > 0 else "heel")
    cl, sl = math.cos(lift), math.sin(lift)
    return x - (x * cl + z * sl), z - (-x * sl + z * cl)


_J_PELVIS, _J_SPINE, _J_CHEST, _J_NECK, _J_HEAD, _J_HEAD_TOP, _J_NOSE = (
    J["pelvis"], J["spine"], J["chest"], J["neck"], J["head"], J["head_top"], J["nose"]
)
_J_L_EYE, _J_R_EYE, _J_L_EAR, _J_R_EAR = J["l_eye"], J["r_eye"], J["l_ear"], J["r_ear"]
_J_L_SH, _J_R_SH, _J_L_ELB, _J_R_ELB = J["l_shoulder"], J["r_shoulder"], J["l_elbow"], J["r_elbow"]
_J_L_WR, _J_R_WR, _J_L_HND, _J_R_HND = J["l_wrist"], J["r_wrist"], J["l_hand"], J["r_hand"]
_J_L_HIP, _J_R_HIP, _J_L_KNEE, _J_R_KNEE = J["l_hip"], J["r_hip"], J["l_knee"], J["r_knee"]
_J_L_ANK, _J_R_ANK, _J_L_HEEL, _J_R_HEEL, _J_L_TOE, _J_R_TOE = (
    J["l_ankle"], J["r_ankle"], J["l_heel"], J["r_heel"], J["l_toe"], J["r_toe"]
)
_Y_AXIS = (0.0, 1.0, 0.0)


def assemble(body: Body, p: PoseParams) -> np.ndarray:
    """Build all joint positions (NJ x 3) from pose params using IK for limbs."""
    out = np.empty((NJ, 3))
    P = p.root if (isinstance(p.root, np.ndarray) and p.root.dtype == np.float64) else np.asarray(p.root, float)
    Rp = rot_z(p.yaw)
    fwd_p, left_p = Rp[:, 0], Rp[:, 1]
    out[_J_PELVIS] = P
    if p.pelvis_rot:
        yh = p.yaw + p.pelvis_rot
        left_h = np.array([-math.sin(yh), math.cos(yh), 0.0])
    else:
        left_h = left_p
    hh = left_h * body.hip_half
    out[_J_L_HIP] = P + hh
    out[_J_R_HIP] = P - hh

    R_lean = rot_axis(left_p, p.lean) @ rot_axis(fwd_p, -p.side_lean)
    spine = P + R_lean[:, 2] * body.spine_len
    R_chest = R_lean @ rot_z(p.yaw + p.twist)
    chest_up = R_chest[:, 2]
    chest = spine + chest_up * body.chest_len
    neck = chest + chest_up * body.neck_len
    fwd_c, left_c = R_chest[:, 0], R_chest[:, 1]
    out[_J_SPINE] = spine
    out[_J_CHEST] = chest
    out[_J_NECK] = neck
    sh_base = neck - chest_up * body.shoulder_drop
    sh_off = left_c * body.shoulder_half
    out[_J_L_SH] = sh_base + sh_off
    out[_J_R_SH] = sh_base - sh_off

    R_head = R_chest @ rot_z(p.head_yaw) @ rot_axis(_Y_AXIS, -p.head_pitch)
    hf, hl, hu = R_head[:, 0], R_head[:, 1], R_head[:, 2]
    H = body.height
    head = neck + hu * body.head_len + hf * (0.01 * H)
    out[_J_HEAD] = head
    out[_J_HEAD_TOP] = head + hu * body.head_top
    out[_J_NOSE] = head + hf * (0.058 * H) - hu * (0.008 * H)
    eye_base, eye_off = head + hf * (0.045 * H) + hu * (0.012 * H), hl * (0.018 * H)
    out[_J_L_EYE], out[_J_R_EYE] = eye_base + eye_off, eye_base - eye_off
    ear_base, ear_off = head - hf * (0.005 * H), hl * (0.040 * H)
    out[_J_L_EAR], out[_J_R_EAR] = ear_base + ear_off, ear_base - ear_off

    tx, tz = body.foot_fwd, -0.8 * body.ankle_h
    hx, hz = -body.foot_back, -0.85 * body.ankle_h
    for sgn, j_hip, j_kn, j_an, j_to, j_he, ankle, fyaw, lift in (
        (1, _J_L_HIP, _J_L_KNEE, _J_L_ANK, _J_L_TOE, _J_L_HEEL, p.l_ankle, p.l_foot_yaw, p.l_heel_lift),
        (-1, _J_R_HIP, _J_R_KNEE, _J_R_ANK, _J_R_TOE, _J_R_HEEL, p.r_ankle, p.r_foot_yaw, p.r_heel_lift),
    ):
        hip = out[j_hip]
        if ankle is None:
            ankle = np.array([hip[0] + left_p[0] * sgn * 0.02, hip[1] + left_p[1] * sgn * 0.02, body.ankle_h])
        if fyaw is None:
            fyaw = p.yaw + sgn * 0.12
        cf, sf = math.cos(fyaw), math.sin(fyaw)
        if p.seated:
            s1 = 1.0 - p.seated
            pole = (s1 * cf, s1 * sf, s1 * 0.05 + p.seated)
        else:
            pole = (cf, sf, 0.05)
        knee, ank = two_bone_ik(hip, ankle, body.thigh, body.shank, pole)
        out[j_kn], out[j_an] = knee, ank
        cl, sl = math.cos(lift), math.sin(lift)
        tf, hf_ = tx * cl + tz * sl, hx * cl + hz * sl
        out[j_to] = (ank[0] + cf * tf, ank[1] + sf * tf, ank[2] - tx * sl + tz * cl)
        out[j_he] = (ank[0] + cf * hf_, ank[1] + sf * hf_, ank[2] - hx * sl + hz * cl)

    arm_reach = (body.upper_arm + body.forearm) * 0.97
    for sgn, j_sh, j_el, j_wr, j_hn, tgt, hd in (
        (1, _J_L_SH, _J_L_ELB, _J_L_WR, _J_L_HND, p.l_wrist, p.l_hand_dir),
        (-1, _J_R_SH, _J_R_ELB, _J_R_WR, _J_R_HND, p.r_wrist, p.r_hand_dir),
    ):
        sh = out[j_sh]
        if tgt is None:
            tgt = sh - chest_up * arm_reach + left_c * (sgn * 0.018 * H) + fwd_c * (0.02 * H)
        to_t = unit(tgt - sh)
        pole = -fwd_c * 0.75 + left_c * (sgn * 0.45) - chest_up * 0.4
        elevation = float(to_t[0] * chest_up[0] + to_t[1] * chest_up[1] + to_t[2] * chest_up[2])
        down = (-elevation - 0.55) / 0.35
        if down > 0.0:
            down = min(1.0, down)
            pole = pole * (1.0 - down) + (-fwd_c * 0.95 + left_c * (sgn * 0.12)) * down
        if elevation > 0.10:
            w = min(1.0, (elevation - 0.10) / 0.75)
            w = w * w * (3.0 - 2.0 * w)
            # Overhead the elbow leads forward and only a little out (shooting / layup form: elbow under the ball,
            # toward the rim). An outward-dominant pole here made "chicken wing" elbows, 90-150 deg out.
            raised = fwd_c * 0.75 + left_c * (sgn * 0.35) - chest_up * 0.25
            under = fwd_c * 0.5 - chest_up
            omw = 1.0 - w
            pole = (omw * omw) * pole + (2.0 * w * omw) * under + (w * w) * raised
        elb, wr = arm_ik(sh, tgt, body.upper_arm, body.forearm, pole)
        out[j_el], out[j_wr] = elb, wr
        if hd is None:
            out[j_hn] = wr + unit(wr - elb) * body.hand
        else:
            hd_a = hd if (isinstance(hd, np.ndarray) and hd.ndim == 1) else np.asarray(hd, float)
            out[j_hn] = wr + unit(hd_a) * body.hand
    return out
