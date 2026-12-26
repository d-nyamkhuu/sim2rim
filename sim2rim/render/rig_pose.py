"""Rig pose solving, hand/finger ball fitting, sole seating, and bone keyframing (no `bpy`)."""
from __future__ import annotations

import math

import numpy as np
from scipy.ndimage import gaussian_filter1d, median_filter, uniform_filter1d
from scipy.spatial.transform import Rotation

from sim2rim.core.geom import rot_to_quat as _quat
from sim2rim.core.skeleton import ANKLE_H_FRAC, SOLE_CLEARANCE_FRAC, arm_ik, two_bone_ik
from sim2rim.render.garment_geom import _nrm

BONE_MAP = {
    "pelvis": ("pelvis", "spine", "l_hip"), "spine_01": ("spine", "_spine_chest", "l_hip"),
    "spine_02": ("_spine_chest", "chest", "l_shoulder"), "spine_03": ("chest", "_spine3_tail", "l_shoulder"),
    "neck_01": ("neck", "_neck_head", "l_ear"), "head": ("_neck_head", "head_top", "l_ear"),
    "clavicle_l": ("_clav_l", "l_shoulder", "head_top"), "clavicle_r": ("_clav_r", "r_shoulder", "head_top"),
    "upperarm_l": ("l_shoulder", "l_elbow", "l_wrist"), "upperarm_r": ("r_shoulder", "r_elbow", "r_wrist"),
    "lowerarm_l": ("l_elbow", "l_wrist", "l_shoulder"), "lowerarm_r": ("r_elbow", "r_wrist", "r_shoulder"),
    "hand_l": ("l_wrist", "l_hand", "l_elbow"), "hand_r": ("r_wrist", "r_hand", "r_elbow"),
    "thigh_l": ("l_hip", "l_knee", "l_toe"), "thigh_r": ("r_hip", "r_knee", "r_toe"),
    "calf_l": ("l_knee", "l_ankle", "l_toe"), "calf_r": ("r_knee", "r_ankle", "r_toe"),
    "foot_l": ("l_ankle", "_ball_l", "l_knee"), "foot_r": ("r_ankle", "_ball_r", "r_knee"),
    "ball_l": ("_ball_l", "l_toe", "l_knee"), "ball_r": ("_ball_r", "r_toe", "r_knee"),
}
_FRAMED = {
    "pelvis": [(1.0, "hip")], "spine_01": [(0.67, "hip"), (0.33, "sh")], "spine_02": [(0.33, "hip"), (0.67, "sh")],
    "spine_03": [(1.0, "sh")], "neck_01": [(0.5, "sh"), (0.5, "ear")], "head": [(1.0, "ear")],
}
_SWING_PARENT = {
    "clavicle_l": "spine_03", "clavicle_r": "spine_03", "upperarm_l": "clavicle_l", "upperarm_r": "clavicle_r",
    "lowerarm_l": "upperarm_l", "lowerarm_r": "upperarm_r", "hand_l": "lowerarm_l", "hand_r": "lowerarm_r",
    "thigh_l": "pelvis", "thigh_r": "pelvis", "calf_l": "thigh_l", "calf_r": "thigh_r",
    "foot_l": "calf_l", "foot_r": "calf_r", "ball_l": "foot_l", "ball_r": "foot_r",
}
_NO_STRETCH = {"hand_l", "hand_r", "ball_l", "ball_r", "head"}
_ORDER = list(BONE_MAP)


def helper_joints(Jt, J):
    g = lambda n: Jt[:, J[n]]
    h = {"_spine_chest": 0.5 * (g("spine") + g("chest")), "_neck_head": g("neck") + (g("head") - g("neck")) * 0.66,
         "_spine3_tail": g("chest") + (g("neck") - g("chest")) * 0.5}
    for s in ("l", "r"):
        h[f"_clav_{s}"] = g("neck") + (g(f"{s}_shoulder") - g("neck")) * 0.12 - (g("neck") - g("chest")) * 0.25
        ank, toe = g(f"{s}_ankle"), g(f"{s}_toe")
        ball = ank + (toe - ank) * 0.74
        ball[:, 2] = np.minimum(ball[:, 2], toe[:, 2] + 0.02)
        h[f"_ball_{s}"] = ball
    return h


def _frame(y, side):
    y = _nrm(y)
    x = _nrm(side - y * np.sum(side * y, -1, keepdims=True))
    return np.stack([x, y, np.cross(x, y)], -1)


def _swing(a, b):
    a, b = _nrm(a), _nrm(b)
    v, c = np.cross(a, b), np.clip(np.sum(a * b, -1), -1.0, 1.0)
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    fallback = np.where(np.abs(a[..., :1]) < 0.9, [1.0, 0.0, 0.0], [0.0, 1.0, 0.0])
    ax = np.where(n > 1e-7, v / np.maximum(n, 1e-7), _nrm(np.cross(a, fallback)))
    return Rotation.from_rotvec(ax * np.arctan2(n[..., 0], c)[..., None]).as_matrix()


def _axis_rotation(axis, angle):
    return Rotation.from_rotvec(axis * angle[:, None]).as_matrix()


def retarget_joints(rest, joints, J):
    out = np.array(joints, dtype=float, copy=True)
    g = lambda n: out[:, J[n]]
    chain_e = [g(n).copy() for n in ("pelvis", "spine", "chest", "neck")]
    seg = np.stack([np.linalg.norm(chain_e[i + 1] - chain_e[i], axis=-1) for i in range(3)], -1)
    cum = np.concatenate([np.zeros((len(seg), 1)), np.cumsum(seg, -1)], -1)
    hr = {b: rest[b][1] for b in ("pelvis", "spine_01", "spine_02", "spine_03", "neck_01")}
    r_len = np.array([np.linalg.norm(hr["spine_01"] - hr["pelvis"]),
                      np.linalg.norm(hr["spine_02"] - hr["spine_01"]) + np.linalg.norm(hr["spine_03"] - hr["spine_02"]),
                      np.linalg.norm(hr["neck_01"] - hr["spine_03"])])
    frac = np.cumsum(r_len)[:2] / r_len.sum()

    def at(f):
        tgt, res = f * cum[:, 3], np.empty((len(seg), 3))
        for t in range(len(tgt)):
            i = int(np.clip(np.searchsorted(cum[t], tgt[t]) - 1, 0, 2))
            res[t] = chain_e[i][t] + ((tgt[t] - cum[t, i]) / max(seg[t, i], 1e-9)) * (chain_e[i + 1][t] - chain_e[i][t])
        return res

    out[:, J["spine"]], out[:, J["chest"]] = at(frac[0]), at(frac[1])
    Fp = _frame(g("neck") - g("chest"), g("l_shoulder") - g("r_shoulder"))
    Fr = _frame((hr["neck_01"] - hr["spine_03"])[None], np.array([[1.0, 0.0, 0.0]]))[0]
    for sd in ("l", "r"):
        sname, ename, wname, bone, fore = f"{sd}_shoulder", f"{sd}_elbow", f"{sd}_wrist", f"upperarm_{sd}", f"lowerarm_{sd}"
        rig_sh = g("neck") + np.einsum("tij,j->ti", Fp, Fr.T @ (rest[bone][1] - hr["neck_01"]))
        eng_sh, wrist = joints[:, J[sname]], g(wname)
        if fore not in rest:          # partial rest dict: old behaviour (upper arm stretches up to 1.2x)
            Lr = rest[bone][2] * 1.2
            d_rig, d_eng = np.linalg.norm(g(ename) - rig_sh, axis=-1), np.linalg.norm(g(ename) - eng_sh, axis=-1)
        else:                         # whole arm: shoulder moves toward the engine's only when the wrist is out of reach
            Lr = (rest[bone][2] + rest[fore][2]) * 0.995
            d_rig, d_eng = np.linalg.norm(wrist - rig_sh, axis=-1), np.linalg.norm(wrist - eng_sh, axis=-1)
        # The engine's shoulder is often higher than the rig's. Moving
        # toward it while reaching down can make a short arm even shorter.
        # Fade in the clavicle contribution only where it actually helps.
        gain = d_rig - d_eng
        t = np.clip((d_rig - Lr) / np.maximum(gain, 1e-6), 0., 1.)
        t *= np.clip(gain / (.02 * Lr), 0., 1.)
        if len(t) > 4:
            t = uniform_filter1d(t, 5, mode="nearest")
        sh = rig_sh + t[:, None] * (eng_sh - rig_sh)
        out[:, J[sname]] = sh
        if fore in rest:
            # Elbow from the rig's own segment lengths (engine elbow only gives the bend direction). The engine's
            # upper arm is ~1.21x its forearm, the MakeHuman rig's ~0.97x; placing the rig elbow on the engine elbow
            # stretched the upper arm alone (to ~1.25x) whenever the arm reached, so the arm visibly grew mid-move.
            L1, L2 = rest[bone][2], rest[fore][2]
            k = np.maximum(1.0, np.linalg.norm(wrist - sh, axis=-1) / ((L1 + L2) * 0.995))
            el = g(ename)
            out[:, J[ename]] = [two_bone_ik(sh[i], wrist[i], k[i] * L1, k[i] * L2, el[i] - sh[i])[0] for i in range(len(sh))]
    return out


def solve_pose(rest, joints, J, head_rest=None):
    joints = retarget_joints(rest, joints, J)
    pts = {n: joints[:, J[n]] for n in J}
    pts.update(helper_joints(joints, J))
    f3 = rest["spine_03"][2] / max(np.linalg.norm(rest["neck_01"][1] - rest["spine_03"][1]), 1e-6)
    pts["_spine3_tail"] = pts["chest"] + (pts["neck"] - pts["chest"]) * min(f3, 1.0)
    Rr = {b: v[0] for b, v in rest.items()}
    side_pose = {"hip": pts["l_hip"] - pts["r_hip"], "sh": pts["l_shoulder"] - pts["r_shoulder"], "ear": pts["l_ear"] - pts["r_ear"]}
    side_rest = {"hip": rest["thigh_l"][1] - rest["thigh_r"][1], "sh": rest["upperarm_l"][1] - rest["upperarm_r"][1], "ear": np.array([1.0, 0.0, 0.0])}
    out = {}
    for b in _ORDER:
        hj, tj, _ = BONE_MAP[b]
        head, tail = pts[hj], pts[tj]
        ydir = tail - head
        if b == "head":
            Fp = _frame(np.cross(pts["nose"] - 0.5 * (pts["l_ear"] + pts["r_ear"]), side_pose["ear"]), side_pose["ear"])
            Fr = (_frame(np.asarray(head_rest[0])[None], np.asarray(head_rest[1])[None])[0] if head_rest is not None
                  else _frame(np.array([[0.0, 0.0, 1.0]]), np.array([[1.0, 0.0, 0.0]]))[0])
            R = Fp @ (Fr.T @ Rr[b])
        elif b.startswith(("foot_", "ball_")):
            sd = b[-1]
            Fp = _frame(ydir, np.cross([0.0, 0.0, 1.0], pts[f"{sd}_toe"] - pts[f"{sd}_heel"]))
            Fr = _frame(Rr[b][:, 1][None], np.cross([0.0, 0.0, 1.0], Rr["foot_" + sd][:, 1])[None])[0]
            R = Fp @ (Fr.T @ Rr[b])
        elif b in _FRAMED:
            # The engine trunk is a straight chain that is vertical when standing; the rig's rest trunk is curved
            # (pelvis bone ~30 deg back along the lumbar curve, spine_01 / neck forward). Map the engine's neutral
            # (vertical) segment to the rest bone so an upright engine pose keeps the rig's natural posture and
            # lean / side-lean rotate it from there. Aligning each bone's own axis with the chain instead
            # straightened the curve and pitched every pelvis ~30 deg.
            Fp = _frame(ydir, sum(w * _nrm(side_pose[k]) for w, k in _FRAMED[b]))
            Fr = _frame(np.array([[0.0, 0.0, 1.0]]), sum(w * _nrm(side_rest[k]) for w, k in _FRAMED[b])[None])[0]
            R = Fp @ (Fr.T @ Rr[b])
        else:
            par = _SWING_PARENT[b]
            if b.startswith("clavicle_"):
                # Carry the clavicle root rigidly with the chest; the engine helper point sat ~3 cm back/down of it,
                # shearing the skin at the base of the neck. The tail (shoulder) is unchanged.
                head = _carry(out[par], rest[par], rest[b][1])
                ydir = tail - head
            D = out[par][0] @ Rr[par].T
            R = _swing(D @ Rr[b][:, 1], ydir) @ D @ Rr[b]
        if b == "neck_01":
            # The framed neck keeps its rest forward tilt, but the head bone sits on the engine chain; aim the neck
            # at it so neck and head meet (the face stays on the sim's head, which GT landmarks are taken from).
            R = _swing(R[:, :, 1], ydir) @ R
        out[b] = (R, head, tail)
        if b == "spine_03":
            _curve_trunk(out, rest, pts, side_pose, side_rest)
    return out


def _carry(par_pose, par_rest, point_rest):
    """Where a parent bone's pose (rotation + its y stretch) carries a rest-space point."""
    R, head, tail = par_pose
    Rr, hr, L = par_rest
    o = Rr.T @ (np.asarray(point_rest) - hr)
    o = o[None] * np.stack([np.ones(len(head)), np.linalg.norm(tail - head, axis=-1) / max(L, 1e-6), np.ones(len(head))], -1)
    return head + np.einsum("tij,tj->ti", R, o)


_TRUNK = ("spine_01", "spine_02", "spine_03")


def _curve_trunk(out, rest, pts, side_pose, side_rest):
    """Place the spine bone heads on the rig's own rest curve instead of the engine's straight pelvis-neck chain.
    The rest spine bows back (spine_01 head ~4 cm behind the pelvis-neck line); heads on the straight line sat that
    far forward of the pelvis, shearing the waist (lumbar pitched forward, hips reading as tipped back). Rotations
    stay as solved from the straight chain; only head/tail positions move. Pelvis and neck ends are unchanged."""
    hp, hn = rest["pelvis"][1], rest["neck_01"][1]
    line = hn - hp
    side = lambda d: 0.5 * _nrm(d["hip"]) + 0.5 * _nrm(d["sh"])
    Fp = _frame(pts["neck"] - pts["pelvis"], side(side_pose))
    Fr = _frame(line[None], side(side_rest)[None])[0]
    Rt = Fp @ Fr.T                                            # rest trunk frame -> pose trunk frame
    new_head = {}
    for b in _TRUNK:
        u = float((rest[b][1] - hp) @ line / (line @ line))
        dev = rest[b][1] - (hp + u * line)                     # rest offset from the straight pelvis-neck line
        new_head[b] = pts["pelvis"] + u * (pts["neck"] - pts["pelvis"]) + np.einsum("tij,j->ti", Rt, dev)
    chain = ("pelvis",) + _TRUNK
    for i, b in enumerate(chain):
        R, head, tail = out[b]
        h = new_head.get(b, head)
        t = new_head[chain[i + 1]] if i + 1 < len(chain) else h + (tail - head)
        out[b] = (R, h, t)


_WRIST = np.radians([55.0, 55.0, 20.0, 30.0])   # flexion (palm side), extension, radial (thumb side), ulnar deviation


def _limit_wrist(rotation, local_forward, forearm, local_palm=None, local_across=None):
    """Keep the hand within the wrist's range of motion relative to the forearm. With the hand's palm normal and
    thumb-side axis given, the limit is an ellipse (flexion/extension x radial/ulnar deviation): sideways bend is
    much smaller than flexion, which a single cone allowed up to 55 deg toward the pinky."""
    if local_palm is not None and local_across is not None:
        hy = _nrm(np.asarray(local_forward, float))
        pa = _nrm(np.asarray(local_palm, float) - hy * (np.asarray(local_palm, float) @ hy))
        ac = np.cross(pa, hy)
        ac = ac if ac @ local_across >= 0 else -ac
        f = np.einsum("tji,tj->ti", rotation, forearm)                     # forearm direction in hand coordinates
        x = f @ hy
        flex, dev = np.arctan2(-(f @ pa), x), np.arctan2(-(f @ ac), x)
        lf, ld = np.where(flex > 0, _WRIST[0], _WRIST[1]), np.where(dev > 0, _WRIST[2], _WRIST[3])
        r = np.hypot(flex / lf, dev / ld)
        over = r > 1.0
        if not over.any():
            return rotation
        flex, dev = np.where(over, flex / np.maximum(r, 1e-9), flex), np.where(over, dev / np.maximum(r, 1e-9), dev)
        target = _nrm(hy[None] - np.tan(flex)[:, None] * pa[None] - np.tan(dev)[:, None] * ac[None])
        out = rotation.copy()
        out[over] = rotation[over] @ _swing(target[over], _nrm(f[over]))
        return out
    fwd = rotation @ local_forward
    axis = np.cross(forearm, fwd)
    sine = np.linalg.norm(axis, axis=1)
    angle = np.arctan2(sine, (forearm * fwd).sum(1))
    hinge = _nrm(rotation[:, :, 0] - fwd * (rotation[:, :, 0] * fwd).sum(1, keepdims=True))
    return _axis_rotation(np.where((sine < 1e-7)[:, None], hinge, _nrm(axis)), -np.maximum(angle - np.radians(55), 0)) @ rotation


_TWIST = np.radians([80.0, 85.0])     # forearm pronation, supination from thumb-up (typical active range)
_TWIST_RATE = np.radians(540.0)       # rad/s: how fast a twist correction eases in and out


def _forearm_twist(R, local_across, shoulder, elbow, wrist, sign):
    """Forearm twist of a bone rotation R [T,3,3], as rom_check.forearm_twist measures it on the rendered rig: the
    thumb-side axis (local_across, pinky -> index knuckle in bone coordinates) against the elbow's hinge plane, about
    the forearm. 0 = thumb toward the shoulder side of the plane (thumb-up with the elbow bent), > 0 = supination.
    sign = 1 right arm, -1 left. Returns (twist rad, elbow flexion rad, forearm direction)."""
    return _thumb_roll(shoulder, elbow, wrist, R @ local_across, sign)


def _thumb_roll(shoulder, elbow, wrist, thumb, sign):
    """Measure one or more elbow candidates per frame in the same hinge convention."""
    up, fo = _nrm(elbow - shoulder), _nrm(wrist - elbow)
    ref = _nrm(-up + fo * (up * fo).sum(-1, keepdims=True))
    ac = _nrm(thumb - fo * (thumb * fo).sum(-1, keepdims=True))
    tw = np.arctan2(sign * (np.cross(ref, ac) * fo).sum(-1), (ref * ac).sum(-1))
    return tw, np.arccos(np.clip((up * fo).sum(-1), -1.0, 1.0)), fo


def _roll_boundary(roll, axis, ref, sign):
    """Plane bounding the thumb direction, allowing for float32 rig positions."""
    limit = np.where(roll < 0., -_TWIST[0] + np.radians(.1), _TWIST[1] - np.radians(.1))
    return ref - (sign / np.tan(limit))[:, None] * np.cross(axis, ref)


def _plane_crossing(line, normal, target):
    """Shortest turn about line to put the target in the plane."""
    # Rodrigues' formula gives dot(rotated normal, target) = a cos(t) + b sin(t) + c.
    parallel = line * np.sum(line * normal, axis=1, keepdims=True)
    a = np.sum((normal - parallel) * target, axis=1)
    b = np.sum(np.cross(line, normal) * target, axis=1)
    c = np.sum(parallel * target, axis=1)
    phase = np.arctan2(b, a)
    width = np.arccos(np.clip(-c / np.maximum(np.hypot(a, b), 1.e-10), -1., 1.))
    return phase - np.copysign(width, phase)


def _fit_elbow_roll(shoulder, elbow, wrist, thumb, fingers, sign, segment, fps, obstacles=None):
    """Recover residual forearm roll by swivelling the elbow, keeping the entire hand fixed.

    The final grip fit and the discrete elbow path can each leave the other
    slightly outside its limits. The hinge plane turns with the elbow around
    the shoulder-wrist line. Each allowed roll boundary is a plane through
    the forearm, so we can solve for its nearest crossing with the thumb
    direction without rotating the palm or estimating an angular gradient.
    """
    roll, _, fore = _thumb_roll(shoulder, elbow, wrist, thumb, sign)
    # Allow for single-precision bone positions on the evaluated armature.
    lo, hi = -_TWIST[0] + np.radians(.1), _TWIST[1] - np.radians(.1)
    i = np.flatnonzero((roll < lo) | (roll > hi))
    if not len(i):
        return elbow
    line = _nrm(wrist - shoulder)
    hinge = np.cross(fore, shoulder - elbow)
    ref = _nrm(np.cross(hinge[i], fore[i]))
    swivel = _plane_crossing(line[i], _roll_boundary(roll[i], fore[i], ref, sign), thumb[i])
    # Near extension the same large swivel costs very little elbow travel.
    # Bound the forearm swing to eight degrees and never reverse the pole.
    sine = np.linalg.norm(np.cross(line, fore), axis=1)
    bound = 2 * np.arcsin(np.minimum(np.sqrt(.5), np.sin(np.radians(4.)) / np.maximum(sine, 1.e-10)))
    radius = sine * np.linalg.norm(wrist - elbow, axis=1)
    travel = np.zeros(len(roll))
    travel[i] = radius[i] * np.clip(swivel, -bound[i], bound[i])
    # Ease the signed arc length, not the ill-conditioned angle at near
    # extension. Keep the required correction at each offending key.
    for direction in (-1, 1):
        for t in range(1, len(travel)):
            prev, nxt = (t-1, t) if direction > 0 else (-t, -t-1)
            if (segment[prev] == segment[nxt] and travel[prev]*travel[nxt] >= 0.
                    and abs(travel[prev]) > abs(travel[nxt]) + .54 / fps):
                travel[nxt] = travel[prev] - np.copysign(.54 / fps, travel[prev])
    i = np.flatnonzero((travel != 0.) & (radius > 1.e-7))
    if not len(i):
        return elbow
    sh, el, wr, fo = (x[i] for x in (shoulder, elbow, wrist, fore))
    angle = np.clip(travel[i] / radius[i], -bound[i], bound[i])
    # Choose the largest safe fraction if the full correction would undo
    # the previous skull/torso clearance or force a bent wrist past its stop.
    theta = angle[:, None, None] * np.array([1., .75, .5, .25])[None, :, None]
    offset = el - sh
    offset -= line[i] * np.sum(line[i] * offset, axis=1, keepdims=True)
    poles = (el[:, None] + offset[:, None] * (np.cos(theta) - 1.)
             + np.cross(line[i], offset)[:, None] * np.sin(theta))
    new_roll, _, axis = _thumb_roll(sh[:, None], poles, wr[:, None], thumb[i, None], sign)
    excess = lambda t: np.maximum(t - hi, lo - t)
    valid = excess(new_roll) <= np.maximum(1.e-8, excess(roll[i, None]))
    bend = np.minimum(np.cos(np.radians(55)), np.sum(fo * fingers[i], 1))
    valid &= np.sum(axis * fingers[i, None], axis=2) >= bend[:, None]
    if obstacles is not None:
        skull, pelvis, neck, height = obstacles
        headroom = np.minimum(.092 * height, np.linalg.norm(el - skull[i], axis=1))
        valid &= np.linalg.norm(poles - skull[i, None], axis=2) >= headroom[:, None]
        # Keep clear of the torso core. The wider radius in the elbow
        # path score also accounts for the upper arm and garment.
        spine = neck[i] - pelvis[i]
        along = np.sum((poles - pelvis[i, None])*spine[:, None], axis=2)
        along /= np.maximum(np.sum(spine*spine, axis=1, keepdims=True), 1.e-10)
        nearest = pelvis[i, None] + np.clip(along, 0., 1.)[..., None]*spine[:, None]
        clearance = np.minimum(.075 * height, _seg_dist(el, pelvis[i], neck[i]))
        valid &= np.linalg.norm(poles - nearest, axis=2) >= clearance[:, None]
    out = elbow.copy()
    ok = valid.any(axis=1)
    out[i[ok]] = poles[ok, valid[ok].argmax(axis=1)]
    return out


def _turn_forearm_grip(sol, side, axes, ball, skull, height, segment, fps):
    """Recover roll when the elbow reaches its swing or clearance limit.

    A small rigid turn about the line from elbow to ball center preserves
    the elbow, both bone lengths, wrist bend and every finger's distance
    from the sphere. Here the thumb moves and the upper arm stays fixed,
    so the boundary plane uses the opposite sign to the elbow swivel.
    """
    forward, (palm, across), _ = axes
    sign = 1. if side == "r" else -1.
    _, sh, el = sol["upperarm_" + side]
    fore, hand = "lowerarm_" + side, "hand_" + side
    F = sol[fore][0]
    R, wr, tip = sol[hand]
    thumb = R @ across
    roll, flex, axis = _thumb_roll(sh, el, wr, thumb, sign)
    # Include the approach to a grip, when the fingers already need
    # to clear the ball. A distant ball should not guide a free hand.
    near = np.linalg.norm(wr - ball, axis=1) < .22 * height
    i = np.flatnonzero(near & ((roll < -_TWIST[0]) | (roll > _TWIST[1])) & (flex > 1.e-5))
    if not len(i):
        return
    line = _nrm(ball[i] - el[i])
    ref = _nrm(np.cross(np.cross(axis[i], thumb[i]), axis[i]))
    normal = _roll_boundary(roll[i], axis[i], ref, -sign)
    turn = _plane_crossing(line, normal, sh[i] - el[i])
    delta = _axis_rotation(line, turn)
    wrist = el[i] + np.einsum("tij,tj->ti", delta, wr[i] - el[i])
    # Near the ribs or at a travel limit, leave the wrist in place and
    # turn the palm about the wrist-ball line. This keeps all contact
    # distances but requires checking wrist flexion and deviation.
    pelvis, neck = sol["pelvis"][1][i], sol["neck_01"][1][i]
    turn_limit = min(np.radians(8.), _TWIST_RATE / fps)
    fixed = (_seg_dist(wrist, pelvis, neck) < .12 * height) | (np.abs(turn) > turn_limit)
    fixed |= np.linalg.norm(wrist - wr[i], axis=1) > 1. / fps
    wrist_valid = np.ones(len(i), bool)
    if fixed.any():
        k = i[fixed]
        ray = _nrm(ball[k] - wr[k])
        ref = _nrm(np.cross(np.cross(axis[k], sh[k] - el[k]), axis[k]))
        plane = _roll_boundary(roll[k], axis[k], ref, sign)
        turn[fixed] = _plane_crossing(-ray, plane, thumb[k])
        delta[fixed] = _axis_rotation(ray, turn[fixed])
        wrist[fixed] = wr[k]
        pose = delta[fixed] @ R[k]
        bounded = _limit_wrist(pose, forward, axis[k], palm, across)
        wrist_valid[fixed] = np.max(np.abs(bounded - pose), axis=(1, 2)) < 1.e-6
    next_roll, bend, _ = _forearm_twist(delta @ R[i], across, sh[i], el[i], wrist, sign)
    valid = (next_roll >= -_TWIST[0]) & (next_roll <= _TWIST[1])
    valid &= (bend >= .5 * flex[i]) & (bend <= np.radians(149.))
    valid &= wrist_valid & (np.abs(turn) <= turn_limit)
    clearance = np.minimum(.16 * height, np.linalg.norm(wr[i] - skull[i], axis=1))
    valid &= np.linalg.norm(wrist - skull[i], axis=1) >= clearance
    # Two neighbouring corrections can oppose each other. Limit their
    # relative turn and translation to the same budget as an isolated
    # one, keeping the more constrained key in case of a conflict.
    adjacent = (np.diff(i) == 1) & (np.diff(segment[i]) == 0) & valid[:-1] & valid[1:]
    cosine = .5 * (np.sum(delta[1:] * delta[:-1], axis=(1, 2)) - 1.)
    speed = np.linalg.norm(np.diff(wrist - wr[i], axis=0), axis=1) * fps
    conflicts = np.flatnonzero(adjacent & ((cosine < np.cos(turn_limit)) | (speed > 1.)))
    valid[conflicts + (np.abs(turn[conflicts]) > np.abs(turn[conflicts+1]))] = False
    j = i[valid]
    if not len(j):
        return
    delta = delta[valid]
    new_wr, new_tip = wr.copy(), tip.copy()
    new_wr[j] = wrist[valid]
    new_tip[j] = new_wr[j] + np.einsum("tij,tj->ti", delta, tip[j] - wr[j])
    moving = ~fixed[valid]
    F[j[moving]] = delta[moving] @ F[j[moving]]
    R[j] = delta @ R[j]
    sol[fore] = F, el, new_wr
    sol[hand] = R, new_wr, new_tip


def _limit_twist(R, local_across, shoulder, elbow, wrist, sign, segment, fps):
    """Turn a hand (or forearm) bone about the forearm so the forearm twist stays within _TWIST. Nothing else
    limited it: the palm aim, ball fit and ball clearance could turn the hand 130-180 deg from thumb-up, past what a
    radius can rotate. Each stretch of frames past the limit is held at the limit it was entered from (or left by),
    measured the short way round, so a hand that passes +-180 is not flipped between the two limits; where it enters
    by one limit and leaves by the other, the hold switches limit halfway round. With the elbow near straight the
    hinge plane is undefined (and the upper arm takes the rotation): the limit holds from 25 deg of flexion, where
    rom_check starts measuring the twist, and fades out toward 15 deg.
    Corrections ease in and out at _TWIST_RATE within a camera segment, but not across a frame where the input
    itself turns more than 90 deg (the palm aim snapping to a ball that swung across the hand): carried onto the
    snapped pose, the neighbour's correction made the snap bigger."""
    tw, flex, fo = _forearm_twist(R, local_across, shoulder, elbow, wrist, sign)
    lo, hi = -_TWIST[0], _TWIST[1]
    over = (tw > hi) | (tw < lo)
    if not over.any():
        return R
    T = len(tw)
    brk = np.r_[False, (np.diff(segment) != 0) | (np.abs((np.diff(tw) + np.pi) % (2 * np.pi) - np.pi) > np.pi / 2)]
    segment = np.cumsum(brk)
    arc = np.where(tw > hi, tw, tw + 2 * np.pi)            # position along the forbidden arc, hi .. lo + 2 pi
    mid = 0.5 * (hi + lo + 2 * np.pi)
    need = np.zeros(T)
    t = 0
    while t < T:
        if not over[t]:
            t += 1
            continue
        a = t
        while t + 1 < T and over[t + 1] and segment[t + 1] == segment[a]:
            t += 1
        b = t
        side = lambda k: (tw[k] > 0.5 * (lo + hi)) if 0 <= k < T and not over[k] and segment[k] == segment[a] else None
        enter, leave = side(a - 1), side(b + 1)
        enter = leave if enter is None else enter
        leave = enter if leave is None else leave
        if enter is None:
            enter = leave = bool(arc[a] < mid)
        high = np.full(b - a + 1, enter)
        if enter != leave:
            crossed = np.maximum.accumulate((arc[a:b + 1] >= mid) if enter else (arc[a:b + 1] < mid))
            high[crossed] = leave
            if crossed.any() and not crossed[0]:
                brk[a + int(np.argmax(crossed))] = True       # the hold flips limit here: no easing across it
        need[a:b + 1] = np.where(high, hi - arc[a:b + 1], lo - (arc[a:b + 1] - 2 * np.pi))
        t += 1
    need *= np.clip((np.degrees(flex) - 15.0) / 10.0, 0.0, 1.0)
    if not np.any(np.abs(need) > 1e-6):
        return R
    segment = np.cumsum(brk)
    rate, corr = _TWIST_RATE / fps, np.zeros(T)
    for sg in (1.0, -1.0):
        env = np.maximum(sg * need, 0.0)
        for t in range(1, T):
            if segment[t] == segment[t - 1]:
                env[t] = max(env[t], env[t - 1] - rate)
        for t in range(T - 2, -1, -1):
            if segment[t] == segment[t + 1]:
                env[t] = max(env[t], env[t + 1] - rate)
        corr += sg * env
    corr = np.where(need > 0, np.maximum(corr, need), np.where(need < 0, np.minimum(corr, need), corr))
    corr = np.where(over, corr, np.clip(tw + corr, min(lo, 0.0), max(hi, 0.0)) - tw)   # easing never pushes a frame out
    return _axis_rotation(fo, sign * corr) @ R


def _limit_hand(sol, side, R, local_fwd, wrist_axes, segment, fps):
    """Wrist bend (_limit_wrist), then forearm twist (_limit_twist), for the hand of `side`."""
    shoulder, elbow, wrist = sol["upperarm_" + side][1], sol["lowerarm_" + side][1], sol["lowerarm_" + side][2]
    R = _limit_wrist(R, local_fwd, _nrm(wrist - elbow), *wrist_axes)
    return _limit_twist(R, wrist_axes[1], shoulder, elbow, wrist, 1.0 if side == "r" else -1.0, segment, fps)


def _block_reach(sol, rest, side, tip, ball, radius, frame, fps, segment):
    upper, lower, palm = (n + side for n in ("upperarm_", "lowerarm_", "hand_"))
    for name in (upper, lower, palm):
        sol[name] = tuple(v.copy() for v in sol[name])
    tip_len = np.linalg.norm(tip)
    tip_axis = rest[palm][0].T @ (tip / tip_len)
    shoulder, elbow, wrist = *sol[upper][1:], sol[lower][2]
    age = np.arange(len(ball)) - frame
    reach = np.maximum(0.0, 1 - np.maximum(np.maximum(-age - round(0.07 * fps), age), 0) / (0.15 * fps)) * (segment == segment[frame])
    for i in np.flatnonzero(reach):
        w, sh, el, wr = reach[i] ** 2 * (3 - 2 * reach[i]), shoulder[i], elbow[i].copy(), wrist[i].copy()
        arm_len, fore_len = np.linalg.norm(el - sh), np.linalg.norm(wr - el)
        bend, end = arm_ik(sh, ball[min(i, frame)], arm_len, fore_len + radius + tip_len + max(0, frame - i) / fps * 0.25, el - sh)
        ray = _nrm(end - bend)
        new_el, new_wr = arm_ik(sh, wr + w * (bend + fore_len * ray - wr), arm_len, fore_len, (1 - w) * (el - sh) + w * (bend - sh))
        for name, old, new in ((upper, el - sh, new_el - sh), (lower, wr - el, new_wr - new_el)):
            sol[name][0][i] = _swing(old[None], new[None])[0] @ sol[name][0][i]
        rot = sol[palm][0][i]
        old_tip = rot @ tip_axis
        rot = _swing(old_tip[None], ((1 - w) * old_tip + w * ray)[None])[0] @ rot
        sol[upper][2][i] = sol[lower][1][i] = new_el
        sol[lower][2][i] = sol[palm][1][i] = new_wr
        sol[palm][0][i], sol[palm][2][i] = rot, new_wr + rot[:, 1] * rest[palm][2]
    return reach


def _fit_to_ball(rotation, wrist, ball, radius, hand_mesh, transforms, active):
    if hand_mesh is None:
        return rotation
    verts, names, bone_ids, vertex_ids, weights = hand_mesh
    sel = np.isin(bone_ids, [names.index(n) for n in transforms])
    total = np.bincount(vertex_ids[sel], weights=weights[sel], minlength=len(verts))
    use = total > (0.45 if len(transforms) == 1 else 0.995)
    if not use.any():
        return rotation
    indices = np.cumsum(use) - 1
    parts = [(indices[ids := vertex_ids[m]], (verts[ids] - rh).T, weights[m] / total[ids], basis, head)
             for n, (basis, head, rh) in transforms.items() for m in ((bone_ids == names.index(n)) & use[vertex_ids],)]
    rel = ball - wrist
    reach = np.linalg.norm(verts[use] - next(iter(transforms.values()))[2], axis=1).max()
    radii = np.broadcast_to(radius, len(wrist))
    near, result = np.flatnonzero(active & (np.linalg.norm(rel, axis=1) <= radius + reach + 0.015)), rotation.copy()
    for start in range(0, len(near), 32):
        fr = near[start:start + 32]
        skin = np.zeros((len(fr), int(use.sum()), 3))
        for ids, local, w, basis, head in parts:
            skin[:, ids] += ((basis[fr] @ local).transpose(0, 2, 1) + head[fr, None]) * w[None, :, None]
        center = rel[fr]
        axis = _nrm(np.cross(center, skin.mean(axis=1)))

        def clearance(angle):
            gap = skin - (_axis_rotation(axis, -angle) @ center[:, :, None])[:, :, 0][:, None]
            return np.einsum("tvi,tvi->tv", gap, gap).min(axis=1)

        limit, low = (radii[fr] + 0.001) ** 2, np.zeros(len(fr))
        initial = clearance(low)
        high = np.where(initial < limit, np.radians(65), 0.0)
        for _ in range(9):
            mid = (low + high) * 0.5
            inside = clearance(mid) < limit
            low, high = np.where(inside, mid, low), np.where(inside, high, mid)
        result[fr] = _axis_rotation(axis, high) @ rotation[fr]
    return result


def _grip_tangent(R, toward, contact, sol, side, local_fwd, wrist_axes):
    """Find a reachable grip before clamping the wrist or fitting the fingers.

    Turning the entire hand around the wrist-to-ball ray preserves every
    finger's distance to the sphere. Use that freedom to avoid forcing the
    palm away from the ball when the anatomical limits are applied.
    """
    idx = np.flatnonzero(contact > 0)
    if not len(idx):
        return R
    angles = np.radians(np.arange(-180, 180, 15))
    samples = np.repeat(idx, len(angles))
    candidates = _axis_rotation(toward[samples], np.tile(angles, len(idx))) @ R[samples]
    shoulder = sol["upperarm_" + side][1][samples]
    elbow, wrist = (p[samples] for p in sol["lowerarm_" + side][1:])
    limited = _limit_wrist(candidates, local_fwd, _nrm(wrist - elbow), *wrist_axes)
    twist, flex, _ = _forearm_twist(limited, wrist_axes[1], shoulder, elbow, wrist, 1. if side == "r" else -1.)
    excess = np.maximum(0., np.maximum(twist - _TWIST[1], -_TWIST[0] - twist))
    excess *= np.clip((np.degrees(flex) - 15.) / 10., 0, 1)
    bend = 0.5 * np.sum((limited - candidates) ** 2, axis=(1, 2))
    # Blend neighbouring solutions so small changes in the target cannot
    # cause a whole angular step. Prefer the keyed direction when feasible.
    cost = (excess ** 2 + bend).reshape(len(idx), -1) + 0.035 * angles ** 2
    weights = np.exp((cost.min(axis=1, keepdims=True) - cost) / 0.015)
    turn = np.arctan2(weights @ np.sin(angles), weights @ np.cos(angles))
    out = R.copy()
    out[idx] = _axis_rotation(toward[idx], turn * contact[idx]) @ R[idx]
    return out


HAND_EVENTS = ("shot", "pass", "catch", "block", "tip", "deflection")


def _pose_fingers(arm, side, palm, across, radius, contact, open_hand, curves, surface):
    """Add grip and relaxation to the rig's existing curved phalanges."""
    name, bones = "hand_" + side, arm.data.bones
    # Let the ulnar fingers close more than the index while running.
    # At release the index and middle extend through the wrist snap.
    rest = {"thumb": .025, "index": .035, "middle": .068, "ring": .108, "pinky": .14}
    for finger, splay in (("thumb", 0.0), ("index", 0.04), ("middle", 0.0), ("ring", -0.025), ("pinky", -0.055)):
        p_delta, origin, p_rest = surface[name]
        for joint in range(1, 4):
            b = bones[f"{finger}_{joint:02d}_{side}"]
            basis, rest_h = np.asarray(b.matrix_local)[:3, :3], np.asarray(b.head_local)
            # The tangent turns by arc length / radius. At the knuckle
            # the first phalanx follows the tangent at its midpoint.
            wrap = float(b.length) / (radius + 0.012) * (0.5 if joint == 1 else 1.)
            if finger == "thumb":
                # The rig already abducts the thumb and curls it towards
                # the palm. Open the web but leave the distal pad opposed.
                wrap *= (-.98, -.69, -.23)[joint-1]
            relaxed = rest[finger] * (.62, 1., .54)[joint-1]
            extension = -.09 if finger in ("index", "middle") else -.035
            angle = relaxed + (wrap - relaxed)*contact
            angle += (extension-angle)*open_hand
            hinge = _nrm(np.cross(basis[:, 1], palm))
            rotvec = angle[:, None] * (basis.T @ hinge)
            if joint == 1 and splay:
                rotvec += (splay * contact)[:, None] * (basis.T @ _nrm(np.cross(basis[:, 1], across)))
            r = Rotation.from_rotvec(rotvec)
            origin = origin + p_delta @ (rest_h - p_rest)
            p_delta, p_rest = p_delta @ basis @ r.as_matrix() @ basis.T, rest_h
            surface[b.name] = (p_delta, origin, p_rest)
            arm.pose.bones[b.name].rotation_mode = "QUATERNION"
            q = r.as_quat(scalar_first=True)
            for i in range(4):
                curves[(f'pose.bones["{b.name}"].rotation_quaternion', i)] = q[:, i]


def _release_cues(releases, joints, J, ball, segment, fps, radius):
    """Resolve the shooting hand or both passing hands on the last sampled hold."""
    for event in releases:
        t = int(event["frame"])
        if (event["type"] not in ("shot", "pass") or not event.get("observed", True)
                or not 0 <= t < len(ball)):
            continue
        for k in range(t, max(-1, t - max(2, round(.07 * fps))), -1):
            if segment[k] != segment[t]:
                break
            distance = {s: np.linalg.norm(joints[k, J[s+"_hand"]]-ball[k]) for s in "lr"}
            touching = [s for s in "lr" if distance[s] <= radius + .03]
            if not touching:
                continue
            if event["type"] == "shot":
                side = event.get("attrs", {}).get("hand")
                if side not in touching:
                    side = min(touching, key=lambda s: joints[k, J[s+"_hand"], 2])
                touching = [side]
            yield t, event["type"], touching
            break


def _pose_hands(arm, sol, rest, joints, J, ball, releases, fps, cuts, radius, hand_mesh, possession, height=None):
    bones, curves, frames = arm.data.bones, {}, np.arange(len(joints))
    intent = np.ones(len(frames)) if possession is None else possession.astype(float)
    segment = np.cumsum(cuts) if cuts is not None else np.zeros(len(frames))
    for t in range(len(intent) - 2, -1, -1):
        if segment[t] == segment[t + 1]:
            intent[t] = max(intent[t], intent[t + 1] - 1 / (0.18 * fps))
    for t in range(1, len(intent)):
        if segment[t] == segment[t - 1]:
            intent[t] = max(intent[t], intent[t - 1] - 1 / (0.08 * fps))
    swats = {"l": np.zeros(len(frames)), "r": np.zeros(len(frames))}
    loading = {side: np.zeros(len(frames)) for side in swats}
    blocks = {side: np.zeros(len(frames), bool) for side in swats}
    for ev in releases:
        t = int(ev["frame"])
        # A source event can be retained after the last video sample.
        # Its clamped frame is not an observed hand contact.
        if not ev.get("observed", True) or ev["type"] not in ("block", "tip", "deflection") or not 0 <= t < len(frames):
            continue
        side = ev.get("attrs", {}).get("hand")
        if ev["type"] != "block":
            # A brief tip already has a native reach. Pin only the closer
            # hand at impact, without adding a block's overhead swing.
            distances = {sd: np.linalg.norm(ball[t] - joints[t, J[sd + "_hand"]]) for sd in swats}
            if side not in swats:
                side = min(distances, key=distances.get)
            # A sparse sample can miss the contact entirely. Do not pull
            # the hand after a ball already well outside its grasp.
            if distances[side] < radius + .16:
                swats[side][t] = 1.
                blocks[side][t] = True
            continue
        if side not in swats:
            side = min(swats, key=lambda sd: np.linalg.norm(ball[t] - sol["hand_" + sd][1][t]))
        name = "hand_" + side
        tip = (np.asarray(bones["middle_03_" + side].tail_local) - rest[name][1] if "middle_03_" + side in bones
               else rest[name][0][:, 1] * rest[name][2])
        if hand_mesh is not None:
            verts, names, bone_ids, vertex_ids, weights = hand_mesh
            digits = [i for i, n in enumerate(names) if n.endswith("_" + side) and n.split("_")[0] in ("index", "middle", "ring", "pinky", "thumb")]
            if len(ids := np.unique(vertex_ids[np.isin(bone_ids, digits) & (weights > 0.5)])):
                offsets = verts[ids] - rest[name][1]
                tip = offsets[np.linalg.norm(offsets, axis=1).argmax()]
        blocks[side][t] = True
        swats[side] = np.maximum(swats[side], _block_reach(sol, rest, side, tip, ball, radius, t, fps, segment))

    cues = list(_release_cues(releases, joints, J, ball, segment, fps, radius))
    hand_axes = {}
    for side, mirror in (("l", 1), ("r", -1)):
        name = "hand_" + side
        if "index_01_" + side not in bones:
            continue
        R, wrist, hand = sol[name]
        distance = np.linalg.norm(ball - hand, axis=1)
        contact = np.clip((0.26 - distance) / 0.10, 0, 1)
        grip_intent = intent * (1 - swats[side])
        contact = contact ** 2 * (3 - 2 * contact) * grip_intent
        knuckle = lambda f: np.array(bones[f + "_01_" + side].head_local)
        across, forward = _nrm(knuckle("index") - knuckle("pinky")), _nrm(knuckle("middle") - rest[name][1])
        palm = mirror * _nrm(np.cross(forward, across))
        if palm @ (knuckle("thumb") - knuckle("middle")) < 0:
            palm = -palm
        local_fwd, fore_axis = rest[name][0].T @ forward, _nrm(sol["lowerarm_" + side][2] - sol["lowerarm_" + side][1])
        wrist_axes = (rest[name][0].T @ palm, rest[name][0].T @ across)
        hand_axes[side] = (local_fwd, wrist_axes, contact)
        R = _limit_hand(sol, side, R, local_fwd, wrist_axes, segment, fps)
        sol[name] = R, wrist, hand
        # A swat is pinned for one frame. Open the fingers in advance
        # and relax them over a separate interval around that frame.
        extend = swats[side].copy()
        for t in np.flatnonzero(blocks[side]):
            pulse = np.clip(1. - abs(frames-t)/(.135*fps), 0., 1.)
            extend = np.maximum(extend, pulse*(segment == segment[t]))
        if not np.any(contact):
            surface = {name: (R @ rest[name][0].T, np.zeros_like(wrist), rest[name][1])}
            _pose_fingers(arm, side, palm, across, radius, contact, extend, curves, surface)
            continue
        to_ball = ball - wrist
        facing_ball, aim_weight = to_ball.copy(), contact.copy()
        for ev in releases:
            t = int(ev["frame"])
            if ev["type"] != "catch" or not 0 <= t < len(frames):
                continue
            late = min(t + round(0.055 * fps), len(frames) - 1)
            if segment[t] != segment[late]:
                late = t
            time = (frames - t) / fps
            prep = np.clip(1 + time / 0.18, 0, 1) * np.clip(1 - time / 0.055, 0, 1) * (segment == segment[t])
            facing_ball = (1 - prep[:, None]) * facing_ball + prep[:, None] * to_ball[late]
            aim_weight = np.maximum(aim_weight, prep)
        toward, along = _nrm(facing_ball), (R @ rest[name][0].T) @ forward
        # Near an overhead reach the inherited roll can select the opposite
        # tangent. Use the keyed fingertips as the arm extends above shoulder.
        elevation = wrist[:, 2] - sol["upperarm_" + side][1][:, 2]
        raised = contact * np.clip((elevation - 0.08) / 0.20, 0, 1)
        along = _nrm(along + raised[:, None] * (_nrm(hand - wrist) - along))
        side_dir = _nrm(along - toward * (toward * along).sum(axis=1, keepdims=True))
        sine = np.clip((radius + 0.018) / np.maximum(np.linalg.norm(facing_ball, axis=1), 1e-6), 0, 1)
        axis = _nrm(along + aim_weight[:, None] * (toward * np.sqrt(1 - sine * sine)[:, None] + side_dir * sine[:, None] - along))
        swung = _swing(R @ local_fwd, axis) @ R
        normal = swung @ (rest[name][0].T @ palm)
        roll = np.arctan2((np.cross(normal, toward) * axis).sum(1), (normal * toward).sum(1)) * aim_weight
        for t in range(1, len(roll)):
            if cuts is None or not cuts[t]:
                roll[t] = roll[t - 1] + np.clip((roll[t] - roll[t - 1] + np.pi) % (2 * np.pi) - np.pi,
                                                -(16 / fps + np.pi * aim_weight[t] ** 2), 16 / fps + np.pi * aim_weight[t] ** 2)
        rotated = _axis_rotation(axis, roll) @ swung
        rotated = _grip_tangent(rotated, toward, contact, sol, side, local_fwd, wrist_axes)
        fore_rot, elbow, end = sol["lowerarm_" + side]
        fore_axis = _nrm(end - elbow)
        twist = 0.6 * np.arctan2(np.sin(roll), np.cos(roll)) * (axis * fore_axis).sum(axis=1)
        for t in range(1, len(twist)):
            if segment[t] == segment[t - 1]:
                twist[t] = twist[t - 1] + np.clip(twist[t] - twist[t - 1], -10 / fps, 10 / fps)
        sol["lowerarm_" + side] = _axis_rotation(fore_axis, twist) @ fore_rot, elbow, end
        wrap = contact.copy()
        for t, kind, active in cues:
            if side not in active:
                continue
            age = (frames - t) / fps
            same = segment == segment[t]
            if kind == "shot":
                # Follow the native hand as it rolls under a rising ball.
                # Keep the guide on the flank until it separates.
                under = np.clip((ball[:, 2] - joints[:, J[side + "_hand"], 2]) / radius, 0., 1.)
                load = same * under * np.clip((age + .25)/.14, 0., 1.) * np.clip(1.-age/.10, 0., 1.)
                loading[side] = np.maximum(loading[side], load)
            # Release rolls from the pads out to the fingertips. Keep
            # the cup through the last push, then open and relax.
            push = same * np.clip(1 + age/.15, 0., 1.) * np.clip((.11-age)/.08, 0., 1.)
            wrap = np.maximum(wrap, push)
            pulse = same * np.clip((age-.028)/.084, 0., 1.) * np.clip((.36-age)/.18, 0., 1.)
            extend = np.maximum(extend, pulse)
        rotated = _limit_hand(sol, side, rotated, local_fwd, wrist_axes, segment, fps)
        rotated = _fit_to_ball(rotated, wrist, ball, radius, hand_mesh, {name: (rotated @ rest[name][0].T, np.zeros_like(wrist), rest[name][1])}, grip_intent > 0)
        rotated = _limit_hand(sol, side, rotated, local_fwd, wrist_axes, segment, fps)
        surface = {name: (rotated @ rest[name][0].T, np.zeros_like(wrist), rest[name][1])}
        _pose_fingers(arm, side, palm, across, radius, wrap, extend, curves, surface)
        sol[name] = _limit_hand(sol, side, _fit_to_ball(rotated, wrist, ball, radius, hand_mesh, surface, grip_intent > 0), local_fwd, wrist_axes, segment, fps), wrist, hand
    for side, (local_fwd, wrist_axes, contact) in hand_axes.items():
        name, fore = "hand_" + side, "lowerarm_" + side
        R, wrist, hand = sol[name]
        # Smooth relative to the actual posed forearm. Limiting its twist
        # afterwards made the wrist inherit a roll that never got rendered.
        F, elbow, end = sol[fore]
        fore_across = rest[fore][0].T @ (rest[name][0] @ wrist_axes[1])
        F = _limit_twist(F, fore_across, sol["upperarm_" + side][1], elbow, end,
                         1.0 if side == "r" else -1.0, segment, fps)
        sol[fore] = F, elbow, end
        steady = _steady_rotation(R, F, segment, fps)
        if contact.any():
            # A firm grip tracks the ball. A lagging forearm-space filter
            # would peel the palm off whenever the elbow swivels.
            # In world space both the arm and wrist contribute to the turn.
            world = _steady_rotation(R, np.broadcast_to(np.eye(3), R.shape), segment, fps, rate=2 * _HAND_TURN_RATE)
            delta = Rotation.from_matrix(world @ steady.transpose(0, 2, 1)).as_rotvec()
            steady = Rotation.from_rotvec(delta * contact[:, None]).as_matrix() @ steady
        sol[name] = _limit_hand(sol, side, steady, local_fwd, wrist_axes, segment, fps), wrist, hand
    _smooth_finger_curves(curves, segment, fps)
    free = (intent == 0) & (swats["l"] == 0) & (swats["r"] == 0)
    reach = _overhead_reach(joints, J, ball, radius, free, segment, fps)
    if len(reach):
        # Aim before skin clearance so the fingers still respect the ball.
        left = _nrm(joints[reach, J["l_shoulder"]] - joints[reach, J["r_shoulder"]])
        ahead = np.cross(left, [0., 0., 1.])
        for side, (forward, axes, _) in hand_axes.items():
            name = "hand_" + side
            R, wrist, hand = sol[name]
            shoulder, elbow = sol["upperarm_" + side][1:]
            sign = 1. if side == "r" else -1.
            arm = _nrm(wrist[reach] - elbow[reach])
            # Keep the thumbs inside the catch window even when the ball
            # passes directly over one hand, where its ray cannot define roll.
            normal = _nrm(sign * left + 0.6 * ahead + 0.85 * _nrm(ball[reach] - wrist[reach]))
            target = _frame(normal, arm) @ _frame(axes[0], forward).T
            R = R.copy()
            valid = np.linalg.norm(np.cross(normal, arm), axis=1) > 1e-5
            idx = reach[valid]
            R[idx] = _grip_limits(target[valid], shoulder[idx], elbow[idx], wrist[idx], forward, axes, sign)
            sol[name] = R, wrist, hand
    if hand_mesh is not None:
        for side in hand_axes:
            _clear_ball(sol, side, rest, bones, curves, ball, radius, hand_mesh, segment, fps,
                        blocks[side], joints, J, height)
    # Split a shared grip in the plane between the keyed hands. Compute
    # both sides before either wrist is reseated, so hand order is irrelevant.
    split = None
    if len(hand_axes) == 2:
        shared = (hand_axes["l"][2] > 0) & (hand_axes["r"][2] > 0)
        split = _nrm(sol["hand_l"][2] - sol["hand_r"][2]) * shared[:, None]
    for side, (local_fwd, wrist_axes, contact) in hand_axes.items():
        name, fore, sign = "hand_" + side, "lowerarm_" + side, 1.0 if side == "r" else -1.0
        shoulder, (_, elbow, end), (R, wrist, hand) = sol["upperarm_" + side][1], sol[fore], sol[name]
        fore_axis = _nrm(end - elbow)
        R = _limit_wrist(R, local_fwd, fore_axis)
        if contact.any():
            # Mesh clearance and twist limits can reintroduce a one-frame
            # flip. Bound that correction while preserving pinned blocks.
            R = _limit_twist(R, wrist_axes[1], shoulder, elbow, end, sign, segment, fps)
            world = _steady_rotation(R, np.broadcast_to(np.eye(3), R.shape), segment, fps, rate=2 * _HAND_TURN_RATE)
            R = _limit_wrist(np.where((swats[side] > 0)[:, None, None], R, world), local_fwd, fore_axis)
        sol[name] = _limit_twist(R, wrist_axes[1], shoulder, elbow, end, sign, segment, fps), wrist, hand
        if hand_mesh is not None and contact.any():
            _seat_grip(sol, side, rest, bones, curves, hand_mesh, ball, radius, contact, segment, fps,
                       local_fwd, wrist_axes, swats[side] > 0, None if split is None else -sign * split)
        pinned = (contact > 0) | (swats[side] > 0)
        if height is not None:
            _ease_arm_travel(sol, side, ball, radius, pinned, segment, fps, height)
        # A twist clamp or a change in the elbow's bend plane can still pop
        # the wrist after the grip solve. Keep the posed hand fixed at contact.
        R, wrist, hand = sol[name]
        F, elbow, end = sol[fore]
        if len(reach):
            F = _carry_reach_roll(F, R, rest[name][0].T @ rest[fore][0], end - elbow, reach, segment, fps)
        R, F, el = _ease_wrist_turns(R, F, shoulder, elbow, end, local_fwd, wrist_axes, sign, pinned, segment, fps)
        wr = wrist
        if height is not None:
            fixed = pinned | (np.linalg.norm(wrist - ball, axis=1) < radius + 0.23)
            move = _head_clearance(R @ local_fwd, wrist, shoulder, joints[:, J["head"]], height, fixed, segment, fps)
            el, wr = _redirect_free_hand(R, F, shoulder, el, wrist, local_fwd, wrist_axes, sign, fixed, segment, fps, move)
        if el is not elbow:
            upper = "upperarm_" + side
            sol[upper] = _swing(elbow - shoulder, el - shoulder) @ sol[upper][0], shoulder, el
        if len(reach):
            upper = "upperarm_" + side
            U = _carry_reach_roll(sol[upper][0], F, rest[fore][0].T @ rest[upper][0], el - shoulder, reach, segment, fps)
            sol[upper] = U, shoulder, el
        sol[name], sol[fore] = (R, wr, hand + (wr - wrist)), (F, el, wr)
    same = segment[1:] == segment[:-1]
    approach = np.zeros(len(frames), bool)
    approach[:-1] = same & (intent[:-1] > 0) & (intent[:-1] < intent[1:])
    if (len(reach) or approach.any()) and height is not None and hand_mesh is not None and len(hand_axes) == 2:
        # Keep fingers apart on the approach to a catch and on the way
        # down after a miss. A clap still needs hand-to-hand contact.
        recovery = np.zeros(len(frames), bool)
        recovery[reach] = True
        for _ in range(round(0.4 * fps)):
            recovery[1:] |= same & free[1:] & recovery[:-1]
        fixed = ~(recovery | approach)
        for side, (_, _, contact) in hand_axes.items():
            fixed |= (contact > 0) | (swats[side] > 0)
            fixed |= np.linalg.norm(sol["hand_" + side][1] - ball, axis=1) < radius + 0.23
        move = _hand_separation(sol, rest, bones, curves, hand_mesh, height, fixed, segment, fps)
        if move is not None:
            for side, (forward, axes, _) in hand_axes.items():
                upper, fore, name = "upperarm_" + side, "lowerarm_" + side, "hand_" + side
                sign = 1. if side == "r" else -1.
                U, shoulder, elbow = sol[upper]
                F, (R, wrist, hand) = sol[fore][0], sol[name]
                el, wr = _redirect_free_hand(R, F, shoulder, elbow, wrist, forward, axes, sign,
                                             fixed, segment, fps, -sign * move)
                sol[upper] = _swing(elbow - shoulder, el - shoulder) @ U, shoulder, el
                sol[fore], sol[name] = (F, el, wr), (R, wr, hand + (wr - wrist))
    if height is not None and hand_mesh is not None and len(hand_axes) == 2:
        # Only the hand actually carrying the ball should be pulled back
        # to its surface. The softer anticipation curve also covers free flight.
        grip = {s: (intent == 1) & (np.linalg.norm(joints[:, J[s + "_hand"]] - ball, axis=1) < 0.18)
                for s in hand_axes}
        up = _nrm(joints[:, J["head"]] - joints[:, J["neck"]])
        facing = _nrm(np.cross(joints[:, J["l_ear"]] - joints[:, J["r_ear"]], up))
        head = sol["head"][1] + height * (0.016 * up + 0.012 * facing)
        _finish_arms(sol, rest, bones, curves, hand_mesh, hand_axes, ball, radius, grip, blocks, head, segment, fps, height, loading)
        torso = _nrm(joints[:, J["neck"]] - joints[:, J["chest"]])
        front = _frame(torso, sol["upperarm_l"][1] - sol["upperarm_r"][1])[:, :, 2]
        skull = sol["head"][1] + height * (.016 * torso + .012 * front)
        for side, (forward, (_, across), _) in hand_axes.items():
            near = np.linalg.norm(sol["hand_" + side][1] - ball, axis=1) < radius + .15
            _protect_raised_elbow(sol, side, skull, height, grip[side] & near, segment, fps)
            rotation, wr, _ = sol["hand_" + side]
            _, sh, el = sol["upperarm_" + side]
            obstacles = skull, sol["pelvis"][1], sol["neck_01"][1], height
            pole = _fit_elbow_roll(sh, el, wr, rotation @ across, rotation @ forward,
                                   1. if side == "r" else -1., segment, fps, obstacles)
            if pole is not el:
                _place_arm(sol, side, pole, wr, rotation)
            _turn_forearm_grip(sol, side, hand_axes[side], ball, skull, height, segment, fps)
    return curves


def _protect_raised_elbow(sol, side, skull, height, grip, segment, fps):
    """Make room between the elbow and temple during a high, nearly straight reach."""
    _, sh, el = sol["upperarm_" + side]
    rotation, wr, _ = sol["hand_" + side]
    line = _nrm(wr - sh)
    away = el - skull
    d = np.linalg.norm(away, axis=1)
    near = grip & (d < .08 * height)
    if not near.any():
        return
    # The grip is fixed. Move perpendicular to the shoulder-wrist line,
    # keeping the change of length second order on a straight arm.
    normal = _nrm(away - line * np.sum(line * away, axis=1, keepdims=True))
    amount = np.where(near, np.clip(.092 * height - d, 0., .024 * height), 0.)
    for direction in (-1, 1):
        for i in range(1, len(el)):
            a, b = (i - 1, i) if direction > 0 else (-i, -i - 1)
            if segment[a] == segment[b] and grip[b]:
                amount[b] = max(amount[b], amount[a] - .54 / fps)
    _place_arm(sol, side, el + amount[:, None]*normal, wr, rotation)


def _blend_turns(rotation, valid, mobility, limit):
    """Spread a turn across its neighbours, preferring frames without a grip."""
    for _ in range(52):
        i, excess = _excess_turns(rotation, valid, limit)
        if not len(i):
            break
        j = i + 1
        correction = np.zeros((len(rotation), 3))
        step = excess / (mobility[i] + mobility[j])[:, None]
        correction[i] += step
        correction[j] -= step
        k = np.flatnonzero(np.any(correction, axis=1))
        delta = correction[k] * (0.7 * mobility[k, None])
        rotation[k] = Rotation.from_rotvec(delta).as_matrix() @ rotation[k]


def _separation_plane(left, right, axes):
    """Find a plane between the posed fingers, including when the arms cross."""
    # Use hand-local axes as well as the line of centres. A lateral push
    # alone can put the fingers through one another during a crossed gesture.
    centre = left.mean(1) - right.mean(1)
    normals = np.stack([_nrm(centre), *axes], axis=2)
    # Bound temporary storage on long clips. Coincident wrists and
    # centroids give zero axes, which cannot be separating planes.
    gaps = np.empty((len(left), 2 * normals.shape[2]))
    for start in range(0, len(left), 128):
        s = slice(start, start + 128)
        a, b = left[s] @ normals[s], right[s] @ normals[s]
        gaps[s] = np.concatenate([a.min(1) - b.max(1), b.min(1) - a.max(1)], axis=1)
    gaps[np.tile(np.linalg.norm(normals, axis=1) < 1e-6, (1, 2))] = -np.inf
    best = gaps.argmax(1)
    row = np.arange(len(left))
    n = normals.shape[2]
    return normals[row, :, best % n] * np.where(best < n, 1., -1.)[:, None], gaps[row, best]


def _ease_displacement(wrist, valid, mobility, fps):
    """Project velocity and change in velocity limits onto movable samples."""
    for weights, links, limit in (((-1, 1), valid, 8.0), ((1, -2, 1), valid[1:] & valid[:-1], 5.9)):
        delta = np.diff(wrist, n=len(weights)-1, axis=0)
        length = np.linalg.norm(delta, axis=1)
        i = np.flatnonzero(links & (length > limit / fps))
        if len(i):
            scale = sum(w*w * mobility[i+j] for j, w in enumerate(weights))
            step = delta[i] * ((1 - limit / (fps * length[i])) / scale)[:, None]
            for j, w in enumerate(weights):
                wrist[i+j] -= 0.7 * w * mobility[i+j, None] * step


def _closest_skin(offset, origin):
    points = offset + origin[:, None]
    square = np.einsum("tvi,tvi->tv", points, points)
    nearest = points[np.arange(len(points)), square.argmin(1)]
    return _nrm(nearest), np.linalg.norm(nearest, axis=1)


def _prepare_palm(rotation, shoulder, elbow, wrist, axes, side, ball, radius, free):
    """Turn towards an approaching ball where the wrist has room to do so."""
    forward, (palm, across), _ = axes
    direction = ball - wrist - (rotation @ forward) * 0.07
    toward = _nrm(direction)
    normal = rotation @ palm
    angle = np.arccos(np.clip(np.sum(normal * toward, axis=1), -1., 1.))
    # A ball passing behind the arm shouldn't pull the hand through a
    # half-turn. Fade the correction with distance and available leverage.
    weight = np.clip((radius + 0.12 - np.linalg.norm(direction, axis=1)) / 0.07, 0., 1.)
    weight *= np.clip((np.radians(115) - angle) / np.radians(30), 0., 1.)
    turn = weight * np.clip(angle - np.radians(48), 0., np.radians(26))
    i = np.flatnonzero(free & (turn > 0.))
    if len(i):
        swing = _axis_rotation(_nrm(np.cross(normal[i], toward[i])), turn[i])
        target = _grip_limits(swing @ rotation[i], shoulder[i], elbow[i], wrist[i], forward,
                              (palm, across), 1. if side == "r" else -1.)
        better = np.sum((target @ palm - normal[i]) * toward[i], axis=1) > 0.
        rotation[i[better]] = target[better]


def _open_palm(bones, curves, side, palm, weight):
    """Reduce the baked curl so two open hands can meet at the pads."""
    for digit in _FINGERS:
        base, tip = digit + "01_" + side, digit + "03_" + side
        if base not in bones or tip not in bones:
            continue
        bone = bones[base]
        ray = _nrm(np.asarray(bones[tip].tail_local) - np.asarray(bone.head_local))
        # Leave the distal joints relaxed. The thumb starts farther out
        # of plane and otherwise stops both palms well before contact.
        target = _nrm(ray - palm * max(0., ray @ palm - (0.105 if digit == "thumb_" else 0.21)))
        basis = np.asarray(bone.matrix_local)[:3, :3]
        delta = Rotation.from_matrix(basis.T @ _swing(ray, target) @ basis).as_rotvec()
        key = f'pose.bones["{base}"].rotation_quaternion'
        q = np.stack([curves.get((key, i), np.full(len(weight), float(i == 0))) for i in range(4)], 1)
        posed = Rotation.from_rotvec(weight[:, None] * delta) * Rotation.from_quat(q, scalar_first=True)
        result = posed.as_quat(scalar_first=True)
        result[weight == 0] = q[weight == 0]
        for i, values in enumerate(result.T):
            curves[key, i] = values


def _paired_reach(sol, rest, bones, curves, axes, ball, radius, held, blocks, same, fps, height):
    """Give hands meeting in front of the chest a shared bend and palm frame."""
    ls, le = sol["upperarm_l"][1:]
    rs, re = sol["upperarm_r"][1:]
    lw, rw = sol["hand_l"][1], sol["hand_r"][1]
    center = (ls + rs) * 0.5
    mid = (lw + rw) * 0.5
    lateral = _nrm(ls - rs)
    ahead = _nrm(np.cross(lateral, [0., 0., 1.]))
    up = np.cross(ahead, lateral)

    def dot(a, b):
        return np.sum(a * b, axis=1)

    together = held["l"] & held["r"]
    free = ~(held["l"] | held["r"] | blocks["l"] | blocks["r"])
    # Distinguish an empty-handed closing gesture from hands crossing at
    # different heights or reaching for a live ball.
    close = (free & (np.linalg.norm(lw - rw, axis=1) < 0.046 * height)
             & (dot(mid - center, ahead) > 0.09 * height)
             & (np.abs(dot(lw - rw, up)) < 0.02 * height)
             & (np.linalg.norm(mid - ball, axis=1) > radius + 0.22))
    # A braced pose can put the wrists in reverse order at waist height,
    # pulling both forearms through the ribcage. Keep the hands in front.
    crossed = (free & (dot(lw - rw, lateral) < 0.) & (dot(mid - center, ahead) > 0.06 * height)
               & (dot(mid - center, up) > -0.21 * height)
               & (np.abs(dot(lw - rw, up)) < 0.05 * height)
               & (np.linalg.norm(mid - ball, axis=1) > radius + 0.22))
    close |= crossed
    # A low, two-handed gather can inherit an inverted elbow pole. Both
    # elbows lead the wrists, leaving fingers pointing back into the body.
    high = np.minimum(dot(le - ls, up), dot(re - rs, up)) > -0.07 * height
    folded = (together & high & (dot(ball - center, up) < -0.06 * height)
              & (dot(ball - center, ahead) > 0.03 * height)
              & (dot(le + re - lw - rw, ahead) > -0.10 * height))
    # A guide arm crossing the chest sometimes folds back on itself
    # even when the other elbow stays low. Give both wrists space on
    # the local sides of the ball before solving the elbow poles.
    leading = np.maximum(dot(le-lw, ahead), dot(re-rw, ahead))
    folded |= (together & (dot(ball-center, ahead) > .12 * height)
               & (dot(ball-center, up) < .025 * height)
               & ((leading > -.018 * height) |
                  ((np.abs(dot(ball-center, lateral)) > .035 * height)
                   & (dot(ball-center, ahead) < .25 * height))))
    if not (close | folded).any():
        return close

    def envelope(mask, allowed, seconds):
        weight = mask.astype(float)
        step = 1. / (seconds * fps)
        for _ in range(math.ceil(seconds * fps)):
            weight[1:] = np.maximum(weight[1:], (weight[:-1] - step) * same * allowed[1:])
            weight[:-1] = np.maximum(weight[:-1], (weight[1:] - step) * same * allowed[:-1])
        return np.clip(1.6 * weight, 0., 1.)

    meet = envelope(close, free & (np.linalg.norm(mid - ball, axis=1) > radius + 0.22), 0.22)
    meet *= np.clip((dot(mid - center, up) / height + 0.21) / 0.12, 0., 1.)
    brace = envelope(crossed, free, 0.22)
    meet = np.maximum(meet, brace)
    gather = envelope(folded, together | free, 0.29)
    blend = np.maximum(meet, gather)
    idx = np.flatnonzero(blend > 0.)
    if not len(idx):
        return np.zeros_like(close)
    width = np.maximum(0., dot(lw - rw, lateral) * 0.5)
    lift = np.clip(dot(mid - center, up) / height * 4. + 0.45, -1., 0.8)
    direction = _nrm(ahead + lift[:, None] * up)
    take = gather > meet
    grip = take & together
    for side, sign in (("l", 1.), ("r", -1.)):
        forward, (palm, _), _ = axes[side]
        out = sign * lateral
        sh, el = sol["upperarm_" + side][1:]
        R, wr, _ = sol["hand_" + side]
        # Finger rays stay parallel on approach. During a grip the palm
        # wraps around the flank of the ball with the thumb uppermost.
        finger = _nrm(ahead + (0.78 - 0.36 * brace[:, None]) * up)
        normal = -out.copy()
        if meet.any():
            _open_palm(bones, curves, side, rest["hand_" + side][0] @ palm, meet)
        target = mid + out * np.maximum(width - 0.007 * height, 0.012 * height)[:, None]
        target += brace[:, None] * (out * 0.052 * height + ahead * 0.049 * height)
        across = np.clip(-dot(ball-center, out) / height * 4., 0., .8)
        finger[take] = _nrm(direction[take] + (.03 - across[take, None]) * out[take])
        normal[take] = _nrm(-out[take] + (.03 - across[take, None]) * direction[take])
        target[take] = wr[take]
        target[grip] = ball[grip] - (radius + 0.03) * normal[grip] - 0.045 * height * finger[grip]
        goal = _frame(finger[idx], normal[idx]) @ _frame(forward, palm).T
        delta = Rotation.from_matrix(goal @ R[idx].transpose(0, 2, 1)).as_rotvec()
        rot = R.copy()
        rot[idx] = Rotation.from_rotvec(delta * blend[idx, None]).as_matrix() @ R[idx]
        elbow, wrist = el.copy(), wr.copy()
        goal_wrist = wr[idx] + blend[idx, None] * (target[idx] - wr[idx])
        elbow[idx], wrist[idx] = _grip_ik(sh[idx], el[idx], wr[idx], goal_wrist)
        # Swivel about shoulder-to-wrist so both bone lengths are preserved.
        line = _nrm(wrist[idx] - sh[idx])
        pivot = sh[idx] + dot(elbow[idx] - sh[idx], line)[:, None] * line
        pole = -up[idx] - 0.55 * ahead[idx] + (0.55 + 1.7 * brace[idx, None]) * out[idx]
        pole -= dot(pole, line)[:, None] * line
        offset = elbow[idx] - pivot
        angle = np.arctan2(dot(np.cross(offset, pole), line), dot(offset, pole))
        swing = _axis_rotation(line, angle * blend[idx])
        elbow[idx] = pivot + np.einsum("tij,tj->ti", swing, offset)
        _place_arm(sol, side, elbow, wrist, rot)
        # Carry pronation into the forearm so the skin doesn't twist at
        # the wrist when the palms turn towards one another.
        fore = "lowerarm_" + side
        F = sol[fore][0]
        neutral = rot[idx] @ rest["hand_" + side][0].T @ rest[fore][0]
        axis = _nrm(wrist[idx] - elbow[idx])
        goal = _swing(neutral[:, :, 1], axis) @ neutral
        delta = Rotation.from_matrix(goal @ F[idx].transpose(0, 2, 1)).as_rotvec()
        F[idx] = Rotation.from_rotvec(delta * blend[idx, None]).as_matrix() @ F[idx]
    return (meet > 0.95) & ~take


def _resting_palm(sol, side, rotation, forward, palm, free, valid, height):
    """Relax a dangling arm with fingers down and the palm facing the thigh."""
    out = _nrm(sol["upperarm_" + side][1] - sol["upperarm_" + ("r" if side == "l" else "l")][1])
    up = _nrm(sol["neck_01"][1] - sol["pelvis"][1])
    wrist = sol["hand_" + side][1]
    sh, el = sol["upperarm_" + side][1:]
    down = _nrm(wrist - el)
    drop = np.sum((sh - wrist) * up, 1) / height
    weight = np.clip((drop - 0.19) / 0.065, 0., 1.) * free
    weight *= np.clip((-np.sum(down * up, 1) - 0.52) / 0.26, 0., 1.)
    if not weight.any():
        return
    for _ in range(2):
        weight[:-1] = np.where(valid, np.minimum(weight[:-1], weight[1:] + .32), weight[:-1])
        weight[1:] = np.where(valid, np.minimum(weight[1:], weight[:-1] + .32), weight[1:])
    direction = _nrm(down * 0.58 - up * 0.42 + out * 0.11)
    goal = _frame(direction, -out) @ _frame(forward, palm).T
    i = np.flatnonzero(weight)
    delta = Rotation.from_matrix(goal[i] @ rotation[i].transpose(0, 2, 1)).as_rotvec()
    rotation[i] = Rotation.from_rotvec(delta * weight[i, None]).as_matrix() @ rotation[i]


def _hand_body_planes(sol, wrist, skin, side, height):
    """Separate the entire hand from the fitted torso and both short legs.

    Use a fixed tangent plane for each nearby body segment so the hand
    stays on the same side while the grip and velocity constraints iterate.
    """
    up = _nrm(sol["neck_01"][1] - sol["pelvis"][1])
    lateral = _nrm(sol["upperarm_l"][1] - sol["upperarm_r"][1])
    front = _nrm(np.cross(lateral, up))
    center = wrist + skin.mean(1)
    planes = []
    for name in ("pelvis", "thigh_" + side, "thigh_" + ("r" if side == "l" else "l")):
        trunk = name == "pelvis"
        start, end = sol[name][1:]
        if trunk:
            start = start + front * (0.012 * height)
            end = sol["neck_01"][1] + front * (0.012 * height) - up * (0.046 * height)
        else:
            end = start + .85 * (end - start)
        axis = end - start
        along = np.clip(np.sum((center-start)*axis, 1) / np.maximum(np.sum(axis*axis, 1), 1.e-8), 0., 1.)
        origin = start + along[:, None] * axis
        delta = center - origin
        near = np.flatnonzero(np.linalg.norm(delta, axis=1) < height * .19)
        if not len(near):
            continue
        normal = _nrm(delta[near])
        if trunk:
            # Upright cross-section is wider across the shoulders.
            width = np.sum(normal*lateral[near], 1)
            radius = height * (.094 + .024 * width**2)
        else:
            # At a raised knee the hand can cross from the outer to the
            # inner half of the leg. Route it over the knee rather than
            # switching directly between opposite tangent planes.
            if name == "thigh_" + side:
                out = lateral[near] if side == "l" else -lateral[near]
                raised = np.clip(.9 + np.sum(_nrm(axis[near]) * up[near], 1), 0., .6)
                through = np.clip(1. - np.linalg.norm(delta[near], axis=1) / (.1 * height), 0., 1.)
                sideward = np.sum(normal * out, 1)
                weight = raised * through * np.clip(1.4 - np.abs(sideward), 0., 1.)
                normal = _nrm(normal + weight[:, None] * (3. * up[near] + 2. * out))
            radius = height * (.102 - .016 * along[near])
            if name == "thigh_" + side:
                radius += height * .026 * raised
        # The finite capsule caps also constrain a finger angled down
        # from above the leg or toward the top edge of the jersey.
        reach = np.einsum("tvi,ti->tv", skin[near], normal).min(1)
        bound = np.sum(normal * origin[near], 1) + radius - reach
        planes.append((near, normal, bound))
    return planes


def _clear_arm_bend(sol, shoulder, elbow, wrist, head, height, valid, fps, side, fingers=None, thumb=None):
    """Choose a continuous elbow swivel on the two-bone IK circle.

    A reachable hand target may have two plausible bend directions, one
    of which runs through the chest. Score the whole arm at several angles
    and carry the cost of the transition between consecutive frames.
    """
    line = _nrm(wrist - shoulder)
    pivot = shoulder + np.sum((elbow - shoulder) * line, 1, keepdims=True) * line
    offset = elbow - pivot
    pelvis = sol["pelvis"][1]
    up = _nrm(sol["neck_01"][1] - pelvis)
    lat = _nrm(sol["upperarm_l"][1] - sol["upperarm_r"][1])
    front = _nrm(np.cross(lat, up))
    out = lat if side == "l" else -lat
    root = pelvis + height * .012 * front
    trunk_length = np.linalg.norm(sol["neck_01"][1] - pelvis, axis=1) - .052 * height

    def obstruction(poles):
        depth = np.zeros(poles.shape[:2])
        for other, fraction in ((shoulder, .55), (shoulder, .82), (shoulder, 1.), (wrist, .68), (wrist, .35)):
            point = other[:, None] * (1 - fraction) + fraction * poles
            delta = point - root[:, None]
            z = np.clip(np.einsum("tki,ti->tk", delta, up), 0., trunk_length[:, None])
            delta -= z[..., None] * up[:, None]
            chest = .112 * height - np.linalg.norm(delta, axis=2)
            skull = .105 * height - np.linalg.norm(point - head[:, None], axis=2)
            depth = np.maximum(depth, np.maximum(chest, skull))
        return depth

    direction = _nrm(wrist - elbow)
    fast = valid & (np.sum(direction[1:] * direction[:-1], axis=1) < .68)
    folded = fingers is not None and np.any(np.sum(direction * fingers, 1) < .55)
    sign = 1. if side == "r" else -1.
    if not folded and not fast.any() and not (obstruction(elbow[:, None]) > .001).any():
        if thumb is None:
            return elbow
        roll, bend, _ = _thumb_roll(shoulder, elbow, wrist, thumb, sign)
        if not np.any((bend > np.radians(20)) & ((roll > _TWIST[1]) | (roll < -_TWIST[0]))):
            return elbow
    angles = np.arange(36) * (np.pi / 18)
    poles = (pivot[:, None] + offset[:, None] * np.cos(angles)[None, :, None] +
             np.cross(line, offset)[:, None] * np.sin(angles)[None, :, None])
    depth = obstruction(poles)
    # Prefer an outboard elbow over a backward or inverted bend.
    outward = np.einsum("tki,ti->tk", poles - shoulder[:, None], out)
    scale = np.linalg.norm(poles - elbow[:, None], axis=2)
    cost = (depth * 22.)**2 + scale**2 + 1.5 * np.minimum(outward + .02, 0.)**2
    if fingers is not None:
        cosine = np.einsum("tki,ti->tk", _nrm(wrist[:, None] - poles), fingers)
        cost += 3.2 * np.maximum(.62 - cosine, 0.)**2
    if thumb is not None:
        # Forearm roll depends on the elbow plane. Swivelling the elbow
        # about the shoulder-wrist line can recover a natural thumb angle
        # without moving the hand or any of its contacts.
        roll, bend, _ = _thumb_roll(shoulder[:, None], poles, wrist[:, None], thumb[:, None], sign)
        excess = roll - np.clip(roll, -_TWIST[0], _TWIST[1])
        cost += np.clip((np.degrees(bend) - 15.) / 10., 0., 1.) * 2. * excess**2
    relative = poles - shoulder[:, None]
    edges = np.empty_like(cost, dtype=int)
    for i in np.flatnonzero(valid):
        travel = np.linalg.norm(relative[i, :, None] - relative[i+1, None], axis=-1)
        current = _nrm(wrist[i] - poles[i])
        following = _nrm(wrist[i+1] - poles[i+1])
        rapid = np.maximum(current @ -following.T + .72, 0.)
        effort = 45. * rapid**2 + 1.8 * travel**2 + 20. * np.maximum(travel - 5.8 / fps, 0.)**2
        path = cost[i, :, None] + effort
        edges[i+1] = path.argmin(0)
        cost[i+1] += path.min(0)
    choice = cost.argmin(1)
    for i in np.flatnonzero(valid)[::-1]:
        choice[i] = edges[i+1, choice[i+1]]
    return poles[np.arange(len(poles)), choice]


def _open_folded_grip(sol, side, ball, radius, segment, fps, held, forward):
    """Roll a tightly folded grip around the ball, preserving palm and fingertip contact."""
    R, wr, _ = sol["hand_" + side]
    _, sh, el = sol["upperarm_" + side]
    ray = wr - ball
    flex = np.degrees(np.arccos(np.clip(np.sum(_nrm(el - sh) * _nrm(wr - el), axis=1), -1., 1.)))
    near = held & (np.linalg.norm(ray, axis=1) < radius + .155)
    if not np.any(near & (flex > 150.)):
        return
    up = _nrm(sol["neck_01"][1] - sol["pelvis"][1])
    lat = _nrm(sol["upperarm_l"][1] - sol["upperarm_r"][1])
    sign = 1 if side == "l" else -1
    out = sign * lat
    front = _nrm(np.cross(lat, up))
    # Low grips need room beside the chest. Do not pull a high catch down.
    low = np.clip(np.sum((sh - ball) * up, axis=1) / radius, 0., 1.)
    angle = np.where(near, low * np.clip((flex - 150.) * .027, 0., .40), 0.)
    # Ease the rotation into and out of the fold within the same hold.
    for direction in (-1, 1):
        for i in range(1, len(angle)):
            a, b = (i - 1, i) if direction > 0 else (-i, -i - 1)
            if near[b] and segment[a] == segment[b]:
                angle[b] = max(angle[b], angle[a] - 2.75 / fps)
    idx = np.flatnonzero(angle > 0)
    if not len(idx):
        return
    axis = _nrm(np.cross(ray[idx], out[idx] + .7 * front[idx]))
    swing = _axis_rotation(axis, angle[idx])
    orbit = np.einsum("tij,tj->ti", swing, ray[idx])
    target = ball[idx] + orbit
    # Turn inward-pointing fingers toward the front around the new ball
    # ray. A rigid rotation about that ray cannot disturb the grip.
    radial = _nrm(orbit)
    finger = (swing @ R[idx]) @ forward
    inward = sign * np.sum(np.cross(finger, front[idx]) * radial, axis=1)
    roll = np.clip(inward, 0., 1.55 * angle[idx])
    swing = _axis_rotation(radial, sign * roll) @ swing
    elbow, wrist = _grip_ik(sh[idx], el[idx], wr[idx], target)
    # Never exchange one fold for a deeper one or break fingertip contact
    # when the new target lies outside the arm's reachable shell.
    valid = ((np.linalg.norm(wrist - sh[idx], axis=1) > np.linalg.norm(wr[idx] - sh[idx], axis=1)) &
             (np.linalg.norm(wrist - target, axis=1) < 1e-6))
    # Swivel the elbow toward the finger direction on its two-bone circle.
    # A vanishing projection or an opposite pole has no stable swivel.
    line = _nrm(wrist - sh[idx])
    pivot = sh[idx] + line * np.sum((elbow - sh[idx]) * line, axis=1, keepdims=True)
    offset = elbow - pivot
    weight = np.minimum(angle[idx, None] / .24, 1.)
    pole = np.einsum("tij,tj->ti", swing, -(R[idx] @ forward))
    pole = _nrm(pole - line * np.sum(line * pole, axis=1, keepdims=True))
    unit = _nrm(offset)
    weight *= np.clip((np.sum(unit * pole, axis=1, keepdims=True) - .5) * 3., 0., 1.)
    pole = unit * (1 - weight) + weight * pole
    # Avoid hiking a folded elbow above the shoulder on a low grip.
    rise = np.sum(pole * up[idx], axis=1)
    vertical = up[idx] - line * np.sum(up[idx] * line, axis=1, keepdims=True)
    pole -= vertical * np.clip(rise - .06, 0., angle[idx])[:, None]
    elbow = pivot + _nrm(pole) * np.linalg.norm(offset, axis=1, keepdims=True)
    new_el, new_wr, rot = el.copy(), wr.copy(), R.copy()
    moving = idx[valid]
    new_el[moving], new_wr[moving], rot[moving] = elbow[valid], wrist[valid], swing[valid] @ R[moving]
    _place_arm(sol, side, new_el, new_wr, rot)


def _relax_free_wrist(rotation, shoulder, elbow, wrist, axes, sign, free, valid, fps):
    """Ease a sideways kink left by the last elbow swivel, without twisting a grip."""
    forward, (palm, across), _ = axes
    forearm = _nrm(wrist - elbow)
    finger = rotation @ forward
    along = np.sum(finger * forearm, axis=1)
    lateral = np.sum(np.cross(rotation @ palm, finger) * forearm, axis=1)
    deviation = np.abs(np.arctan2(lateral, along))
    twist, flex, _ = _forearm_twist(rotation, across, shoulder, elbow, wrist, sign)
    rolled = (np.abs(twist) > np.radians(95)) & (flex > np.radians(25))
    need = free & (rolled | (deviation > np.radians(38)) | (along < np.cos(np.radians(55))))
    if not need.any():
        return rotation
    limited = _limit_wrist(rotation, forward, forearm, palm, across)
    roll = np.where(rolled, np.clip(twist, -_TWIST[0], _TWIST[1]) - twist, 0.)
    limited = _axis_rotation(forearm, sign * np.clip(roll, -.54, .54)) @ limited
    offset = Rotation.from_matrix(limited @ rotation.transpose(0, 2, 1)).as_rotvec()
    offset[~need] = 0.
    # Spread the correction into neighbouring free frames. Keep the original
    # angular budget even at the edge of a catch, block or camera cut.
    desired = offset.copy()
    for _ in range(max(1, round(.08 * fps))):
        change = .22 * np.diff(offset, axis=0) * valid[:, None]
        offset[:-1] += change
        offset[1:] -= change
        offset[~free] = 0.
        offset[need] += .45 * (desired[need] - offset[need])
    result = Rotation.from_rotvec(offset).as_matrix() @ rotation
    _blend_turns(result, valid, free.astype(float) + 1e-6, np.radians(41))
    result[~free] = rotation[~free]
    return result


def _ease_free_elbow(shoulder, elbow, wrist, free, valid, fps):
    """Round an isolated reversing elbow without pulling the hand off its path."""
    local = elbow - shoulder
    velocity = np.diff(local, axis=0) * fps
    reversal = np.sum(velocity[1:] * velocity[:-1], axis=1) < 0
    jerk = np.linalg.norm(np.diff(velocity, axis=0), axis=1)
    idx = np.flatnonzero(reversal & (jerk > 6.) & free[1:-1] & valid[1:] & valid[:-1]) + 1
    if not len(idx):
        return elbow
    # The elbow is restricted to a circle around the shoulder-wrist line.
    axis = _nrm(wrist[idx] - shoulder[idx])
    pole = local[idx] - axis * np.sum(local[idx] * axis, axis=1, keepdims=True)
    correction = (local[idx-1] + local[idx+1] - 2 * local[idx]) * .25
    correction -= axis * np.sum(correction * axis, axis=1, keepdims=True)
    limit = .45 * np.linalg.norm(pole, axis=1, keepdims=True)
    correction *= np.minimum(1., limit / np.maximum(np.linalg.norm(correction, axis=1, keepdims=True), 1e-9))
    result = elbow.copy()
    result[idx] += _nrm(pole + correction) * np.linalg.norm(pole, axis=1, keepdims=True) - pole
    return result


def _center_loose_grip(hands, held, valid, ball, radius, rest, bones, curves, *, refine=False):
    """Move a sustained wrist-only contact onto the base of the fingers."""
    changed = False
    for side, (rotation, wrist, _, _, forward, palm) in hands.items():
        consecutive = held[side][:-1] & held[side][1:] & valid
        depth = np.sum((ball - wrist) * forward, axis=1)
        shallow = depth < .55 * radius
        eligible = shallow.copy()
        if refine:
            # Keep sampling the edges of the hold. A wrist can move
            # lengthwise past the depth threshold while the ball is still
            # off to the thumb side of the fingers.
            for _ in range(2):
                near = eligible[:-1] & consecutive
                eligible[:-1] |= eligible[1:] & consecutive
                eligible[1:] |= near
        idx = np.flatnonzero((np.r_[False, consecutive] | np.r_[consecutive, False]) & eligible)
        if not len(idx):
            continue
        # A cupped hand can support the ball on its thumb and little finger
        # even with a shallow palm angle. Only intervene on an unsupported grip.
        tf = _hand_transforms(rotation, rest, side, bones, curves, idx)
        distances = []
        for digit in _FINGERS:
            names = [f"{digit}{n:02d}_{side}" for n in (1, 2, 3)]
            if not all(name in tf for name in names):
                continue
            points = [tf[name][1] for name in names]
            tip = bones[names[-1]]
            points.append(points[-1] + tf[names[-1]][0] @ (np.asarray(tip.tail_local) - np.asarray(tip.head_local)))
            distances.append(np.linalg.norm(np.stack(points, 1) + (wrist[idx] - ball[idx])[:, None], axis=2).min(1))
        if len(distances) < 2:
            continue
        gap = np.partition(np.stack(distances), 1, axis=0)[1] - radius
        # Aim for the centre of the palm in both tangent directions. The
        # subsequent contact solve controls depth and relative hand speed.
        target = ball[idx] - wrist[idx] - .88 * radius * forward[idx]
        target -= palm[idx] * np.sum(target * palm[idx], axis=1, keepdims=True)
        move = np.minimum(np.linalg.norm(target, axis=1), np.clip(2.8 * (gap - .045), 0., .10))
        if refine:
            # A thumb alone can stop the surface solve while the fingers
            # are still well off to one side. Allow a passing brush, but
            # bring the palm under a sustained load over three or more frames.
            loose = np.zeros(len(ball), bool)
            loose[idx] = (gap > .042) & shallow[idx]
            pair = loose[:-1] & loose[1:] & valid
            run = np.flatnonzero(pair[:-1] & pair[1:])
            if not len(run):
                continue
            loose[:] = False
            loose[run[:, None] + np.arange(3)] = True
            edge = np.zeros(len(ball), bool)
            edge[idx] = (gap > .030) & (np.linalg.norm(target, axis=1) > .55 * radius)
            for _ in range(2):
                near = loose[:-1] & consecutive & edge[1:]
                loose[:-1] |= loose[1:] & consecutive & edge[:-1]
                loose[1:] |= near
            move = np.where(loose[idx], np.minimum(.075, .79 * np.linalg.norm(target, axis=1)), 0.)
        if np.any(move):
            wrist[idx] += move[:, None] * _nrm(target)
            changed = True
    return changed


def _finish_arms(sol, rest, bones, curves, mesh, hand_axes, ball, radius, held, blocks, head, segment, fps, height, loading):
    """Reconcile final finger surfaces and arm motion, including either side of a grip."""
    valid = segment[:-1] == segment[1:]
    opposed = _paired_reach(sol, rest, bones, curves, hand_axes, ball, radius, held, blocks, valid, fps, height)
    hands = {}
    reach = {}
    for side, (forward, (palm, _), _) in hand_axes.items():
        rotation, wrist, _ = sol["hand_" + side]
        rotation = rotation.copy()
        shoulder, elbow = sol["upperarm_" + side][1:]
        if loading[side].any():
            # Tilt a cupped shooting hand as a unit around the ball,
            # maintaining its tangent and every fingertip distance.
            normal = rotation @ palm
            along = _nrm(np.cross(normal, [0., 0., 1.]))
            angle = np.clip(.65-np.arcsin(np.clip(normal[:, 2], -1., 1.)), 0., .72)
            turn = _axis_rotation(along, loading[side] * held[side] * angle)
            target = ball + np.einsum("tij,tj->ti", turn, wrist-ball)
            elbow, wrist = _grip_ik(shoulder, elbow, wrist, target)
            rotation = turn @ rotation
            _place_arm(sol, side, elbow, wrist, rotation)
        free = ~(held[side] | blocks[side])
        mobility = np.where(free, 1., 0.08)
        _prepare_palm(rotation, shoulder, elbow, wrist, hand_axes[side], side, ball, radius, free)
        approaching = held[side].copy()
        for _ in range(max(2, round(.10 * fps))):
            approaching[:-1] |= valid & approaching[1:]
        approaching &= free & (np.linalg.norm(wrist - ball, axis=1) < radius + .39)
        _resting_palm(sol, side, rotation, forward, palm, free & ~approaching, valid, height)
        # Start a low reach before a new grip. A hand waiting beside the
        # thigh otherwise has to travel through it to get to the ball.
        onset = np.flatnonzero(held[side][1:] & ~held[side][:-1] & valid) + 1
        if len(onset):
            goal = wrist.copy()
            for t in onset:
                for j in range(1, min(t, round(fps*.22))+1):
                    if not free[t-j] or not valid[t-j]:
                        break
                    carry = shoulder[t-j] - shoulder[t]
                    d = wrist[t] + carry - wrist[t-j]
                    gap = np.linalg.norm(d)
                    if gap > .09 * height:
                        phase = max(0., 1 - j / (.22 * fps))
                        goal[t-j] += d * phase**2
                        up = _nrm(sol["neck_01"][1][t-j] - sol["pelvis"][1][t-j])
                        # Sweep over a raised thigh rather than crossing its
                        # centre while coming from outside the hip.
                        low = np.clip(.6 - (wrist[t-j] - sol["pelvis"][1][t-j]) @ up / (.15*height), 0., 1.)
                        goal[t-j] += up * min(.12*height, .65*gap) * low * math.sin(math.pi*phase)
            elbow, wrist = _grip_ik(shoulder, elbow, wrist, goal)
            _place_arm(sol, side, elbow, wrist, rotation)
        safe = _clear_arm_bend(sol, shoulder, elbow, wrist, head, height, valid, fps, side)
        if safe is not elbow:
            _place_arm(sol, side, safe, wrist, rotation)
            elbow = safe
        limited = _grip_limits(rotation, shoulder, elbow, wrist, forward, hand_axes[side][1], 1 if side == "r" else -1)
        rotation[free & ~approaching] = limited[free & ~approaching]
        # A grip may need the wrist on the other side of a bent elbow.
        # Share that adjustment with the ball-facing rotation.
        limited = _limit_wrist(rotation, forward, _nrm(wrist - elbow), palm, hand_axes[side][1][1])
        turn = Rotation.from_matrix(limited @ rotation.transpose(0, 2, 1)).as_rotvec()
        turn[approaching] = 0.
        rotation = Rotation.from_rotvec(turn * .65).as_matrix() @ rotation
        if approaching.any():
            # Orient the palm before the ball returns to the fingertips,
            # leaving the previous hand path as the starting tangent.
            toward = _nrm(ball - wrist - .07 * (rotation @ forward))
            normal = rotation @ palm
            angle = np.arccos(np.clip(np.sum(toward*normal, 1), -1., 1.))
            strength = np.clip((.54 - np.linalg.norm(ball-wrist, axis=1)) / .13, 0., 1.)
            delta = (angle - np.radians(43.)).clip(0., np.radians(44.)) * strength
            correction = _axis_rotation(_nrm(np.cross(normal, toward)), delta)
            rotation[approaching] = correction[approaching] @ rotation[approaching]
        _blend_turns(rotation, valid, mobility, min(np.radians(39), 2 * _HAND_TURN_RATE / fps))
        # Project the wrist onto both bounds of the arm's reachable shell.
        # At a chest-high catch the inner bound prevents the elbow folding
        # shut as the finger surfaces settle onto the sphere.
        upper = np.linalg.norm(shoulder - elbow, axis=1)
        lower = np.linalg.norm(wrist - elbow, axis=1)
        minimum = np.sqrt(upper**2 + lower**2 + 2 * upper * lower * np.cos(np.radians(149)))
        reach[side] = shoulder, upper + lower, minimum
        skin = _skin(mesh, _hand_transforms(rotation, rest, side, bones, curves, np.arange(len(wrist))))
        if not skin.shape[1]:
            return
        hands[side] = rotation, wrist.copy(), skin, mobility, rotation @ forward, rotation @ palm

    for attempt in range(4):
        _separate_contacts(sol, hands, reach, opposed, held, blocks, head, ball, radius, valid, fps, height)
        if attempt == 3:
            break
        # Clearing the head can change a grip's normal. Reface the ball
        # and rotate the already skinned vertices rigidly about the wrist
        # before recomputing all the separating planes.
        changed = False
        for side, (rotation, wrist, skin, mobility, forward, palm) in hands.items():
            toward = _nrm(ball - wrist - .07 * forward)
            angle = np.arccos(np.clip(np.sum(toward * palm, 1), -1., 1.))
            bad = held[side] & (angle > np.radians(48.))
            shoulder, elbow = sol["upperarm_"+side][1:]
            wrist0 = sol["hand_"+side][1]
            el, wr = _grip_ik(shoulder, elbow, wrist0, wrist)
            el = _clear_arm_bend(sol, shoulder, el, wr, head, height, valid, fps, side, forward)
            arm = _nrm(wr-el)
            local = np.einsum("tji,tj->ti", rotation, arm)
            # Leave travel for axial roll as the elbow comes round a
            # gather. A forearm swivel alone cannot absorb a large bend.
            fast = valid & (np.sum(local[1:] * local[:-1], 1) < np.cos(np.radians(44.)))
            if not bad.any() and not fast.any():
                continue
            changed = True
            correction = _axis_rotation(_nrm(np.cross(palm[bad], toward[bad])), angle[bad] - np.radians(36.))
            old = rotation.copy()
            rotation[bad] = correction @ rotation[bad]
            if fast.any():
                # Relative wrist flexion is the change of forearm axis in
                # hand coordinates. Spread it before reseating the grip.
                i = np.flatnonzero(fast)
                delta = np.zeros_like(arm)
                change = Rotation.from_matrix(_swing(local[i], local[i+1])).as_rotvec()
                scale = 1 - np.radians(38) / np.linalg.norm(change, axis=1)
                change *= (scale / (mobility[i]+mobility[i+1]))[:, None]
                delta[i] -= change
                delta[i+1] += change
                rotation[:] = rotation @ Rotation.from_rotvec(delta * mobility[:, None]).as_matrix()
            _blend_turns(rotation, valid, mobility, min(np.radians(39), 2 * _HAND_TURN_RATE / fps))
            delta = rotation @ old.transpose(0, 2, 1)
            skin[:] = skin @ delta.transpose(0, 2, 1)
            forward[:] = rotation @ hand_axes[side][0]
            palm[:] = rotation @ hand_axes[side][1][0]
        if not changed:
            break
    if _center_loose_grip(hands, held, valid, ball, radius, rest, bones, curves):
        _separate_contacts(sol, hands, reach, opposed, held, blocks, head, ball, radius, valid, fps, height)
        if _center_loose_grip(hands, held, valid, ball, radius, rest, bones, curves, refine=True):
            _separate_contacts(sol, hands, reach, opposed, held, blocks, head, ball, radius, valid, fps, height)
    # Skin clearance can change both the elbow plane and the wrist angle.
    # Refit from that pose, then seat the rotated finger surfaces again.
    for _ in range(3):
        changed = False
        for side, (rotation, target, skin, mobility, forward, palm) in hands.items():
            fwd, axes, _ = hand_axes[side]
            shoulder, elbow = sol["upperarm_" + side][1:]
            wrist = sol["hand_" + side][1]
            el, wr = _grip_ik(shoulder, elbow, wrist, target)
            el = _clear_arm_bend(sol, shoulder, el, wr, head, height, valid, fps, side,
                                 forward, rotation @ axes[1])
            limited = _grip_limits(rotation, shoulder, el, wr, fwd, axes, 1 if side == "r" else -1)
            limited[blocks[side]] = rotation[blocks[side]]
            if np.max(np.abs(limited - rotation)) < .004:
                continue
            changed = True
            # Spend angular travel on neighbours with spare wrist motion.
            # A free frame at its limit cannot absorb the entire turn to
            # a much less mobile grip.
            error = np.linalg.norm(limited - rotation, axis=(1, 2))
            slack = mobility / (1. + (error / .12)**2)
            slack[blocks[side]] = 1.e-8
            _blend_turns(limited, valid, slack, min(np.radians(39), 2 * _HAND_TURN_RATE / fps))
            limited[blocks[side]] = rotation[blocks[side]]
            delta = limited @ rotation.transpose(0, 2, 1)
            skin[:] = skin @ delta.transpose(0, 2, 1)
            rotation[:] = limited
            forward[:] = rotation @ fwd
            palm[:] = rotation @ axes[0]
        if not changed:
            break
        _separate_contacts(sol, hands, reach, opposed, held, blocks, head, ball, radius, valid, fps, height)
    # Rebuild from the original bend plane, preserving both bone lengths.
    for side, (rotation, target, *_) in hands.items():
        shoulder, elbow = sol["upperarm_" + side][1:]
        wrist = sol["hand_" + side][1]
        el, wr = _grip_ik(shoulder, elbow, wrist, target)
        el = _clear_arm_bend(sol, shoulder, el, wr, head, height, valid, fps, side,
                             rotation @ hand_axes[side][0], rotation @ hand_axes[side][1][1])
        _place_arm(sol, side, el, wr, rotation)
        _open_folded_grip(sol, side, ball, radius, segment, fps, held[side], hand_axes[side][0])
        rotation, wr, _ = sol["hand_" + side]
        U, _, el = sol["upperarm_" + side]
        F = sol["lowerarm_" + side][0]
        free = ~(held[side] | blocks[side])
        free &= np.linalg.norm(wr - ball, axis=1) > radius + .15 * height
        free &= np.linalg.norm(wr - head, axis=1) > .21 * height
        free &= np.linalg.norm(wr - hands["r" if side == "l" else "l"][1], axis=1) > .24 * height
        eased = _ease_free_elbow(shoulder, el, wr, free, valid, fps)
        if eased is not el:
            _place_arm(sol, side, eased, wr, rotation)
            U, _, el = sol["upperarm_" + side]
            F = sol["lowerarm_" + side][0]
        relaxed = _relax_free_wrist(rotation, shoulder, el, wr, hand_axes[side],
                                    1. if side == "r" else -1., free, valid, fps)
        if relaxed is not rotation:
            # Recheck the actual finger pose against the jersey and both
            # thighs. Keep the existing solution if rotation loses clearance.
            skin = hands[side][2] @ (relaxed @ hands[side][0].transpose(0, 2, 1)).transpose(0, 2, 1)
            for idx, normal, bound in _hand_body_planes(sol, wr, skin, side, height):
                blocked = np.sum(normal * wr[idx], axis=1) < bound
                relaxed[idx[blocked]] = rotation[idx[blocked]]
            if not len(_excess_turns(relaxed, valid, np.radians(43))[0]):
                rotation[:] = relaxed
        # Use the hand's neutral roll on the forearm, keeping its axis
        # and both endpoints fixed, before easing fast relative turns.
        neutral = rotation @ rest["hand_" + side][0].T @ rest["lowerarm_" + side][0]
        F[:] = _swing(neutral[:, :, 1], wr - el) @ neutral
        _share_roll(rotation, F, _nrm(wr - el), valid, min(np.radians(37), 2 * _HAND_TURN_RATE / fps))
        _share_roll(np.broadcast_to(np.eye(3), U.shape), U, _nrm(el - shoulder), valid, np.radians(62))


def _separate_contacts(sol, hands, reach, opposed, held, blocks, head, ball, radius, valid, fps, height):
    _, left, ls, lm, lf, lp = hands["l"]
    _, right, rs, rm, rf, rp = hands["r"]
    # Choose separating planes once, then keep them stable while the two
    # hands slide around the ball. Each plane bounds both complete meshes.
    near = np.flatnonzero(np.linalg.norm(left - right, axis=1) < 0.28 * height)
    normal, gap = _separation_plane(ls[near] + left[near, None], rs[near] + right[near, None],
                                    [_nrm(left[near] - right[near]), lf[near], rf[near], lp[near], rp[near],
                                     _nrm(np.cross(lf[near], lp[near])), _nrm(np.cross(rf[near], rp[near]))])
    # When the two palm normals oppose each other on the chest midline,
    # keep each hand on its own side even if the wrists briefly cross.
    lateral = _nrm(reach["l"][0] - reach["r"][0])
    face_to_face = opposed[near]
    if face_to_face.any():
        i = near[face_to_face]
        normal[face_to_face] = lateral[i]
        gap[face_to_face] = (np.sum((ls[i] + left[i, None]) * lateral[i, None], axis=2).min(1)
                             - np.sum((rs[i] + right[i, None]) * lateral[i, None], axis=2).max(1))
    minimum = np.sum((left[near] - right[near]) * normal, axis=1) - gap + 0.002
    share = lm[near] / (lm[near] + rm[near])
    # The head bone starts below the skull centre. Include the forehead
    # and chin even for the guide hand that stays on the ball.
    candidates = {}
    for side, (_, wrist, *_) in hands.items():
        face = np.flatnonzero(np.linalg.norm(wrist - head, axis=1) < height * 0.27)
        close = np.flatnonzero(np.linalg.norm(wrist - ball, axis=1) < radius + height * 0.21)
        candidates[side] = face, close, _hand_body_planes(sol, wrist, hands[side][2], side, height)

    # Alternate constraints since separating two hands can unseat a
    # grip, and reseating can put fingers back inside the opposite hand.
    for step in range(36):
        previous = left.copy(), right.copy()
        for side, (_, wrist, skin, mobility, forward, palm) in hands.items():
            _ease_displacement(wrist, valid, mobility, fps)
            face, close, planes = candidates[side]
            for indices, outward, bound in (planes if step < 31 else ()):
                depth = np.maximum(bound - np.sum(outward * wrist[indices], 1), 0.)
                factor = min(1., (31-step) * 0.14)
                wrist[indices] += outward * (depth * factor)[:, None]
            if len(face):
                # The wrist and the wide end of the forearm need their
                # own clearance when the fingers reach over the temple.
                rel = wrist[face] - head[face]
                gap = np.linalg.norm(rel, axis=1)
                outward = lateral[face] if side == "l" else -lateral[face]
                escape = _nrm(rel + .10 * height * outward)
                wrist[face] += escape * np.maximum(0., .112 * height - gap)[:, None]
                ray, dist = _closest_skin(skin[face], wrist[face] - head[face])
                # A hand trapped between face and ball needs a way out
                # along the surface. Opposed normals alone can oscillate.
                slide = outward - ray * np.sum(outward * ray, axis=1, keepdims=True)
                ray += slide * held[side][face, None]
                wrist[face] += ray * np.maximum(0., 0.076 * height - dist)[:, None]
            if len(close):
                offset = wrist[close] - ball[close]
                ray, dist = _closest_skin(skin[close], offset)
                facing = np.sum(palm[close] * _nrm(-offset - 0.07 * forward[close]), axis=1)
                # Allow a glancing pass to go by the back of the hand.
                # An intended grip must stay seated on the sphere.
                grip = held[side][close]
                margin = np.where(~grip & (facing < 0.52), 0.034, 0.0015)
                block = blocks[side][close]
                adjust = radius + np.where(block, 0., margin) - dist
                wrist[close] += ray * np.where(grip | block, adjust, np.maximum(0., adjust))[:, None]
                # Clearing one pad can expose another inside the sphere.
                # Recheck the moved skin before applying the reach shell
                # and opposite-hand plane, especially on a fast bounce.
                inside = close[adjust > .001]
                for _ in range(4):
                    if not len(inside):
                        break
                    ray, dist = _closest_skin(skin[inside], wrist[inside]-ball[inside])
                    depth = radius + np.where(blocks[side][inside], 0., .0015) - dist
                    wrist[inside] += ray * np.maximum(0., depth)[:, None]
                    inside = inside[depth > .0001]
            shoulder, span, minimum_reach = reach[side]
            offset = wrist - shoulder
            d = np.linalg.norm(offset, axis=1)
            wrist += _nrm(offset) * (np.clip(d, minimum_reach, span * .9995) - d)[:, None]
        overlap = minimum - np.sum((left[near] - right[near]) * normal, axis=1)
        move = normal * np.maximum(0., overlap)[:, None]
        left[near] += share[:, None] * move
        right[near] -= (1 - share[:, None]) * move
        if max(np.max(np.abs(a - b)) for a, b in zip(previous, (left, right))) < 0.00005:
            break


def _ease_arm_travel(sol, side, ball, radius, pinned, segment, fps, height):
    """Spread a sudden reach or recovery over adjacent unoccupied frames."""
    sh = sol["upperarm_" + side][1]
    _, el, wr = sol["lowerarm_" + side]
    rotation = sol["hand_" + side][0]
    same = np.diff(segment) == 0
    # Work in the shoulder frame so running speed cannot drag the hands.
    local = wr - sh
    velocity = np.diff(local, axis=0) * fps
    axis = _nrm(wr - el)
    speed = np.linalg.norm(np.diff(wr, axis=0), axis=1) * fps
    fast = same & ((speed > 9.0) | (np.linalg.norm(velocity, axis=1) > 3.5 * height) |
                   ((axis[1:] * axis[:-1]).sum(1) < np.cos(min(np.pi, 1.65 * _HAND_TURN_RATE / fps))))
    snap = same[:-1] & same[1:] & (np.linalg.norm(np.diff(velocity, axis=0), axis=1) > 3 * height)
    active = np.r_[fast, False] | np.r_[False, fast]
    active[1:-1] |= snap
    active[:-2] |= snap
    active[2:] |= snap
    free = ~pinned & (np.linalg.norm(ball - wr, axis=1) > radius + 0.15)
    active &= free
    if not active.any():
        return
    target = local.copy()
    for _ in range(max(2, round(0.23 * fps))):
        active[1:] |= same & active[:-1] & free[1:]
        active[:-1] |= same & active[1:] & free[:-1]
        i = np.flatnonzero(active[1:-1] & same[:-1] & same[1:]) + 1
        target[i] += 0.32 * (target[i-1] + target[i+1] - 2 * target[i])
    # Avoid inventing elbow flexion at the apex of a nearly straight
    # follow-through. The elbow pole is unstable close to full extension.
    reach = np.linalg.norm(local, axis=1)
    span = np.linalg.norm(el - sh, axis=1) + np.linalg.norm(wr - el, axis=1)
    straight = np.clip((reach / np.maximum(span, 1e-8) - 0.95) / 0.04, 0., 1.)
    straight[1:-1] *= np.minimum(straight[:-2], straight[2:]) * same[:-1] * same[1:]
    active &= np.any(target != local, axis=1)
    target += straight[:, None] * (local - target)
    # Smoothing across a tight arc can cut through the shoulder. Restore
    # the free-arm reach floor used by the animator, carrying the elbow
    # below and behind the arm while the original bend plane is unstable.
    # Respect an already stable elbow, especially when the hand is
    # reaching for a catch. Only replace a reversing free-arm pole.
    upper = _nrm(el - sh)
    reversal = same & free[:-1] & free[1:] & ((upper[1:] * upper[:-1]).sum(1) < np.cos(np.radians(65)))
    unstable = np.r_[reversal, False] | np.r_[False, reversal]
    for _ in range(round(0.12 * fps)):
        unstable[1:] |= same & unstable[:-1] & free[1:]
        unstable[:-1] |= same & unstable[1:] & free[:-1]
    distance = np.linalg.norm(target, axis=1)
    fold = np.clip((0.43 - distance / np.maximum(span, 1e-8)) / 0.09, 0., 1.) * active * unstable
    if fold.any():
        for _ in range(max(1, round(0.12 * fps))):
            fold[1:] = np.maximum(fold[1:], 0.7 * same * fold[:-1])
            fold[:-1] = np.maximum(fold[:-1], 0.7 * same * fold[1:])
            fold *= active
        opposite = "upperarm_" + ("r" if side == "l" else "l")
        away = _nrm(sh - sol[opposite][1]) if opposite in sol else _nrm(target)
        back = np.cross(away, [0., 0., 1.]) * (1. if side == "r" else -1.)
        target += away * np.maximum(0., 0.46 * span - distance)[:, None] * fold[:, None]
    new_el, new_wr = el.copy(), wr.copy()
    new_el[active], new_wr[active] = _grip_ik(sh[active], el[active], wr[active], (sh + target)[active])
    if fold.any():
        line = _nrm(new_wr - sh)
        center = sh + line * ((new_el - sh) * line).sum(1, keepdims=True)
        pole = back + 0.5 * away - [0., 0., 1.]
        pole -= line * (line * pole).sum(1, keepdims=True)
        direction = (1 - fold[:, None]) * _nrm(new_el - center) + fold[:, None] * _nrm(pole)
        use = (fold > 0) & (np.linalg.norm(direction, axis=1) > 1e-7)
        new_el[use] = (center + _nrm(direction) * np.linalg.norm(new_el - center, axis=1, keepdims=True))[use]
    swing = _swing(wr - el, new_wr - new_el)
    _place_arm(sol, side, new_el, new_wr, swing @ rotation)


def _overhead_reach(joints, J, ball, radius, free, segment, fps):
    """Detect a two-handed attempt at an incoming ball, including a miss."""
    left, right = joints[:, J["l_wrist"]], joints[:, J["r_wrist"]]
    center = (left + right) * 0.5
    distance = np.linalg.norm(ball - center, axis=1)
    raised = (free & (left[:, 2] > joints[:, J["l_shoulder"], 2] + 2 * radius)
              & (right[:, 2] > joints[:, J["r_shoulder"], 2] + 2 * radius))
    same = segment[1:] == segment[:-1]
    reach = raised & (distance < 6 * radius) & (ball[:, 2] > center[:, 2])
    reach[1:] &= same & (np.diff(distance) < 0)
    reach[:1] = False
    # Keep the hands open through the apex. Reverting to the elbow plane
    # as soon as the ball starts moving away can roll both palms outward.
    if reach.any():
        for _ in range(round(0.20 * fps)):
            reach[1:] |= same & raised[1:] & reach[:-1]
    return np.flatnonzero(reach)


def _carry_reach_roll(rotation, child, rest_delta, direction, reach, segment, fps):
    """Carry the hand's roll up the extended arm without moving any joint."""
    neutral = child[reach] @ rest_delta
    out = rotation.copy()
    out[reach] = _swing(neutral[:, :, 1], direction[reach]) @ neutral
    # Ease the transition against the world frame, only near this reach.
    nearby = np.zeros(len(rotation), bool)
    nearby[reach] = True
    same = segment[1:] == segment[:-1]
    for _ in range(round(0.12 * fps)):
        nearby[1:] |= same & nearby[:-1]
        nearby[:-1] |= same & nearby[1:]
    return _share_roll(np.broadcast_to(np.eye(3), out.shape), out, _nrm(direction),
                       same & nearby[:-1] & nearby[1:], _wrist_turn_limit(fps))


def _hand_separation(sol, rest, bones, curves, mesh, height, fixed, segment, fps):
    """Share the clearance between two free hands closing across the chest."""
    left, right = sol["hand_l"][1], sol["hand_r"][1]
    across = _nrm(sol["upperarm_l"][1] - sol["upperarm_r"][1])
    gap = left - right
    width = np.sum(gap * across, axis=1)
    near = np.flatnonzero(~fixed & (width > 0.) & (np.linalg.norm(gap, axis=1) < 0.23 * height))
    if not len(near):
        return None
    # Project the posed fingers onto the player's axes. Hands passing
    # above or in front of each other need no extra lateral clearance.
    axes = _frame(across[near], np.broadcast_to([0., 0., 1.], (len(near), 3)))
    bounds = []
    for side in "lr":
        R, wrist, _ = sol["hand_" + side]
        skin = _skin(mesh, _hand_transforms(R, rest, side, bones, curves, near))
        points = (skin + wrist[near, None]) @ axes
        bounds.append((points.min(1), points.max(1)))
    (lo, hi), (other_lo, other_hi) = bounds
    overlap = np.minimum(hi, other_hi) - np.maximum(lo, other_lo)
    active = (overlap > 0).all(axis=1)
    if not active.any():
        return None
    shift = np.zeros(len(left))
    shift[near[active]] = np.minimum(0.055 * height, 0.5 * (other_hi[active, 1] - lo[active, 1]) + 0.008)
    return _ease_clearance(shift, fixed, segment, fps)[:, None] * across


def _redirect_free_hand(R, F, shoulder, elbow, wrist, forward, axes, sign, fixed, segment, fps, move):
    """Carry the palm with the redirected forearm, including the entry and exit of the correction."""
    idx = np.flatnonzero(np.any(move, axis=1))
    if not len(idx):
        return elbow, wrist
    el, wr = elbow.copy(), wrist.copy()
    el[idx], wr[idx] = _grip_ik(shoulder[idx], elbow[idx], wrist[idx], wrist[idx] + move[idx])
    swing = _swing(wrist[idx] - elbow[idx], wr[idx] - el[idx])
    R[idx] = _grip_limits(swing @ R[idx], shoulder[idx], el[idx], wr[idx], forward, axes, sign)
    F[idx] = swing @ F[idx]
    # Repair a pole reversal only inside the free interval. Re-solving
    # neighbouring elbows at the boundary could pull against a held grip.
    free_edges = (np.diff(idx) == 1) & (np.diff(segment[idx]) == 0)
    r, fore = R[idx], F[idx]
    el[idx] = _ease_elbow_swing(r, fore, shoulder[idx], el[idx], wr[idx], forward, axes, sign, fixed[idx], free_edges, fps)
    R[idx], F[idx] = r, fore
    # Include both sides of the correction, without carrying it across a cut.
    idx = np.flatnonzero(np.isin(segment, segment[idx]))
    rotation = R[idx]
    continuous = np.diff(segment[idx]) == 0
    valid = continuous & ~(fixed[idx[:-1]] & fixed[idx[1:]])
    limit = _wrist_turn_limit(fps)
    _ease_hand_rotation(rotation, shoulder[idx], el[idx], wr[idx], forward, axes, sign, fixed[idx], valid, limit)
    R[idx] = rotation
    F[idx] = _share_roll(rotation, F[idx], _nrm(wr[idx] - el[idx]), continuous, limit)
    return el, wr


def _head_clearance(forward, wrist, shoulder, head, height, fixed, segment, fps):
    """Guide a descending free hand around the head, including the fingertips."""
    from sim2rim.render.body_profile import HEAD_R
    # Use a capsule in the final palm direction. Push toward the outside of
    # the shoulder when the hand points through the centre of the head.
    # Include the width of the open hand on both sides of its centreline.
    radius = (HEAD_R + 0.049) * height
    offset = wrist - head
    closest = np.clip(-np.sum(offset * forward, axis=1), 0., 0.095 * height)
    distance = np.linalg.norm(offset + closest[:, None] * forward, axis=1)
    idx = np.flatnonzero(~fixed & (distance < radius))
    if not len(idx):
        return np.zeros_like(wrist)
    outward = _nrm((shoulder - head) * [1., 1., 0.])
    points = offset[idx, None] + forward[idx, None] * np.linspace(0., 0.095 * height, 8)[None, :, None]
    along = (points * outward[idx, None]).sum(2)
    depth = radius ** 2 - np.sum(points ** 2, axis=2) + along ** 2
    shift = np.zeros(len(wrist))
    shift[idx] = np.clip(np.where(depth > 0, np.sqrt(np.maximum(depth, 0.)) - along, 0.).max(1), 0., 0.10 * height)
    return _ease_clearance(shift, fixed, segment, fps)[:, None] * outward


def _ease_clearance(shift, fixed, segment, fps):
    # Ease in before the closest approach and out afterwards. A pinned
    # sample sets a hard zero, so also bound travel away from each pin.
    for bound, step in ((max, -1), (max, 1), (min, -1), (min, 1)):
        budget = (-1.6 if bound is max else 1.6) / fps
        for i in (range(1, len(shift)) if step > 0 else range(len(shift) - 2, -1, -1)):
            if not fixed[i] and segment[i] == segment[i - step]:
                shift[i] = bound(shift[i], shift[i - step] + budget)
    return shift


def _ease_elbow_swing(R, F, shoulder, elbow, wrist, forward, axes, sign, pinned, valid, fps):
    """Move a flipping elbow on its swivel circle. Both bone lengths and the wrist are fixed."""
    axis = _nrm(wrist - elbow)
    # Only change a pole near a rapid swing. Pure roll and
    # ordinary arm swings do not need an elbow correction.
    flips = valid & (np.sum(axis[1:] * axis[:-1], axis=1) < np.cos(min(np.pi, 1.95 * _HAND_TURN_RATE / fps)))
    if not flips.any():
        return elbow
    active = flips.copy()
    for _ in range(round(0.1 * fps)):
        active |= valid & (np.r_[False, active[:-1]] | np.r_[active[1:], False])
    line = _nrm(wrist - shoulder)
    center = shoulder + line * ((elbow - shoulder) * line).sum(1, keepdims=True)
    radius = np.linalg.norm(elbow - center, axis=1, keepdims=True)
    for _ in range(8):
        i = np.flatnonzero(active & ((axis[1:] * axis[:-1]).sum(1) < np.cos(1.65 * _HAND_TURN_RATE / fps)))
        if not len(i):
            break
        j = i + 1
        delta = np.zeros_like(elbow)
        # The wrist itself can travel rapidly. Compare directions about
        # their own wrists, then project the new pole onto the swivel circle.
        change = (wrist[i] - elbow[i]) - (wrist[j] - elbow[j])
        delta[i] += 0.35 * change
        delta[j] -= 0.35 * change
        pole = elbow - center + delta
        pole -= line * (line * pole).sum(1, keepdims=True)
        moving = np.flatnonzero(~pinned & np.any(delta, axis=1) & (np.linalg.norm(pole, axis=1) > 1e-7))
        if not len(moving):
            break
        new_el = elbow.copy()
        new_el[moving] = (center + radius * _nrm(pole))[moving]
        swing = _swing(wrist[moving] - elbow[moving], wrist[moving] - new_el[moving])
        F[moving] = swing @ F[moving]
        elbow = new_el
        axis = _nrm(wrist - elbow)
        R[moving] = _grip_limits(swing @ R[moving], shoulder[moving], elbow[moving], wrist[moving], forward, axes, sign)
    return elbow


def _excess_turns(rotation, valid, limit):
    """Indices and shortest-arc corrections for steps over the angular budget."""
    # trace(A.T @ B) = 1 + 2 cos(angle). Convert only the affected pairs.
    trace = np.einsum("tij,tij->t", rotation[:-1], rotation[1:])
    i = np.flatnonzero(valid & (trace < 1 + 2 * np.cos(min(np.pi, limit + 1e-4))))
    if not len(i):
        return i, None
    delta = Rotation.from_matrix(rotation[i + 1] @ rotation[i].transpose(0, 2, 1)).as_rotvec()
    return i, delta * (1 - limit / np.maximum(np.linalg.norm(delta, axis=1, keepdims=True), 1e-9))


def _ease_hand_rotation(R, shoulder, elbow, wrist, forward, axes, sign, pinned, valid, limit):
    """Share excess world-space rotation between free frames on either side of a snap."""
    i, _ = _excess_turns(R, valid, limit)
    if not len(i):
        return
    # Do not take a shortcut across the forbidden arc between opposite
    # pronation and supination limits. Ease the signed twist through neutral.
    twist, flex, axis = _forearm_twist(R, axes[1], shoulder, elbow, wrist, sign)
    bent = flex >= np.radians(25)
    target = twist.copy()
    # The bend plane is ill-defined for a straight elbow. Do not use it to
    # drive a turn, or introduce one elsewhere in an otherwise steady shot.
    nearby = np.zeros_like(valid)
    nearby[i] = True
    for _ in range(6):
        i = np.flatnonzero(nearby & bent[:-1] & bent[1:] & (np.abs(np.diff(target)) > limit))
        if not len(i):
            break
        delta = target[i + 1] - target[i]
        extra = delta - np.clip(delta, -limit, limit)
        target[i] += 0.5 * extra * ~pinned[i]
        target[i + 1] -= 0.5 * extra * ~pinned[i + 1]
        nearby |= valid & (np.r_[False, nearby[:-1]] | np.r_[nearby[1:], False])
    idx = np.flatnonzero(target != twist)
    R[idx] = _axis_rotation(axis[idx], sign * (target[idx] - twist[idx])) @ R[idx]
    # Near a pinned grip only the free side can absorb a turn. Allow
    # extra passes for that correction to travel back along the approach.
    for _ in range(40):
        i, extra = _excess_turns(R, valid, limit)
        if not len(i) or np.max(np.linalg.norm(extra, axis=1)) < np.radians(0.1):
            break
        j = i + 1
        adjust = np.zeros((len(R), 3))
        adjust[i] += extra * np.where(pinned[j], 1., 0.5)[:, None]
        adjust[j] -= extra * np.where(pinned[i], 1., 0.5)[:, None]
        moving = np.flatnonzero(~pinned & np.any(adjust, axis=1))
        candidate = Rotation.from_rotvec(adjust[moving]).as_matrix() @ R[moving]
        R[moving] = _limit_wrist(candidate, forward, axis[moving], *axes)
        idx = moving[bent[moving]]
        tw, _, _ = _forearm_twist(R[idx], axes[1], shoulder[idx], elbow[idx], wrist[idx], sign)
        correction = np.clip(tw, -_TWIST[0], _TWIST[1]) - tw
        R[idx] = _axis_rotation(axis[idx], sign * correction) @ R[idx]


def _ease_wrist_turns(R, F, shoulder, elbow, wrist, forward, axes, sign, pinned, segment, fps):
    """Keep the hand steady in world and forearm space after fitting the fingers."""
    limit = _wrist_turn_limit(fps)
    continuous = segment[:-1] == segment[1:]
    locked = continuous & pinned[:-1] & pinned[1:]
    valid = continuous & ~locked
    R, F = R.copy(), F.copy()
    elbow = _ease_elbow_swing(R, F, shoulder, elbow, wrist, forward, axes, sign, pinned, valid, fps)
    _ease_hand_rotation(R, shoulder, elbow, wrist, forward, axes, sign, pinned, valid, limit)

    # When a palm is locked to the ball on successive frames, abrupt
    # flexion cannot be relieved by rotating the hand. Swivel the elbow a
    # little in the direction that reduces the bend change in hand space.
    axis = _nrm(wrist - elbow)
    local = np.einsum("tji,tj->ti", R, axis)
    i = np.flatnonzero(locked & (np.sum(local[:-1] * local[1:], axis=1) < np.cos(2 * _HAND_TURN_RATE / fps)))
    if len(i):
        line = _nrm(wrist - shoulder)
        tangent = np.einsum("tji,tj->ti", R, np.cross(line, axis))
        turn = np.zeros(len(R))
        turn[i] += np.sum(tangent[i] * local[i + 1], axis=1)
        turn[i + 1] += np.sum(tangent[i + 1] * local[i], axis=1)
        idx = np.flatnonzero(turn)
        swing = _axis_rotation(line[idx], np.clip(0.3 * turn[idx], -0.15, 0.15))
        candidate = shoulder[idx] + np.einsum("tij,tj->ti", swing, elbow[idx] - shoulder[idx])
        feasible = _grip_limits(R[idx], shoulder[idx], candidate, wrist[idx], forward, axes, sign)
        keep = np.sum((feasible - R[idx]) ** 2, axis=(1, 2)) < 1e-8
        elbow = elbow.copy()
        elbow[idx[keep]] = candidate[keep]
        F[idx[keep]] = swing[keep] @ F[idx[keep]]
        axis = _nrm(wrist - elbow)

    return R, _share_roll(R, F, axis, continuous, limit), elbow


def _share_roll(R, F, axis, continuous, limit):
    """Absorb sudden axial roll in the forearm without moving its endpoints or the grip."""
    # Two world and two relative edges can act on one sample at once.
    # Keep their combined gain below one to avoid alternating roll flips.
    gain = 0.23
    for _ in range(32):
        # Correct world roll as well. Matching the wrist alone can add
        # its own rotation and the opposite relative turn in a single step.
        j, world = _excess_turns(F, continuous, 1.20 * limit)
        relative = F.transpose(0, 2, 1) @ R
        i, extra = _excess_turns(relative, continuous, limit)
        if not len(i) and not len(j):
            break
        # Local Y runs down the forearm, so only that component can be
        # absorbed without changing the elbow or wrist positions.
        roll = np.zeros(len(R))
        if len(i):
            roll[i] -= gain * extra[:, 1]
            roll[i + 1] += gain * extra[:, 1]
        if len(j):
            twist = np.sum(world * axis[j], axis=1)
            roll[j] += gain * twist
            roll[j + 1] -= gain * twist
        moving = np.flatnonzero(np.abs(roll) > 1e-4)
        if not len(moving):
            break
        F[moving] = _axis_rotation(axis[moving], roll[moving]) @ F[moving]
    return F


def _grip_candidates(R, toward, forward, palm, radius, distance):
    """Roll a tangent grip around the ball ray, keeping the keyed pose as an option."""
    along = R @ forward
    tangent = along - toward * (toward * along).sum(1, keepdims=True)
    # For a hand pointing straight at the ball, bend away from the palm.
    tangent = _nrm(np.where(np.linalg.norm(tangent, axis=1, keepdims=True) < 1e-7, -(R @ palm), tangent))
    sine = np.clip((radius + 0.021) / np.maximum(distance, 1e-6), 0, 1)
    # Include a fingertip grip for a ball near the end of the reach.
    options = [R[:, None]]
    for inclination, step in ((sine, 15), (0.65 * sine, 30)):
        aim = toward * np.sqrt(1 - inclination ** 2)[:, None] + tangent * inclination[:, None]
        grip = _frame(aim, toward) @ _frame(forward, palm).T
        angles = np.radians(np.arange(-180, 180, step))
        samples = np.repeat(np.arange(len(R)), len(angles))
        cand = _axis_rotation(toward[samples], np.tile(angles, len(R))) @ grip[samples]
        options.append(cand.reshape(len(R), -1, 3, 3))
    return np.concatenate(options, axis=1)


def _wrist_turn_limit(fps):
    """Angular budget per sample for world-space hand motion."""
    return min(np.pi, 1.5 * _HAND_TURN_RATE / fps)


def _grip_path(choices, forearm, offset, cost, segment, fps):
    """Minimise total pose error and angular and linear changes within each grip."""
    back = np.zeros(cost.shape, dtype=int)
    flat = choices.reshape(*cost.shape, 9)
    # Consecutive contacts are pinned in _ease_wrist_turns. Budget the
    # turn here, while we can still choose a different seated grip.
    limit = 1 - np.cos(_wrist_turn_limit(fps))
    # The forearm axis in hand space measures wrist bend independently
    # of the roll that can still be shared with the lower arm.
    local = np.einsum("tkji,tkj->tki", choices, forearm)
    bend_limit = 1 - np.cos(min(np.pi, 2 * _HAND_TURN_RATE / fps))
    for i in range(1, len(cost)):
        if segment[i] == segment[i - 1]:
            turn = (3 - flat[i - 1] @ flat[i].T) * 0.5
            shift = np.sum((offset[i - 1, :, None] - offset[i]) ** 2, axis=-1)
            # Measure the excess as a fraction of the step budget so a
            # fast turn at high frame rates still carries a penalty.
            excess = np.maximum(0., turn / limit - 1.)
            bend = 1 - local[i - 1] @ local[i].T
            # A smooth hand can conceal a fast turn of the forearm.
            # Score its swing and the relative wrist bend separately.
            bend_excess = np.maximum(0., bend / bend_limit - 1.)
            swing = 1 - forearm[i - 1] @ forearm[i].T
            swing_excess = np.maximum(0., swing / bend_limit - 1.)
            motion = 2 * turn + 90 * (excess ** 2 + 0.65 * bend_excess ** 2 + 0.35 * swing_excess ** 2)
            scores = cost[i - 1, :, None] + motion + shift * fps ** 2 * 1.5
            cost[i] += scores.min(axis=0)
            back[i] = scores.argmin(axis=0)
    selected = cost.argmin(axis=1)
    for i in range(len(cost) - 2, -1, -1):
        if segment[i] == segment[i + 1]:
            selected[i] = back[i + 1, selected[i + 1]]
    return np.arange(len(cost)), selected


def _grip_ik(sh, el, wr, target):
    """Batched two-bone solve. Keep the bend plane close to the animated elbow."""
    lu = np.linalg.norm(el - sh, axis=-1, keepdims=True)
    lf = np.linalg.norm(wr - el, axis=-1, keepdims=True)
    old = _nrm(wr - sh)
    axis = np.where(np.linalg.norm(target - sh, axis=-1, keepdims=True) > 1e-7, _nrm(target - sh), old)
    dist = np.clip(np.linalg.norm(target - sh, axis=-1, keepdims=True), np.abs(lu - lf) + 1e-5, (lu + lf) * 0.9995)
    along = (lu ** 2 - lf ** 2 + dist ** 2) / (2 * dist)
    # Carry the original bend plane by the shortest swing to the new ray.
    perp = el - sh - old * ((el - sh) * old).sum(-1, keepdims=True)
    perp = perp - (axis + old) * ((perp * axis).sum(-1, keepdims=True) /
                                  np.maximum(1 + (old * axis).sum(-1, keepdims=True), 1e-8))
    fallback = np.where(np.abs(axis[..., :1]) < 0.9, [1., 0., 0.], [0., 1., 0.])
    perp = np.where(np.linalg.norm(perp, axis=-1, keepdims=True) > 1e-7, perp, np.cross(axis, fallback))
    height = np.sqrt(np.maximum(0., lu ** 2 - along ** 2))
    return sh + along * axis + height * _nrm(perp), sh + dist * axis


def _grip_limits(rotation, shoulder, elbow, wrist, forward, axes, sign):
    """Apply wrist and twist limits independently before selecting a continuous path."""
    feasible = _limit_wrist(rotation, forward, _nrm(wrist - elbow), *axes)
    tw, flex, fo = _forearm_twist(feasible, axes[1], shoulder, elbow, wrist, sign)
    correction = (np.clip(tw, -_TWIST[0], _TWIST[1]) - tw) * np.clip((np.degrees(flex) - 15) / 10, 0, 1)
    return _axis_rotation(fo, sign * correction) @ feasible


def _fit_grip(R, sh, el, wr, ball, radius, skin, forward, axes, sign, contact, segment, fps, outward=None):
    """Alternate anatomical limits and skin contact, then choose one grip path per hold."""
    palm = axes[0]
    initial = _grip_candidates(R, _nrm(ball - wr), forward, palm, radius, np.linalg.norm(ball - wr, axis=1))
    shoulder = np.broadcast_to(sh[:, None], initial.shape[:3])
    elbow, wrist = np.broadcast_to(el[:, None], shoulder.shape), np.broadcast_to(wr[:, None], shoulder.shape)
    skin2 = np.sum(skin ** 2, axis=-1)
    paired = np.flatnonzero(np.any(outward, axis=1)) if outward is not None else []
    for iteration in range(15):
        choices = _grip_limits(initial.reshape(-1, 3, 3), shoulder.reshape(-1, 3), elbow.reshape(-1, 3),
                               wrist.reshape(-1, 3), forward, axes, sign).reshape(initial.shape)
        center = np.einsum("tkji,tkj->tki", choices, ball[:, None] - wrist)
        # Bound the temporary candidate-by-vertex matrix on long possessions.
        nearest = np.empty_like(center)
        for start in range(0, len(R), 32):
            batch = slice(start, start + 32)
            dist2 = skin2[batch, None] - 2 * (center[batch] @ skin[batch].transpose(0, 2, 1))
            nearest[batch] = skin[batch][np.arange(len(dist2))[:, None], dist2.argmin(axis=2)]
        diff = nearest - center
        gap = np.linalg.norm(diff, axis=-1) - radius
        if len(paired):
            # Support of the entire hand along the separating normal.
            normal_local = np.einsum("tkji,tj->tki", choices[paired], outward[paired])
            width = (normal_local @ skin[paired].transpose(0, 2, 1)).min(axis=2)
            width -= (center[paired] * normal_local).sum(axis=2)
        if iteration == 14 or (iteration >= 11 and gap.min() >= 0):
            break
        # Separate the closest skinned vertex along its contact normal.
        move = _nrm(diff) * (0.001 - gap).clip(min=-0.008 if iteration < 9 else 0.)[..., None]
        if len(paired) and iteration < 8:
            move[paired] += normal_local * (0.007 - width).clip(0, 0.040)[..., None]
            # Centre a two-hand hold over the proximal phalanges. A
            # closest-point fit alone can balance the ball on one thumb.
            across = axes[1]
            deviation = (center[paired] - 0.11 * forward) @ across
            depth = center[paired] @ forward
            move[paired] += (depth - np.clip(depth, 0.112, 0.144)).clip(-0.018, 0.018)[..., None] * forward
            move[paired] += (deviation - np.clip(deviation, -0.015, 0.005)).clip(-0.025, 0.025)[..., None] * across
        if iteration < 6:
            # Move the wrist around the ball when forearm twist would leave
            # the ball on the thumb or pinky edge of the hand.
            ray = center - forward * 0.07
            normal = _nrm(ray)
            sideways = palm - normal * (normal @ palm)[..., None]
            move -= np.clip(0.82 - normal @ palm, 0, 0.6)[..., None] * sideways * 0.075
        offset = wrist - wr[:, None] + np.einsum("tkij,tkj->tki", choices, move)
        # Allow a shared grip to spread by up to one hand length.
        # Reserve the last 5 mm for fingertip clearance at full reach.
        budget = 0.175 if iteration < 10 else 0.180
        offset *= np.minimum(1., budget / np.maximum(np.linalg.norm(offset, axis=2, keepdims=True), 1e-9))
        elbow, wrist = _grip_ik(shoulder, el[:, None], wr[:, None], wr[:, None] + offset)
    facing = _nrm(center - forward * 0.07) @ palm
    error = (np.minimum(facing - 0.82, 0.) * 12) ** 2 + (np.minimum(gap, 0.) / 0.001) ** 2 + (gap / 0.025) ** 2
    # Keep the palm facing the ball as the wrist turns. A grip beyond
    # 60 degrees risks supporting it on the edge of the hand.
    error += (np.minimum(facing - 0.5, 0.) / 0.005) ** 2
    error += (np.maximum(gap - 0.009, 0.) / 0.003) ** 2
    if len(paired):
        deviation = (center[paired] - 0.11 * forward) @ axes[1]
        error[paired] += (np.maximum(np.abs(deviation) - 0.029, 0.) / 0.005) ** 2
        error[paired] += (np.minimum(width - 0.003, 0.) / 0.006) ** 2
    change = np.sum((choices - R[:, None]) ** 2, axis=(2, 3))
    offset = wrist - wr[:, None]
    cost = contact[:, None] * error + (0.1 + 2 * (1 - contact[:, None])) * change
    cost += np.sum(offset ** 2, axis=2) / 0.06 ** 2 + np.sum((elbow - el[:, None]) ** 2, axis=2) / 0.09 ** 2
    displacement = np.concatenate((offset, 0.6 * (elbow - el[:, None])), axis=2)
    path = _grip_path(choices, _nrm(wrist - elbow), displacement, cost, segment, fps)
    # A tangential correction or a late wrist clamp can lift the
    # fingertips back off the ball. Close only the residual space on the
    # selected path. The distance field is 1-Lipschitz under translation.
    rot, bend, seat = choices[path], elbow[path], wrist[path]
    planned = rot.copy()
    # The wrist limiter can change the orientation sharply near full
    # extension. Keep each correction within one eighth of a frame's turn
    # budget, even when consecutive fingers need opposite corrections.
    tolerance = 1 + 2 * np.cos(_wrist_turn_limit(fps) / 8)
    for _ in range(3):
        ray = np.einsum("tji,tj->ti", rot, ball - seat)
        closest = skin[np.arange(len(rot)), (skin2 - 2 * np.einsum("tvi,ti->tv", skin, ray)).argmin(1)]
        toward = ray - closest
        space = np.linalg.norm(toward, axis=1) - radius
        i = np.flatnonzero((space > 0.003) & (contact > 0.80))
        if not len(i):
            break
        step = np.einsum("tij,tj->ti", rot[i], _nrm(toward[i])) * (space[i] - 0.0015)[:, None]
        for scale in (1., 0.5, 0.25, None):
            if scale is None:
                # A nearly extended elbow can cross its twist limit even
                # on a millimetre correction. Swing the arm as one unit
                # about the shoulder to preserve elbow and wrist angles.
                lever = seat[i] - sh[i] + np.einsum("tij,tj->ti", rot[i], closest[i])
                swing = _swing(lever, lever + step)
                candidate = sh[i] + np.einsum("tij,tj->ti", swing, bend[i] - sh[i])
                point = sh[i] + np.einsum("tij,tj->ti", swing, seat[i] - sh[i])
                limited = swing @ rot[i]
            else:
                candidate, point = _grip_ik(sh[i], bend[i], seat[i], seat[i] + scale * step)
                limited = _grip_limits(rot[i], sh[i], candidate, point, forward, axes, sign)
            center = np.einsum("tji,tj->ti", limited, ball[i] - point)
            gap = np.linalg.norm(skin[i] - center[:, None], axis=2).min(1) - radius
            valid = (gap > 0.0005) & (gap < space[i]) & (np.linalg.norm(point - wr[i], axis=1) <= 0.180)
            valid &= np.sum(limited * planned[i], axis=(1, 2)) >= tolerance
            keep = i[valid]
            rot[keep], bend[keep], seat[keep] = limited[valid], candidate[valid], point[valid]
            if valid.all():
                break
            i, step = i[~valid], step[~valid]
    return rot, bend, seat


def _seat_grip(sol, side, rest, bones, curves, mesh, ball, radius, contact, segment, fps, forward, axes, pinned, outward=None):
    """Reconcile the smoothed hand mesh with the ball after wrist limits."""
    upper, lower, name = (n + side for n in ("upperarm_", "lowerarm_", "hand_"))
    _, sh, el = sol[upper]
    wr = sol[lower][2]
    R = sol[name][0]
    sign = 1. if side == "r" else -1.
    idx = np.flatnonzero((contact > 0) & ~pinned & (np.linalg.norm(ball - wr, axis=1) > 1e-6))
    if not len(idx):
        return
    local = _hand_transforms(np.broadcast_to(np.eye(3), R.shape), rest, side, bones, curves, idx)
    skin = _skin(mesh, local)
    if not skin.shape[1]:
        return
    cuts = np.cumsum(np.r_[True, (np.diff(idx) > 1) | (np.diff(segment[idx]) != 0)])
    rot, new_el, new_wr = R.copy(), el.copy(), wr.copy()
    rot[idx], new_el[idx], new_wr[idx] = _fit_grip(R[idx], sh[idx], el[idx], wr[idx], ball[idx], radius, skin,
                                                  forward, axes, sign, contact[idx], cuts, fps, None if outward is None else outward[idx])
    # Turn the palm toward an approaching or departing ball before the
    # fingertips get there. Preserve the reach and leave the ball in flight.
    adjacent = np.zeros(len(R), bool)
    same = np.diff(segment) == 0
    adjacent[1:] |= same & (contact[:-1] > 0)
    adjacent[:-1] |= same & (contact[1:] > 0)
    near = np.flatnonzero(adjacent & (contact == 0) & ~pinned & (np.linalg.norm(ball - wr, axis=1) < radius + 0.28))
    if len(near):
        ray = _nrm(ball[near] - wr[near] - rot[near] @ forward * 0.07)
        normal = rot[near] @ axes[0]
        angle = np.arccos(np.clip((normal * ray).sum(1), -1., 1.))
        turn = _axis_rotation(_nrm(np.cross(normal, ray)), np.clip(angle - np.radians(46), 0., np.radians(28)))
        rot[near] = _grip_limits(turn @ rot[near], sh[near], el[near], wr[near], forward, axes, sign)
    # Start turning into a grip before contact and unwind after release.
    # Carry only the excess over the per-frame travel budget.
    bridge = np.zeros(len(R), bool)
    limit = _wrist_turn_limit(fps)
    for step in (-1, 1):
        for start in idx[::step]:
            for k in range(1, 1 + math.ceil(0.14 * fps)):
                t = start + step * k
                if not 0 <= t < len(R) or contact[t] or pinned[t] or segment[start] != segment[t]:
                    break
                prev = t - step
                offset = new_wr[prev] - wr[prev]
                distance = np.linalg.norm(offset)
                delta = Rotation.from_matrix(rot[prev] @ rot[t].T).as_rotvec()
                angle = np.linalg.norm(delta)
                if distance <= 1. / fps and angle <= limit:
                    break
                bridge[t] = True
                if distance > 1. / fps:
                    target = wr[t] + offset * (1 - 1. / (fps * distance))
                    new_el[t], new_wr[t] = _grip_ik(sh[t], el[t], wr[t], target)
                if angle > limit:
                    turn = delta * (1 - limit / angle)
                    rot[t] = Rotation.from_rotvec(turn).as_matrix() @ rot[t]
    if bridge.any():
        rot[bridge] = _grip_limits(rot[bridge], sh[bridge], new_el[bridge], new_wr[bridge], forward, axes, sign)
    if len(near):
        # Keep some of the seated orientation through the release. When
        # the wrist is already at its bend limit, let the arm follow it.
        normal = rot[near] @ axes[0]
        ray = _nrm(ball[near] - new_wr[near] - rot[near] @ forward * 0.07)
        facing = (normal * ray).sum(1)
        shift = np.clip(0.60 - facing, 0., 0.32)[:, None] * (normal - facing[:, None] * ray)
        target = new_wr[near] - 0.18 * shift
        new_el[near], new_wr[near] = _grip_ik(sh[near], el[near], wr[near], target)
        rot[near] = _grip_limits(rot[near], sh[near], new_el[near], new_wr[near], forward, axes, sign)
    _place_arm(sol, side, new_el, new_wr, rot)


def _place_arm(sol, side, new_el, new_wr, rot):
    upper, lower, name = (n + side for n in ("upperarm_", "lowerarm_", "hand_"))
    U, sh, el = sol[upper]
    F, _, wr = sol[lower]
    hd = sol[name][2]
    sol[upper] = _swing(el - sh, new_el - sh) @ U, sh, new_el
    sol[lower] = _swing(wr - el, new_wr - new_el) @ F, new_el, new_wr
    sol[name] = rot, new_wr, hd + (new_wr - wr)


def _clear_hand_rims(sol, rest, bones, curves, mesh, court, ball, cuts, fps):
    """Withdraw free fingers outside the lip instead of dragging them through it."""
    ring = court.rim_radius + court.rim_tube
    segment = np.cumsum(cuts) if cuts is not None else np.zeros(len(ball))
    for side in "lr":
        R, wr, _ = sol["hand_" + side]
        _, sh, el = sol["upperarm_" + side]
        rel = wr - np.where(wr[:, :1] > 0, court.rim_center(1), court.rim_center(-1))
        radial = np.linalg.norm(rel[:, :2], axis=1)
        idx = np.flatnonzero((np.abs(rel[:, 2]) < 0.32) & (np.abs(radial - ring) < 0.32)
                             & (np.linalg.norm(wr - ball, axis=1) > court.ball_radius + 0.16))
        if not len(idx):
            continue
        skin = _skin(mesh, _hand_transforms(R, rest, side, bones, curves, idx))
        if not skin.shape[1]:
            continue
        free = np.linalg.norm(skin + (wr[idx] - ball[idx])[:, None], axis=2).min(1) > court.ball_radius + 0.02
        idx, skin = idx[free], skin[free]
        points = skin + rel[idx, None]
        near = np.abs(points[..., 2]) < 0.045
        radius = np.linalg.norm(points[..., :2], axis=-1)
        hit = np.any(near & (np.abs(radius - ring) < court.rim_tube + 0.01), axis=1)
        if not hit.any():
            continue
        outward = _nrm(rel[idx, :2])
        projection = (points[..., :2] * outward[:, None]).sum(-1)
        shift = np.where(near, ring + court.rim_tube + 0.008 - projection, 0.).max(1)
        shift = np.where(hit, np.clip(shift, 0., 0.16), 0.)
        # Ease into the clearance without carrying it across a cut or a grip.
        for direction in (-1, 1):
            for i in range(1, len(idx)):
                a, b = (i - 1, i) if direction > 0 else (-i, -i - 1)
                if abs(idx[a] - idx[b]) == 1 and segment[idx[a]] == segment[idx[b]]:
                    shift[b] = max(shift[b], shift[a] - 1.6 / fps)
        target = wr[idx].copy()
        target[:, :2] += shift[:, None] * outward
        new_el, new_wr = el.copy(), wr.copy()
        moving = idx[shift > 0]
        new_el[moving], new_wr[moving] = _grip_ik(sh[moving], el[moving], wr[moving], target[shift > 0])
        _place_arm(sol, side, new_el, new_wr, R)


_CLEAR_TURN_RATE = np.radians(180.0)   # rad/s: how fast the final ball clearance may turn the hand (both ways in time)


def _hand_transforms(R, rest, side, bones, curves, idx):
    """Posed hand + finger bone transforms relative to the wrist on frames idx, from the final hand rotation and the
    final (smoothed) finger curves: exactly what the armature shows."""
    name = "hand_" + side
    Rr, hr, _ = rest[name]
    base = R[idx] @ Rr.T
    out = {name: (base, np.zeros((len(idx), 3)), hr)}
    for finger in _FINGERS:
        p_delta, origin, p_rest = base, np.zeros((len(idx), 3)), hr
        for joint in (1, 2, 3):
            bn = f"{finger}{joint:02d}_{side}"
            if bn not in bones:
                break
            b = bones[bn]
            basis, rest_h = np.asarray(b.matrix_local)[:3, :3], np.asarray(b.head_local)
            key = f'pose.bones["{bn}"].rotation_quaternion'
            if all((key, i) in curves for i in range(4)):
                q = np.stack([np.asarray(curves[(key, i)], float)[idx] for i in range(4)], 1)
                Rq = Rotation.from_quat(q, scalar_first=True).as_matrix()
            else:
                Rq = np.broadcast_to(np.eye(3), (len(idx), 3, 3))
            head = origin + p_delta @ (rest_h - p_rest)
            p_delta, origin, p_rest = p_delta @ basis @ Rq @ basis.T, head, rest_h
            out[bn] = (p_delta, head, rest_h)
    return out


def _prep_hand_skin(hand_mesh, bone_names):
    """Precompute compact per-bone vertex slices and normalized weights for fast hand skinning."""
    verts, names, bone_ids, vertex_ids, weights = hand_mesh
    name_to_idx = {n: i for i, n in enumerate(names)}
    known = [name_to_idx[n] for n in bone_names if n in name_to_idx]
    if not known:
        return 0, []
    sel = np.isin(bone_ids, known)
    total = np.bincount(vertex_ids[sel], weights=weights[sel], minlength=len(verts))
    use = total > 0.5
    n_used = int(use.sum())
    if n_used == 0:
        return 0, []
    idx = np.cumsum(use) - 1
    slices = []
    for n in bone_names:
        bi = name_to_idx.get(n)
        if bi is None:
            continue
        m = (bone_ids == bi) & use[vertex_ids]
        if not m.any():
            continue
        ids = vertex_ids[m]
        v_sub = np.ascontiguousarray(verts[ids])
        w_sub = np.ascontiguousarray(weights[m] / total[ids])
        cols = np.ascontiguousarray(idx[ids], np.intp)
        unique = len(np.unique(cols)) == len(cols)
        slices.append((n, v_sub, w_sub, cols, unique))
    return n_used, slices


def _skin(hand_mesh, transforms, _table=None):
    n_used, slices = _prep_hand_skin(hand_mesh, list(transforms.keys())) if _table is None else _table
    T = len(next(iter(transforms.values()))[0])
    skin = np.zeros((T, n_used, 3))
    for n, v_sub, w_sub, cols, unique in slices:
        if n not in transforms:
            continue
        delta, head, rh = transforms[n]
        contrib = ((delta @ (v_sub - rh).T).transpose(0, 2, 1) + head[:, None]) * w_sub[None, :, None]
        if unique:
            skin[:, cols] += contrib
        else:
            np.add.at(skin, (slice(None), cols), contrib)
    return skin


def _seg_dist(p, a, b):
    """Distance from points p [n, 3] to segments a-b [n, 3]."""
    ab = b - a
    t = np.clip(np.einsum("ni,ni->n", p - a, ab) / np.maximum((ab * ab).sum(-1), 1e-12), 0, 1)
    return np.linalg.norm(p - (a + ab * t[:, None]), axis=-1)


def _obstacles(ball, radius, joints, J, height, side):
    """What a hand must not sink into: the ball, and (with joints + height) its own thighs and trunk. Each entry is
    (depth(points [n, V, 3], idx) -> [n, V], centre(point [n, 3], idx) -> [n, 3], trigger, target,
    reach(wrist [n, 3], idx) -> [n]) in metres. `reach` is a lower bound on the distance from the wrist to any point
    with positive depth: a hand whose vertices all lie within L of the wrist cannot touch the obstacle where
    reach > L, so those frames need no skinning."""
    obs = [(lambda pts, idx: radius - np.linalg.norm(pts - ball[idx, None], axis=-1),
            lambda c, idx: ball[idx], 0.004, 0.001,              # fingertips resting on the ball are fine
            lambda w, idx: np.linalg.norm(w - ball[idx], axis=-1) - radius)]
    if joints is None or height is None:
        return obs
    from sim2rim.render.body_profile import THIGH_PROFILE, TORSO_PROFILE, torso_depth
    H = float(height)
    thigh_r = float(THIGH_PROFILE[:, 1].max()) * H
    # torso_depth > 0 needs a point inside the ellipse (half axes hw, hd around yc) at a in (-0.05, 1) along
    # pelvis->neck, i.e. within sqrt(hw^2 + (|yc| + hd)^2) = sqrt(p0^2 + max(p1, p2)^2) * H of that axis segment.
    torso_r = float(np.sqrt(TORSO_PROFILE[:, 1] ** 2 + np.maximum(TORSO_PROFILE[:, 2], TORSO_PROFILE[:, 3]) ** 2).max()) * H
    for s2 in "lr":
        hip, knee = joints[:, J[s2 + "_hip"]], joints[:, J[s2 + "_knee"]]

        def depth(pts, idx, hip=hip, knee=knee):
            ab = knee[idx] - hip[idx]
            t = np.clip(np.einsum("nvi,ni->nv", pts - hip[idx, None], ab) / np.maximum((ab * ab).sum(-1), 1e-9)[:, None], 0, 1)
            axis_pt = hip[idx, None] + ab[:, None] * t[..., None]
            return np.interp(t, THIGH_PROFILE[:, 0], THIGH_PROFILE[:, 1]) * H - np.linalg.norm(pts - axis_pt, axis=-1)

        def centre(c, idx, hip=hip, knee=knee):
            ab = knee[idx] - hip[idx]
            t = np.clip(np.einsum("ni,ni->n", c - hip[idx], ab) / np.maximum((ab * ab).sum(-1), 1e-9), 0, 1)
            return hip[idx] + ab * t[:, None]
        def reach(w, idx, hip=hip, knee=knee):
            return _seg_dist(w, hip[idx], knee[idx]) - thigh_r
        obs.append((depth, centre, 0.006, 0.002, reach))
    pel, neck = joints[:, J["pelvis"]], joints[:, J["neck"]]

    def t_depth(pts, idx):
        return torso_depth(joints[idx], pts, 0.0, H)

    def t_centre(c, idx):
        ab = neck[idx] - pel[idx]
        t = np.clip(np.einsum("ni,ni->n", c - pel[idx], ab) / np.maximum((ab * ab).sum(-1), 1e-9), 0, 1)
        return pel[idx] + ab * t[:, None]
    def t_reach(w, idx):
        return _seg_dist(w, pel[idx] - 0.05 * (neck[idx] - pel[idx]), neck[idx]) - torso_r
    obs.append((t_depth, t_centre, 0.006, 0.002, t_reach))
    return obs


def _clear_ball(sol, side, rest, bones, curves, ball, radius, hand_mesh, segment, fps, pinned=None, joints=None, J=None,
                height=None, rounds=3):
    """Last step: no hand or finger vertex inside the ball, nor (given joints + height) inside its own thighs or
    trunk. Where the final pose (after every smoothing and limit) still sinks into one, turn the hand about the wrist
    by the smallest angle that clears it, spread over the neighbouring frames no faster than _CLEAR_TURN_RATE (a
    one-frame correction made the hand snap); the turning axis rides in the forearm frame."""
    name, fore = "hand_" + side, "lowerarm_" + side
    R, wrist, hand = sol[name]
    R = R.copy()
    T, rate = len(R), _CLEAR_TURN_RATE / fps
    F = sol[fore][0]
    frames = np.arange(T)
    # Finger curves never change inside `_clear_ball` — only the wrist rotation `R[t]` rotates the hand.
    # Skin ONCE in hand-local space (R = I); any rotated pose is then just `skin_local[idx] @ R[idx].T`!
    eye_T = np.broadcast_to(np.eye(3), (T, 3, 3))
    skin_local = _skin(hand_mesh, _hand_transforms(eye_T, rest, side, bones, curves, frames))
    # Hand extent per frame (max vertex distance from the wrist; rotation-invariant; +1 cm covers float noise).
    extent = np.linalg.norm(skin_local, axis=-1).max(axis=1) + 0.01
    for depth_fn, centre_fn, trigger, target, reach_fn in _obstacles(ball, radius, joints, J, height, side):
        # Frames where no hand vertex can have positive depth are never `bad`: skip rotating/testing them.
        near = frames[reach_fn(wrist, frames) < extent]
        if not len(near):
            continue
        for _ in range(rounds):
            skin = (skin_local[near] @ R[near].swapaxes(-1, -2)) + wrist[near, None]
            d0 = depth_fn(skin, near).max(axis=1)
            bad = d0 > trigger
            if pinned is not None:
                bad &= ~pinned[near]
            if not bad.any():
                break
            bi = near[bad]
            sk = skin[bad] - wrist[bi, None]
            c = centre_fn(skin[bad].mean(axis=1), bi) - wrist[bi]
            axis = _nrm(np.cross(c, sk.mean(axis=1)))
            lo, hi = np.zeros(len(bi)), np.full(len(bi), np.radians(90.0))
            for _ in range(10):
                mid = 0.5 * (lo + hi)
                rot = np.einsum("nij,nvj->nvi", _axis_rotation(axis, mid), sk) + wrist[bi, None]
                ok = depth_fn(rot, bi).max(axis=1) <= target
                hi, lo = np.where(ok, mid, hi), np.where(ok, lo, mid)
            full_need, full_axis = np.zeros(T), np.zeros((T, 3))
            full_need[bi] = hi
            full_axis[bi] = np.einsum("nji,nj->ni", F[bi], axis)          # forearm-local
            env, src = np.zeros(T), np.full(T, -1)
            for k in np.flatnonzero(full_need > 0):
                reach = int(np.ceil(full_need[k] / rate))
                w = np.arange(max(0, k - reach), min(T, k + reach + 1))
                w = w[segment[w] == segment[k]]
                e = full_need[k] - rate * np.abs(w - k)
                take = e > env[w]
                env[w[take]], src[w[take]] = e[take], k
            if pinned is not None:
                env[pinned] = 0.0
            act = np.flatnonzero(env > 1e-4)
            if not len(act):
                break
            ax_w = _nrm(np.einsum("tij,tj->ti", F[act], full_axis[src[act]]))
            R[act] = _axis_rotation(ax_w, env[act]) @ R[act]
    sol[name] = R, wrist, hand


_HAND_TURN_RATE = np.radians(540.0)   # rad/s, hand rotation relative to the forearm


def _steady_rotation(R, parent, segment, fps, rate=_HAND_TURN_RATE):
    """Rate-limit a bone's rotation relative to its parent between frames (within camera segments). The per-frame
    palm aim / ball fit could turn the rendered hand 60-100 deg in one frame while the engine hand moved < 10 deg."""
    if len(R) < 2:
        return R
    q = Rotation.from_matrix(np.einsum("tji,tjk->tik", parent, R)).as_quat()
    lim = float(rate / fps)
    cos_half_lim = math.cos(0.5 * lim)
    out = q.copy()
    for t in range(1, len(q)):
        if segment[t] != segment[t - 1]:
            continue
        p0, p1 = out[t - 1], q[t]
        dot = float(p0[0] * p1[0] + p0[1] * p1[1] + p0[2] * p1[2] + p0[3] * p1[3])
        if dot < 0.0:
            p1, dot = -p1, -dot
        if dot >= cos_half_lim:
            out[t] = p1
            continue
        # SLERP from p0 toward p1 by exact fraction lim / ang (equivalent to prev * exp(step * lim / ang)).
        half_ang = math.acos(min(1.0, dot))
        frac = 0.5 * lim / half_ang
        sin_ha = math.sin(half_ang)
        w0 = math.sin((1.0 - frac) * half_ang) / sin_ha
        w1 = math.sin(frac * half_ang) / sin_ha
        qt = w0 * p0 + w1 * p1
        out[t] = qt / math.sqrt(float(qt[0] * qt[0] + qt[1] * qt[1] + qt[2] * qt[2] + qt[3] * qt[3]))
    return parent @ Rotation.from_quat(out).as_matrix()


_FINGERS = ("thumb_", "index_", "middle_", "ring_", "pinky_")


def _smooth_finger_curves(curves, segment, fps):
    """Remove 1-2 frame spikes from finger rotation tracks (median), then soften (zero-phase Gaussian), per camera
    segment. Each frame's curl was solved on its own, so the contact fit could flick a finger 30-50 deg for a frame."""
    bones = sorted({k[0].split('"')[1] for k in curves if k[0].endswith("rotation_quaternion") and k[0].split('"')[1].startswith(_FINGERS)})
    width = max(3, int(round(0.15 * fps)) | 1)
    for b in bones:
        key = f'pose.bones["{b}"].rotation_quaternion'
        if not all((key, i) in curves for i in range(4)):
            continue
        q = np.stack([np.asarray(curves[(key, i)], float) for i in range(4)], 1)
        for t in range(1, len(q)):
            if q[t] @ q[t - 1] < 0:
                q[t] = -q[t]
        for seg in np.unique(segment):
            m = np.flatnonzero(segment == seg)
            if len(m) >= width:
                q[m] = gaussian_filter1d(median_filter(q[m], size=(width, 1), mode="nearest"), 1.0, axis=0, mode="nearest")
        q /= np.linalg.norm(q, axis=1, keepdims=True)
        for i in range(4):
            curves[(key, i)] = q[:, i]


def _step_lifts(joints, J, height, cuts, fps):
    """Give a short shuffle clearance while the opposite foot bears weight."""
    if len(joints) < 3:
        return {}
    links = np.ones(len(joints)-1, bool) if cuts is None else ~np.asarray(cuts[1:], bool)
    upright = joints[:, J["pelvis"], 2] > .36 * height
    speed, ground = {}, {}
    for side in "lr":
        points = joints[:, [J[side + "_toe"], J[side + "_heel"]]]
        # A stationary heel or toe is a pivot, even when the ankle travels.
        speed[side] = np.linalg.norm(np.diff(points[:, :, :2], axis=0), axis=2).min(1) * fps
        ground[side] = points[:, :, 2].min(1) < .012 * height
    lifts = {}
    for side, other in (("l", "r"), ("r", "l")):
        stance = ground[other] & upright
        loaded = links & stance[:-1] & stance[1:] & (speed[other] < .19 * height)
        moving = loaded & ground[side][:-1] & ground[side][1:] & (speed[side] > .23 * height)
        mid = np.flatnonzero(moving[1:] & moving[:-1]) + 1
        if not len(mid):
            continue
        lift = np.zeros(len(joints))
        lift[mid] = np.minimum(.022 * height, .023 * np.maximum(speed[side][mid-1], speed[side][mid]))
        # Include takeoff and landing without borrowing across cuts or
        # lifting both feet at the same time.
        for _ in range(max(1, round(.08 * fps))):
            spread = np.maximum(0., lift - .24 * height / fps)
            lift[1:] = np.maximum(lift[1:], spread[:-1] * loaded)
            lift[:-1] = np.maximum(lift[:-1], spread[1:] * loaded)
        lifts[side] = lift
    return lifts


def _lift_steps(sol, joints, J, height, cuts, fps):
    lifts = _step_lifts(joints, J, height, cuts, fps)
    for side, lift in lifts.items():
        offset = np.zeros((len(joints), 3))
        offset[:, 2] = lift
        rot, hip, knee = sol["thigh_" + side]
        sol["thigh_" + side] = _swing(knee - hip, knee + offset - hip) @ rot, hip, knee + offset
        for part in ("calf_", "foot_", "ball_"):
            rot, start, end = sol[part + side]
            sol[part + side] = rot, start + offset, end + offset
    return lifts


def _seat_soles(shoes, sol, rest, joints, J, height):
    coords, sole_clear = np.array([v.co[:] for v in shoes.data.vertices]), SOLE_CLEARANCE_FRAC * ANKLE_H_FRAC * height
    for side, sign in (("l", 1), ("r", -1)):
        sole = np.flatnonzero((coords[:, 0] * sign > 0) & (coords[:, 2] < rest["foot_" + side][1][2]))
        if not len(sole):
            continue
        weights = {}
        for i, vi in enumerate(sole):
            for grp in shoes.data.vertices[int(vi)].groups:
                if (name := shoes.vertex_groups[grp.group].name) in sol:
                    weights.setdefault(name, np.zeros(len(sole)))[i] = grp.weight
        z = np.zeros((len(joints), len(sole)))
        for name, weight in weights.items():
            R, head, tail = sol[name]
            R0, origin, length = rest[name]
            up = R[:, 2, :].copy()
            if name not in _NO_STRETCH:
                up[:, 1] *= np.linalg.norm(tail - head, axis=1) / length
            z += (up @ ((coords[sole] - origin) @ R0).T + head[:, 2:3]) * weight
        z /= np.maximum(sum(weights.values()), 1e-12)
        shift = np.maximum(0, np.minimum(joints[:, J[side + "_toe"], 2], joints[:, J[side + "_heel"], 2]) - sole_clear) + 0.001 - z.min(1)
        offset = np.column_stack((np.zeros_like(shift), np.zeros_like(shift), shift))
        rot, hip, knee = sol["thigh_" + side]
        sol["thigh_" + side] = _swing(knee - hip, knee + offset - hip) @ rot, hip, knee + offset
        for name in ("calf_" + side, "foot_" + side, "ball_" + side):
            R, head, tail = sol[name]
            sol[name] = R, head + offset, tail + offset


def _arm_inbetweens(sol, rest, bones, curves, mesh, court, ball, cuts, height, side, *, sample=None):
    """Insert arm poses only in intervals where linear animation clips.

    Match Blender's component-wise linear quaternion interpolation,
    including the phalanges. Move the wrist, keeping the elbow connected.
    The numbered poses and the flight of the ball stay unchanged.
    """
    name, fore, upper = ("hand_"+side, "lowerarm_"+side, "upperarm_"+side)
    R, wr, _ = sol[name]
    valid = ~np.asarray(cuts, bool)[1:] if cuts is not None else np.ones(len(wr)-1, bool)
    up = _nrm(sol["neck_01"][1] - sol["pelvis"][1])
    front = _nrm(np.cross(sol["upperarm_l"][1] - sol["upperarm_r"][1], up))
    head = sol["head"][1] + height * (.016 * up + .012 * front)
    hoop = np.where(wr[:, :1] > 0., court.rim_center(1), court.rim_center(-1))
    near = ((np.linalg.norm(wr-ball, axis=1) < court.ball_radius + .24) |
            (np.linalg.norm(wr-head, axis=1) < .37) | (np.linalg.norm(wr-hoop, axis=1) < .55))
    intervals = np.flatnonzero(valid & (near[1:] | near[:-1]))
    if not len(intervals):
        return {}
    steps = 8
    i = np.repeat(intervals, steps - 1)
    u = np.tile(np.arange(1, steps) / steps, len(intervals))

    def mix(x):
        return x[i] + u[:, None] * (x[i+1] - x[i])

    def rotation(x):
        return Rotation.from_quat(mix(_quat(x)), scalar_first=True).as_matrix()

    sub = {k: mix(np.asarray(v)[:, None])[:, 0] for k, v in curves.items()
           if side + '"].rotation_quaternion' in k[0]}
    frame = np.arange(len(i))
    skin = _skin(mesh, _hand_transforms(rotation(R), rest, side, bones, sub, frame))
    if not skin.shape[1]:
        return {}
    wrist = mix(wr)
    target = wrist.copy()
    rim = hoop[i]
    ring = court.rim_radius + court.rim_tube
    obstacles = [(mix(head), .074*height), (mix(ball), court.ball_radius + .002)]
    for _ in range(8):
        before = target.copy()
        close = np.flatnonzero(np.linalg.norm(target-rim, axis=1) < .52)
        if len(close):
            points = skin[close] + (target[close] - rim[close])[:, None]
            radial = np.linalg.norm(points[:, :, :2], axis=2)
            dist = np.hypot(radial - ring, points[:, :, 2])
            hit = dist.min(1) < court.rim_tube + .001
            if hit.any():
                j = close[hit]
                axis = _nrm((target[j] - rim[j])[:, :2])
                depth = ring + court.rim_tube + .002 - np.einsum("tvi,ti->tv", points[hit, :, :2], axis)
                shift = np.where(np.abs(points[hit, :, 2]) < .023, depth, 0.).max(1)
                target[j, :2] += axis * shift.clip(0., .07)[:, None]
        for center, radius in obstacles:
            close = np.flatnonzero(np.linalg.norm(target-center, axis=1) < radius + .24)
            if len(close):
                normal, gap = _closest_skin(skin[close], target[close] - center[close])
                target[close] += normal * (radius-gap).clip(min=0.)[:, None]
        if np.max(np.abs(target-before)) < 1.e-5:
            break
    if sample is not None:
        sample(i, u, skin + target[:, None])
    moved = np.linalg.norm(target-wrist, axis=1) > .00005
    use = np.repeat(moved.reshape(-1, steps-1).any(1), steps-1)
    if not use.any():
        return {}
    # Include the original keys bounding each correction. The animation
    # writer may otherwise have removed identical neighbouring samples.
    times = i[use] + u[use] + 1
    original = np.unique(np.r_[i[use], i[use]+1])
    result = {}

    def add(bone, prop, values, base):
        path = f'pose.bones["{bone}"].{prop}'
        for col in range(values.shape[1]):
            result[path, col] = (np.r_[original+1, times], np.r_[base[original, col], values[:, col]])

    sh, el = sol[upper][1:]
    s, e, w = mix(sh)[use], mix(el)[use], wrist[use]
    t = target[use]
    new, _ = _grip_ik(s, e, w, t)
    for b, start, end in ((name, t, None), (fore, new, t), (upper, s, new)):
        rest_rot, origin, length = rest[b]
        rot, h, tail = sol[b]
        if b != upper:
            add(b, "location", (start-origin) @ rest_rot, (h-origin) @ rest_rot)
        if end is not None:
            base = _quat(rest_rot.T @ rot)
            interp = mix(base)[use]
            world = rest_rot @ Rotation.from_quat(interp, scalar_first=True).as_matrix()
            desired = _swing(world[:, :, 1], end-start) @ world
            q = _quat(rest_rot.T @ desired)
            q[np.sum(q*interp, 1) < 0] *= -1
            add(b, "rotation_quaternion", q, base)
            if b not in _NO_STRETCH:
                result[f'pose.bones["{b}"].scale', 1] = (
                    np.r_[original+1, times],
                    np.r_[np.linalg.norm(tail[original]-h[original], axis=1), np.linalg.norm(end-start, axis=1)] / length)
    return result


def pose_bones(arm, joints, J, animate_fn, head_rest=None, ball=None, releases=(), fps=30,
               cuts=None, shoes=None, height=None, ball_radius=0.1194, *, hand_mesh=None, possession=None, court=None):
    rest = {b: ((M := np.array(arm.data.bones[b].matrix_local))[:3, :3], M[:3, 3], float(arm.data.bones[b].length)) for b in _ORDER}
    sol = solve_pose(rest, joints, J, head_rest=head_rest)
    if shoes is not None:
        _seat_soles(shoes, sol, rest, joints, J, height)
    landmarks = {"l_shoulder": "upperarm_l", "r_shoulder": "upperarm_r", "spine": "spine_01", "chest": "spine_03",
                 "l_elbow": "lowerarm_l", "r_elbow": "lowerarm_r"}
    extra = _pose_hands(arm, sol, rest, joints, J, ball, releases, fps, cuts, ball_radius, hand_mesh, possession, height) if ball is not None else {}
    if court is not None and hand_mesh is not None and ball is not None:
        _clear_hand_rims(sol, rest, arm.data.bones, extra, hand_mesh, court, ball, cuts, fps)
    if shoes is not None:
        _lift_steps(sol, joints, J, height, cuts, fps)
    for sd in ("l", "r"):
        if not np.array_equal(sol["hand_" + sd][1], joints[:, J[sd + "_wrist"]]):
            landmarks[sd + "_wrist"] = "hand_" + sd
    kp_override = {name: np.round(sol[bone][1], 4).tolist() for name, bone in landmarks.items()}
    for sd in ("l", "r"):
        if shoes is not None:
            offset = sol["foot_" + sd][1] - joints[:, J[sd + "_ankle"]]
            for jn in ("knee", "ankle", "heel", "toe"):
                kp_override[sd + "_" + jn] = np.round(joints[:, J[sd + "_" + jn]] + offset, 4).tolist()
        if ball is not None:
            R, wrist, _ = sol["hand_" + sd]
            kp_override[sd + "_hand"] = np.round(wrist + R[:, :, 1] * rest["hand_" + sd][2], 4).tolist()
    intermediate = {}
    if court is not None and hand_mesh is not None and ball is not None and height is not None:
        for side in "lr":
            intermediate.update(_arm_inbetweens(sol, rest, arm.data.bones, extra, hand_mesh, court,
                                                ball, cuts, height, side))
    for b, (R, head, tail) in sol.items():
        Rr, hr, L = rest[b]
        loc, q, pre = (head - hr) @ Rr, _quat(np.einsum("ji,tjk->tik", Rr, R)), f'pose.bones["{b}"].'
        arm.pose.bones[b].rotation_mode = "QUATERNION"
        for i in range(3):
            extra[(pre + "location", i)] = loc[:, i]
        if b not in _NO_STRETCH:
            extra[(pre + "scale", 1)] = np.linalg.norm(tail - head, axis=-1) / max(L, 1e-6)
        for i in range(4):
            extra[(pre + "rotation_quaternion", i)] = q[:, i]
    animate_fn(arm, extra=extra)
    if intermediate and getattr(arm, "animation_data", None):
        action = arm.animation_data.action
        for (path, channel), (frames, values) in intermediate.items():
            curve = action.fcurve_ensure_for_datablock(arm, path, index=channel)
            present = {key.co.x for key in curve.keyframe_points}
            for frame, value in zip(frames, values):
                if frame not in present:
                    key = curve.keyframe_points.insert(frame, value, options={"FAST"})
                    key.interpolation = "LINEAR"
            curve.update()
    return kp_override
