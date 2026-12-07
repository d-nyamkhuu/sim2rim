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
        t = np.clip(np.where(d_rig > Lr, (d_rig - Lr) / np.maximum(d_rig - d_eng, 1e-6), 0.0), 0.0, 1.0)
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
    up, fo = _nrm(elbow - shoulder), _nrm(wrist - elbow)
    ref = _nrm(-up - fo * (-up * fo).sum(1, keepdims=True))
    ac = np.einsum("tij,j->ti", R, local_across)
    ac = _nrm(ac - fo * (ac * fo).sum(1, keepdims=True))
    tw = np.arctan2(sign * (np.cross(ref, ac) * fo).sum(1), (ref * ac).sum(1))
    return tw, np.arccos(np.clip((up * fo).sum(1), -1.0, 1.0)), fo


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


def _fit_to_ball(rotation, wrist, ball, radius, hand_mesh, transforms, active, grip=None):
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
        if grip is not None:
            close = (initial >= limit) & (initial < (radii[fr] + 0.035) ** 2)
            low = np.where(close, -np.radians(25) * grip[fr], 0.0)
            closest = clearance(low)
            low = np.where(closest <= initial, low, 0.0)
            high = np.where(close & (closest >= limit), low, high)
        for _ in range(9):
            mid = (low + high) * 0.5
            inside = clearance(mid) < limit
            low, high = np.where(inside, mid, low), np.where(inside, high, mid)
        result[fr] = _axis_rotation(axis, high) @ rotation[fr]
    return result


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
    for ev in releases:
        t = int(ev["frame"])
        if ev["type"] != "block" or not 0 <= t < len(frames):
            continue
        side = ev.get("attrs", {}).get("hand")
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
        swats[side] = np.maximum(swats[side], _block_reach(sol, rest, side, tip, ball, radius, t, fps, segment))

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
        hand_axes[side] = (local_fwd, wrist_axes)
        R = _limit_hand(sol, side, R, local_fwd, wrist_axes, segment, fps)
        sol[name] = R, wrist, hand
        if not np.any(contact):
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
        side_dir = _nrm(along - toward * (toward * along).sum(axis=1, keepdims=True))
        sine = np.clip((radius + 0.018) / np.maximum(np.linalg.norm(facing_ball, axis=1), 1e-6), 0, 1)
        axis = _nrm(along + aim_weight[:, None] * (toward * np.sqrt(1 - sine * sine)[:, None] + side_dir * sine[:, None] - along))
        swung = _swing(along, axis) @ R
        normal = swung @ (rest[name][0].T @ palm)
        roll = np.arctan2((np.cross(normal, toward) * axis).sum(1), (normal * toward).sum(1)) * aim_weight
        for t in range(1, len(roll)):
            if cuts is None or not cuts[t]:
                roll[t] = roll[t - 1] + np.clip((roll[t] - roll[t - 1] + np.pi) % (2 * np.pi) - np.pi,
                                                -(16 / fps + np.pi * aim_weight[t] ** 2), 16 / fps + np.pi * aim_weight[t] ** 2)
        rotated = _axis_rotation(axis, roll) @ swung
        fore_rot, elbow, end = sol["lowerarm_" + side]
        fore_axis = _nrm(end - elbow)
        twist = 0.6 * np.arctan2(np.sin(roll), np.cos(roll)) * (axis * fore_axis).sum(axis=1)
        for t in range(1, len(twist)):
            if segment[t] == segment[t - 1]:
                twist[t] = twist[t - 1] + np.clip(twist[t] - twist[t - 1], -10 / fps, 10 / fps)
        sol["lowerarm_" + side] = _axis_rotation(fore_axis, twist) @ fore_rot, elbow, end
        extend, shooting = np.zeros(len(frames)), np.zeros(len(frames))
        for ev in releases:
            t = int(ev["frame"])
            if ev["type"] not in ("shot", "pass") or not 0 <= t < len(frames) or distance[max(0, t - round(fps * 0.25)):t + 1].min() > 0.24:
                continue
            last = max(0, t - 1)
            guide = ev["type"] == "shot" and distance[last] > np.linalg.norm(ball[last] - joints[last, J[("r" if side == "l" else "l") + "_hand"]])
            age = (frames - t) / fps + (0.08 if guide else 0)
            pulse = np.clip(1 + age / 0.12, 0, 1) * np.clip(1 - age / 0.28, 0, 1) * (segment == segment[t])
            if ev["type"] == "shot" and not guide:
                shooting = np.maximum(shooting, pulse)
            extend = np.maximum(extend, pulse)
        rotated = _limit_hand(sol, side, rotated, local_fwd, wrist_axes, segment, fps)
        rotated = _fit_to_ball(rotated, wrist, ball, radius, hand_mesh, {name: (rotated @ rest[name][0].T, np.zeros_like(wrist), rest[name][1])}, grip_intent > 0)
        rotated = _limit_hand(sol, side, rotated, local_fwd, wrist_axes, segment, fps)
        surface = {name: (rotated @ rest[name][0].T, np.zeros_like(wrist), rest[name][1])}
        for finger, splay, pad in (("thumb", 0.06, 0.016), ("index", 0.025, 0.0), ("middle", 0.0, 0.0), ("ring", -0.025, 0.007), ("pinky", -0.04, 0.015)):
            digit_r, transforms = radius + shooting * pad, {}
            p_delta, origin, p_rest = rotated @ rest[name][0].T, np.zeros_like(wrist), rest[name][1]
            for joint in (1, 2, 3):
                b = bones[f"{finger}_{joint:02d}_{side}"]
                basis = np.asarray(b.matrix_local)[:3, :3]
                d_vec, rest_h = basis[:, 1], np.asarray(b.head_local)
                bend = basis.T @ _nrm(np.cross(d_vec, palm if finger != "thumb" else _nrm(knuckle("middle") - knuckle("thumb"))))
                spread = basis.T @ _nrm(np.cross(d_vec, across))
                head = origin + p_delta @ (rest_h - p_rest)
                ray, straight, hinge = to_ball - head, p_delta @ d_vec, p_delta @ (basis @ bend)
                x, y = (ray * straight).sum(1), (ray * np.cross(hinge, straight)).sum(1)
                proj = ((ray * ray).sum(1) + b.length ** 2 - (digit_r + (0.013 if joint == 1 else 0.009)) ** 2) / (2 * b.length)
                turn = ((np.arctan2(y, x) - np.arccos(np.clip(proj / np.maximum(np.hypot(x, y), 1e-6), -1, 1))) + np.pi) % (2 * np.pi) - np.pi
                rotvec = (np.clip(turn, -0.16, (0.85, 1.05, 0.65)[joint - 1]) * contact * (1 - 0.25 * extend))[:, None] * bend
                if joint == 1:
                    rotvec += (splay * contact)[:, None] * spread
                r = Rotation.from_rotvec(rotvec)
                q, posed = r.as_quat(scalar_first=True), p_delta @ basis @ r.as_matrix()
                origin, p_rest, p_delta = head, rest_h, posed @ basis.T
                transforms[b.name] = (p_delta, head, rest_h)
                arm.pose.bones[b.name].rotation_mode = "QUATERNION"
                for i in range(4):
                    curves[(f'pose.bones["{b.name}"].rotation_quaternion', i)] = q[:, i]
            first = bones[f"{finger}_01_{side}"]
            basis, (base, pivot, _) = np.asarray(first.matrix_local)[:3, :3], transforms[first.name]
            local = {n: (r, h - pivot, h0) for n, (r, h, h0) in transforms.items()}
            fitted = _fit_to_ball(base @ basis, wrist + pivot, ball, digit_r, hand_mesh, local, grip_intent > 0, contact)
            adj = fitted @ (base @ basis).transpose(0, 2, 1)
            for n, (r, h, h0) in local.items():
                surface[n] = (adj @ r, pivot + (adj @ h[:, :, None])[:, :, 0], h0)
            q = _quat((rotated @ rest[name][0].T @ basis).transpose(0, 2, 1) @ fitted)
            for i in range(4):
                curves[(f'pose.bones["{first.name}"].rotation_quaternion', i)] = q[:, i]
        sol[name] = _limit_hand(sol, side, _fit_to_ball(rotated, wrist, ball, radius, hand_mesh, surface, grip_intent > 0), local_fwd, wrist_axes, segment, fps), wrist, hand
    for side, (local_fwd, wrist_axes) in hand_axes.items():
        name, fore = "hand_" + side, "lowerarm_" + side
        R, wrist, hand = sol[name]
        sol[name] = _limit_hand(sol, side, _steady_rotation(R, sol[fore][0], segment, fps), local_fwd, wrist_axes, segment, fps), wrist, hand
    _smooth_finger_curves(curves, segment, fps)
    if hand_mesh is not None:
        for side in hand_axes:
            pinned = np.zeros(len(frames), bool)        # a swat's fingertips are placed on the ball exactly
            for ev in releases:
                if ev["type"] == "block" and 0 <= int(ev["frame"]) < len(frames) and swats[side][int(ev["frame"])] > 0:
                    pinned[int(ev["frame"])] = True
            _clear_ball(sol, side, rest, bones, curves, ball, radius, hand_mesh, segment, fps, pinned, joints, J, height)
    for side, (local_fwd, wrist_axes) in hand_axes.items():      # the ball clearance may turn the hand past wrist/twist limits
        name, fore, sign = "hand_" + side, "lowerarm_" + side, 1.0 if side == "r" else -1.0
        shoulder, (F, elbow, end), (R, wrist, hand) = sol["upperarm_" + side][1], sol[fore], sol[name]
        R = _limit_wrist(R, local_fwd, _nrm(end - elbow))
        sol[name] = _limit_twist(R, wrist_axes[1], shoulder, elbow, end, sign, segment, fps), wrist, hand
        fore_across = rest[fore][0].T @ (rest[name][0] @ wrist_axes[1])   # the hand's thumb-side axis carried by the forearm bone
        sol[fore] = _limit_twist(F, fore_across, shoulder, elbow, end, sign, segment, fps), elbow, end
    return curves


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
    from sim2rim.sim.action_capture import THIGH_PROFILE, TORSO_PROFILE, torso_depth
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


def _steady_rotation(R, parent, segment, fps):
    """Rate-limit a bone's rotation relative to its parent between frames (within camera segments). The per-frame
    palm aim / ball fit could turn the rendered hand 60-100 deg in one frame while the engine hand moved < 10 deg."""
    if len(R) < 2:
        return R
    q = Rotation.from_matrix(np.einsum("tji,tjk->tik", parent, R)).as_quat()
    lim = float(_HAND_TURN_RATE / fps)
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


def pose_bones(arm, joints, J, animate_fn, head_rest=None, ball=None, releases=(), fps=30,
               cuts=None, shoes=None, height=None, ball_radius=0.1194, *, hand_mesh=None, possession=None):
    rest = {b: ((M := np.array(arm.data.bones[b].matrix_local))[:3, :3], M[:3, 3], float(arm.data.bones[b].length)) for b in _ORDER}
    sol = solve_pose(rest, joints, J, head_rest=head_rest)
    if shoes is not None:
        _seat_soles(shoes, sol, rest, joints, J, height)
    landmarks = {"l_shoulder": "upperarm_l", "r_shoulder": "upperarm_r", "spine": "spine_01", "chest": "spine_03",
                 "l_elbow": "lowerarm_l", "r_elbow": "lowerarm_r"}
    extra = _pose_hands(arm, sol, rest, joints, J, ball, releases, fps, cuts, ball_radius, hand_mesh, possession, height) if ball is not None else {}
    if any(ev["type"] == "block" for ev in releases):
        for sd in ("l", "r"):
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
    return kp_override
