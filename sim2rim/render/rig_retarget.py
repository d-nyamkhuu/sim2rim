"""Map joint samples to the rig and seat its feet.

Rest bones store (basis, head, length). Solved bones store per-frame
(rotation, head, tail) arrays in world space. Foot corrections update
that solution in place before it is converted to animation channels."""
from __future__ import annotations

import numpy as np
from scipy.ndimage import uniform_filter1d

from sim2rim.core.skeleton import ANKLE_H_FRAC, SOLE_CLEARANCE_FRAC, two_bone_ik
from sim2rim.core.geom import normalized
from sim2rim.render.rig_kinematics import bone_frame, swing_between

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
NO_STRETCH = {"hand_l", "hand_r", "ball_l", "ball_r", "head"}
ORDER = list(BONE_MAP)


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
    Fp = bone_frame(g("neck") - g("chest"), g("l_shoulder") - g("r_shoulder"))
    Fr = bone_frame((hr["neck_01"] - hr["spine_03"])[None], np.array([[1.0, 0.0, 0.0]]))[0]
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
    for b in ORDER:
        hj, tj, _ = BONE_MAP[b]
        head, tail = pts[hj], pts[tj]
        ydir = tail - head
        if b == "head":
            Fp = bone_frame(np.cross(pts["nose"] - 0.5 * (pts["l_ear"] + pts["r_ear"]), side_pose["ear"]), side_pose["ear"])
            Fr = (bone_frame(np.asarray(head_rest[0])[None], np.asarray(head_rest[1])[None])[0] if head_rest is not None
                  else bone_frame(np.array([[0.0, 0.0, 1.0]]), np.array([[1.0, 0.0, 0.0]]))[0])
            R = Fp @ (Fr.T @ Rr[b])
        elif b.startswith(("foot_", "ball_")):
            sd = b[-1]
            Fp = bone_frame(ydir, np.cross([0.0, 0.0, 1.0], pts[f"{sd}_toe"] - pts[f"{sd}_heel"]))
            Fr = bone_frame(Rr[b][:, 1][None], np.cross([0.0, 0.0, 1.0], Rr["foot_" + sd][:, 1])[None])[0]
            R = Fp @ (Fr.T @ Rr[b])
        elif b in _FRAMED:
            # The engine trunk is a straight chain that is vertical when standing; the rig's rest trunk is curved
            # (pelvis bone ~30 deg back along the lumbar curve, spine_01 / neck forward). Map the engine's neutral
            # (vertical) segment to the rest bone so an upright engine pose keeps the rig's natural posture and
            # lean / side-lean rotate it from there. Aligning each bone's own axis with the chain instead
            # straightened the curve and pitched every pelvis ~30 deg.
            Fp = bone_frame(ydir, sum(w * normalized(side_pose[k]) for w, k in _FRAMED[b]))
            Fr = bone_frame(np.array([[0.0, 0.0, 1.0]]), sum(w * normalized(side_rest[k]) for w, k in _FRAMED[b])[None])[0]
            R = Fp @ (Fr.T @ Rr[b])
        else:
            par = _SWING_PARENT[b]
            if b.startswith("clavicle_"):
                # Carry the clavicle root rigidly with the chest; the engine helper point sat ~3 cm back/down of it,
                # shearing the skin at the base of the neck. The tail (shoulder) is unchanged.
                head = _carry(out[par], rest[par], rest[b][1])
                ydir = tail - head
            D = out[par][0] @ Rr[par].T
            R = swing_between(D @ Rr[b][:, 1], ydir) @ D @ Rr[b]
        if b == "neck_01":
            # The framed neck keeps its rest forward tilt, but the head bone sits on the engine chain; aim the neck
            # at it so neck and head meet (the face stays on the sim's head, which GT landmarks are taken from).
            R = swing_between(R[:, :, 1], ydir) @ R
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
    side = lambda d: 0.5 * normalized(d["hip"]) + 0.5 * normalized(d["sh"])
    Fp = bone_frame(pts["neck"] - pts["pelvis"], side(side_pose))
    Fr = bone_frame(line[None], side(side_rest)[None])[0]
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


def lift_steps(sol, joints, J, height, cuts, fps):
    lifts = _step_lifts(joints, J, height, cuts, fps)
    for side, lift in lifts.items():
        offset = np.zeros((len(joints), 3))
        offset[:, 2] = lift
        rot, hip, knee = sol["thigh_" + side]
        sol["thigh_" + side] = swing_between(knee - hip, knee + offset - hip) @ rot, hip, knee + offset
        for part in ("calf_", "foot_", "ball_"):
            rot, start, end = sol[part + side]
            sol[part + side] = rot, start + offset, end + offset
    return lifts


def seat_soles(shoes, sol, rest, joints, J, height):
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
            if name not in NO_STRETCH:
                up[:, 1] *= np.linalg.norm(tail - head, axis=1) / length
            z += (up @ ((coords[sole] - origin) @ R0).T + head[:, 2:3]) * weight
        z /= np.maximum(sum(weights.values()), 1e-12)
        shift = np.maximum(0, np.minimum(joints[:, J[side + "_toe"], 2], joints[:, J[side + "_heel"], 2]) - sole_clear) + 0.001 - z.min(1)
        offset = np.column_stack((np.zeros_like(shift), np.zeros_like(shift), shift))
        rot, hip, knee = sol["thigh_" + side]
        sol["thigh_" + side] = swing_between(knee - hip, knee + offset - hip) @ rot, hip, knee + offset
        for name in ("calf_" + side, "foot_" + side, "ball_" + side):
            R, head, tail = sol[name]
            sol[name] = R, head + offset, tail + offset
