"""Keep the hand surface clear of the body, ball and hoop, including between keys."""
from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation

from sim2rim.core.geom import rot_to_quat as _quat
from sim2rim.core.geom import normalized
from sim2rim.render.rig_fingers import closest_skin, hand_transforms, skin_hand
from sim2rim.render.rig_kinematics import axis_rotation, bone_frame, grip_ik, place_arm, seg_dist, swing_between
from sim2rim.render.rig_retarget import NO_STRETCH

_CLEAR_TURN_RATE = np.radians(180.0)   # rad/s: how fast the final ball clearance may turn the hand (both ways in time)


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
            return seg_dist(w, hip[idx], knee[idx]) - thigh_r
        obs.append((depth, centre, 0.006, 0.002, reach))
    pel, neck = joints[:, J["pelvis"]], joints[:, J["neck"]]

    def t_depth(pts, idx):
        return torso_depth(joints[idx], pts, 0.0, H)

    def t_centre(c, idx):
        ab = neck[idx] - pel[idx]
        t = np.clip(np.einsum("ni,ni->n", c - pel[idx], ab) / np.maximum((ab * ab).sum(-1), 1e-9), 0, 1)
        return pel[idx] + ab * t[:, None]
    def t_reach(w, idx):
        return seg_dist(w, pel[idx] - 0.05 * (neck[idx] - pel[idx]), neck[idx]) - torso_r
    obs.append((t_depth, t_centre, 0.006, 0.002, t_reach))
    return obs


def clear_ball(sol, side, rest, bones, curves, ball, radius, hand_mesh, segment, fps, pinned=None, joints=None, J=None,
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
    # Finger curves never change inside `clear_ball` — only the wrist rotation `R[t]` rotates the hand.
    # Skin ONCE in hand-local space (R = I); any rotated pose is then just `skin_local[idx] @ R[idx].T`!
    eye_T = np.broadcast_to(np.eye(3), (T, 3, 3))
    skin_local = skin_hand(hand_mesh, hand_transforms(eye_T, rest, side, bones, curves, frames))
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
            axis = normalized(np.cross(c, sk.mean(axis=1)))
            lo, hi = np.zeros(len(bi)), np.full(len(bi), np.radians(90.0))
            for _ in range(10):
                mid = 0.5 * (lo + hi)
                rot = np.einsum("nij,nvj->nvi", axis_rotation(axis, mid), sk) + wrist[bi, None]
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
            ax_w = normalized(np.einsum("tij,tj->ti", F[act], full_axis[src[act]]))
            R[act] = axis_rotation(ax_w, env[act]) @ R[act]
    sol[name] = R, wrist, hand


def head_clearance(forward, wrist, shoulder, head, height, fixed, segment, fps):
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
    outward = normalized((shoulder - head) * [1., 1., 0.])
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


def hand_separation(sol, rest, bones, curves, mesh, height, fixed, segment, fps):
    """Share the clearance between two free hands closing across the chest."""
    left, right = sol["hand_l"][1], sol["hand_r"][1]
    across = normalized(sol["upperarm_l"][1] - sol["upperarm_r"][1])
    gap = left - right
    width = np.sum(gap * across, axis=1)
    near = np.flatnonzero(~fixed & (width > 0.) & (np.linalg.norm(gap, axis=1) < 0.23 * height))
    if not len(near):
        return None
    # Project the posed fingers onto the player's axes. Hands passing
    # above or in front of each other need no extra lateral clearance.
    axes = bone_frame(across[near], np.broadcast_to([0., 0., 1.], (len(near), 3)))
    bounds = []
    for side in "lr":
        R, wrist, _ = sol["hand_" + side]
        skin = skin_hand(mesh, hand_transforms(R, rest, side, bones, curves, near))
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


def clear_hand_rims(sol, rest, bones, curves, mesh, court, ball, cuts, fps):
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
        skin = skin_hand(mesh, hand_transforms(R, rest, side, bones, curves, idx))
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
        outward = normalized(rel[idx, :2])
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
        new_el[moving], new_wr[moving] = grip_ik(sh[moving], el[moving], wr[moving], target[shift > 0])
        place_arm(sol, side, new_el, new_wr, R)


def arm_inbetweens(sol, rest, bones, curves, mesh, court, ball, cuts, height, side, *, sample=None):
    """Insert arm poses only in intervals where linear animation clips.

    Match Blender's component-wise linear quaternion interpolation,
    including the phalanges. Move the wrist, keeping the elbow connected.
    The numbered poses and the flight of the ball stay unchanged.
    """
    name, fore, upper = ("hand_"+side, "lowerarm_"+side, "upperarm_"+side)
    R, wr, _ = sol[name]
    valid = ~np.asarray(cuts, bool)[1:] if cuts is not None else np.ones(len(wr)-1, bool)
    up = normalized(sol["neck_01"][1] - sol["pelvis"][1])
    front = normalized(np.cross(sol["upperarm_l"][1] - sol["upperarm_r"][1], up))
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
    skin = skin_hand(mesh, hand_transforms(rotation(R), rest, side, bones, sub, frame))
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
                axis = normalized((target[j] - rim[j])[:, :2])
                depth = ring + court.rim_tube + .002 - np.einsum("tvi,ti->tv", points[hit, :, :2], axis)
                shift = np.where(np.abs(points[hit, :, 2]) < .023, depth, 0.).max(1)
                target[j, :2] += axis * shift.clip(0., .07)[:, None]
        for center, radius in obstacles:
            close = np.flatnonzero(np.linalg.norm(target-center, axis=1) < radius + .24)
            if len(close):
                normal, gap = closest_skin(skin[close], target[close] - center[close])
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
    new, _ = grip_ik(s, e, w, t)
    for b, start, end in ((name, t, None), (fore, new, t), (upper, s, new)):
        rest_rot, origin, length = rest[b]
        rot, h, tail = sol[b]
        if b != upper:
            add(b, "location", (start-origin) @ rest_rot, (h-origin) @ rest_rot)
        if end is not None:
            base = _quat(rest_rot.T @ rot)
            interp = mix(base)[use]
            world = rest_rot @ Rotation.from_quat(interp, scalar_first=True).as_matrix()
            desired = swing_between(world[:, :, 1], end-start) @ world
            q = _quat(rest_rot.T @ desired)
            q[np.sum(q*interp, 1) < 0] *= -1
            add(b, "rotation_quaternion", q, base)
            if b not in NO_STRETCH:
                result[f'pose.bones["{b}"].scale', 1] = (
                    np.r_[original+1, times],
                    np.r_[np.linalg.norm(tail[original]-h[original], axis=1), np.linalg.norm(end-start, axis=1)] / length)
    return result
