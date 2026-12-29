"""Construct bone frames and constrain the arm to its anatomical range.

The wrist and forearm solvers work on batches of world-space samples.
Hand axes are expressed in the local rest frame of the hand."""
from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation

from sim2rim.core.geom import normalized


def bone_frame(y, side):
    y = normalized(y)
    x = normalized(side - y * np.sum(side * y, -1, keepdims=True))
    return np.stack([x, y, np.cross(x, y)], -1)


def swing_between(a, b):
    a, b = normalized(a), normalized(b)
    v, c = np.cross(a, b), np.clip(np.sum(a * b, -1), -1.0, 1.0)
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    fallback = np.where(np.abs(a[..., :1]) < 0.9, [1.0, 0.0, 0.0], [0.0, 1.0, 0.0])
    ax = np.where(n > 1e-7, v / np.maximum(n, 1e-7), normalized(np.cross(a, fallback)))
    return Rotation.from_rotvec(ax * np.arctan2(n[..., 0], c)[..., None]).as_matrix()


def axis_rotation(axis, angle):
    return Rotation.from_rotvec(axis * angle[:, None]).as_matrix()


def seg_dist(p, a, b):
    """Distance from points p [n, 3] to segments a-b [n, 3]."""
    ab = b - a
    t = np.clip(np.einsum("ni,ni->n", p - a, ab) / np.maximum((ab * ab).sum(-1), 1e-12), 0, 1)
    return np.linalg.norm(p - (a + ab * t[:, None]), axis=-1)


_WRIST = np.radians([55.0, 55.0, 20.0, 30.0])   # flexion (palm side), extension, radial (thumb side), ulnar deviation


def limit_wrist(rotation, local_forward, forearm, local_palm=None, local_across=None):
    """Keep the hand within the wrist's range of motion relative to the forearm. With the hand's palm normal and
    thumb-side axis given, the limit is an ellipse (flexion/extension x radial/ulnar deviation): sideways bend is
    much smaller than flexion, which a single cone allowed up to 55 deg toward the pinky."""
    if local_palm is not None and local_across is not None:
        hy = normalized(np.asarray(local_forward, float))
        pa = normalized(np.asarray(local_palm, float) - hy * (np.asarray(local_palm, float) @ hy))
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
        target = normalized(hy[None] - np.tan(flex)[:, None] * pa[None] - np.tan(dev)[:, None] * ac[None])
        out = rotation.copy()
        out[over] = rotation[over] @ swing_between(target[over], normalized(f[over]))
        return out
    fwd = rotation @ local_forward
    axis = np.cross(forearm, fwd)
    sine = np.linalg.norm(axis, axis=1)
    angle = np.arctan2(sine, (forearm * fwd).sum(1))
    hinge = normalized(rotation[:, :, 0] - fwd * (rotation[:, :, 0] * fwd).sum(1, keepdims=True))
    return axis_rotation(np.where((sine < 1e-7)[:, None], hinge, normalized(axis)), -np.maximum(angle - np.radians(55), 0)) @ rotation


TWIST = np.radians([80.0, 85.0])     # forearm pronation, supination from thumb-up (typical active range)
_TWIST_RATE = np.radians(540.0)       # rad/s: how fast a twist correction eases in and out


def forearm_twist(R, local_across, shoulder, elbow, wrist, sign):
    """Forearm twist of a bone rotation R [T,3,3], as rom_check.forearm_twist measures it on the rendered rig: the
    thumb-side axis (local_across, pinky -> index knuckle in bone coordinates) against the elbow's hinge plane, about
    the forearm. 0 = thumb toward the shoulder side of the plane (thumb-up with the elbow bent), > 0 = supination.
    sign = 1 right arm, -1 left. Returns (twist rad, elbow flexion rad, forearm direction)."""
    return thumb_roll(shoulder, elbow, wrist, R @ local_across, sign)


def thumb_roll(shoulder, elbow, wrist, thumb, sign):
    """Measure one or more elbow candidates per frame in the same hinge convention."""
    up, fo = normalized(elbow - shoulder), normalized(wrist - elbow)
    ref = normalized(-up + fo * (up * fo).sum(-1, keepdims=True))
    ac = normalized(thumb - fo * (thumb * fo).sum(-1, keepdims=True))
    tw = np.arctan2(sign * (np.cross(ref, ac) * fo).sum(-1), (ref * ac).sum(-1))
    return tw, np.arccos(np.clip((up * fo).sum(-1), -1.0, 1.0)), fo


def _roll_boundary(roll, axis, ref, sign):
    """Plane bounding the thumb direction, allowing for float32 rig positions."""
    limit = np.where(roll < 0., -TWIST[0] + np.radians(.1), TWIST[1] - np.radians(.1))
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


def fit_elbow_roll(shoulder, elbow, wrist, thumb, fingers, sign, segment, fps, obstacles=None):
    """Recover residual forearm roll by swivelling the elbow, keeping the entire hand fixed.

    The final grip fit and the discrete elbow path can each leave the other
    slightly outside its limits. The hinge plane turns with the elbow around
    the shoulder-wrist line. Each allowed roll boundary is a plane through
    the forearm, so we can solve for its nearest crossing with the thumb
    direction without rotating the palm or estimating an angular gradient.
    """
    roll, _, fore = thumb_roll(shoulder, elbow, wrist, thumb, sign)
    # Allow for single-precision bone positions on the evaluated armature.
    lo, hi = -TWIST[0] + np.radians(.1), TWIST[1] - np.radians(.1)
    i = np.flatnonzero((roll < lo) | (roll > hi))
    if not len(i):
        return elbow
    line = normalized(wrist - shoulder)
    hinge = np.cross(fore, shoulder - elbow)
    ref = normalized(np.cross(hinge[i], fore[i]))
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
    new_roll, _, axis = thumb_roll(sh[:, None], poles, wr[:, None], thumb[i, None], sign)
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
        clearance = np.minimum(.075 * height, seg_dist(el, pelvis[i], neck[i]))
        valid &= np.linalg.norm(poles - nearest, axis=2) >= clearance[:, None]
    out = elbow.copy()
    ok = valid.any(axis=1)
    out[i[ok]] = poles[ok, valid[ok].argmax(axis=1)]
    return out


def turn_forearm_grip(sol, side, axes, ball, skull, height, segment, fps):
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
    roll, flex, axis = thumb_roll(sh, el, wr, thumb, sign)
    # Include the approach to a grip, when the fingers already need
    # to clear the ball. A distant ball should not guide a free hand.
    near = np.linalg.norm(wr - ball, axis=1) < .22 * height
    i = np.flatnonzero(near & ((roll < -TWIST[0]) | (roll > TWIST[1])) & (flex > 1.e-5))
    if not len(i):
        return
    line = normalized(ball[i] - el[i])
    ref = normalized(np.cross(np.cross(axis[i], thumb[i]), axis[i]))
    normal = _roll_boundary(roll[i], axis[i], ref, -sign)
    turn = _plane_crossing(line, normal, sh[i] - el[i])
    delta = axis_rotation(line, turn)
    wrist = el[i] + np.einsum("tij,tj->ti", delta, wr[i] - el[i])
    # Near the ribs or at a travel limit, leave the wrist in place and
    # turn the palm about the wrist-ball line. This keeps all contact
    # distances but requires checking wrist flexion and deviation.
    pelvis, neck = sol["pelvis"][1][i], sol["neck_01"][1][i]
    turn_limit = min(np.radians(8.), _TWIST_RATE / fps)
    fixed = (seg_dist(wrist, pelvis, neck) < .12 * height) | (np.abs(turn) > turn_limit)
    fixed |= np.linalg.norm(wrist - wr[i], axis=1) > 1. / fps
    wrist_valid = np.ones(len(i), bool)
    if fixed.any():
        k = i[fixed]
        ray = normalized(ball[k] - wr[k])
        ref = normalized(np.cross(np.cross(axis[k], sh[k] - el[k]), axis[k]))
        plane = _roll_boundary(roll[k], axis[k], ref, sign)
        turn[fixed] = _plane_crossing(-ray, plane, thumb[k])
        delta[fixed] = axis_rotation(ray, turn[fixed])
        wrist[fixed] = wr[k]
        pose = delta[fixed] @ R[k]
        bounded = limit_wrist(pose, forward, axis[k], palm, across)
        wrist_valid[fixed] = np.max(np.abs(bounded - pose), axis=(1, 2)) < 1.e-6
    next_roll, bend, _ = forearm_twist(delta @ R[i], across, sh[i], el[i], wrist, sign)
    valid = (next_roll >= -TWIST[0]) & (next_roll <= TWIST[1])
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


def limit_twist(R, local_across, shoulder, elbow, wrist, sign, segment, fps):
    """Turn a hand (or forearm) bone about the forearm so the forearm twist stays within TWIST. Nothing else
    limited it: the palm aim, ball fit and ball clearance could turn the hand 130-180 deg from thumb-up, past what a
    radius can rotate. Each stretch of frames past the limit is held at the limit it was entered from (or left by),
    measured the short way round, so a hand that passes +-180 is not flipped between the two limits; where it enters
    by one limit and leaves by the other, the hold switches limit halfway round. With the elbow near straight the
    hinge plane is undefined (and the upper arm takes the rotation): the limit holds from 25 deg of flexion, where
    rom_check starts measuring the twist, and fades out toward 15 deg.
    Corrections ease in and out at _TWIST_RATE within a camera segment, but not across a frame where the input
    itself turns more than 90 deg (the palm aim snapping to a ball that swung across the hand): carried onto the
    snapped pose, the neighbour's correction made the snap bigger."""
    tw, flex, fo = forearm_twist(R, local_across, shoulder, elbow, wrist, sign)
    lo, hi = -TWIST[0], TWIST[1]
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
    return axis_rotation(fo, sign * corr) @ R


def limit_hand(sol, side, R, local_fwd, wrist_axes, segment, fps):
    """Wrist bend (limit_wrist), then forearm twist (limit_twist), for the hand of `side`."""
    shoulder, elbow, wrist = sol["upperarm_" + side][1], sol["lowerarm_" + side][1], sol["lowerarm_" + side][2]
    R = limit_wrist(R, local_fwd, normalized(wrist - elbow), *wrist_axes)
    return limit_twist(R, wrist_axes[1], shoulder, elbow, wrist, 1.0 if side == "r" else -1.0, segment, fps)


def grip_ik(sh, el, wr, target):
    """Batched two-bone solve. Keep the bend plane close to the animated elbow."""
    lu = np.linalg.norm(el - sh, axis=-1, keepdims=True)
    lf = np.linalg.norm(wr - el, axis=-1, keepdims=True)
    old = normalized(wr - sh)
    axis = np.where(np.linalg.norm(target - sh, axis=-1, keepdims=True) > 1e-7, normalized(target - sh), old)
    dist = np.clip(np.linalg.norm(target - sh, axis=-1, keepdims=True), np.abs(lu - lf) + 1e-5, (lu + lf) * 0.9995)
    along = (lu ** 2 - lf ** 2 + dist ** 2) / (2 * dist)
    # Carry the original bend plane by the shortest swing to the new ray.
    perp = el - sh - old * ((el - sh) * old).sum(-1, keepdims=True)
    perp = perp - (axis + old) * ((perp * axis).sum(-1, keepdims=True) /
                                  np.maximum(1 + (old * axis).sum(-1, keepdims=True), 1e-8))
    fallback = np.where(np.abs(axis[..., :1]) < 0.9, [1., 0., 0.], [0., 1., 0.])
    perp = np.where(np.linalg.norm(perp, axis=-1, keepdims=True) > 1e-7, perp, np.cross(axis, fallback))
    height = np.sqrt(np.maximum(0., lu ** 2 - along ** 2))
    return sh + along * axis + height * normalized(perp), sh + dist * axis


def grip_limits(rotation, shoulder, elbow, wrist, forward, axes, sign):
    """Apply wrist and twist limits independently before selecting a continuous path."""
    feasible = limit_wrist(rotation, forward, normalized(wrist - elbow), *axes)
    tw, flex, fo = forearm_twist(feasible, axes[1], shoulder, elbow, wrist, sign)
    correction = (np.clip(tw, -TWIST[0], TWIST[1]) - tw) * np.clip((np.degrees(flex) - 15) / 10, 0, 1)
    return axis_rotation(fo, sign * correction) @ feasible


def place_arm(sol, side, new_el, new_wr, rot):
    upper, lower, name = (n + side for n in ("upperarm_", "lowerarm_", "hand_"))
    U, sh, el = sol[upper]
    F, _, wr = sol[lower]
    hd = sol[name][2]
    sol[upper] = swing_between(el - sh, new_el - sh) @ U, sh, new_el
    sol[lower] = swing_between(wr - el, new_wr - new_el) @ F, new_el, new_wr
    sol[name] = rot, new_wr, hd + (new_wr - wr)


HAND_TURN_RATE = np.radians(540.0)   # rad/s, hand rotation relative to the forearm


def wrist_turn_limit(fps):
    """Angular budget per sample for world-space hand motion."""
    return min(np.pi, 1.5 * HAND_TURN_RATE / fps)
