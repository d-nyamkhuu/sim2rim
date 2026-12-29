"""Ease arm travel, wrist turns and forearm roll within continuous camera segments."""
from __future__ import annotations

import math

import numpy as np
from scipy.spatial.transform import Rotation

from sim2rim.core.geom import normalized
from sim2rim.render.rig_kinematics import (
    HAND_TURN_RATE,
    TWIST,
    axis_rotation,
    forearm_twist,
    grip_ik,
    grip_limits,
    limit_wrist,
    place_arm,
    swing_between,
    wrist_turn_limit,
)


def steady_rotation(R, parent, segment, fps, rate=HAND_TURN_RATE):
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


def blend_turns(rotation, valid, mobility, limit):
    """Spread a turn across its neighbours, preferring frames without a grip."""
    for _ in range(52):
        i, excess = excess_turns(rotation, valid, limit)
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


def relax_free_wrist(rotation, shoulder, elbow, wrist, axes, sign, free, valid, fps):
    """Ease a sideways kink left by the last elbow swivel, without twisting a grip."""
    forward, (palm, across), _ = axes
    forearm = normalized(wrist - elbow)
    finger = rotation @ forward
    along = np.sum(finger * forearm, axis=1)
    lateral = np.sum(np.cross(rotation @ palm, finger) * forearm, axis=1)
    deviation = np.abs(np.arctan2(lateral, along))
    twist, flex, _ = forearm_twist(rotation, across, shoulder, elbow, wrist, sign)
    rolled = (np.abs(twist) > np.radians(95)) & (flex > np.radians(25))
    need = free & (rolled | (deviation > np.radians(38)) | (along < np.cos(np.radians(55))))
    if not need.any():
        return rotation
    limited = limit_wrist(rotation, forward, forearm, palm, across)
    roll = np.where(rolled, np.clip(twist, -TWIST[0], TWIST[1]) - twist, 0.)
    limited = axis_rotation(forearm, sign * np.clip(roll, -.54, .54)) @ limited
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
    blend_turns(result, valid, free.astype(float) + 1e-6, np.radians(41))
    result[~free] = rotation[~free]
    return result


def ease_free_elbow(shoulder, elbow, wrist, free, valid, fps):
    """Round an isolated reversing elbow without pulling the hand off its path."""
    local = elbow - shoulder
    velocity = np.diff(local, axis=0) * fps
    reversal = np.sum(velocity[1:] * velocity[:-1], axis=1) < 0
    jerk = np.linalg.norm(np.diff(velocity, axis=0), axis=1)
    idx = np.flatnonzero(reversal & (jerk > 6.) & free[1:-1] & valid[1:] & valid[:-1]) + 1
    if not len(idx):
        return elbow
    # The elbow is restricted to a circle around the shoulder-wrist line.
    axis = normalized(wrist[idx] - shoulder[idx])
    pole = local[idx] - axis * np.sum(local[idx] * axis, axis=1, keepdims=True)
    correction = (local[idx-1] + local[idx+1] - 2 * local[idx]) * .25
    correction -= axis * np.sum(correction * axis, axis=1, keepdims=True)
    limit = .45 * np.linalg.norm(pole, axis=1, keepdims=True)
    correction *= np.minimum(1., limit / np.maximum(np.linalg.norm(correction, axis=1, keepdims=True), 1e-9))
    result = elbow.copy()
    result[idx] += normalized(pole + correction) * np.linalg.norm(pole, axis=1, keepdims=True) - pole
    return result


def ease_arm_travel(sol, side, ball, radius, pinned, segment, fps, height):
    """Spread a sudden reach or recovery over adjacent unoccupied frames."""
    sh = sol["upperarm_" + side][1]
    _, el, wr = sol["lowerarm_" + side]
    rotation = sol["hand_" + side][0]
    same = np.diff(segment) == 0
    # Work in the shoulder frame so running speed cannot drag the hands.
    local = wr - sh
    velocity = np.diff(local, axis=0) * fps
    axis = normalized(wr - el)
    speed = np.linalg.norm(np.diff(wr, axis=0), axis=1) * fps
    fast = same & ((speed > 9.0) | (np.linalg.norm(velocity, axis=1) > 3.5 * height) |
                   ((axis[1:] * axis[:-1]).sum(1) < np.cos(min(np.pi, 1.65 * HAND_TURN_RATE / fps))))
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
    upper = normalized(el - sh)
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
        away = normalized(sh - sol[opposite][1]) if opposite in sol else normalized(target)
        back = np.cross(away, [0., 0., 1.]) * (1. if side == "r" else -1.)
        target += away * np.maximum(0., 0.46 * span - distance)[:, None] * fold[:, None]
    new_el, new_wr = el.copy(), wr.copy()
    new_el[active], new_wr[active] = grip_ik(sh[active], el[active], wr[active], (sh + target)[active])
    if fold.any():
        line = normalized(new_wr - sh)
        center = sh + line * ((new_el - sh) * line).sum(1, keepdims=True)
        pole = back + 0.5 * away - [0., 0., 1.]
        pole -= line * (line * pole).sum(1, keepdims=True)
        direction = (1 - fold[:, None]) * normalized(new_el - center) + fold[:, None] * normalized(pole)
        use = (fold > 0) & (np.linalg.norm(direction, axis=1) > 1e-7)
        new_el[use] = (center + normalized(direction) * np.linalg.norm(new_el - center, axis=1, keepdims=True))[use]
    swing = swing_between(wr - el, new_wr - new_el)
    place_arm(sol, side, new_el, new_wr, swing @ rotation)


def carry_reach_roll(rotation, child, rest_delta, direction, reach, segment, fps):
    """Carry the hand's roll up the extended arm without moving any joint."""
    neutral = child[reach] @ rest_delta
    out = rotation.copy()
    out[reach] = swing_between(neutral[:, :, 1], direction[reach]) @ neutral
    # Ease the transition against the world frame, only near this reach.
    nearby = np.zeros(len(rotation), bool)
    nearby[reach] = True
    same = segment[1:] == segment[:-1]
    for _ in range(round(0.12 * fps)):
        nearby[1:] |= same & nearby[:-1]
        nearby[:-1] |= same & nearby[1:]
    return share_roll(np.broadcast_to(np.eye(3), out.shape), out, normalized(direction),
                       same & nearby[:-1] & nearby[1:], wrist_turn_limit(fps))


def redirect_free_hand(R, F, shoulder, elbow, wrist, forward, axes, sign, fixed, segment, fps, move):
    """Carry the palm with the redirected forearm, including the entry and exit of the correction."""
    idx = np.flatnonzero(np.any(move, axis=1))
    if not len(idx):
        return elbow, wrist
    el, wr = elbow.copy(), wrist.copy()
    el[idx], wr[idx] = grip_ik(shoulder[idx], elbow[idx], wrist[idx], wrist[idx] + move[idx])
    swing = swing_between(wrist[idx] - elbow[idx], wr[idx] - el[idx])
    R[idx] = grip_limits(swing @ R[idx], shoulder[idx], el[idx], wr[idx], forward, axes, sign)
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
    limit = wrist_turn_limit(fps)
    _ease_hand_rotation(rotation, shoulder[idx], el[idx], wr[idx], forward, axes, sign, fixed[idx], valid, limit)
    R[idx] = rotation
    F[idx] = share_roll(rotation, F[idx], normalized(wr[idx] - el[idx]), continuous, limit)
    return el, wr


def _ease_elbow_swing(R, F, shoulder, elbow, wrist, forward, axes, sign, pinned, valid, fps):
    """Move a flipping elbow on its swivel circle. Both bone lengths and the wrist are fixed."""
    axis = normalized(wrist - elbow)
    # Only change a pole near a rapid swing. Pure roll and
    # ordinary arm swings do not need an elbow correction.
    flips = valid & (np.sum(axis[1:] * axis[:-1], axis=1) < np.cos(min(np.pi, 1.95 * HAND_TURN_RATE / fps)))
    if not flips.any():
        return elbow
    active = flips.copy()
    for _ in range(round(0.1 * fps)):
        active |= valid & (np.r_[False, active[:-1]] | np.r_[active[1:], False])
    line = normalized(wrist - shoulder)
    center = shoulder + line * ((elbow - shoulder) * line).sum(1, keepdims=True)
    radius = np.linalg.norm(elbow - center, axis=1, keepdims=True)
    for _ in range(8):
        i = np.flatnonzero(active & ((axis[1:] * axis[:-1]).sum(1) < np.cos(1.65 * HAND_TURN_RATE / fps)))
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
        new_el[moving] = (center + radius * normalized(pole))[moving]
        swing = swing_between(wrist[moving] - elbow[moving], wrist[moving] - new_el[moving])
        F[moving] = swing @ F[moving]
        elbow = new_el
        axis = normalized(wrist - elbow)
        R[moving] = grip_limits(swing @ R[moving], shoulder[moving], elbow[moving], wrist[moving], forward, axes, sign)
    return elbow


def excess_turns(rotation, valid, limit):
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
    i, _ = excess_turns(R, valid, limit)
    if not len(i):
        return
    # Do not take a shortcut across the forbidden arc between opposite
    # pronation and supination limits. Ease the signed twist through neutral.
    twist, flex, axis = forearm_twist(R, axes[1], shoulder, elbow, wrist, sign)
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
    R[idx] = axis_rotation(axis[idx], sign * (target[idx] - twist[idx])) @ R[idx]
    # Near a pinned grip only the free side can absorb a turn. Allow
    # extra passes for that correction to travel back along the approach.
    for _ in range(40):
        i, extra = excess_turns(R, valid, limit)
        if not len(i) or np.max(np.linalg.norm(extra, axis=1)) < np.radians(0.1):
            break
        j = i + 1
        adjust = np.zeros((len(R), 3))
        adjust[i] += extra * np.where(pinned[j], 1., 0.5)[:, None]
        adjust[j] -= extra * np.where(pinned[i], 1., 0.5)[:, None]
        moving = np.flatnonzero(~pinned & np.any(adjust, axis=1))
        candidate = Rotation.from_rotvec(adjust[moving]).as_matrix() @ R[moving]
        R[moving] = limit_wrist(candidate, forward, axis[moving], *axes)
        idx = moving[bent[moving]]
        tw, _, _ = forearm_twist(R[idx], axes[1], shoulder[idx], elbow[idx], wrist[idx], sign)
        correction = np.clip(tw, -TWIST[0], TWIST[1]) - tw
        R[idx] = axis_rotation(axis[idx], sign * correction) @ R[idx]


def ease_wrist_turns(R, F, shoulder, elbow, wrist, forward, axes, sign, pinned, segment, fps):
    """Keep the hand steady in world and forearm space after fitting the fingers."""
    limit = wrist_turn_limit(fps)
    continuous = segment[:-1] == segment[1:]
    locked = continuous & pinned[:-1] & pinned[1:]
    valid = continuous & ~locked
    R, F = R.copy(), F.copy()
    elbow = _ease_elbow_swing(R, F, shoulder, elbow, wrist, forward, axes, sign, pinned, valid, fps)
    _ease_hand_rotation(R, shoulder, elbow, wrist, forward, axes, sign, pinned, valid, limit)

    # When a palm is locked to the ball on successive frames, abrupt
    # flexion cannot be relieved by rotating the hand. Swivel the elbow a
    # little in the direction that reduces the bend change in hand space.
    axis = normalized(wrist - elbow)
    local = np.einsum("tji,tj->ti", R, axis)
    i = np.flatnonzero(locked & (np.sum(local[:-1] * local[1:], axis=1) < np.cos(2 * HAND_TURN_RATE / fps)))
    if len(i):
        line = normalized(wrist - shoulder)
        tangent = np.einsum("tji,tj->ti", R, np.cross(line, axis))
        turn = np.zeros(len(R))
        turn[i] += np.sum(tangent[i] * local[i + 1], axis=1)
        turn[i + 1] += np.sum(tangent[i + 1] * local[i], axis=1)
        idx = np.flatnonzero(turn)
        swing = axis_rotation(line[idx], np.clip(0.3 * turn[idx], -0.15, 0.15))
        candidate = shoulder[idx] + np.einsum("tij,tj->ti", swing, elbow[idx] - shoulder[idx])
        feasible = grip_limits(R[idx], shoulder[idx], candidate, wrist[idx], forward, axes, sign)
        keep = np.sum((feasible - R[idx]) ** 2, axis=(1, 2)) < 1e-8
        elbow = elbow.copy()
        elbow[idx[keep]] = candidate[keep]
        F[idx[keep]] = swing[keep] @ F[idx[keep]]
        axis = normalized(wrist - elbow)

    return R, share_roll(R, F, axis, continuous, limit), elbow


def share_roll(R, F, axis, continuous, limit):
    """Absorb sudden axial roll in the forearm without moving its endpoints or the grip."""
    # Two world and two relative edges can act on one sample at once.
    # Keep their combined gain below one to avoid alternating roll flips.
    gain = 0.23
    for _ in range(32):
        # Correct world roll as well. Matching the wrist alone can add
        # its own rotation and the opposite relative turn in a single step.
        j, world = excess_turns(F, continuous, 1.20 * limit)
        relative = F.transpose(0, 2, 1) @ R
        i, extra = excess_turns(relative, continuous, limit)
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
        F[moving] = axis_rotation(axis[moving], roll[moving]) @ F[moving]
    return F
