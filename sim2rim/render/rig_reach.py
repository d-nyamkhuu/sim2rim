"""Adjust palm orientation, elbow bend and paired reaches around a catch or release."""
from __future__ import annotations

import math

import numpy as np
from scipy.spatial.transform import Rotation

from sim2rim.core.geom import normalized
from sim2rim.render.rig_fingers import FINGERS
from sim2rim.render.rig_kinematics import TWIST, axis_rotation, bone_frame, grip_ik, grip_limits, place_arm, swing_between, thumb_roll


def prepare_palm(rotation, shoulder, elbow, wrist, axes, side, ball, radius, free):
    """Turn towards an approaching ball where the wrist has room to do so."""
    forward, (palm, across), _ = axes
    direction = ball - wrist - (rotation @ forward) * 0.07
    toward = normalized(direction)
    normal = rotation @ palm
    angle = np.arccos(np.clip(np.sum(normal * toward, axis=1), -1., 1.))
    # A ball passing behind the arm shouldn't pull the hand through a
    # half-turn. Fade the correction with distance and available leverage.
    weight = np.clip((radius + 0.12 - np.linalg.norm(direction, axis=1)) / 0.07, 0., 1.)
    weight *= np.clip((np.radians(115) - angle) / np.radians(30), 0., 1.)
    turn = weight * np.clip(angle - np.radians(48), 0., np.radians(26))
    i = np.flatnonzero(free & (turn > 0.))
    if len(i):
        swing = axis_rotation(normalized(np.cross(normal[i], toward[i])), turn[i])
        target = grip_limits(swing @ rotation[i], shoulder[i], elbow[i], wrist[i], forward,
                              (palm, across), 1. if side == "r" else -1.)
        better = np.sum((target @ palm - normal[i]) * toward[i], axis=1) > 0.
        rotation[i[better]] = target[better]


def _open_palm(bones, curves, side, palm, weight):
    """Reduce the baked curl so two open hands can meet at the pads."""
    for digit in FINGERS:
        base, tip = digit + "01_" + side, digit + "03_" + side
        if base not in bones or tip not in bones:
            continue
        bone = bones[base]
        ray = normalized(np.asarray(bones[tip].tail_local) - np.asarray(bone.head_local))
        # Leave the distal joints relaxed. The thumb starts farther out
        # of plane and otherwise stops both palms well before contact.
        target = normalized(ray - palm * max(0., ray @ palm - (0.105 if digit == "thumb_" else 0.21)))
        basis = np.asarray(bone.matrix_local)[:3, :3]
        delta = Rotation.from_matrix(basis.T @ swing_between(ray, target) @ basis).as_rotvec()
        key = f'pose.bones["{base}"].rotation_quaternion'
        q = np.stack([curves.get((key, i), np.full(len(weight), float(i == 0))) for i in range(4)], 1)
        posed = Rotation.from_rotvec(weight[:, None] * delta) * Rotation.from_quat(q, scalar_first=True)
        result = posed.as_quat(scalar_first=True)
        result[weight == 0] = q[weight == 0]
        for i, values in enumerate(result.T):
            curves[key, i] = values


def paired_reach(sol, rest, bones, curves, axes, ball, radius, held, blocks, same, fps, height):
    """Give hands meeting in front of the chest a shared bend and palm frame."""
    ls, le = sol["upperarm_l"][1:]
    rs, re = sol["upperarm_r"][1:]
    lw, rw = sol["hand_l"][1], sol["hand_r"][1]
    center = (ls + rs) * 0.5
    mid = (lw + rw) * 0.5
    lateral = normalized(ls - rs)
    ahead = normalized(np.cross(lateral, [0., 0., 1.]))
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
    direction = normalized(ahead + lift[:, None] * up)
    take = gather > meet
    grip = take & together
    for side, sign in (("l", 1.), ("r", -1.)):
        forward, (palm, _), _ = axes[side]
        out = sign * lateral
        sh, el = sol["upperarm_" + side][1:]
        R, wr, _ = sol["hand_" + side]
        # Finger rays stay parallel on approach. During a grip the palm
        # wraps around the flank of the ball with the thumb uppermost.
        finger = normalized(ahead + (0.78 - 0.36 * brace[:, None]) * up)
        normal = -out.copy()
        if meet.any():
            _open_palm(bones, curves, side, rest["hand_" + side][0] @ palm, meet)
        target = mid + out * np.maximum(width - 0.007 * height, 0.012 * height)[:, None]
        target += brace[:, None] * (out * 0.052 * height + ahead * 0.049 * height)
        across = np.clip(-dot(ball-center, out) / height * 4., 0., .8)
        finger[take] = normalized(direction[take] + (.03 - across[take, None]) * out[take])
        normal[take] = normalized(-out[take] + (.03 - across[take, None]) * direction[take])
        target[take] = wr[take]
        target[grip] = ball[grip] - (radius + 0.03) * normal[grip] - 0.045 * height * finger[grip]
        goal = bone_frame(finger[idx], normal[idx]) @ bone_frame(forward, palm).T
        delta = Rotation.from_matrix(goal @ R[idx].transpose(0, 2, 1)).as_rotvec()
        rot = R.copy()
        rot[idx] = Rotation.from_rotvec(delta * blend[idx, None]).as_matrix() @ R[idx]
        elbow, wrist = el.copy(), wr.copy()
        goal_wrist = wr[idx] + blend[idx, None] * (target[idx] - wr[idx])
        elbow[idx], wrist[idx] = grip_ik(sh[idx], el[idx], wr[idx], goal_wrist)
        # Swivel about shoulder-to-wrist so both bone lengths are preserved.
        line = normalized(wrist[idx] - sh[idx])
        pivot = sh[idx] + dot(elbow[idx] - sh[idx], line)[:, None] * line
        pole = -up[idx] - 0.55 * ahead[idx] + (0.55 + 1.7 * brace[idx, None]) * out[idx]
        pole -= dot(pole, line)[:, None] * line
        offset = elbow[idx] - pivot
        angle = np.arctan2(dot(np.cross(offset, pole), line), dot(offset, pole))
        swing = axis_rotation(line, angle * blend[idx])
        elbow[idx] = pivot + np.einsum("tij,tj->ti", swing, offset)
        place_arm(sol, side, elbow, wrist, rot)
        # Carry pronation into the forearm so the skin doesn't twist at
        # the wrist when the palms turn towards one another.
        fore = "lowerarm_" + side
        F = sol[fore][0]
        neutral = rot[idx] @ rest["hand_" + side][0].T @ rest[fore][0]
        axis = normalized(wrist[idx] - elbow[idx])
        goal = swing_between(neutral[:, :, 1], axis) @ neutral
        delta = Rotation.from_matrix(goal @ F[idx].transpose(0, 2, 1)).as_rotvec()
        F[idx] = Rotation.from_rotvec(delta * blend[idx, None]).as_matrix() @ F[idx]
    return (meet > 0.95) & ~take


def resting_palm(sol, side, rotation, forward, palm, free, valid, height):
    """Relax a dangling arm with fingers down and the palm facing the thigh."""
    out = normalized(sol["upperarm_" + side][1] - sol["upperarm_" + ("r" if side == "l" else "l")][1])
    up = normalized(sol["neck_01"][1] - sol["pelvis"][1])
    wrist = sol["hand_" + side][1]
    sh, el = sol["upperarm_" + side][1:]
    down = normalized(wrist - el)
    drop = np.sum((sh - wrist) * up, 1) / height
    weight = np.clip((drop - 0.19) / 0.065, 0., 1.) * free
    weight *= np.clip((-np.sum(down * up, 1) - 0.52) / 0.26, 0., 1.)
    if not weight.any():
        return
    for _ in range(2):
        weight[:-1] = np.where(valid, np.minimum(weight[:-1], weight[1:] + .32), weight[:-1])
        weight[1:] = np.where(valid, np.minimum(weight[1:], weight[:-1] + .32), weight[1:])
    direction = normalized(down * 0.58 - up * 0.42 + out * 0.11)
    goal = bone_frame(direction, -out) @ bone_frame(forward, palm).T
    i = np.flatnonzero(weight)
    delta = Rotation.from_matrix(goal[i] @ rotation[i].transpose(0, 2, 1)).as_rotvec()
    rotation[i] = Rotation.from_rotvec(delta * weight[i, None]).as_matrix() @ rotation[i]


def clear_arm_bend(sol, shoulder, elbow, wrist, head, height, valid, fps, side, fingers=None, thumb=None):
    """Choose a continuous elbow swivel on the two-bone IK circle.

    A reachable hand target may have two plausible bend directions, one
    of which runs through the chest. Score the whole arm at several angles
    and carry the cost of the transition between consecutive frames.
    """
    line = normalized(wrist - shoulder)
    pivot = shoulder + np.sum((elbow - shoulder) * line, 1, keepdims=True) * line
    offset = elbow - pivot
    pelvis = sol["pelvis"][1]
    up = normalized(sol["neck_01"][1] - pelvis)
    lat = normalized(sol["upperarm_l"][1] - sol["upperarm_r"][1])
    front = normalized(np.cross(lat, up))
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

    direction = normalized(wrist - elbow)
    fast = valid & (np.sum(direction[1:] * direction[:-1], axis=1) < .68)
    folded = fingers is not None and np.any(np.sum(direction * fingers, 1) < .55)
    sign = 1. if side == "r" else -1.
    if not folded and not fast.any() and not (obstruction(elbow[:, None]) > .001).any():
        if thumb is None:
            return elbow
        roll, bend, _ = thumb_roll(shoulder, elbow, wrist, thumb, sign)
        if not np.any((bend > np.radians(20)) & ((roll > TWIST[1]) | (roll < -TWIST[0]))):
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
        cosine = np.einsum("tki,ti->tk", normalized(wrist[:, None] - poles), fingers)
        cost += 3.2 * np.maximum(.62 - cosine, 0.)**2
    if thumb is not None:
        # Forearm roll depends on the elbow plane. Swivelling the elbow
        # about the shoulder-wrist line can recover a natural thumb angle
        # without moving the hand or any of its contacts.
        roll, bend, _ = thumb_roll(shoulder[:, None], poles, wrist[:, None], thumb[:, None], sign)
        excess = roll - np.clip(roll, -TWIST[0], TWIST[1])
        cost += np.clip((np.degrees(bend) - 15.) / 10., 0., 1.) * 2. * excess**2
    relative = poles - shoulder[:, None]
    edges = np.empty_like(cost, dtype=int)
    for i in np.flatnonzero(valid):
        travel = np.linalg.norm(relative[i, :, None] - relative[i+1, None], axis=-1)
        current = normalized(wrist[i] - poles[i])
        following = normalized(wrist[i+1] - poles[i+1])
        rapid = np.maximum(current @ -following.T + .72, 0.)
        effort = 45. * rapid**2 + 1.8 * travel**2 + 20. * np.maximum(travel - 5.8 / fps, 0.)**2
        path = cost[i, :, None] + effort
        edges[i+1] = path.argmin(0)
        cost[i+1] += path.min(0)
    choice = cost.argmin(1)
    for i in np.flatnonzero(valid)[::-1]:
        choice[i] = edges[i+1, choice[i+1]]
    return poles[np.arange(len(poles)), choice]


def open_folded_grip(sol, side, ball, radius, segment, fps, held, forward):
    """Roll a tightly folded grip around the ball, preserving palm and fingertip contact."""
    R, wr, _ = sol["hand_" + side]
    _, sh, el = sol["upperarm_" + side]
    ray = wr - ball
    flex = np.degrees(np.arccos(np.clip(np.sum(normalized(el - sh) * normalized(wr - el), axis=1), -1., 1.)))
    near = held & (np.linalg.norm(ray, axis=1) < radius + .155)
    if not np.any(near & (flex > 150.)):
        return
    up = normalized(sol["neck_01"][1] - sol["pelvis"][1])
    lat = normalized(sol["upperarm_l"][1] - sol["upperarm_r"][1])
    sign = 1 if side == "l" else -1
    out = sign * lat
    front = normalized(np.cross(lat, up))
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
    axis = normalized(np.cross(ray[idx], out[idx] + .7 * front[idx]))
    swing = axis_rotation(axis, angle[idx])
    orbit = np.einsum("tij,tj->ti", swing, ray[idx])
    target = ball[idx] + orbit
    # Turn inward-pointing fingers toward the front around the new ball
    # ray. A rigid rotation about that ray cannot disturb the grip.
    radial = normalized(orbit)
    finger = (swing @ R[idx]) @ forward
    inward = sign * np.sum(np.cross(finger, front[idx]) * radial, axis=1)
    roll = np.clip(inward, 0., 1.55 * angle[idx])
    swing = axis_rotation(radial, sign * roll) @ swing
    elbow, wrist = grip_ik(sh[idx], el[idx], wr[idx], target)
    # Never exchange one fold for a deeper one or break fingertip contact
    # when the new target lies outside the arm's reachable shell.
    valid = ((np.linalg.norm(wrist - sh[idx], axis=1) > np.linalg.norm(wr[idx] - sh[idx], axis=1)) &
             (np.linalg.norm(wrist - target, axis=1) < 1e-6))
    # Swivel the elbow toward the finger direction on its two-bone circle.
    # A vanishing projection or an opposite pole has no stable swivel.
    line = normalized(wrist - sh[idx])
    pivot = sh[idx] + line * np.sum((elbow - sh[idx]) * line, axis=1, keepdims=True)
    offset = elbow - pivot
    weight = np.minimum(angle[idx, None] / .24, 1.)
    pole = np.einsum("tij,tj->ti", swing, -(R[idx] @ forward))
    pole = normalized(pole - line * np.sum(line * pole, axis=1, keepdims=True))
    unit = normalized(offset)
    weight *= np.clip((np.sum(unit * pole, axis=1, keepdims=True) - .5) * 3., 0., 1.)
    pole = unit * (1 - weight) + weight * pole
    # Avoid hiking a folded elbow above the shoulder on a low grip.
    rise = np.sum(pole * up[idx], axis=1)
    vertical = up[idx] - line * np.sum(up[idx] * line, axis=1, keepdims=True)
    pole -= vertical * np.clip(rise - .06, 0., angle[idx])[:, None]
    elbow = pivot + normalized(pole) * np.linalg.norm(offset, axis=1, keepdims=True)
    new_el, new_wr, rot = el.copy(), wr.copy(), R.copy()
    moving = idx[valid]
    new_el[moving], new_wr[moving], rot[moving] = elbow[valid], wrist[valid], swing[valid] @ R[moving]
    place_arm(sol, side, new_el, new_wr, rot)


def protect_raised_elbow(sol, side, skull, height, grip, segment, fps):
    """Make room between the elbow and temple during a high, nearly straight reach."""
    _, sh, el = sol["upperarm_" + side]
    rotation, wr, _ = sol["hand_" + side]
    line = normalized(wr - sh)
    away = el - skull
    d = np.linalg.norm(away, axis=1)
    near = grip & (d < .08 * height)
    if not near.any():
        return
    # The grip is fixed. Move perpendicular to the shoulder-wrist line,
    # keeping the change of length second order on a straight arm.
    normal = normalized(away - line * np.sum(line * away, axis=1, keepdims=True))
    amount = np.where(near, np.clip(.092 * height - d, 0., .024 * height), 0.)
    for direction in (-1, 1):
        for i in range(1, len(el)):
            a, b = (i - 1, i) if direction > 0 else (-i, -i - 1)
            if segment[a] == segment[b] and grip[b]:
                amount[b] = max(amount[b], amount[a] - .54 / fps)
    place_arm(sol, side, el + amount[:, None]*normal, wr, rotation)
