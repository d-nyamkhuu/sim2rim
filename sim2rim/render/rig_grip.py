"""Fit the palm to the ball and choose a continuous grip across contact frames."""
from __future__ import annotations

import math

import numpy as np
from scipy.spatial.transform import Rotation

from sim2rim.core.geom import normalized
from sim2rim.render.rig_fingers import FINGERS, hand_transforms, skin_hand
from sim2rim.render.rig_kinematics import (
    HAND_TURN_RATE,
    TWIST,
    axis_rotation,
    forearm_twist,
    bone_frame,
    grip_ik,
    grip_limits,
    limit_wrist,
    place_arm,
    swing_between,
    wrist_turn_limit,
)


def fit_to_ball(rotation, wrist, ball, radius, hand_mesh, transforms, active):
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
        axis = normalized(np.cross(center, skin.mean(axis=1)))

        def clearance(angle):
            gap = skin - (axis_rotation(axis, -angle) @ center[:, :, None])[:, :, 0][:, None]
            return np.einsum("tvi,tvi->tv", gap, gap).min(axis=1)

        limit, low = (radii[fr] + 0.001) ** 2, np.zeros(len(fr))
        initial = clearance(low)
        high = np.where(initial < limit, np.radians(65), 0.0)
        for _ in range(9):
            mid = (low + high) * 0.5
            inside = clearance(mid) < limit
            low, high = np.where(inside, mid, low), np.where(inside, high, mid)
        result[fr] = axis_rotation(axis, high) @ rotation[fr]
    return result


def grip_tangent(R, toward, contact, sol, side, local_fwd, wrist_axes):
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
    candidates = axis_rotation(toward[samples], np.tile(angles, len(idx))) @ R[samples]
    shoulder = sol["upperarm_" + side][1][samples]
    elbow, wrist = (p[samples] for p in sol["lowerarm_" + side][1:])
    limited = limit_wrist(candidates, local_fwd, normalized(wrist - elbow), *wrist_axes)
    twist, flex, _ = forearm_twist(limited, wrist_axes[1], shoulder, elbow, wrist, 1. if side == "r" else -1.)
    excess = np.maximum(0., np.maximum(twist - TWIST[1], -TWIST[0] - twist))
    excess *= np.clip((np.degrees(flex) - 15.) / 10., 0, 1)
    bend = 0.5 * np.sum((limited - candidates) ** 2, axis=(1, 2))
    # Blend neighbouring solutions so small changes in the target cannot
    # cause a whole angular step. Prefer the keyed direction when feasible.
    cost = (excess ** 2 + bend).reshape(len(idx), -1) + 0.035 * angles ** 2
    weights = np.exp((cost.min(axis=1, keepdims=True) - cost) / 0.015)
    turn = np.arctan2(weights @ np.sin(angles), weights @ np.cos(angles))
    out = R.copy()
    out[idx] = axis_rotation(toward[idx], turn * contact[idx]) @ R[idx]
    return out


def _grip_candidates(R, toward, forward, palm, radius, distance):
    """Roll a tangent grip around the ball ray, keeping the keyed pose as an option."""
    along = R @ forward
    tangent = along - toward * (toward * along).sum(1, keepdims=True)
    # For a hand pointing straight at the ball, bend away from the palm.
    tangent = normalized(np.where(np.linalg.norm(tangent, axis=1, keepdims=True) < 1e-7, -(R @ palm), tangent))
    sine = np.clip((radius + 0.021) / np.maximum(distance, 1e-6), 0, 1)
    # Include a fingertip grip for a ball near the end of the reach.
    options = [R[:, None]]
    for inclination, step in ((sine, 15), (0.65 * sine, 30)):
        aim = toward * np.sqrt(1 - inclination ** 2)[:, None] + tangent * inclination[:, None]
        grip = bone_frame(aim, toward) @ bone_frame(forward, palm).T
        angles = np.radians(np.arange(-180, 180, step))
        samples = np.repeat(np.arange(len(R)), len(angles))
        cand = axis_rotation(toward[samples], np.tile(angles, len(R))) @ grip[samples]
        options.append(cand.reshape(len(R), -1, 3, 3))
    return np.concatenate(options, axis=1)


def _grip_path(choices, forearm, offset, cost, segment, fps):
    """Minimise total pose error and angular and linear changes within each grip."""
    back = np.zeros(cost.shape, dtype=int)
    flat = choices.reshape(*cost.shape, 9)
    # Consecutive contacts are pinned in _ease_wrist_turns. Budget the
    # turn here, while we can still choose a different seated grip.
    limit = 1 - np.cos(wrist_turn_limit(fps))
    # The forearm axis in hand space measures wrist bend independently
    # of the roll that can still be shared with the lower arm.
    local = np.einsum("tkji,tkj->tki", choices, forearm)
    bend_limit = 1 - np.cos(min(np.pi, 2 * HAND_TURN_RATE / fps))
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


def _fit_grip(R, sh, el, wr, ball, radius, skin, forward, axes, sign, contact, segment, fps, outward=None):
    """Alternate anatomical limits and skin contact, then choose one grip path per hold."""
    palm = axes[0]
    initial = _grip_candidates(R, normalized(ball - wr), forward, palm, radius, np.linalg.norm(ball - wr, axis=1))
    shoulder = np.broadcast_to(sh[:, None], initial.shape[:3])
    elbow, wrist = np.broadcast_to(el[:, None], shoulder.shape), np.broadcast_to(wr[:, None], shoulder.shape)
    skin2 = np.sum(skin ** 2, axis=-1)
    paired = np.flatnonzero(np.any(outward, axis=1)) if outward is not None else []
    for iteration in range(15):
        choices = grip_limits(initial.reshape(-1, 3, 3), shoulder.reshape(-1, 3), elbow.reshape(-1, 3),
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
        move = normalized(diff) * (0.001 - gap).clip(min=-0.008 if iteration < 9 else 0.)[..., None]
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
            normal = normalized(ray)
            sideways = palm - normal * (normal @ palm)[..., None]
            move -= np.clip(0.82 - normal @ palm, 0, 0.6)[..., None] * sideways * 0.075
        offset = wrist - wr[:, None] + np.einsum("tkij,tkj->tki", choices, move)
        # Allow a shared grip to spread by up to one hand length.
        # Reserve the last 5 mm for fingertip clearance at full reach.
        budget = 0.175 if iteration < 10 else 0.180
        offset *= np.minimum(1., budget / np.maximum(np.linalg.norm(offset, axis=2, keepdims=True), 1e-9))
        elbow, wrist = grip_ik(shoulder, el[:, None], wr[:, None], wr[:, None] + offset)
    facing = normalized(center - forward * 0.07) @ palm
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
    path = _grip_path(choices, normalized(wrist - elbow), displacement, cost, segment, fps)
    # A tangential correction or a late wrist clamp can lift the
    # fingertips back off the ball. Close only the residual space on the
    # selected path. The distance field is 1-Lipschitz under translation.
    rot, bend, seat = choices[path], elbow[path], wrist[path]
    planned = rot.copy()
    # The wrist limiter can change the orientation sharply near full
    # extension. Keep each correction within one eighth of a frame's turn
    # budget, even when consecutive fingers need opposite corrections.
    tolerance = 1 + 2 * np.cos(wrist_turn_limit(fps) / 8)
    for _ in range(3):
        ray = np.einsum("tji,tj->ti", rot, ball - seat)
        closest = skin[np.arange(len(rot)), (skin2 - 2 * np.einsum("tvi,ti->tv", skin, ray)).argmin(1)]
        toward = ray - closest
        space = np.linalg.norm(toward, axis=1) - radius
        i = np.flatnonzero((space > 0.003) & (contact > 0.80))
        if not len(i):
            break
        step = np.einsum("tij,tj->ti", rot[i], normalized(toward[i])) * (space[i] - 0.0015)[:, None]
        for scale in (1., 0.5, 0.25, None):
            if scale is None:
                # A nearly extended elbow can cross its twist limit even
                # on a millimetre correction. Swing the arm as one unit
                # about the shoulder to preserve elbow and wrist angles.
                lever = seat[i] - sh[i] + np.einsum("tij,tj->ti", rot[i], closest[i])
                swing = swing_between(lever, lever + step)
                candidate = sh[i] + np.einsum("tij,tj->ti", swing, bend[i] - sh[i])
                point = sh[i] + np.einsum("tij,tj->ti", swing, seat[i] - sh[i])
                limited = swing @ rot[i]
            else:
                candidate, point = grip_ik(sh[i], bend[i], seat[i], seat[i] + scale * step)
                limited = grip_limits(rot[i], sh[i], candidate, point, forward, axes, sign)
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


def seat_grip(sol, side, rest, bones, curves, mesh, ball, radius, contact, segment, fps, forward, axes, pinned, outward=None):
    """Reconcile the smoothed hand mesh with the ball after wrist limits."""
    upper, lower, name = (n + side for n in ("upperarm_", "lowerarm_", "hand_"))
    _, sh, el = sol[upper]
    wr = sol[lower][2]
    R = sol[name][0]
    sign = 1. if side == "r" else -1.
    idx = np.flatnonzero((contact > 0) & ~pinned & (np.linalg.norm(ball - wr, axis=1) > 1e-6))
    if not len(idx):
        return
    local = hand_transforms(np.broadcast_to(np.eye(3), R.shape), rest, side, bones, curves, idx)
    skin = skin_hand(mesh, local)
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
        ray = normalized(ball[near] - wr[near] - rot[near] @ forward * 0.07)
        normal = rot[near] @ axes[0]
        angle = np.arccos(np.clip((normal * ray).sum(1), -1., 1.))
        turn = axis_rotation(normalized(np.cross(normal, ray)), np.clip(angle - np.radians(46), 0., np.radians(28)))
        rot[near] = grip_limits(turn @ rot[near], sh[near], el[near], wr[near], forward, axes, sign)
    # Start turning into a grip before contact and unwind after release.
    # Carry only the excess over the per-frame travel budget.
    bridge = np.zeros(len(R), bool)
    limit = wrist_turn_limit(fps)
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
                    new_el[t], new_wr[t] = grip_ik(sh[t], el[t], wr[t], target)
                if angle > limit:
                    turn = delta * (1 - limit / angle)
                    rot[t] = Rotation.from_rotvec(turn).as_matrix() @ rot[t]
    if bridge.any():
        rot[bridge] = grip_limits(rot[bridge], sh[bridge], new_el[bridge], new_wr[bridge], forward, axes, sign)
    if len(near):
        # Keep some of the seated orientation through the release. When
        # the wrist is already at its bend limit, let the arm follow it.
        normal = rot[near] @ axes[0]
        ray = normalized(ball[near] - new_wr[near] - rot[near] @ forward * 0.07)
        facing = (normal * ray).sum(1)
        shift = np.clip(0.60 - facing, 0., 0.32)[:, None] * (normal - facing[:, None] * ray)
        target = new_wr[near] - 0.18 * shift
        new_el[near], new_wr[near] = grip_ik(sh[near], el[near], wr[near], target)
        rot[near] = grip_limits(rot[near], sh[near], new_el[near], new_wr[near], forward, axes, sign)
    place_arm(sol, side, new_el, new_wr, rot)


def center_loose_grip(hands, held, valid, ball, radius, rest, bones, curves, *, refine=False):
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
        tf = hand_transforms(rotation, rest, side, bones, curves, idx)
        distances = []
        for digit in FINGERS:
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
            wrist[idx] += move[:, None] * normalized(target)
            changed = True
    return changed
