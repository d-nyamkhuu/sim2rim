"""Reconcile the two skinned hands with each other, the body and a held ball.

The final solve updates the arm bones and finger curves in place after
the initial grip has been seated for each hand."""
from __future__ import annotations

import math

import numpy as np
from scipy.spatial.transform import Rotation

from sim2rim.core.geom import normalized
from sim2rim.render.rig_fingers import closest_skin, hand_transforms, skin_hand
from sim2rim.render.rig_grip import center_loose_grip
from sim2rim.render.rig_kinematics import HAND_TURN_RATE, axis_rotation, grip_ik, grip_limits, limit_wrist, place_arm, swing_between
from sim2rim.render.rig_motion import blend_turns, ease_free_elbow, excess_turns, relax_free_wrist, share_roll
from sim2rim.render.rig_reach import clear_arm_bend, open_folded_grip, paired_reach, prepare_palm, resting_palm


def _separation_plane(left, right, axes):
    """Find a plane between the posed fingers, including when the arms cross."""
    # Use hand-local axes as well as the line of centres. A lateral push
    # alone can put the fingers through one another during a crossed gesture.
    centre = left.mean(1) - right.mean(1)
    normals = np.stack([normalized(centre), *axes], axis=2)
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


def _hand_body_planes(sol, wrist, skin, side, height):
    """Separate the entire hand from the fitted torso and both short legs.

    Use a fixed tangent plane for each nearby body segment so the hand
    stays on the same side while the grip and velocity constraints iterate.
    """
    up = normalized(sol["neck_01"][1] - sol["pelvis"][1])
    lateral = normalized(sol["upperarm_l"][1] - sol["upperarm_r"][1])
    front = normalized(np.cross(lateral, up))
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
        normal = normalized(delta[near])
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
                raised = np.clip(.9 + np.sum(normalized(axis[near]) * up[near], 1), 0., .6)
                through = np.clip(1. - np.linalg.norm(delta[near], axis=1) / (.1 * height), 0., 1.)
                sideward = np.sum(normal * out, 1)
                weight = raised * through * np.clip(1.4 - np.abs(sideward), 0., 1.)
                normal = normalized(normal + weight[:, None] * (3. * up[near] + 2. * out))
            radius = height * (.102 - .016 * along[near])
            if name == "thigh_" + side:
                radius += height * .026 * raised
        # The finite capsule caps also constrain a finger angled down
        # from above the leg or toward the top edge of the jersey.
        reach = np.einsum("tvi,ti->tv", skin[near], normal).min(1)
        bound = np.sum(normal * origin[near], 1) + radius - reach
        planes.append((near, normal, bound))
    return planes


def _separate_contacts(sol, hands, reach, opposed, held, blocks, head, ball, radius, valid, fps, height):
    _, left, ls, lm, lf, lp = hands["l"]
    _, right, rs, rm, rf, rp = hands["r"]
    # Choose separating planes once, then keep them stable while the two
    # hands slide around the ball. Each plane bounds both complete meshes.
    near = np.flatnonzero(np.linalg.norm(left - right, axis=1) < 0.28 * height)
    normal, gap = _separation_plane(ls[near] + left[near, None], rs[near] + right[near, None],
                                    [normalized(left[near] - right[near]), lf[near], rf[near], lp[near], rp[near],
                                     normalized(np.cross(lf[near], lp[near])), normalized(np.cross(rf[near], rp[near]))])
    # When the two palm normals oppose each other on the chest midline,
    # keep each hand on its own side even if the wrists briefly cross.
    lateral = normalized(reach["l"][0] - reach["r"][0])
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
                escape = normalized(rel + .10 * height * outward)
                wrist[face] += escape * np.maximum(0., .112 * height - gap)[:, None]
                ray, dist = closest_skin(skin[face], wrist[face] - head[face])
                # A hand trapped between face and ball needs a way out
                # along the surface. Opposed normals alone can oscillate.
                slide = outward - ray * np.sum(outward * ray, axis=1, keepdims=True)
                ray += slide * held[side][face, None]
                wrist[face] += ray * np.maximum(0., 0.076 * height - dist)[:, None]
            if len(close):
                offset = wrist[close] - ball[close]
                ray, dist = closest_skin(skin[close], offset)
                facing = np.sum(palm[close] * normalized(-offset - 0.07 * forward[close]), axis=1)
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
                    ray, dist = closest_skin(skin[inside], wrist[inside]-ball[inside])
                    depth = radius + np.where(blocks[side][inside], 0., .0015) - dist
                    wrist[inside] += ray * np.maximum(0., depth)[:, None]
                    inside = inside[depth > .0001]
            shoulder, span, minimum_reach = reach[side]
            offset = wrist - shoulder
            d = np.linalg.norm(offset, axis=1)
            wrist += normalized(offset) * (np.clip(d, minimum_reach, span * .9995) - d)[:, None]
        overlap = minimum - np.sum((left[near] - right[near]) * normal, axis=1)
        move = normal * np.maximum(0., overlap)[:, None]
        left[near] += share[:, None] * move
        right[near] -= (1 - share[:, None]) * move
        if max(np.max(np.abs(a - b)) for a, b in zip(previous, (left, right))) < 0.00005:
            break


def _ease_wrist_bend(rotation, forearm, mobility, valid):
    """Return the hand-space turns that spread a sudden wrist bend, or None if there isn't one.

    Relative wrist flexion is the change of forearm axis in hand coordinates.
    Leave travel for axial roll as the elbow comes round a gather. A forearm
    swivel alone cannot absorb a large bend."""
    local = np.einsum("tji,tj->ti", rotation, forearm)
    i = np.flatnonzero(valid & (np.sum(local[1:] * local[:-1], 1) < np.cos(np.radians(44.))))
    if not len(i):
        return None
    change = Rotation.from_matrix(swing_between(local[i], local[i+1])).as_rotvec()
    scale = 1 - np.radians(38) / np.linalg.norm(change, axis=1)
    change *= (scale / (mobility[i]+mobility[i+1]))[:, None]
    delta = np.zeros_like(forearm)
    delta[i] -= change
    delta[i+1] += change
    return Rotation.from_rotvec(delta * mobility[:, None]).as_matrix()


def _orbit_grip(wrist, ball, forward, palm, held):
    """Slide a grip around the ball until its palm faces the centre again.

    The hand keeps its orientation, so this works where the wrist or the
    forearm has no rotation left to give. Aim well inside the trigger, as
    clearing the body and the other hand takes back part of the slide."""
    lever = wrist + .07 * forward - ball
    normal = -normalized(lever)
    angle = np.arccos(np.clip(np.sum(normal * palm, axis=1), -1., 1.))
    bad = np.flatnonzero(held & (angle > np.radians(45.)))
    if not len(bad):
        return False
    swing = axis_rotation(normalized(np.cross(normal[bad], palm[bad])), angle[bad] - np.radians(30.))
    wrist[bad] += np.einsum("tij,tj->ti", swing, lever[bad]) - lever[bad]
    return True


def finish_arms(sol, rest, bones, curves, mesh, hand_axes, ball, radius, held, blocks, head, segment, fps, height, loading):
    """Reconcile final finger surfaces and arm motion, including either side of a grip."""
    valid = segment[:-1] == segment[1:]
    opposed = paired_reach(sol, rest, bones, curves, hand_axes, ball, radius, held, blocks, valid, fps, height)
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
            along = normalized(np.cross(normal, [0., 0., 1.]))
            angle = np.clip(.65-np.arcsin(np.clip(normal[:, 2], -1., 1.)), 0., .72)
            turn = axis_rotation(along, loading[side] * held[side] * angle)
            target = ball + np.einsum("tij,tj->ti", turn, wrist-ball)
            elbow, wrist = grip_ik(shoulder, elbow, wrist, target)
            rotation = turn @ rotation
            place_arm(sol, side, elbow, wrist, rotation)
        free = ~(held[side] | blocks[side])
        mobility = np.where(free, 1., 0.08)
        prepare_palm(rotation, shoulder, elbow, wrist, hand_axes[side], side, ball, radius, free)
        approaching = held[side].copy()
        for _ in range(max(2, round(.10 * fps))):
            approaching[:-1] |= valid & approaching[1:]
        approaching &= free & (np.linalg.norm(wrist - ball, axis=1) < radius + .39)
        resting_palm(sol, side, rotation, forward, palm, free & ~approaching, valid, height)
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
                        up = normalized(sol["neck_01"][1][t-j] - sol["pelvis"][1][t-j])
                        # Sweep over a raised thigh rather than crossing its
                        # centre while coming from outside the hip.
                        low = np.clip(.6 - (wrist[t-j] - sol["pelvis"][1][t-j]) @ up / (.15*height), 0., 1.)
                        goal[t-j] += up * min(.12*height, .65*gap) * low * math.sin(math.pi*phase)
            elbow, wrist = grip_ik(shoulder, elbow, wrist, goal)
            place_arm(sol, side, elbow, wrist, rotation)
        safe = clear_arm_bend(sol, shoulder, elbow, wrist, head, height, valid, fps, side)
        if safe is not elbow:
            place_arm(sol, side, safe, wrist, rotation)
            elbow = safe
        limited = grip_limits(rotation, shoulder, elbow, wrist, forward, hand_axes[side][1], 1 if side == "r" else -1)
        rotation[free & ~approaching] = limited[free & ~approaching]
        # A grip may need the wrist on the other side of a bent elbow.
        # Share that adjustment with the ball-facing rotation.
        limited = limit_wrist(rotation, forward, normalized(wrist - elbow), palm, hand_axes[side][1][1])
        turn = Rotation.from_matrix(limited @ rotation.transpose(0, 2, 1)).as_rotvec()
        turn[approaching] = 0.
        rotation = Rotation.from_rotvec(turn * .65).as_matrix() @ rotation
        if approaching.any():
            # Orient the palm before the ball returns to the fingertips,
            # leaving the previous hand path as the starting tangent.
            toward = normalized(ball - wrist - .07 * (rotation @ forward))
            normal = rotation @ palm
            angle = np.arccos(np.clip(np.sum(toward*normal, 1), -1., 1.))
            strength = np.clip((.54 - np.linalg.norm(ball-wrist, axis=1)) / .13, 0., 1.)
            delta = (angle - np.radians(43.)).clip(0., np.radians(44.)) * strength
            correction = axis_rotation(normalized(np.cross(normal, toward)), delta)
            rotation[approaching] = correction[approaching] @ rotation[approaching]
        blend_turns(rotation, valid, mobility, min(np.radians(39), 2 * HAND_TURN_RATE / fps))
        # Project the wrist onto both bounds of the arm's reachable shell.
        # At a chest-high catch the inner bound prevents the elbow folding
        # shut as the finger surfaces settle onto the sphere.
        upper = np.linalg.norm(shoulder - elbow, axis=1)
        lower = np.linalg.norm(wrist - elbow, axis=1)
        minimum = np.sqrt(upper**2 + lower**2 + 2 * upper * lower * np.cos(np.radians(149)))
        reach[side] = shoulder, upper + lower, minimum
        skin = skin_hand(mesh, hand_transforms(rotation, rest, side, bones, curves, np.arange(len(wrist))))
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
            toward = normalized(ball - wrist - .07 * forward)
            angle = np.arccos(np.clip(np.sum(toward * palm, 1), -1., 1.))
            bad = held[side] & (angle > np.radians(48.))
            shoulder, elbow = sol["upperarm_"+side][1:]
            wrist0 = sol["hand_"+side][1]
            el, wr = grip_ik(shoulder, elbow, wrist0, wrist)
            el = clear_arm_bend(sol, shoulder, el, wr, head, height, valid, fps, side, forward)
            eased = _ease_wrist_bend(rotation, normalized(wr-el), mobility, valid)
            if not bad.any() and eased is None:
                continue
            changed = True
            correction = axis_rotation(normalized(np.cross(palm[bad], toward[bad])), angle[bad] - np.radians(36.))
            old = rotation.copy()
            rotation[bad] = correction @ rotation[bad]
            if eased is not None:
                rotation[:] = rotation @ eased
            blend_turns(rotation, valid, mobility, min(np.radians(39), 2 * HAND_TURN_RATE / fps))
            delta = rotation @ old.transpose(0, 2, 1)
            skin[:] = skin @ delta.transpose(0, 2, 1)
            forward[:] = rotation @ hand_axes[side][0]
            palm[:] = rotation @ hand_axes[side][1][0]
        if not changed:
            break
    if center_loose_grip(hands, held, valid, ball, radius, rest, bones, curves):
        _separate_contacts(sol, hands, reach, opposed, held, blocks, head, ball, radius, valid, fps, height)
        if center_loose_grip(hands, held, valid, ball, radius, rest, bones, curves, refine=True):
            _separate_contacts(sol, hands, reach, opposed, held, blocks, head, ball, radius, valid, fps, height)
    # Skin clearance can change both the elbow plane and the wrist angle.
    # Refit from that pose, then seat the rotated finger surfaces again.
    for _ in range(3):
        changed = False
        for side, (rotation, target, skin, mobility, forward, palm) in hands.items():
            fwd, axes, _ = hand_axes[side]
            shoulder, elbow = sol["upperarm_" + side][1:]
            wrist = sol["hand_" + side][1]
            el, wr = grip_ik(shoulder, elbow, wrist, target)
            el = clear_arm_bend(sol, shoulder, el, wr, head, height, valid, fps, side,
                                 forward, rotation @ axes[1])
            limited = grip_limits(rotation, shoulder, el, wr, fwd, axes, 1 if side == "r" else -1)
            eased = _ease_wrist_bend(limited, normalized(wr-el), mobility, valid)
            if eased is not None:
                limited = limited @ eased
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
            blend_turns(limited, valid, slack, min(np.radians(39), 2 * HAND_TURN_RATE / fps))
            limited[blocks[side]] = rotation[blocks[side]]
            delta = limited @ rotation.transpose(0, 2, 1)
            skin[:] = skin @ delta.transpose(0, 2, 1)
            rotation[:] = limited
            forward[:] = rotation @ fwd
            palm[:] = rotation @ axes[0]
        for side, (_, target, _, _, forward, palm) in hands.items():
            changed |= _orbit_grip(target, ball, forward, palm, held[side] & ~blocks[side])
        if not changed:
            break
        _separate_contacts(sol, hands, reach, opposed, held, blocks, head, ball, radius, valid, fps, height)
    # Rebuild from the original bend plane, preserving both bone lengths.
    for side, (rotation, target, *_) in hands.items():
        shoulder, elbow = sol["upperarm_" + side][1:]
        wrist = sol["hand_" + side][1]
        el, wr = grip_ik(shoulder, elbow, wrist, target)
        el = clear_arm_bend(sol, shoulder, el, wr, head, height, valid, fps, side,
                             rotation @ hand_axes[side][0], rotation @ hand_axes[side][1][1])
        place_arm(sol, side, el, wr, rotation)
        open_folded_grip(sol, side, ball, radius, segment, fps, held[side], hand_axes[side][0])
        rotation, wr, _ = sol["hand_" + side]
        U, _, el = sol["upperarm_" + side]
        F = sol["lowerarm_" + side][0]
        free = ~(held[side] | blocks[side])
        free &= np.linalg.norm(wr - ball, axis=1) > radius + .15 * height
        free &= np.linalg.norm(wr - head, axis=1) > .21 * height
        free &= np.linalg.norm(wr - hands["r" if side == "l" else "l"][1], axis=1) > .24 * height
        eased = ease_free_elbow(shoulder, el, wr, free, valid, fps)
        if eased is not el:
            place_arm(sol, side, eased, wr, rotation)
            U, _, el = sol["upperarm_" + side]
            F = sol["lowerarm_" + side][0]
        relaxed = relax_free_wrist(rotation, shoulder, el, wr, hand_axes[side],
                                    1. if side == "r" else -1., free, valid, fps)
        if relaxed is not rotation:
            # Recheck the actual finger pose against the jersey and both
            # thighs. Keep the existing solution if rotation loses clearance.
            skin = hands[side][2] @ (relaxed @ hands[side][0].transpose(0, 2, 1)).transpose(0, 2, 1)
            for idx, normal, bound in _hand_body_planes(sol, wr, skin, side, height):
                blocked = np.sum(normal * wr[idx], axis=1) < bound
                relaxed[idx[blocked]] = rotation[idx[blocked]]
            if not len(excess_turns(relaxed, valid, np.radians(43))[0]):
                rotation[:] = relaxed
        # Use the hand's neutral roll on the forearm, keeping its axis
        # and both endpoints fixed, before easing fast relative turns.
        neutral = rotation @ rest["hand_" + side][0].T @ rest["lowerarm_" + side][0]
        F[:] = swing_between(neutral[:, :, 1], wr - el) @ neutral
        share_roll(rotation, F, normalized(wr - el), valid, min(np.radians(37), 2 * HAND_TURN_RATE / fps))
        share_roll(np.broadcast_to(np.eye(3), U.shape), U, normalized(el - shoulder), valid, np.radians(62))
