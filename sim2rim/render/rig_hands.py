"""Build hand motion from possession, touches, releases and overhead reaches.

Each pass updates the solved arm bones in place. Hand axes map each
articulated side to its forward axis, (palm, across) axes and contact
weight. The swat envelope and the pinned impact samples are distinct."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation

from sim2rim.core.skeleton import arm_ik
from sim2rim.core.geom import normalized
from sim2rim.render.rig_clearance import hand_separation, head_clearance
from sim2rim.render.rig_fingers import pose_fingers, smooth_finger_curves
from sim2rim.render.rig_grip import fit_to_ball, grip_tangent, seat_grip
from sim2rim.render.rig_kinematics import (
    HAND_TURN_RATE,
    axis_rotation,
    bone_frame,
    grip_limits,
    limit_hand,
    limit_twist,
    limit_wrist,
    swing_between,
)
from sim2rim.render.rig_motion import carry_reach_roll, ease_arm_travel, ease_wrist_turns, redirect_free_hand, steady_rotation


@dataclass(frozen=True, kw_only=True, eq=False)
class HandInputs:
    """Rig geometry and sampled motion shared by the hand passes for one player."""

    rest: dict
    bones: object
    hand_mesh: tuple | None
    height: float | None
    joints: np.ndarray
    J: dict[str, int]
    ball: np.ndarray
    radius: float
    frames: np.ndarray
    segment: np.ndarray
    fps: float
    cuts: np.ndarray | None


def release_cues(releases, joints, J, ball, segment, fps, radius):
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
        ray = normalized(end - bend)
        new_el, new_wr = arm_ik(sh, wr + w * (bend + fore_len * ray - wr), arm_len, fore_len, (1 - w) * (el - sh) + w * (bend - sh))
        for name, old, new in ((upper, el - sh, new_el - sh), (lower, wr - el, new_wr - new_el)):
            sol[name][0][i] = swing_between(old[None], new[None])[0] @ sol[name][0][i]
        rot = sol[palm][0][i]
        old_tip = rot @ tip_axis
        rot = swing_between(old_tip[None], ((1 - w) * old_tip + w * ray)[None])[0] @ rot
        sol[upper][2][i] = sol[lower][1][i] = new_el
        sol[lower][2][i] = sol[palm][1][i] = new_wr
        sol[palm][0][i], sol[palm][2][i] = rot, new_wr + rot[:, 1] * rest[palm][2]
    return reach


def overhead_reach(joints, J, ball, radius, free, segment, fps):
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


def ease_possession(intent, segment, fps):
    """Anticipate a hold and let go gradually without crossing a cut."""
    for t in range(len(intent) - 2, -1, -1):
        if segment[t] == segment[t + 1]:
            intent[t] = max(intent[t], intent[t + 1] - 1 / (0.18 * fps))
    for t in range(1, len(intent)):
        if segment[t] == segment[t - 1]:
            intent[t] = max(intent[t], intent[t - 1] - 1 / (0.08 * fps))


def apply_swats(sol, inputs: HandInputs, releases):
    """Apply observed blocks and mark the affected hand at each impact."""
    rest, bones, hand_mesh = inputs.rest, inputs.bones, inputs.hand_mesh
    joints, J, ball, radius = inputs.joints, inputs.J, inputs.ball, inputs.radius
    frames, segment, fps = inputs.frames, inputs.segment, inputs.fps
    swats = {"l": np.zeros(len(frames)), "r": np.zeros(len(frames))}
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
    return swats, blocks


def aim_hands(arm, sol, curves, inputs: HandInputs, releases, intent, swats, blocks, cues):
    """Aim the palms, curl the fingers and track the shooting hand's load."""
    rest, bones, hand_mesh = inputs.rest, inputs.bones, inputs.hand_mesh
    joints, J, ball, radius = inputs.joints, inputs.J, inputs.ball, inputs.radius
    frames, segment, fps, cuts = inputs.frames, inputs.segment, inputs.fps, inputs.cuts
    loading = {side: np.zeros(len(frames)) for side in swats}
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
        across, forward = normalized(knuckle("index") - knuckle("pinky")), normalized(knuckle("middle") - rest[name][1])
        palm = mirror * normalized(np.cross(forward, across))
        if palm @ (knuckle("thumb") - knuckle("middle")) < 0:
            palm = -palm
        local_fwd, fore_axis = rest[name][0].T @ forward, normalized(sol["lowerarm_" + side][2] - sol["lowerarm_" + side][1])
        wrist_axes = (rest[name][0].T @ palm, rest[name][0].T @ across)
        hand_axes[side] = (local_fwd, wrist_axes, contact)
        R = limit_hand(sol, side, R, local_fwd, wrist_axes, segment, fps)
        sol[name] = R, wrist, hand
        # A swat is pinned for one frame. Open the fingers in advance
        # and relax them over a separate interval around that frame.
        extend = swats[side].copy()
        for t in np.flatnonzero(blocks[side]):
            pulse = np.clip(1. - abs(frames-t)/(.135*fps), 0., 1.)
            extend = np.maximum(extend, pulse*(segment == segment[t]))
        if not np.any(contact):
            surface = {name: (R @ rest[name][0].T, np.zeros_like(wrist), rest[name][1])}
            pose_fingers(arm, side, palm, across, radius, contact, extend, curves, surface)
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
        toward, along = normalized(facing_ball), (R @ rest[name][0].T) @ forward
        # Near an overhead reach the inherited roll can select the opposite
        # tangent. Use the keyed fingertips as the arm extends above shoulder.
        elevation = wrist[:, 2] - sol["upperarm_" + side][1][:, 2]
        raised = contact * np.clip((elevation - 0.08) / 0.20, 0, 1)
        along = normalized(along + raised[:, None] * (normalized(hand - wrist) - along))
        side_dir = normalized(along - toward * (toward * along).sum(axis=1, keepdims=True))
        sine = np.clip((radius + 0.018) / np.maximum(np.linalg.norm(facing_ball, axis=1), 1e-6), 0, 1)
        axis = normalized(along + aim_weight[:, None] * (toward * np.sqrt(1 - sine * sine)[:, None] + side_dir * sine[:, None] - along))
        swung = swing_between(R @ local_fwd, axis) @ R
        normal = swung @ (rest[name][0].T @ palm)
        roll = np.arctan2((np.cross(normal, toward) * axis).sum(1), (normal * toward).sum(1)) * aim_weight
        for t in range(1, len(roll)):
            if cuts is None or not cuts[t]:
                roll[t] = roll[t - 1] + np.clip((roll[t] - roll[t - 1] + np.pi) % (2 * np.pi) - np.pi,
                                                -(16 / fps + np.pi * aim_weight[t] ** 2), 16 / fps + np.pi * aim_weight[t] ** 2)
        rotated = axis_rotation(axis, roll) @ swung
        rotated = grip_tangent(rotated, toward, contact, sol, side, local_fwd, wrist_axes)
        fore_rot, elbow, end = sol["lowerarm_" + side]
        fore_axis = normalized(end - elbow)
        twist = 0.6 * np.arctan2(np.sin(roll), np.cos(roll)) * (axis * fore_axis).sum(axis=1)
        for t in range(1, len(twist)):
            if segment[t] == segment[t - 1]:
                twist[t] = twist[t - 1] + np.clip(twist[t] - twist[t - 1], -10 / fps, 10 / fps)
        sol["lowerarm_" + side] = axis_rotation(fore_axis, twist) @ fore_rot, elbow, end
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
        rotated = limit_hand(sol, side, rotated, local_fwd, wrist_axes, segment, fps)
        rotated = fit_to_ball(rotated, wrist, ball, radius, hand_mesh, {name: (rotated @ rest[name][0].T, np.zeros_like(wrist), rest[name][1])}, grip_intent > 0)
        rotated = limit_hand(sol, side, rotated, local_fwd, wrist_axes, segment, fps)
        surface = {name: (rotated @ rest[name][0].T, np.zeros_like(wrist), rest[name][1])}
        pose_fingers(arm, side, palm, across, radius, wrap, extend, curves, surface)
        sol[name] = limit_hand(sol, side, fit_to_ball(rotated, wrist, ball, radius, hand_mesh, surface, grip_intent > 0), local_fwd, wrist_axes, segment, fps), wrist, hand
    return hand_axes, loading


def steady_hands(sol, rest, hand_axes, curves, segment, fps):
    """Smooth hand rotation relative to the posed forearm before clearance."""
    for side, (local_fwd, wrist_axes, contact) in hand_axes.items():
        name, fore = "hand_" + side, "lowerarm_" + side
        R, wrist, hand = sol[name]
        # Smooth relative to the actual posed forearm. Limiting its twist
        # afterwards made the wrist inherit a roll that never got rendered.
        F, elbow, end = sol[fore]
        fore_across = rest[fore][0].T @ (rest[name][0] @ wrist_axes[1])
        F = limit_twist(F, fore_across, sol["upperarm_" + side][1], elbow, end,
                         1.0 if side == "r" else -1.0, segment, fps)
        sol[fore] = F, elbow, end
        steady = steady_rotation(R, F, segment, fps)
        if contact.any():
            # A firm grip tracks the ball. A lagging forearm-space filter
            # would peel the palm off whenever the elbow swivels.
            # In world space both the arm and wrist contribute to the turn.
            world = steady_rotation(R, np.broadcast_to(np.eye(3), R.shape), segment, fps, rate=2 * HAND_TURN_RATE)
            delta = Rotation.from_matrix(world @ steady.transpose(0, 2, 1)).as_rotvec()
            steady = Rotation.from_rotvec(delta * contact[:, None]).as_matrix() @ steady
        sol[name] = limit_hand(sol, side, steady, local_fwd, wrist_axes, segment, fps), wrist, hand
    smooth_finger_curves(curves, segment, fps)


def aim_overhead(sol, hand_axes, joints, J, ball, reach):
    """Aim the palms into the catch window before skin clearance."""
    if len(reach):
        # Aim before skin clearance so the fingers still respect the ball.
        left = normalized(joints[reach, J["l_shoulder"]] - joints[reach, J["r_shoulder"]])
        ahead = np.cross(left, [0., 0., 1.])
        for side, (forward, axes, _) in hand_axes.items():
            name = "hand_" + side
            R, wrist, hand = sol[name]
            shoulder, elbow = sol["upperarm_" + side][1:]
            sign = 1. if side == "r" else -1.
            arm = normalized(wrist[reach] - elbow[reach])
            # Keep the thumbs inside the catch window even when the ball
            # passes directly over one hand, where its ray cannot define roll.
            normal = normalized(sign * left + 0.6 * ahead + 0.85 * normalized(ball[reach] - wrist[reach]))
            target = bone_frame(normal, arm) @ bone_frame(axes[0], forward).T
            R = R.copy()
            valid = np.linalg.norm(np.cross(normal, arm), axis=1) > 1e-5
            idx = reach[valid]
            R[idx] = grip_limits(target[valid], shoulder[idx], elbow[idx], wrist[idx], forward, axes, sign)
            sol[name] = R, wrist, hand


def seat_hands(sol, curves, inputs: HandInputs, hand_axes, swats, reach):
    """Seat each grip and let the free arm move clear of the head."""
    rest, bones, hand_mesh, height = inputs.rest, inputs.bones, inputs.hand_mesh, inputs.height
    joints, J, ball, radius = inputs.joints, inputs.J, inputs.ball, inputs.radius
    segment, fps = inputs.segment, inputs.fps
    # Split a shared grip in the plane between the keyed hands. Compute
    # both sides before either wrist is reseated, so hand order is irrelevant.
    split = None
    if len(hand_axes) == 2:
        shared = (hand_axes["l"][2] > 0) & (hand_axes["r"][2] > 0)
        split = normalized(sol["hand_l"][2] - sol["hand_r"][2]) * shared[:, None]
    for side, (local_fwd, wrist_axes, contact) in hand_axes.items():
        name, fore, sign = "hand_" + side, "lowerarm_" + side, 1.0 if side == "r" else -1.0
        shoulder, (_, elbow, end), (R, wrist, hand) = sol["upperarm_" + side][1], sol[fore], sol[name]
        fore_axis = normalized(end - elbow)
        R = limit_wrist(R, local_fwd, fore_axis)
        if contact.any():
            # Mesh clearance and twist limits can reintroduce a one-frame
            # flip. Bound that correction while preserving pinned blocks.
            R = limit_twist(R, wrist_axes[1], shoulder, elbow, end, sign, segment, fps)
            world = steady_rotation(R, np.broadcast_to(np.eye(3), R.shape), segment, fps, rate=2 * HAND_TURN_RATE)
            R = limit_wrist(np.where((swats[side] > 0)[:, None, None], R, world), local_fwd, fore_axis)
        sol[name] = limit_twist(R, wrist_axes[1], shoulder, elbow, end, sign, segment, fps), wrist, hand
        if hand_mesh is not None and contact.any():
            seat_grip(sol, side, rest, bones, curves, hand_mesh, ball, radius, contact, segment, fps,
                       local_fwd, wrist_axes, swats[side] > 0, None if split is None else -sign * split)
        pinned = (contact > 0) | (swats[side] > 0)
        if height is not None:
            ease_arm_travel(sol, side, ball, radius, pinned, segment, fps, height)
        # A twist clamp or a change in the elbow's bend plane can still pop
        # the wrist after the grip solve. Keep the posed hand fixed at contact.
        R, wrist, hand = sol[name]
        F, elbow, end = sol[fore]
        if len(reach):
            F = carry_reach_roll(F, R, rest[name][0].T @ rest[fore][0], end - elbow, reach, segment, fps)
        R, F, el = ease_wrist_turns(R, F, shoulder, elbow, end, local_fwd, wrist_axes, sign, pinned, segment, fps)
        wr = wrist
        if height is not None:
            fixed = pinned | (np.linalg.norm(wrist - ball, axis=1) < radius + 0.23)
            move = head_clearance(R @ local_fwd, wrist, shoulder, joints[:, J["head"]], height, fixed, segment, fps)
            el, wr = redirect_free_hand(R, F, shoulder, el, wrist, local_fwd, wrist_axes, sign, fixed, segment, fps, move)
        if el is not elbow:
            upper = "upperarm_" + side
            sol[upper] = swing_between(elbow - shoulder, el - shoulder) @ sol[upper][0], shoulder, el
        if len(reach):
            upper = "upperarm_" + side
            U = carry_reach_roll(sol[upper][0], F, rest[fore][0].T @ rest[upper][0], el - shoulder, reach, segment, fps)
            sol[upper] = U, shoulder, el
        sol[name], sol[fore] = (R, wr, hand + (wr - wrist)), (F, el, wr)


def separate_free_hands(sol, curves, inputs: HandInputs, hand_axes, swats, reach, intent, free):
    """Keep hands apart around a catch while preserving intentional claps."""
    rest, bones, hand_mesh, height = inputs.rest, inputs.bones, inputs.hand_mesh, inputs.height
    ball, radius = inputs.ball, inputs.radius
    frames, segment, fps = inputs.frames, inputs.segment, inputs.fps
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
        move = hand_separation(sol, rest, bones, curves, hand_mesh, height, fixed, segment, fps)
        if move is not None:
            for side, (forward, axes, _) in hand_axes.items():
                upper, fore, name = "upperarm_" + side, "lowerarm_" + side, "hand_" + side
                sign = 1. if side == "r" else -1.
                U, shoulder, elbow = sol[upper]
                F, (R, wrist, hand) = sol[fore][0], sol[name]
                el, wr = redirect_free_hand(R, F, shoulder, elbow, wrist, forward, axes, sign,
                                             fixed, segment, fps, -sign * move)
                sol[upper] = swing_between(elbow - shoulder, el - shoulder) @ U, shoulder, el
                sol[fore], sol[name] = (F, el, wr), (R, wr, hand + (wr - wrist))
