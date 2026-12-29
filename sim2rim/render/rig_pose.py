"""Solve a rig and write bone animation without importing bpy.

The hand passes share the body solution and finger curves. Their order
matters because each clearance adjustment starts from the preceding pose."""
from __future__ import annotations

import numpy as np

from sim2rim.core.geom import rot_to_quat as _quat
from sim2rim.render.garment_geom import _nrm
from sim2rim.render.rig_clearance import _arm_inbetweens, _clear_ball, _clear_hand_rims
from sim2rim.render.rig_contact import _finish_arms
from sim2rim.render.rig_fingers import _FINGERS, _hand_transforms, _skin  # noqa: F401 - realism audit imports
from sim2rim.render.rig_hands import (
    _aim_hands,
    _aim_overhead,
    _apply_swats,
    _ease_possession,
    _HandInputs,
    _overhead_reach,
    _release_cues,
    _seat_hands,
    _separate_free_hands,
    _steady_hands,
)
from sim2rim.render.rig_kinematics import (  # noqa: F401 - audit and arm checks
    _axis_rotation,
    _fit_elbow_roll,
    _forearm_twist,
    _frame,
    _place_arm,
    _swing,
    _thumb_roll,
    _turn_forearm_grip,
)
from sim2rim.render.rig_motion import _relax_free_wrist  # noqa: F401 - arm checks
from sim2rim.render.rig_reach import _protect_raised_elbow
from sim2rim.render.rig_retarget import _NO_STRETCH, _ORDER, BONE_MAP, _lift_steps, _seat_soles, helper_joints, retarget_joints, solve_pose

__all__ = ["BONE_MAP", "HAND_EVENTS", "helper_joints", "retarget_joints", "solve_pose", "pose_bones"]

HAND_EVENTS = ("shot", "pass", "catch", "block", "tip", "deflection")


def _gripping(hand, ball, radius, owned, segment):
    """Mark the samples on which a hand must stay seated on the ball.

    Ownership ends on the release itself, one sample before the fingers
    leave the ball. Keep that sample seated if the hand is still touching."""
    distance = np.linalg.norm(hand - ball, axis=1)
    released = np.r_[False, owned[:-1] & ~owned[1:] & (segment[:-1] == segment[1:])]
    return (owned & (distance < 0.18)) | (released & (distance < radius + 0.005))


def _pose_hands(arm, sol, rest, joints, J, ball, releases, fps, cuts, radius, hand_mesh, possession, height=None):
    bones, curves, frames = arm.data.bones, {}, np.arange(len(joints))
    intent = np.ones(len(frames)) if possession is None else possession.astype(float)
    segment = np.cumsum(cuts) if cuts is not None else np.zeros(len(frames))
    inputs = _HandInputs(
        rest=rest, bones=bones, hand_mesh=hand_mesh, height=height, joints=joints, J=J,
        ball=ball, radius=radius, frames=frames, segment=segment, fps=fps, cuts=cuts,
    )
    _ease_possession(intent, segment, fps)
    swats, blocks = _apply_swats(sol, inputs, releases)
    cues = list(_release_cues(releases, joints, J, ball, segment, fps, radius))
    hand_axes, loading = _aim_hands(arm, sol, curves, inputs, releases, intent, swats, blocks, cues)
    _steady_hands(sol, rest, hand_axes, curves, segment, fps)

    free = (intent == 0) & (swats["l"] == 0) & (swats["r"] == 0)
    reach = _overhead_reach(joints, J, ball, radius, free, segment, fps)
    _aim_overhead(sol, hand_axes, joints, J, ball, reach)
    if hand_mesh is not None:
        for side in hand_axes:
            _clear_ball(sol, side, rest, bones, curves, ball, radius, hand_mesh, segment, fps,
                        blocks[side], joints, J, height)
    _seat_hands(sol, curves, inputs, hand_axes, swats, reach)
    _separate_free_hands(sol, curves, inputs, hand_axes, swats, reach, intent, free)
    if height is not None and hand_mesh is not None and len(hand_axes) == 2:
        # Only the hand actually carrying the ball should be pulled back
        # to its surface. The softer anticipation curve also covers free flight.
        grip = {s: _gripping(joints[:, J[s + "_hand"]], ball, radius, intent == 1, segment) for s in hand_axes}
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
