"""Windowed contact projection for recorded skeletons. The ball is read-only."""

from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter1d

from ..core.skeleton import Body, J, two_bone_ik
from .action_capture import WRIST_MAX_BEND, _encounter_shape, encounter_parts
from .diagnostics import planted_speed
from .game import Ball


def _indices(part):
    return [J[f"{side}_{part}"] for side in "lr"]


SHOULDER, ELBOW, WRIST, HAND = map(_indices, ("shoulder", "elbow", "wrist", "hand"))
HIP, KNEE, ANKLE, HEEL, TOE = map(_indices, ("hip", "knee", "ankle", "heel", "toe"))
_SAMPLES = [start for start, _, sizes in encounter_parts() for _ in sizes]
_BODY = [i for i, start in enumerate(_SAMPLES) if start in ("pelvis", "head") or start.endswith(("_hip", "_knee"))]


def _length(v):
    return np.linalg.norm(v, axis=-1)


def _unit(v):
    return v / np.maximum(_length(v)[..., None], 1e-10)


def _limit(v, cap):
    return v * np.minimum(1, cap / np.maximum(_length(v), 1e-10))[..., None]


def _ease(delta, active, width):
    """Interpolate corrections in the swing/recovery margins of fixed contacts."""
    result = np.zeros_like(delta, order="C")
    # Each column is one independent effector. At either end of a missing
    # interval, interpolate to the next fixed offset or to rest within width.
    flat = result.reshape(len(delta), -1, 3)
    source = delta.reshape(flat.shape)
    for col, mask in enumerate(active.reshape(len(active), -1).T):
        ticks = np.flatnonzero(mask)
        if not len(ticks):
            continue
        values = source[:, col]
        flat[ticks, col] = values[ticks]
        ends = np.flatnonzero(np.diff(ticks) > 1)
        left = np.r_[-2*width, ticks[ends], ticks[-1]]
        right = np.r_[ticks[0], ticks[ends+1], len(mask)+2*width]
        for a, b in zip(left, right):
            for i, step in ((a, 1), (b, -1)):
                if 0 <= i < len(mask):
                    span = width if b-a >= 2*width else b-a
                    d = np.arange(1, min(span, len(mask)-i if step == 1 else i+1))
                    u = d / span
                    flat[i+step*d, col] += (1 - u*u*(3-2*u))[:, None] * values[i]
    return result


def _smooth(v, sigma):
    return gaussian_filter1d(v, sigma, axis=0, mode="nearest", truncate=3)


def _settle_shoes(joints, fps):
    """Damp rapid heel-lift reversals by rigidly rotating about the sole."""
    heel, toe, ankle = (joints[:, :, part] for part in (HEEL, TOE, ANKLE))
    forward = toe - heel
    forward[..., 2] = 0
    pitch = np.arctan2(toe[..., 2] - heel[..., 2], _length(forward))
    forward = _unit(forward)
    change = _smooth(pitch, max(.5, .012*fps)) - pitch
    cos, sin = np.cos(change), np.sin(change)
    for point in (heel, ankle):
        relative = point - toe
        x = (relative*forward).sum(-1)
        z = relative[..., 2]
        point += forward * ((cos-1)*x - sin*z)[..., None]
        point[..., 2] += sin*x + (cos-1)*z
    lift = np.maximum(0., -np.minimum(heel[..., 2], toe[..., 2]))
    for part, point in ((HEEL, heel), (TOE, toe), (ANKLE, ankle)):
        point[..., 2] += lift
        joints[:, :, part] = point


def _plant_targets(joints, planted, fps):
    """Remove translation at the quieter heel/toe, allowing a change of pivot."""
    heel, toe = (np.diff(joints[:, :, part, :2], axis=0) for part in (HEEL, TOE))
    drift = np.where((_length(heel) < _length(toe))[..., None], heel, toe)
    ankle = joints[:, :, ANKLE]
    offset = np.zeros_like(ankle)
    for p in range(planted.shape[1]):
        for s in range(2):
            ticks = np.flatnonzero(planted[:, p, s])
            for run in np.split(ticks, np.flatnonzero(np.diff(ticks) > 1)+1):
                if len(run) < 2:
                    continue
                path = np.cumsum(drift[run[:-1], p, s], axis=0)
                offset[run[1:], p, s, :2] = -path
                offset[run, p, s] -= offset[run, p, s].mean(axis=0)
    target = ankle + _ease(_limit(offset, .12), planted, max(2, round(.09*fps)))
    # Smooth discontinuous swing entries/exits while the planted samples stay
    # pinned. Bound velocity changes instead of filtering a fast, smooth kick.
    for _ in range(max(1, round(.10*fps))):
        change = np.diff(target, n=2, axis=0)
        relax = .45 * (change - _limit(change, 1.5/fps))
        target[1:-1] += np.where(planted[1:-1, ..., None], 0, relax)
    floor = np.minimum(joints[:, :, HEEL, 2], joints[:, :, TOE, 2])
    target[..., 2] = np.maximum(target[..., 2], ankle[..., 2] - floor)
    return target


def _bend_plane(joints, base, middle, end):
    """Transport the original bending side even near a fully extended chain."""
    a, m, b = (joints[:, :, part] for part in (base, middle, end))
    axis = _unit(b-a)
    return _unit(m-a - ((m-a)*axis).sum(-1, keepdims=True)*axis)


def _chain(pose, base, middle, end, target, pole, lengths, extension):
    """Analytic limb IK with an additional 150 degree flexion stop."""
    for p, (l1, l2) in enumerate(lengths):
        low = np.sqrt(l1*l1 + l2*l2 + 2*l1*l2*np.cos(np.radians(150)))
        for s in range(2):
            root = pose[:, p, base[s]]
            offset = target[:, p, s] - root
            dist = _length(offset)
            direction = np.where((dist > 1e-9)[:, None], _unit(offset), [0., 0., -1.])
            dest = root + direction * np.maximum(dist, low)[:, None]
            for t in range(len(root)):
                pose[t, p, middle[s]], pose[t, p, end[s]] = two_bone_ik(
                    root[t], dest[t], l1, l2, pole[t, p, s], max_extension=extension)


def _align_hands(pose, direction, lengths):
    forearm = _unit(pose[:, :, WRIST] - pose[:, :, ELBOW])
    direction = np.where((_length(direction) < 1e-8)[..., None], forearm, direction)
    cos = (direction*forearm).sum(-1, keepdims=True)
    perpendicular = direction - forearm*cos
    fallback = np.cross(forearm, np.eye(3)[np.abs(forearm).argmin(-1)])
    axis = _unit(np.where((_length(perpendicular) < 1e-8)[..., None], fallback, perpendicular))
    stop = np.cos(WRIST_MAX_BEND)*forearm + np.sin(WRIST_MAX_BEND)*axis
    pose[:, :, HAND] = pose[:, :, WRIST] + lengths[None, :, None, None]*np.where(
        cos < np.cos(WRIST_MAX_BEND), stop, direction)


def _pads(joints, ball, radius):
    a, b = joints[:, :, WRIST], joints[:, :, HAND]
    vectors = np.stack((a, (a+b)*.5, b), axis=3) - ball[:, None, None, None]
    distance = _length(vectors)
    closest = np.take_along_axis(vectors, distance.argmin(-1)[..., None, None], axis=3).squeeze(3)
    normal = np.where((_length(closest) > 1e-8)[..., None], _unit(closest), _unit(a-b))
    return distance.min(-1) - radius, normal


def _volumes(joints, heights):
    xyz, radii = _encounter_shape(joints.reshape(-1, *joints.shape[-2:]))
    x = xyz.reshape(*joints.shape[:2], -1, 3)
    return x, np.asarray(heights)[:, None] * radii


def _encounters(joints, heights):
    """Deepest opposing sphere pair per actor pair per tick."""
    yield from _pairs(*_volumes(joints, heights))


def _pairs(x, r):
    """Cull separated axis-aligned bounds before comparing individual spheres."""
    lo = (x - r[None, :, :, None]).min(2)
    hi = (x + r[None, :, :, None]).max(2)
    test = (hi[:, :, None] >= lo[:, None]).all(-1)
    ticks, first, second = np.where(np.triu(test & test.swapaxes(1, 2), k=1))
    for i in range(0, len(ticks), 128):
        t, p, q = (v[i:i+128] for v in (ticks, first, second))
        diff = x[t, p, :, None] - x[t, q, None, :]
        depth = r[p, :, None] + r[q, None, :] - _length(diff)
        idx = depth.reshape(len(t), -1).argmax(-1)
        a, b = np.unravel_index(idx, depth.shape[1:])
        for k, d in enumerate(depth[np.arange(len(t)), a, b]):
            if d > 0:
                yield t[k], p[k], q[k], a[k], b[k], diff[k, a[k], b[k]], d


def _ball_body(x, r, ball, radius):
    """Ball against trunk, head and legs. Grip uses the hand pads separately."""
    relative = x[:, :, _BODY] - ball[:, None, None]
    depth = radius + r[None, :, _BODY] - _length(relative)
    deepest = depth.argmax(-1)
    vector = np.take_along_axis(relative, deepest[..., None, None], axis=2).squeeze(2)
    return depth.max(-1), _unit(vector)


def _clearance(pose, heights, planted, owner, fps, ball, radius):
    root = np.zeros_like(pose[:, :, J["pelvis"]])
    feet = np.zeros_like(pose[:, :, ANKLE])
    x, r = _volumes(pose, heights)
    depth, normal = _ball_body(x, r, ball, radius)
    root += np.maximum(depth, 0.)[..., None] * normal

    def mobile(t, actor, sample):
        # A moving shoe can yield without disturbing a planted pivot.
        if _SAMPLES[sample].endswith("_heel"):
            side = "lr".index(_SAMPLES[sample][0])
            return (feet[t, actor, side], 1.) if not planted[t, actor, side] else (root[t, actor], 0.)
        return root[t, actor], .15 if owner[t, actor] else 1.

    for t, p, q, a, b, vector, depth in _pairs(x, r):
        lhs, w1 = mobile(t, p, a)
        rhs, w2 = mobile(t, q, b)
        if w1+w2 == 0:
            continue
        vector[2] = 0.
        normal = _unit(vector) if _length(vector) > 1e-8 else np.array([1., 0., 0.])
        push = normal * (depth+.006) / (w1+w2)
        lhs += w1*push
        rhs -= w2*push
    width = max(2, round(.08*fps))
    for correction in (root, feet):
        if correction.any():
            active = _length(correction) > 0
            correction[:] = _smooth(_ease(correction, active, width), max(.5, .012*fps))
    feet[planted] = 0
    return root, feet


def _window(joints, ball, radius, owner, planted, bodies, fps):
    heights = np.array([b.height for b in bodies])
    arms = np.array([(b.upper_arm, b.forearm) for b in bodies])
    legs = np.array([(b.thigh, b.shank) for b in bodies])
    hand = np.array([b.hand for b in bodies])
    wrist_dir = _unit(joints[:, :, HAND] - joints[:, :, WRIST])
    elbow = _bend_plane(joints, SHOULDER, ELBOW, WRIST)
    knee = _bend_plane(joints, HIP, KNEE, ANKLE)
    length = legs.sum(1)[None, :, None]
    leg_reach = np.clip(_length(joints[:, :, ANKLE]-joints[:, :, HIP]) + .002, .985*length, .9995*length)
    _settle_shoes(joints, fps)
    ankle = _plant_targets(joints, planted, fps)
    gap, _ = _pads(joints, ball, radius)
    grasp = owner[..., None] & ((gap <= gap.min(-1, keepdims=True)+.004) | (gap < .006))
    root = joints[:, :, J["pelvis"]]
    shift = _smooth(root, max(.5, .012*fps)) - root
    active = grasp.copy()
    width = max(2, round(.09*fps))
    pose = joints.copy()
    for _ in range(5):
        # Alternate collision and contact projections. All four limbs contribute
        # their reach residual to the same pelvis translation over nearby ticks.
        clear, step = _clearance(pose, heights, planted, owner, fps, ball, radius)
        shift += clear
        ankle += step
        gap, normal = _pads(pose, ball, radius)
        active |= gap < 0.
        # Re-anchor to the realized wrist. Accumulating an unreachable target
        # here would overshoot as soon as the pelvis supplies the missing reach.
        error = np.where(grasp, gap, np.minimum(gap, 0.))
        rest = joints[:, :, WRIST] + shift[:, :, None]
        grip = pose[:, :, WRIST] - rest - error[..., None]*normal
        wrist = rest + _ease(_limit(grip, .16), active, width)
        reach = np.zeros_like(shift)
        for desired, start, length, mask in (
            (ankle, HIP, legs.sum(1)*.9995, planted),
            (wrist, SHOULDER, arms.sum(1)*.993, grasp),
        ):
            path = desired - joints[:, :, start] - shift[:, :, None]
            over = path - _limit(path, length[None, :, None])
            residual = np.where(mask[..., None], over, 0).sum(2)
            reach += _ease(residual, mask.any(2), width)
        shift += .6 * _smooth(reach, max(.5, .012*fps))
        # A plant takes priority over smoothing. Retract any residual
        # overreach of either leg before the analytic limb solve.
        for s in range(2):
            path = ankle[:, :, s] - joints[:, :, HIP[s]] - shift
            over = path - _limit(path, leg_reach[:, :, s])
            shift += np.where(planted[:, :, s, None], over, 0.)
        shift = _limit(shift, .12)
        pose = joints + shift[:, :, None]
        _chain(pose, HIP, KNEE, ANKLE, ankle, knee, legs, .9995)
        for part in (HEEL, TOE):
            pose[:, :, part] = pose[:, :, ANKLE] + (joints[:, :, part]-joints[:, :, ANKLE])
        _chain(pose, SHOULDER, ELBOW, WRIST, wrist, elbow, arms, .993)
        _align_hands(pose, wrist_dir, hand)
    return pose


def _grounded_slide(joints, feet, air, cut, fps):
    """Track the currently lower landmark back one tick, even if the pivot changes."""
    planted = feet & ~air[..., None]
    valid = planted[1:] & planted[:-1] & ~cut[1:, None, None]
    heel, toe = joints[:, :, HEEL], joints[:, :, TOE]
    lower_heel = heel[..., 2] <= toe[..., 2]
    # Choose after differencing. Switching endpoint between positions would
    # count an entire shoe length as motion on a heel-to-toe roll.
    delta = np.where(lower_heel[1:, ..., None], np.diff(heel, axis=0), np.diff(toe, axis=0))
    speed = np.zeros(planted.shape)
    speed[1:] = np.where(valid, _length(delta[..., :2])*fps, 0.)
    t, p, s = np.unravel_index(speed.argmax(), speed.shape)
    part = "heel" if lower_heel[t, p, s] else "toe"
    return {
        "grounded_slide_mps": float(speed[t, p, s]),
        "grounded_slide_mps_tick": int(t) if speed[t, p, s] else None,
        "grounded_slide_player": int(p) if speed[t, p, s] else None,
        "grounded_slide_part": f"{'lr'[s]}_{part}" if speed[t, p, s] else None,
    }


def _metrics(joints, ball, radius, owner, feet, air, cut, heights, fps):
    gap, _ = _pads(joints, ball, radius)
    gap = np.where(owner, gap.min(-1), 0.)
    speed = planted_speed(joints, feet, air, cut, fps)
    jump = np.zeros_like(gap)
    if len(joints) > 2:
        diff = _length(np.diff(joints, n=2, axis=0)).max(-1)*fps
        jump[1:-1] = np.where((cut[1:-1] | cut[2:])[:, None], 0., diff)
    overlap = np.zeros_like(gap)
    count = 0
    x, r = _volumes(joints, heights)
    ball_depth, _ = _ball_body(x, r, ball, radius)
    for t, p, _, _, _, _, depth in _pairs(x, r):
        overlap[t, p] = max(depth, overlap[t, p])
        count += 1
    result = {"body_intersections": count}
    result.update(_grounded_slide(joints, feet, air, cut, fps))
    for name, values in (("hand_gap_m", gap), ("hand_overlap_m", -gap),
                         ("foot_slide_mps", speed), ("joint_jump_mps", jump), ("body_overlap_m", overlap),
                         ("ball_body_overlap_m", ball_depth)):
        values = np.maximum(0, np.nan_to_num(values))
        t, p = np.unravel_index(values.argmax(), values.shape)
        result[name] = float(values[t, p])
        result[name+"_tick"] = int(t) if values[t, p] else None
    return result


def solve_contacts(frames, events, people, court, fps=120):
    """Solve recorded tick poses in place. Return comparable geometry diagnostics.

    The last held tick supports the ball. The release tick and subsequent flight
    may repel an intersecting hand but can never attract it. Each cut starts a
    separate solve, including contact detection and temporal regularization.
    """
    if not frames or not people or fps <= 0 or not np.isfinite(fps):
        raise ValueError("Contact solving requires frames, actors and a positive tick rate")
    bodies = [Body(p["height"], p.get("build", 1.)) for p in sorted(people, key=lambda p: p["pid"])]
    heights = np.array([b.height for b in bodies])
    joints, ball, feet, air, cut = (np.stack([f[k] for f in frames]) for k in
                                    ("joints", "ball_pos", "foot_contact", "airborne", "cut"))
    pose = joints.astype(float)
    owner = np.array([f["ball_holder"] if f["ball_state"] == Ball.HELD else -1 for f in frames])
    owner = owner[:, None] == np.arange(len(bodies))
    for event in events:
        if event["type"] in ("shot", "pass", "free_throw") and 0 <= event["tick"] < len(frames):
            player = event.get("player")
            if player is None or owner[event["tick"], player]:
                owner[event["tick"]] = False
    metrics = (ball, court.ball_radius, owner, feet, air, cut, heights, fps)
    before = _metrics(pose, *metrics)
    planted = feet & ~air[..., None]
    for run in np.split(np.arange(len(pose)), np.flatnonzero(cut[1:])+1):
        pose[run] = _window(pose[run], ball[run], court.ball_radius, owner[run], planted[run], bodies, fps)
    joints[:] = pose
    after = _metrics(joints.astype(float), *metrics)
    for frame, sample in zip(frames, joints):
        frame["joints"] = sample
    return {"before": before, "after": after}
