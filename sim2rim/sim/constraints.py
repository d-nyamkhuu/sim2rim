"""Windowed contact projection for recorded skeletons. The ball is read-only."""

from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter1d

from ..core.skeleton import J
from ..engine.anatomy import limb
from .action_capture import WRIST_MAX_BEND, close_pairs, volumes, encounter_parts
from .diagnostics import planted_speed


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


def _chain(pose, base, middle, end, target, pole, lengths, extension=.9995):
    """Fit each side to its measured rig with limits in degrees from straight."""
    for p, (l1, l2) in enumerate(lengths):
        cosine = (((l1 + l2)*extension)**2 - l1*l1 - l2*l2) / (2*l1*l2)
        min_bend = np.degrees(np.arccos(np.clip(cosine, -1., 1.)))
        for s in range(2):
            root = pose[:, p, base[s]]
            mid, tip, _ = limb(root, target[:, p, s], pole[:, p, s], l1, l2, (min_bend, 150))
            pose[:, p, middle[s]] = mid
            pose[:, p, end[s]] = tip


def wrist_direction(forearm, direction):
    direction = np.where((_length(direction) < 1e-8)[..., None], forearm, direction)
    cos = (direction*forearm).sum(-1, keepdims=True)
    perpendicular = direction - forearm*cos
    fallback = np.cross(forearm, np.eye(3)[np.abs(forearm).argmin(-1)])
    axis = _unit(np.where((_length(perpendicular) < 1e-8)[..., None], fallback, perpendicular))
    stop = np.cos(WRIST_MAX_BEND)*forearm + np.sin(WRIST_MAX_BEND)*axis
    return np.where(cos < np.cos(WRIST_MAX_BEND), stop, direction)


def _pads(joints, ball, radius):
    a, b = joints[:, :, WRIST], joints[:, :, HAND]
    relative = a - ball[:, None, None]
    axis = b - a
    fraction = -(axis * relative).sum(-1) / np.maximum((axis * axis).sum(-1), 1e-12)
    closest = relative + np.clip(fraction, 0., 1.)[..., None] * axis
    normal = np.where((_length(closest) > 1e-8)[..., None], _unit(closest), _unit(a-b))
    return _length(closest) - radius, normal


def _contact_weight(fixed, width):
    """Ease from zero on a fixed tick to one on a free trajectory."""
    weight = np.ones_like(fixed, dtype=float)
    weight[fixed] = 0.
    for i in range(1, width):
        u = i/width
        w = u*u*(3-2*u)
        np.minimum(weight[i:], w, out=weight[i:], where=fixed[:-i])
        np.minimum(weight[:-i], w, out=weight[:-i], where=fixed[i:])
    return weight


def _detour(joints, gap, normal, grasp, width):
    """Keep a free hand on one side during a deep ball crossing.

    Nearest-surface normals can reverse almost instantly as the wrist
    passes the centre. Choose a side perpendicular to both the hand and
    its relative travel, then ease the offset out before the next grasp.
    """
    hit = (gap < 0.) & ~grasp
    offset = np.zeros_like(normal)
    for p, s in np.argwhere(hit.any(axis=0)):
        ticks = np.flatnonzero(hit[:, p, s])
        for run in np.split(ticks, np.flatnonzero(np.diff(ticks) > 1)+1):
            depth = -gap[run, p, s].min()
            if len(run) < 2 or depth < .05:
                continue
            normals = normal[run, p, s]
            if np.dot(normals[0], normals[-1]) >= 0.:
                continue
            i = run[gap[run, p, s].argmin()]
            hand = joints[i, p, HAND[s]]-joints[i, p, WRIST[s]]
            travel = normals[-1]-normals[0]
            side = _unit(np.cross(hand, travel))
            if np.dot(side, normals.sum(axis=0)) < 0.:
                side = -side
            offset[run, p, s] = side*(depth+.012)
    offset *= _contact_weight(grasp, width)[..., None]
    affected = _length(offset) > 0.
    return _ease(offset, affected | grasp, width), affected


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
    x, r = volumes(pose, heights)
    depth, normal = _ball_body(x, r, ball, radius)
    root += np.maximum(depth, 0.)[..., None] * normal

    def mobile(t, actor, sample):
        # A moving shoe can yield without disturbing a planted pivot.
        if _SAMPLES[sample].endswith("_heel"):
            side = "lr".index(_SAMPLES[sample][0])
            return (feet[t, actor, side], 1.) if not planted[t, actor, side] else (root[t, actor], 0.)
        return root[t, actor], .15 if owner[t, actor] else 1.

    for t, p, q, a, b, vector, depth in close_pairs(x, r):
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
    # Distribute collision corrections over the swing. Simply zeroing
    # planted samples can displace the ankle by an entire shoe width on
    # the first free tick. Keep the derivative zero at either contact.
    window = max(2, round(.07*fps))
    weight = _contact_weight(planted, window)
    feet *= weight[..., None]
    return root, feet


def _swing_target(hip, ankle, stride_length, reach, mobile):
    """Lift a diverted swing foot to retain its knee bend.

    Horizontal clearance can pull the foot outside its reach sphere.
    Reconstructing the knee at full extension locks it, then snaps it
    forward when the foot comes back in range. Keep the horizontal
    detour and recover the original flexion by stepping higher.
    """
    delta = hip - ankle
    # A flexed leg has room to open during a sidestep. Only request
    # extra height when the detour threatens to straighten the knee.
    radius = np.maximum(stride_length, .91 * reach)
    fall = np.sqrt(np.maximum(0., radius**2 - np.sum(delta[..., :2]**2, axis=-1)))
    target = ankle.copy()
    target[..., 2] += mobile * np.maximum(0., delta[..., 2] - fall)
    return target


def _window(joints, ball, radius, owner, planted, heights, fps, contacts):
    # Catalog and native performers have different proportions. Preserve the
    # recorded lengths, including on clips with only a single tick between cuts.
    def lengths(a, b):
        return np.median(_length(joints[:, :, b] - joints[:, :, a]), axis=(0, 2))

    arms = np.column_stack((lengths(SHOULDER, ELBOW), lengths(ELBOW, WRIST)))
    legs = np.column_stack((lengths(HIP, KNEE), lengths(KNEE, ANKLE)))
    hand = lengths(WRIST, HAND)
    wrist_dir = _unit(joints[:, :, HAND] - joints[:, :, WRIST])
    elbow = _bend_plane(joints, SHOULDER, ELBOW, WRIST)
    knee = _bend_plane(joints, HIP, KNEE, ANKLE)
    length = legs.sum(1)[None, :, None]
    leg_reach = np.clip(_length(joints[:, :, ANKLE]-joints[:, :, HIP]) + .002, .985*length, .9995*length)
    _settle_shoes(joints, fps)
    ankle = _plant_targets(joints, planted, fps)
    # Interpolate in knee angle space. Equal distances near full extension
    # produce much larger angle changes than they do in a flexed swing.
    leg_span = length
    extension = _length(ankle - joints[:, :, HIP]) / length
    bend = np.arccos(np.minimum(extension, 1.))
    stride_length = length * np.cos(_smooth(bend, max(.5, .02*fps)))
    mobile = _contact_weight(planted, max(2, round(.035*fps)))
    planned = ankle.copy()
    gap, pad_normal = _pads(joints, ball, radius)
    arm_extension = .993 if contacts is None else .9995
    grasp = contacts
    if grasp is None:
        grasp = owner[..., None] & ((gap <= gap.min(-1, keepdims=True)+.004) | (gap < .006))
    root = joints[:, :, J["pelvis"]]
    shift = _smooth(root, max(.5, .012*fps)) - root
    active = grasp.copy()
    width = max(2, round(.09*fps))
    # Keep each specified palm on the sphere. Roll the forearm-facing edge
    # of the hand out to its tangent when a straight wrist intersects the ball.
    if contacts is not None:
        normal = _unit(joints[:, :, HAND] - ball[:, None, None])
        dot = (wrist_dir * normal).sum(-1, keepdims=True)
        tangent = wrist_dir - np.maximum(dot, 0.) * normal
        fallback = np.cross(normal, np.eye(3)[np.abs(normal).argmin(-1)])
        tangent = _unit(np.where((_length(tangent) < 1e-8)[..., None], fallback, tangent))
        wrist_dir = _unit(wrist_dir + _ease(tangent - wrist_dir, grasp, width))
        goal = ball[:, None, None] + radius*normal
        anchor = goal - hand[None, :, None, None]*wrist_dir
    pose = joints.copy()
    detour, crossing = _detour(joints, gap, pad_normal, grasp, width)
    active |= crossing
    pose[:, :, WRIST] += detour
    pose[:, :, HAND] += detour
    for _ in range(5):
        # Alternate collision and contact projections. All four limbs contribute
        # their reach residual to the same pelvis translation over nearby ticks.
        clear, step = _clearance(pose, heights, planted, owner, fps, ball, radius)
        shift += _smooth(clear, max(.5, .02*fps))
        ankle += step
        gap, normal = _pads(pose, ball, radius)
        active |= gap < 0.
        # Re-anchor to the realized wrist. Accumulating an unreachable target
        # here would overshoot as soon as the pelvis supplies the missing reach.
        error = np.where(grasp, gap, np.minimum(gap, 0.))
        rest = joints[:, :, WRIST] + shift[:, :, None]
        grip = _limit(pose[:, :, WRIST] - rest - error[..., None]*normal, .16)
        if contacts is not None:
            grip[grasp] = (anchor - rest)[grasp]
        wrist = rest + _ease(grip, active, width)
        reach = np.zeros_like(shift)
        for desired, start, length, mask in (
            (ankle, HIP, legs.sum(1)*.9995, planted),
            (wrist, SHOULDER, arms.sum(1)*arm_extension, grasp),
        ):
            path = desired - joints[:, :, start] - shift[:, :, None]
            over = path - _limit(path, length[None, :, None])
            residual = np.where(mask[..., None], over, 0).sum(2)
            reach += _ease(residual, mask.any(2), width)
        shift += .6 * _smooth(reach, max(.5, .012*fps))
        # Alternate grip and stance projections. Resolve impossible targets
        # in favour of keeping the planted foot fixed, then report the gap.
        if contacts is not None:
            for s in range(2):
                path = anchor[:, :, s] - joints[:, :, SHOULDER[s]] - shift
                over = path - _limit(path, arms.sum(1)[None, :]*arm_extension)
                shift += _ease(over, grasp[:, :, s], width)
        shift = _limit(shift, .12)
        for s in range(2):
            path = ankle[:, :, s] - joints[:, :, HIP[s]] - shift
            over = path - _limit(path, leg_reach[:, :, s])
            shift += _ease(over, planted[:, :, s], width)
        pose = joints + shift[:, :, None]
        # Restrict the lift to a genuine shoe detour. Leave an ordinary
        # swing and its contact transitions on the authored path.
        blend = np.minimum(1., _length(ankle - planned) / .035)
        swing = _swing_target(pose[:, :, HIP], ankle, stride_length, leg_span, mobile * blend)
        _chain(pose, HIP, KNEE, ANKLE, swing, knee, legs)
        for part in (HEEL, TOE):
            pose[:, :, part] = pose[:, :, ANKLE] + (joints[:, :, part]-joints[:, :, ANKLE])
        _chain(pose, SHOULDER, ELBOW, WRIST, wrist, elbow, arms, arm_extension)
        realized = wrist_direction(_unit(pose[:, :, WRIST] - pose[:, :, ELBOW]), wrist_dir)
        pose[:, :, HAND] = pose[:, :, WRIST] + hand[None, :, None, None]*realized
        if contacts is not None:
            anchor = goal - hand[None, :, None, None]*realized
    for part in (HEEL, TOE):
        point = pose[:, :, part]
        low = point[..., 2] < 0.
        origin = pose[:, :, ANKLE][low]
        delta = point[low] - origin
        reach = np.sqrt(np.maximum(0., _length(delta)**2 - origin[..., 2]**2))
        point[low, :2] = origin[:, :2] + _unit(delta[:, :2])*reach[:, None]
        point[low, 2] = 0.
        pose[:, :, part] = point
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


def _metrics(joints, ball, radius, owner, feet, air, cut, heights, fps, contacts):
    pad_gap, _ = _pads(joints, ball, radius)
    if contacts is None:
        gap = np.where(owner, pad_gap.min(-1), 0.)
        overlap_hand = -gap
    else:
        signed = _length(joints[:, :, HAND] - ball[:, None, None]) - radius
        errors = np.where(contacts, signed, 0.)
        gap, overlap_hand = errors.max(-1), -errors.min(-1)
    held = owner[..., None] if contacts is None else contacts
    free = np.where(held, 0., -pad_gap).max(-1)
    speed = planted_speed(joints, feet, air, cut, fps)
    jump = np.zeros_like(gap)
    if len(joints) > 2:
        diff = _length(np.diff(joints, n=2, axis=0)).max(-1)*fps
        jump[1:-1] = np.where((cut[1:-1] | cut[2:])[:, None], 0., diff)
    overlap = np.zeros_like(gap)
    count = 0
    x, r = volumes(joints, heights)
    ball_depth, _ = _ball_body(x, r, ball, radius)
    for t, p, _, _, _, _, depth in close_pairs(x, r):
        overlap[t, p] = max(depth, overlap[t, p])
        count += 1
    result = {"body_intersections": count}
    result.update(_grounded_slide(joints, feet, air, cut, fps))
    for name, values in (("hand_gap_m", gap), ("hand_overlap_m", overlap_hand),
                         ("free_hand_overlap_m", free),
                         ("foot_slide_mps", speed), ("joint_jump_mps", jump), ("body_overlap_m", overlap),
                         ("ball_body_overlap_m", ball_depth)):
        values = np.maximum(0, np.nan_to_num(values))
        t, p = np.unravel_index(values.argmax(), values.shape)
        result[name] = float(values[t, p])
        result[name+"_tick"] = int(t) if values[t, p] else None
    return result


def solve_contacts(frames, events, people, court, fps=120):
    """Solve recorded tick poses in place. Return comparable geometry diagnostics.

    Native hands remain in contact through the release tick. For recordings
    without explicit hands, only held ticks can attract the ball. Each cut starts a
    separate solve, including contact detection and temporal regularization.
    """
    if not frames or not people or fps <= 0 or not np.isfinite(fps):
        raise ValueError("Contact solving requires frames, actors and a positive tick rate")
    heights = np.array([p["height"] for p in sorted(people, key=lambda p: p["pid"])])
    joints, ball, feet, air, cut = (np.stack([f[k] for f in frames]) for k in
                                    ("joints", "ball_pos", "foot_contact", "airborne", "cut"))
    pose = joints.astype(float)
    owner = np.array([f["ball_holder"] if f["ball_state"] == "held" else -1 for f in frames])
    owner = owner[:, None] == np.arange(len(people))
    for event in events:
        if event["type"] in ("shot", "pass", "free_throw") and 0 <= event["tick"] < len(frames):
            player = event.get("player")
            if player is None or owner[event["tick"], player]:
                owner[event["tick"]] = False
    contacts = None
    if "hand_contact" in frames[0]:
        contacts = np.stack([f["hand_contact"] for f in frames])
        owner = contacts.any(axis=2)
    metrics = (ball, court.ball_radius, owner, feet, air, cut, heights, fps, contacts)
    before = _metrics(pose, *metrics)
    planted = feet & ~air[..., None]
    for run in np.split(np.arange(len(pose)), np.flatnonzero(cut[1:])+1):
        pose[run] = _window(pose[run], ball[run], court.ball_radius, owner[run], planted[run], heights, fps,
                            None if contacts is None else contacts[run])
    joints[:] = pose
    after = _metrics(joints.astype(float), *metrics)
    for frame, sample in zip(frames, joints):
        frame["joints"] = sample
    return {"before": before, "after": after}
