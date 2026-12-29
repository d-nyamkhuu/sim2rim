"""Additional screens on final posed motion, in metres and radians internally.

Input is one continuous player track, possibly containing hard cuts. Results
are [time, side, rule], left then right. NaN means the rule was inapplicable.
Limits are animation review thresholds, not human injury or medical limits.
"""

import itertools
from typing import NamedTuple

import numpy as np

from sim2rim.core.skeleton import J
from sim2rim.render import rig_pose as rp


class Rule(NamedTuple):
    group: str
    limit: float
    unit: str
    description: str


RULES = {
    "elbow_flex": Rule("elbow", 150, "deg", "Upper arm to forearm angle"),
    "elbow_lead": Rule("elbow", 20, "mm", "Elbow ahead of wrist on a low two-hand grip"),
    "elbow_flare": Rule("elbow", 65, "deg", "Upper arm out to the side on a low two-hand grip"),
    "wrist_bend": Rule("wrist", 55, "deg", "Hand to forearm angle"),
    "wrist_side": Rule("wrist", 32, "deg", "Sideways deviation of the hand"),
    "wrist_twist": Rule("wrist", 45, "deg", "Axial roll of the hand relative to the posed forearm"),
    "arm_twist": Rule(
        "wrist", 95, "deg", "Thumb roll about forearm with elbow flexed at least 25 degrees"
    ),
    "finger_extension": Rule("finger", 15, "deg", "Largest backward bend at a non-thumb finger joint"),
    "finger_curl": Rule("finger", 100, "deg", "Largest individual finger joint bend including thumb"),
    "finger_spread": Rule("finger", 50, "deg", "Index-to-little-finger fan in the palm plane"),
    "weak_grip": Rule("finger", 38, "mm", "Second-nearest digit centreline gap during a sustained grip"),
    "palms_apart": Rule(
        "palm", 35, "deg", "Departure from opposing normals during close, symmetric gestures"
    ),
    "palms_crossed": Rule("palm", 0, "mm", "Reversed wrist order during a close symmetrical gesture"),
    "palm_approach": Rule("palm", 75, "deg", "Palm angle before visible ball contact within 90 mm"),
    "palm_free": Rule("palm", 110, "deg", "Free palm points out when relaxed arm hangs alongside torso"),
    "hand_jersey": Rule("body", 0, "pairs", "Hand polygons intersecting fitted jersey"),
    "hand_shorts": Rule("body", 0, "pairs", "Hand polygons intersecting fitted shorts"),
    "arm_trunk": Rule("body", 12, "mm", "Arm against trunk proxy"),
    "arm_leg": Rule("body", 12, "mm", "Arm or palm against either leg proxy"),
    "arm_head": Rule("body", 10, "mm", "Upper arm or elbow against head proxy"),
    "player_contact": Rule(
        "body", 20, "mm", "Posed body against another recorded skeleton proxy, once per frame"
    ),
    "limbs": Rule("body", 12, "mm", "Opposite arms or legs overlapping, once per frame"),
    "ball_body": Rule("body", 10, "mm", "Ball against head, trunk or legs, once per frame"),
    "elbow_speed": Rule("transition", 8, "m/s", "Elbow speed relative to shoulder"),
    "elbow_reversal": Rule("transition", 5, "m/s", "Velocity change as elbow reverses direction"),
    "transition_snap": Rule(
        "transition", 5, "m/s", "Wrist velocity change within 100 ms of action or possession change"
    ),
    "shoulder_stretch": Rule("shoulder", 12, "percent", "Arm length increase relative to rest"),
    "shoulder_hike": Rule("shoulder", 55, "mm", "Shoulder raised relative to neck and rest skeleton"),
    "shoulder_roll": Rule("shoulder", 65, "deg", "Upper arm axial rotation in chest space per frame"),
    "support_offset": Rule(
        "balance", 0.10, "heights", "Quiet stance mass proxy outside support segment"
    ),
    "landing_stiff": Rule(
        "balance", 155, "deg", "Smallest knee opening within 130 ms of landing after flight"
    ),
    "plant_slide": Rule("foot", 0.45, "m/s", "Sliding sole contact over consecutive planted intervals"),
    "sole_depth": Rule("foot", 2, "mm", "Seated shoe below floor"),
    "foot_float": Rule("foot", 22, "mm", "Both feet off floor in a sustained quiet stance"),
    "swept_ball": Rule("between", 1, "mm", "Swept vertex enters ball between two clear poses"),
    "swept_limbs": Rule("between", 12, "mm", "Opposite limbs overlap between clear poses"),
    "swept_head": Rule("between", 5, "mm", "Hand vertices enter head proxy between clear poses"),
    "swept_rim": Rule(
        "between", 1, "mm", "Hand vertex within rim tube at a subdivision between clear poses"
    ),
}


def dot(a, b):
    return np.einsum("...i,...i->...", a, b)


def degrees(a, b):
    return np.degrees(np.arccos(np.clip(dot(a, b), -1.0, 1.0)))


def consecutive(mask, links):
    """Keep frames belonging to a run of at least two samples in one cut."""
    ok = links & mask[1:] & mask[:-1]
    return np.r_[False, ok] | np.r_[ok, False]


def window(mask, links, n, *, future_only=False):
    out = mask.copy()
    for _ in range(n):
        prev = out.copy()
        out[:-1] |= links & prev[1:]
        if not future_only:
            out[1:] |= links & prev[:-1]
    return out


def swept_depth(relative, radius, valid):
    """Maximum interior depth under linear motion, excluding endpoint collisions.

    All points of a shape must clear at both ends. Return at the second
    frame of the interval. Radius can be scalar or one per pair of points.
    """
    result = np.full(len(relative), np.nan)
    d2 = dot(relative, relative)
    clear = np.all(d2 >= np.square(radius), axis=1)
    i = np.flatnonzero(valid & clear[:-1] & clear[1:])
    if len(i):
        start = relative[i]
        travel = relative[i + 1] - start
        fraction = np.clip(-dot(start, travel) / np.maximum(dot(travel, travel), 1e-15), 0.0, 1.0)
        closest = start + travel * fraction[..., None]
        depth = radius - np.sqrt(dot(closest, closest))
        result[i + 1] = 1000 * np.maximum(depth.max(1), 0.0)
    return result


def _near_sweep(skin, center, radius, valid):
    # Reject intervals too far to cross even at the maximum vertex speed.
    out = np.full(len(center), np.nan)
    out[1:][valid] = 0.0
    relative = skin - center[:, None]
    lo, hi = relative.min(1), relative.max(1)
    overlap = ((np.minimum(lo[1:], lo[:-1]) < radius) & (np.maximum(hi[1:], hi[:-1]) > -radius)).all(1)
    i = np.flatnonzero(valid & overlap)
    if len(i):
        ids = np.column_stack([i, i + 1]).ravel()
        out[i + 1] = swept_depth(relative[ids], radius, np.arange(len(ids) - 1) % 2 == 0)[1::2]
    return out


def _rim(skin, wrist, court, links):
    depth = np.full(len(wrist), np.nan)
    depth[1:][links] = 0.0
    hoop = np.where(wrist[:, :1] > 0, court.rim_center(1), court.rim_center(-1))
    near = np.linalg.norm(wrist - hoop, axis=1) < 0.85
    i = np.flatnonzero(links & (near[:-1] | near[1:]))
    if len(i):

        def gap(x):
            radial = np.hypot(x[..., 0], x[..., 1]) - court.rim_radius - court.rim_tube
            return np.hypot(radial, x[..., 2]).min(1) - court.rim_tube

        p = skin[i] - hoop[i, None]
        v = skin[i + 1] - skin[i]
        clear = (gap(p) >= 0) & (gap(p + v) >= 0)
        minimum = np.minimum.reduce([gap(p + a * v) for a in np.arange(1, 8) / 8])
        depth[i + 1] = np.where(clear, np.maximum(-minimum, 0.0) * 1000, np.nan)
    return depth


def _chain(start, end, radii):
    f = np.linspace(0.0, 1.0, len(radii))[None, :, None]
    return start[:, None] + f * (end - start)[:, None], np.asarray(radii)


def _combine(*shapes):
    return np.concatenate([p for p, _ in shapes], 1), np.concatenate([r for _, r in shapes])


def _pairs(a, b, height):
    u, r = a
    v, s = b
    rel = u[:, :, None] - v[:, None]
    return rel.reshape(len(u), -1, 3), height * (r[:, None] + s).ravel()


def _depth(relative, radii):
    return 1000 * np.maximum((radii - np.sqrt(dot(relative, relative))).max(1), 0.0)


def _fingers(bones, tf, wrist, palm, ball, side):
    # The final bone deltas include the rest curl. Measure joint angles
    # from the posed phalanges rather than from animation curve values.
    extension, bend, gap, rays = [], [], [], []
    for digit in rp.FINGERS:
        names = [f"{digit}{i:02d}_{side}" for i in (1, 2, 3)]
        dirs = [tf[n][0] @ np.asarray(bones[n].matrix_local)[:3, 1] for n in names]
        pts = [tf[n][1] for n in names]
        pts.append(pts[-1] + dirs[-1] * bones[names[-1]].length)
        gap.append(np.min(np.linalg.norm(np.stack(pts, 1) + (wrist - ball)[:, None], axis=-1), 1))
        for a, b in itertools.pairwise(dirs):
            bend.append(degrees(a, b))
            if digit != "thumb_":
                tangent = rp.normalized(palm - dot(a, palm)[:, None] * a)
                extension.append(-np.degrees(np.arctan2(dot(b, tangent), dot(a, b))))
        if digit in ("index_", "pinky_"):
            rays.append(rp.normalized(dirs[0] - dot(dirs[0], palm)[:, None] * palm))
    return (
        np.maximum.reduce(extension),
        np.maximum.reduce(bend),
        degrees(*rays),
        np.partition(np.stack(gap), 1, axis=0)[1],
    )


def sustained(mask, links, minimum):
    """Retain every frame of a qualifying run, without bridging cuts."""
    starts = np.flatnonzero(mask & ~np.r_[False, mask[:-1] & links])
    ends = np.flatnonzero(mask & ~np.r_[mask[1:] & links, False]) + 1
    keep = ends - starts >= minimum
    out = np.zeros(len(mask) + 1, int)
    out[starts[keep]] += 1
    out[ends[keep]] -= 1
    return np.cumsum(out[:-1]) > 0


def _other_players(shape, height, players, heights, pid):
    """Broad-phase neighbour test, then opposing skeleton sphere chains."""
    xyz, radii = shape
    result = np.zeros(len(xyz))
    pelvis = players[:, :, J["pelvis"]]
    for other in range(players.shape[1]):
        if other == pid:
            continue
        h = heights[other]
        d = np.linalg.norm(pelvis[:, pid] - pelvis[:, other], axis=1)
        i = np.flatnonzero((d < 0.55 * (height + h)) & (h > 0))
        if not len(i):
            continue
        p = players[i, other]
        parts = [
            _chain(p[:, J["pelvis"]], p[:, J["neck"]], [0.07, 0.073, 0.073, 0.07, 0.05]),
            (p[:, J["head"], None], np.array([0.061])),
        ]
        for s in "lr":
            for a, b, r in (
                ("shoulder", "elbow", 0.025),
                ("elbow", "hand", 0.02),
                ("hip", "knee", 0.039),
                ("knee", "ankle", 0.023),
            ):
                parts.append(_chain(p[:, J[s + "_" + a]], p[:, J[s + "_" + b]], [r] * 4))
        v, r = _combine(*parts)
        # Keep the two independent player scales.
        displacement = xyz[i, :, None] - v[:, None]
        depth = radii[:, None] * height + r * h - np.sqrt(dot(displacement, displacement))
        result[i] = np.maximum(result[i], depth.max((1, 2)) * 1000)
    return result


def _quiet(point, fps, links):
    v = np.linalg.norm(np.diff(point, axis=0), axis=1) * fps
    slow = (v < 0.45) & links
    return np.r_[False, slow] & np.r_[slow, False]


def _feet(sol, shoes, fps, links, height, put):
    ground = {s: shoes[s][:, :, 2].min(1) for s in "lr"}
    pelvis = sol["pelvis"][1]
    quiet = _quiet(pelvis, fps, links)
    floor = np.minimum(ground["l"], ground["r"])
    # A coarse mass proxy. Evaluate the support segment only in quiet
    # double stance, not in a run, jump or single-support pivot.
    mass = 0.40 * pelvis + 0.22 * sol["spine_03"][1] + 0.08 * sol["head"][1]
    anchors = []
    flight = consecutive(floor > 0.045, links)
    for side in "lr":
        sole = shoes[side]
        _, hip, knee = sol["thigh_" + side]
        ankle = sol["foot_" + side][1]
        mass += 0.10 * knee + 0.05 * ankle
        low = sole[:, :, 2] < 0.013
        anchors.append((sole[:, :, :2] * low[:, :, None]).sum(1) / np.maximum(low.sum(1)[:, None], 1))
        shared = low[1:] & low[:-1]
        speed = np.linalg.norm(np.diff(sole[:, :, :2], axis=0), axis=-1) * fps
        drift = np.min(np.where(shared, speed, np.inf), axis=1)
        stable = links & (shared.sum(1) >= 3)
        # Track material points and allow the shoe to roll about a toe.
        slide = np.full(len(sole), np.nan)
        slide[2:] = np.where(stable[:-1] & stable[1:], np.minimum(drift[:-1], drift[1:]), np.nan)
        put("plant_slide", side, slide)
        put("sole_depth", side, -1000 * ground[side])
        landing = np.r_[False, links & (ground[side][1:] < 0.013) & (floor[:-1] >= 0.013)]
        landing &= window(flight[::-1], links[::-1], round(0.12 * fps), future_only=True)[::-1]
        opening = degrees(rp.normalized(hip - knee), rp.normalized(ankle - knee))
        for _ in range(round(0.13 * fps)):
            opening[:-1] = np.where(links, np.minimum(opening[:-1], opening[1:]), opening[:-1])
        put("landing_stiff", side, opening, landing)
    a, b = anchors
    span = b - a
    t = np.clip(dot(mass[:, :2] - a, span) / np.maximum(dot(span, span), 1e-9), 0.0, 1.0)
    distance = np.linalg.norm(mass[:, :2] - a - t[:, None] * span, axis=1)
    put("support_offset", "l", distance / height, quiet & (np.maximum(ground["l"], ground["r"]) < 0.013))
    put(
        "foot_float",
        "l",
        1000 * floor,
        sustained(quiet & (floor > 0.013), links, max(3, round(0.25 * fps))),
    )


def interpolated_depths(sol, rest, bones, curves, mesh, court, ball, cuts, height, side):
    """Sample the generated fractional keys and independently check the skin.

    Frame and side eligibility (cuts, live ball and clear endpoints) still
    come from the original linear screen in measure(). Depth is millimetres.
    """
    result = {k: np.zeros(len(ball)) for k in ("swept_head", "swept_rim", "swept_ball")}
    up = rp.normalized(sol["neck_01"][1] - sol["pelvis"][1])
    front = rp.normalized(np.cross(sol["upperarm_l"][1] - sol["upperarm_r"][1], up))
    head = sol["head"][1] + height * (0.016 * up + 0.012 * front)

    def sample(t, u, points):
        for rule, center, radius in (
            ("swept_ball", ball, court.ball_radius),
            ("swept_head", head, 0.061 * height),
        ):
            origin = (1.0 - u[:, None]) * center[t] + u[:, None] * center[t + 1]
            relative = points - origin[:, None]
            distance = np.sqrt(dot(relative, relative).min(1))
            np.maximum.at(result[rule], t + 1, 1000 * (radius - distance))
        hoop = np.where(points[:, 0, :1] > 0, court.rim_center(1), court.rim_center(-1))
        near = np.flatnonzero(np.linalg.norm(points[:, 0] - hoop, axis=1) < 0.75)
        if len(near):
            x, y, z = np.moveaxis(points[near] - hoop[near, None], -1, 0)
            radial = np.hypot(x, y) - court.rim_radius - court.rim_tube
            gap = np.hypot(radial, z).min(1) - court.rim_tube
            np.maximum.at(result["swept_rim"], t[near] + 1, -1000 * gap)

    rp.arm_inbetweens(sol, rest, bones, curves, mesh, court, ball, cuts, height, side, sample=sample)
    return result


def measure(
    sol,
    rest,
    bones,
    hands,
    shoes,
    cloth,
    *,
    joints,
    ball,
    live,
    actions,
    holder,
    cuts,
    fps,
    height,
    court,
    roster=None,
    subframes=None,
    return_shape=False,
):
    """Return raw metrics. Frame t owns any incoming interval ending at t.

    hands[side] holds the legacy metrics, the final skin vertices and
    _hand_transforms output. Contact is the legacy possession + 18 cm test.
    live excludes placeholder ball coordinates in isolated movements.
    With return_shape, also return the seated body used for player contact
    so another roster can be checked without posing this player again.
    """
    n = len(ball)
    links = ~np.asarray(cuts, bool)[1:]
    ball_links = links & live[1:] & live[:-1]
    result = {name: np.full((n, 2), np.nan) for name in RULES}

    def put(key, side, values, mask=None):
        result[key][:, "lr".index(side)] = values if mask is None else np.where(mask, values, np.nan)

    for key in ("hand_jersey", "hand_shorts"):
        result[key][:] = cloth[key]
    _feet(sol, shoes, fps, links, height, put)
    shoulders = [sol["upperarm_" + s][1] for s in "lr"]
    center = sum(shoulders) * 0.5
    up = rp.normalized(joints[:, J["neck"]] - joints[:, J["chest"]])
    chest = rp.bone_frame(up, shoulders[0] - shoulders[1])
    lateral, ahead = chest[:, :, 0], chest[:, :, 2]
    wrists = [sol["hand_" + s][1] for s in "lr"]
    contacts = {s: hands[s][0][:, 8].astype(bool) for s in "lr"}
    double = contacts["l"] & contacts["r"]
    low = double & (dot(ball - center, up) < -0.05 * height) & (dot(ball - center, ahead) > 0.0)
    mid = sum(wrists) * 0.5
    pair = (
        ~contacts["l"]
        & ~contacts["r"]
        & (np.linalg.norm(wrists[0] - wrists[1], axis=1) < 0.07 * height)
        & (dot(mid - center, ahead) > 0.09 * height)
        & (np.abs(dot(wrists[0] - wrists[1], up)) < 0.025 * height)
        & (~live | (np.linalg.norm(mid - ball, axis=1) > court.ball_radius + 0.22))
    )
    changes = (actions[1:] != actions[:-1]) | (holder[1:] != holder[:-1])
    transition = window(np.r_[False, changes & links], links, round(fps * 0.1))
    # Sample non-adjacent limb centre lines with conservative, height-scaled
    # spheres. These depths rank candidates, not measured skin penetration.
    trunk = _chain(sol["pelvis"][1], center, [0.072, 0.073, 0.069, 0.072, 0.076, 0.07])
    head = sol["head"][1] + height * (0.016 * up + 0.012 * ahead)
    arms, legs = [], []
    normals = []
    for side, sign in (("l", 1.0), ("r", -1.0)):
        name, fore = "hand_" + side, "lowerarm_" + side
        rotation, wrist, _ = sol[name]
        U, sh, elbow = sol["upperarm_" + side]
        F = sol[fore][0]
        metric, skin, tf = hands[side]
        contact = contacts[side]
        offset = rest[name][1]
        forward = rp.normalized(np.asarray(bones["middle_01_" + side].head_local) - offset)
        across = rp.normalized(
            np.asarray(bones["index_01_" + side].head_local)
            - np.asarray(bones["pinky_01_" + side].head_local)
        )
        palm = sign * rp.normalized(np.cross(forward, across))
        if palm @ (np.asarray(bones["thumb_01_" + side].head_local) - offset) < 0:
            palm = -palm
        D = rotation @ rest[name][0].T
        normal, finger = D @ palm, D @ forward
        arm, axis = rp.normalized(elbow - sh), rp.normalized(wrist - elbow)
        flex = degrees(arm, axis)
        put("elbow_flex", side, flex)
        put("elbow_lead", side, 1000 * dot(elbow - wrist, ahead), low)
        put("elbow_flare", side, np.degrees(np.arcsin(dot(arm, sign * lateral).clip(-1, 1))), low)
        put("wrist_bend", side, degrees(axis, finger))
        radial = rp.normalized(np.cross(normal, finger))
        put("wrist_side", side, np.degrees(np.abs(np.arctan2(dot(radial, axis), dot(finger, axis)))))
        # Remove the swing of the wrist before measuring axial rotation.
        neutral = F @ rest[fore][0].T
        swing = rp.swing_between(finger, neutral @ forward)
        put("wrist_twist", side, degrees(np.einsum("tij,tj->ti", swing, normal), neutral @ palm))
        tw, _, _ = rp.forearm_twist(D, across, sh, elbow, wrist, -sign)
        put("arm_twist", side, np.abs(np.degrees(tw)), flex >= 25)
        ext, bend, spread, second = _fingers(bones, tf, wrist, normal, ball, side)
        put("finger_extension", side, ext)
        put("finger_curl", side, bend)
        put("finger_spread", side, spread)
        put("weak_grip", side, 1000 * (second - court.ball_radius), consecutive(contact, links))
        normals.append(normal)
        approach = window(contact, links, round(0.15 * fps), future_only=True) & ~contact
        put(
            "palm_approach",
            side,
            degrees(normal, rp.normalized(ball - wrist - 0.07 * finger)),
            approach & live & (metric[:, 7] <= 90),
        )
        hanging = (
            ~contact & (dot(axis, up) < -0.8) & (dot(arm, up) < -0.75) & _quiet(wrist - sh, fps, links)
        )
        put("palm_free", side, degrees(normal, -sign * lateral), hanging)
        velocity = np.diff(elbow - sh, axis=0) * fps
        put("elbow_speed", side, np.r_[np.nan, np.linalg.norm(velocity, axis=1)], np.r_[False, links])
        if n >= 3:
            valid = links[:-1] & links[1:]
            reversal = dot(velocity[1:], velocity[:-1]) < 0
            put(
                "elbow_reversal",
                side,
                np.r_[np.nan, np.nan, np.linalg.norm(np.diff(velocity, axis=0), axis=1)],
                np.r_[False, False, valid & reversal],
            )
            put("transition_snap", side, metric[:, 4], transition & np.r_[False, False, valid])
        length = np.linalg.norm(sh - elbow, axis=1) + np.linalg.norm(elbow - wrist, axis=1)
        put("shoulder_stretch", side, 100 * (length / (rest["upperarm_" + side][2] + rest[fore][2]) - 1))
        hike = dot(sh - sol["neck_01"][1], up) - (rest["upperarm_" + side][1] - rest["neck_01"][1])[2]
        put("shoulder_hike", side, 1000 * hike)
        local = chest.transpose(0, 2, 1) @ U
        if n > 1:
            swing = rp.swing_between(local[:-1, :, 1], local[1:, :, 1])
            moved = np.einsum("tij,tj->ti", swing, local[:-1, :, 0])
            put(
                "shoulder_roll",
                side,
                np.r_[np.nan, degrees(moved, local[1:, :, 0])],
                np.r_[False, links],
            )
        put("swept_ball", side, _near_sweep(skin, ball, court.ball_radius, ball_links))
        put("swept_head", side, _near_sweep(skin, head, 0.061 * height, links))
        if np.any(live):
            put("swept_rim", side, _rim(skin, wrist, court, links))
        hand = wrist + 0.08 * finger
        lower = _chain(elbow, hand, [0.023, 0.025, 0.023, 0.019, 0.016, 0.018])
        arms.append(_combine(_chain(sh + 0.35 * (elbow - sh), elbow, [0.026, 0.025, 0.024]), lower))
        put("arm_trunk", side, _depth(*_pairs(arms[-1], trunk, height)))
        points, radii = arms[-1]
        put("arm_head", side, _depth(points[:, :6] - head[:, None], height * (radii[:6] + 0.061)))
        _, hip, knee = sol["thigh_" + side]
        ankle = sol["foot_" + side][1]
        legs.append(
            _combine(
                _chain(hip + 0.35 * (knee - hip), knee, [0.042, 0.039, 0.034, 0.028]),
                _chain(knee, ankle, [0.028, 0.026, 0.023, 0.018]),
                _chain(ankle, sol["ball_" + side][2], [0.021, 0.022, 0.018]),
            )
        )
    put("palms_apart", "l", degrees(normals[0], -normals[1]), pair)
    put("palms_crossed", "l", 1000 * dot(wrists[1] - wrists[0], lateral), pair)
    both = _combine(*legs)
    for side, arm_shape in zip("lr", arms):
        put("arm_leg", side, _depth(*_pairs(arm_shape, both, height)))
    pairs = [_pairs(*parts, height) for parts in (arms, legs)]
    put("limbs", "l", np.maximum.reduce([_depth(*p) for p in pairs]))
    put("swept_limbs", "l", np.fmax.reduce([swept_depth(*p, links) for p in pairs]))
    body, radii = _combine(trunk, both, (head[:, None], np.array([0.061])))
    put("ball_body", "l", _depth(body - ball[:, None], radii * height + court.ball_radius), live)
    if return_shape or roster is not None:
        whole = _combine((body, radii), *arms)
    if roster is not None:
        put("player_contact", "l", _other_players(whole, height, *roster))
    if subframes is not None:
        for col, side in enumerate("lr"):
            for key, depths in subframes[side].items():
                selected = np.isfinite(result[key][:, col])
                result[key][selected, col] = depths[selected]
    values = np.stack(list(result.values()), axis=-1)
    if np.isinf(values).any():
        raise ValueError("nonfinite audit measurement")
    values = values.astype(np.float32)
    return (values, whole) if return_shape else values
