"""Free-hand performances on the realized possession, before camera sampling."""
from __future__ import annotations

import numpy as np

from .anatomy import UP, Rig, norm, smooth, unit
from .body import _articulated_arm
from .posture import hinge
from .timeline import HZ, J, rng


def _frame(p):
    axis = unit(p[:, J["l_hip"]] - p[:, J["r_hip"]])
    return axis, np.cross(axis, UP)


def _arm(p, rig, side, destination, amount):
    """Sweep past the front of the shoulder when moving from low to high."""
    s, e, w, h = (J[f"{side}_{name}"] for name in ("shoulder", "elbow", "wrist", "hand"))
    shoulder = p[:, s]
    across, front = _frame(p)
    outward = across if side == "l" else -across
    u = amount[:, None]
    old = p[:, h] - shoulder
    new = destination - shoulder
    # A linear blend between opposing directions collapses the arm through
    # the shoulder. Travel around its outside with a slightly bent elbow.
    bend = np.maximum(0., -(unit(new)*unit(old)).sum(axis=1, keepdims=True))
    radial = old*(1-u)+new*u + 1.45*u*(1-u)*bend*(front+.26*outward)
    direction = unit(radial, front)
    reach = (1-u)*norm(old)[:, None]+u*norm(new)[:, None]-.22*u*(1-u)
    target = shoulder + reach*direction
    pole = np.cross(across, direction) + .48*outward
    angle = np.sum(unit(p[:, w]-p[:, e])*unit(p[:, h]-p[:, w]), axis=1)
    flex = np.degrees(np.arccos(np.clip(angle, -1., 1.)))
    solved = _articulated_arm(shoulder, target, pole, rig.arm, flex*(1.-amount)+9.*amount)
    for joint, track in zip((e, w, h), solved):
        p[:, joint] = track


def _available(r, actor, start, end):
    a, b = max(0, start-25), min(len(r), end+26)
    if r.hands[a:b, actor].any() or np.any(r.owner[a:b] == actor):
        return False
    if any(a <= t < b for t in r.meta["cuts"]):
        return False
    for event in r.events:
        if event["actor"] != actor:
            continue
        if event["type"] in ("screen", "contest", "block", "action", "takeoff", "land"):
            if event["tick"] <= b and event.get("end_tick", event["tick"])+24 >= a:
                return False
    return True


def _commit(r, actor, start, pose, kind, **info):
    """Reject a cue that would clip a player, intersect the ball or snap a joint."""
    stop = start+len(pose)
    span = slice(start, stop)
    arms = pose[:, [J["l_hand"], J["r_hand"], J["l_elbow"], J["r_elbow"]]]
    if norm(np.diff(arms, axis=0)).max()*HZ > 13.:
        return False
    if norm(arms-r.ball[span, None]).min() < r.meta["ball_radius"]+.075:
        return False
    nearby = r.joints[span, :10][:, np.arange(10) != actor]
    obstacles = nearby[:, :, [J["head"], J["chest"]]].reshape((len(pose), -1, 3))
    if norm(arms[:, :, None]-obstacles[:, None]).min() < .24:
        return False
    r.joints[span, actor] = pose
    r.events.append(dict(type="action", kind=kind, actor=actor, tick=start,
                         end_tick=stop-1, **info))
    return True


def _call(r, event):
    actor, passer = event.get("target", -1), event["actor"]
    if not (0 <= actor < 10 and 0 <= passer < 10 and actor%2 == passer%2):
        return
    if event.get("inbound") or event.get("kind") in ("handoff", "lob", "jump_ball"):
        return
    send = event["tick"]
    stream = rng(r.meta["seed"], f"show:{actor}:{send}")
    duration = int(stream.integers(94, 116))
    start = max(0, send-duration)
    if send-start < 80 or not _available(r, actor, start, send):
        return
    span = slice(start, send+1)
    # An open teammate shows the hand on the side away from the marker.
    xy = r.joints[span, :, J["pelvis"], :2]
    opponents = xy[:, 1-actor%2:10:2]
    space = norm(opponents - xy[:, actor, None])
    if np.median(space.min(axis=1)) < 1.4 or norm(xy[-1, actor]-xy[-1, passer]) < 3.:
        return
    pose = r.joints[span, actor].copy()
    across, front = _frame(pose)
    toward = unit(xy[:, passer]-xy[:, actor], [1., 0.])
    if np.median((front[:, :2]*toward).sum(axis=1)) < .12:
        return
    k = len(pose)//2
    mark = opponents[k, space[k].argmin()]
    sign = 1 if (mark-xy[k, actor]) @ across[k, :2] < 0 else -1
    side = "l" if sign > 0 else "r"
    rig = Rig(r.actors[actor]["height"])
    u = np.linspace(0., 1., len(pose))
    envelope = smooth(u/.39)*smooth((1.-u)/.36)
    wave = .12+.056*np.sin(4*np.pi*u)
    goal = pose[:, J[side+"_shoulder"]] + rig.height*(
        .305*UP+.112*front+wave[:, None]*sign*across)
    _arm(pose, rig, side, goal, envelope)
    _commit(r, actor, start, pose, "call_for_ball", target=passer,
            hand="left" if side == "l" else "right", pass_tick=send)


def _box(r, start, end, guard, threat):
    """Brace only if the slide really puts the defender inside the cutter."""
    end = min(len(r)-1, end)
    if end-start < 66 or not _available(r, guard, start, end):
        return
    span = slice(start, end+1)
    pose = r.joints[span, guard].copy()
    hips = pose[:, J["pelvis"]]
    opponent = r.joints[span, threat, J["pelvis"]]
    axis, front = _frame(pose)
    lane = hips-opponent
    basket = np.array(r.meta["rim"][:2]) * (1-2*(threat%2))
    inside = ((basket-hips[:, :2])*lane[:, :2]).sum(axis=1)
    gap = norm(lane[:, :2])
    blocking = ((gap < 1.38) & (inside > 0.) & ((front*lane).sum(axis=1) > .54)
                & r.feet[span, guard].any(axis=1))
    if blocking.sum() < 24:
        return
    t = np.arange(len(pose))
    weight = smooth(t/31.)*smooth((len(pose)-1-t)/29.)
    # Lean into the stance and frame both sides of the rebounding lane.
    # A lower, slightly trailing palm leaves the opponent's neck clear.
    hinge(pose, front, .09*weight)
    rig = Rig(r.actors[guard]["height"])
    for side, sign in (("l", 1), ("r", -1)):
        shoulder = pose[:, J[side+"_shoulder"]]
        goal = shoulder + rig.height*(.27*sign*axis-.07*front-.14*UP)
        _arm(pose, rig, side, goal, weight)
    _commit(r, guard, start, pose, "box_out", target=threat, inside_ticks=int(blocking.sum()))


def apply(r, boxouts=()):
    """Reserve cues in event order, keeping all existing ball contacts."""
    for box in boxouts:
        _box(r, *box)
    for event in tuple(r.events):
        if event["type"] == "pass":
            _call(r, event)
    r.events.sort(key=lambda e: e["tick"])
    return r
