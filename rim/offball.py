"""Free-hand performances on the realized possession, before camera sampling."""
from __future__ import annotations

import numpy as np

from .anatomy import UP, Rig, norm, smooth, unit
from .body import _articulated_arm
from .gait import blur
from .posture import hinge
from .timeline import HZ, J, rng


def _frame(p):
    axis = unit(p[:, J["l_hip"]] - p[:, J["r_hip"]])
    return axis, np.cross(axis, UP)


def _arm(p, rig, side, destination, amount, *, returning=False):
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
    if returning:
        # On the retreat, the upward gesture can end against a fast
        # backswing. Ease the palm through that turn before solving
        # the elbow, preserving the exact run cycle at both ends.
        t = np.arange(len(p))
        blend = smooth(t/10)*smooth((len(p)-1-t)/10)
        target += blend[:, None]*(blur(target, 36)-target)
        direction = unit(target-shoulder, front)
    # Carry the source elbow plane through the transitions too. Palm
    # positions alone leave a whole circle of possible elbow positions.
    source = p[:, e]-shoulder
    axis = unit(old)
    normal = unit(source-axis*(source*axis).sum(axis=1, keepdims=True), outward)
    pole = (1.-u)*normal + u*(np.cross(across, direction) + .48*outward)
    angle = np.sum(unit(p[:, w]-p[:, e])*unit(p[:, h]-p[:, w]), axis=1)
    flex = np.degrees(np.arccos(np.clip(angle, -1., 1.)))
    solved = _articulated_arm(shoulder, target, pole, rig.arm, flex*(1.-amount)+9.*amount)
    for joint, track in zip((e, w, h), solved):
        p[:, joint] = np.where(u > 0., track, p[:, joint])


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
    joints = [J[side+"_"+joint] for side in "lr" for joint in ("elbow", "wrist", "hand")]
    arms = pose[:, joints]
    before = r.joints[max(start-1, 0):start, actor][:, joints]
    after = r.joints[stop:stop+1, actor][:, joints]
    if norm(np.diff(np.concatenate((before, arms, after)), axis=0)).max()*HZ > 13.:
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
    # Recover the arms when the opponent gets around the seal, instead
    # of reaching across a cutter who is already beside the defender.
    stop = int(np.flatnonzero(blocking)[-1])+19
    pose, axis, front = pose[:stop], axis[:stop], front[:stop]
    if len(pose) < 66:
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


def _applaud(r, actor, start, gap, scorer):
    # Open, close twice at chest height, then return to the run cycle.
    end = start + 2*gap + 40
    if end >= len(r) or not _available(r, actor, start, end):
        return False
    pose = r.joints[start:end+1, actor].copy()
    axis, front = _frame(pose)
    rig = Rig(r.actors[actor]["height"])
    t = np.arange(len(pose))
    weight = smooth(t/32.)*smooth((len(pose)-1-t)/33.)
    separation = .031+.21*np.sin(np.pi*(t-37)/gap)**2
    center = pose[:, J["chest"]] + rig.height*(.222*front + .032*UP)
    for side, sign in (("l", 1), ("r", -1)):
        _arm(pose, rig, side, center+sign*separation[:, None]*axis, weight)
    palms = norm(pose[:, J["l_hand"]]-pose[:, J["r_hand"]])
    if palms[[37, 37+gap]].max() > .073:
        return False
    return _commit(r, actor, start, pose, "clap", target=scorer,
                   contacts=[start+37, start+37+gap])


def _react(r, score):
    scorer, tick = score["actor"], score["tick"]
    if score.get("points", 0) < 2 or scorer not in range(10):
        return
    stream = rng(r.meta["seed"], f"reaction:{scorer}:{tick}")
    start = tick + int(stream.integers(16, 25))
    if start >= len(r):
        return
    # A teammate applauds from space, leaving the retrieval lane clear.
    mates = [p for p in range(scorer%2, 10, 2) if p != scorer]
    xy = r.joints[start, :10, J["pelvis"], :2]
    speed = norm(xy-r.joints[start-12, :10, J["pelvis"], :2])*HZ/12
    for mate in sorted(mates, key=lambda p: speed[p]):
        if speed[mate] < 4.9 and _applaud(r, mate, start, int(stream.integers(32, 44)), scorer):
            break

    # Do not start an arm swing before a shooter's feet return to the floor.
    landed = np.flatnonzero(r.feet[start:, scorer].any(axis=1))
    if not len(landed):
        return
    start += int(landed[0])
    # Allow the shooter to land, lower their arms and regain balance.
    # Include recent completed jumps for finishes at the rim.
    for e in r.events:
        if e["actor"] == scorer and e["type"] == "land" and tick-48 <= e["tick"] <= start+8:
            start = max(start, e["tick"]+50)
    both = score["points"] == 3 or score.get("kind") in ("dunk", "alley_oop_dunk")
    length = int(stream.integers(112, 133) if both else stream.integers(104, 117))
    if start+length > len(r) or not _available(r, scorer, start, start+length-1):
        return
    pose = r.joints[start:start+length, scorer].copy()
    rig = Rig(r.actors[scorer]["height"])
    axis, front = _frame(pose)
    u = np.linspace(0., 1., length)
    weight = smooth(u/.42)*smooth((1.-u)/.39)
    for side, sign in (("l", 1), ("r", -1)):
        if not both and r.actors[scorer]["left_handed"] != (side == "l"):
            continue
        if both:
            width = .172+.022*np.sin(4.*np.pi*u)
            lift = .30+.012*np.cos(6.*np.pi*u)
        else:
            width = np.full(length, .092)
            # Drive up, snap the elbow down and recover before retreating.
            lift = .31-.225*smooth((u-.41)/.19)
        goal = pose[:, J[side+"_shoulder"]] + rig.height*(
            .088*front+width[:, None]*sign*axis+lift[:, None]*UP)
        _arm(pose, rig, side, goal, weight, returning=both)
    _commit(r, scorer, start, pose, "celebrate" if both else "fist_pump", score_tick=tick)


def apply(r, boxouts=()):
    """Reserve cues in event order, keeping all existing ball contacts."""
    for box in boxouts:
        _box(r, *box)
    for event in tuple(r.events):
        if event["type"] == "pass":
            _call(r, event)
        elif event["type"] == "score":
            _react(r, event)
    r.events.sort(key=lambda e: e["tick"])
    return r
