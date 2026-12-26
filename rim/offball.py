"""Free-hand performances on the realized possession, before camera sampling."""
from __future__ import annotations

import numpy as np

from .anatomy import UP, Rig, norm, smooth, unit
from .body import _articulated_arm
from .gait import blur, runs
from .posture import hinge
from .timeline import HZ, J, Replay, rng


def _frame(p):
    axis = unit(p[:, J["l_hip"]] - p[:, J["r_hip"]])
    return axis, np.cross(axis, UP)


def _arm(p, rig, side, destination, amount, *, returning=False, tucked=False):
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
    goal_pole = -UP-.85*front+.21*outward if tucked else np.cross(across, direction)+.48*outward
    pole = (1.-u)*normal + u*goal_pole
    angle = np.sum(unit(p[:, w]-p[:, e])*unit(p[:, h]-p[:, w]), axis=1)
    flex = np.degrees(np.arccos(np.clip(angle, -1., 1.)))
    solved = _articulated_arm(shoulder, target, pole, rig.arm, flex*(1.-amount)+9.*amount)
    for joint, track in zip((e, w, h), solved):
        p[:, joint] = np.where(u > 0., track, p[:, joint])


def _available(r, actor, start, end, until=None):
    a, b = max(0, start-25), min(len(r.hands), end+26)
    if until is not None:
        b = min(b, until+1)
    if r.hands[a:b, actor].any() or np.any(r.owner[a:b] == actor):
        return False
    if any(a <= t < b for t in r.meta.get("cuts", ())):
        return False
    for event in r.events:
        marked = event.get("paired") and event.get("kind") == "box_out" and event.get("target") == actor
        if event["actor"] != actor and not marked:
            continue
        if event["type"] in ("screen", "contest", "block", "action", "takeoff", "land"):
            if until is not None and event["tick"] > until:
                continue
            if event["tick"] <= b and event.get("end_tick", event["tick"])+24 >= a:
                return False
    return True


def _safe(r, actor, start, pose, partner=None):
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
    nearby = r.joints[span, :10, [J["head"], J["chest"]]].copy()
    if partner is not None:
        other, points = partner
        nearby[:, other] = points[:, [J["head"], J["chest"]]]
    obstacles = nearby[:, np.arange(10) != actor].reshape((len(pose), -1, 3))
    return norm(arms[:, :, None]-obstacles[:, None]).min() >= .24


def _commit(r, actor, start, pose, kind, **info):
    if not _safe(r, actor, start, pose):
        return False
    stop = start+len(pose)
    r.joints[start:stop, actor] = pose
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


def _lean(p, lane, angle, weight):
    """Fold at the hips, letting the eyes keep tracking the rebound."""
    torso = p[:, J["chest"]]-p[:, J["pelvis"]]
    tilt = np.arctan2((torso*lane).sum(1), torso[:, 2])
    head = p[:, J["head"]:J["l_shoulder"]]
    relative = head-p[:, J["neck"], None]
    hinge(p, lane, weight*(angle-tilt))
    head[:] = p[:, J["neck"], None]+relative


def _pressure(p, q, rig, rival, t, gap):
    """Meet the back with the chest. Share the load through the plant."""
    close = np.flatnonzero(gap < .49)
    lane = p[:, J["pelvis"]]-q[:, J["pelvis"]]
    lane[:, 2] = 0.
    lane = unit(lane)
    a, b = close[0], close[-1]
    weight = smooth((t-a+29)/31)*smooth((t[-1]-t)/45)
    cross = np.cross(UP, lane)
    branch = np.copysign(1., (_frame(q)[1][a:b] * cross[a:b]).sum())
    # The outside shoulder leads. Leave the heads on opposite sides.
    offset = ((p[:, J["chest"]]-q[:, J["pelvis"]])*cross).sum(1)
    _lean(q, cross, np.arctan2(offset+.10*branch, .26*rival.height), weight)
    drive = smooth((t-a)/24)
    # The guard yields a little at impact. Meet the taller torso at
    # the lower of the two chest levels, independent of stride bob.
    _lean(p, lane, .125+.066*drive, weight)
    chest = p[:, J["chest"]]
    hip = q[:, J["pelvis"]]
    reach = np.minimum(chest[:, 2]-hip[:, 2], .236*rival.height)
    radius = .126*(rig.height+rival.height)/1.94
    # Give a turning shoulder room to pass the outside of the jersey.
    width = q[:, J["l_shoulder"]]-q[:, J["r_shoulder"]]
    turn = np.maximum(0., -branch*(width*lane).sum(1))
    shoulders = p[:, J["l_shoulder"]]-p[:, J["r_shoulder"]]
    back = -branch*(shoulders*lane).sum(1)
    radius += .085*turn+.14*turn**2+.125*np.clip(back, -.08, .15)
    advance = ((chest-hip)*lane).sum(1)-radius
    advance -= (chest[:, 2]-hip[:, 2]-reach)*(.125+.066*drive)
    angle = np.arctan2(advance, reach)
    _lean(q, lane, np.clip(angle, .18, .62), weight)
    # A tall cutter can bring the breastbone below the line of the
    # shoulders. Limit compression over the entire rib cage as well.
    clearance = _rib_gap(p, q, rig.height+rival.height)
    hinge(q, lane, weight*np.minimum(0., clearance+.023)/(.24*rival.height))
    head = q[:, J["head"]:J["l_shoulder"]]
    neck = q[:, J["neck"]]
    # Keep the chin up and outside the back of the defender's head.
    stem = q[:, J["head"]]-neck
    moved = unit(stem+weight[:, None]*(.055*branch*cross-.068*lane))*(.064*rival.height)
    head += (moved-stem)[:, None]
    axis, front = _frame(q)
    for side, sign in (("l", 1), ("r", -1)):
        shoulder = q[:, J[side+"_shoulder"]]
        lead = sign == branch
        if lead:
            lift = .045+.054*drive-.022*smooth((t-a-30)/27)
            reach = .018+.044*drive
            delta = .122*sign*axis+reach[:, None]*front+lift[:, None]*UP
        else:
            # Draw the inside hand back as that shoulder comes through.
            withdraw = smooth((t-b+33)/33)
            delta = .162*sign*axis+.014*front-.092*UP-.088*withdraw[:, None]*lane
        load = smooth((t-5)/54)*smooth((t[-1]-t)/(47 if lead else 32))
        _arm(q, rival, side, shoulder+rival.height*delta, load, tucked=True)


def _withdraw(p, q, rig):
    """Draw the trailing hand under an elbow as the cutter turns out."""
    t = np.arange(len(q))
    elbows = p[:, [J["l_elbow"], J["r_elbow"]]]
    torso = p[:, [J["l_hip"], J["r_hip"], J["pelvis"], J["spine"]]]
    distance = abs(t[:, None]-t)
    swing = smooth(1.-distance/28)
    across, _ = _frame(q)
    unwind = np.zeros(len(t))
    lane = unit(p[:, J["pelvis"]]-q[:, J["pelvis"]])
    cross = np.cross(UP, lane)
    for side, sign in (("l", 1), ("r", -1)):
        wrist, palm = q[:, J[side+"_wrist"]], q[:, J[side+"_hand"]]
        # The palm landmark is less than halfway to the extended fingertips.
        fingers = palm + 1.2*(palm-wrist)
        hand = np.stack((wrist, palm, fingers), axis=1)
        gap = norm(hand[:, :, None]-elbows[:, None]).min((1, 2))
        depth = np.maximum(0., .183-gap)
        # Lower before crossing and raise after the elbow has passed.
        lift = (depth*swing).max(1)
        near = norm(hand[:, :, None]-torso[:, None])
        need = np.maximum(0., [.18, .18, .22, .24]-near).max((1, 2))
        pull = (need*swing).max(1)
        if max(lift.max(), pull.max()) < .01:
            continue
        shoulder = q[:, J[side+"_shoulder"]]
        # Sweep around the outside of the hip. Pulling straight back
        # crowds the cutter's own ribs as the two players turn apart.
        down = .8*UP + 1.25*lane
        back = .9*lane - 1.1*sign*cross
        draw = lift[:, None]*down + pull[:, None]*back
        # Turning side-on traps the forearm between the two torsos.
        # Start the drop before the hip passes the guard so the elbow
        # can stay low instead of swivelling behind the shoulder.
        turn = sign*(across*lane).sum(1)
        trapped = smooth((turn-.64)/.27)*smooth(pull/.09)
        sweep = (trapped*smooth(1.-distance/56)).max(1)
        drop = np.maximum(0., .26*rig.height-shoulder[:, 2]+palm[:, 2]-draw[:, 2])
        draw += (drop*sweep)[:, None]*UP
        unwind = np.maximum(unwind, smooth((turn-.38)/.18)*sweep)
        # A smoothstep peaks at 1.5 times its average speed. Allow
        # 8 m/s for unwinding the correction on top of the moving pose.
        release = max(4., 1.5*HZ*norm(draw[-1])/8.)
        taper = smooth(t/12)*smooth((t[-1]-t)/release)
        target = palm - taper[:, None]*draw
        # Keep the original bend plane, easing the elbow down with the hand.
        pole = q[:, J[side+"_elbow"]]-shoulder
        axis = unit(palm-shoulder)
        pole -= axis*(axis*pole).sum(1, keepdims=True)
        if sweep.any():
            pole = unit(pole) - .65*(sweep*taper)[:, None]*UP
        bend = (unit(wrist-q[:, J[side+"_elbow"]])*unit(palm-wrist)).sum(1)
        flex = np.degrees(np.arccos(np.clip(bend, -1., 1.)))
        solved = _articulated_arm(shoulder, target, pole, rig.arm, flex)
        active = (lift+pull+sweep)*taper > 0.
        for joint, track in zip(("elbow", "wrist", "hand"), solved):
            q[active, J[side+"_"+joint]] = track[active]
    if unwind.any():
        # Let the near shoulder come away as the cutter turns past the
        # guard. Rotate above the planted hips, easing back into the run.
        angle = -.038*unwind*smooth((t[-1]-t)/32)*smooth(t/32)
        hinge(q, unit(lane*[1., 1., 0.]), angle)


def _rib_gap(p, q, height):
    """Signed separation of two rib cages, approximated by spine capsules."""
    def distance(a, b):
        delta = a[:, J["chest"]]-b[:, J["chest"]]
        trunk = b[:, J["spine"]]-b[:, J["chest"]]
        u = (delta*trunk).sum(1)/np.maximum(1.e-8, (trunk*trunk).sum(1))
        return norm(delta-np.clip(u, 0., 1.)[:, None]*trunk)

    return np.minimum(distance(p, q), distance(q, p)) - .14*height/1.94


def box_out(r, plan, box, visible):
    """Apply both poses atomically, using the same pursuit window in every crop."""
    start, end, guard, threat = box
    until = plan.floor.pursuit_end[start]
    pressed = start in plan.floor.braces
    if end-start < 66 or not _available(plan, guard, start, end, until):
        return
    if pressed and not _available(plan, threat, start, end, until):
        return
    span = slice(start, end+1)
    pose = r.joints[span, guard].copy()
    cutter = r.joints[span, threat].copy()
    hips = pose[:, J["pelvis"]]
    axis, front = _frame(pose)
    lane = hips-cutter[:, J["pelvis"]]
    basket = np.array(r.meta["rim"][:2]) * (1-2*(threat%2))
    inside = ((basket-hips[:, :2])*lane[:, :2]).sum(axis=1)
    gap = norm(lane[:, :2])
    blocking = ((gap < 1.38) & (inside > 0.) & ((front*lane).sum(axis=1) > .54*gap)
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
    weight = smooth(t/42.)*smooth((len(pose)-1-t)/34.)
    rig = Rig(r.actors[guard]["height"])
    cutter = cutter[:stop]
    rival = Rig(r.actors[threat]["height"])
    if pressed:
        if not np.any(gap[:stop] < .49):
            return
        _pressure(pose, cutter, rig, rival, t, gap[:stop])
    else:
        hinge(pose, front, .09*weight)
    for side, sign in (("l", 1), ("r", -1)):
        shoulder = pose[:, J[side+"_shoulder"]]
        goal = shoulder + rig.height*(.25*sign*axis+.153*front-.112*UP)
        _arm(pose, rig, side, goal, weight)
    if pressed:
        _withdraw(pose, cutter, rival)
    if not _safe(r, guard, start, pose, (threat, cutter)):
        return
    if pressed and not _safe(r, threat, start, cutter, (guard, pose)):
        return
    r.joints[start:start+len(pose), guard] = pose
    if pressed:
        r.joints[start:start+len(pose), threat] = cutter
    # Crops may contain only the approach. Publish evidence from the
    # visible interval alone, never from the planning horizon.
    size = min(visible-start, len(pose))
    inside = int(blocking[:size].sum())
    if size < 66 or inside < 24:
        return True
    event = dict(type="action", kind="box_out", actor=guard, tick=start,
                 end_tick=start+size-1, target=threat, inside_ticks=inside)
    if pressed:
        event["paired"] = True
        # A positional seal alone does not imply body contact. Require
        # sustained apposition with support on both sides of the lane.
        clearance = _rib_gap(pose[:size], cutter[:size], rig.height+rival.height)
        support = r.feet[start:start+size, threat].any(1)
        close = blocking[:size] & support & (gap[:size] < .5) & (abs(clearance) <= .025)
        a, b = max(runs(close), key=lambda span: span[1]-span[0], default=(0, 0))
        if b-a >= 24:
            event.update(contact_start_tick=start+int(a), contact_end_tick=start+int(b)-1,
                         contact_model="rib_capsules")
    r.events.append(event)
    return True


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


def apply(r, visible=None):
    """Reserve cues in event order, keeping all existing ball contacts."""
    if visible is None:
        visible = len(r)
    if visible < len(r):
        r.events.sort(key=lambda e: e["tick"])
        r = Replay(r.joints[:visible], r.ball[:visible], r.owner[:visible], r.feet[:visible],
                   r.hands[:visible], r.events, r.actors, r.meta)
    for event in tuple(r.events):
        if event["type"] == "pass":
            _call(r, event)
        elif event["type"] == "score":
            _react(r, event)
    r.events.sort(key=lambda e: e["tick"])
    return r
