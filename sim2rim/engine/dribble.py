"""Choose a reachable release clear of the actual strides on a drive."""

from copy import copy

import numpy as np

from . import physics
from .anatomy import norm, smooth
from .timeline import J


def _lane(joints, path, radius, hand, height, weight):
    # The shoe sits above the heel/toe landmarks. Sample both sides of
    # each ankle, including the toe box when a sole rolls off the floor.
    ankle, knee, hip, heel, toe = (joints[:, :, [J["l_"+part], J["r_"+part]]]
                                   for part in ("ankle", "knee", "hip", "heel", "toe"))
    shin = ankle[..., None, :] + (knee-ankle)[..., None, :]*np.linspace(0., 1., 6)[:, None]
    shoe = heel[..., None, :] + (toe-heel)[..., None, :]*np.linspace(0., 1., 5)[:, None]
    shoe[..., 2] += .053
    thigh = knee[..., None, :] + (hip-knee)[..., None, :]*np.linspace(.2, 1., 5)[:, None]
    legs = np.concatenate((shin, shoe, thigh), axis=3).reshape(*joints.shape[:2], -1, 3)
    body = joints[:, :, [J["pelvis"], J["spine"], J["chest"], J["neck"], J["head"]]]
    points = np.concatenate((legs, body), axis=2)
    radii = np.array(([.095]*11+[.11]*5)*2+[.145, .14, .15, .09, .14])
    delta = path[:, None, None]-points
    # Only evaluate obstacles reachable by a candidate trajectory.
    t, p, j = np.nonzero(norm(delta) < radius+radii+.38*weight[:, None, None])
    if not len(t):
        return None
    obstacle = delta[t, p, j]
    clearance = radius+radii[j]
    original = clearance-norm(obstacle)
    if original.max() <= 0.:
        return None
    angle = np.linspace(0., 2.*np.pi, 24, endpoint=False)
    xy = np.stack((np.cos(angle), np.sin(angle), np.zeros_like(angle)), axis=-1)
    shifts = (xy[:, None]*np.linspace(.04, .36, 9)[:, None]).reshape(-1, 3)
    # The contact palm sits on top of the ball. Reserve some arm length
    # for wrist flexion and the elbow, even with a fully extended dribble.
    # Check the whole tuck too. A valid launch can still pull the
    # wrist through the shoulder on the way down from a high catch.
    distance = norm(hand[:, None]+weight[1:len(hand)+1, None, None]*shifts)
    current = norm(hand)[:, None]
    reachable = (distance <= np.maximum(current, .361*height)+.001)
    reachable &= distance >= np.minimum(current, .144*height)-.001
    shifts = shifts[reachable.all(axis=0)]
    if not len(shifts):
        return None
    gaps = norm(obstacle[:, None] + weight[t, None, None]*shifts)
    depth = np.maximum(0., clearance[:, None]-gaps)
    # An inward detour must not solve a stride at the expense of passing
    # through the thigh, torso or head in the initial tuck.
    upper = (j >= 32) | (j % 16 >= 11)
    unsafe = (depth[upper] > np.maximum(0., original[upper, None])+.001).any(axis=0)
    cost = depth.max(axis=0) + .065*norm(shifts)
    cost[unsafe] = np.inf
    best = cost.argmin()
    return shifts[best] if cost[best] < original.max() else None


def clear_dribbles(game, joints):
    """Re-aim ordinary dribbles before the final arm and gaze solve.

    A horizontal launch change preserves bounce time and height. Keep the
    reception point fixed so the next possession decision is unchanged.
    """
    candidate = game
    events = {}
    for start, send, end, release, bounce in game.dribbles:
        if start >= game.end:
            continue
        actor = release["actor"]
        stop = min(end, len(joints))
        path = game.ball[start:stop]
        flight = np.arange(stop-send)
        impact = bounce["contact_tick"]-send
        tangent = physics.FLOOR_TANGENTIAL
        elapsed = np.minimum(flight, impact)+tangent*np.maximum(0., flight-impact)
        rise = smooth(np.linspace(0., 1., send-start+1))
        weight = np.r_[rise[:-1], 1.-elapsed/(impact+tangent*(end-send-impact))]
        side = game.hands[send, actor].argmax()
        shoulder = J["l_shoulder"] if side == 0 else J["r_shoulder"]
        tuck = slice(start+1, send+1)
        palm = game.targets[tuck, actor, side]
        hand = palm-joints[tuck, actor, shoulder]
        shift = _lane(joints[start:stop], path, game.court.ball_radius, hand,
                      game.actors[actor]["height"], weight)
        if shift is None:
            continue
        launch = game.ball[send]+shift
        v = physics.bounce_aim(launch, game.ball[end], end-send, court=game.court)
        trace = physics.flight(launch, v, end-send, court=game.court)
        if len(trace.events) != 1 or trace.events[0]["type"] != "bounce":
            continue
        # Keep the outgoing impulse, spin and sub-tick contact position in
        # sync with the new path. Ease into the new release during the tuck.
        if not events:
            # A preview can be requested repeatedly, or a longer window
            # can follow it. Leave the original planned route intact.
            candidate = copy(game)
            candidate.ball = game.ball.copy()
            candidate.targets = game.targets.copy()
        event = trace.events[0]
        events[id(bounce)] = dict(event, actor=actor, tick=send+event["tick"],
                                  contact_tick=send+event["contact_tick"])
        events[id(release)] = dict(release, velocity=v.tolist())
        blend = rise[:, None]*shift
        candidate.ball[start:send] += blend[:-1]
        candidate.targets[start+1:send+1, actor, side] += blend[1:]
        candidate.ball[send:end] = trace.positions[:-1]
    return candidate, events
