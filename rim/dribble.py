"""Choose a reachable release clear of the actual strides on a drive."""

from copy import copy

import numpy as np

from . import physics
from .anatomy import norm, smooth
from .timeline import J


def _lane(joints, path, radius, hand, height, weight):
    # The shoe sits above the heel/toe landmarks. Sample both sides of
    # each ankle, including the toe box when a sole rolls off the floor.
    ankle, knee, heel, toe = (joints[:, :, [J["l_"+part], J["r_"+part]]]
                              for part in ("ankle", "knee", "heel", "toe"))
    shin = ankle[..., None, :] + (knee-ankle)[..., None, :]*np.linspace(0., 1., 6)[:, None]
    shoe = heel[..., None, :] + (toe-heel)[..., None, :]*np.linspace(0., 1., 5)[:, None]
    shoe[..., 2] += .053
    points = np.concatenate((shin, shoe), axis=3).reshape(len(joints), -1, 3)
    delta = path[:, None]-points
    # Only evaluate obstacles reachable by a candidate trajectory.
    t, j = np.nonzero(norm(delta) < radius+.10+.38*weight[:, None])
    if not len(t):
        return None
    obstacle = delta[t, j]
    clearance = radius+.095
    if norm(obstacle).min() >= clearance:
        return None
    angle = np.linspace(0., 2.*np.pi, 24, endpoint=False)
    xy = np.stack((np.cos(angle), np.sin(angle), np.zeros_like(angle)), axis=-1)
    shifts = (xy[:, None]*np.linspace(.04, .36, 9)[:, None]).reshape(-1, 3)
    # The contact palm sits on top of the ball. Reserve some arm length
    # for wrist flexion and the elbow, even with a fully extended dribble.
    shifts = shifts[norm(hand+shifts) <= .361*height]
    if not len(shifts):
        return None
    gaps = norm(obstacle[:, None] + weight[t, None, None]*shifts).min(axis=0)
    cost = np.maximum(0., clearance-gaps) + .065*norm(shifts)
    best = cost.argmin()
    return shifts[best] if cost[best] < clearance-norm(obstacle).min() else None


def clear_dribbles(game, joints):
    """Re-aim ordinary dribbles before the final arm and gaze solve.

    A horizontal launch change preserves bounce time and height. Keep the
    reception point fixed so the next possession decision is unchanged.
    """
    candidate = game
    events = {}
    for start, send, end, release, bounce in game.dribbles:
        if send >= len(joints):
            continue
        actor = release["actor"]
        stop = min(end, len(joints))
        path = game.ball[send:stop]
        flight = np.arange(len(path))
        impact = bounce["contact_tick"]-send
        tangent = physics.FLOOR_TANGENTIAL
        elapsed = np.minimum(flight, impact)+tangent*np.maximum(0., flight-impact)
        weight = 1.-elapsed/(impact+tangent*(end-send-impact))
        side = game.hands[send, actor].argmax()
        shoulder = J["l_shoulder"] if side == 0 else J["r_shoulder"]
        hand = game.targets[send, actor, side]-joints[send, actor, shoulder]
        shift = _lane(joints[send:stop], path, game.court.ball_radius, hand,
                      game.actors[actor]["height"], weight)
        if shift is None:
            continue
        launch = path[0]+shift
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
        blend = smooth(np.linspace(0., 1., send-start+1))[:, None]*shift
        candidate.ball[start:send] += blend[:-1]
        candidate.targets[start+1:send+1, actor, side] += blend[1:]
        candidate.ball[send:end] = trace.positions[:-1]
    return candidate, events
