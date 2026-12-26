"""Fit non-ball greetings and officiating gestures to the solved shoulder paths."""

import numpy as np

from .anatomy import UP, Rig, limb, smooth, unit
from .rules import Infeasible
from .timeline import J

_SIGNALS = {
    "tov_travel": "ref_travel",
    "tov_charge": "ref_charge",
    "moving_screen": "ref_charge",
    "foul_shooting": "ref_foul",
    "foul_reach": "ref_foul",
    "out_of_bounds": "ref_point",
    "tov_bad_pass_oob": "ref_point",
    "tov_step_out": "ref_point",
    "goaltending": "goaltending",
    "timeout": "timeout",
}


def _reach(r, actor, slice_, goal, amount, side="r"):
    # The elbow's solved pole guides the return to the underlying gesture.
    hand = int(side == "r")
    xyz = r.joints[slice_, actor]
    if r.hands[slice_, actor, hand].any():
        raise Infeasible("Gesture overlaps a live ball grip")
    h = r.actors[actor]["height"]
    upper, lower, palm = Rig(h).arm
    s, e, w, p = [J[f"{side}_{key}"] for key in ("shoulder", "elbow", "wrist", "hand")]
    q = amount[:, None]
    target = xyz[:, p] * (1 - q) + q * goal
    axis = unit(xyz[:, J["l_shoulder"]] - xyz[:, J["r_shoulder"]])
    outward = (1 - 2 * hand) * axis
    pole = xyz[:, e] - xyz[:, s]
    pole += q * (0.33 * outward - 0.22 * UP - 0.12 * np.cross(axis, UP))
    elbow, point, _ = limb(xyz[:, s], target, pole, upper, lower + palm, (7, 146))
    xyz[:, e] = elbow
    xyz[:, w] = elbow + (point - elbow) * lower / (lower + palm)
    xyz[:, p] = point


def _greet(r, event):
    a, b, t = event["actor"], event["target"], event["tick"]
    span = slice(max(0, t - 42), min(len(r), t + 69))
    dt = np.arange(span.start, span.stop) - t
    progress = smooth((dt + 42) / 40) * smooth((68 - dt) / 40)
    center = r.joints[span, [a, b], J["pelvis"]].mean(axis=1)
    center[:, 2] += 0.27 + 0.053 * np.sin(dt * 0.19)
    for actor in (a, b):
        _reach(r, actor, span, center, progress)
    gap = np.linalg.norm(r.joints[t, a, J["r_hand"]] - r.joints[t, b, J["r_hand"]])
    if gap > 0.045:
        raise Infeasible("Players cannot reach a shared handshake")
    event.update(distance_m=float(gap))


def _signal(r, event):
    when = event["tick"]
    peak = when + 34
    if peak >= len(r):
        return
    span = slice(when, min(len(r), when + 109))
    refs = [i for i in range(10, 13) if not r.hands[span, i].any()]
    if not refs:
        return
    ref = min(
        refs, key=lambda i: np.linalg.norm(r.joints[when, i, J["chest"]] - r.ball[when])
    )
    kind = _SIGNALS.get(event.get("kind"), "ref_whistle")
    pose = r.joints[span, ref]
    dt = np.arange(span.stop - span.start)
    amount = smooth(dt / 34) * smooth((108 - dt) / 37)
    left = unit(pose[:, J["l_shoulder"]] - pose[:, J["r_shoulder"]])
    f = unit(np.cross(left, UP))
    if kind == "ref_travel":
        for side, direction in (("l", 1), ("r", -1)):
            turn = dt[:, None] * 0.145
            goal = (
                pose[:, J["chest"]]
                + 0.38 * f
                + 0.10 * UP
                + direction
                * (0.096 * np.cos(turn) * UP + 0.068 * np.sin(turn) * f + 0.07 * left)
            )
            _reach(r, ref, span, goal, amount, side)
    elif kind == "timeout":
        top = pose[:, J["chest"]] + 0.39 * f + 0.22 * UP
        _reach(r, ref, span, top - 0.04 * left, amount)
        _reach(r, ref, span, top + 0.065 * UP + 0.04 * left, amount, "l")
    else:
        if kind == "ref_foul":
            vector = 0.62 * UP + 0.09 * f
        elif kind in ("ref_point", "ref_charge", "goaltending"):
            vector = 0.56 * f - 0.20 * left + 0.06 * UP
        else:
            vector = 0.54 * UP - 0.21 * left + 0.14 * f
        _reach(r, ref, span, pose[:, J["r_shoulder"]] + vector, amount)
    r.events.append(
        {
            "tick": peak,
            "type": "referee_signal",
            "actor": ref,
            "kind": kind,
            "whistle_tick": when,
        }
    )


def apply(r):
    for event in list(r.events):
        if event["type"] == "whistle":
            _signal(r, event)
        elif event["type"] == "action" and event.get("kind") == "charge_fall":
            from .charge import pose

            pose(r, event)
        elif event["type"] == "handshake":
            _greet(r, event)
    r.events.sort(key=lambda e: e["tick"])
    r.validate()
