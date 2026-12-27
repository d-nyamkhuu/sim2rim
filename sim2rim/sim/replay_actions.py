"""Refine production frame actions from observed events and native tactical evidence."""

from __future__ import annotations

import numpy as np

from ..core.court import get_court
from ..engine.timeline import HZ, J, Replay
from .replay_kinematics import velocity

_HANDS = [J["l_hand"], J["r_hand"]]


def apply_event_actions(frames: list[dict], events: list[dict]) -> None:
    """Overlay ball actions at their first recorded sample and during known preparation."""
    mapping = {"putback": "tip_in", "alley_oop_dunk": "dunk", "alley_oop_layup": "layup"}
    effects = {
        "whistle": "ref_whistle",
        "deflection": "deflect",
        "steal": "steal_reach",
        "screen": "screen",
        "catch": "catch",
        "block": "block",
        "contest": "contest",
        "rebound": "rebound",
        "post_up": "post_up",
        "pump_fake": "pump_fake",
        "spin_move": "spin_move",
        "behind_back": "behind_back",
        "hesitation": "hesitation",
        "handshake": "handshake",
        "recovery": "pickup",
    }
    times = np.array([f["t"] for f in frames]) * HZ

    def window(begin, end):
        lo, hi = np.searchsorted(times, [begin - 1e-8, end + 1 - 1e-8])
        return frames[lo:hi]

    active = {}
    for e in events:
        p, k, name = e["player"], e["frame"], e["type"]
        if p is None or e["t"] > frames[k]["t"] + 1e-9:
            continue
        f = frames[k]
        kind = e["attrs"].get("kind")
        if name == "shot_start":
            active[p] = k
        elif name == "shot":
            action = "set_shot" if e["attrs"].get("native_kind") == "set_shot" else mapping.get(kind, kind)
            for frame in frames[active.pop(p, k) : k + 1]:
                frame["action"][p] = action
            if kind in ("putback", "alley_oop_dunk", "alley_oop_layup"):
                for j in range(k - 1, -1, -1):
                    if frames[j]["ball_holder"] != p:
                        break
                    frames[j]["action"][p] = action
        elif name == "pass" or (name == "action" and kind == "jump_ball_toss"):
            # The toss has no receiver. Retain the official's windup through
            # release without adding a passing target or a tactical pass.
            action = (
                "inbound_pass"
                if e["attrs"].get("inbound")
                else {
                    "chest": "pass_chest",
                    "skip": "pass_skip",
                    "onehand": "pass_onehand",
                    "bounce": "pass_bounce",
                    "lob": "pass_overhead",
                    "handoff": "pass_handoff",
                    "outlet": "pass_chest",
                    "jump_ball_toss": "jump_ball",
                }.get(e["attrs"].get("technique", kind), "pass_chest" if kind == "outlet" else None)
            )
            if action:
                f["action"][p] = action
                for j in range(k - 1, -1, -1):
                    if frames[j]["ball_holder"] != p or frames[j]["pass_target"] != e["other"]:
                        break
                    frames[j]["action"][p] = action
        elif name in ("contest", "block"):
            for row in window(e["tick"] - 36, e["tick"] + 72):
                if abs(row["t"] * HZ - e["tick"]) <= 10 or row["airborne"][p]:
                    row["contest_targets"][p] = e["other"]
                    row["action"][p] = effects[name]
        elif name == "action" and kind in (
            "charge_fall", "hands_on_knees", "call_for_ball", "box_out", "celebrate", "clap", "fist_pump",
        ):
            stop = e["attrs"].get("end_tick")
            for row in window(e["tick"], stop) if stop is not None else (f,):
                row["action"][p] = kind
        elif name == "violation" and kind == "goaltending":
            for row in window(e["tick"] - 60, e["tick"] + 60):
                if row["airborne"][p]:
                    row["action"][p] = "rim_swat"
                    row["contest_targets"][p] = e["other"]
        elif name == "referee_signal":
            raw = {"goaltending": "ref_point", "timeout": "ref_timeout"}.get(kind, kind)
            if not raw.startswith("ref_"):
                raw = "ref_whistle"
            start = e["attrs"].get("begin_tick", e["tick"] - 34)
            stop = e["attrs"].get("end_tick", e["tick"] + 74)
            for row in window(start, stop):
                row["action"][p] = raw
        elif name in effects and (
            name != "catch" or f["action"][p] not in ("steal_reach", "block", "pickup")
        ):
            f["action"][p] = effects[name]
            if name == "handshake":
                for row in window(e["tick"] - 42, e["tick"] + 68):
                    row["action"][p] = row["action"][e["other"]] = "handshake"
            elif name == "hesitation":
                for row in window(e["tick"], e["attrs"]["end"]):
                    row["action"][p] = "hesitation"
            elif name in ("screen", "pump_fake", "post_up", "spin_move", "behind_back"):
                stop = e["attrs"].get("end_tick", e["tick"] + 24)
                for row in window(e["tick"] - 24, stop):
                    if name == "screen":
                        if "end_tick" in e["attrs"] or np.linalg.norm(row["pos"][p] - f["pos"][p]) < 0.20:
                            row["action"][p] = "screen"
                    elif row["ball_holder"] == p:
                        row["action"][p] = effects[name]
            elif name in ("catch", "steal", "recovery", "deflection", "rebound"):
                # Action timing belongs to the exchange. Retargeting a wrist
                # during animation must not move the event to another frame.
                for row in window(e["tick"] - 8, e["tick"] + 8):
                    if row["ball_holder"] in (-1, p):
                        row["action"][p] = effects[name]


def refine_situational_actions(replay: Replay, ticks: np.ndarray, frames: list[dict], events: list[dict]) -> None:
    """Refine generic actions only where the unretargeted play supports the label."""
    # Native velocities span a short interval around the sampled tick. Output
    # FPS and later wrist/foot retargeting must not change the tactical read.
    joints = replay.joints[:, :10]
    roots = joints[:, :, J["pelvis"]]
    v = velocity(roots[:, :, :2], replay.meta["cuts"])
    # A gather after a bounce leaves only passing and shooting available.
    # Restore the dribble option only when the ball enters new control.
    can_dribble = np.ones(len(frames), dtype=bool)
    used = None
    for e in events:
        if not e["observed"]:
            continue
        if e["type"] == "dribble_start" and used is None:
            used = e["frame"]
        if used is not None and e["type"] in ("possession_start", "possession_change", "catch", "steal", "rebound", "recovery"):
            can_dribble[used:e["frame"]] = False
            used = None
        if e["type"] != "catch" or e["player"] is None:
            continue
        p, t = e["player"], e["tick"]
        if p >= 10 or np.linalg.norm(v[t, p]) < 3.3:
            continue
        start, stop = np.searchsorted(ticks, [t - 8, t + 9])
        for f in frames[start:stop]:
            if f["action"][p] == "catch":
                f["action"][p] = "running_catch"
    if used is not None:
        can_dribble[used:] = False

    active = np.array([not (f["dead"] or f["paused"]) for f in frames])
    owner = replay.owner[ticks]
    i = np.flatnonzero(active & (owner >= 0) & (owner < 10))
    if not len(i):
        return
    t, h = ticks[i], owner[i]
    xy = roots[t, :, :2]
    height = np.array([p["height"] for p in replay.actors[:10]])
    body = roots[t, h]
    ball = replay.ball[t]
    reach = ball[:, :2] - body[:, :2]
    # A protective dribble puts the handler between a close defender and
    # the ball. A defender merely standing near the bounce is insufficient.
    offset = xy - body[:, None, :2]
    gap = np.linalg.norm(offset, axis=2)
    opponent = np.arange(10) % 2 != h[:, None] % 2
    shaded = (offset * reach[:, None]).sum(2) < -0.16 * gap
    protect = (opponent & (gap < 1.55) & shaded).any(1)

    # A triple-threat stance is stationary, crouched and squared to the
    # basket, with both feet down and a two-hand grip near the waist.
    hip = joints[t, h, J["l_hip"]] - joints[t, h, J["r_hip"]]
    facing = np.column_stack((hip[:, 1], -hip[:, 0]))
    sign = replay.meta.get("attack_sign", 1) * (1 - 2 * (h % 2))
    rim = get_court(replay.meta["court"]).basket_x(1)
    aim = np.column_stack((sign * rim - body[:, 0], -body[:, 1]))
    square = (facing * aim).sum(1) > 0.75 * np.linalg.norm(facing, axis=1) * np.linalg.norm(aim, axis=1)
    threat = (
        square
        & can_dribble[i]
        & replay.feet[t, h].all(1)
        & replay.hands[t, h].all(1)
        & (np.linalg.norm(v[t, h], axis=1) < 0.55)
        & (body[:, 2] < 0.53 * height[h])
        & (ball[:, 2] > 0.47 * height[h])
        & (ball[:, 2] < 0.74 * height[h])
    )
    for k, player in enumerate(h):
        f = frames[i[k]]
        action = f["action"]
        if protect[k] and f["ball_state"] == "dribble" and action[player] == "dribble":
            action[player] = "dribble_protect"
        elif threat[k] and action[player] == "hold":
            action[player] = "triple_threat"
        receiver = f["pass_target"]
        if receiver is not None and receiver < 10 and action[receiver] == "idle":
            tick = t[k]
            torso = joints[tick, receiver]
            hips = torso[J["l_hip"]] - torso[J["r_hip"]]
            front = np.array([hips[1], -hips[0]])
            if (
                np.linalg.norm(v[tick, receiver]) < 1.8
                and replay.feet[tick, receiver].all()
                and front @ -offset[k, receiver] > 0.65 * np.linalg.norm(front) * gap[k, receiver]
            ):
                action[receiver] = "ready"

    # A closeout reduces the ball gap under the defender's own momentum.
    # Denial requires a raised hand obstructing the direct pass to the mark.
    marks = np.stack([frames[k]["guarding_pid"][:10] for k in i])
    rows, d = np.nonzero((marks >= 0) & (marks < 10))
    if not len(rows):
        return
    mark = marks[rows, d]
    delta = offset[rows, d]
    distance = gap[rows, d]
    tick = t[rows]
    approach = -(v[tick, d] * delta).sum(1)
    closing = approach + (v[tick, h[rows]] * delta).sum(1)
    closing_out = (mark == h[rows]) & (distance > 1.0) & (distance < 4.5) & (approach > 2.2 * distance) & (closing > 1.0 * distance)
    lane = offset[rows, mark]
    length2 = np.maximum((lane * lane).sum(1), 1.0e-6)
    pads = joints[tick, d][:, _HANDS]
    relative = pads[:, :, :2] - body[rows, None, :2]
    along = (relative * lane[:, None]).sum(2) / length2[:, None]
    cross = np.linalg.norm(relative - along[:, :, None] * lane[:, None], axis=2)
    obstructed = (along > 0.25) & (along < 0.9) & (cross < 0.45) & (pads[:, :, 2] > 0.53 * height[d, None])
    denying = (mark != h[rows]) & (np.linalg.norm(delta - lane, axis=1) < 1.7) & obstructed.any(1)
    for k in np.flatnonzero(closing_out | denying):
        action = frames[i[rows[k]]]["action"]
        if action[d[k]] == "defense":
            action[d[k]] = "closeout" if closing_out[k] else "deny"
