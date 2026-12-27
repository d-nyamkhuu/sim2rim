"""Translate native events to production labels, linking plays only within visible ticks."""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from ..core.court import get_court
from ..engine import rules
from ..engine.spin import launch_spin
from ..engine.timeline import HZ, J, Replay

_CONTACT = [J[name] for name in ("l_hand", "r_hand", "l_wrist", "r_wrist")]
_SOLE = [J[name] for name in ("l_heel", "r_heel", "l_toe", "r_toe")]

_EVENT_NAMES = {
    "release": "shot",
    "score": "made",
    "miss": "missed",
    "bounce": "floor_bounce",
    "tipoff": "period_start",
    "board_hit": "backboard_hit",
    "dribble": "dribble_start",
    "receive": "dribble_end",
}
_KINDS = {
    "three": "jump_shot",
    "jumper": "jump_shot",
    "set_shot": "jump_shot",
    "hook": "hook_shot",
    "alley_oop": "alley_oop_dunk",
    "tov_charge": "offensive_charge",
    "moving_screen": "illegal_screen",
    "tov_step_out": "stepped_out_of_bounds",
    "tov_bad_pass_oob": "bad_pass",
    "tov_travel": "travel",
    "steal_dribble": "lost_ball",
    "foul_shooting": "shooting",
    "foul_reach": "reach_in",
    "shot_clock_violation": "shot_clock",
    "backcourt_violation": "backcourt",
}


def _measure_shot(replay, event, foot_tick):
    """Measure release from the same pose as rendering. Truncated arcs stay nullable."""
    k, p = event["tick"], event["actor"]
    poses = replay.joints[k]
    court = get_court(replay.meta["court"])
    sign = (1 - 2 * (p % 2)) * replay.meta.get("attack_sign", 1)
    ball = replay.ball[k]
    pos = poses[:, J["pelvis"], :2]
    defenders = np.arange(1 - p % 2, 10, 2)
    gap = np.linalg.norm(pos[defenders] - pos[p], axis=1)
    hand = poses[defenders[gap.argmin()], _CONTACT]
    clear = None
    if foot_tick is not None:
        feet = replay.joints[foot_tick, p, _SOLE]
        ground = np.tile(replay.feet[foot_tick, p], 2) & (feet[:, 2] < 0.025)
        if ground.any():
            clear = min(court.three_line_distance(p, sign) for p in feet[ground, :2])
    delta = court.rim_center(sign)[:2] - ball[:2]
    distance = np.linalg.norm(delta)
    spin = launch_spin(event)[:2] @ [delta[1], -delta[0]] / max(distance, 1e-6)
    end = next(
        (
            e["tick"]
            for e in replay.events
            if e["tick"] > k and e["type"] in ("block", "score", "catch", "tip", "bounce", "rim_hit")
        ),
        len(replay) - 1,
    )
    path = replay.ball[k : end + 1]
    descending = np.flatnonzero((path[:-1, 2] >= court.rim_height) & (path[1:, 2] <= court.rim_height))
    angle = None
    if len(descending):
        idx = descending[0]
        v = path[idx + 1] - path[idx]
        angle = float(np.degrees(np.arctan2(-v[2], np.linalg.norm(v[:2]))))
    a, b = max(0, k - 1), min(len(replay) - 1, k + 1)
    speed = (
        np.linalg.norm(replay.joints[b, p, J["pelvis"], :2] - replay.joints[a, p, J["pelvis"], :2])
        * HZ
        / max(1, b - a)
    )
    fade = False
    if foot_tick is not None and k > foot_tick and distance > 0:
        takeoff = replay.joints[foot_tick, p, J["pelvis"], :2]
        fade = bool((pos[p] - takeoff) @ delta / distance < -0.10)
    return {
        "fadeaway": fade,
        "distance": float(distance),
        "closest_defender_dist_m": float(gap.min()),
        "contest_hand_to_ball_m": float(np.linalg.norm(hand - ball, axis=1).min()),
        "shooter_speed_mps": float(speed),
        "foot_to_3pt_line_m": clear,
        "backspin_rpm": float(spin * 30 / np.pi),
        "release_speed_mps": float(np.linalg.norm(event["velocity"])),
        "apex_m": float(path[:, 2].max()) if np.any(np.diff(path[:, 2]) < 0) else None,
        "entry_angle_deg": angle,
    }


def _miss_type(replay, release, end):
    """Classify the first observed impact in shooter-relative coordinates."""
    start = release["tick"]
    contact = next(
        (e for e in replay.events if start < e["tick"] <= end and e["type"] in ("board_hit", "rim_hit")),
        None,
    )
    if contact is None:
        return "airball"
    if contact["type"] == "board_hit":
        return "backboard_miss"
    sign = replay.meta.get("attack_sign", 1) * (1 - 2 * release["team"])
    rim = get_court(replay.meta["court"]).rim_center(sign)[:2]
    delta = np.asarray(contact["position"][:2]) - rim
    forward = rim - replay.ball[start, :2]
    along = delta @ forward
    left = delta @ [-forward[1], forward[0]]
    if abs(along) >= abs(left):
        return "front_rim" if along < 0 else "back_rim"
    return "left_rim" if left > 0 else "right_rim"


def _annotate(replay, rows):
    """Only link completed passes, attempts and contacts within this recording."""
    result = []
    delivery = attempt = setup = possession = last_drive = free_throw = None
    tip = deflected = False
    start = replay.meta["start"]
    for row in rows:
        kind, p, t, attrs = row["type"], row["player"], row["tick"], row["attrs"]
        if kind == "camera_cut":
            delivery = attempt = last_drive = None
        if kind in ("possession_start", "possession_change"):
            possession = row
            attrs.setdefault("pnr_coverage", None)
            delivery = last_drive = None
        elif kind == "screen" and possession:
            possession["attrs"]["pnr_coverage"] = attrs.get("pnr_coverage")
        elif kind == "tip" and attrs.get("kind") == "jump_ball":
            tip = row
        elif kind == "inbound":
            result.append(dict(row, type="inbound_setup"))
        elif kind == "award":
            setup = attrs.get("attempts")
        elif kind == "free_throw":
            if attrs.get("attempt", 1) == 1:
                result.append(dict(row, type="free_throw_setup", attrs={"n": setup or 1}))
            attrs.update(of=setup or 1, made=None)
            attrs.setdefault("attempt", 1)
            free_throw = row
        elif kind == "pass":
            delivery = row
            deflected = False
        elif kind == "catch":
            if tip:
                tip["other"] = p
                if possession is None and not any(
                    e["type"] == "possession_start" and e["tick"] == t for e in rows
                ):
                    possession = dict(
                        row,
                        type="possession_start",
                        attrs={"defense_scheme": replay.meta["defense"], "pnr_coverage": None},
                    )
                    result.append(possession)
                tip = False
            if deflected:
                result.append(dict(row, type="recovery", attrs={"kind": "tip"}))
                deflected = False
            if delivery and delivery["other"] == p:
                delivery["attrs"]["intended_outcome"] = "complete"
                row["other"] = delivery["player"]
                attrs["kind"] = delivery["attrs"].get("kind")
        elif kind in ("steal", "deflection", "out_of_bounds"):
            if delivery and delivery["attrs"].get("intended_outcome") != "complete":
                delivery["attrs"]["intended_outcome"] = kind
            deflected = kind == "deflection"
            delivery = None
        elif kind == "dribble_start":
            if start != "pump_fake_drive" and (
                last_drive is None or p != last_drive[0] or t - last_drive[1] > HZ * 0.75
            ):
                # Verify progress toward the attacking hoop, excluding retreat bounces.
                end = min(len(replay), t + HZ // 2)
                path = replay.joints[t:end, p, J["pelvis"], :2]
                sign = replay.meta.get("attack_sign", 1) * (1 - 2 * row["team"])
                rim = get_court(replay.meta["court"]).rim_center(sign)[:2]
                distance = np.linalg.norm(path - rim, axis=1)
                if distance[0] - distance[-1] > 0.35 and (replay.owner[t:end] == p).all():
                    result.append(dict(row, type="drive", attrs={}))
                    if start in ("transition", "outlet_break") and not any(
                        e["type"] == "fast_break" for e in result
                    ):
                        result.append(dict(row, type="fast_break", attrs={}))
                    last_drive = (p, t)
            delivery = None
        elif kind == "shot":
            attempt = row
            attrs.setdefault("planned_make", None)
            attrs.setdefault("miss_type", None)
            if delivery and (
                delivery["other"] != p
                or delivery["attrs"].get("intended_outcome") != "complete"
                or t - delivery["tick"] > 3 * HZ
            ):
                delivery = None
        elif kind in ("made", "missed") and attempt is not None:
            attrs["points"] = attempt["attrs"]["points"]
            if attrs.get("kind") == "free_throw" and free_throw:
                free_throw["attrs"]["made"] = kind == "made"
            if kind == "missed":
                attrs["miss_type"] = attempt["attrs"]["miss_type"] = _miss_type(replay, attempt, t)
            elif delivery and delivery["team"] == row["team"] and delivery["player"] != p:
                result.append(
                    dict(
                        row,
                        type="assist",
                        player=delivery["player"],
                        other=p,
                        attrs={"pass_tick": delivery["tick"]},
                    )
                )
            attempt = delivery = None
        elif kind in ("turnover", "rebound", "block"):
            if kind == "rebound" and "offensive" in attrs:
                attrs.setdefault("kind", "offensive" if attrs["offensive"] else "defensive")
            delivery = None
        result.append(row)
    return result


def _with_camera_cuts(native, cuts, times):
    """Insert unaccompanied cuts before any native events at the same tick."""
    if not cuts:
        return native
    existing = {e["tick"] for e in native if e["type"] == "camera_cut"}
    missing = []
    for tick in cuts:
        if tick not in existing:
            frame = min(len(times) - 1, int(np.searchsorted(times, tick / HZ - 1e-9)))
            missing.append({"type": "camera_cut", "actor": -1, "tick": tick, "frame": frame})
    return sorted([*missing, *native], key=lambda e: e["tick"])


def _events(replay, native, times):
    result = []
    native = _with_camera_cuts(native, replay.meta.get("cuts"), times)
    start = replay.meta["start"]
    phase = "pregame" if start == "pregame_warmup" else None
    shooter = passer = release = buzzer = None
    shot_form = None
    gathered = {}
    for event, transfer in rules.classify_transfers(native, replay.actors):
        attrs = dict(event)
        tick, frame = attrs.pop("tick"), attrs.pop("frame", event["tick"])
        pid = attrs.pop("actor")
        player = pid if pid >= 0 else None
        team = attrs.pop("team", replay.actors[pid]["team"] if player is not None else -1)
        other = attrs.get("target", attrs.get("other", attrs.get("opponent")))
        raw = attrs.pop("type")
        name = _EVENT_NAMES.get(raw, raw)
        detail = attrs.get("kind")
        if detail in _KINDS:
            attrs.update(kind=_KINDS[detail], native_kind=detail)
        if raw == "whistle" and detail == "tov_charge":
            attrs["kind"] = "offensive_foul"
        if raw == "whistle" and detail in ("timeout", "period_end", "game_end"):
            phase = detail
        if raw in ("timeout", "break", "period_end", "game_end"):
            phase = raw
        if raw == "period_start":
            phase = None
        if phase:
            attrs["phase"] = phase
        if raw == "timeout_end":
            phase = None
        if raw in ("possession", "steal", "turnover", "violation", "dribble", "pass", "restart"):
            gathered.clear()
            shooter = None
        if raw == "possession":
            if pid >= 10 or phase in ("pregame", "timeout", "break"):
                continue
            name = "possession_change" if attrs["number"] else "possession_start"
            attrs["defense_scheme"] = replay.meta["defense"]
            if not attrs["number"]:
                attrs["play_type"] = start
        elif raw == "gather":
            gathered[pid] = len(result)
            shooter = pid
        elif raw == "release":
            shooter = pid
            shot_form = attrs["kind"]
            if release is None and start in ("finger_roll", "reverse_layup", "euro_step", "onehand_dunk"):
                shot_form = "dunk_onehand" if start == "onehand_dunk" else start
            if pid in gathered:
                begin = result[gathered.pop(pid)]
                begin["type"] = "shot_start"
                begin["attrs"]["kind"] = shot_form
                if detail == "set_shot":
                    begin["attrs"]["native_kind"] = detail
            release = tick
            plants = np.flatnonzero(replay.feet[: tick + 1, pid].any(axis=1))
            attrs.update(_measure_shot(replay, event, plants[-1] if len(plants) else None))
        elif raw == "violation" and detail == "goaltending":
            # Exact physical contact, even between frames or after a court rotation.
            xyz = replay.ball[tick]
            pads = replay.joints[tick, pid, _CONTACT[:2]]
            attrs.update(
                contact_xyz=xyz.tolist(),
                hand_ball_distance=float(np.linalg.norm(pads - xyz, axis=1).min()),
            )
        elif raw in ("contest", "block"):
            other = shooter
            if raw == "block":
                hands = replay.joints[tick, pid, _CONTACT[:2]]
                attrs["hand_ball_distance"] = float(np.linalg.norm(hands - replay.ball[tick], axis=1).min())
        elif transfer:
            name = "action"
            attrs.update(kind=transfer, native_kind=detail)
            passer = None
        elif raw == "pass":
            passer = pid
            if start == "outlet_break" and release is None and not any(e["type"] == "pass" for e in result):
                attrs.update(kind="outlet", technique=detail)
        elif raw == "handoff":
            player, other = passer, player
        elif raw == "steal":
            other = attrs["from_actor"]
            attrs["kind"] = {"dribble": "strip", "pass": "interception"}.get(detail, detail)
        elif raw == "tip" and attrs.get("outcome") == "deflection":
            name = "deflection"
            other = passer
        elif raw == "switch":
            other = attrs["other"]
        elif raw == "screen":
            if other is None:
                candidate = 2 + team if detail == "pindown" else int(replay.owner[tick])
                if candidate != pid and 0 <= candidate < 10 and candidate % 2 == team:
                    other = candidate
        elif raw == "move":
            name = {"spin_move": "spin_move", "behind_back_drive": "behind_back"}.get(detail, raw)
        elif raw == "buzzer":
            buzzer = tick
        elif raw == "buzzer_beater":
            attrs["margin_s"] = (buzzer - release) / HZ
        elif raw == "toe_on_line":
            attrs["points"] = 2
        if raw in ("release", "score", "miss"):
            attrs["kind"] = shot_form or detail
            if raw == "release" and detail == "set_shot" and "points" not in attrs:
                clearance = attrs["foot_to_3pt_line_m"]
                if clearance is None:
                    raise ValueError("Set shot requires its point value or a visible plant")
                attrs["points"] = 3 if clearance > 0 else 2
            attrs.setdefault("points", {"three": 3, "free_throw": 1}.get(detail, 2))
        xy = attrs.get("position", replay.ball[tick])[:2]
        if raw in ("release", "gather", "screen", "contest", "pass", "steal"):
            xy = replay.joints[tick, pid, J["pelvis"], :2]
        row = {
            "type": name,
            "tick": tick,
            "frame": frame,
            "t": tick / HZ,
            "player": player,
            "other": other,
            "team": team if team >= 0 else None,
            "xy": list(map(float, xy)),
            "attrs": attrs,
        }
        if raw == "release" and detail == "putback":
            result.append(dict(row, type="putback_attempt"))
        if (
            raw == "dribble"
            and start == "pump_fake_drive"
            and not any(e["type"] == "drive" for e in result)
        ):
            result.append(dict(row, type="drive", attrs={"kind": "pump_fake"}))
        result.append(row)
    events = _annotate(replay, result)
    for event in events:
        event["observed"] = bool(event["t"] <= times[event["frame"]] + 1e-9)
    return events


def sampled_events(replay: Replay, sampled: dict, *, keep_trailing: bool) -> list[dict]:
    """Annotate through the last visible tick, preserving unseen events separately."""
    times = sampled["time"]
    stop = int(np.floor(times[-1] * HZ + 1e-9)) + 1
    if stop >= len(replay):
        return _events(replay, sampled["events"], times)
    visible = replace(
        replay,
        **{key: getattr(replay, key)[:stop] for key in ("joints", "ball", "owner", "feet", "hands")},
        events=[e for e in replay.events if e["tick"] < stop],
        meta=dict(replay.meta, cuts=[c for c in replay.meta["cuts"] if c < stop]),
    )
    events = _events(visible, [e for e in sampled["events"] if e["tick"] < stop], times)
    if keep_trailing and (len(visible.events) < len(replay.events) or visible.meta["cuts"] != replay.meta["cuts"]):
        events.extend(e for e in _events(replay, sampled["events"], times) if e["tick"] >= stop)
    return events
