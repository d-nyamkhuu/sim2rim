"""Publish the motion engine's 120 Hz timeline to the production renderer."""

from __future__ import annotations

import os
import zipfile
from dataclasses import replace
from pathlib import Path

import numpy as np

from rim import rules
from rim.physics import GRAVITY
from rim.spin import launch_spin, rotation_track
from rim.strategy import DEFENSES
from rim.timeline import HZ, J, Replay

from .core.cache import stage_key
from .core.court import get_court
from .sim.events import EventNotFound, event_selector, matching_event, preferred_start

_DEFAULT_START = object()
_DIRECTABLE = (*rules.CORE, *rules.SETS, "tipoff")
START_MODES = rules.STARTS
OUTCOMES = rules.OUTCOMES
DEFENSE_SCHEMES = (*DEFENSES, "zone")


_CONTACT = [J[name] for name in ("l_hand", "r_hand", "l_wrist", "r_wrist")]
_SOLE = [J[name] for name in ("l_heel", "r_heel", "l_toe", "r_toe")]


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


def _events(replay, native, times=None):
    result = []
    if replay.meta.get("cuts"):
        # A cut need not be accompanied by a whistle or a restart event.
        cuts = []
        existing = {e["tick"] for e in native if e["type"] == "camera_cut"}
        for t in replay.meta["cuts"]:
            if t not in existing:
                frame = (
                    t if times is None else min(len(times) - 1, int(np.searchsorted(times, t / HZ - 1e-9)))
                )
                cuts.append({"type": "camera_cut", "actor": -1, "tick": t, "frame": frame})
        native = sorted([*cuts, *native], key=lambda e: e["tick"])
    aliases = {
        "release": "shot",
        "score": "made",
        "miss": "missed",
        "bounce": "floor_bounce",
        "tipoff": "period_start",
        "board_hit": "backboard_hit",
        "dribble": "dribble_start",
        "receive": "dribble_end",
    }
    kinds = {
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
        "foul_shooting": "shooting",
        "foul_reach": "reach_in",
        "shot_clock_violation": "shot_clock",
        "backcourt_violation": "backcourt",
    }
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
        name = aliases.get(raw, raw)
        detail = attrs.get("kind")
        if detail in kinds:
            attrs.update(kind=kinds[detail], native_kind=detail)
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
    return _annotate(replay, result)


def _sampled_events(replay, sampled, *, keep_trailing):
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


def _velocity(points, cuts):
    result = np.zeros_like(points)
    for part in np.split(np.arange(len(points)), cuts):
        if len(part) > 1:
            result[part] = np.gradient(points[part], axis=0) * HZ
    return result


def _ball(replay):
    """A visual rigid-body spin model driven by launch and contact velocities."""
    vel = _velocity(replay.ball, replay.meta["cuts"])
    for e in replay.events:
        if "velocity" not in e:
            continue
        k = e["tick"]
        vel[k] = e["velocity"]
        vel[k, 2] -= GRAVITY * (k - e.get("contact_tick", k)) / HZ
    return vel, *rotation_track(replay)


def _actions(frames, events):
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


def _coverage(meta, clock, marks, positions, team, owner, action):
    guard = np.full(len(action), -1, np.int32)
    if team < 0 or clock["paused"] or clock.get("action") in ("retrieve", "rebound"):
        return guard
    defense = np.arange(1 - team, 10, 2)
    for p in defense:
        action[p] = "defense"
    if not meta["defense"].startswith("zone"):
        guard[defense] = 2 * marks + team
    if meta["defense"] == "trap" and owner >= 0:
        distance = np.linalg.norm(positions[defense] - positions[owner], axis=1)
        guard[defense[distance.argsort()[:2]]] = owner
    return guard


def _dribble_phases(replay):
    """Count from a recorded push to its return, including touches between cycles."""
    phases = np.full(len(replay), np.nan)
    start = actor = last = None
    for e in replay.events:
        t, p = e["tick"], e["actor"]
        if e["type"] == "dribble":
            start = last if last is not None and actor == p and t - last <= 16 else t
            actor = p
        elif e["type"] == "receive" and start is not None and p == actor:
            phases[start:t] = np.arange(t - start) / (t - start)
            last, start = t, None
        elif e["type"] in ("gather", "pass", "turnover", "steal", "possession", "catch") and (
            e["type"] != "turnover" or e.get("kind") != "double_dribble"
        ):
            # An illegal second dribble still travels from push to return.
            start = last = None
    return phases


def _situational_actions(replay, ticks, frames, events):
    """Refine generic actions only where the unretargeted play supports the label."""
    # Native velocities span a short interval around the sampled tick. Output
    # FPS and later wrist/foot retargeting must not change the tactical read.
    joints = replay.joints[:, :10]
    roots = joints[:, :, J["pelvis"]]
    v = _velocity(roots[:, :, :2], replay.meta["cuts"])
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
    pads = joints[tick, d][:, _CONTACT[:2]]
    relative = pads[:, :, :2] - body[rows, None, :2]
    along = (relative * lane[:, None]).sum(2) / length2[:, None]
    cross = np.linalg.norm(relative - along[:, :, None] * lane[:, None], axis=2)
    obstructed = (along > 0.25) & (along < 0.9) & (cross < 0.45) & (pads[:, :, 2] > 0.53 * height[d, None])
    denying = (mark != h[rows]) & (np.linalg.norm(delta - lane, axis=1) < 1.7) & obstructed.any(1)
    for k in np.flatnonzero(closing_out | denying):
        action = frames[i[rows[k]]]["action"]
        if action[d[k]] == "defense":
            action[d[k]] = "closeout" if closing_out[k] else "deny"


def _frames(replay, sampled, events, reference=None):
    from .sim.footwork import GatherTracker

    meta = replay.meta
    cuts = meta["cuts"]
    ticks = np.floor(sampled["time"] * HZ + 1e-9).astype(int)
    joints = sampled["joints"]
    pos = joints[:, :, J["pelvis"], :2]
    vel = _velocity(replay.joints[:, :, J["pelvis"], :2], cuts)[ticks]
    left = joints[:, :, J["l_hip"], :2] - joints[:, :, J["r_hip"], :2]
    yaw = np.arctan2(-left[:, :, 0], left[:, :, 1])
    speed = np.linalg.norm(vel, axis=2)
    forward = vel[:, :, 0] * np.cos(yaw) + vel[:, :, 1] * np.sin(yaw)
    air = ~sampled["feet"].any(axis=2)
    loco = np.select(
        [
            air,
            speed < 0.3,
            forward <= -0.45 * speed,
            abs(forward) < 0.45 * speed,
            speed < 1.8,
            speed < 3.3,
            speed < 5.3,
        ],
        ["airborne", "stand", "backpedal", "shuffle", "walk", "jog", "run"],
        "sprint",
    )
    bv, bq, spin = _ball(replay)
    dribble = _dribble_phases(replay)
    frames = []
    possession, score = -1, [0, 0]
    dead = meta["start"] in ("break", "jump_ball", "tipoff")
    loose = False
    tracker = GatherTracker()
    clock = {
        "tick": 0,
        "shot": get_court(meta["court"]).shot_clock,
        "game": {"nba": 720.0, "ncaa": 1200.0}.get(meta["court"], 600.0),
        "paused": True,
    }
    clocks = iter(meta["clocks"])
    upcoming = next(clocks, None)
    changes = iter(events)
    event = next(changes, None)
    marks = np.arange(5)
    previous = -1
    for i, tick in enumerate(ticks):
        time = sampled["time"][i]
        # Follow the 120 Hz log in order. A switch can precede a clock
        # anchor or a gather may span fewer ticks than the sampling interval.
        for t in range(previous + 1, tick + 1):
            while upcoming and upcoming["tick"] <= t:
                clock, upcoming = upcoming, next(clocks, None)
                marks = np.array(clock.get("marks", marks))
            while event and event["tick"] <= t:
                if event["type"] in ("possession_start", "possession_change"):
                    possession = event["team"]
                name = event["type"]
                if name == "switch":
                    a, b = event["player"] // 2, event["other"] // 2
                    attrs = event["attrs"]
                    if "target" in attrs and "other_target" in attrs:
                        marks[a], marks[b] = attrs["target"] // 2, attrs["other_target"] // 2
                    else:
                        marks[a], marks[b] = marks[b], marks[a]
                if name in (
                    "made",
                    "out_of_bounds",
                    "whistle",
                    "period_end",
                    "game_end",
                    "timeout",
                    "break",
                    "restart",
                    "violation",
                ):
                    dead = True
                elif name in ("free_throw", "inbound") or (
                    name == "action" and event["attrs"].get("kind") == "jump_ball_toss"
                ) or (
                    name == "tip" and event["attrs"].get("kind") == "jump_ball"
                ):
                    dead = False
                if name in ("shot", "pass", "catch", "made", "steal", "rebound", "restart"):
                    loose = False
                elif name in ("deflection", "block", "missed"):
                    loose = True
                if event["type"] == "made":
                    score[event["team"]] += event["attrs"]["points"]
                event = next(changes, None)
            pid = int(replay.owner[t])
            if not clock["paused"] and pid >= 0 and clock.get("action") not in ("inbound", "retrieve"):
                dead = False
            if 0 <= pid < 10:
                possession = pid % 2
            held = pid if pid >= 0 and replay.hands[t, pid].any() and np.isnan(dribble[t]) else None
            tracker.update(held, replay.feet[t, pid], i)
        owner = int(sampled["owner"][i])
        if owner >= 0:
            state = "held" if tracker.holder is not None else "dribble"
        else:
            state = "dead" if dead else "loose" if loose else "flight"
        delta = 0.0 if clock["paused"] else time - clock["tick"] / HZ
        game, shot = (max(0.0, clock[k] - delta) for k in ("game", "shot"))
        remaining = {"buzzer_beater": game, "shot_clock_violation": shot}.get(meta["start"])
        n = len(replay.actors)
        action = ["idle"] * n
        guard = _coverage(meta, clock, marks, pos[i], possession, owner, action)
        target = None
        mode = clock.get("action")
        if owner >= 0:
            action[owner] = "hold" if state == "held" else "dribble"
            if mode == "drive" and owner == clock["handler"]:
                action[owner] = "dribble"
            if (mode in ("throw_in", "pass") and clock["target"] >= 0 and owner == clock["handler"]
                    and rules.team_pass(replay.actors, owner, clock["target"])):
                target = clock["target"]
                action[owner] = "inbound_pass" if mode == "throw_in" else "pass_chest"
            if mode == "shoot":
                action[owner] = "jump_shot"
        if meta["start"] in ("tipoff", "jump_ball") and possession < 0:
            for j in (8, 9):
                if air[i, j]:
                    action[j] = "jump_ball"
        frames.append(
            {
                "t": time,
                "joints": joints[i],
                "pos": pos[i],
                "vel": vel[i],
                "yaw": yaw[i],
                "action": action,
                "loco": loco[i].tolist(),
                "airborne": air[i],
                "foot_contact": sampled["feet"][i],
                "hand_contact": sampled["hands"][i],
                "pass_target": target,
                "held_footwork": (tracker.start, tracker.pivot, tracker.steps),
                "held_two_foot": bool(tracker.two_foot),
                "contest_targets": [None] * n,
                "guarding_pid": guard,
                "ball_pos": sampled["ball"][i],
                "ball_vel": bv[tick],
                "ball_quat": bq[tick],
                "ball_spin": spin[tick],
                "ball_state": state,
                "dribble_phase": float(dribble[tick])
                if state == "dribble" and np.isfinite(dribble[tick])
                else None,
                "ball_holder": owner,
                "possession": possession,
                "attack_side": meta.get("attack_sign", 1) * (-1 if possession == 1 else 1),
                "score": tuple(score),
                "buzzer_remaining": remaining,
                "shot_clock": shot,
                "game_clock": game,
                "dead": dead,
                "paused": clock["paused"],
                "cut": any(previous < c <= tick for c in cuts),
            }
        )
        previous = tick
    _actions(frames, events)
    _situational_actions(reference if reference is not None else replay, ticks, frames, events)
    return frames


def _record(options, required, cache_dir, fps):
    """Match the actual export vocabulary, sharing the native replay across FPS and views."""
    sources = [
        Path(__file__),
        Path(__file__).parent / "sim/events.py",
        Path(__file__).parent / "core/court.py",
        *Path(rules.__file__).parent.glob("*.py"),
    ]
    key = stage_key(
        "simulation",
        {
            "options": options,
            "required": required,
            "selection_fps": fps if required else None,
            "numpy": np.__version__,
        },
        sources=sources,
    )
    cache = cache_dir or os.environ.get("SIM2RIM_CACHE_DIR")
    path = Path(cache) / "simulation" / f"{key}.npz" if cache else None
    if path and path.is_file():
        try:
            replay = Replay.load(path)
            if replay.meta["stage_keys"]["simulation"] == key:
                return replay
        except (ValueError, KeyError, EOFError, zipfile.BadZipFile):
            pass

    if required is None:
        replay = rules.simulate(**options)
    else:
        selector = event_selector(required)
        budget = options["max_event_attempts"]
        if type(budget) is not int or budget < 1:
            raise ValueError("max_event_attempts must be a positive integer")
        attempts = []
        for index in range(budget):
            trial = rules.trial_seed(options["seed"], index)
            try:
                candidate = dict(options, seed=trial, max_event_attempts=1)
                if (
                    index and required == "steal" and options["start"] in _DIRECTABLE
                    and options["outcomes"] is None and options["weights"] is None
                ):
                    candidate["outcomes"] = ["steal_pass" if index % 2 else "steal_dribble"]
                replay = rules.simulate(**candidate)
            except rules.EventSearchError as error:
                attempts.extend(error.attempts)
                continue
            record = {"seed": trial}
            attempts.append(record)
            events = _sampled_events(replay, replay.sample(fps), keep_trailing=False)
            if matching_event(events, selector):
                break
            record["rejected"] = f"Missing {required}"
        else:
            error = EventNotFound(f"No observed {required!r} in {budget} attempt(s) from seed {options['seed']}")
            error.attempts = attempts
            raise error
        replay.meta.update(requested_seed=options["seed"], required_events=[required], event_attempts=attempts)
    replay.meta.update(stage_keys={"simulation": key})
    if path:
        replay.save(path)
    return replay


def _request(required_event):
    """Propose a play. Only a matching observation satisfies the selector."""
    start, proposal = rules.preferred_request(required_event)
    if start == "halfcourt":
        start = preferred_start(required_event, "halfcourt")
    start = {
        "fast_break": "transition",
        "drive": "transition",
        "dribble_start": "transition",
        "dribble_end": "transition",
        "floor_bounce": "transition",
        "cut": "horns_split",
        "practice_basket": "pregame_warmup",
        "move": "euro_step",
        "action": "finger_roll",
        "backboard_hit": "running_bank",
        "buzzer": "period_end",
        "gather": "double_dribble",
        "violation": "double_dribble",
        "screen:pnr": "pnr",
    }.get(required_event, start)
    proposal = {
        "camera_cut": "tov_bad_pass_oob",
        "restart": "tov_bad_pass_oob",
        "recovery": "deflection",
        "assist": "alley_oop",
        "rim_hit": "miss_jumper",
        "missed": "miss_jumper",
        "made": "make_jumper",
        "rebound:offensive": "putback",
        "rebound:defensive": "block",
        "putback_attempt": "putback",
        "award": "foul_shooting",
        "steal:strip": "steal_dribble",
        "steal:interception": "steal_pass",
        "foul:reach_in": "foul_reach",
        "foul:shooting": "foul_shooting",
        "violation:travel": "tov_travel",
        "turnover:bad_pass": "tov_bad_pass_oob",
    }.get(required_event, proposal)
    if required_event in OUTCOMES:
        start = "halfcourt"
    event, _, kind = required_event.partition(":")
    if event in ("shot", "shot_start", "made", "missed"):
        if kind == "set_shot":
            opening, make = rules.preferred_request("release:set_shot")
            return opening, "miss_jumper" if event == "missed" else make
        finish = {"jump_shot": "jumper", "layup": "layup", "hook_shot": "hook", "floater": "floater"}.get(kind)
        if finish:
            proposal = ("miss_" if event == "missed" else "make_") + finish
        elif event != "missed":
            proposal = {"dunk": "dunk", "alley_oop_dunk": "alley_oop", "alley_oop_layup": "alley_oop_layup"}.get(kind, proposal)
    # Try natural play before alternating interception and strip on retry.
    return start, None if required_event == "steal" else proposal


def simulate(
    duration=10.0,
    fps=30.0,
    seed=0,
    court="nba",
    start=_DEFAULT_START,
    outcomes=None,
    weights=None,
    defense="man",
    warmup=0.6,
    teams=None,
    n_refs=3,
    progress=None,
    pace=1.0,
    board_shape="rect",
    required_event=None,
    max_event_attempts=8,
    environment=None,
    *,
    fixed_clock=True,
    motion_catalog=None,
    solve_contacts=False,
    autonomous=False,
    cache_dir=None,
    scenario_share=0.2,
    hand="random",
    attack_sign=None,
    keep_baseline=False,
):
    """Sample a recording. Legacy fixed_clock=False still uses native 120 Hz integration."""
    if not isinstance(fixed_clock, bool):
        raise TypeError("fixed_clock must be boolean")
    if type(n_refs) is not int or not 0 <= n_refs <= 3:
        raise ValueError("n_refs must be an integer from zero to three")
    if not n_refs and required_event and event_selector(required_event)[0] == "referee_signal":
        raise EventNotFound("Referee signals require at least one visible official")
    if not np.isfinite(fps) or fps <= 0:
        raise ValueError("fps must be positive and finite")
    if not np.isfinite(warmup) or warmup < 0:
        raise ValueError("warmup must be finite and nonnegative")
    if teams is not None and len(teams) != 2:
        raise ValueError("Supply two teams")
    if board_shape not in ("rect", "fan"):
        raise ValueError("Expected rect or fan backboard")
    # An omitted opening follows the single-game API. The pipeline passes
    # None explicitly to request a seeded choice from the available openings.
    if start is _DEFAULT_START:
        start = None if required_event else "halfcourt"
    if outcomes is not None and len(outcomes) == 0:
        outcomes = None
    if required_event:
        preferred, proposal = _request(required_event)
        if start in (None, "random"):
            start = preferred
            if outcomes is not None and start in (*rules.MOVES, *rules.CALLS):
                from rim.signature import compatible

                first = outcomes.partition(",")[0].strip() if isinstance(outcomes, str) else outcomes[0]
                if not (compatible(start, first) if start in rules.MOVES else first == start):
                    start = "halfcourt"
        if outcomes is None and weights is None and proposal and start in _DIRECTABLE:
            outcomes = [proposal]
    if start in (None, "random") and autonomous:
        start = "halfcourt"
    if required_event == "switch" and defense in (None, "man"):
        defense = "switch"
    options = {
        "start": start,
        "seed": seed,
        "duration": duration,
        "court": court,
        "board_shape": board_shape,
        "environment": environment,
        "n_refs": n_refs,
        "defense": defense,
        "pace": pace,
        "hand": hand,
        "attack_sign": attack_sign,
        "outcomes": outcomes,
        "weights": weights,
        "max_event_attempts": max_event_attempts,
        "scenario_share": scenario_share,
        "autonomous": autonomous,
    }
    options["warmup"] = warmup
    if required_event in (
        "missed:free_throw",
        "hesitation",
        "crossover",
        "pass:skip",
        "backdoor_cut",
        "switch",
        "roll",
        "double_team",
    ):
        options["require_event"] = required_event
    replay = _record(options, required_event, cache_dir, fps)

    def publish(recording, reference=None):
        result = sample(recording, fps, board_shape, required_event=required_event, _reference=reference)
        _roster(result, teams, n_refs)
        from .sim.game import Game

        result["game"] = Game(result)
        return result

    baseline = None
    source = replay
    if motion_catalog is not None or solve_contacts:
        from .sim.motion import postprocess

        if keep_baseline:
            baseline = publish(replay)
        replay = postprocess(replay, motion_catalog, solve_contacts, cache_dir)
    result = publish(replay, source)
    if baseline is not None:
        result["baseline"] = baseline
    if progress:
        count = len(result["frames"])
        for i in range(30, count + 1, 30):
            progress(i, count)
    return result


def _roster(result, teams, n_refs):
    """Keep native player indices stable when omitting one or more officials."""
    if teams is not None:
        for index, team in enumerate(teams):
            numbers = team.get("numbers")
            if numbers is None:
                continue
            if len(numbers) != 5:
                raise ValueError("Each roster needs five numbers")
            for player, number in zip(result["people"][index:10:2], numbers, strict=True):
                player["number"] = int(number)
    if n_refs == 3:
        return
    count = 10 + n_refs
    del result["people"][count:]
    for frame in result["frames"]:
        for key in (
            "joints",
            "pos",
            "vel",
            "yaw",
            "action",
            "loco",
            "airborne",
            "foot_contact",
            "hand_contact",
            "guarding_pid",
            "contest_targets",
        ):
            frame[key] = frame[key][:count]
        if frame["ball_holder"] >= count:
            frame.update(ball_holder=-1, ball_state="dead", held_footwork=(-1, -1, 0), held_two_foot=False)
    for event in result["events"]:
        for key in ("player", "other"):
            if event[key] is not None and event[key] >= count:
                event[key] = None


def sample(replay, fps, board_shape=None, *, required_event=None, _reference=None):
    """Adapt a native rim.game or rim.rules recording without mutating it."""
    if replay.meta.get("source") != "game":
        raise ValueError("Expected a native full-court game replay")
    meta = dict(replay.meta)
    meta.setdefault("start", meta["scenario"])
    meta.setdefault("cuts", [])
    seed = meta.get("requested_seed", meta["seed"])
    court_spec = get_court(meta["court"], board_shape or meta.get("board_shape", "rect"))
    replay = replace(replay, meta=meta)
    meta["defense"] = {"zone_offense": "zone_23", "fullcourt_press": "press"}.get(
        meta["start"], meta["defense"]
    )
    sampled = replay.sample(fps)
    events = _sampled_events(replay, sampled, keep_trailing=True)
    for e in events:
        e["observed"] = bool(e["t"] <= sampled["time"][e["frame"]] + 1e-9)
    frames = _frames(replay, sampled, events, _reference)
    people = [
        {
            "pid": a["id"],
            "team": a["team"],
            "role": a["position"],
            "kind": "player" if a["team"] >= 0 else "referee",
            "number": a.get("number") if a["team"] >= 0 else -1,
            "height": a["height"],
            "build": a.get("build", 1.0),
            "hand": a.get("hand", meta["hand"]),
            "left_handed": a.get("left_handed", a.get("hand", meta["hand"]) == "left"),
        }
        for a in replay.actors
    ]
    clock = {
        "tick_hz": HZ,
        "ticks": len(replay),
        "initial_seed": seed,
        "simulation_seed": meta["seed"],
        "attempts": len(meta.get("event_attempts", [None])),
    }
    result = {
        "people": people,
        "frames": frames,
        "events": events,
        "clock": clock,
        "fps": fps,
        "t0": 0.0,
        "court": court_spec,
        "replay_metadata": dict(meta, defense_scheme=meta["defense"]),
    }
    if required_event:
        match = matching_event((e for e in events if e["observed"]), event_selector(required_event))
        if match is None:
            raise EventNotFound(f"No sampled frame observes {required_event!r}")
        result["selection"] = {
            "required_event": required_event,
            "initial_seed": seed,
            "simulation_seed": meta["seed"],
            "attempts": clock["attempts"],
            "frame": match["frame"],
            "tick": match["tick"],
            "type": match["type"],
        }
    return result
