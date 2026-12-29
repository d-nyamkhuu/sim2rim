"""Project native clock anchors, game events and contact history onto production frames."""

from __future__ import annotations

import numpy as np

from ..core.court import get_court
from ..core.frames import check_frame
from ..engine import rules
from ..engine.timeline import HZ, J, Replay
from .footwork import GatherTracker
from .replay_actions import apply_event_actions, refine_situational_actions
from .replay_kinematics import ball_motion, dribble_phases, locomotion, velocity


class _PlayState:
    """Mutable state carried across native ticks, including ticks between output frames."""

    def __init__(self, start):
        self.possession = -1
        self.score = [0, 0]
        self.dead = start in ("break", "jump_ball", "tipoff")
        self.loose = False
        self.marks = np.arange(5)

    def apply_event(self, event):
        name = event["type"]
        if name in ("possession_start", "possession_change"):
            self.possession = event["team"]
        if name == "switch":
            a, b = event["player"] // 2, event["other"] // 2
            attrs = event["attrs"]
            if "target" in attrs and "other_target" in attrs:
                self.marks[a], self.marks[b] = attrs["target"] // 2, attrs["other_target"] // 2
            else:
                self.marks[a], self.marks[b] = self.marks[b], self.marks[a]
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
            self.dead = True
        elif name in ("free_throw", "inbound") or (
            name == "action" and event["attrs"].get("kind") == "jump_ball_toss"
        ) or (
            name == "tip" and event["attrs"].get("kind") == "jump_ball"
        ):
            self.dead = False
        if name in ("shot", "pass", "catch", "made", "steal", "rebound", "restart"):
            self.loose = False
        elif name in ("deflection", "block", "missed"):
            self.loose = True
        if name == "made":
            self.score[event["team"]] += event["attrs"]["points"]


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


def sampled_frames(replay: Replay, sampled: dict, events: list[dict], reference: Replay | None = None) -> list[dict]:
    """Advance the log at 120 Hz, then apply action windows across the sampled frames."""
    meta = replay.meta
    cuts = meta["cuts"]
    ticks = np.floor(sampled["time"] * HZ + 1e-9).astype(int)
    joints = sampled["joints"]
    pos = joints[:, :, J["pelvis"], :2]
    vel = velocity(replay.joints[:, :, J["pelvis"], :2], cuts)[ticks]
    yaw, air, loco = locomotion(joints, sampled["feet"], vel)
    bv, bq, spin = ball_motion(replay)
    dribble = dribble_phases(replay)
    frames = []
    play = _PlayState(meta["start"])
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
    previous = -1
    for i, tick in enumerate(ticks):
        time = sampled["time"][i]
        # Follow the 120 Hz log in order. A switch can precede a clock
        # anchor or a gather may span fewer ticks than the sampling interval.
        for t in range(previous + 1, tick + 1):
            while upcoming and upcoming["tick"] <= t:
                clock, upcoming = upcoming, next(clocks, None)
                play.marks = np.array(clock.get("marks", play.marks))
            while event and event["tick"] <= t:
                play.apply_event(event)
                event = next(changes, None)
            pid = int(replay.owner[t])
            if not clock["paused"] and pid >= 0 and clock.get("action") not in ("inbound", "retrieve"):
                play.dead = False
            if 0 <= pid < 10:
                play.possession = pid % 2
            held = pid if pid >= 0 and replay.hands[t, pid].any() and np.isnan(dribble[t]) else None
            tracker.update(held, replay.feet[t, pid], i)
        owner = int(sampled["owner"][i])
        if owner >= 0:
            state = "held" if tracker.holder is not None else "dribble"
        else:
            state = "dead" if play.dead else "loose" if play.loose else "flight"
        delta = 0.0 if clock["paused"] else time - clock["tick"] / HZ
        game, shot = (max(0.0, clock[k] - delta) for k in ("game", "shot"))
        remaining = {"buzzer_beater": game, "shot_clock_violation": shot}.get(meta["start"])
        n = len(replay.actors)
        action = ["idle"] * n
        guard = _coverage(meta, clock, play.marks, pos[i], play.possession, owner, action)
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
        if meta["start"] in ("tipoff", "jump_ball") and play.possession < 0:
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
                "possession": play.possession,
                "attack_side": meta.get("attack_sign", 1) * (-1 if play.possession == 1 else 1),
                "score": tuple(play.score),
                "buzzer_remaining": remaining,
                "shot_clock": shot,
                "game_clock": game,
                "dead": play.dead,
                "paused": clock["paused"],
                "cut": any(previous < c <= tick for c in cuts),
            }
        )
        previous = tick
    check_frame(frames[0], len(replay.actors))
    apply_event_actions(frames, events)
    refine_situational_actions(reference if reference is not None else replay, ticks, frames, events)
    return frames
