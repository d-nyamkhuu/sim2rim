"""Deterministic, evidence-indexed play-by-play narration and QA pair generation."""
from __future__ import annotations

import json
import os

_NAMES = {
    "pnr": "pick-and-roll", "dho": "dribble handoff", "pindown": "pin-down", "post_iso": "post isolation",
    "zone_23": "2–3 zone", "zone_32": "3–2 zone", "illegal_screen": "a moving screen",
    "shot_clock": "a shot-clock violation", "three_seconds": "an offensive three-second violation",
    "backcourt": "a backcourt violation", "man": "man-to-man", "dunk_onehand": "one-handed dunk", "euro_step": "Euro step",
}
_SOLO_PHRASES = {
    "inbound_setup": "sets up to inbound", "free_throw_setup": "takes the free-throw line",
    "recovery": "recovers the ball", "catch": "catches the pass", "rebound": "collects the rebound",
    "steal": "steals the ball", "block": "blocks the shot", "pump_fake": "pump fakes",
    "spin_move": "uses a spin move", "hesitation": "hesitates", "crossover": "crosses over",
    "behind_back": "dribbles behind the back", "drive": "drives toward the basket",
    "backdoor_cut": "cuts backdoor", "turnover": "turns the ball over",
}
_PHASE_SENTENCES = {
    "timeout": "Play stops for a timeout", "warmup": "The teams warm up", "break": "The teams take a break",
    "game_end": "The game ends", "period_start": "The period starts", "period_end": "The period ends",
}
_EXCHANGE_VERBS = {
    "handoff": "hands the ball to", "double_team": "joins the double-team on",
    "switch": "switches assignments with", "screen": "sets a screen for",
}
_label = lambda v: _NAMES.get(v, v.replace("_", " "))


def write_play_by_play(clip_dir: str, clip: dict, frames: list[dict]) -> None:
    """Write `labels/play_by_play.json` with deterministic captions and evidence-indexed QA pairs."""
    teams = {t.get("team", i): t.get("abbr") for i, t in enumerate(clip.get("teams", []))}
    players = {p["pid"]: p for p in clip["people"]}
    team = lambda t: teams.get(t) or f"Team {t}"
    actor = lambda pid: "The referee" if players[pid]["kind"] == "referee" else f"{team(players[pid]['team'])} {players[pid]['role']} #{players[pid]['number']}"

    narration, qa, last_shot = [], [], None
    for row in frames:
        fi, time = row["frame"], row["time"]
        question = lambda cat, prompt, ans, ev=None: qa.append(
            dict(question=f"At {time:g} seconds, {prompt}?", answer=str(ans), category=cat, evidence_frames=ev or [fi]))
        observed = [e for e in row["events"] if e.get("observed", True)]
        for e in observed:
            kind, attrs, pid, dst = e["type"], e["attrs"], e["player"], e["other"]
            who, other, detail, sentence = (actor(pid) if pid in players else None), (actor(dst) if dst in players else None), attrs.get("kind"), None
            if kind in ("possession_change", "recovery", "catch", "out_of_bounds", "shot_start"):
                last_shot = None
            if kind == "possession_start":
                last_shot, sentence = None, f"{team(e['team'])} opens the possession"
                for key, fmt, cat, qtxt in (
                    ("play_type", " with a {} set", "tactics", "which offensive set begins"),
                    ("defense_scheme", " against {} defense", "defense", "which defensive scheme faces the offense"),
                    ("pnr_coverage", " in {} coverage", "defense", "how does the defense cover the pick-and-roll"),
                ):
                    if attrs.get(key):
                        val = _label(attrs[key])
                        sentence += fmt.format(val)
                        question(cat, qtxt, val)
            elif kind == "jump_ball":
                sentence = "The ball goes up for the jump ball"
                question("action", "how does play begin", "jump ball")
            elif kind == "tip" and who and other:
                sentence = f"{who} tips the ball toward {other}"
                question("identity", "who tips the ball", who)
            elif kind == "shot_start" and who:
                sentence = f"{who} gathers for a {_label(detail or 'shot')}"
                question("identity", "who gathers to shoot", who)
            elif kind == "shot" and who:
                last_shot = e
                pts = attrs.get("points")
                attempt = {1: "free throw", 2: "2-pointer", 3: "3-pointer"}.get(pts, "shot")
                desc = ("fadeaway " if attrs.get("fadeaway") else "") + (_label(detail) if detail else "shot")
                gap = attrs.get("closest_defender_dist_m")
                pressure = ("contested" if gap < 1.83 else "open") if gap is not None else None
                sentence = f"{who} releases a {desc} ({attempt}" + (f", {pressure})" if pressure else ")")
                question("identity", "who releases the shot", who)
                if detail:
                    question("action", f"which shooting technique does {who} use", desc)
                if pts:
                    question("shot_analytics", "how many points is the attempt worth", pts)
                if pressure:
                    question("shot_analytics", "is the shot open or contested by defender distance", pressure)
            elif kind == "backboard_hit" and last_shot:
                sentence = f"{actor(last_shot['player'])} banks the shot off the backboard"
                question("shot_analytics", "what surface does the bank attempt hit", "backboard", [last_shot["frame"], fi])
            elif kind in ("made", "missed") and who:
                sentence = f"{who} {'scores' if kind == 'made' else 'misses'}"
                if kind == "made" and attrs.get("points"):
                    sentence += f" for {attrs['points']} point" + ("s" if attrs["points"] != 1 else "")
                if attrs.get("awarded"):
                    sentence += " on the goaltending award"
                last_shot = None
            elif kind == "buzzer_beater" and who:
                sentence = f"{who} beats the buzzer by {attrs['margin_s']:.2f} seconds"
            elif kind == "toe_on_line" and who:
                sentence = f"{who} had a toe on the arc and scores a long two"
            elif kind == "referee_signal" and detail:
                sentence = f"The referee signals {_label(detail)}"
                question("officiating", "what does the referee signal", _label(detail))
            elif kind in ("violation", "whistle", "foul"):
                if kind == "whistle" and any(v["type"] in ("violation", "foul") and v["attrs"].get("kind") == detail for v in observed):
                    continue
                reason = _label(detail or kind)
                sentence = f"The officials call {reason}" + (f" on {who}" if who and kind != "whistle" else "")
                if detail == "offensive_charge" and other:
                    sentence += f" as {other} takes the charge and falls backward"
                question("officiating", "what is the call", reason)
            elif kind in ("pass", *_EXCHANGE_VERBS) and who and other:
                if kind == "pass" and detail == "handoff" and any(v["type"] == "handoff" for v in observed):
                    continue
                verb = (f"throws a {_label(detail)} pass to" if detail else "passes to") if kind == "pass" else _EXCHANGE_VERBS[kind]
                sentence = f"{who} {verb} {other}"
                question("defense" if kind in ("double_team", "switch") else "action", f"who {verb} {other}", who)
                if kind == "double_team":
                    question("identity", "which player draws the double-team", other)
                if kind == "pass" and detail:
                    question("action", f"what type of pass does {who} attempt", _label(detail))
                if kind in ("pass", "handoff"):
                    last_shot = None
            elif kind in _SOLO_PHRASES and who:
                if kind == "catch" and detail == "handoff":
                    continue
                sentence = f"{who} {_SOLO_PHRASES[kind]}"
                question("action", f"who {_SOLO_PHRASES[kind]}", who)
                if kind in ("rebound", "block", "steal", "turnover"):
                    last_shot = None
            elif kind in _PHASE_SENTENCES:
                sentence = _PHASE_SENTENCES[kind]
                question("action", "what phase of play is recorded", _label(kind))
            if sentence:
                narration.append(dict(frame=fi, time=time, event=kind, text=sentence + "."))

    if frames and (not narration or not qa):
        row = frames[0]
        state, holder = row["game"]["ball_state"], row["game"]["ball_holder"]
        if holder in players and state in ("dribble", "held"):
            answer = actor(holder)
            text, prompt, category = f"{answer} controls the ball.", "Who controls the ball in the opening frame?", "identity"
        else:
            answer = _label(state)
            text = {"flight": "The ball is in flight.", "loose": "The ball is loose.", "dead": "Play is stopped."}.get(state, f"The ball state is {answer}.")
            prompt, category = "What is the ball state in the opening frame?", "action"
        narration.insert(0, dict(frame=0, time=row["time"], event="ball_state", text=text))
        qa.insert(0, dict(question=prompt, answer=answer, category=category, evidence_frames=[0]))

    with open(os.path.join(clip_dir, "labels", "play_by_play.json"), "w") as f:
        json.dump(dict(narration=narration, qa_pairs=qa), f, ensure_ascii=False, indent=2)
