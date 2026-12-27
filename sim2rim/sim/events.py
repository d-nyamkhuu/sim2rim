"""Observed events used by simulation selection and label export."""

EVENT_LABELS = ["jump_ball", "tip", "possession_start", "possession_change", "inbound", "inbound_setup", "dribble_start",
                "dribble_end", "crossover", "pass", "catch", "screen", "roll", "cut", "drive", "fast_break",
                "shot_start", "shot", "made", "missed", "block", "rebound", "assist", "steal", "turnover", "deflection",
                "recovery", "foul", "and_one", "violation", "whistle", "out_of_bounds", "referee_signal",
                "free_throw_setup", "free_throw", "putback_attempt", "rim_hit", "backboard_hit", "floor_bounce",
                "camera_cut", "warmup", "period_start", "timeout", "timeout_end", "break", "period_end", "game_end",
                "handshake", "stepback", "pump_fake", "contest", "behind_back", "hesitation", "spin_move",
                "switch", "handoff", "double_team", "backdoor_cut", "buzzer_beater", "toe_on_line",
                "action", "award", "buzzer", "gather", "land", "move", "net", "post_up", "practice_basket", "restart", "takeoff"]

# Outcome names are convenient selectors too. Match the recorded result, including the
# shot value, so a made two cannot satisfy a request for a made three.
OUTCOME_EVENTS = {
    "dunk": ("made", ("dunk", "dunk_onehand"), None),
    "alley_oop_layup": ("made", "alley_oop_layup", 2),
    "alley_oop": ("made", ("alley_oop_dunk", "alley_oop_layup"), None),
    "putback": ("putback_attempt", None, None),
    "steal_pass": ("steal", "interception", None),
    "steal_dribble": ("steal", "strip", None),
    "tov_bad_pass_oob": ("turnover", "bad_pass", None),
    "tov_travel": ("violation", "travel", None),
    "tov_charge": ("foul", "offensive_charge", None),
    "tov_step_out": ("turnover", "stepped_out_of_bounds", None),
    "foul_shooting": ("foul", "shooting", None),
    "foul_reach": ("foul", "reach_in", None),
}
for suffix, kind, points in (("three", "jump_shot", 3), ("jumper", "jump_shot", 2),
                             ("layup", ("layup", "finger_roll", "reverse_layup", "euro_step"), 2), ("floater", "floater", 2), ("hook", "hook_shot", 2)):
    for prefix, event in (("make", "made"), ("miss", "missed")):
        OUTCOME_EVENTS[f"{prefix}_{suffix}"] = (event, kind, points)


SHOWCASES = {"onehand_dunk": ("made", "dunk_onehand", 2),
             "finger_roll": ("made", "finger_roll", 2), "reverse_layup": ("made", "reverse_layup", 2),
             "euro_step": ("made", "euro_step", 2), "pump_fake_drive": ("drive", "pump_fake", None),
             "spin_move": ("spin_move", None, None), "behind_back_drive": ("behind_back", None, None)}
OFFICIATING_STARTS = {
    "buzzer_beater": ("buzzer_beater", None, None), "toe_on_line": ("toe_on_line", None, 2),
    "shot_clock_violation": ("violation", "shot_clock", None), "goaltending": ("violation", "goaltending", None),
    "moving_screen": ("foul", "illegal_screen", None), "double_dribble": ("violation", "double_dribble", None),
    "three_seconds": ("violation", "three_seconds", None), "backcourt_violation": ("violation", "backcourt", None),
    "tov_charge": OUTCOME_EVENTS["tov_charge"],
}
OUTCOME_EVENTS.update(OFFICIATING_STARTS)
OUTCOME_EVENTS.update(SHOWCASES)


class EventNotFound(ValueError):
    """The requested event did not occur within the candidate budget."""


def preferred_start(event, default):
    """Choose a relevant opening when the caller left the start mode open."""
    if event is None:
        return default
    kind, detail, _ = event_selector(event)
    for start, (observed, variant, _) in OFFICIATING_STARTS.items():
        if kind == observed and detail == variant:
            return start
    for start, (observed, variant, _) in SHOWCASES.items():
        if (kind == observed and detail == variant) or (variant and detail == variant and kind in ("shot_start", "shot")):
            return start
    if detail == "free_throw" and kind in ("shot_start", "shot", "made", "missed"):
        return "free_throw"
    starts = {"pump_fake": "pump_fake_drive", "stepback": "stepback_three", "jump_ball": "jump_ball", "tip": "jump_ball", "warmup": "pregame_warmup",
              "period_start": "tipoff", "timeout": "timeout", "timeout_end": "timeout",
              "break": "break", "period_end": "period_end", "game_end": "game_end", "handshake": "game_end",
              "free_throw": "free_throw", "free_throw_setup": "free_throw", "inbound": "inbound",
              "inbound_setup": "inbound"}
    if kind in ("handoff", "double_team", "backdoor_cut", "switch"):
        return {"handoff": "dho", "double_team": "post_iso", "backdoor_cut": "horns_split", "switch": "pnr"}[kind]
    if kind == "pass" and detail in ("skip", "handoff"):
        return "post_iso" if detail == "skip" else "dho"
    if kind == "screen" and detail == "pindown":
        return "pindown"
    if kind == "pass" and detail == "outlet":
        return "outlet_break"
    return starts.get(kind, default if default in ("halfcourt", "transition", "inbound", "jump_ball") else "halfcourt")


def event_selector(name):
    if name in OUTCOME_EVENTS:
        return OUTCOME_EVENTS[name]
    event, sep, kind = name.partition(":")
    if event not in EVENT_LABELS or (sep and (not kind or ":" in kind)):
        raise ValueError(f"Unknown event selector {name!r}. Use a listed event, event:kind or possession outcome.")
    return event, kind or None, None


def after_last_sample(row, clock, last_time):
    """A v1 fixed-clock event may be clamped to a frame preceding its tick."""
    hz = clock.get("tick_hz")
    if not hz or "tick" not in row:
        return False
    return row["tick"] / hz + clock.get("tick_offset_s", 0.0) > last_time + 1e-9


def matching_event(events, selector):
    event_type, kind, points = selector
    kinds = kind if isinstance(kind, tuple) else (kind,)
    for event in events:
        attrs = event.get("attrs", {})
        set_shot = kind == "set_shot" and attrs.get("native_kind") == "set_shot"
        if (event["type"] == event_type and (kind is None or attrs.get("kind") in kinds or set_shot)
                and (points is None or attrs.get("points") == points)):
            return event
    return None
