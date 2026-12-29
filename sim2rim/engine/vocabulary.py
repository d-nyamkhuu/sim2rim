"""Names of openings, finishes and calls that every play shares. Imports nothing from the engine."""

CORE = ("halfcourt", "jump_ball", "inbound", "transition", "free_throw")
PHASES = ("pregame_warmup", "tipoff", "timeout", "break", "period_end", "game_end")
SETS = (
    "pnr",
    "dho",
    "pindown",
    "horns_split",
    "post_iso",
    "drive_kick",
    "zone_offense",
    "fullcourt_press",
)
MOVES = (
    "onehand_dunk",
    "finger_roll",
    "reverse_layup",
    "euro_step",
    "pump_fake_drive",
    "spin_move",
    "behind_back_drive",
    "stepback_three",
    "running_bank",
    "outlet_break",
)
CALLS = (
    "buzzer_beater",
    "toe_on_line",
    "shot_clock_violation",
    "goaltending",
    "moving_screen",
    "double_dribble",
    "three_seconds",
    "backcourt_violation",
    "tov_charge",
)
STARTS = CORE + PHASES + SETS + MOVES + CALLS

OUTCOMES = (
    "make_jumper",
    "miss_jumper",
    "make_three",
    "miss_three",
    "make_layup",
    "miss_layup",
    "make_floater",
    "miss_floater",
    "make_hook",
    "dunk",
    "alley_oop",
    "putback",
    "block",
    "steal_pass",
    "steal_dribble",
    "deflection",
    "tov_bad_pass_oob",
    "tov_travel",
    "tov_charge",
    "tov_step_out",
    "foul_shooting",
    "foul_reach",
    "and_one",
)


# Available to directed plays without changing the public weighted distribution.
EXTRA_FINISHES = ("miss_hook", "alley_oop_layup")


# Relative frequencies for the public director. Overrides are sparse patches.
DEFAULT_WEIGHTS = {
    "make_jumper": 0.10,
    "miss_jumper": 0.12,
    "make_three": 0.08,
    "miss_three": 0.12,
    "make_layup": 0.08,
    "miss_layup": 0.05,
    "make_floater": 0.025,
    "miss_floater": 0.02,
    "make_hook": 0.015,
    "dunk": 0.05,
    "alley_oop": 0.01,
    "putback": 0.015,
    "block": 0.06,
    "steal_pass": 0.05,
    "steal_dribble": 0.04,
    "deflection": 0.02,
    "tov_bad_pass_oob": 0.03,
    "tov_travel": 0.02,
    "tov_charge": 0.02,
    "tov_step_out": 0.015,
    "foul_shooting": 0.04,
    "foul_reach": 0.02,
    "and_one": 0.015,
}


class Infeasible(ValueError):
    """A valid request failed for one draw of motion or play parameters."""
