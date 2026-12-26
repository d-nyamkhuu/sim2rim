"""Basketball requests and event predicates. Only realized events qualify."""

from collections.abc import Mapping, Sequence

import numpy as np

from .timeline import rng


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


def sample_outcome(seed: int, weights: Mapping[str, float]) -> str:
    """Reproducible weighted sample, independent of user dictionary order."""
    if not weights or set(weights).difference(OUTCOMES):
        raise ValueError("Supply a nonempty mapping of outcome names to weights")
    p = np.array([weights.get(name, 0.0) for name in OUTCOMES], float)
    if p.ndim != 1 or not np.isfinite(p).all() or min(p) < 0 or max(p) <= 0:
        raise ValueError("Expected finite nonnegative weights with positive total")
    p /= max(p)
    return str(rng(seed, "outcome").choice(OUTCOMES, p=p / p.sum()))


def _names(values: str | Sequence[str] | None) -> tuple[str, ...]:
    if values is None:
        return ()
    if isinstance(values, str):
        values = values.split(",")
    if not all(isinstance(name, str) and name.strip() for name in values):
        raise ValueError("Expected nonempty name")
    return tuple(name.strip() for name in values)


class EventSearchError(ValueError):
    def __init__(self, attempts):
        self.attempts = attempts
        record = attempts[-1]
        super().__init__(
            f"Exhausted {len(attempts)} attempts. Last attempt "
            f"(seed {record['seed']}): {record['rejected']}"
        )


def search(run, seed: int, required, limit: int):
    """Run independent simulations, retaining the complete rejection history."""
    if type(limit) is not int or limit < 1:
        raise ValueError("max_event_attempts must be a positive integer")
    wanted = _names(required)
    attempts = []
    for index in range(limit):
        trial = seed + index
        record = {"seed": trial}
        attempts.append(record)
        try:
            replay = run(trial)
        except Infeasible as exc:
            record["rejected"] = str(exc)
            continue
        found = set()
        for e in replay.events:
            names = [e["type"]]
            if e["type"] == "score":
                names.append("made")
            if e["type"] == "miss":
                names.append("missed")
            for name in names:
                found.add(name)
                if e.get("kind"):
                    found.add(f"{name}:{e['kind']}")
            if e.get("outcome"):
                found.add(e["outcome"])
        missing = [name for name in wanted if name not in found]
        if missing:
            record["rejected"] = "Missing " + ", ".join(missing)
            continue
        replay.meta.update(
            requested_seed=seed, required_events=list(wanted), event_attempts=attempts
        )
        return replay
    raise EventSearchError(attempts)


class Infeasible(ValueError):
    """A valid request failed for one draw of motion or play parameters."""
