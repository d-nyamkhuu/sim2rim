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


def sample_outcome(seed: int, weights: Mapping[str, float], possession=0) -> str:
    """Reproducible weighted sample, independent of user dictionary order."""
    if not weights or set(weights).difference(OUTCOMES):
        raise ValueError("Supply a nonempty mapping of outcome names to weights")
    p = np.array([weights.get(name, 0.0) for name in OUTCOMES], float)
    if p.ndim != 1 or not np.isfinite(p).all() or min(p) < 0 or max(p) <= 0:
        raise ValueError("Expected finite nonnegative weights with positive total")
    p /= max(p)
    return str(rng(seed, f"outcome:{possession}").choice(OUTCOMES, p=p / p.sum()))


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


def trial_seed(seed: int, index: int) -> int:
    """Attempt zero replays the requested seed. Retries use separate streams."""
    if index < 0:
        raise ValueError("Negative attempt index")
    return (
        seed
        if not index
        else int(rng(seed, f"event_attempt:{index}").integers(1, 2**63))
    )


def search(run, seed: int, required, limit: int):
    """Run independent simulations, retaining the complete rejection history."""
    if type(limit) is not int or limit < 1:
        raise ValueError("max_event_attempts must be a positive integer")
    wanted = _names(required)
    attempts = []
    for index in range(limit):
        trial = trial_seed(seed, index)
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
            if e["type"] in ("foul", "violation") and e.get("kind"):
                found.add(e["kind"])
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


def _direct(game, start, outcome):
    """Run only the requested portion. Autonomous reads take over afterwards."""
    from . import staging

    if start in MOVES or outcome in (
        "dunk",
        "alley_oop",
        "putback",
        "block",
        "make_floater",
        "miss_floater",
        "make_hook",
    ):
        from . import signature

        if start not in (*MOVES, "halfcourt"):
            raise ValueError(
                f"{outcome} requires a halfcourt or compatible signature start"
            )
        return signature.opening(game, start, outcome)
    if start in CALLS or outcome in OUTCOMES[13:]:
        from . import whistles

        if start not in (*CALLS, "halfcourt"):
            raise ValueError(f"{outcome} requires a halfcourt or compatible call start")
        return whistles.opening(game, start, outcome)
    return staging.opening(game, start, outcome)


def simulate(
    start="halfcourt",
    seed=1,
    *,
    outcomes=None,
    weights=None,
    require_event=None,
    max_event_attempts=8,
    scenario_share=0.2,
    autonomous=False,
    **options,
):
    """Play a fixed-clock clip, optionally searching for committed event names.

    Outcome lists address successive possessions. They never lengthen the
    requested recording. To insist an action fits the clip use require_event.
    """
    from . import game

    if not 0 <= scenario_share <= 1:
        raise ValueError("scenario_share must be a probability in [0, 1]")
    ordered = _names(outcomes)
    unknown = set(ordered).difference(OUTCOMES)
    if unknown:
        raise ValueError(f"Unknown outcomes {sorted(unknown)}")
    if weights is not None and ordered:
        raise ValueError("Choose weights or explicit outcomes")
    if start not in (*STARTS, "random", None, "live", "layup", "stepback", "outlet"):
        raise ValueError(f"Unknown start {start}")
    required = _names(require_event)
    # Turn an outcome predicate into a play request, then check the recording.
    if not ordered and weights is None and start in (None, "random", "halfcourt"):
        ordered = tuple(name for name in required if name in OUTCOMES)

    def run(trial):
        actual = start
        if start in (None, "random"):
            choices = rng(trial, "start")
            pool = (
                PHASES + CALLS
                if choices.random() < scenario_share
                else CORE + SETS + MOVES
            )
            actual = (
                "halfcourt"
                if ordered or weights is not None
                else str(choices.choice(pool))
            )
        played = []

        def opener(state):
            idx = state.possession
            name = actual if not idx else "halfcourt"
            result = ordered[idx] if idx < len(ordered) else None
            if weights is not None:
                result = sample_outcome(trial, weights, idx)
            if name == "halfcourt" and result is None:
                return
            played.append(
                {
                    "tick": state.floor.t,
                    "possession": idx,
                    "start": name,
                    "outcome": result,
                }
            )
            _direct(state, name, result)

        special = actual in ("live", "layup", "stepback", "outlet")
        if special and (ordered or weights is not None):
            raise ValueError(f"Explicit outcomes require one of {STARTS}")
        candidate = game.simulate(
            actual if special else "live",
            trial,
            opening=None if special else opener,
            **options,
        )
        candidate.meta.update(
            start=actual,
            directed_requests=played,
            autonomous=bool(autonomous and not played),
        )
        return candidate

    return search(run, seed, required, max_event_attempts)
