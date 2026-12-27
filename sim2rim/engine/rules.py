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


def _random_start(seed, share):
    phases = rng(seed, "game_phase")
    if phases.random() < share:
        return str(phases.choice(PHASES))
    return str(rng(seed, "start").choice((*CORE, "halfcourt")))


def _defense(seed, defense):
    if defense in (None, "random"):
        return str(
            rng(seed, "coverage").choice(
                ("man", "zone_23", "zone_32", "press"), p=(0.55, 0.20, 0.12, 0.13)
            )
        )
    return defense


def sample_outcome(seed: int, weights: Mapping[str, float], possession=0) -> str:
    """Reproducible weighted sample, independent of user dictionary order."""
    if not isinstance(weights, Mapping) or set(weights).difference(OUTCOMES):
        raise ValueError("Supply a mapping of outcome names to weights")
    p = np.array([weights.get(name, DEFAULT_WEIGHTS[name]) for name in OUTCOMES], float)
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


def team_pass(actors, passer, target):
    """A pass attempt is directed to a teammate, even if it is intercepted."""
    if not 0 <= passer < len(actors) or actors[passer]["team"] < 0:
        return False
    # Native preview plays omit the intended receiver on the launch event.
    return target is None or (
        0 <= target < len(actors) and passer != target
        and actors[passer]["team"] == actors[target]["team"]
    )


def classify_transfers(events, actors):
    """Distinguish administrative exchanges while retaining native flight events."""
    recipient = None
    for event in events:
        action = None
        actor = event.get("actor")
        if event["type"] == "pass":
            recipient = None
            if event.get("kind") == "jump_ball":
                action = "jump_ball_toss"
            elif actor is not None and not team_pass(actors, actor, event.get("target")):
                recipient = event.get("target")
                action = "dead_ball_transfer"
        elif event["type"] == "catch":
            if actor is not None and actor == recipient:
                action = "dead_ball_receipt"
            recipient = None
        yield event, action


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
        for e, transfer in classify_transfers(replay.events, getattr(replay, "actors", ())):
            if transfer:
                continue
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

    if start in MOVES:
        from . import signature

        return signature.opening(game, start, outcome)
    if start in CALLS:
        from . import whistles

        return whistles.opening(game, start, outcome)
    if outcome in (*OUTCOMES[6:], *EXTRA_FINISHES) and start in (*SETS, *CORE[:-1], "tipoff"):
        # Run the requested opening before aiming the finish from the resulting
        # possession. The handlers and rim are read from the current game state.
        staging.opening(game, start, None)
        if game.t >= game.end:
            return
        if outcome in (*OUTCOMES[6:13], *EXTRA_FINISHES):
            from . import signature

            return signature.opening(game, "halfcourt", outcome)
        from . import whistles

        return whistles.opening(game, "halfcourt", outcome)
    return staging.opening(game, start, outcome)


def preferred_request(name):
    """Plan a compatible signal or phase only if the caller left the opening open."""
    if name in (*OUTCOMES, *EXTRA_FINISHES):
        return "halfcourt", name
    start = {
        "referee_signal:timeout": "timeout",
        "referee_signal:ref_count": "inbound",
        "action:hands_on_knees": "break",
        "action:call_for_ball": "post_iso",
        "referee_signal:goaltending": "goaltending",
        "referee_signal:ref_whistle": "double_dribble",
        "jump_ball": "jump_ball",
        "period_start": "tipoff",
        "tip": "jump_ball",
        "timeout": "timeout",
        "timeout_end": "timeout",
        "handshake": "game_end",
        "warmup": "pregame_warmup",
        "period_end": "period_end",
        "game_end": "game_end",
        "break": "break",
        "pass:bounce": "inbound",
        "inbound": "inbound",
        "stepback": "stepback_three",
        "free_throw": "free_throw",
        "made:free_throw": "free_throw",
        "missed:free_throw": "free_throw",
        "pass:handoff": "dho",
        "handoff": "dho",
        "post_up": "post_iso",
        "screen": "pnr",
        "screen:pindown": "pindown",
        "pass:skip": "post_iso",
        "pass:onehand": "drive_kick",
        "release:set_shot": "zone_offense",
        "double_team": "post_iso",
        "backdoor_cut": "horns_split",
        "roll": "pnr",
    }.get(name, "halfcourt")
    outcome = {
        "referee_signal": "tov_travel",
        "referee_signal:ref_three": "make_three",
        "turnover:offensive_foul": "tov_charge",
        "action:charge_fall": "tov_charge",
        "action:box_out": "miss_jumper",
        "release:set_shot": "make_jumper",
        "action:clap": "make_three",
        "action:celebrate": "make_three",
        "action:fist_pump": "make_layup",
        "referee_signal:ref_travel": "tov_travel",
        "referee_signal:ref_charge": "tov_charge",
        "referee_signal:ref_point": "tov_step_out",
        "referee_signal:ref_foul": "foul_reach",
        "steal": "steal_pass",
        "steal:pass": "steal_pass",
        "steal:dribble": "steal_dribble",
        "pass:lob": "alley_oop",
        "foul": "foul_reach",
        "turnover": "tov_travel",
        "whistle": "foul_reach",
        "out_of_bounds": "tov_bad_pass_oob",
        "rebound": "miss_jumper",
    }.get(name)
    return start, outcome


_UNSET = object()


def simulate(
    start=_UNSET,
    seed=1,
    *,
    outcomes=None,
    weights=None,
    require_event=None,
    max_event_attempts=8,
    scenario_share=0.2,
    autonomous=False,
    n_refs=3,
    **options,
):
    """Play a fixed-clock clip, optionally searching for committed event names.

    Outcome lists address successive possessions. After a free-throw
    opening the first request goes to the next live possession. Requests
    never lengthen the recording. To insist an action fits the clip use require_event.
    """
    from . import game, gestures, moves

    if type(n_refs) is not int or not 0 <= n_refs <= 3:
        raise ValueError("n_refs must be an integer from zero to three")
    if not 0 <= scenario_share <= 1:
        raise ValueError("scenario_share must be a probability in [0, 1]")
    ordered = _names(outcomes)
    unknown = set(ordered).difference(OUTCOMES, EXTRA_FINISHES)
    if unknown:
        raise ValueError(f"Unknown outcomes {sorted(unknown)}")
    if weights is not None:
        sample_outcome(seed, weights)
    required = _names(require_event)
    if start is _UNSET:
        start = None if required else "halfcourt"
    if start in (None, "random") and required:
        start = preferred_request(required[0])[0]
    if start not in (*STARTS, "random", None, "live", "layup", "stepback", "outlet"):
        raise ValueError(f"Unknown start {start}. Expected one of {STARTS}")
    move = next((name for name in required if name in moves.EVENTS), None)
    if move and start in (None, "random", "live"):
        start = "halfcourt"
    if "action:box_out" in required and options.get("defense") in (None, "random"):
        options["defense"] = "man"
    if "switch" in required and options.get("defense") in (None, "random"):
        options["defense"] = "switch"
    # Turn an outcome predicate into a play request, then check the recording.
    if (
        not ordered
        and weights is None
        and start in (None, "random", *SETS, *CORE[:-1], "tipoff")
    ):
        ordered = tuple(name for name in required if name in OUTCOMES)
        if not ordered:
            plans = (preferred_request(name)[1] for name in required)
            target = next((choice for choice in plans if choice), None)
            if target:
                ordered = (target,)

    def run(trial):
        actual = start
        if start in (None, "random"):
            actual = (
                "halfcourt"
                if autonomous
                else _random_start(trial, 0.0 if ordered or weights is not None else scenario_share)
            )
        played = []

        def opener(state):
            idx = state.possession
            name = actual if not idx else "halfcourt"
            # A free throw has its own result. Reserve the ordered field
            # goals and turnovers for the ensuing live-ball possessions.
            plan_index = idx - int(actual == "free_throw")
            result = ordered[plan_index] if 0 <= plan_index < len(ordered) else None
            if (
                result is None
                and weights is not None
                and name in (*CORE[:-1], *SETS, "tipoff")
            ):
                result = sample_outcome(trial, weights, plan_index)
            chosen_move = move if name == "halfcourt" and not idx else None
            if name == "halfcourt" and result is None and not chosen_move:
                return
            request = {
                "tick": state.floor.t,
                "possession": idx,
                "start": name,
                "outcome": result,
            }
            if chosen_move:
                request["move"] = chosen_move
            played.append(request)
            if chosen_move:
                moves.opening(state, chosen_move)
                if result is None or state.t >= state.end:
                    return
            if (
                name == "free_throw"
                and "missed:free_throw" in required
                and result is None
            ):
                from .staging import free_throw

                free_throw(state, make=False)
            else:
                _direct(state, name, result)
            state.meta["defense"] = state.floor.defense

        special = actual in ("live", "layup", "stepback", "outlet")
        if special and (ordered or weights is not None):
            raise ValueError(f"Explicit outcomes require one of {STARTS}")
        candidate = game.simulate(
            actual if special else "live",
            trial,
            opening=None if special else opener,
            **{**options, "defense": _defense(trial, options.get("defense"))},
        )
        gestures.apply(candidate, n_refs=n_refs)
        candidate.meta.update(
            start=actual,
            directed_requests=played,
            autonomous=bool(autonomous and not played),
        )
        return candidate

    return search(run, seed, required, max_event_attempts)
