"""Publish the motion engine's 120 Hz timeline to the production renderer."""

from __future__ import annotations

import os
import zipfile
from dataclasses import replace
from pathlib import Path

import numpy as np

from .core.cache import stage_key
from .core.court import get_court
from .core.frames import trim_people
from .engine import rules
from .engine.strategy import DEFENSES
from .engine.timeline import HZ, Replay
from .options import SimulationRequest
from .sim.events import EventNotFound, event_selector, matching_event, preferred_start
from .sim.replay_events import sampled_events
from .sim.replay_frames import sampled_frames

_DEFAULT_START = object()
_DIRECTABLE = (*rules.CORE, *rules.SETS, "tipoff")
START_MODES = rules.STARTS
OUTCOMES = rules.OUTCOMES
DEFENSE_SCHEMES = (*DEFENSES, "zone")


def _record(options, required, cache_dir, fps):
    """Match the actual export vocabulary, sharing the native replay across FPS and views."""
    package = Path(__file__).parent
    sources = [
        Path(__file__),
        package / "sim/events.py",
        # Selection uses sampled events. Downstream pose stages also consume
        # sampled frames and inherit this key from the native recording.
        package / "sim/replay_events.py",
        package / "sim/replay_frames.py",
        package / "sim/replay_actions.py",
        package / "sim/replay_kinematics.py",
        package / "core/court.py",
        package / "core/frames.py",
        package / "options.py",
        *(package / "engine").glob("*.py"),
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
            events = sampled_events(replay, replay.sample(fps), keep_trailing=False)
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


def _validate(request, teams):
    if not isinstance(request.fixed_clock, bool):
        raise TypeError("fixed_clock must be boolean")
    if type(request.n_refs) is not int or not 0 <= request.n_refs <= 3:
        raise ValueError("n_refs must be an integer from zero to three")
    if not request.n_refs and request.required_event and event_selector(request.required_event)[0] == "referee_signal":
        raise EventNotFound("Referee signals require at least one visible official")
    if not np.isfinite(request.fps) or request.fps <= 0:
        raise ValueError("fps must be positive and finite")
    if not np.isfinite(request.warmup) or request.warmup < 0:
        raise ValueError("warmup must be finite and nonnegative")
    if teams is not None and len(teams) != 2:
        raise ValueError("Supply two teams")
    if request.board_shape not in ("rect", "fan"):
        raise ValueError("Expected rect or fan backboard")


def _choose_play(request):
    """Fill in the opening, outcome and defense that a required event needs."""
    required_event = request.required_event
    start, outcomes, defense = request.start, request.outcomes, request.defense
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
                from .engine.signature import compatible

                first = outcomes.partition(",")[0].strip() if isinstance(outcomes, str) else outcomes[0]
                if not (compatible(start, first) if start in rules.MOVES else first == start):
                    start = "halfcourt"
        if outcomes is None and request.outcome_weights is None and proposal and start in _DIRECTABLE:
            outcomes = [proposal]
    if start in (None, "random") and request.autonomous:
        start = "halfcourt"
    if required_event == "switch" and defense in (None, "man"):
        defense = "switch"
    return replace(request, start=start, outcomes=outcomes, defense=defense)


# The engine must commit these events itself. Sampled frames confirm every other request.
_ENGINE_EVENTS = frozenset({
    "missed:free_throw", "hesitation", "crossover", "pass:skip", "backdoor_cut", "switch", "roll", "double_team",
})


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
    *,
    keep_baseline=False,
    **options,
):
    """Sample a recording. `options` takes any other `SimulationRequest` field.

    The named arguments keep their established positions. Legacy fixed_clock=False still uses native
    120 Hz integration."""
    request = SimulationRequest(
        duration=duration, fps=fps, seed=seed, court=court, start=start,
        outcomes=outcomes, outcome_weights=weights, defense=defense, warmup=warmup, n_refs=n_refs, **options,
    )
    _validate(request, teams)
    request = _choose_play(request)
    required_event, cache_dir = request.required_event, request.cache_dir
    options = request.engine_options()
    if required_event in _ENGINE_EVENTS:
        options["require_event"] = required_event
    replay = _record(options, required_event, cache_dir, fps)

    def publish(recording, reference=None):
        result = sample(recording, fps, request.board_shape, required_event=required_event, _reference=reference)
        _roster(result, teams, n_refs)
        from .sim.game import Game

        result["game"] = Game(result)
        return result

    baseline = None
    source = replay
    if request.motion_catalog is not None or request.solve_contacts:
        from .sim.motion import postprocess

        if keep_baseline:
            baseline = publish(replay)
        replay = postprocess(replay, request.motion_catalog, request.solve_contacts, cache_dir)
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
        trim_people(frame, count)
    for event in result["events"]:
        for key in ("player", "other"):
            if event[key] is not None and event[key] >= count:
                event[key] = None


def sample(replay, fps, board_shape=None, *, required_event=None, _reference=None):
    """Adapt a native engine.game or engine.rules recording without mutating it."""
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
    events = sampled_events(replay, sampled, keep_trailing=True)
    frames = sampled_frames(replay, sampled, events, _reference)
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
