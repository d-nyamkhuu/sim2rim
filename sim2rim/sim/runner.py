"""Run the game engine for one clip and collect per-frame ground truth (no rendering)."""
from __future__ import annotations

import math
from dataclasses import asdict

import numpy as np

from .action_capture import anchor_catches, apply_capture, clear_ball_corridor, clear_contacts, clear_rims, clear_torso, steady_elbows, steady_wrists, steer_dribble
from ..core.court import get_court
from .events import EventNotFound, event_selector, matching_event, preferred_start
from .game import Director, Game, OUTCOMES
from .motion import DRIBBLES
from .plays import PLAY_STARTS, assign_marks, game_script
from .scenarios import SCENARIO_STARTS, scenario_script

START_MODES = ("halfcourt", "jump_ball", "inbound", "transition", "free_throw", *SCENARIO_STARTS, *PLAY_STARTS)


def build_script(g: Game):
    """Top-level script dispatcher breaking the plays <-> scenarios circular import."""
    if g.start in SCENARIO_STARTS:
        assign_marks(g)
        yield from scenario_script(g)
        while True:
            yield
    yield from game_script(g)


def simulate(duration=10.0, fps=30.0, seed=0, court="nba", start=None, outcomes=None, weights=None,
             defense="man", warmup=0.6, teams=None, n_refs=3, progress=None, pace=1.0, board_shape="rect",
             required_event=None, max_event_attempts=8, environment=None, *, fixed_clock=False,
             motion_catalog=None, solve_contacts=False, autonomous=False, cache_dir=None):
    """Collect frames and events. A cached recording has roster data instead of a live game."""
    options = dict(duration=duration, seed=seed, court=court, start=start, outcomes=outcomes, weights=weights,
                   defense=defense, warmup=warmup, teams=teams, n_refs=n_refs, progress=progress, pace=pace,
                   board_shape=board_shape, required_event=required_event, max_event_attempts=max_event_attempts,
                   environment=environment)
    if fixed_clock or motion_catalog is not None or solve_contacts or autonomous or cache_dir is not None:
        from .replay import record, sample_count
        sample_count(duration, fps)
        return record(**options, motion_catalog=motion_catalog, solve_contacts=solve_contacts,
                      autonomous=autonomous, cache_dir=cache_dir).sample(fps)
    return _run(fps=fps, **options)


def _run(*, fps, duration, seed, court="nba", start=None, outcomes=None, weights=None, defense="man",
         warmup=0.6, teams=None, n_refs=3, progress=None, pace=1.0, board_shape="rect", required_event=None,
         max_event_attempts=8, environment=None, procedural_only=False, autonomous=False):
    if max_event_attempts < 1:
        raise ValueError("max_event_attempts must be positive")
    selector = event_selector(required_event) if required_event is not None else None
    if start is None:
        start = preferred_start(required_event, "halfcourt")
    if start not in START_MODES:
        raise ValueError(f"Unknown start {start!r}. Valid starts: {', '.join(START_MODES)}")
    if outcomes is None and required_event in OUTCOMES:
        outcomes = [required_event]
    attempts = max_event_attempts if selector else 1
    for attempt in range(attempts):
        # Preserve the normal first seed. Subsequent candidates have distinct streams for
        # each dataset slot, even when neighbouring slots start from consecutive seeds.
        candidate = seed if attempt == 0 else int(np.random.SeedSequence([seed, attempt, 3917]).generate_state(1)[0])
        plans = outcomes
        # A generic steal has two possible plays and no single OUTCOMES
        # entry. Keep the natural opening, then alternate the two on retries
        # unless the caller supplied a plan or weights. A failed interception
        # or a strip recovered by the offense still fails the event check.
        if attempt and required_event == "steal" and outcomes is None and not weights:
            plans = ["steal_pass" if attempt % 2 else "steal_dribble"]
        result = _simulate_once(duration, fps, candidate, court, start, plans, weights, defense,
                                warmup, teams, n_refs, progress, pace, board_shape, environment, procedural_only, autonomous)
        match = matching_event(result["events"], selector) if selector else None
        if selector and match is None:
            continue
        if not procedural_only:
            apply_capture(result["frames"], result["game"].people, fps)
        heights = {p.pid: p.body.height for p in result["game"].people}
        steady_elbows(result["frames"], fps, heights=heights)
        court_spec = getattr(result["game"], "c", None)
        ball_r = getattr(court_spec, "ball_radius", 0.1194)
        steer_dribble(result["frames"], result["game"].people, fps, ball_r)
        clear_torso(result["frames"], result["game"].people, fps, ball_radius=ball_r)
        if court_spec is not None:
            clear_rims(result["frames"], court_spec, fps)
        clear_contacts(result["frames"], result["game"].people, fps, ball_r)
        anchor_catches(result["frames"], result["events"], fps, ball_r)
        # the clearing passes' elbows obey the turn-rate limit and the flare cap again, unless that buries them
        steady_elbows(result["frames"], fps, heights=heights)
        steady_wrists(result["frames"])
        _clear_recorded_path(result["frames"], heights, fps, ball_r)
        for frame in result["frames"]:
            frame["t"] = float(frame["t"] - result["t0"])
        if selector:
            result["selection"] = dict(required_event=required_event, initial_seed=seed, simulation_seed=candidate,
                                       attempts=attempt + 1, frame=match["frame"], type=match["type"])
        return result
    raise EventNotFound(f"No observed {required_event!r} in {attempts} simulation attempt(s) "
                        f"of {duration}s from seed {seed}. Try a longer clip or a different start.")


def _clear_recorded_path(frames, heights, fps, radius):
    """Apply the final pose adjustment after play selection, leaving flight untouched."""
    if not frames or not heights:
        return
    joints = np.stack([frame["joints"] for frame in frames])
    ball = np.stack([frame["ball_pos"] for frame in frames])
    previous = ball.copy()
    holders = np.array([f["ball_holder"] for f in frames])
    cuts = np.array([f["cut"] for f in frames])
    clear_ball_corridor(joints, ball, holders, [heights.get(i, 0.) for i in range(joints.shape[1])],
                        cuts, fps, radius)
    offset = ball - previous
    for i, frame in enumerate(frames):
        frame["joints"] = joints[i]
        if not np.any(offset[i]):
            continue
        frame["ball_pos"] = ball[i]
        if i and not cuts[i] and holders[i] == holders[i-1]:
            frame["ball_vel"] += (offset[i] - offset[i-1]) * fps


def _simulate_once(duration, fps, seed, court, start, outcomes, weights, defense, warmup,
                   teams, n_refs, progress, pace, board_shape, environment, procedural_only=False, autonomous=False):
    rng = np.random.default_rng(seed)
    c = get_court(court, board_shape)
    director = Director(rng, weights=weights, forced=outcomes, pace=pace)
    g = Game(c, rng, fps=fps, director=director, start=start, defense=defense, n_refs=n_refs, teams=teams,
             environment=environment, procedural_only=procedural_only, autonomous=autonomous)
    # warm up: feet plant / bodies settle. Half-court / transition starts hold the play for the warm-up time
    # (game_script reads g.warmup) so no decisive action is cut off before frame 0.
    g.warmup = warmup
    g.script = build_script(g)
    n_frames = int(round(duration * fps))
    n_warm = int(round(warmup * fps)) * g.k
    for _ in range(n_warm):
        g.step()
    t0 = g.t
    frames = []
    while len(frames) < n_frames:
        for _ in range(g.k):
            g.step()
        snap = g.snapshot()
        tick, pivot, steps = snap["held_footwork"]
        snap["held_footwork"] = (-1 if tick < 0 else max(0, (tick - n_warm) // g.k), pivot, steps)
        if not procedural_only:
            snap["_capture"] = [(g.ball.dribble_phase if p.act.name in DRIBBLES else p.info["tn"],
                                 p.act.t0, p.left_handed ^ p.act.mirror, g.ball.dribble_hand) for p in g.people]
        g.cut_flag = False
        frames.append(snap)
        if progress and len(frames) % 30 == 0:
            progress(len(frames), n_frames)
    events = []
    # These setup events mark states that can straddle the first exported frame.
    opening_setup = {}
    for e in g.events:
        if e.t >= t0:
            break
        if e.type in ("free_throw_setup", "inbound_setup", "possession_start"):
            opening_setup[e.type] = e
        elif e.type == "possession_change":
            opening_setup.pop("possession_start", None)
        elif e.type in ("free_throw", "inbound"):
            opening_setup.pop(e.type + "_setup", None)
    for e in g.events:
        # phase markers raised while the scene settled (before frame 0) describe the state the clip opens in
        d = asdict(e)
        step = d.pop("step") - n_warm
        d["t"] = float(e.t - t0)
        if e.t < t0 and (e.type in ("warmup", "break", "period_start", "timeout", "period_end", "game_end")
                         or opening_setup.get(e.type) is e):
            d["t"] = 0.0
            step = 0
        # The recording path takes one sample per step, even across long warmups.
        d["frame"] = step if procedural_only else int(math.floor(d["t"] * fps + 1e-6))
        if d["frame"] < 0 or d["frame"] >= n_frames:
            continue
        events.append(d)
    return dict(frames=frames, events=events, game=g, court=c, fps=fps, t0=t0)
