"""Simulation settings shared by the Python API, clip configurations and the command line.

Add a setting here once. `ClipConfig` inherits it, `bridge.simulate` accepts it and passes it to the
engine, and the pipeline forwards it. Give it a command line flag in `cli_options.CLIP_FLAGS`.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, fields

# Settings the bridge uses to search, refine, sample or store a recording. The engine receives all others.
BRIDGE_ONLY = frozenset({"fps", "required_event", "fixed_clock", "motion_catalog", "solve_contacts", "cache_dir"})


@dataclass
class SimulationOptions:
    """What to play and how to record it."""

    seed: int = 0
    duration: float = 8.0
    fps: float = 30.0
    court: str | None = None
    start: str | None = None
    outcomes: list | None = None
    outcome_weights: dict | None = None
    defense: str | None = None
    environment: str | None = None
    pace: float = 1.0
    scenario_share: float = 0.2
    required_event: str | None = None
    max_event_attempts: int = 8
    fixed_clock: bool = True
    motion_catalog: str | None = None
    solve_contacts: bool = False
    autonomous: bool = False
    cache_dir: str | None = None

    def __post_init__(self):
        for name in ("motion_catalog", "cache_dir"):
            if getattr(self, name) is not None:
                setattr(self, name, os.fspath(getattr(self, name)))

    def simulation_kwargs(self, **resolved):
        """Arguments for `bridge.simulate`, replacing settings the caller has already resolved."""
        return {_ALIASES.get(f.name, f.name): getattr(self, f.name) for f in fields(SimulationOptions)} | resolved


# `simulate(weights=...)` predates `ClipConfig.outcome_weights`, and saved manifests use the longer name.
_ALIASES = {"outcome_weights": "weights"}


@dataclass
class SimulationRequest(SimulationOptions):
    """One `bridge.simulate` call, with the settings that clips choose for themselves."""

    warmup: float = 0.6
    n_refs: int = 3
    board_shape: str = "rect"
    hand: str = "random"
    attack_sign: int | None = None

    def engine_options(self):
        """Arguments for `engine.rules.simulate`."""
        return {_ALIASES.get(f.name, f.name): getattr(self, f.name) for f in fields(self) if f.name not in BRIDGE_ONLY}
