"""Carry active interactions across video samples and clip boundaries."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class InteractionState:
    passing: tuple[int, int] | None = None
    screen: tuple[int, int] | None = None
    trap: tuple[int, int] | None = None
    shooter: int | None = None

    def observe(self, event, players):
        """Apply one observed event and return its edge, including instantaneous contacts."""
        if not event.get("observed", True):
            return None
        kind, src, dst = event["type"], event["player"], event["other"]
        if kind in ("whistle", "possession_change", "possession_start"):
            self.passing = self.screen = self.trap = self.shooter = None
        if kind in ("shot", "shot_start"):
            self.shooter = src
            self.passing = self.screen = self.trap = None
        if kind in ("catch", "steal", "deflection", "recovery", "block", "out_of_bounds"):
            self.passing = None
        if kind in ("rebound", "made", "missed", "catch", "recovery"):
            self.shooter = None
        if kind in ("pass", "handoff") and src in players and dst in players:
            self.passing = (src, dst)
            return "passing", src, dst
        if kind == "screen":
            self.screen = (src, dst)
            return "screening", src, dst
        if kind == "double_team":
            self.trap = (src, dst)
            return "double_teaming", src, dst
        if kind in ("contest", "block") and dst in players:
            return "contesting", src, dst
        return None

    def advance(self, holder, dead, ball_state, actions):
        if dead or ball_state != "flight":
            self.passing = None
        if dead or (self.screen and actions[self.screen[0]] != "screen"):
            self.screen = None
        if dead or (self.trap and holder != self.trap[1]):
            self.trap = None
