"""Inspection API for the last visible sample of a completed game recording.

The native solver plans beyond the last rendered frame. Its mutable planning
state would include future events and unshown poses, so this view is built
from the same sampled data as the renderer.
"""

from copy import deepcopy
from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np

from ..core.skeleton import Body
from ..engine.dimensions import recorded_court
from ..engine.rules import DEFAULT_WEIGHTS
from ..engine.timeline import HZ
from .footwork import GatherTracker

OUTCOMES = dict(DEFAULT_WEIGHTS)


@dataclass
class Event:
    t: float
    type: str
    team: int | None
    player: int | None
    other: int | None
    xy: tuple | None
    attrs: dict
    step: int


class Person:
    """Roster identity, measured pose and tactical assignments at one sample."""

    def __init__(self, actor, frame):
        self.pid = i = actor["pid"]
        self.kind, self.role = actor["kind"], actor["role"]
        self.team = actor["team"] if self.kind == "player" else None
        self.number = actor["number"] if actor["number"] is not None else -1
        self.left_handed = actor["left_handed"]
        self.body = Body(actor["height"], actor["build"])
        self.pos, self.vel = frame["pos"][i], frame["vel"][i]
        self.joints, self.yaw = frame["joints"][i], frame["yaw"][i]
        self.airborne, self.loco = bool(frame["airborne"][i]), frame["loco"][i]
        mark = int(frame["guarding_pid"][i])
        self.mark = mark if mark >= 0 else None
        self.act = SimpleNamespace(
            name=frame["action"][i],
            pass_target=frame["pass_target"] if frame["ball_holder"] == i else None,
            contest_target=frame["contest_targets"][i],
        )


class Ball:
    HELD, DRIBBLE, FLIGHT, LOOSE, DEAD = "held", "dribble", "flight", "loose", "dead"

    def __init__(self, frame, phys):
        self.phys = phys
        self.st = SimpleNamespace(pos=frame["ball_pos"], vel=frame["ball_vel"], spin=frame["ball_spin"])
        self.quat = frame["ball_quat"]
        self.dribble_phase = frame["dribble_phase"]
        self.state = frame["ball_state"]
        self.live = not frame["dead"]
        self.holder = int(frame["ball_holder"]) if frame["ball_holder"] >= 0 else None


class Game:
    """Game snapshot and court queries for a sampled simulation result."""

    def __init__(self, result):
        meta = result["replay_metadata"]
        self._frame = frame = deepcopy(result["frames"][-1])
        self.c, self.start = result["court"], meta["start"]
        self.attack_side0, self.defense_scheme = meta["attack_sign"], meta["defense_scheme"]
        self.fps, self.dt = result["fps"], 1.0 / HZ
        self.t = float(frame["t"])
        self.step_i = int(np.floor(self.t * HZ + 1e-9))
        self.score, self.possession = list(frame["score"]), frame["possession"]
        self.dead_ball, self.cut_flag = frame["dead"], frame["cut"]
        self.game_clock, self.shot_clock = frame["game_clock"], frame["shot_clock"]
        self.people = [Person(person, frame) for person in result["people"]]
        self.players = [p for p in self.people if p.kind == "player"]
        self.refs = [p for p in self.people if p.kind == "referee"]
        self.gym_apron = meta.get("environment") in ("gym", "practice")
        wall_x, wall_y = recorded_court(meta).walls
        self.phys = SimpleNamespace(c=self.c, r=self.c.ball_radius, wall_x=wall_x, wall_y=wall_y)
        self.ball = Ball(frame, self.phys)
        self.footwork = GatherTracker(self.ball.holder if self.ball.state == Ball.HELD else None, *frame["held_footwork"])
        if self.footwork.holder is not None:
            self.footwork.contact = tuple(frame["foot_contact"][self.footwork.holder])
            self.footwork.two_foot = frame["held_two_foot"]
        self.events = [
            Event(
                e["t"],
                e["type"],
                e["team"],
                e["player"],
                e["other"],
                tuple(e["xy"]) if e["xy"] is not None else None,
                deepcopy(e["attrs"]),
                e["tick"],
            )
            for e in result["events"]
            if e["observed"]
        ]
        self._decisions = deepcopy([d for d in meta.get("decisions", ()) if d["tick"] <= self.step_i]) if meta.get("autonomous") else None

    def strategy_report(self):
        """Return observed native decisions for autonomous play."""
        return deepcopy(self._decisions)

    def team(self, team):
        return [p for p in self.players if p.team == team]

    def side(self, team):
        return self.attack_side0 if team == 0 else -self.attack_side0

    def basket_xy(self, team):
        return np.array([self.c.basket_x(self.side(team)), 0.0])

    def to_court(self, team, u, v):
        return self.side(team) * np.array([self.c.half_length - u, v])

    @staticmethod
    def dist(a, b):
        return float(np.linalg.norm(np.subtract(a, b)))

    def nearest(self, xy, people, exclude=()):
        eligible = ((p, self.dist(p.pos, xy)) for p in people if p.pid not in exclude)
        return min(eligible, key=lambda pair: pair[1], default=(None, 1e9))

    def holder(self):
        return self.people[self.ball.holder] if self.ball.holder is not None else None

    def shot_clock_running(self):
        return not (self.dead_ball or self._frame["paused"]) and self.possession >= 0

    def shot_clock_expired(self):
        return self.shot_clock <= 0 and self.shot_clock_running() and self.ball.state in (Ball.HELD, Ball.DRIBBLE)

    def snapshot(self):
        return deepcopy(self._frame)
