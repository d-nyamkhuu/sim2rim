"""Decisions, live off-ball assignments and replay reproducibility."""

import json
import unittest
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from sim2rim.core.court import get_court
from sim2rim.sim.game import Director, Game
from sim2rim.sim.replay import record
from tools.realism.off_ball import measure


def opening():
    g = Game(get_court("nba"), np.random.default_rng(1), fps=120, procedural_only=True, autonomous=True)
    g.place_halfcourt(0)
    h = g.team(0)[0]
    g.give_dribble(h)
    return g, h


class AutonomousTests(unittest.TestCase):
    def test_handler_responds_to_pressure_tendencies_clock_and_teammates(self):
        game, h = opening()
        policy = game.strategy
        h.pos = game.spots(0)["top"]
        for d in game.team(1):
            d.pos = game.basket_xy(0)
        for p in game.team(0)[1:]:
            p.pos = -h.pos * 2
        open_shot = policy.read(game, h)
        self.assertEqual(open_shot["action"], "shoot")
        policy.traits[h.pid] = replace(policy.traits[h.pid], perimeter=0.2)
        self.assertLess(policy.read(game, h)["make_probability"], open_shot["make_probability"])
        game.team(1)[0].pos = h.pos + [game.side(0) * 0.85, 0]
        wing = game.team(0)[1]
        wing.pos = game.spots(0)["wing_l"]
        pressured = policy.read(game, h)
        self.assertLess(pressured["make_probability"], policy.shot_quality(game, wing)[0])
        self.assertEqual((pressured["action"], pressured["best_receiver"]), ("pass", wing.pid))
        game.team(1)[1].pos = (wing.pos + h.pos) / 2
        self.assertEqual(policy.read(game, h)["action"], "drive")
        game.shot_clock = 2
        self.assertEqual(policy.read(game, h)["action"], "shoot")

    def test_off_ball_targets_are_distinct_and_steered_toward(self):
        g, h = opening()
        policy = g.strategy
        policy.active = True
        for p in g.team(0)[1:]:
            p.pos, p.spot, p.spot_t = h.pos.copy(), "top", -1
        policy.space_floor(g, h)
        mates = g.team(0)[1:]
        assigned = [p.spot for p in mates]
        self.assertEqual(len(set(assigned)), 4)
        g.tactics_update()
        for spot, p in zip(assigned, mates):
            self.assertEqual(spot, p.spot)
            self.assertTrue(g.c.in_bounds(p.target))
            self.assertGreater(g.dist(p.target, h.pos), 2.5)
        self.assertTrue(policy.off_ball)

    def test_same_seed_repeats_without_director_and_keeps_tick_indices(self):
        with patch.object(Director, "next_plan", side_effect=AssertionError("sampled directed outcome")):
            a, b = [record(seed=5, autonomous=True, duration=0.32, warmup=0.1, pace=3) for _ in range(2)]
        self.assertEqual(a.events, b.events)
        self.assertEqual(a.metadata["strategy"], b.metadata["strategy"])
        self.assertEqual(a.events[0]["attrs"]["play_type"], "autonomous")
        np.testing.assert_array_equal([f["pos"] for f in a.frames], [f["pos"] for f in b.frames])
        report = a.metadata["strategy"]
        self.assertTrue(report["decisions"])
        self.assertEqual(report, json.loads(json.dumps(report, allow_nan=False)))
        for decision in report["decisions"]:
            self.assertEqual(a.frames[decision["tick"]]["ball_holder"], decision["player"])
        self.assertEqual(a.sample(24)["replay_metadata"]["strategy"], a.sample(60)["replay_metadata"]["strategy"])

    def test_weight_and_event_requests_choose_the_directed_path(self):
        for args in ({"required_event": "possession_start"}, {"weights": {"miss_three": 3}}):
            with self.subTest(args=args):
                play = record(autonomous=True, seed=5, duration=0.05, warmup=0, **args)
                self.assertNotIn("strategy", play.metadata)
                self.assertNotEqual(play.events[0]["attrs"]["play_type"], "autonomous")

    def test_metrics_exclude_pass_flight_cuts_referees_and_rebounds(self):
        frame = {
            "pos": np.array([[0.0, 0], [3, 0], [3, 2], [3, 0]]),
            "vel": np.array([[0, 0], [3, 4], [0, 0], [0, 0]]),
            "ball_holder": 0,
            "dead": False,
            "cut": False,
        }
        frames = [frame, dict(frame, ball_holder=-1), dict(frame, cut=True), dict(frame, dead=True), frame]
        play = SimpleNamespace(
            frames=frames,
            people=[{"pid": i, "team": t} for i, t in enumerate((0, 0, 1, None))],
            events=[{"type": "possession_start", "tick": 0, "team": 0}, {"type": "shot", "tick": 4}],
        )
        self.assertEqual(
            measure(play),
            {
                "controlled_ticks": 1,
                "speed_mps": 5,
                "moving_fraction": 1,
                "nearest_teammate_m": 3,
                "nearest_defender_m": 2,
                "open_fraction": 1,
            },
        )


if __name__ == "__main__":
    unittest.main()
