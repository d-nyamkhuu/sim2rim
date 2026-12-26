import unittest

import numpy as np

from rim.game import Game
from rim.rules import SETS
from rim.staging import opening


def live(seed=1, duration=6.0):
    return Game("live", seed, duration, 1.0, "right", "man", "nba")


class Openings(unittest.TestCase):
    def test_set_combinations(self):
        for start in SETS:
            with self.subTest(start=start):
                game = live()
                opening(game, start, None)
                types = [e["type"] for e in game.events]
                self.assertIn("catch", types)
                self.assertEqual(game.handler % 2, 0)
                self.assertEqual(game.owner[game.t], game.handler)
                self.assertGreater(np.min(game.ball[: game.t + 1, 2]), 0.119)
                if start == "dho":
                    self.assertEqual(types[-1], "handoff")
                    self.assertLess(np.linalg.norm(game.xy[0] - game.xy[2]), 1.1)
                if start == "horns_split":
                    self.assertEqual(types.count("pass"), 2)
                    self.assertEqual(game.handler, 0)

    def test_tip(self):
        for start in ("jump_ball", "tipoff"):
            game = live()
            opening(game, start, None)
            toss, tip, catch = (
                next(e for e in game.events if e["type"] == name)
                for name in ("pass", "tip", "catch")
            )
            self.assertEqual(toss["actor"], 10)
            k = tip["tick"]
            self.assertTrue(game.floor.jump[k, 8] > 0)
            self.assertGreater(game.ball[k - 1, 2], game.ball[k, 2])
            self.assertTrue(game.hands[k, 8].any())
            self.assertTrue((game.owner[toss["tick"] : catch["tick"]] == -1).all())
            self.assertEqual(game.handler, 0)

    def test_dead_ball(self):
        for start in ("period_end", "game_end", "timeout", "break"):
            game = live()
            opening(game, start, None)
            self.assertEqual(game.game_clock, 0.0 if start.endswith("end") else 720.0)
            self.assertEqual(game.t, game.end)
            self.assertTrue(game.clocks[-1]["paused"])
            self.assertEqual(game.events[-1]["type"], start)

    def test_dead_clock_shots(self):
        for start in ("pregame_warmup", "free_throw"):
            game = live()
            opening(game, start, None)
            self.assertEqual(game.game_clock, 720.0)
            self.assertEqual(game.score, [int(start == "free_throw"), 0])
            self.assertTrue(all(entry["paused"] for entry in game.clocks))

    def test_perimeter_search(self):
        from rim.rules import simulate

        clip = simulate(
            "halfcourt",
            outcomes="make_three",
            require_event="made:three",
            max_event_attempts=1,
            duration=3.0,
        )
        self.assertEqual(clip.meta["score"], [3, 0])
        self.assertEqual(clip.meta["event_attempts"], [{"seed": 1}])

    def test_three_after_tip_or_opponent_score(self):
        from rim.rules import simulate

        for start, order, team in (
            ("jump_ball", "make_three", 0),
            ("halfcourt", "make_layup,make_three", 1),
        ):
            clip = simulate(
                start, outcomes=order, duration=14.0, require_event="made:three"
            )
            makes = [e for e in clip.events if e["type"] == "score"]
            self.assertEqual(makes[team]["actor"] % 2, team)
            self.assertEqual(makes[team]["points"], 3)
            self.assertEqual(makes[team]["outcome"], "make_three")
