import unittest
import numpy as np

from sim2rim.engine.game import Game
from sim2rim.engine.physics import ballistic
from sim2rim.engine.rules import MOVES
from sim2rim.engine.signature import opening


class SignatureTests(unittest.TestCase):
    def simulate(self, start="halfcourt", outcome=None):
        game = Game("live", 1, 6., 1., "right", "man", "nba")
        opening(game, start, outcome)
        return game

    def test_all_moves_realize_their_shots(self):
        for name in MOVES:
            with self.subTest(name=name):
                game = self.simulate(name)
                types = [e["type"] for e in game.events]
                self.assertIn("release", types)
                self.assertIn("score", types)
                if name == "running_bank":
                    self.assertIn("board_hit", types)
                if name == "stepback_three":
                    self.assertIn("stepback", types)
                    self.assertEqual(game.score, [3, 0])

    def test_airborne_receipts(self):
        for outcome in ("alley_oop", "putback"):
            game = self.simulate(outcome=outcome)
            catch = next(e for e in game.events if e["type"] == "catch")
            self.assertGreater(game.floor.jump[catch["tick"], catch["actor"]], 0.)
            self.assertEqual(next(e["outcome"] for e in game.events if e["type"] == "score"), outcome)
            if outcome == "putback":
                self.assertTrue(any(e["type"] == "rim_hit" and e["tick"] < catch["tick"]
                                    for e in game.events))

    def test_block_is_a_touch_on_a_rising_free_ball(self):
        g = self.simulate(outcome="block")
        block = next(e for e in g.events if e["type"] == "block")
        launch = next(e for e in g.events if e["type"] == "release")
        a, b = launch["tick"], block["tick"]
        np.testing.assert_allclose(g.ball[b], ballistic(g.ball[a], launch["velocity"], b-a))
        self.assertGreater(g.ball[b, 2], g.ball[b-1, 2])
        self.assertTrue(g.hands[b, block["actor"]].any())
        self.assertEqual(g.owner[b], -1)
        self.assertEqual(g.handler%2, 1)

    def test_finish_selection(self):
        for outcome in ("dunk", "make_hook", "make_floater", "miss_floater"):
            game = self.simulate(outcome=outcome)
            self.assertIn(outcome, [e.get("outcome") for e in game.events])
        with self.assertRaises(ValueError):
            self.simulate("stepback_three", "dunk")

    def test_putback_clock_and_misses_off_iron(self):
        game = self.simulate(outcome="putback")
        receive = next(e["tick"] for e in game.events if e["type"] == "rebound")
        self.assertEqual(next(c["shot"] for c in game.clocks if c["tick"] == receive), 14.)
        for move, outcome in (("finger_roll", "miss_layup"), ("stepback_three", "miss_three"),
                              ("halfcourt", "miss_floater")):
            g = self.simulate(move, outcome)
            self.assertIn("rim_hit", [e["type"] for e in g.events])
            self.assertEqual(g.score, [0, 0])

    def test_alley_oop_in_transition(self):
        g = Game("live", 1, 24., 1., "right", "man", "nba")
        opening(g, "onehand_dunk")
        transition = g.t
        opening(g, "halfcourt", "alley_oop")
        catch = next(e for e in g.events if e["tick"] > transition and e["type"] == "catch")
        path = g.floor.xy[transition:catch["tick"], catch["actor"]]
        self.assertLess(np.linalg.norm(np.diff(path, axis=0), axis=1).max()*120, 8.)
        self.assertEqual(g.score, [2, 2])

    def test_transfer_turn_and_airborne_head_clearance(self):
        from sim2rim.engine.timeline import HZ, J
        for finish in ("dunk", "putback", "alley_oop"):
            for hand in ("left", "right"):
                with self.subTest(finish=finish, hand=hand):
                    g = Game("live", 1, 4., 1., hand, "man", "nba", warmup=.6)
                    opening(g, "halfcourt", finish)
                    score = next(e for e in g.events if e["type"] == "score")
                    actor = score["actor"]
                    land = next(e["tick"] for e in g.events
                                if e["type"] == "land" and e["actor"] == actor)
                    g.end = land
                    r = g.replay()
                    hands = r.joints[:, actor, [J["r_hand"], J["l_hand"]]]
                    self.assertLess(np.linalg.norm(np.diff(hands, axis=0), axis=2).max()*HZ, 25.)
                    center = r.joints[:, actor, J["head"]]
                    self.assertGreater(np.linalg.norm(r.ball-center, axis=1).min(), .24)
