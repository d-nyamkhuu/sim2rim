import unittest

import numpy as np

from rim import signature, staging
from rim.game import Game
from rim.timeline import HZ


def finish(start, outcome=None, seed=1, hand="right"):
    game = Game("live", seed, 5., 1., hand, "man", "nba")
    module = staging if start == "halfcourt" else signature
    module.opening(game, start, outcome)
    return game


def tick(game, kind):
    return next(e["tick"] for e in game.events if e["type"] == kind and e["actor"] == 0)


class DriveTests(unittest.TestCase):
    def test_layup_has_a_running_gather_and_carries_through_landing(self):
        for hand in ("left", "right"):
            for start in ("halfcourt", "behind_back_drive", "euro_step"):
                with self.subTest(start=start, hand=hand):
                    game = finish(start, "make_layup", seed=13, hand=hand)
                    takeoff, land = tick(game, "takeoff"), tick(game, "land")
                    velocity = HZ*np.diff(game.floor.xy[:, 0], axis=0)
                    self.assertGreater(velocity[takeoff-15:land+8, 0].min(), 1.)
                    self.assertGreater(velocity[takeoff, 0], 1.8)
                    np.testing.assert_allclose(np.diff(velocity[takeoff:land], axis=0), 0., atol=1e-10)
                    self.assertLess(velocity[land+8, 0], velocity[land, 0])

    def test_cut_turns_with_the_dribble_without_stopping(self):
        game = finish("behind_back_drive")
        k = next(e["tick"] for e in game.events if e["type"] == "move")
        path = game.floor.xy[k-10:k+11, 0]
        self.assertGreater((np.diff(path[:, 0])*HZ).min(), 1.5)
        facing = game.floor.facing[:tick(game, "gather"), 0]
        self.assertGreater(np.ptp(facing[:, 1]), .55)
