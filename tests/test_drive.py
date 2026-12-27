import unittest

import numpy as np

from sim2rim.engine import signature, staging
from sim2rim.engine.game import Game
from sim2rim.engine.timeline import HZ, J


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

    def test_contest_reads_the_plant_before_release_with_a_clear_landing(self):
        for start, outcome, seed in (("halfcourt", "make_layup", 13),
                                     ("halfcourt", "make_jumper", 13),
                                     ("stepback_three", None, 1),
                                     ("behind_back_drive", None, 1)):
            with self.subTest(start=start, outcome=outcome):
                game = finish(start, outcome, seed)
                release = tick(game, "release")
                event = next(e for e in game.events if e["type"] == "contest")
                guard = event["actor"]
                self.assertTrue(event["airborne"])
                self.assertGreater(event["tick"], tick(game, "takeoff"))
                self.assertGreater(game.floor.jump[release, guard], .1)
                land = np.flatnonzero(game.floor.jump[:, guard] > 0.)[-1]+1
                xy = game.floor.xy[event["tick"]:land+1]
                self.assertGreaterEqual(np.linalg.norm(xy[:, guard]-xy[:, 0], axis=1).min(), .86)

    def test_late_help_has_to_turn_and_stays_grounded(self):
        game = Game("live", 1, 3., 1., "right", "man", "nba")
        game.floor.facing[0, 1] = [1., 0.]
        game.contest(23, game.xy[0])
        self.assertGreater(game.t, 12)
        self.assertFalse(game.events[-1]["airborne"])
        self.assertFalse(game.floor.jump[:, 1].any())

    def test_scorer_balances_after_landing_before_the_retreat(self):
        game = finish("halfcourt", "make_jumper", 13)
        land = tick(game, "land")
        # Watch the ball and regain balance before running back.
        path = game.floor.xy[land:land+28, 0]
        self.assertLess(np.linalg.norm(path[-1]-path[0]), .17)
        self.assertLess(game.floor.xy[land+96, 0, 0], path[0, 0]-.65)

    def test_contest_cannot_land_in_the_following_stride(self):
        game = Game("live", 3, 2., 1., "right", "man", "nba")
        game.floor.xy[0, :2] = [[5., 0.], [6.5, 0.]]
        game.floor.velocity[0] = [2., 0.]
        self.assertTrue(game._jump(0, 30))
        # Clear through tick 30, but their paths meet after touchdown.
        self.assertFalse(game._jump(1, 53, against=0))
        self.assertFalse(game.floor.jump[:, 1].any())

    def test_short_paint_catch_leaves_no_backward_loop_before_gather(self):
        game = Game("live", 1, 5., 1., "right", "man", "nba")
        staging.formation(game, p0=(10.2, .64), p1=(11.4, -.7))
        game.hold(8)
        start = game.t
        staging.finish(game, "make_layup")
        velocity = np.diff(game.floor.xy[start:tick(game, "release"), 0, 0])*HZ
        self.assertGreaterEqual(velocity.min(), -1e-6)
        self.assertGreater(velocity[-1], 1.)

    def test_out_of_range_at_release_keeps_feet_down(self):
        game = Game("live", 1, 3., 1., "right", "man", "nba")
        game.floor.xy[0, 1] = game.xy[0] + [2.20, 0.]
        game.floor.velocity[1] = [2.5, 0.]
        game.contest(23, game.xy[0])
        self.assertFalse(game.events[-1]["airborne"])
        self.assertFalse(game.floor.jump[:, 1].any())

    def test_stepback_reserves_time_for_the_plant_and_brake(self):
        game = finish("stepback_three")
        start = next(e["tick"] for e in game.events if e["type"] == "stepback")
        gather = tick(game, "gather")
        end = tick(game, "takeoff")-21
        path = game.floor.xy[start:end+1, 0]
        speed = np.linalg.norm(np.diff(path, axis=0), axis=1)*HZ
        self.assertGreater(np.linalg.norm(path[-1]-path[0]), 1.5)
        self.assertLess(speed.max(), 3.8)
        self.assertGreater(speed[gather-start], 3.)
        self.assertTrue(game.hands[gather+1:end, 0].all())
        self.assertGreater(np.linalg.norm(game.floor.xy[gather, 0]-path[-1]), .5)
        self.assertLess(max(speed[0], speed[-1]), .2)

    def test_release_arm_drops_clear_of_the_contesting_defender(self):
        game = finish("halfcourt", "make_layup", 13)
        game.preroll = round(.6*HZ)
        game.end = tick(game, "land")+25
        pose = game.replay().joints[tick(game, "takeoff"):]
        hands = pose[:, 0, [J["l_hand"], J["r_hand"]]]
        head = pose[:, 1, J["head"]]
        self.assertGreater(np.linalg.norm(hands-head[:, None], axis=-1).min(), .20)
