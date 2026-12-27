import unittest

import numpy as np

from sim2rim.engine.strategy import clearance, evaluate, sides
from sim2rim.engine.timeline import HZ, rng


class StrategyTests(unittest.TestCase):
    def setUp(self):
        self.xy = np.array([[4, 0], [5, 0], [9, 5], [7, 1], [2, -3],
                            [2, -2], [6, 2], [6, 1.5], [2, 4], [3, 4]], float)
        self.hoop = np.array([12.7, 0])
        self.vel = np.zeros_like(self.xy)
        self.tired = np.zeros(10)

    def read(self, clock=18., **kwargs):
        return evaluate(self.xy, self.vel, 0, self.hoop, clock, self.tired,
                        rng(32, "test"), **kwargs)

    def test_role_eligibility(self):
        for i in range(10):
            attack, guard = sides(i)
            self.assertIn(i, attack)
            self.assertEqual(sorted([*attack, *guard]), list(range(10)))
        self.assertEqual({v.target for v in self.read() if v.action == "pass"}, {2, 4, 6, 8})

    def test_obstruction_and_spacing(self):
        lane = clearance(self.xy[0], self.xy[2], np.array([[7., 3.]]))
        self.assertAlmostEqual(lane, 0.)
        self.xy[1] = [4.8, -.2]
        self.xy[7] = [6, .2]
        self.assertEqual(self.read()[0].target, 2)
        self.xy[1] = [7, 3]
        self.assertNotEqual(self.read()[0].target, 2)

    def test_completion_and_clock(self):
        self.assertEqual(self.read(.7)[0].action, "shoot")
        self.xy[0] = [11.1, .3]
        self.assertEqual(self.read()[0].action, "shoot")
        self.xy[0] = [-6, .3]
        self.assertNotEqual(self.read()[0].action, "shoot")

    def test_recovery_behind_the_board(self):
        self.xy[0] = [13.1, .95]
        decision = self.read()[0]
        self.assertEqual(decision.action, "drive")
        self.assertLess(decision.goal[0], self.hoop[0]-1.)
        self.assertGreater(decision.goal[1], 1.)

    def test_reproducible_and_contextual(self):
        first = self.read()
        self.assertEqual(first, self.read())
        self.tired[0] = .95
        self.vel[2] = [2., -2.]
        self.assertNotEqual(first, self.read())
        self.assertNotEqual(first, self.read(previous=2, passes=1))

    def test_cross_court_pass_reserves_a_shot_at_the_current_pace(self):
        self.xy[0], self.xy[2] = [0., -5.], [6.63, 5.]
        for pace in (.6, 1., 1.8):
            # The 12 m skip pass takes 125 ticks. A release on the
            # expiration tick is already too late.
            ticks = round(42/pace) + 125 + round(69/np.sqrt(pace))
            for spare, allowed in ((0, False), (1, True)):
                with self.subTest(pace=pace, spare=spare):
                    choices = self.read((ticks+spare)/HZ, pace=pace)
                    self.assertEqual(any(c.action == "pass" and c.target == 2
                                         for c in choices), allowed)

    def test_same_side_long_pass_can_still_beat_the_clock(self):
        self.xy[0], self.xy[2] = [0., -5.], [12., -5.]
        self.assertTrue(any(c.action == "pass" and c.target == 2 for c in self.read(1.9)))
