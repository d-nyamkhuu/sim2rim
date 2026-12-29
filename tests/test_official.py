import unittest

import numpy as np

from sim2rim.engine.dimensions import COURTS
from sim2rim.engine.official import (
    arc_distance,
    backcourt,
    collision,
    goaltending,
    lane_expiry,
    out_bounce,
    out_of_bounds,
    travel,
)


class Officials(unittest.TestCase):
    def test_lanes_arcs_and_boundary(self):
        for court in COURTS.values():
            for sign in (-1, 1):
                on = np.array([court.rim[0] - court.arc, 0.0]) * sign
                self.assertAlmostEqual(arc_distance(on, court, sign), 0.0)
                self.assertGreater(arc_distance(on - [0.1 * sign, 0], court, sign), 0.0)
                corner = np.array([court.rim[0], court.corner]) * sign
                self.assertAlmostEqual(arc_distance(corner, court, sign), 0.0)
                edge = np.array([0.0, court.width / 2])
                self.assertTrue(out_of_bounds(edge, court))
                self.assertFalse(out_of_bounds(edge * 0.999, court))
                xy = np.zeros((500, 2))
                xy[:, 0] = sign * court.rim[0]
                live = np.ones(500, bool)
                self.assertEqual(lane_expiry(xy, live, court, sign), 361)
                live[80] = False
                self.assertEqual(lane_expiry(xy, live, court, sign), 442)
                xy[310, 1] = 4.0
                self.assertIsNone(lane_expiry(xy, live, court, sign))

    def test_travel_counter_resets(self):
        feet = np.array([[1, 0], [0, 1], [1, 0], [0, 1], [1, 0]], bool)
        control = np.ones(len(feet), bool)
        self.assertEqual(travel(feet, control), (3, 1))
        walk = np.array([[1, 0], [1, 1], [0, 1], [1, 1], [1, 0], [1, 1]], bool)
        self.assertEqual(travel(walk, np.ones(len(walk), bool)), (5, 1))
        control[2] = False
        self.assertIsNone(travel(feet, control))
        self.assertIsNone(travel(np.ones_like(feet), control))

    def test_backcourt_requires_control(self):
        shoes = np.zeros((7, 2, 2))
        shoes[3:5, :, 0] = 2
        ball = np.zeros((7, 3))
        control = np.ones(7, bool)
        self.assertIsNone(backcourt(shoes, ball, control))
        ball[3:, 0] = 2.0
        self.assertEqual(backcourt(shoes, ball, control), 5)
        control[4] = False
        self.assertIsNone(backcourt(shoes, ball, control))

    def test_defensive_contact(self):
        rim = np.array(COURTS["nba"].rim)
        for rise, height, lateral, valid in (
            (-0.01, 0.2, 0.1, True),
            (-0.01, 0.05, 0.1, False),
            (0.02, 0.15, 0.1, False),
            (-0.01, -0.1, 0.2, False),
            (-0.01, 0.3, 1.2, False),
        ):
            touch = rim + [0, lateral, height]
            self.assertEqual(goaltending(touch - [0, 0, rise], touch, rim), valid)
        drive = np.zeros((60, 2))
        defender = np.zeros_like(drive)
        drive[:, 0] = np.linspace(2.0, 0.58, 60)
        self.assertEqual(
            collision(drive, defender)[0], int(np.flatnonzero(drive[:, 0] <= 0.65)[0])
        )
        self.assertIsNone(collision(defender, drive))
        drifting = defender.copy()
        drifting[:, 0] = np.linspace(-0.18, 0.0, 60)
        self.assertIsNone(collision(drive, drifting, require_set=True))
        self.assertIsNone(collision(drive + 0.8, defender))
        self.assertIsNone(collision(drive[::-1], defender))

    def test_out_on_floor_contact(self):
        bounces = [
            {"type": "bounce", "position": [0.0, y, 0.12], "tick": t}
            for y, t in ((7.0, 40), (8.0, 100))
        ]
        self.assertEqual(out_bounce(bounces, COURTS["nba"]), 100)

    def test_takeoff_feet_control_ruling(self):
        from sim2rim.engine.game import Game
        from sim2rim.engine.choreography import route

        for sign in (-1, 1):
            for offset, expected in ((0.16, 2), (0.33, 3)):
                game = Game("live", 1, 3.0, 1.0, "right", "man", "nba")
                shooter = int(sign < 0)
                xy = game.xy.copy()
                x = game.court.rim[0] - game.court.arc - offset
                xy[shooter] = [sign * x, 0.0]
                game.set_start(xy, shooter)
                route(game, shooter, 90, xy[shooter])
                game.shot("three", make=True)
                score = next(e for e in game.events if e["type"] == "score")
                self.assertEqual(score["points"], expected)
                self.assertEqual(score["kind"], "jumper" if expected == 2 else "three")


    def test_division_line_counts_the_entire_grounded_shoe(self):
        feet = np.zeros((4,4,2))
        feet[:, :, 0] = [.06, .06, -.1, -.1]
        feet[1, :, 0] = .012
        ball = np.ones((4,3))
        controlled = np.ones(4, bool)
        self.assertIsNone(backcourt(feet, ball, controlled, line_width=.05))
        feet[2, :, 0] = .3
        feet[3, :, 0] = [.22, .28, .01, .08]
        self.assertEqual(backcourt(feet, ball, controlled, line_width=.05), 3)
