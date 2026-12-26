import unittest

import numpy as np

from rim.physics import GRAVITY, FLOOR_RESTITUTION, RADIUS, aim, ballistic, bounce_aim, flight
from rim.timeline import HZ


class BallTests(unittest.TestCase):
    def test_pass(self):
        a, b = [0, 0, 1.5], [4, -1, 1.2]
        v = aim(a, b, 53)
        trace = flight(a, v, 53)
        np.testing.assert_allclose(trace.positions[-1], b)
        np.testing.assert_allclose(np.diff(trace.positions[:, 2], n=2), -GRAVITY / HZ**2)
        self.assertEqual(trace.events, [])
        with self.assertRaises(ValueError):
            aim(a, b, 0)

    def test_only_downward_crossings_inside_rim_score(self):
        start, rim = [6., 0., 2.6], [12.42, 0., 3.048]
        make = flight(start, aim(start, rim, 132), 160, rim=rim)
        self.assertEqual(make.events, [dict(type="score", tick=132)])
        miss = [rim[0], 1.4, rim[2]]
        self.assertEqual(flight(start, aim(start, miss, 132), 160, rim=rim).events, [])
        with self.assertRaisesRegex(ValueError, "collision"):
            flight(start, aim(start, [rim[0], .2, rim[2]], 132), 160, rim=rim)

    def test_bounce_pass(self):
        start, end = [1., 0., 1.35], [3., 4., 1.2]
        path = flight(start, bounce_aim(start, end, 63), 63)
        np.testing.assert_allclose(path.positions[-1], end)
        self.assertEqual(len(path.events), 1)
        self.assertGreater(path.positions[-1, 2], path.positions[-2, 2])

    def test_settled_ball(self):
        path = flight([0, 0, RADIUS], [0, 0, 0], 20).positions
        np.testing.assert_equal(path[:, 2], RADIUS)

    def test_fractional_bounce(self):
        trace = flight([0, 0, 2], [1, 0, 0], 300)
        self.assertTrue(np.all(trace.positions[:, 2] >= RADIUS))
        e = trace.events[0]
        self.assertGreater(len(trace.events), 1)
        self.assertAlmostEqual(e["velocity"][2], FLOOR_RESTITUTION * GRAVITY * e["contact_tick"] / HZ)
        np.testing.assert_allclose(trace.positions[e["tick"]],
                                   ballistic(e["position"], e["velocity"], e["tick"] - e["contact_tick"]))
