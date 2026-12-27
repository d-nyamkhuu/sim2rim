import unittest

import numpy as np

from sim2rim.engine.physics import GRAVITY, FLOOR_RESTITUTION, RADIUS, aim, ballistic, bounce_aim, flight
from sim2rim.engine.timeline import HZ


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


class ShotTests(unittest.TestCase):
    def test_clean_score_net_and_floor(self):
        from sim2rim.engine.physics import shot
        a, b = [6., 0., 2.6], [12.7254, 0., 3.048]
        v = aim(a, b, 138)
        trace = shot(a, v, 300, b)
        self.assertEqual([e["type"] for e in trace.events][:3], ["score", "net", "bounce"])
        np.testing.assert_allclose(trace.positions[:139], ballistic(a, v, np.arange(139)))
        self.assertTrue((trace.positions[:, 2] >= RADIUS).all())
        self.assertLess(trace.events[1]["velocity"][0], .25*v[0])

    def test_board_and_ring_deflections(self):
        from sim2rim.engine.physics import shot
        for sign in (1, -1):
            rim = np.array([sign*12.7254, 0, 3.048])
            center = rim + [-sign*1.5, 0, .5]
            hit = shot(center, [sign*6., 0., 1.35], 45, rim)
            self.assertEqual(hit.events[0]["type"], "board_hit")
            self.assertLess(hit.events[0]["velocity"][0]*sign, 0.)
            edge = rim + [-sign*.2376, 0, .6]
            tip = shot(edge, [0, 0, -1.], 40, rim)
            self.assertEqual(tip.events[0]["type"], "rim_hit")
            self.assertGreater(tip.events[0]["velocity"][2], 0.)
            for trace in (hit, tip):
                e = trace.events[0]
                at_tick = ballistic(e["position"], e["velocity"], e["tick"] - e["contact_tick"])
                np.testing.assert_allclose(trace.positions[e["tick"]], at_tick)

    def test_board_outline_setback_and_thickness(self):
        from sim2rim.engine.dimensions import court_for
        from sim2rim.engine.physics import shot
        for league in ("nba", "wnba", "fiba"):
            for side in (-1, 1):
                for profile, hits in (("rect", True), ("fan", False)):
                    c = court_for(league, profile)
                    rim = c.rim_center(side)
                    v = [side*4, 0., .65]
                    start = [c.board*side-.5*side, .65, c.backboard_bottom+.91]
                    trace = shot(start, v, 21, rim, court=c)
                    self.assertEqual(bool(trace.events), hits)
                    if hits:
                        self.assertAlmostEqual(trace.events[0]["position"][0]*side, c.board-c.ball_radius)
                    rear = [c.board*side+.5*side, 0., c.backboard_bottom+.5]
                    rebound = shot(rear, [-side*4, 0., .65], 21, rim, court=c)
                    self.assertAlmostEqual(rebound.events[0]["position"][0]*side,
                                           c.board+c.backboard_thickness+c.ball_radius)

    def test_venue_and_ball_specific_floor(self):
        from sim2rim.engine.dimensions import court_for
        tight = court_for("wnba", environment="gym")
        open_air = court_for("wnba", environment="outdoor")
        for c in (tight, open_air):
            trace = flight([0, 7, 1.2], [0., 6., 0.], 66, court=c)
            impacts = {e["type"]: e for e in trace.events}
            self.assertEqual("wall_hit" in impacts, c == tight)
            self.assertEqual(impacts["bounce"]["position"][2], .1155)
            self.assertTrue((trace.positions[:, 2] >= .1155).all())

    def test_fan_face_velocity_and_contact_normal(self):
        from sim2rim.engine.dimensions import court_for
        from sim2rim.engine.physics import shot
        court = court_for("nba", "fan")
        for sign in (1., -1.):
            for speed in np.linspace(3, 6, 40):
                point = [court.board - sign*.5, 0., court.backboard_bottom+.5]
                trace = shot(point, [speed*sign, 0., .65], 30, court.rim, court=court)
                e = trace.events[0]
                self.assertEqual(e["type"], "board_hit")
                self.assertAlmostEqual(e["velocity"][0], -.76*speed*sign, places=6)
                self.assertAlmostEqual(e["spin_delta"][0], 0.)
