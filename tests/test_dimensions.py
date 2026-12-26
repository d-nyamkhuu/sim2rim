import math
import unittest

from rim.dimensions import COURTS


class CourtTests(unittest.TestCase):
    def test_paint_geometry(self):
        for court in COURTS.values():
            points = court.landmarks()
            self.assertEqual(len(points), 31)
            self.assertEqual(points["east_rim"], list(court.rim))
            self.assertEqual(points["west_rim"][0], -court.rim[0])
            self.assertGreater(court.board, court.rim[0])
            self.assertLess(court.board, court.length / 2)
            x, y, z = points["east_south_join"]
            self.assertAlmostEqual(math.hypot(x - court.rim[0], y), court.arc)
            self.assertEqual((y, z), (-court.corner, 0.0))
            self.assertEqual(points["west_north_join"], [-x, -y, z])
            self.assertEqual(points["east_north_elbow"][1] * 2, court.lane_width)

    def test_league_scales(self):
        self.assertAlmostEqual(COURTS["nba"].arc / 0.3048, 23.75)
        self.assertAlmostEqual(COURTS["ncaa"].lane_width / 0.3048, 12.0)
        self.assertAlmostEqual(COURTS["wnba"].corner / 0.3048, 22.0)
        self.assertAlmostEqual(COURTS["fiba"].landmarks()["east_arc"][0], 5.675)

    def test_geometry_matches_production_for_all_presets(self):
        import numpy as np
        from rim.dimensions import court_for
        from sim2rim.core.court import get_court
        for league in COURTS:
            for shape in ("rect", "fan"):
                native = court_for(league, shape)
                production = get_court(league, shape)
                for key, value in production.to_dict().items():
                    self.assertEqual(getattr(native, key), value)
                np.testing.assert_equal(native.rim, production.rim_center(1))
                self.assertEqual(native.board, production.backboard_x(1))
                if shape == "fan":
                    np.testing.assert_equal(native.board_profile(), production.fan_profile())
        self.assertAlmostEqual(COURTS["fiba"].rim[2], 3.048)
        self.assertAlmostEqual(COURTS["fiba"].restricted, 1.25)
        self.assertAlmostEqual(COURTS["wnba"].ball_radius, .1155)
        self.assertAlmostEqual(COURTS["nba"].ball_radius, .1194)
