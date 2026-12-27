import math
import unittest

from sim2rim.engine.dimensions import COURTS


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

        from sim2rim.core.court import get_court
        from sim2rim.engine.dimensions import court_for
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

    def test_recording_uses_same_board_and_ball_as_bridge(self):
        import tempfile
        from pathlib import Path

        import numpy as np

        from sim2rim.bridge import sample, simulate
        from sim2rim.engine.timeline import Replay

        with tempfile.TemporaryDirectory() as directory:
            options = dict(duration=2.8, fps=24, seed=3, court="wnba",
                           start="running_bank", cache_dir=directory)
            simulate(**options, environment="gym", board_shape="fan")
            simulate(**options, environment="arena", board_shape="rect")
            recordings = [Replay.load(p) for p in Path(directory).rglob("*.npz")]
            self.assertEqual(len(recordings), 2)
            for recording in recordings:
                league = sample(recording, 24)["court"]
                env = recording.meta["environment"]
                self.assertEqual(league.board_shape, "fan" if env == "gym" else "rect")
                self.assertEqual(recording.meta["ball_radius"], league.ball_radius)
                bounce = next(e for e in recording.events if e["type"] == "bounce")
                self.assertAlmostEqual(bounce["position"][2], league.ball_radius)
                bank = next(e for e in recording.events if e["type"] == "board_hit")
                np.testing.assert_allclose(abs(bank["position"][0]),
                                           league.backboard_x(1)-league.ball_radius)

    def test_corner_and_arc_stripe_edges(self):
        import numpy as np

        from sim2rim.engine.official import arc_distance

        for league in COURTS.values():
            for side in (-1, 1):
                # Very near a baseline the straight sideline stripe governs,
                # even where the radius to the rim exceeds the three-point arc.
                points = np.array([[side*(league.half_length-.08), league.corner-.01],
                                   [side*league.basket_x(1), -league.corner-.01],
                                   [side*(league.rim[0]-league.arc-.01), 0.]])
                np.testing.assert_allclose(arc_distance(points, league, side), [-.01, .01, .01])
                for point in points:
                    self.assertLess(league.three_line_distance(point, side), 0.)
