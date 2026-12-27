import unittest

import numpy as np

from sim2rim.engine.dimensions import COURTS
from sim2rim.engine.routes import proposals, request, routes
from sim2rim.engine.strategy import DEFENSES
from sim2rim.engine.team import Floor, lineup, opening
from sim2rim.engine.timeline import HZ


class TeamTests(unittest.TestCase):
    def floor(self, defense="man", tracks=()):
        court = COURTS["nba"]
        xy = opening(7, court, "layup", "right")
        return Floor(361, court, 7, defense, 1., xy, tracks)

    def test_roster_roles(self):
        roster = lineup(17, request("layup", 17)["actors"])
        self.assertEqual([p["id"] for p in roster], list(range(13)))
        self.assertEqual([p["team"] for p in roster], [0, 1]*5 + [-1]*3)
        self.assertEqual([p["role"] for p in roster[:3]], ["shooter", "defender", "passer"])
        self.assertEqual([p["role"] for p in roster[10:]], ["official"]*3)

    def test_coverages(self):
        results = []
        for defense in DEFENSES:
            floor = self.floor(defense)
            floor.move(240, 0, [10, -1.5], "drive")
            floor.move(360, 0, [10, -1.5], "pass", target=4)
            self.assertTrue(np.isfinite(floor.xy).all())
            i, j = np.triu_indices(13, 1)
            gap = np.linalg.norm(floor.xy[:, i]-floor.xy[:, j], axis=2)
            self.assertGreater(gap.min(), .75)
            speeds = np.linalg.norm(np.diff(floor.xy, axis=0), axis=2)*HZ
            self.assertLess(speeds.max(), 8.)
            self.assertTrue((speeds.max(axis=0) > .1).all())
            np.testing.assert_allclose(np.linalg.norm(floor.facing, axis=-1), 1.)
            results.append(floor.xy[-1, 1:10:2])
        self.assertGreater(np.std(results, axis=0).mean(), .1)

    def test_priority_of_committed_routes(self):
        req = request("layup")
        tracks, _ = routes(req, next(proposals(req, 1)))
        floor = self.floor(tracks=tracks)
        floor.move(360, 0, np.asarray(req["rim"][:2]), "drive")
        for i, track in enumerate(tracks):
            np.testing.assert_array_equal(floor.xy[:360, i], track.xy)

    def test_box_out_slows_a_fast_cutter_before_contact(self):
        floor = self.floor()
        floor.xy[0, 2:4] = [[8.4, 0.], [10., 0.]]
        floor.velocity[2] = [5., 0.]
        floor.move(120, 0, floor.xy[0, 0], "rebound", chase=5, focus=floor.hoop(0))
        begin, _, guard, cutter = floor.boxouts[0]
        self.assertEqual((guard, cutter), (3, 2))
        # Compare the two steering intervals straddling the first braking
        # update. Neither body has reached the separation constraint.
        dt = 4 / HZ
        points = floor.xy[begin:begin+9:4]
        gap = np.linalg.norm(points[:, guard] - points[:, cutter], axis=1)
        self.assertGreater(gap.min(), .81)
        velocity = np.diff(points[:, cutter], axis=0) / dt
        self.assertLess(np.linalg.norm(velocity[1]), np.linalg.norm(velocity[0]))
        self.assertLessEqual(np.linalg.norm(velocity[1]-velocity[0]) / dt, 10.8+1e-6)

    def test_corner_holds_spacing_as_one_helper_tags_the_drive(self):
        floor = self.floor()
        xy = floor.xy[0]
        xy[0] = [9.7, -1.2]
        xy[1] = [10.5, -.5]
        xy[4] = [11., -6.6]
        floor.velocity[0] = [2.5, 0.]
        targets, defense = floor._goals(0, [11., -.8], "drive", -1, None, -1)
        self.assertLess(np.linalg.norm(targets[4]-xy[4]), .15)
        floor.velocity[0] = [0., 0.]
        stopped, _ = floor._goals(0, [11., -.8], "drive", -1, None, -1)
        self.assertLess(targets[9, 1], stopped[9, 1]-.5)
        np.testing.assert_array_equal(targets[defense[1:-1]], stopped[defense[1:-1]])

    def test_weak_side_can_stand_tall_and_relax_after_basket(self):
        floor = self.floor()
        floor.move(36, 0, floor.xy[0, 0], "hold")
        stance = floor.defend[20]
        self.assertEqual(stance[1], 1.)
        self.assertLess(stance[5], .6)
        self.assertFalse(stance[::2].any())
        floor.move(72, 0, floor.xy[36, 0], "retrieve", chase=9, focus=floor.hoop(0))
        self.assertLess(np.max(floor.defend[66]), .3)

    def test_wings_read_the_jumper_while_the_low_guard_steps_in(self):
        from sim2rim.engine import staging
        from sim2rim.engine.game import Game

        game = Game("live", 13, 4., 1., "right", "man", "nba")
        staging.opening(game, "halfcourt", "make_jumper")
        start, end = [e["tick"] for e in game.events if e["type"] in ("release", "score")]
        floor = game.floor
        wings = [2, 4, 8]
        offset = floor.xy[start:end+1, wings] - floor.xy[start, wings]
        self.assertLess(np.linalg.norm(offset, axis=2).max(), .8)
        # The nearest low help defender steps in but the corner stays home.
        depth = np.linalg.norm(floor.xy[[start, end]]-floor.hoop(0), axis=2)
        self.assertGreater(depth[0, 9]-depth[1, 9], .7)
        self.assertLess(abs(depth[0, 4]-depth[1, 4]), .2)
        # One high player gets back as the shot comes down.
        self.assertLess(floor.xy[end, 6, 0], floor.xy[end-30, 6, 0]-.5)

    def test_stepback_wings_follow_the_shot_before_turning_upcourt(self):
        from sim2rim.engine import signature
        from sim2rim.engine.game import Game

        game = Game("live", 1, 3., 1., "right", "man", "nba")
        signature.opening(game, "stepback_three", None)
        start, end = [e["tick"] for e in game.events if e["type"] in ("release", "score")]
        floor = game.floor
        wings = [2, 8]
        flight = slice(start, end+1)
        toward = game.ball[flight, None, :2]-floor.xy[flight, wings]
        toward /= np.linalg.norm(toward, axis=-1, keepdims=True)
        aligned = np.sum(toward*floor.facing[flight, wings], axis=-1)
        self.assertGreater(aligned.min(), .6)
        # The deep shooter covers transition after landing.
        self.assertLess(floor.xy[end, 0, 0], floor.xy[start, 0, 0]-1.)
        self.assertLess(np.linalg.norm(floor.xy[end, wings]-floor.xy[start, wings], axis=1).max(), .5)

    def test_contester_brakes_from_the_landing_point(self):
        floor = self.floor()
        floor.locked[1] = 48
        floor.xy[:49, 1, 0] = np.linspace(6., 6.8, 49)
        floor.xy[:49, 1, 1] = 0.
        watch, brake, _ = floor._watch_shot(0, 9, 24)
        self.assertGreater(brake[watch == 1, 0].item(), floor.xy[48, 1, 0])

    def test_tracking_the_ball_preserves_live_rebounding_routes(self):
        baseline, tracked = self.floor(), self.floor()
        focus = baseline.hoop(0)
        arc = np.linspace(baseline.xy[0, 0], focus, HZ)
        for floor, flight in ((baseline, None), (tracked, arc)):
            floor.move(240, 0, floor.xy[0, 0], "rebound", focus=focus,
                       chase=1, shot_tick=0, flight=flight)
        np.testing.assert_array_equal(tracked.xy, baseline.xy)
        self.assertTrue(baseline.boxouts)
        self.assertEqual(tracked.boxouts, baseline.boxouts)
