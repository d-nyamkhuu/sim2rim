import unittest

import numpy as np

from sim2rim.engine.physics import GRAVITY
from sim2rim.engine.routes import SCENARIOS, proposals, request, routes
from sim2rim.engine.timeline import HZ


class RoutesTests(unittest.TestCase):
    def test_timing_and_plant_variants(self):
        req = request()
        choices = list(proposals(req, 9))
        self.assertGreater(len({p["times"]["catch"] for p in choices}), 2)
        self.assertGreater(len({p["step"] for p in choices}), 2)
        self.assertEqual(choices, list(proposals(req, 9)))

    def test_mirror_and_start(self):
        for scenario in SCENARIOS:
            req = request(scenario)
            proposal = next(proposals(req, 1))
            tracks, events = routes(req, proposal)
            mirror, _ = routes(request(scenario, hand="left"), proposal)
            for a, b, p in zip(tracks, mirror, req["actors"]):
                np.testing.assert_allclose(a.xy[0], p["xy"])
                np.testing.assert_allclose(a.xy, b.xy * [1., -1.])
                np.testing.assert_allclose(a.facing, b.facing * [1., -1.])
            if scenario != "outlet":
                airborne = slice(events[0]["tick"], events[1]["tick"]+1)
                np.testing.assert_allclose(np.diff(tracks[0].jump[airborne], n=2), -GRAVITY/HZ**2)
                np.testing.assert_allclose(np.diff(tracks[0].xy[airborne], n=2, axis=0), 0, atol=1e-12)


class PlannerTests(unittest.TestCase):
    def test_valid_actions_and_possession(self):
        from sim2rim.engine.play import plan
        from sim2rim.engine.timeline import J
        from sim2rim.engine.physics import RADIUS
        for s in SCENARIOS:
            for pace, hand in ((1., "right"), (1.5, "left")):
                with self.subTest(s=s, pace=pace):
                    req = request(s, pace=pace, hand=hand)
                    replay = plan(req)
                    self.assertEqual(sum(c.get("committed", False) for c in replay.meta["attempts"]), 1)
                    np.testing.assert_allclose(replay.ball[0], req["ball"])
                    self.assertEqual(replay.owner[0], req["owner"])
                    events = {e["type"]: e["tick"] for e in replay.events}
                    for name, (a, b) in req["windows"].items():
                        self.assertTrue(a <= events[name] <= b)
                    if s != "stepback":
                        self.assertEqual(replay.owner[events["pass"]-1], 2)
                        self.assertTrue((replay.owner[events["pass"]:events["catch"]] == -1).all())
                        self.assertEqual(replay.owner[events["catch"]], 0)
                    if s != "outlet":
                        self.assertIn("score", events)
                        self.assertLess(events["takeoff"], events["release"])
                        self.assertLess(events["release"], events["land"])
                        self.assertTrue((replay.owner[events["release"]:] == -1).all())
                    palms = replay.joints[:, :, [J["l_hand"], J["r_hand"]]]
                    distances = np.linalg.norm(palms - replay.ball[:, None, None], axis=-1)
                    np.testing.assert_allclose(distances[replay.hands], RADIUS, atol=.008)

    def test_reproducible(self):
        from sim2rim.engine.play import plan
        a, b = [plan(request(seed=19), attempts=3) for _ in range(2)]
        np.testing.assert_equal(a.joints, b.joints)
        self.assertEqual(a.events, b.events)
        self.assertEqual(a.meta, b.meta)

    def test_exhaustion_is_a_result(self):
        from sim2rim.engine.play import plan, Unsatisfied
        req = request()
        req["actors"][1]["xy"] = req["actors"][0]["xy"]
        with self.assertRaises(Unsatisfied) as caught:
            plan(req, attempts=3)
        self.assertEqual(len(caught.exception.attempts), 3)
        self.assertTrue(all(a["rejected"] == "Player clearance" for a in caught.exception.attempts))

    def test_outlet_dribble_keeps_running_speed_to_clip_end(self):
        from sim2rim.engine.play import plan
        r = plan(request("outlet"), attempts=1)
        actor = np.asarray(r.meta["xy"])[:, 0]
        start = next(e["tick"] for e in r.events if e["type"] == "dribble")
        before, after = np.diff(r.ball[start-1:start+2, :2], axis=0)*HZ
        self.assertLess(np.linalg.norm(before-after), .6)
        heading = r.meta["yaw"][-1][0]
        forward = np.array([np.cos(heading), np.sin(heading)])
        expected = actor[-1] + .4*forward + .22*np.array([forward[1], -forward[0]])
        self.assertLess(np.linalg.norm(expected-r.ball[-1, :2]), .09)

    def test_stepback_accepts_initial_velocity(self):
        from sim2rim.engine.play import plan
        req = request("stepback")
        first = plan(req, attempts=1)
        req["ball_velocity"] = [0., 0., .5]
        next_run = plan(req, attempts=1)
        self.assertAlmostEqual((next_run.ball[1, 2]-first.ball[1, 2])*HZ,
                               .5*(1.-1./13)**2)

    def test_contest_momentum_and_recovery(self):
        from sim2rim.engine.play import plan
        from sim2rim.engine.timeline import J
        for pace in (1., 1.5):
            req = request("layup", seed=11, pace=pace)
            r = plan(req)
            chosen = next(c for c in r.meta["attempts"] if c.get("committed"))
            defender = routes(req, chosen)[0][1]
            air = defender.jump > 0.
            np.testing.assert_allclose(np.diff(defender.xy[air], n=2, axis=0), 0., atol=1e-12)
            chest = r.joints[:, 1, J["chest"]]
            self.assertGreater(np.linalg.norm(chest-r.ball, axis=1).min(), .31)
