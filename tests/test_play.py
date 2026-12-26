import unittest

import numpy as np

from rim.physics import GRAVITY
from rim.routes import SCENARIOS, proposals, request, routes
from rim.timeline import HZ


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
        from rim.play import plan
        from rim.timeline import J
        from rim.physics import RADIUS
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
        from rim.play import plan
        a, b = [plan(request(seed=19), attempts=3) for _ in range(2)]
        np.testing.assert_equal(a.joints, b.joints)
        self.assertEqual(a.events, b.events)
        self.assertEqual(a.meta, b.meta)

    def test_exhaustion_is_a_result(self):
        from rim.play import plan, Unsatisfied
        req = request()
        req["actors"][1]["xy"] = req["actors"][0]["xy"]
        with self.assertRaises(Unsatisfied) as caught:
            plan(req, attempts=3)
        self.assertEqual(len(caught.exception.attempts), 3)
        self.assertTrue(all(a["rejected"] == "Player clearance" for a in caught.exception.attempts))
