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
