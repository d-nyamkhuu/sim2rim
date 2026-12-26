import unittest

import numpy as np

from rim.diagnostics import ownership, palm_distance
from rim.game import simulate
from rim.timeline import HZ, J


class GameTests(unittest.TestCase):
    def test_directed_into_live(self):
        r = simulate()
        self.assertEqual(len(r), 6*HZ)
        self.assertEqual(len(r.actors), 13)
        self.assertEqual(r.meta["score"], [2, 0])
        self.assertFalse(r.meta["cuts"])
        self.assertFalse(ownership(r))
        self.assertLess(abs(palm_distance(r)[r.hands]).max(), .04)
        names = [e["type"] for e in r.events]
        for key in ("pass", "gather", "release", "score", "inbound"):
            self.assertIn(key, names)
        self.assertLess(names.index("release"), names.index("score"))
        self.assertLess(names.index("score"), names.index("inbound"))
        self.assertIn("catch", names[names.index("inbound"):])

    def test_continuity_through_changes_of_possession(self):
        r = simulate("live", 1, 22.)
        self.assertEqual(ownership(r), [])
        self.assertFalse(r.meta["cuts"])
        self.assertTrue(all(r.meta["score"]))
        self.assertTrue(any(e["type"] == "dribble" for e in r.events))
        xy = r.joints[:, :, J["pelvis"], :2]
        self.assertLess(np.linalg.norm(np.diff(xy, axis=0), axis=-1).max()*HZ, 8.)
        i, j = np.triu_indices(10, 1)
        self.assertGreater(np.linalg.norm(xy[:, i]-xy[:, j], axis=2).min(), .70)
        self.assertLess(np.linalg.norm(np.diff(r.ball, axis=0), axis=-1).max()*HZ, 22.)

    def test_missed_shot_recovery(self):
        def miss(g):
            if g.possession == 0:
                g.shot("jumper", make=False)
        r = simulate("live", 8, 5., opening=miss)
        names = [e["type"] for e in r.events]
        self.assertLess(names.index("miss"), names.index("rebound"))
        self.assertFalse(ownership(r))
        self.assertFalse(r.meta["cuts"])

    def test_repeatable_alternate_court(self):
        a, b = [simulate("live", 5, 3., pace=1.5, defense="zone", court="fiba") for _ in range(2)]
        self.assertEqual(a.meta, b.meta)
        self.assertEqual(a.events, b.events)
        np.testing.assert_array_equal(a.joints, b.joints)
        self.assertEqual(a.meta["defense"], "zone_23")

    def test_invalid_inputs(self):
        for kw in (dict(scenario="unknown"), dict(duration=0), dict(court="fake"),
                   dict(pace=.2), dict(hand="either"), dict(defense="none")):
            with self.assertRaises(ValueError):
                simulate(**kw)
