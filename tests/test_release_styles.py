import unittest

import numpy as np

from sim2rim.engine.anatomy import norm
from sim2rim.engine.physics import ballistic
from sim2rim.engine.rules import simulate
from sim2rim.engine.timeline import J


class ReleaseStyleTests(unittest.TestCase):
    def test_onehand_push_after_dribble_from_either_side(self):
        for hand in ("left", "right"):
            r = simulate(seed=3, duration=3., defense="zone_23", warmup=.6,
                         hand=hand, require_event="pass:onehand", max_event_attempts=1)
            throw = next(e for e in r.events if e["type"] == "pass")
            catch = next(e for e in r.events if e["type"] == "catch")
            self.assertEqual(throw["kind"], "onehand")
            self.assertEqual(throw["target"], catch["actor"])
            self.assertTrue(any(e["type"] == "receive" for e in r.events))
            t, a, h = throw["tick"], throw["actor"], int(hand == "right")
            grip = r.hands[t-16:t+1, a]
            self.assertTrue(grip[:, h].all())
            self.assertFalse(grip[:, 1-h].any())
            palm = r.joints[t, a, J[hand[0]+"_hand"]]
            self.assertLess((palm-r.ball[t]) @ throw["velocity"], -.5)
            flight = np.arange(catch["tick"]-t+1)
            np.testing.assert_allclose(r.ball[t+flight],
                                       ballistic(r.ball[t], throw["velocity"], flight), atol=1e-5)
            self.assertGreater(norm(r.ball[:, None]-r.joints[:, :, J["head"]]).min(), .22)

    def test_zone_set_shot_uses_two_planted_feet_and_preserves_jumper_outcome(self):
        for outcome in ("make_jumper", "miss_jumper"):
            r = simulate(seed=1, duration=6., outcomes=[outcome],
                         require_event="release:set_shot", max_event_attempts=1)
            shot = next(e for e in r.events if e["type"] == "release")
            t, a = shot["tick"], shot["actor"]
            self.assertEqual(shot["kind"], "set_shot")
            self.assertEqual(shot["points"], 2)
            self.assertTrue(r.feet[t-12:t+13, a].all())
            self.assertFalse(any(e["actor"] == a and e["type"] == "takeoff" for e in r.events))
            self.assertGreater(r.ball[t, 2], r.joints[t, a, J["head_top"], 2])
            result = next(e for e in r.events if e["type"] in ("score", "miss"))
            self.assertEqual(result["kind"], "set_shot")
            self.assertEqual(result["outcome"], outcome)
            self.assertEqual(result["type"], "score" if outcome.startswith("make") else "miss")
