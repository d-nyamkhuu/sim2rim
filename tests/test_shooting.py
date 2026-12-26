"""Biomechanics at contact, measured from solved replay landmarks."""
import unittest

import numpy as np

from rim.anatomy import norm, unit
from rim.rules import simulate
from rim.timeline import J


def angle(first, second):
    cosine = (unit(first)*unit(second)).sum(-1)
    return np.degrees(np.arccos(np.clip(cosine, -1., 1.)))


class ShotTests(unittest.TestCase):
    def test_high_release_and_follow_through(self):
        for start, result, hand in (("halfcourt", "make_jumper", "right"),
                                    ("stepback_three", "make_three", "left"),
                                    ("halfcourt", "make_layup", "left")):
            with self.subTest(start=start, result=result):
                r = simulate(start=start, outcomes=[result], seed=13, hand=hand,
                             duration=3., warmup=.6, max_event_attempts=1)
                shot = next(e for e in r.events if e["type"] == "release")
                t, a = shot["tick"], shot["actor"]
                primary = int(hand == "right")
                pose = r.joints[:, a]
                shoulder, elbow, wrist, palm = (pose[:, J[hand[0]+"_"+j]] for j in
                                                ("shoulder", "elbow", "wrist", "hand"))
                guide = pose[:, J["rl"[primary]+"_hand"]]
                bend = angle(elbow-shoulder, wrist-elbow)
                flex = angle(wrist-elbow, palm-wrist)
                self.assertTrue(r.hands[t-19, a].all())
                self.assertFalse(r.hands[t-7:t+1, a, 1-primary].any())
                self.assertTrue(r.hands[t-7:t+1, a, primary].all())
                self.assertFalse(r.hands[t+1, a].any())
                grip = slice(t-19, t+1)
                np.testing.assert_allclose(norm(palm[grip]-r.ball[grip]),
                                           r.meta["ball_radius"], atol=1.e-5)
                self.assertGreater(bend[t-15], 80.)
                self.assertLess(bend[t:t+24].max(), 26.)
                self.assertGreater(flex[t-10], 24.)
                self.assertLess(flex[t], 10.)
                snap = flex[t+12:t+24].min()
                if result == "make_layup":
                    self.assertGreater(snap, 20.)
                    self.assertLess(snap, 34.)
                else:
                    self.assertGreater(snap, 35.)
                hold = slice(t, t+24)
                self.assertGreater((palm[hold, 2]-pose[hold, J["head_top"], 2]).min(), .06)
                if result == "make_layup":
                    self.assertGreater(palm[t, 2]-guide[t, 2], .52)
