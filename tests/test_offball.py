import unittest

import numpy as np

from rim.anatomy import Rig, norm
from rim.rules import simulate
from rim.timeline import J, HZ


class OffBallTests(unittest.TestCase):
    def action(self, kind, **kwargs):
        r = simulate(seed=1, duration=4., require_event="action:"+kind,
                     max_event_attempts=1, **kwargs)
        e = next(e for e in r.events if e["type"] == "action" and e["kind"] == kind)
        span = slice(e["tick"], e["end_tick"]+1)
        actor = e["actor"]
        self.assertFalse(r.hands[span, actor].any())
        self.assertFalse((r.owner[span] == actor).any())
        pose = r.joints[span, actor]
        arms = pose[:, [J[n] for n in ("l_hand", "r_hand", "l_elbow", "r_elbow")]]
        self.assertLess(norm(np.diff(arms, axis=0)).max()*HZ, 13.)
        self.assertGreater(norm(arms-r.ball[span, None]).min(), r.meta["ball_radius"]+.07)
        for side in ("l_", "r_"):
            bones = pose[:, [J[side+k] for k in ("shoulder", "elbow", "wrist", "hand")]]
            lengths = norm(np.diff(bones, axis=1))
            np.testing.assert_allclose(lengths, np.broadcast_to(Rig(r.actors[actor]["height"]).arm,
                                       lengths.shape), atol=3e-6)
        return r, e, pose

    def test_shows_free_hand_before_the_skip_pass(self):
        r, e, pose = self.action("call_for_ball")
        self.assertGreater(len(pose), 79)
        hand = pose[:, J[e["hand"][0]+"_hand"]]
        self.assertGreater((hand[:, 2]-pose[:, J["head_top"], 2]).max(), .12)
        self.assertLess(hand[-1, 2], hand[:, 2].max()-.35)
        self.assertTrue(any(ev["type"] == "catch" and ev["actor"] == e["actor"] and
                            ev["tick"] > e["end_tick"] for ev in r.events))
