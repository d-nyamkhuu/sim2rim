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
        indices = [J[s+"_"+j] for s in "lr" for j in ("elbow", "wrist", "hand")]
        arms = pose[:, indices]
        edges = r.joints[max(0, e["tick"]-1):e["end_tick"]+2, actor][:, indices]
        self.assertLess(norm(np.diff(edges, axis=0)).max()*HZ, 13.)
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

    def test_box_out_takes_inside_track_with_wide_stance(self):
        r, e, pose = self.action("box_out")
        self.assertNotEqual(e["actor"] % 2, e["target"] % 2)
        hips = pose[:, J["pelvis"], :2]
        opponent = r.joints[e["tick"]:e["end_tick"]+1, e["target"], J["pelvis"], :2]
        lateral = pose[:, J["l_hip"], :2]-pose[:, J["r_hip"], :2]
        front = lateral[:, ::-1]*[1., -1.]
        inside = ((hips-opponent)*front).sum(1) > 0.
        close = norm(hips-opponent) < 1.38
        wide = norm(pose[:, J["l_hand"]]-pose[:, J["r_hand"]]) > 1.30
        self.assertGreater((inside & close & wide).sum(), 24)
        miss = next(ev for ev in r.events if ev["type"] == "miss")
        self.assertLess(e["tick"], miss["tick"])
        self.assertGreater(e["end_tick"], miss["tick"])

    def test_clap_joins_then_separates_both_palms_twice(self):
        r, e, pose = self.action("clap")
        distances = norm(pose[:, J["l_hand"]]-pose[:, J["r_hand"]])
        a, b = np.array(e["contacts"])-e["tick"]
        self.assertLess(max(distances[a], distances[b]), .073)
        self.assertGreater(distances[(a+b)//2], .38)
        self.assertFalse(r.hands[e["tick"]:e["end_tick"]+1, e["actor"]].any())

    def test_two_hand_celebration_follows_a_three(self):
        r, e, p = self.action("celebrate")
        scored = next(ev for ev in r.events if ev["type"] == "score")
        self.assertEqual(scored["points"], 3)
        self.assertGreater(e["tick"], scored["tick"])
        hands = p[:, [J["l_hand"], J["r_hand"]], 2]
        self.assertGreater((hands.min(axis=1) > p[:, J["head_top"], 2]).sum(), 20)
        self.assertTrue(r.feet[e["tick"], e["actor"]].any())

    def test_fist_pump_rises_and_drives_down(self):
        r, e, p = self.action("fist_pump", hand="left")
        hand = p[:, J["l_hand"], 2]
        self.assertGreater(hand.max(), p[hand.argmax(), J["head_top"], 2])
        self.assertLess(hand[int(len(hand)*.6)], hand.max()-.33)
        self.assertLess(p[:, J["r_hand"], 2].max(), hand.max()-.4)
        self.assertGreater(e["tick"], e["score_tick"])

    def test_dunk_celebration_waits_for_recovery(self):
        r = simulate("halfcourt", 1, outcomes=["dunk"], duration=5.)
        score = next(e for e in r.events if e["type"] == "score")
        landed = next(e for e in r.events if e["type"] == "land" and e["actor"] == score["actor"])
        cheer = next(e for e in r.events if e.get("kind") == "celebrate")
        self.assertEqual(cheer["actor"], score["actor"])
        self.assertGreater(cheer["tick"]-landed["tick"], 24)

    def test_no_celebration_after_miss(self):
        r = simulate("halfcourt", 1, outcomes=["miss_three"], duration=3.)
        self.assertFalse(any(e.get("kind") in ("clap", "fist_pump", "celebrate") for e in r.events))
