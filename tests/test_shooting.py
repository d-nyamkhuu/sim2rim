"""Biomechanics at contact, measured from solved replay landmarks."""
import unittest

import numpy as np

from sim2rim.engine.anatomy import norm, unit
from sim2rim.engine.rules import simulate
from sim2rim.engine.timeline import HZ, J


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

    def test_special_finishes_keep_the_aimed_release_connected(self):
        for start, result in (("halfcourt", "make_hook"), ("halfcourt", "make_floater"),
                              ("halfcourt", "alley_oop_layup"), ("halfcourt", "putback"),
                              ("onehand_dunk", None), ("finger_roll", None),
                              ("free_throw", None)):
            with self.subTest(start=start, result=result):
                r = simulate(start=start, seed=13, hand="right", duration=3., warmup=.6,
                             outcomes=[result] if result else None)
                shot = [e for e in r.events if e["type"] == "release"][-1]
                t, a = shot["tick"], shot["actor"]
                side = "l_" if r.actors[a]["left_handed"] else "r_"
                shoulder, elbow, wrist, hand = (r.joints[t, a, J[side+j]] for j in
                                                ("shoulder", "elbow", "wrist", "hand"))
                if result == "alley_oop_layup":
                    self.assertLess(r.ball[t, 2], r.meta["rim"][2])
                    self.assertGreater(shot["velocity"][2], 0.)
                extension = angle(elbow-shoulder, wrist-elbow)
                self.assertLess(extension, 55. if shot["kind"] == "dunk" else 32.)
                self.assertAlmostEqual(norm(hand-r.ball[t]), r.meta["ball_radius"], places=5)
                velocity = np.asarray(shot["velocity"])
                held = (r.ball[t]-r.ball[t-1])*HZ
                self.assertGreater(held @ velocity, .60*(velocity @ velocity))
                self.assertFalse(r.hands[t+1, a].any())

    def test_last_bounce_does_not_snap_the_elbow_at_the_gather(self):
        for move, hand in (("stepback_three", "right"), ("stepback_three", "left"),
                           ("onehand_dunk", "right")):
            with self.subTest(move=move, hand=hand):
                r = simulate(start=move, seed=1, duration=3., warmup=.6, hand=hand)
                release = next(e["tick"] for e in r.events if e["type"] == "release")
                arm = hand[0]
                elbow = r.joints[:release, 0, J[arm+"_elbow"]]-r.joints[:release, 0, J[arm+"_shoulder"]]
                self.assertLess(norm(np.diff(elbow, axis=0)).max()*HZ, 14.)

    def test_receiver_presents_both_hands_before_a_descending_catch(self):
        r = simulate(start="halfcourt", outcomes=["make_layup"], seed=13,
                     duration=3., warmup=.6, max_event_attempts=1)
        catch = next(e for e in r.events if e["type"] == "catch")
        t, actor = catch["tick"], catch["actor"]
        hands = r.joints[:, actor, [J["l_hand"], J["r_hand"]]]
        shoulders = r.joints[:, actor, [J["l_shoulder"], J["r_shoulder"]]]
        # The ball is still above the head. Both open hands have come
        # up near chest height, then cushion the ball as it comes down.
        ready = t-HZ//6
        self.assertGreater(r.ball[ready, 2], r.joints[ready, actor, J["head"], 2])
        self.assertTrue(np.all(hands[ready, :, 2] > shoulders[ready, :, 2]-.15))
        self.assertTrue(np.all(hands[ready, :, 2] > hands[t, :, 2]+.07))
        self.assertGreater(norm(hands[ready, 0]-hands[ready, 1]),
                           norm(hands[t, 0]-hands[t, 1])+.08)
        self.assertFalse(r.hands[ready:t, actor].any())
        self.assertTrue(r.hands[t, actor].all())
        np.testing.assert_allclose(norm(hands[t]-r.ball[t]), r.meta["ball_radius"], atol=1.e-5)
        self.assertLess(norm(np.diff(hands[ready:t+1], axis=0)).max()*HZ, 3.)

    def test_high_reception_and_short_dribble_gap(self):
        from sim2rim.engine.body import solve
        t = np.arange(180)
        xy = np.zeros((len(t), 2))
        facing = np.tile([1., 0.], (len(t), 1))
        ball = np.tile([.46, 0., 2.13], (len(t), 1))
        ball[:, 2] += np.maximum(0, 100-t)*.033
        hands = np.zeros_like(xy, dtype=bool)
        hands[100:] = True
        q = solve(2., xy, facing, ball, hands).joints
        arm = q[73:89, J["l_hand"]]-q[73:89, J["l_shoulder"]]
        self.assertLess(norm(arm).max(), .68)
        self.assertLess(norm(np.diff(arm, axis=0)).max()*HZ, 5.)

        # The right hand just pushed a dribble. Finishing it with both
        # hands should not pull the other arm in before the last bounce.
        ball[:, 2] = 1.24
        hands[52:63, 1] = True
        gather = solve(2., xy, facing, ball, hands).joints
        hands[100, 0] = False
        staggered = solve(2., xy, facing, ball, hands).joints
        np.testing.assert_allclose(gather[60, J["l_hand"]], staggered[60, J["l_hand"]])
