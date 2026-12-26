import unittest

import numpy as np

from rim.anatomy import norm
from rim.body import solve
from rim.timeline import HZ, J


def inputs(speed=0.):
    ticks = np.arange(240)
    xy = np.column_stack((speed*ticks/HZ, np.zeros_like(ticks)))
    f = np.tile([1., 0.], (len(ticks), 1))
    ball = np.column_stack((xy, np.ones(len(ticks))))
    return xy, f, ball, np.zeros((len(ticks), 2), bool)


class UpperBody(unittest.TestCase):
    def test_loading_and_extension_mirror_with_shooting_side(self):
        h = 1.94
        xy, f, ball, hands = inputs()
        t = np.arange(len(ball))
        jump = .32*np.maximum(0., 1-((t-120)/29)**2)
        for i, side in enumerate(("l_", "r_")):
            p = solve(h, xy, f, ball, hands, jump=jump, shots=((120, "jumper", i),)).joints
            pelvis = p[:, J["pelvis"]]
            chest = p[:, J["chest"]]-pelvis
            shoulder = (p[:, J[side+"shoulder"]]-pelvis)/h
            # Lead upward with the shooting shoulder as the trunk unfolds.
            self.assertGreater(chest[75:95, 0].max()-chest[120, 0], .09)
            self.assertAlmostEqual(shoulder[120, 0], .025, delta=.008)
            self.assertAlmostEqual(shoulder[120, 2], .292, delta=.008)
            self.assertGreater((1-2*i)*shoulder[120, 1], .08)
            self.assertLess(norm(np.diff(chest, axis=0)).max()*HZ, 3.)

    def test_free_arm_shields_while_driving(self):
        xy, f, ball, hands = inputs(3.)
        ball += [.39, -.33, .08]
        idle = solve(1.94, xy, f, ball, hands).joints
        hands[::35, 1] = True
        p = solve(1.94, xy, f, ball, hands).joints
        window = slice(40, 170)
        def height(q):
            return (q[window, J["l_hand"], 2]-q[window, J["l_shoulder"], 2]).mean()
        self.assertGreater(height(p)-height(idle), .12)
        self.assertGreater((p[window, J["chest"], 0]-idle[window, J["chest"], 0]).mean(), .05)

    def test_grounded_closeout_tracks_high_ball_on_one_side_and_recovers(self):
        xy, f, ball, hands = inputs()
        ball += [1.22, .65, 0.]
        ball[:, 2] += 1.45*np.clip((90-abs(np.arange(len(ball))-120))/55, 0., 1.)
        p = solve(1.94, xy, f, ball, hands, defender=True).joints
        arm = p[:, J["l_hand"]]-p[:, J["l_shoulder"]]
        self.assertGreater(arm[120, 2], .33)
        self.assertGreater(p[120, J["l_hand"], 2]-p[120, J["r_hand"], 2], .45)
        self.assertLess(arm[-1, 2], -.08)
        self.assertLess(norm(np.diff(arm, axis=0)).max()*HZ, 6.)

    def test_centered_closeout_commits_one_hand_at_ground_and_in_air(self):
        xy, f, ball, hands = inputs()
        ball += [1.22, 0., .1]
        ticks = np.arange(len(ball))
        ball[:, 2] += np.clip((ticks-60)*8./HZ, 0., 1.48)
        for jump in (np.zeros(len(ball)), .32*np.maximum(0., 1-((ticks-120)/29)**2)):
            p = solve(1.94, xy, f, ball, hands, defender=True, jump=jump).joints
            arm = p[:, [J["l_hand"], J["r_hand"]]]-p[:, [J["l_shoulder"], J["r_shoulder"]]]
            self.assertGreater(arm[120, :, 2].max(), .44 if jump.any() else .33)
            self.assertGreater(np.ptp(arm[120, :, 2]), .44)
            self.assertLess(norm(np.diff(arm, axis=0)).max()*HZ, 8.)
            self.assertLess(arm[60, :, 2].max(), .01)

    def test_slow_dribble_carries_pressure_smoothly_but_a_pass_releases_it(self):
        xy, f, ball, hands = inputs(3.)
        ball += [.39, -.33, .08]
        def drive(gap, away=0.):
            hands[:] = False
            hands[35:55, 1] = hands[55+gap:75+gap, 1] = True
            path = ball.copy()
            path[75:105, 0] += away
            p = solve(1.94, xy, f, path, hands).joints
            return p[88, J["l_hand"]]-p[88, J["l_shoulder"]]
        self.assertLess(norm(drive(65)-drive(66)), .025)
        self.assertGreater(drive(60)[2]-drive(60, 4.)[2], .06)

    def test_rear_dribble_stays_below_the_shoulder_and_keeps_contact(self):
        from rim.rules import simulate

        for hand in ("left", "right"):
            with self.subTest(hand=hand):
                r = simulate(seed=1, duration=6., warmup=.6, hand=hand, start="behind_back_drive")
                start = next(e["tick"] for e in r.events if e["type"] == "receive")
                stop = next(e["tick"] for e in r.events if e["type"] == "dribble" and e["tick"] > start)
                side = "r_" if hand == "left" else "l_"
                i = int(hand == "left")
                p = r.joints[:stop+12, 0]
                shoulder = p[:, J[side+"shoulder"]]
                self.assertTrue(r.hands[start:stop+1, 0, i].all())
                self.assertLess((p[:, J[side+"elbow"]]-shoulder)[:, 2].max(), 0.)
                for part in ("elbow", "wrist", "hand"):
                    arm = p[:, J[side+part]]-shoulder
                    self.assertLess(norm(np.diff(arm, axis=0)).max()*HZ, 10.)
                radial = p[start:stop+1, J[side+"hand"]]-r.ball[start:stop+1]
                np.testing.assert_allclose(norm(radial), r.meta["ball_radius"], atol=1.e-6)
                self.assertLess(norm(np.diff(radial, axis=0)).max(), .015)

    def test_lateral_rebound_far_arm_clears_the_chest(self):
        from rim.rules import simulate

        r = simulate(seed=1, duration=6., warmup=.6, hand="right", start="halfcourt")
        catch = next(e["tick"] for e in r.events
                     if e["type"] == "rebound" and e["actor"] == 8 and e["tick"] > 417)
        p = r.joints[catch-45:catch+16, 8]
        pelvis = p[:, J["pelvis"]]
        up = p[:, J["neck"]]-pelvis
        up /= norm(up)[:, None]
        shoulder, elbow, wrist = (p[:, J["r_"+part]] for part in ("shoulder", "elbow", "wrist"))
        for t in (0., .25, .5, .75, 1.):
            point = elbow + t*(wrist-elbow)
            self.assertGreater(norm(np.cross(point-pelvis, up)).min(), .09*r.actors[8]["height"])
        self.assertLess(norm(np.diff(elbow-shoulder, axis=0)).max()*HZ, 15.)

    def test_stepback_guard_recovers_around_the_shoulder(self):
        from sim2rim.bridge import simulate

        for seed, side in ((1, "r_"), (13, "l_")):
            with self.subTest(seed=seed):
                r = simulate(start="stepback_three", seed=seed, hand="right", fps=HZ, duration=6.)
                p = np.stack([f["joints"][1] for f in r["frames"][200:260]])
                elbow = p[:, J[side+"elbow"]]
                speed = norm(np.diff(elbow, axis=0))*HZ
                self.assertLess(speed.max(), 10.)

    def test_lateral_hold_keeps_the_turn_and_centered_high_ball_is_stable(self):
        xy, f, ball, hands = inputs()
        hands[70:165] = True
        for sign in (-1., 1.):
            ball[:] = [.22, .48*sign, 1.4]
            p = solve(1.94, xy, f, ball, hands).joints
            across = p[:, J["r_shoulder"], 0]-p[:, J["l_shoulder"], 0]
            self.assertGreater((sign*across[70:130]).min(), .16)
            ball[:] = [.03, .05*sign, 2.]
            p = solve(1.94, xy, f, ball, hands).joints
            across = p[:, J["r_shoulder"], 0]-p[:, J["l_shoulder"], 0]
            self.assertLess(abs(across[70:130]).max(), .03)
