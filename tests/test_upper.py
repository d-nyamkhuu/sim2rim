import unittest

import numpy as np

from sim2rim.engine.anatomy import norm
from sim2rim.engine.body import solve
from sim2rim.engine.timeline import HZ, J
from tests.plays import rebound


def inputs(speed=0.):
    ticks = np.arange(240)
    xy = np.column_stack((speed*ticks/HZ, np.zeros_like(ticks)))
    f = np.tile([1., 0.], (len(ticks), 1))
    ball = np.column_stack((xy, np.ones(len(ticks))))
    return xy, f, ball, np.zeros((len(ticks), 2), bool)


class UpperBody(unittest.TestCase):
    def test_stationary_wing_opens_to_play_and_relaxes_as_the_shot_rises(self):
        xy, f, ball, hands = inputs()
        t = np.arange(len(xy))
        ball[:] = [2.6, 1.55, 1.4]
        ball[:, 2] += 3.1*np.clip((t-84)/36, 0., 1.)
        views = []
        for phase in (.04, .94):
            body = solve(1.94, xy, f, ball, hands, phase=phase, off_ball=True)
            p = body.joints
            self.assertTrue(body.feet.all())
            np.testing.assert_allclose(np.ptp(p[:, J["l_toe"]], axis=0), 0., atol=1.e-12)
            palms = p[:, [J["l_hand"], J["r_hand"]]]-p[:, [J["l_shoulder"], J["r_shoulder"]]]
            self.assertGreater(palms[50, 0, 2]-palms[50, 1, 2], .075)
            self.assertLess(palms[176, 0, 2], palms[50, 0, 2]-.07)
            self.assertGreater(p[176, J["pelvis"], 2], p[50, J["pelvis"], 2]+.015)
            self.assertLess(norm(np.diff(palms, axis=0)).max()*HZ, 3.)
            view = p[:, J["nose"]]-p[:, J["head"]]
            self.assertGreater(view[160, 2], .025)
            self.assertLess(view[160, 2], .05)
            views.append(view)
        self.assertGreater(views[0][112, 2], views[1][112, 2]+.004)

    def test_hips_open_into_a_cut_while_shoulders_and_head_track_the_pass(self):
        xy, f, ball, hands = inputs()
        xy[:, 1] = 3.*np.arange(len(xy))/HZ
        ball[:, :2] = xy+[5., 0.]
        p = solve(1.94, xy, f, ball, hands, off_ball=True).joints
        hip = p[:, J["r_hip"]]-p[:, J["l_hip"]]
        shoulders = p[:, J["r_shoulder"]]-p[:, J["l_shoulder"]]
        nose = p[:, J["nose"]]-p[:, J["head"]]
        def heading(v):
            return np.arctan2(v[:, 0], -v[:, 1])
        self.assertGreater((heading(hip)-heading(shoulders)).mean(), .18)
        self.assertGreater((heading(shoulders)-np.arctan2(nose[:, 1], nose[:, 0])).mean(), .24)
        hand = p[:, J["r_hand"]]-p[:, J["r_shoulder"]]
        self.assertGreater(np.ptp(hand[:, 1]), .48)

    def test_free_frames_do_not_change_either_closeout_arm(self):
        xy, f, ball, hands = inputs()
        t = np.arange(len(ball))
        ball[:, 0] = 1.14 + 4.*np.clip((t-150)/45, 0., 1.)
        ball[:, 2] += 1.38*np.clip((t-36)/48, 0., 1.)
        for sign in (-1., 1.):
            ball[:, 1] = sign*.52
            args = (1.94, xy, f, ball, hands)
            close = solve(*args, defender=True).joints
            free = solve(*args, defender=True, off_ball=True).joints
            palms = [J["l_hand"], J["r_hand"]]
            np.testing.assert_allclose(free[20:119, palms], close[20:119, palms], atol=1.e-8)
            self.assertGreater(norm(free[-1, palms]-close[-1, palms]).max(), .08)

    def test_nearby_cutter_draws_one_forearm_up_from_the_hold(self):
        xy, f, ball, hands = inputs()
        ball[:] = [6., 0., 1.4]
        t = np.arange(len(xy))
        for sign, marked, other in ((1., "l_", "r_"), (-1., "r_", "l_")):
            # The cutter runs past a stationary wing. A second, distant
            # opponent should not change which arm protects the space.
            opponents = np.zeros((len(t), 2, 2))
            opponents[:, 0, 0] = (t-100)*3.6/HZ
            opponents[:, 0, 1] = sign*1.1
            opponents[:, 1] = [0., -5.*sign]
            route = (1.94, xy, f, ball, hands)
            body = solve(*route, off_ball=True, opponents=opponents)
            p = body.joints
            self.assertTrue(body.feet.all())
            def arm(prefix):
                return p[:, J[prefix+"hand"]]-p[:, J[prefix+"shoulder"]]
            self.assertGreater(arm(marked)[120, 2]-arm(other)[120, 2], .25)
            self.assertLess(arm(marked)[-1, 2], arm(marked)[120, 2]-.25)
            # The feet can be staggered either way. Compare the turn
            # relative to the same hold without the cutter.
            clear = solve(*route, off_ball=True).joints
            lead = J[marked+"shoulder"]
            trail = J[other+"shoulder"]
            self.assertGreater(p[120, lead, 0]-p[120, trail, 0],
                               clear[120, lead, 0]-clear[120, trail, 0]+.035)
            self.assertLess(norm(np.diff(arm(marked), axis=0)).max()*HZ, 5.)
            chain = p[:, [J[marked+j] for j in ("shoulder", "elbow", "wrist", "hand")]]
            axes = np.diff(chain, axis=1)
            np.testing.assert_allclose(np.ptp(norm(axes), axis=0), 0., atol=1.e-8)
            axes /= norm(axes)[:, :, None]
            flex = np.degrees(np.arccos((axes[:, :-1]*axes[:, 1:]).sum(2)))
            self.assertGreater(flex[120, 0]-flex[0, 0], 35.)
            self.assertGreater(flex[120, 1]-flex[0, 1], 8.)
            reversed_order = solve(*route, off_ball=True, opponents=opponents[:, ::-1])
            np.testing.assert_array_equal(reversed_order.joints, p)

    def test_opponents_behind_the_back_do_not_trigger_a_front_guard(self):
        xy, f, ball, hands = inputs()
        ball[:] = [5., 2., 5.6]
        ball[:, 2] -= 3.2*np.clip((np.arange(len(xy))-87)/90, 0., 1.)
        behind = np.tile([[-.55, 0.], [-1.2, 0.], [-1.6, 1.], [-1.6, -1.]], (len(xy), 1, 1))
        args = (1.94, xy, f, ball, hands)
        clear = solve(*args, off_ball=True)
        trailing = solve(*args, off_ball=True, opponents=behind)
        np.testing.assert_array_equal(trailing.joints, clear.joints)

    def test_only_the_open_wing_reaches_for_an_outlet_as_the_shot_drops(self):
        xy, f, ball, hands = inputs()
        ball[:] = [5., 2., 5.6]
        ball[:, 2] -= 3.2*np.clip((np.arange(len(xy))-87)/90, 0., 1.)
        def lift(opponents):
            p = solve(1.94, xy, f, ball, hands, off_ball=True, opponents=opponents).joints
            height = p[:, J["l_hand"], 2]-p[:, J["l_shoulder"], 2]
            return height[160]-height[60]
        self.assertGreater(lift(None), .25)
        self.assertLess(abs(lift(np.tile([[[0., 2.28]]], (len(xy), 1, 1)))), .05)

    def test_marker_cannot_steer_a_catch_or_its_approach(self):
        xy, f, ball, hands = inputs()
        ball[:] = [.48, 0., 1.48]
        hands[105:170] = True
        opponents = np.tile([[[.65, -1.1]]], (len(xy), 1, 1))
        route = (1.94, xy, f, ball, hands)
        p = solve(*route, off_ball=True, opponents=opponents).joints
        clear = solve(*route, off_ball=True).joints
        self.assertGreater(norm(p[0, J["r_hand"]]-clear[0, J["r_hand"]]), .2)
        arms = [J[s+j] for s in ("l_", "r_") for j in ("shoulder", "elbow", "wrist", "hand")]
        np.testing.assert_allclose(p[47:211, arms], clear[47:211, arms], atol=1.e-8)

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
        from sim2rim.engine.rules import simulate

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

    def test_descending_catch_cannot_reach_back_through_a_tip(self):
        xy, f, ball, hands = inputs()
        ball[:] = [.45, 0., 1.4]
        ball[120:161, 2] += .05*np.arange(40, -1, -1)
        for tip, free in ((0, "r_"), (1, "l_")):
            hands[:] = False
            hands[98:102, tip] = True
            before = solve(1.94, xy, f, ball, hands).joints
            hands[160:] = True
            after = solve(1.94, xy, f, ball, hands).joints
            arm = [J[free+j] for j in ("elbow", "wrist", "hand")]
            np.testing.assert_allclose(after[:102, arm], before[:102, arm], atol=1.e-8)
            offset = after[85:110, arm]-after[85:110, J[free+"shoulder"], None]
            self.assertLess(norm(np.diff(offset, axis=0)).max()*HZ, 3.)

    def test_trailing_arm_folds_before_a_descending_catch(self):
        from sim2rim.bridge import simulate

        r = simulate(start="stepback_three", seed=1, hand="right", fps=HZ, duration=6.)
        frames = r["frames"]
        k = next(i for i, f in enumerate(frames) if f["hand_contact"][9].all())
        self.assertGreater(frames[k-10]["ball_pos"][2]-frames[k]["ball_pos"][2], .4)
        p = np.stack([f["joints"][9] for f in frames[k-55:k+1]])
        shoulder, elbow, wrist = (p[:, J["r_"+joint]] for joint in ("shoulder", "elbow", "wrist"))
        # A trailing wrist should already be near elbow height, while
        # both palms still have time to turn toward the descending ball.
        self.assertGreater((wrist-elbow)[:12, 2].min(), -.03)
        self.assertLess((elbow-shoulder)[:12, 2].max(), -.25)
        self.assertLess(norm(np.diff(wrist-shoulder, axis=0)).max()*HZ, 5.)
        palms = p[-1, [J["l_hand"], J["r_hand"]]]
        np.testing.assert_allclose(norm(palms-frames[k]["ball_pos"]), r["court"].ball_radius, atol=1.e-5)
        # Crop just before the catch comes within half a second of
        # the visible clip. The elbow has already begun to fold.
        end = k-61
        short = simulate(start="stepback_three", seed=1, hand="right", fps=HZ, duration=end/HZ)
        joints = [J["r_"+part] for part in ("elbow", "wrist", "hand")]
        np.testing.assert_array_equal(short["frames"][-1]["joints"][9, joints],
                                      frames[end-1]["joints"][9, joints])

    def test_lateral_rebound_far_arm_clears_the_chest(self):
        from sim2rim.engine.rules import simulate

        # Without the reach around the ribs, both catches bring the far
        # forearm closer to the spine than this limit.
        for seed in (128, 135):
            with self.subTest(seed=seed):
                r = simulate(seed=seed, duration=6., warmup=.6, hand="right", start="halfcourt")
                actor, catch, far = rebound(r, lateral=.25)
                p = r.joints[catch-45:catch+16, actor]
                pelvis = p[:, J["pelvis"]]
                up = p[:, J["neck"]]-pelvis
                up /= norm(up)[:, None]
                shoulder, elbow, wrist = (p[:, J[far+part]] for part in ("shoulder", "elbow", "wrist"))
                for t in (0., .25, .5, .75, 1.):
                    point = elbow + t*(wrist-elbow)
                    self.assertGreater(norm(np.cross(point-pelvis, up)).min(), .09*r.actors[actor]["height"])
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
