import unittest
from pathlib import Path

import numpy as np

from sim2rim.engine.anatomy import Rig, axes
from sim2rim.engine.gait import runs, steps
from sim2rim.engine.body import solve
from sim2rim.engine.timeline import HZ, J


class Footwork(unittest.TestCase):
    def run_path(self, turn, speed=3., jump=None):
        t = np.arange(360)/120
        forward, left = axes(np.column_stack((np.cos(turn*t), np.sin(turn*t))))
        path = np.cumsum(forward, axis=0)*speed/120
        return steps(Rig(1.91), path, forward, left, np.zeros_like(t) if jump is None else jump,
                     .2, 1., False, None, 1)

    def test_pivots_stay_put_through_turns(self):
        gait = self.run_path(.7)
        for i in (0, 1):
            self.assertGreater(len(list(runs(gait.feet[:, i]))), 3)
            self.assertGreater(gait.toe[:, i, 2].max(), .08)
            for a, b in runs(gait.feet[:, i]):
                for shoe in gait.heel, gait.toe:
                    points = shoe[a:b, i]
                    grounded = points[points[:, 2] < 1e-8]
                    if len(grounded):
                        self.assertLess(np.ptp(grounded, axis=0).max(), 1e-10)
                floor = np.minimum(gait.heel[a:b, i, 2], gait.toe[a:b, i, 2])
                np.testing.assert_allclose(floor, 0, atol=1e-12)

    def test_load_and_takeoff(self):
        t = np.arange(360)/120
        jump = np.maximum(0, 4.905*(t-1)*(1.5-t))
        gait = self.run_path(0., jump=jump)
        self.assertFalse(gait.feet[jump > 0].any())
        self.assertTrue(gait.feet[120, 0] and gait.feet[180, 1])
        self.assertGreater(gait.load[107], .95)
        self.assertGreater(gait.load[193], .95)
        self.assertGreater(gait.toe[150, 1, 2], gait.toe[150, 0, 2])

    def test_set_stance(self):
        gait = self.run_path(0, 0)
        self.assertTrue(gait.feet.all())
        np.testing.assert_allclose(np.ptp(gait.toe, axis=0), 0)


    def test_small_adjustments_bound_plant_distance_and_swing_duration(self):
        t = np.arange(26*HZ)/HZ
        forward = np.tile([1., 0.], (len(t), 1))
        hands = np.zeros_like(forward, dtype=bool)
        ball = np.zeros((len(t), 3))
        for speed in (.03, .065, .1, .25, .45, .65, 1.):
            with self.subTest(speed=speed):
                xy = np.column_stack((speed*t, 0*t))
                body = solve(1.94, xy, forward, ball, hands, phase=.68)
                for support in body.feet.T:
                    self.assertTrue(support.any() and not support.all())
                    for a, b in runs(support):
                        self.assertLess(xy[b-1, 0] - xy[a, 0], .7)
                    for a, b in runs(~support):
                        self.assertLessEqual(b-a, HZ//2)
                self.assertLess(body.stretch.max(), 1e-9)

    def test_pivoting_replants_without_splitting_the_stance(self):
        for angle in (90, 180, -180):
            gait = self.run_path(np.deg2rad(angle), 0.)
            t = np.arange(360)/HZ
            angle_rad = np.deg2rad(angle)*t
            self.assertTrue(gait.feet.any(axis=1).all())
            for i in (0, 1):
                shoe = gait.toe[:, i]-gait.heel[:, i]
                yaw = np.unwrap(np.arctan2(shoe[:, 1], shoe[:, 0]))
                self.assertFalse(gait.feet[:, i].all())
                self.assertLess(abs(yaw-angle_rad)[gait.feet[:, i]].max(), np.deg2rad(36))
                for a, b in runs(gait.feet[:, i]):
                    self.assertLess(np.ptp(yaw[a:b]), 1e-9)

    def test_half_turn_during_swing_distributes_yaw_across_ticks(self):
        t = np.arange(72)
        angle = np.pi*np.clip((t-20)/31, 0, 1)
        forward, left = axes(np.column_stack((np.cos(angle), np.sin(angle))))
        support = np.ones((len(t), 2), bool)
        support[21:51, 0] = False
        gait = steps(Rig(1.94), np.zeros_like(forward), forward, left, 0.*t,
                     0., 1., False, support, 1)
        shoe = gait.toe[:, 0]-gait.heel[:, 0]
        yaw = np.unwrap(np.arctan2(shoe[:, 1], shoe[:, 0]))
        self.assertAlmostEqual(yaw[-1]-yaw[0], np.pi)
        self.assertLess(abs(np.diff(yaw)).max(), .16)

    def test_partial_swing_at_clip_edge_does_not_snap_to_the_plant_yaw(self):
        t = np.arange(72)
        angle = np.linspace(0., np.pi/2, len(t))
        forward, left = axes(np.column_stack((np.cos(angle), np.sin(angle))))
        support = np.ones((len(t), 2), bool)
        support[[0, -1], 0] = False
        gait = steps(Rig(1.94), np.zeros_like(forward), forward, left, 0.*t,
                     0., 1., False, support, 1)
        shoe = gait.toe[:, 0]-gait.heel[:, 0]
        yaw = np.unwrap(np.arctan2(shoe[:, 1], shoe[:, 0]))
        self.assertLess(abs(np.diff(yaw)).max(), .1)

    def test_shuffle_speed_changes_allow_time_for_each_swing(self):
        t = np.arange(2*HZ)/HZ
        speed = .1 + np.abs(np.sin(t*4))*.55
        root = np.column_stack((np.cumsum(speed)/HZ, t*0, t*0))
        forward, left = axes(np.tile([1., 0.], (len(t), 1)))
        gait = steps(Rig(1.94), root, forward, left, t*0, .1, 1., False, None, 1)
        self.assertTrue(gait.feet.any(axis=1).all())
        for foot in gait.feet.T:
            for a, b in runs(~foot):
                if a and b < len(t):
                    self.assertGreaterEqual(b-a, HZ//10)

    def test_lateral_slides_keep_the_trailing_leg_on_its_side(self):
        t = np.arange(3*HZ)/HZ
        f = np.tile([1., 0.], (len(t), 1))
        for speed in (-2.5, -2., -1., 1., 1.5, 2., 2.5):
            body = solve(1.94, np.column_stack((0*t, t*speed)), f,
                         np.zeros((len(t), 3)), np.zeros_like(f, bool), defender=True)
            separation = body.joints[:, J["l_ankle"], 1]-body.joints[:, J["r_ankle"], 1]
            self.assertGreater(separation.min(), .12)
            self.assertLess(body.stretch.max(), 1e-10)

    def test_weak_side_slide_stays_grounded_then_opens_into_a_run(self):
        t = np.arange(4*HZ)/HZ
        forward = np.tile([1., 0.], (len(t), 1))
        ball = np.tile([6., 0., 1.4], (len(t), 1))
        speed = 1.15+2.85*np.clip((t-1.5)/.6, 0., 1.)
        for sign in (-1., 1.):
            path = np.column_stack((0*t, sign*np.cumsum(speed)/HZ))
            motion = solve(1.94, path, forward, ball, np.zeros_like(path, bool),
                           defender=.3, off_ball=True)
            p = motion.joints
            slide = slice(30, 150)
            run = slice(300, 420)
            self.assertTrue(motion.feet[slide].any(axis=1).all())
            gap = p[slide, J["l_ankle"], 1]-p[slide, J["r_ankle"], 1]
            self.assertGreater(gap.min(), .15)
            self.assertLess(gap.max(), .45*1.94)
            self.assertLess(p[slide, J["pelvis"], 2].max(), Rig(1.94).hip-.10)
            self.assertLess(p[slide, J["l_heel"], 2].max(), .08)
            hips = p[:, J["r_hip"]]-p[:, J["l_hip"]]
            self.assertLess(abs(hips[slide, 0]).max(), .01)
            self.assertGreater((sign*hips[run, 0]).min(), .17)
            self.assertLess(np.linalg.norm(np.diff(hips, axis=0), axis=1).max()*HZ, 1.3)
            self.assertLess(motion.stretch.max(), 1.e-9)

    def test_partial_strides_at_cut_edges_keep_the_running_heading(self):
        t = np.arange(HZ)/HZ
        forward = np.tile([1., 0.], (len(t), 1))
        path = np.column_stack((0*t, 3.*t))
        ball = np.tile([6., 0., 1.4], (len(t), 1))
        p = solve(1.94, path, forward, ball, np.zeros_like(path, bool), off_ball=True).joints
        hips = p[:, J["r_hip"]]-p[:, J["l_hip"]]
        self.assertGreater(hips[:, 0].min(), .17)
        np.testing.assert_allclose(np.ptp(hips, axis=0), 0., atol=1.e-8)

    def test_opening_hips_does_not_rephase_a_later_ball_contact(self):
        t = np.arange(4*HZ)/HZ
        forward = np.tile([1., 0.], (len(t), 1))
        path = np.column_stack((0*t, 3.*t))
        ball = np.column_stack((path+[.5, 0.], 1.3+0*t))
        hands = np.zeros_like(forward, bool)
        hands[330:370] = True
        route = (1.94, path, forward, ball, hands)
        planned = solve(*route)
        realized = solve(*route, off_ball=True)
        self.assertGreater(abs(planned.joints[120]-realized.joints[120]).max(), .2)
        np.testing.assert_array_equal(realized.feet[330:370], planned.feet[330:370])
        # The leg solve can absorb tiny differences in adjacent foot
        # placements vertically. The hip heading and both grips are fixed.
        def axis(m):
            return m.joints[330:370, J["l_hip"]]-m.joints[330:370, J["r_hip"]]
        np.testing.assert_allclose(axis(realized), axis(planned), atol=1.e-8)
        contacts = [J["l_hand"], J["r_hand"]]
        np.testing.assert_allclose(realized.joints[330:370, contacts],
                                   planned.joints[330:370, contacts], atol=1.e-8)

    def test_no_extra_hop_on_set_jumps(self):
        t = np.arange(360)/HZ
        jump = np.maximum(0., 4.905*(t-1)*(1.5-t))
        for speed in (0., .4, 1.4):
            gait = self.run_path(0., speed=speed, jump=jump)
            self.assertTrue(gait.feet[jump == 0].any(axis=1).all())
            if not speed:
                self.assertTrue(gait.feet[jump == 0].all())

    def test_adjusted_plant_respects_an_intentional_cross_step_and_ball_lane(self):
        from sim2rim.engine.gait import _separate
        n = 25
        support = np.ones((n, 2), bool)
        left = np.tile([0., 1., 0.], (n, 1))
        for stagger, low_ball in ((0., False), (.55, False), (0., True)):
            with self.subTest(stagger=stagger, low_ball=low_ball):
                heel = np.zeros((n, 2, 3))
                heel[:, 0, :2] = [stagger, -.015]
                toe = heel + [.30, 0., 0.]
                ankle = heel + [.08, 0., .08]
                ball = np.tile([.15, .28, 1.], (n, 1))
                if low_ball:
                    ball[n//2, 2] = .12
                _separate((ankle, heel, toe), support, left, 1.94, ball)
                # A staggered passing step has ample space in front of
                # the other shoe. A low bounce also reserves its own lane.
                if stagger or low_ball:
                    np.testing.assert_allclose(heel[:, 0, 1], -.015)
                else:
                    self.assertGreater((heel[:, 0, 1]-heel[:, 1, 1]).min(), .12)
                np.testing.assert_allclose(np.diff(heel, axis=0), 0.)
                np.testing.assert_allclose(toe[..., 0]-heel[..., 0], .30)

    def test_curved_shuffle_clears_the_trailing_foot_while_planted(self):
        t = np.arange(3*HZ)/HZ
        f, left = axes(np.column_stack((np.cos(1.8*t), np.sin(1.8*t))))
        root = np.cumsum(3.4*left, axis=0)/HZ
        gait = steps(Rig(1.94), root, f, left, 0.*t, .2, 1., True, None, 1)
        gap = ((gait.ankle[:, 0]-gait.ankle[:, 1])*left).sum(-1)
        self.assertGreater(gap.min(), .08)
        for i in (0, 1):
            for a, b in runs(gait.feet[:, i]):
                toe = gait.toe[a:b, i]
                heel = gait.heel[a:b, i]
                pinned = np.minimum(np.linalg.norm(np.diff(toe, axis=0), axis=1),
                                    np.linalg.norm(np.diff(heel, axis=0), axis=1))
                np.testing.assert_allclose(pinned, 0., atol=1.e-10)

    def test_interrupted_backpedal_has_time_to_change_pivots(self):
        t = np.arange(76)/HZ
        forward, left = axes(np.tile([1., 0.], (len(t), 1)))
        ground = np.zeros((len(t), 2), bool)
        root = -2.1*t[:, None]*forward
        for duration in (2, 3, 4, 12, 18):
            ground[:] = False
            b = 24+duration
            ground[24:b, 0] = True
            gait = steps(Rig(1.94), root, forward, left, 0.*t, .2, 1., False, ground, 1)
            toe, heel = gait.toe[24:b, 0], gait.heel[24:b, 0]
            pinned = np.minimum(np.linalg.norm(np.diff(toe, axis=0), axis=-1),
                                np.linalg.norm(np.diff(heel, axis=0), axis=-1))
            np.testing.assert_allclose(pinned, 0., atol=1e-10)
            if duration <= 4:
                self.assertLess(heel[:, 2].max(), .02)
            elif duration >= 18:
                self.assertGreater(heel[0, 2], .1)
                self.assertGreater(toe[-1, 2], .02)

    def test_abrupt_pivot_uses_whole_turn_to_place_stationary_shoe(self):
        angle = np.deg2rad(84.)*np.clip((np.arange(48)-30)/17, 0, 1)
        forward, left = axes(np.column_stack((np.cos(angle), np.sin(angle))))
        support = np.ones((len(angle), 2), bool)
        gait = steps(Rig(1.94), np.zeros_like(forward), forward, left,
                     0.*angle, .2, 1., False, support, 1)
        shoe = gait.toe-gait.heel
        yaw = np.arctan2(shoe[..., 1], shoe[..., 0])
        np.testing.assert_allclose(np.diff(yaw, axis=0), 0., atol=1e-10)
        self.assertLess(np.abs(yaw-angle[:, None]).max(), np.deg2rad(45.))

    def test_cut_flexes_the_free_knee_before_extension(self):
        from sim2rim.engine.anatomy import UP, limb
        from sim2rim.engine.body import _swing_reach
        t = np.arange(61)
        hip = np.tile(UP, (len(t), 1))
        ankle = hip - (.86 + .20*np.sin(np.pi*t/60))[:, None]*UP
        planted = (t < 4) | (t > 56)
        ankle[1] = -.10*UP
        free = _swing_reach(hip, ankle, planted, 1.)
        np.testing.assert_array_equal(free[planted], ankle[planted])
        np.testing.assert_array_equal(free[[4, 56]], ankle[[4, 56]])
        knee, _, error = limb(hip, free, np.tile([1., 0., 0.], (len(t), 1)),
                              .5, .5, (6, 146))
        self.assertLess(error[~planted].max(), 1.e-9)
        self.assertGreater(knee[30, 0], .1)
        locked, _, _ = limb(hip, ankle, np.tile([1., 0., 0.], (len(t), 1)),
                             .5, .5, (6, 146))

        def peak_change(k):
            v = HZ*np.diff(k[4:57], axis=0)
            return np.linalg.norm(np.diff(v, axis=0), axis=-1).max()

        self.assertLess(peak_change(knee), .25*peak_change(locked))

    def test_brief_support_between_jumps_cannot_snap_the_toe_pivot(self):
        t = np.arange(32)
        forward, left = axes(np.tile([1., 0.], (len(t), 1)))
        for before, after in ((False, True), (True, False), (True, True)):
            for count in (2, 3, 4, 5, 9):
                support = (t >= 12) & (t < 12+count)
                jump = .1*((before & (t < 12)) | (after & (t >= 12+count)))
                ground = np.column_stack((support, support))
                gait = steps(Rig(1.94), np.zeros_like(forward), forward, left,
                             jump, .2, 1., False, ground, 1)
                axis = gait.toe[support, 0]-gait.heel[support, 0]
                pitch = np.arctan2(-axis[:, 2], np.linalg.norm(axis[:, :2], axis=1))
                self.assertLess(np.abs(np.diff(pitch)).max(), .13)
                if count == 9:
                    self.assertAlmostEqual(pitch.max(), .3)

    def test_free_foot_can_open_while_opposite_shoe_reserves_bounce_lane(self):
        from sim2rim.engine.gait import _separate
        n = 60
        left = np.tile([0., 1., 0.], (n, 1))
        support = np.ones((n, 2), bool)
        for i, sign in enumerate((1, -1)):
            with self.subTest(side=i):
                heel = np.zeros((n, 2, 3))
                ankle = heel + [.08, 0., .08]
                toe = heel + [.30, 0., 0.]
                ball = np.tile([.15, sign*.28, 1.], (n, 1))
                ball[40, 2] = .12
                _separate((ankle, heel, toe), support, left, 1.94, ball)
                np.testing.assert_array_equal(heel[:, i], 0.)
                self.assertGreater((-sign*heel[:, 1-i, 1]).min(), .12)
                np.testing.assert_allclose(np.diff(ankle, axis=0), 0.)

    def test_edge_and_mid_swing_reserve_ball_lane_at_visible_plants(self):
        from sim2rim.engine.gait import _separate
        n = 61
        left = np.tile([0., 1., 0.], (n, 1))
        support = np.ones((n, 2), bool)
        support[:10, 0] = support[21:40, 0] = support[51:, 0] = False
        for t in (0, 30, 60):
            with self.subTest(t=t):
                heel = np.zeros((n, 2, 3))
                ankle = heel + [.08, 0., .08]
                toe = heel + [.30, 0., 0.]
                ball = np.tile([.15, .28, 1.], (n, 1))
                ball[t, 2] = .12
                _separate((ankle, heel, toe), support, left, 1.94, ball)
                np.testing.assert_allclose(heel[t, 0], 0.)
                self.assertLess(heel[t, 1, 1], -.12)

    def test_lateral_step_respects_the_reach_of_the_supporting_leg(self):
        from sim2rim.engine.gait import _separate
        t = np.arange(36)/HZ
        root = np.column_stack((0*t, -1.4*t, 0*t))
        n = len(t)
        left = np.tile([0., 1., 0.], (n, 1))
        support = np.ones((n, 2), bool)
        heel = np.zeros((n, 2, 3))
        heel[:, 0, 1] = -.14
        heel[:, 1, 1] = .14
        ankle = heel + [.08, 0., .08]
        toe = heel + [.30, 0., 0.]
        _separate((ankle, heel, toe), support, left, 1.94, None, root)
        for i, sign in enumerate((1, -1)):
            hip = root+sign*.053*1.94*left
            hip[:, 2] = .38*1.94
            self.assertLessEqual(np.linalg.norm(ankle[:, i]-hip, axis=1).max(), .487*1.94+1.e-8)
            np.testing.assert_allclose(np.diff(ankle[:, i], axis=0), 0.)

    def test_support_limited_shoe_transfers_the_shortfall_to_its_partner(self):
        from sim2rim.engine.gait import _separate
        n = 24
        left = np.tile([0., 1., 0.], (n, 1))
        support = np.ones((n, 2), bool)
        root = np.zeros_like(left)
        heel = np.zeros((n, 2, 3))
        heel[:, :, 0] = -.105
        heel[:, 0, 1] = .657
        heel[:, 1, 1] = .58
        ankle = heel + [.08, 0., .08]
        toe = heel + [.30, 0., 0.]
        _separate((ankle, heel, toe), support, left, 1.94, None, root)
        center = .65*heel[0, 0]+.35*toe[0, 0]
        self.assertAlmostEqual(np.linalg.norm(center), .34*1.94)
        self.assertGreater((heel[:, 0, 1]-heel[:, 1, 1]).min(), .13)
        np.testing.assert_allclose(np.diff(ankle, axis=0), 0.)

    def test_dribble_turn_transfers_load_without_dragging_the_plant(self):
        # Reproduce the difficult pivots regardless of changes to shot
        # selection, rebounding routes or the subsequent possession.
        # Cropped solve inputs from 92cf9e0 halfcourt seed 1, actor 7 at
        # 120 Hz. Row 77 is tick 602 or 481 respectively. The gait phase
        # accounts for the prefix trimmed from the original route.
        for outcome, phase in (("make_three", .58447978467), ("miss_jumper", .60715889461)):
            with self.subTest(outcome=outcome):
                path = Path(__file__).with_name("fixtures")/(outcome+".csv")
                route = np.loadtxt(path, delimiter=",")
                h = 1.96003597607
                replay = solve(h, route[:, :2], route[:, 2:4], route[:, 4:7],
                               route[:, 7:9].astype(bool), jump=route[:, 9],
                               defender=route[:, 10], phase=phase, cadence=.96963196604, side=-1)
                self.assertTrue(replay.feet[77:97, 0].all())
                joints = replay.joints[77:97]
                heel, toe = joints[:, J["l_heel"]], joints[:, J["l_toe"]]
                left = joints[:, J["l_hip"]]-joints[:, J["r_hip"]]
                facing = np.arctan2(-left[:, 0], left[:, 1])
                axis = toe-heel
                direction = np.arctan2(axis[:, 1], axis[:, 0])
                twist = np.angle(np.exp(1j*(direction-facing)))
                self.assertLess(abs(twist).max(), np.deg2rad(36.))
                center = .65*heel+.35*toe-joints[:, J["pelvis"]]
                self.assertLessEqual(np.linalg.norm(center[:, :2], axis=1).max(), .34*h+1.e-8)
                hip = joints[:, J["l_hip"]].copy()
                hip[:, 2] = .38*h
                reach = np.linalg.norm(joints[:, J["l_ankle"]]-hip, axis=1)
                self.assertLessEqual(reach.max(), .487*h)
                near = replay.joints[69:97]
                soles = []
                for side in ("l_", "r_"):
                    base = near[:, J[side+"heel"]]
                    step = near[:, J[side+"toe"]]-base
                    soles.append(base[:, None]+np.linspace(.08, .92, 9)[:, None]*step[:, None])
                gap = np.linalg.norm(soles[0][:, :, None]-soles[1][:, None, :], axis=3)
                self.assertGreater(gap.min(), .09)
                # Every turn keeps the load-bearing landmark pinned and
                # lifts the other end of the shoe to clear the court.
                def speed(point):
                    return np.linalg.norm(np.diff(point, axis=0), axis=1)*HZ
                np.testing.assert_allclose(np.minimum(speed(heel), speed(toe)), 0., atol=1.e-8)
                self.assertGreater(toe[:, 2].max(), .01)
                np.testing.assert_allclose(np.linalg.norm(axis, axis=1), .15*h, atol=1.e-6)

    def test_live_recovery_tracks_keep_the_load_bearing_landmark_fixed(self):
        # Game decisions can move either footfall. Check every overlap
        # of consecutive contacts for both shoes in the same live windows.
        from sim2rim.bridge import simulate

        for outcome, first in (("make_three", 602), ("miss_jumper", 481)):
            with self.subTest(outcome=outcome):
                replay = simulate(start="halfcourt", seed=1, duration=6., fps=HZ,
                                  outcomes=[outcome])
                h = replay["people"][7]["height"]
                frames = replay["frames"][first-8:first+20]
                ground = np.stack([f["foot_contact"][7] for f in frames])
                p = np.stack([f["joints"][7] for f in frames]).astype(float)

                def pair(name):
                    return p[:, [J["l_"+name], J["r_"+name]]]

                heel, toe = pair("heel"), pair("toe")
                axis = toe-heel
                center = .65*heel+.35*toe-p[:, None, J["pelvis"]]
                pressure = np.linalg.norm(center[:, :, :2], axis=-1)
                self.assertLessEqual(pressure[ground].max(), .34*h+1.e-8)
                hip = pair("hip")
                hip[:, :, 2] = .38*h
                reach = np.linalg.norm(pair("ankle")-hip, axis=-1)
                self.assertLessEqual(reach[ground].max(), .487*h)
                soles = heel[:, :, None]+np.linspace(.08, .92, 9)[:, None]*axis[:, :, None]
                gap = np.linalg.norm(soles[:, 0, :, None]-soles[:, 1, None], axis=-1)
                self.assertGreater(gap.min(), .09)
                overlap = ground[:-1] & ground[1:]
                self.assertTrue(overlap.any())

                def speed(point):
                    return np.linalg.norm(np.diff(point, axis=0), axis=-1)*HZ

                drift = np.minimum(speed(heel), speed(toe))
                np.testing.assert_allclose(drift[overlap], 0., atol=1.e-8)
                np.testing.assert_allclose(np.linalg.norm(axis, axis=-1), .15*h, atol=1.e-6)

    def test_turning_on_either_heel_preserves_the_rigid_shoe(self):
        from sim2rim.engine.gait import _open_landing
        rig = Rig(1.94)
        t = np.arange(38)
        ground = (t >= 8) & (t <= 29)
        previous = np.maximum.accumulate(np.where(ground, t, 0))
        following = np.minimum.accumulate(np.where(ground, t, 37)[::-1])[::-1]
        weight = (t-previous)/np.maximum(1, following-previous)
        heading = np.tile([1., 0., 0.], (len(t), 1))
        root = np.zeros_like(heading)
        gap = np.where(t == 8, .17, 0.)
        # Enter on the toe, transfer to the heel, then roll onto the
        # forefoot. Both shoes take the same step on reflected paths.
        pitch = .17*np.clip((13-t)/5, 0., 1.)+.15*np.clip((t-25)/4, 0., 1.)
        original = rig.foot(root, heading, pitch)
        mirrored = []
        for sign in (1, -1):
            facing = sign*np.linspace(.68, -.62, len(t))
            _, left = axes(np.column_stack((np.cos(facing), np.sin(facing))))
            shoe = tuple(p.copy() for p in original)
            _open_landing(shoe, ground, previous, following, weight, sign,
                          gap, 0.*gap, left, rig.height, root, ~ground)
            mirrored.append(shoe)
            for i, j in ((0, 1), (0, 2), (1, 2)):
                measured = np.linalg.norm(shoe[i]-shoe[j], axis=1)
                reference = np.linalg.norm(original[i]-original[j], axis=1)
                np.testing.assert_allclose(measured, reference, atol=1.e-12)
            self.assertGreater(shoe[2][18, 2], .005)
            heel_step, toe_step = [np.linalg.norm(np.diff(p[ground], axis=0), axis=1)
                                  for p in shoe[1:]]
            np.testing.assert_allclose(np.minimum(heel_step, toe_step), 0., atol=1.e-12)
        np.testing.assert_allclose(mirrored[0], np.asarray(mirrored[1])*[1., -1., 1.], atol=1.e-12)

    def test_double_support_holds_the_opening_until_the_other_shoe_lifts(self):
        from sim2rim.engine.gait import _open_landing
        rig = Rig(1.94)
        t = np.arange(38)
        heading = np.tile([1., 0., 0.], (len(t), 1))
        left = np.tile([-np.sin(.52), np.cos(.52), 0.], (len(t), 1))
        for stop, departure, offset in ((30, 19, 0.), (12, 8, 0.), (30, 8, .645)):
            with self.subTest(stop=stop, departure=departure, offset=offset):
                ground = (t >= 8) & (t < stop)
                previous = np.maximum.accumulate(np.where(ground, t, 0))
                following = np.minimum.accumulate(np.where(ground, t, 37)[::-1])[::-1]
                weight = (t-previous)/np.maximum(1, following-previous)
                root = np.zeros_like(heading)
                shoe = rig.foot(root+[0., offset, 0.], heading, 0.*t)
                _open_landing(shoe, ground, previous, following, weight, 1.,
                              np.where(t == 8, .17, 0.), 0.*t, left, rig.height, root,
                              t < departure)
                ankle, heel, toe = shoe
                axis = toe-heel
                yaw = np.arctan2(axis[:, 1], axis[:, 0])
                center = .65*heel+.35*toe
                self.assertLessEqual(np.linalg.norm(center[:, :2], axis=1).max(), .34*rig.height+1.e-9)
                if offset:
                    self.assertGreater(yaw[8], .01)
                    self.assertLess(yaw[8], .2)
                else:
                    np.testing.assert_allclose(yaw[8:departure+1], .72, atol=1.e-8)
                    if stop == 12:
                        self.assertGreater(yaw[stop-1], .4)
                    else:
                        self.assertAlmostEqual(yaw[stop-1], 0.)
