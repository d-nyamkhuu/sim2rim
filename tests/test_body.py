import unittest

import numpy as np

from sim2rim.engine.anatomy import Rig, norm
from sim2rim.engine.body import solve
from sim2rim.engine.timeline import HZ, J, JOINTS


def inputs(n=240, speed=2.6):
    t = np.arange(n)/HZ
    facing = np.column_stack((np.cos(t*.7), np.sin(t*.7)))
    xy = speed*facing.cumsum(axis=0)/HZ
    ball = np.column_stack((xy+.49*facing, 1.35 + .09*t))
    hands = np.zeros((n, 2), bool)
    hands[60:138] = True
    return xy, facing, ball, hands


class Body(unittest.TestCase):
    def test_rigid_limb_lengths_and_reach(self):
        for h in (1.72, 1.94, 2.14):
            xy, facing, ball, hands = inputs()
            result = solve(h, xy, facing, ball, hands)
            p = result.joints
            self.assertEqual(p.shape, (len(xy), len(JOINTS), 3))
            self.assertTrue(np.isfinite(p).all())
            np.testing.assert_array_equal(p[:, J["pelvis"], :2], xy)
            self.assertLess(result.reach.max(), 1e-12)
            for side in ("l_", "r_"):
                for parts, lengths in [(("hip", "knee", "ankle"), Rig(h).leg),
                                       (("shoulder", "elbow", "wrist", "hand"), Rig(h).arm)]:
                    joints = p[:, [J[side+name] for name in parts]]
                    np.testing.assert_allclose(norm(np.diff(joints, axis=1)),
                                               np.tile(lengths, (len(p), 1)), atol=1e-12)
                hand = p[:, J[side+"hand"]]
                distance = norm(hand-ball)
                np.testing.assert_allclose(distance[hands[:, 0]], .12, atol=1e-12)
                # The free arm reaches before the catch, then follows through.
                self.assertLess(distance[57], .2)
                self.assertLess(distance[140], .2)
            self.assertGreater(p[:, :, 2].min(), -1.e-10)
            self.assertLess(result.stretch.max(), 1e-10)

    def test_jump_and_defense_transition(self):
        xy, facing, ball, hands = inputs(speed=1.1)
        hands[:] = False
        t = np.arange(len(xy))/HZ
        jump = np.maximum(0, 4.905*(t-.75)*(1.25-t))
        result = solve(1.94, xy, facing, ball, hands, jump=jump, side=-1,
                       defender=np.clip(t*2, 0, 1))
        p = result.joints
        z = p[:, J["pelvis"], 2]
        airborne = jump > 0
        self.assertFalse(result.feet[airborne].any())
        np.testing.assert_allclose(z[airborne], jump[airborne]+Rig(1.94).hip)
        self.assertLess(z[77], z[90]-.1)
        self.assertLess(z[163], z[150]-.1)
        self.assertGreater(p[120, J["l_hand"], 2], p[120, J["head"], 2])
        self.assertLess(abs(np.diff(z)).max()*HZ, 5.)

    def test_reports_impossible_grip_and_preserves_input(self):
        values = inputs(80, 0.)
        targets = np.full((80, 2, 3), 6.)
        feet = np.ones((80, 2), bool)
        original = [x.copy() for x in (*values, targets, feet)]
        result = solve(1.92, *values, targets=targets, feet=feet)
        self.assertGreater(result.reach[values[-1]].min(), 1.)
        self.assertEqual(result.reach[~values[-1]].max(), 0.)
        np.testing.assert_array_equal(result.feet, feet)
        for actual, expected in zip((*values, targets, feet), original):
            np.testing.assert_array_equal(actual, expected)

    def test_short_and_malformed_tracks(self):
        self.assertTrue(np.isfinite(solve(1.86, *inputs(1)).joints).all())
        with self.assertRaises(ValueError):
            solve(1.86, *inputs(1), jump=np.array([np.nan]))
        with self.assertRaises(ValueError):
            solve(1.86, *inputs(1), defender=1.4)

    def test_contralateral_coordination(self):
        for speed in (1.4, 3., 4.8):
            t = np.arange(5*HZ)/HZ
            xy = np.column_stack((speed*t, 0*t))
            f = np.tile([1., 0.], (len(t), 1))
            body = solve(1.94, xy, f, np.zeros((len(t), 3)), np.zeros_like(xy, bool))
            for side in ("l_", "r_"):
                def relative(joint):
                    return (body.joints[:, J[side+joint], 0] - xy[:, 0])[HZ:-HZ]

                for name in ("shoulder", "wrist"):
                    with self.subTest(side=side, speed=speed, name=name):
                        corr = np.corrcoef(relative(name), relative("ankle"))[0, 1]
                        self.assertLess(corr, -.85)

    def test_short_regrips_blend_between_neighbors(self):
        # Move the palm 30 cm while the ball and shoulder are stationary.
        # A one-tick dropout can only divide the jump into two 15 cm steps.
        xy, f, ball, hands = inputs(120, 0.)
        f[:] = [1., 0.]
        ball[:] = [.5, 0., 1.4]
        hands[:] = False
        targets = np.empty((len(f), 2, 3))
        for gap in range(1, 76):
            end = 21+gap
            hands[:, 0] = True
            hands[21:end, 0] = False
            targets[:] = [.45, .2, 1.25]
            targets[end:, :, 2] += .3
            body = solve(1.94, xy, f, ball, hands, targets=targets)
            palm = body.joints[:, J["l_hand"]]
            np.testing.assert_allclose(palm[hands[:, 0]], targets[hands[:, 0], 0])
            speed = norm(np.diff(palm, axis=0))*HZ
            self.assertLessEqual(speed.max(), max(4., 1.5*.30*HZ/(gap+1))+1.e-8)
            if gap <= 30:
                self.assertLessEqual(norm(palm[21]-palm[20]), .3/(gap+1)+1.e-8)
        # The second approach must never reach through a short intervening
        # grip and change an earlier gap.
        hands[:,:] = False
        hands[[5, 14, 24], 0] = True
        targets[:] = [.45, .2, 1.25]
        targets[24, 0, 2] += .3
        palm = solve(1.94, xy, f, ball, hands, targets=targets).joints[:, J["l_hand"]]
        np.testing.assert_allclose(palm[5:15, 2], 1.25)

    def test_undefined_headings_are_rejected(self):
        xy, f, ball, hands = inputs(20)
        f[:] = [-1., 0.]
        for magnitude in (0., 1.e-11):
            f[12] = [magnitude, 0.]
            with self.assertRaisesRegex(ValueError, "facing"):
                solve(1.94, xy, f, ball, hands)
        with self.assertRaisesRegex(ValueError, "facing"):
            solve(1.94, xy, 0*f, ball, hands)

    def test_cadence_and_phase_must_be_finite_scalars(self):
        for name in ("phase", "cadence"):
            for value in (np.nan, np.inf, -np.inf, [1.], True):
                with self.subTest(name=name, value=value):
                    with self.assertRaisesRegex(ValueError, name):
                        solve(1.94, *inputs(12), **{name: value})

    def test_jump_velocity_matches_the_airborne_arc_at_contact(self):
        xy, f, ball, hands = inputs(240, 0.)
        f[:] = [1., 0.]
        hands[:] = False
        t = np.arange(len(xy))/HZ
        jump = np.maximum(0., 4.905*(t-.75)*(1.25-t))
        for defender in (False, True):
            motion = solve(1.94, xy, f, ball, hands, jump=jump, defender=defender)
            vz = np.diff(motion.joints[:, J["pelvis"], 2])*HZ
            self.assertLess(abs(np.diff(vz)[[89, 149]]).max(), .4)
            self.assertLess(motion.stretch.max(), 1.e-9)

    def test_focus_can_cross_behind_then_switch_to_the_rim(self):
        xy, f, ball, hands = inputs(240, 0.)
        hands[:] = False
        f[:] = [1., 0.]
        focus = np.tile([-3., 0., 1.7], (len(f), 1))
        focus[:100, 1] = np.linspace(.1, -.1, 100)
        focus[100:165] = [.32, 0., 1.42]
        focus[165:] = [6., 0., 3.05]
        p = solve(1.94, xy, f, ball, hands, focus=focus).joints
        gaze = p[:, J["nose"]] - p[:, J["head"]]
        yaw = np.arctan2(gaze[:, 1], gaze[:, 0])
        pitch = np.arctan2(gaze[:, 2], norm(gaze[:, :2]))
        for angle in yaw, pitch:
            self.assertLess(np.rad2deg(abs(np.diff(angle))).max()*HZ, 450.)
        self.assertLess(pitch[135], -.3)
        self.assertGreater(pitch[-1], .14)

    def test_idle_moves_without_changing_its_position_or_foot_labels(self):
        xy, f, ball, hands = inputs(480, 0.)
        f[:] = [1., 0.]
        hands[:] = False
        ball[:] = [3., 0., 1.6]
        for defense in (False, True):
            m = solve(1.94, xy, f, ball, hands, defender=defense)
            p = m.joints
            np.testing.assert_array_equal(p[:, J["pelvis"], :2], xy)
            self.assertTrue(m.feet.all())
            np.testing.assert_allclose(np.ptp(p[:, J["l_heel"]], axis=0), 0., atol=1.e-9)
            thigh = p[:, J["l_knee"]] - p[:, J["l_hip"]]
            shin = p[:, J["l_ankle"]] - p[:, J["l_knee"]]
            angle = np.degrees(np.arccos((thigh*shin).sum(1)/norm(thigh)/norm(shin)))
            low, high = (66, 81) if defense else (13, 25)
            self.assertGreater(angle.min(), low)
            self.assertLess(angle.max(), high)
            stance = norm(p[:, J["l_ankle"]] - p[:, J["r_ankle"]]).mean()
            self.assertGreater(stance, .60 if defense else .29)
            self.assertLess(stance, .71 if defense else .37)
            displacement = norm(p[:, J["head"]] - p[0, J["head"]])
            self.assertGreater(displacement.max(), .012)
            self.assertLess(displacement.max(), .08)

    def test_wrist_load_and_follow_through_keep_contacts_and_elbow_limits(self):
        xy, f, ball, hands = inputs(180, 0.)
        f[:] = [1., 0.]
        hands[:] = False
        hands[40:101, 1] = True
        ball[:] = [.37, -.19, 1.93]
        ball[101:] += np.arange(1, 80)[:, None]*[.04, 0., .05]
        goal = np.repeat(ball[:, None], 2, axis=1) - [0., 0., .12]
        p = solve(1.94, xy, f, ball, hands, targets=goal).joints
        shoulder, elbow, wrist, palm = (p[:, J["r_"+name]] for name in
                                        ("shoulder", "elbow", "wrist", "hand"))
        np.testing.assert_allclose(palm[40:101], goal[40:101, 1])
        segments = [elbow-shoulder, wrist-elbow, palm-wrist]
        for segment, length in zip(segments, Rig(1.94).arm):
            np.testing.assert_allclose(norm(segment), length)
        def angle(a, b):
            return np.degrees(np.arccos(np.clip((a*b).sum(1)/(norm(a)*norm(b)), -1, 1)))
        flex = angle(*segments[:2])
        self.assertGreaterEqual(flex.min(), 7.-1.e-8)
        self.assertLessEqual(flex.max(), 146.+1.e-8)
        bend = angle(*segments[1:])
        self.assertGreater(bend[80], 14.)
        self.assertGreater(bend[115], 25.)
        self.assertLess(bend.max(), 55.)
        self.assertLess(abs(np.diff(bend)).max(), 9.)

    def test_compact_gathers_fold_the_wrist_instead_of_pushing_the_palm_through_the_ball(self):
        from sim2rim.engine.rules import simulate
        for move in ("pump_fake_drive", "stepback_three", "spin_move"):
            with self.subTest(move=move):
                r = simulate(start=move, hand="right", seed=1, duration=3., warmup=.6)
                touch = r.hands[:, 0, 1]
                shoulder, elbow, wrist, palm = (r.joints[touch, 0, J["r_"+name]]
                                                 for name in ("shoulder", "elbow", "wrist", "hand"))
                self.assertLess(norm(palm-shoulder).min(), .22)
                np.testing.assert_allclose(norm(palm-r.ball[touch]), r.meta["ball_radius"], atol=1e-6)
                for a, b, limit in ((elbow-shoulder, wrist-elbow, 146.), (wrist-elbow, palm-wrist, 55.)):
                    cosine = (a*b).sum(1)/(norm(a)*norm(b))
                    self.assertGreater(cosine.min(), np.cos(np.radians(limit)) - 1e-5)

    def test_guard_withdraws_from_fast_pass_without_snapping_or_losing_real_touches(self):
        from sim2rim.engine.rules import simulate
        r = simulate(start="onehand_dunk", seed=1, duration=6., warmup=.6)
        guard = r.joints[591:607, 8]
        for joint in ("l_hand", "l_elbow"):
            arm = guard[:, J[joint]]-guard[:, J["l_shoulder"]]
            self.assertLess(norm(np.diff(arm, axis=0)).max()*HZ, 6.)
        for outcome, event in (("block", "block"), ("deflection", "tip")):
            with self.subTest(outcome=outcome):
                r = simulate(seed=1, duration=3., outcomes=[outcome], warmup=.6)
                touch = next(e for e in r.events if e["type"] == event)
                t, actor = touch["tick"], touch["actor"]
                active = r.hands[t, actor]
                self.assertTrue(active.any())
                palms = r.joints[t, actor, [J["l_hand"], J["r_hand"]]]
                np.testing.assert_allclose(norm(palms[active]-r.ball[t]), r.meta["ball_radius"], atol=1e-6)
                near = r.joints[t-5:t+6, actor, [J["l_hand"], J["r_hand"]]][:, active]
                self.assertGreater(norm(near-r.ball[t-5:t+6, None]).min(), r.meta["ball_radius"]-.0005)
                self.assertLess(norm(np.diff(near, n=2, axis=0)).max()*HZ, 8.)

    def test_clearance_reaches_around_crossing_ball_and_rechecks_charge_brace(self):
        from sim2rim.engine.rules import simulate
        for start, actor, tick in (("halfcourt", 8, 532), ("stepback_three", 0, 98),
                                   ("tov_charge", 1, 127), ("double_dribble", 3, 685)):
            with self.subTest(start=start):
                r = simulate(start=start, seed=1, duration=6., warmup=.6)
                span = slice(tick-8, tick+8)
                for part, gap in (("wrist", .015), ("hand", -.0005)):
                    points = r.joints[span, actor, [J["l_"+part], J["r_"+part]]]
                    self.assertGreater(norm(points-r.ball[span, None]).min(), r.meta["ball_radius"]+gap)

    def test_guard_tracks_ball_side_and_height_with_the_nearer_hand(self):
        xy, f, ball, hands = inputs(240, 0.)
        f[:] = [1., 0.]
        hands[:] = False
        ball[:, 0] = 1.45
        ball[:, 1] = np.linspace(1., -1., len(f))
        ball[:, 2] = 1.8
        p = solve(1.94, xy, f, ball, hands, defender=True).joints
        gap = p[:, J["l_hand"], 2]-p[:, J["r_hand"], 2]
        self.assertGreater(gap[12], .16)
        self.assertLess(gap[-12], -.16)
        speed = norm(np.diff(p[:, J["l_hand"]], axis=0))*HZ
        self.assertLess(speed.max(), 3.)
        ball[:, 2] = .35
        low = solve(1.94, xy, f, ball, hands, defender=True).joints
        self.assertGreater(p[12, J["l_hand"], 2]-low[12, J["l_hand"], 2], .20)
