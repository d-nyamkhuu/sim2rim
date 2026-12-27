"""Full-body jump mechanics measured in the authored court coordinate system."""
import unittest

import numpy as np

from sim2rim.engine.anatomy import Rig, axes
from sim2rim.engine.body import solve
from sim2rim.engine.gait import steps
from sim2rim.engine.timeline import HZ, J


class ImpulseTests(unittest.TestCase):
    def setUp(self):
        self.t = np.arange(300)
        self.rig = Rig(1.94)
        self.facing, self.left = axes(np.tile([1., 0.], (len(self.t), 1)))
        self.root = np.zeros_like(self.facing)
        self.jump = np.maximum(0., 4.905*(self.t-100)*(160-self.t)/HZ**2)

    def pose(self, kind, jump, hand=1):
        return solve(self.rig.height, self.root[:, :2], self.facing[:, :2], self.root,
                     np.zeros((len(self.t), 2), bool), jump=jump, side=2*hand-1,
                     shots=((123, kind, hand),))

    def test_load_extends_into_takeoff_and_matches_vertical_speed(self):
        motion = self.pose("jumper", self.jump)
        z = motion.joints[:, J["pelvis"], 2]
        self.assertLess(z[81], self.rig.hip-.15)
        self.assertGreater(np.diff(z[81:101]).min(), -1.e-7)
        self.assertLess(np.diff(z[160:177]).max(), 1.e-7)
        self.assertLess(z[176], self.rig.hip-.15)
        self.assertGreater(z[209], z[176]+.08)
        np.testing.assert_allclose(z[101:160], self.rig.hip+self.jump[101:160])
        self.assertLess(np.abs(np.diff(z, n=2)[[99, 159]]).max()*HZ, .4)

    def test_planted_throw_releases_tall_without_making_a_jump(self):
        for kind in ("set_shot", "free_throw"):
            with self.subTest(kind=kind):
                motion = self.pose(kind, np.zeros_like(self.jump))
                z = motion.joints[:, J["pelvis"], 2]
                self.assertTrue(motion.feet.all())
                self.assertGreater(z[123]-z[91], .14)
                self.assertAlmostEqual(z[123], self.rig.hip, delta=.015)
                self.assertLessEqual(z.max(), self.rig.hip)
                self.assertLess(motion.stretch.max(), 1.e-9)

    def test_arm_and_torso_cues_follow_the_same_takeoff_and_impact(self):
        gait = steps(self.rig, self.root, self.facing, self.left, self.jump,
                     .3, 1., False, None, 1, shots=((123, "jumper", 1),))
        self.assertEqual(gait.push.argmax(), 100)
        self.assertEqual(gait.landing.argmax(), 160)
        self.assertEqual(gait.compression[:100].argmax(), 81)
        self.assertEqual(gait.compression[160:].argmax(), 16)
        np.testing.assert_array_equal(gait.in_flight, self.jump > 0)
        self.assertFalse(gait.running_jump.any())

    def flexion(self, motion):
        pair = lambda k: motion.joints[:, [J["l_"+k], J["r_"+k]]]
        leg = np.diff([pair("hip"), pair("knee"), pair("ankle")], axis=0)
        leg /= np.linalg.norm(leg, axis=-1, keepdims=True)
        return np.rad2deg(np.arccos(np.clip((leg[0]*leg[1]).sum(-1), -1, 1)))

    def test_jumper_leaves_both_feet_long_through_release(self):
        shot = self.pose("jumper", self.jump)
        flex = self.flexion(shot)
        self.assertGreater(flex[81].min(), 60.)
        self.assertLess(flex[100:132].max(), 26.)
        self.assertGreater(flex[176].min(), 60.)
        self.assertTrue(shot.feet[[100, 160]].all())
        self.assertFalse(shot.feet[101:160].any())
        delta = shot.joints[123, J["r_ankle"]]-shot.joints[123, J["l_ankle"]]
        self.assertGreater(delta[0], .10)
        self.assertLess(delta[1], -.21)
        for foot in ("l_", "r_"):
            toe = shot.joints[:, J[foot+"toe"]]
            heel = shot.joints[:, J[foot+"heel"]]
            self.assertLess(toe[123, 2], heel[123, 2])
            self.assertGreater(toe[101:160, 2].min(), 0.)
            self.assertGreater(toe[146, 0], toe[113, 0]+.18)
            self.assertLess(np.linalg.norm(np.diff(toe[100:161], axis=0), axis=1).max()*HZ, 5.)

    def test_running_finish_drives_one_knee_and_lands_on_the_lead_foot(self):
        self.root[:, 0] = 2.1*self.t/HZ
        for lead in (0, 1):
            with self.subTest(hand=lead):
                shot = self.pose("layup", self.jump, hand=lead)
                flex = self.flexion(shot)
                self.assertEqual(shot.feet[100].tolist(), [lead == 1, lead == 0])
                self.assertEqual(shot.feet[160].tolist(), [lead == 0, lead == 1])
                self.assertGreater(flex[123, lead], 75.)
                self.assertLess(flex[123, 1-lead], 35.)
                toes = shot.joints[:, [J["l_toe"], J["r_toe"]]]
                self.assertGreater(toes[123, lead, 2]-toes[123, 1-lead, 2], .25)
                self.assertGreater(toes[123, lead, 0]-toes[123, 1-lead, 0], .35)
                self.assertGreater(toes[160, 1-lead, 2], .015)
                self.assertLess(shot.stretch.max(), .001)

    def test_next_stride_does_not_pull_the_throwing_stance_back(self):
        for hand in (0, 1):
            with self.subTest(hand=hand):
                self.root[:, 0] = -.5*7.*(np.maximum(0, self.t-165)/HZ)**2
                shot = self.pose("free_throw", np.zeros_like(self.jump), hand=hand)
                self.assertAlmostEqual(shot.joints[123, J["pelvis"], 2], self.rig.hip, delta=.015)
                self.assertTrue(shot.feet[96:165].all())
                self.assertTrue(shot.feet[165:208].any(1).all())
                ankle = shot.joints[123, [J["l_ankle"], J["r_ankle"]], 0]
                self.assertGreater(ankle[hand], ankle[1-hand])
                self.assertLess(shot.stretch[:220].max(), .001)

    def test_rapid_recovery_has_time_for_first_retreat_step(self):
        velocity = np.clip((self.t-160)*.068, 0., 4.1)
        self.root[:, 0] = -np.cumsum(velocity)/HZ
        shot = self.pose("jumper", self.jump)
        self.assertTrue(shot.feet[160].all())
        self.assertTrue(shot.feet[160:192].any(1).all())
        self.assertTrue((~shot.feet[170:190, 1]).any())
        toe = shot.joints[160:192, J["r_toe"]]
        self.assertLess(np.linalg.norm(np.diff(toe, axis=0), axis=-1).max()*HZ, 10.)

    def test_braking_in_a_cut_lowers_the_hips_before_the_change_of_lane(self):
        self.root[:, 0] = 2.4*np.minimum(self.t, 120)/HZ
        self.root[:, 1] = 2.4*np.maximum(0, self.t-120)/HZ
        straight = self.root.copy()
        straight[:, 0] = 2.4*self.t/HZ
        straight[:, 1] = 0.
        from sim2rim.engine.impulse import braking_load
        from sim2rim.engine.gait import rate

        self.assertLess(braking_load(rate(straight)).max(), 1.e-6)
        load = braking_load(rate(self.root))
        self.assertGreater(load[114], .8)
        self.assertLess(load.argmax(), 120)
        self.assertLess(load[150], .01)
        self.assertLess(np.abs(np.diff(load)).max(), .08)

    def test_stepback_pushes_out_of_a_low_stable_plant(self):
        from sim2rim.bridge import simulate

        shot = simulate(start="stepback_three", seed=1, duration=6., fps=HZ)
        pivot = next(e["tick"] for e in shot["events"] if e["type"] == "stepback")
        frames = shot["frames"][pivot-4:pivot+18]
        h = shot["people"][0]["height"]
        p = np.stack([f["joints"][0] for f in frames])
        feet = np.stack([f["foot_contact"][0] for f in frames])
        self.assertTrue(feet.any(1).all())
        self.assertLess(p[:8, J["pelvis"], 2].max(), .46*h)
        delta = p[4, J["l_ankle"]]-p[4, J["r_ankle"]]
        self.assertGreater(np.linalg.norm(delta), .16*h)
        # A bent knee carries the load until the back foot catches up.
        for prefix in ("l_", "r_"):
            span = p[:, J[prefix+"ankle"]]-p[:, J[prefix+"hip"]]
            self.assertLess(np.linalg.norm(span, axis=-1).max(), .475*h)

    def test_stepback_brakes_on_the_opposite_foot_then_transfers_once(self):
        from sim2rim.bridge import simulate

        for hand, front in (("left", 1), ("right", 0)):
            with self.subTest(hand=hand):
                shot = simulate(start="stepback_three", seed=1, hand=hand, duration=6., fps=HZ)
                pivot = next(e["tick"] for e in shot["events"] if e["type"] == "stepback")
                end = next(e["tick"] for e in shot["events"] if e["type"] == "takeoff")+1
                frames = shot["frames"]
                h = shot["people"][0]["height"]
                p = np.stack([f["joints"][0] for f in frames])
                support = np.stack([f["foot_contact"][0] for f in frames])
                hip = p[:, J["pelvis"]]
                direction = hip[pivot, :2]-hip[0, :2]
                direction /= np.linalg.norm(direction)
                ankle = p[pivot, [J["l_ankle"], J["r_ankle"]], :2]
                split = (ankle-hip[pivot, :2]) @ direction
                self.assertGreater(split[front], .11*h)
                self.assertLess(split[1-front], -.18*h)
                self.assertLess(hip[pivot, 2], .415*h)
                self.assertTrue(support[pivot-9:pivot+20, front].all())
                self.assertTrue(support[pivot:end].any(1).all())
                self.assertTrue(support[end-13:end].all())
                for i, prefix in enumerate(("l_", "r_")):
                    stance = support[:end, i]
                    self.assertLessEqual(np.count_nonzero(np.diff(stance)), 4)
                    drift = []
                    for name in ("heel", "toe"):
                        step = np.diff(p[:len(stance), J[prefix+name]], axis=0)
                        drift.append(np.linalg.norm(step, axis=-1))
                    pinned = np.minimum(*drift)[stance[1:] & stance[:-1]]
                    self.assertLess(pinned.max(), 1.e-6)

    def test_quick_rebound_shares_one_continuous_landing_and_push(self):
        jump = self.jump+np.maximum(0., 4.905*(self.t-180)*(240-self.t)/HZ**2)
        pose = self.pose("jumper", jump)
        delta = np.diff(pose.joints[:, J["pelvis"], 2], n=2)*HZ
        self.assertLess(abs(delta).max(), .55)

    def test_fractional_takeoff_keeps_the_flight_tangent(self):
        jump = np.maximum(0., 4.905*(self.t-100.9)*(160.9-self.t)/HZ**2)
        pose = self.pose("jumper", jump)
        delta = np.diff(pose.joints[:, J["pelvis"], 2], n=2)*HZ
        self.assertLess(abs(delta).max(), .4)

    def test_free_foot_hands_over_smoothly_between_close_running_jumps(self):
        self.root[:, 0] = 2.1*self.t/HZ
        jump = self.jump+np.maximum(0., 4.905*(self.t-169)*(229-self.t)/HZ**2)
        pose = solve(self.rig.height, self.root[:, :2], self.facing[:, :2], self.root,
                     np.zeros((len(self.t), 2), bool), jump=jump,
                     shots=((123, "layup", 1), (192, "layup", 1)))
        ankle = pose.joints[155:175, J["r_ankle"]]
        self.assertLess(np.linalg.norm(np.diff(ankle, axis=0), axis=-1).max()*HZ, 8.)

    def test_running_landing_keeps_support_during_absorption(self):
        self.root[:, 0] = 2.1*self.t/HZ
        for phase in (.0, .3, .65, .85):
            pose = solve(self.rig.height, self.root[:, :2], self.facing[:, :2], self.root,
                         np.zeros((len(self.t), 2), bool), jump=self.jump, phase=phase,
                         shots=((123, "layup", 1),))
            self.assertTrue(pose.feet[160:190].any(axis=1).all())
            self.assertLess(pose.stretch[160:190].max(), .001)

    def test_short_retreat_reserves_a_final_stance_and_rejects_an_incomplete_plant(self):
        pivot = 49
        self.root[:, 0] = np.interp(self.t, [0, pivot, 134], [-.39, 0., -.50*self.rig.height])
        for push in (121, 157):
            jump = np.maximum(0., 4.905*(self.t-push)*(push+60-self.t)/HZ**2)
            gait = steps(self.rig, self.root, self.facing, self.left, jump, .3, 1.,
                         False, None, 1, shots=((push+23, "three", 1),), reversals=(pivot,))
            if push == 121:
                self.assertFalse(gait.reversal.any())
            else:
                self.assertTrue(gait.feet[push-12:push+1].all())
                self.assertEqual(gait.reversal[pivot], 1.)

    def test_partial_stepback_preserves_plant_without_exporting_future_shot(self):
        from sim2rim.bridge import simulate

        def clip(duration):
            return simulate(start="stepback_three", seed=1, hand="right", duration=duration, fps=HZ)

        complete = clip(3.)
        for duration in (.4, 1.2):
            partial = clip(duration)
            self.assertFalse(any(e["type"] == "shot" for e in partial["events"]))
            for short, full in zip(partial["frames"], complete["frames"]):
                np.testing.assert_array_equal(short["foot_contact"][0], full["foot_contact"][0])
                for name in ("l_ankle", "r_ankle"):
                    np.testing.assert_allclose(short["joints"][0, J[name]],
                                               full["joints"][0, J[name]], atol=1.e-6)
