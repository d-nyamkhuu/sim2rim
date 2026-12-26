"""Full-body jump mechanics measured in the authored court coordinate system."""
import unittest

import numpy as np

from rim.anatomy import Rig, axes
from rim.body import solve
from rim.gait import steps
from rim.timeline import HZ, J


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
