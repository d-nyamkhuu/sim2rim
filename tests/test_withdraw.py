import unittest

import numpy as np

from rim.anatomy import Rig, norm
from rim.offball import _withdraw
from rim.timeline import J


class WithdrawalTests(unittest.TestCase):
    def test_extended_fingers_clear_a_passing_elbow(self):
        rig = Rig(2.)
        upper, lower, hand = rig.arm
        for side in "lr":
            with self.subTest(side=side):
                cutter = np.zeros((81, len(J), 3))
                guard = np.full_like(cutter, 2.)
                guard[:, J["pelvis"]] = [.9, 0., 0.]
                joints = [J[side+"_"+k] for k in ("shoulder", "elbow", "wrist", "hand")]
                cutter[:, joints] = [[0., 0., 1.+upper], [0., 0., 1.],
                                     [lower, 0., 1.], [lower+hand, 0., 1.]]
                elbow = guard[:, J[side+"_elbow"]]
                elbow[:, 0] = lower + 2.2*hand + .13
                elbow[:, 1] = np.linspace(-.6, .6, len(guard))
                elbow[:, 2] = 1.
                original = cutter.copy()
                _withdraw(guard, cutter, rig)
                arm = cutter[:, joints]
                tip = arm[:, 3] + 1.2*(arm[:, 3]-arm[:, 2])
                self.assertGreater(norm(tip-elbow).min(), .16)
                np.testing.assert_array_equal(cutter[[0, -1]], original[[0, -1]])
                np.testing.assert_array_equal(np.delete(cutter, joints[1:], axis=1),
                                              np.delete(original, joints[1:], axis=1))
                lengths = norm(np.diff(arm, axis=1))
                np.testing.assert_allclose(lengths, np.broadcast_to(rig.arm, lengths.shape), atol=1.e-6)
