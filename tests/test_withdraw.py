import unittest
from unittest.mock import patch

import numpy as np

from sim2rim.engine.anatomy import Rig, norm
from sim2rim.engine.offball import _withdraw
from sim2rim.engine.rules import simulate
from sim2rim.engine.timeline import HZ, J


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

    def test_elbow_stays_below_the_shoulder_through_a_side_on_exit(self):
        # Replay both handed versions of a cutter whose arm used to
        # swivel above the shoulder while clearing the defender's hip.
        swaps = np.arange(len(J))
        for name, i in J.items():
            if name.startswith("l_"):
                j = J["r_"+name[2:]]
                swaps[i], swaps[j] = j, i

        def mirror(p):
            return p[:, swaps]*[1., -1., 1.]

        def withdraw(guard, cutter, rig):
            reflected = mirror(cutter)
            original = cutter.copy()
            _withdraw(guard, cutter, rig)
            _withdraw(mirror(guard), reflected, rig)
            np.testing.assert_allclose(cutter, mirror(reflected), atol=1.e-5)
            np.testing.assert_array_equal(cutter[[0, -1]], original[[0, -1]])
            np.testing.assert_array_equal(cutter[:, J["l_hip"]:], original[:, J["l_hip"]:])

        with patch("sim2rim.engine.offball._withdraw", side_effect=withdraw):
            r = simulate("halfcourt", 9, duration=4., warmup=.6, defense="man", max_event_attempts=1)
        e = next(e for e in r.events if e.get("paired"))
        stop = e["end_tick"] + 1
        exit_pose = r.joints[e["contact_end_tick"]:stop, e["target"]]
        self.assertGreater(len(exit_pose), HZ//3)
        arm = exit_pose[:, [J["r_"+j] for j in ("shoulder", "elbow", "wrist", "hand")]]
        self.assertLess((arm[:, 1, 2]-arm[:, 0, 2]).max(), -.12)
        self.assertLess(norm(np.diff(arm, axis=0)).max()*HZ, 11.)
