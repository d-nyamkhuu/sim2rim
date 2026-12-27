import unittest

import numpy as np

from sim2rim.engine.anatomy import Rig, limb, norm


class Anatomy(unittest.TestCase):
    def test_flexion_and_pole_degeneracy(self):
        start = np.zeros((4, 3))
        target = np.array([[0., 0, 0], [0., 0, 4], [0., .5, 0], [.5, 0, 0]])
        pole = np.broadcast_to([0., 0, -1], start.shape)
        mid, end, error = limb(start, target, pole, .35, .3, (8, 132))
        np.testing.assert_allclose(norm(mid-start), .35)
        np.testing.assert_allclose(norm(end-mid), .30)
        np.testing.assert_allclose(norm(target-end), error, atol=1e-12)
        angles = np.rad2deg(np.arccos(((mid-start)*(end-mid)).sum(1)/(.35*.30)))
        np.testing.assert_allclose(angles[:2], [132, 8])
        self.assertTrue((mid[2:, 2] < 0).all())

    def test_rigid_foot_pivots(self):
        rig = Rig(2.)
        ankle, heel, toe = rig.foot(np.zeros((9, 3)), np.array([1., 0., 0.]),
                                    np.linspace(-.25, .6, 9))
        for a, b in [(ankle, toe), (heel, toe), (ankle, heel)]:
            np.testing.assert_allclose(norm(a-b), norm(a-b)[0])
        np.testing.assert_allclose(heel[:3, 0], -rig.shoe[0])
        np.testing.assert_allclose(toe[3:, 0], rig.shoe[1])
        np.testing.assert_allclose(np.minimum(heel[:, 2], toe[:, 2]), 0, atol=1e-12)
