"""Contact between independently skinned jersey panels."""
from importlib.util import find_spec
import unittest

import numpy as np


def panel(sign, gap, n):
    # Opposing bowed panels with different tessellations.
    y, z = np.mgrid[-0.22:0.22:n * 1j, -0.22:0.22:n * 1j].reshape(2, -1)
    x = sign * (gap / 2 + 1.8 * (y*y + z*z))
    v = np.column_stack((x, y, z))
    i = np.arange(n*n).reshape(n, n)[:-1, :-1].ravel()
    t = np.vstack((np.column_stack((i, i+n, i+1)), np.column_stack((i+n, i+n+1, i+1))))
    return v, t[:, ::-sign]


@unittest.skipUnless(find_spec("bpy"), "requires Blender")
class JerseyContactTests(unittest.TestCase):
    def test_press_both_panels_only_under_load(self):
        from sim2rim.render.jersey_contact import _compression, BVHTree

        axis = np.array([1., 0., 0.])
        for overlap in (0.004, 0.010, 0.015):
            with self.subTest(overlap=overlap):
                a, b = panel(1, -overlap, 23), panel(-1, -overlap, 28)
                da, db = _compression(a, b, axis)
                for (v, _t), delta, sign in ((a, da, 1), (b, db, -1)):
                    np.testing.assert_array_equal(delta[np.abs(v[:, 1]) > 0.19], 0)
                    np.testing.assert_array_equal(delta[:, 1:], 0)
                    self.assertTrue(np.all(delta[:, 0] * sign >= 0))
                    self.assertAlmostEqual(abs(delta[:, 0]).max(), overlap / 2, delta=0.001)
                lhs, rhs = [BVHTree.FromPolygons(v + d, t, all_triangles=True)
                            for (v, t), d in ((a, da), (b, db))]
                self.assertFalse(lhs.overlap(rhs))
                self.assertLess(min(rhs.find_nearest(p)[3] for p in a[0] + da), 0.002)

    def test_passing_shirts_keep_their_drape(self):
        from sim2rim.render.jersey_contact import _compression

        a, b = panel(1, 0.0005, 23), panel(-1, 0.0005, 23)
        self.assertIsNone(_compression(a, b, np.array([1., 0., 0.])))
