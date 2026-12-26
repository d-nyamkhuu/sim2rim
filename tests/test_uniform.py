"""Synthetic dress-form checks for the production basketball kits."""
import unittest

import numpy as np

from sim2rim.render.garment_geom import _binding_distance, _cloth_lag, _jersey_offset, _leg_swing_mask


class UniformTests(unittest.TestCase):
    def test_body_ease_and_gathers_scale_with_the_player(self):
        a = np.linspace(-np.pi, np.pi, 60, endpoint=False)
        v = np.vstack([np.column_stack((0.18 * np.cos(a), 0.125 * np.sin(a) - 0.02, np.full_like(a, z)))
                       for z in (1.10, 1.165, 1.25, 1.45)])

        def cut(fit, scale=1.0):
            return _jersey_offset(v * scale, 1.10 * scale, 1.34 * scale, scale, fit).reshape(4, -1)

        hem, gather, waist, chest = cut(1)
        self.assertGreater(gather.mean(), hem.mean() + 0.01)
        self.assertGreater(waist.mean(), chest.mean())
        self.assertGreater(np.ptp(gather), 0.01)
        self.assertTrue(np.all(cut(1.5).mean(1) > cut(0.3).mean(1)))
        self.assertTrue(np.all((cut(1.5) < 0.105) & (cut(0.3) > 0.01)))
        np.testing.assert_allclose(cut(1, 0.87), cut(1) * 0.87)

    def test_binding_follows_sloping_edges(self):
        v = np.array([[0, 0, 0], [1, 0, 1], [1, 0, 2], [0, 0, 1], [0.5, 0, 0.57]])
        dist = _binding_distance(v, [[i, (i + 1) % 4, 4] for i in range(4)])
        np.testing.assert_allclose(dist, [0, 0, 0, 0, 0.07 / np.sqrt(2)], atol=1e-9)

    def test_shorts_join_blends_out_opposite_leg_motion(self):
        x = np.array([-0.08, -0.0175, -0.001, 0, 0.001, 0.0175, 0.08])
        left, right = _leg_swing_mask(x, 1), _leg_swing_mask(x, -1)
        np.testing.assert_allclose(left, right[::-1])
        np.testing.assert_allclose(left[[0, 3, 5, 6]], [0, 0, 0.5, 1])
        self.assertLess(np.ptp((left - right)[2:5]), 0.01)

    def test_lag_tracks_acceleration_and_resets_on_cuts(self):
        x = np.r_[0:5, np.full(5, 4), 100:105].astype(float)[:, None]
        cuts = np.arange(len(x)) == 10
        lag = _cloth_lag(x, 24, cuts)
        self.assertGreater(lag[5, 0], 0)
        self.assertTrue(np.all(np.diff(lag[5:10, 0]) < 0))
        np.testing.assert_array_equal(lag[:5], 0)
        np.testing.assert_array_equal(lag[10:], 0)
        np.testing.assert_allclose(_cloth_lag(-x[:10], 24, None), -lag[:10])
