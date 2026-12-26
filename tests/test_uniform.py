"""Synthetic dress-form checks for the production basketball kits."""
import unittest

import numpy as np

from sim2rim.render.garment_geom import _binding_distance, _blend_seat, _cloth_lag, _drape_shorts_join, _jersey_offset, _leg_swing_mask, _shorts_relaxation, _waist_panel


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

    def test_jersey_keeps_the_rounded_cut_at_a_body_mesh_step(self):
        body = np.array([[-0.16, 0.015, 1.1], [0, 0.10, 1.13], [0.16, 0.015, 1.1]])
        shell = body.copy()
        shell[:, 2] = 1.1
        weights = np.tile([1., 0., 0.], (3, 1))
        _waist_panel(shell, body, weights, ["pelvis", "thigh_l", "thigh_r"], 1.1, 1, True, body)
        self.assertLess(np.ptp(shell[:, 2]), 0.01)

    def test_waist_layers_share_bind_weights_through_hip_rotation(self):
        names = ["pelvis", "thigh_l", "thigh_r"]
        body = np.array([[0.18, 0.02, 1.1], [0, 0.12, 1.1], [-0.18, 0.02, 1.1]])
        skin = np.array([[0.07, 0.09, z] for z in (1.035, 1.07, 1.11, 1.15)])
        layers = []
        for jersey in (True, False):
            shell = skin.copy()
            weights = np.tile([0.45, 0.55, 0.0], (len(skin), 1))
            _waist_panel(shell, skin, weights, names, 1.1, 1, jersey, body)
            # Rotate the thigh by ninety degrees and evaluate linear skinning.
            layers.append(weights[:, 0] * shell[:, 1] + weights[:, 1] * (shell[:, 2] - 1.1))
        self.assertTrue(np.all(layers[0] - layers[1] > 0.012))

    def test_rear_panel_tapers_from_hip_to_number_without_a_roll(self):
        # A 10 cm deep seat and an 8.5 cm number panel on a lean torso.
        body = np.array([[0.18, -0.025, 1.1], [0, 0.10, 1.1], [0, -0.15, 1.1]])
        z = np.linspace(0.015, 0.225, 43)
        skin = np.column_stack((np.zeros_like(z), 0.08 - 0.15 * z, 1.1 + z))
        for scale in (0.85, 1.15):
            with self.subTest(scale=scale):
                shell = skin.copy()
                shell[:, 1] = 0.085
                shell *= scale
                weights = np.tile([1., 0., 0.], (len(z), 1))
                _waist_panel(shell, skin * scale, weights, ["pelvis", "thigh_l", "thigh_r"],
                             1.1 * scale, scale, True, body * scale)
                back = shell[:, 1] / scale
                self.assertGreater(back[0], 0.11)
                self.assertLess(back[0], 0.125)
                self.assertLess(np.max(np.abs(np.diff(back) / np.diff(z))), 0.4)
                self.assertTrue(np.all(np.diff(shell[:, 2]) > 0))
                self.assertAlmostEqual(back[-1], 0.085)

    def test_waistband_sits_inside_hem_even_at_front_and_sides(self):
        a = np.linspace(-np.pi, np.pi, 32, endpoint=False)
        body = np.column_stack((0.18 * np.cos(a), 0.125 * np.sin(a) - 0.025, np.full_like(a, 1.1)))
        layers = []
        for jersey in (True, False):
            shell = body.copy()
            weights = np.tile([0.6, 0.2, 0.2], (len(a), 1))
            _waist_panel(shell, body, weights, ["pelvis", "thigh_l", "thigh_r"], 1.1, 1, jersey, body)
            layers.append(shell)
        shirt, shorts = layers
        radial = np.column_stack((np.cos(a), np.sin(a)))
        self.assertTrue(np.all(np.sum((shorts - body)[:, :2] * radial, axis=1) > 0))
        clearance = np.sum((shirt - shorts)[:, :2] * radial, axis=1)
        self.assertTrue(np.all((clearance > 0.014) & (clearance < 0.025)))

    def test_full_waist_clears_skin_and_inner_legs_remain_free(self):
        body = np.array([[0.18, 0., 1.1], [0, 0.13, 1.1], [0, -0.10, 1.1]])
        skin = np.array([[0, -0.12, 1.18], [0, 0.13, 1.18], [0, -0.06, 1.0]])
        for jersey in (True, False):
            shell = skin.copy()
            weights = np.tile([1., 0., 0.], (len(skin), 1))
            _waist_panel(shell, skin, weights, ["pelvis", "thigh_l", "thigh_r"], 1.1, 1, jersey, body)
            self.assertLess(shell[0, 1], skin[0, 1])
            self.assertGreater(shell[1, 1], skin[1, 1])
            if not jersey:
                np.testing.assert_allclose(shell[2], skin[2])

    def test_front_hem_stays_with_the_waist_when_a_knee_rises(self):
        body = np.array([[0.18, 0, 1.1], [0, 0.10, 1.1], [0, -0.15, 1.1]])
        skin = np.array([[0.10, -0.13, 1.12], [0.10, -0.13, 1.0]])
        for jersey in (False, True):
            shell = skin.copy()
            weights = np.tile([0.5, 0.5, 0.], (len(skin), 1))
            _waist_panel(shell, skin, weights, ["pelvis", "thigh_l", "thigh_r"], 1.1, 1, jersey, body)
            # A quarter turn about the lateral axis pulls the overlapping top
            # edge less than a centimetre while the leg panel travels freely.
            travel = weights[:, 1] * abs(shell[:, 2] - 1.1 + shell[:, 1])
            self.assertLess(travel[0], 0.010)
            if not jersey:
                self.assertGreater(weights[1, 1], 0.35)

    def test_shorts_join_spans_the_thighs_without_bulging_at_the_back(self):
        belt = np.array([[0., -0.15, 0.], [0., 0.10, 0.]])
        section = np.array([[0., y, -0.11] for y in np.linspace(-0.15, 0.10, 51)])
        fixed = np.array([[0.20, -0.06, -0.11], [0.02, -0.07, -0.29]])
        points = np.vstack((belt, section, fixed))
        for scale in (0.85, 1.15):
            verts = (points + [0., 0., 1.1]) * scale
            _drape_shorts_join(verts, 1.1 * scale, scale)
            fitted = verts / scale - [0., 0., 1.1]
            panel = fitted[2:-2]
            np.testing.assert_allclose(fitted[[0, 1, -2, -1]], points[[0, 1, -2, -1]], atol=1e-12)
            self.assertTrue(np.all(np.diff(panel[:, 1]) > 0))
            self.assertLess(panel[10, 1], -0.13)
            self.assertLess(np.max(abs(panel[-6:, 1] - section[-6:, 1])), 0.005)
            self.assertLess(panel[10, 2], -0.14)
            self.assertAlmostEqual(panel[-1, 2], section[-1, 2])
            self.assertTrue(np.all(np.diff(panel[:, 2]) >= 0))

    def test_seat_relaxation_preserves_the_belt_and_cuffs(self):
        depth = np.array([-0.08, -0.015, 0.02, 0.08, 0.14, 0.18, 0.22, 0.30])
        np.testing.assert_allclose(_shorts_relaxation(depth), [0., 0., 0.5, 1., 1., 0.5, 0., 0.])

    def test_bending_thigh_pulls_gradually_below_the_belt(self):
        depth = np.linspace(-0.04, 0.24, 15)
        verts = np.array([[x, 0.10, 1.1 - d] for d in depth for x in (-0.05, 0.05)])
        faces = [[i, i + 1, i + 3, i + 2] for i in range(0, len(verts) - 2, 2)]
        thigh = np.repeat(depth > 0.09, 2)
        weights = np.column_stack((~thigh, thigh)).astype(float)
        pinned = verts[[0, 1, -2, -1]].copy()
        _blend_seat(verts, weights, faces, 1.1, 1)
        np.testing.assert_array_equal(verts[[0, 1, -2, -1]], pinned)
        np.testing.assert_allclose(weights.sum(1), 1)
        self.assertLess(abs(np.diff(weights[::2, 1])).max(), 0.25)
        self.assertEqual(weights[0, 1], 0)
        self.assertEqual(weights[-1, 1], 1)

    def test_shorts_join_blends_out_opposite_leg_motion(self):
        x = np.array([-0.08, -0.0175, -0.001, 0, 0.001, 0.0175, 0.08])
        left, right = _leg_swing_mask(x, 1), _leg_swing_mask(x, -1)
        np.testing.assert_allclose(left, right[::-1])
        np.testing.assert_allclose(left[[0, 3, 5, 6]], [0, 0, 0.5, 1])
        self.assertLess(np.ptp((left - right)[2:5]), 0.01)

    def test_rear_waistband_bridges_the_hollow_and_damps_each_thigh(self):
        x = np.array([-0.16, -0.08, -0.01, 0.0, 0.01, 0.08, 0.16])
        y = np.array([0.01, 0.1, 0.08, 0.06, 0.08, 0.1, 0.01])
        skin = np.column_stack((x, y, np.full_like(x, 1.1)))
        for jersey in (True, False):
            with self.subTest(jersey=jersey):
                shell = skin.copy()
                weights = np.tile([0.4, 0.3, 0.3], (len(x), 1))
                _waist_panel(shell, skin, weights, ["pelvis", "thigh_l", "thigh_r"], 1.1, 1, jersey, skin)
                self.assertTrue(np.all(np.diff(shell[:, 0]) > 0))
                self.assertGreater(shell[3, 1], shell[1, 1])
                self.assertGreater(shell[3, 1], shell[5, 1])
                self.assertLess(weights[3, 1:].sum(), 0.20)
                np.testing.assert_allclose(weights.sum(1), 1)

    def test_lag_tracks_acceleration_and_resets_on_cuts(self):
        x = np.r_[0:5, np.full(5, 4), 100:105].astype(float)[:, None]
        cuts = np.arange(len(x)) == 10
        lag = _cloth_lag(x, 24, cuts)
        self.assertGreater(lag[5, 0], 0)
        self.assertTrue(np.all(np.diff(lag[5:10, 0]) < 0))
        np.testing.assert_array_equal(lag[:5], 0)
        np.testing.assert_array_equal(lag[10:], 0)
        np.testing.assert_allclose(_cloth_lag(-x[:10], 24, None), -lag[:10])
