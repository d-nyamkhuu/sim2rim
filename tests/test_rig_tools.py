"""Analytical fixture checks for the rendered-rig review tools."""

import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from tools.realism import bone_audit, pelvis_tilt


class RigTests(unittest.TestCase):
    def test_anatomical_parent_and_child_axes(self):
        rest = np.eye(4)
        child_rest = np.eye(4)
        child_rest[1, 3] = 0.35
        parent = np.eye(4)
        parent[:3, :3] = Rotation.from_euler("z", 78, degrees=True).as_matrix() @ np.diag([1, 1.1, 1])
        child = parent @ child_rest
        child[:3, :3] = Rotation.from_euler("ZXY", [78, 25, -45], degrees=True).as_matrix() @ np.diag([1, 0.9, 1])
        child[2, 3] += 0.012
        results = bone_audit.measure(parent, child, rest, child_rest)
        np.testing.assert_allclose(results, [0, 0, 1.2, 1.2, 0.9, -45, 25], atol=1e-6)

    def test_pitch_is_independent_of_translation_and_yaw(self):
        points = np.random.default_rng(1).normal(size=(120, 3))
        for pitch in (-25, 10):
            matrix = Rotation.from_euler("ZX", [40, pitch], degrees=True).as_matrix()
            posed = points @ matrix.T + [20, 13, 2]
            self.assertAlmostEqual(pelvis_tilt.pitch_of(pelvis_tilt.kabsch(points, posed)), pitch)
