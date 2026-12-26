"""Geometry tests run without the optional Blender dependency."""

import unittest
import numpy as np

from rim.anatomy import Rig
from rim.body import solve
from rim.skin import skin
from rim.timeline import J


class SkinTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.actor = {"height": 1.94, "id": 0, "team": 0}
        cls.pose = solve(
            1.94,
            np.zeros((45, 2)),
            np.tile([1.0, 0.0], (45, 1)),
            np.tile([4.0, 0.0, 2.0], (45, 1)),
            np.zeros((45, 2), bool),
        ).joints[0]

    def test_rigid_foot_contacts_preserved(self):
        for roll in (-0.35, 0.0, 0.8):
            joints = self.pose.copy()
            foot = Rig(self.actor["height"]).foot(
                np.zeros((1, 3)), np.array([1.0, 0.0, 0.0]), np.array([roll])
            )
            for side in ("l_", "r_"):
                for name, landmark in zip(("ankle", "heel", "toe"), foot):
                    joints[J[side + name]] = landmark[0]
            mesh = skin(joints, self.actor)
            self.assertAlmostEqual(mesh.vertices()[:, 2].min(), 0.0, places=6)

    def test_render_updates_vertices_without_rebuilding_topology(self):
        original = self.pose.copy()
        model = skin(original, self.actor)
        self.assertEqual(len(model.faces), len(model.materials))
        self.assertEqual(max(max(f) for f in model.faces) + 1, len(model.vertices()))
        offset = np.array([1.0, 2.0, 3.0])
        next_frame = skin(original + offset, self.actor, build=False)
        self.assertEqual(next_frame.faces, [])
        np.testing.assert_allclose(
            model.vertices() + offset, next_frame.vertices(), atol=1e-6
        )
        np.testing.assert_allclose(
            model.landmarks + offset, next_frame.landmarks, atol=1e-6
        )
        np.testing.assert_array_equal(self.pose, original)

    def test_head_geometry_tracks_facial_landmarks(self):
        mesh = skin(self.pose, self.actor)
        for name in ("head_top", "l_eye", "r_eye", "nose", "l_ear", "r_ear"):
            delta = mesh.vertices() - mesh.landmarks[J[name]]
            self.assertLess(np.linalg.norm(delta, axis=1).min(), 0.031)
