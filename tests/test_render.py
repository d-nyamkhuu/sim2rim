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

    def test_ball_contact_wraps_the_hand(self):
        hand = self.pose[J["l_hand"]]
        ball = hand + np.array([0.0, -0.12, 0.0])
        model = skin(self.pose, self.actor, ball=ball)
        neutral = skin(self.pose, self.actor)
        changed = np.any(neutral.vertices() != model.vertices(), axis=1)
        self.assertGreater(changed.sum(), 50)
        self.assertTrue(
            (np.linalg.norm(model.vertices()[changed] - ball, axis=1) >= 0.12).all()
        )
        np.testing.assert_array_equal(model.landmarks[J["l_hand"]], hand)

    def test_backspin_freezes_in_contact_and_restarts_at_cut(self):
        from rim.render import ball_rotations
        from rim.timeline import Replay

        replay = Replay(
            np.tile(self.pose, (4, 1, 1, 1)),
            np.array(
                [[0.0, 0.0, 1.0], [1.0, 0.0, 2.0], [2.0, 0.0, 3.0], [3.0, 0.0, 4.0]]
            ),
            np.array([0, -1, -1, -1]),
            np.zeros((4, 1, 2), bool),
            np.array([[[1, 0]], [[0, 0]], [[0, 0]], [[0, 0]]], bool),
            [],
            [dict(self.actor, role="handler")],
            dict(scenario="layup", seed=1, cuts=[3]),
        )
        matrices = ball_rotations(replay)
        np.testing.assert_array_equal(matrices[0], matrices[1])
        self.assertLess(matrices[2, 0, 2], 0.0)
        np.testing.assert_array_equal(matrices[3], np.eye(3))
