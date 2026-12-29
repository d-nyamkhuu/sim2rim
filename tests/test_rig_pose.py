"""Rig animation and hand contact checks without Blender or a human asset pack."""

import unittest
from importlib.util import find_spec
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

if not (find_spec("scipy") and find_spec("trimesh")):
    raise unittest.SkipTest("requires the production extra")

from sim2rim.render import rig_pose


class RigPose(unittest.TestCase):
    def test_free_hands_respect_cuts_and_observed_impacts(self):
        arm = SimpleNamespace(data=SimpleNamespace(bones={}))
        J = {"l_hand": 0, "r_hand": 1}
        joints = np.ones((10, 2, 3))
        joints[1, 0] = [0., 0., .12]
        possession = np.arange(10) == 5
        cuts = np.isin(np.arange(10), [4, 7])
        events = [
            dict(type="tip", frame=1),
            dict(type="block", frame=8, observed=False),
        ]
        with patch.object(rig_pose, "overhead_reach", return_value=[]) as reach:
            curves = rig_pose._pose_hands(arm, {}, {}, joints, J, np.zeros((10, 3)), events, 30,
                                          cuts, .12, None, possession)
        self.assertEqual(curves, {})
        # The tip pins a single frame. Anticipation and release stay inside
        # the shot containing the possession, even at its first and last frame.
        np.testing.assert_array_equal(np.flatnonzero(reach.call_args.args[4]), [0, 2, 3, 7, 8, 9])
        np.testing.assert_array_equal(np.flatnonzero(possession), [5])

    def test_pose_bones_writes_solved_channels_and_landmarks(self):
        bones = {name: SimpleNamespace(matrix_local=np.eye(4), length=1.) for name in rig_pose.BONE_MAP}
        arm = SimpleNamespace(data=SimpleNamespace(bones=bones), pose=SimpleNamespace(bones=bones))
        J = {"l_wrist": 0, "r_wrist": 1}
        joints = np.zeros((2, 2, 3))
        head = np.array([[0., 0., 0.], [0., 0., .125678]])
        rotation = np.tile(np.eye(3), (2, 1, 1))
        sol = {name: (rotation, head, head + [0., 1.25, 0.]) for name in bones}
        animate = Mock()
        # The Blender stretch diagnostic wraps solve_pose on the rig_pose module.
        with patch.object(rig_pose, "solve_pose", return_value=sol) as solve:
            landmarks = rig_pose.pose_bones(arm, joints, J, animate)
        solve.assert_called_once()
        animate.assert_called_once()
        channels = animate.call_args.kwargs["extra"]
        self.assertEqual(landmarks["l_wrist"][1], [0., 0., .1257])
        self.assertTrue(all(b.rotation_mode == "QUATERNION" for b in bones.values()))
        np.testing.assert_array_equal(channels['pose.bones["hand_l"].location', 2], head[:, 2])
        np.testing.assert_array_equal(channels['pose.bones["hand_l"].rotation_quaternion', 0], [1., 1.])
        self.assertNotIn(('pose.bones["hand_l"].scale', 1), channels)
        np.testing.assert_array_equal(channels['pose.bones["lowerarm_l"].scale', 1], [1.25, 1.25])

    def test_skin_compacts_in_vertex_order_and_accumulates_duplicate_weights(self):
        # Vertex 0 has two entries for one bone. Vertex 1 lacks sufficient
        # hand influence. Vertex 2 has its remaining weight on the forearm.
        mesh = (
            np.eye(3), ["hand_l", "index_01_l", "lowerarm_l"],
            np.array([0, 0, 1, 1, 0, 2]), np.array([2, 0, 1, 0, 0, 2]),
            np.array([.75, .25, .5, .5, .25, .25]),
        )
        basis = np.eye(3)[None]
        transforms = {
            "hand_l": (basis, np.zeros((1, 3)), np.zeros(3)),
            "index_01_l": (basis, np.array([[0., .2, 0.]]), np.zeros(3)),
        }
        np.testing.assert_allclose(rig_pose.skin_hand(mesh, transforms), [[[1., .1, 0.], [0., 0., 1.]]])
