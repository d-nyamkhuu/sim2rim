"""Analytical fixture checks for the rendered-rig review tools."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

from tools.realism import ball_mesh_check, bone_audit, mesh_collisions, pelvis_tilt, rom_check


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

    def test_rom_uses_recorded_player_ids(self):
        with tempfile.TemporaryDirectory() as tmp:
            tracks = np.zeros((3, 2, 29, 3))
            tracks[:, 1, :, 2] = 1.5
            np.savez(Path(tmp) / "gt.npz", joints=tracks, track_ids=[9, 3])
            with patch.object(rom_check, "Envelope"), patch.object(rom_check, "flags", return_value=([], {})) as flags:
                rom_check.check_clip(tmp, pids=[3])
                np.testing.assert_equal(flags.call_args.args[1], tracks[:, 1])
                with self.assertRaisesRegex(ValueError, "player id"):
                    rom_check.check_clip(tmp, pids=[0])

    def test_pitch_is_independent_of_translation_and_yaw(self):
        points = np.random.default_rng(1).normal(size=(120, 3))
        for pitch in (-25, 10):
            matrix = Rotation.from_euler("ZX", [40, pitch], degrees=True).as_matrix()
            posed = points @ matrix.T + [20, 13, 2]
            self.assertAlmostEqual(pelvis_tilt.pitch_of(pelvis_tilt.kabsch(points, posed)), pitch)


class ContactTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.clip = Path(tmp.name)
        self.bodies = self.clip / "bodies.npz"
        scene = {"n_frames": 3, "world_input_key": "abc", "court": "wnba", "people": [{"pid": 0}, {"pid": 1}]}
        (self.clip / "scene.json").write_text(json.dumps(scene))
        np.savez(self.clip / "gt.npz", ball_pos=np.zeros((3, 3)))
        cube = np.indices((3, 3, 3)).reshape(3, -1).T * 0.05 + np.array([2.95, -0.05, -0.05])
        self.archive = {
            "world_input_key": "abc",
            "frames": [0],
            "p0_dom": [0, 0],
            "p0_bones": ["hand_r"],
            "p0_f0": [[0.11, 0, 0], [3, 0, 0]],
            "p1_dom": np.zeros(len(cube)),
            "p1_bones": ["calf_l"],
            "p1_f0": cube,
        }
        np.savez(self.bodies, **self.archive)

    def test_ball_radius_and_other_body_depth(self):
        (row,) = ball_mesh_check.check(self.clip, self.bodies)
        self.assertEqual(row[:4], (0, 0, "r", "hand"))
        self.assertAlmostEqual(row[4], 0.0055)
        self.assertFalse(list(ball_mesh_check.check(self.clip, self.bodies, radius=0.11)))
        (hit,) = mesh_collisions.check(self.clip, self.bodies)
        self.assertEqual(hit[:5], (0, 0, "hand_r", "calf_l", 1))
        self.assertAlmostEqual(hit[-1], 0.046)
        self.assertEqual(mesh_collisions.check(self.clip, self.bodies, min_cm=5), [])

    def test_reject_wrong_world(self):
        self.archive["world_input_key"] = "different"
        np.savez(self.bodies, **self.archive)
        with self.assertRaisesRegex(ValueError, "different world"):
            mesh_collisions.check(self.clip, self.bodies)

    def test_hand_rotation_excludes_stretch(self):
        stretch = np.diag([1, 1.3, 1])
        yaw = Rotation.from_euler("Z", 45, degrees=True).as_matrix()
        bend = Rotation.from_euler("Y", 40, degrees=True).as_matrix()
        np.savez(
            self.bodies,
            frames=[0, 1],
            p0_posebones=["hand_r", "lowerarm_r"],
            p0_bonemat_f0=[stretch, stretch],
            p0_bonemat_f1=[yaw @ bend @ stretch, yaw @ stretch],
        )
        frames, steps = ball_mesh_check.hand_steps(self.bodies, 0, "r")
        self.assertEqual(frames, [1])
        np.testing.assert_allclose(steps, [40])

    def test_sparse_twist_flags_preserve_sample_gaps(self):
        names = ["upperarm_r", "lowerarm_r", "hand_r", "index_01_r", "pinky_01_r"]
        heads = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [1.1, 1, 0], [1, 1, 0]], float)[:, None, :]
        np.savez(self.bodies, frames=[0, 2], p0_posebones=names, p0_bonepos_f0=heads, p0_bonepos_f2=heads)
        rows = rom_check.rig_flags(self.bodies)
        self.assertEqual([(r["start"], r["end"]) for r in rows], [(0, 0), (2, 2)])
        self.assertFalse(rom_check.rig_flags(self.bodies, window=(1, 1)))
