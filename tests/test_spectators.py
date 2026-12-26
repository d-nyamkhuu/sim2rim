"""Validate the shipped spectator library without loading Blender or MPFB."""

import hashlib
import os
import tempfile
import unittest
from collections import deque
from pathlib import Path
from unittest.mock import patch

import numpy as np

from sim2rim.core.paths import ROOT, spectator_files
from sim2rim.render.crowd_motion import gestures, responses, sight_angles
from sim2rim.render.seating import choose_spectator

CROWD = Path(ROOT, "assets", "crowd")


class SpectatorTests(unittest.TestCase):
    def test_neighbor_choices_are_seeded_and_handle_sparse_libraries(self):
        def row(size, seed):
            models = [{"id": i, "crowd_pose": f"sit{i % 3}"} for i in range(size)]
            rng = np.random.default_rng(seed)
            recent = deque(maxlen=4)
            return [choose_spectator(models, [], "sit", 0, recent, rng)["id"] for _ in range(100)]

        for count in (1, 2, 3, 4, 5, 12):
            with self.subTest(count=count):
                picks = row(count, 13)
                self.assertEqual(picks, row(count, 13))
                self.assertEqual(set(picks), set(range(count)))
                for i, pick in enumerate(picks):
                    self.assertNotIn(pick, picks[max(0, i - min(4, count - 1)):i])

    def test_two_detail_levels_keep_poses_and_contacts(self):
        poses = set()
        files = sorted(CROWD.glob("c1_*.npz"))
        self.assertEqual(len(files), 60)
        for path in files:
            with self.subTest(path=path.name), np.load(path) as data:
                pose = str(data["pose"])
                poses.add(pose)
                for prefix in ("", "far_"):
                    v, f, c, mask = (data[prefix + k] for k in "VFCM")
                    self.assertTrue(np.isfinite(v).all())
                    self.assertEqual(f.shape[1], 3)
                    self.assertTrue(f.min() >= 0 and f.max() < len(v))
                    self.assertEqual(c.shape, (*f.shape, 3))
                    self.assertEqual(mask.shape, (len(f),))
                    self.assertEqual(set(np.unique(mask)), {0, 1})
                    self.assertGreater(v[f[mask == 1], 2].min(), 0.40)
                    self.assertLess(v[f[mask == 1], 2].max(), v[:, 2].max())
                    self.assertAlmostEqual(v[:, 2].min(), 0, places=5)
                    self.assertLess(np.abs(v[:, 1]).max(), 0.27)
                    if pose.startswith("sit"):
                        self.assertAlmostEqual(v[v[:, 0] < 0.135, 2].min(), 0.439, places=4)
                self.assertAlmostEqual(data["V"][:, 2].max(), data["far_V"][:, 2].max(), delta=0.025)
                self.assertGreater(len(data["F"]), 9000)
                self.assertLess(len(data["far_F"]), 3300)
        self.assertTrue({"sit", "sit_lean", "sit_clap", "sit_wave", "stand", "stand_cheer", "stand_clap"} <= poses)

    def test_event_response_respects_team_and_play_boundaries(self):
        events = [dict(frame=0, team=1, type="made"), dict(frame=16, team=0, type="shot_start")]
        rx = responses(48, 24, events, [14])
        self.assertGreater(rx[1, :14].max(), 0.6)
        self.assertTrue(np.all(rx[1, 14:] == 0))
        self.assertTrue(np.all(rx[0, :16] == 0))
        self.assertAlmostEqual(rx[0].max(), 0.50, delta=0.01)

    def test_head_turns_follow_the_ball_in_seat_space(self):
        ball = np.array([[1., 5, 1.22], [-1., 5, 3.1]])
        yaw, elevation = sight_angles(ball, (0, 0, 0), np.pi / 2, True)
        self.assertLess(yaw[0], 0)
        self.assertGreater(yaw[1], 0)
        self.assertAlmostEqual(elevation[0], 0)
        self.assertGreater(elevation[1], 0.3)

    def test_reactions_keep_hips_and_shoes_planted(self):
        t = np.arange(48) / 24
        rx = responses(48, 24, [dict(frame=1, team=0, type="made")], [])[0]
        for path in sorted(CROWD.glob("c1_*.npz")):
            with self.subTest(path=path.name), np.load(path) as data:
                v, pose = data["V"], str(data["pose"])
                fixed = v[:, 2] <= (0.60 if pose.startswith("sit") else 0.96)
                keys = list(gestures(v, pose, t, rx, np.random.default_rng(29)))
                self.assertEqual(len(keys), 2 + 2 * int(pose.endswith(("_clap", "_wave", "_cheer"))))
                if len(keys) > 2:
                    self.assertGreater(keys[2][2][0] - keys[2][2][12], 0.60)
                for _, delta, curve in keys:
                    self.assertTrue(np.all(np.abs(curve) <= 1))
                    self.assertTrue(np.all(delta[fixed] == 0))
                    self.assertGreater(np.ptp(curve), 0.1)
                    self.assertGreater(np.max(np.abs(delta)), 0.002)
                other = next(gestures(v, pose, t, rx, np.random.default_rng(30)))
                self.assertFalse(np.array_equal(keys[0][2], other[2]))

    def test_external_crowd_selection(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, SIM2RIM_ASSETS_DIR=tmp):
            self.assertEqual(spectator_files(), tuple(sorted(CROWD.glob("c*.npz"))))
            local = Path(tmp, "crowd")
            local.mkdir()
            for i in range(60):
                (local / f"c1_{i:02}.npz").write_bytes(bytes([i]))
            self.assertEqual(spectator_files(), tuple(sorted(local.glob("c*.npz"))))
            digest = hashlib.sha256(bytes(range(60))).hexdigest()
            with patch("sim2rim.core.paths._LEGACY_CROWD_SHA256", digest), patch("sim2rim.core.paths._LEGACY_CROWD_BYTES", 60):
                self.assertEqual(spectator_files(), tuple(sorted(CROWD.glob("c*.npz"))))
                self.assertEqual((local / "c1_11.npz").read_bytes(), bytes([11]))
                (local / "c1_11.npz").write_bytes(bytes([12]))
                self.assertEqual(spectator_files(), tuple(sorted(local.glob("c*.npz"))))
