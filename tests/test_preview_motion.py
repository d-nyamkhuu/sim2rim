"""Regression checks for the asset-free Workbench command, without a display."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from tools import preview_motion as preview


class PreviewTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.clip = Path(folder.name)
        self.movie = self.clip / "watch.mp4"
        self.scene = self.clip / "scene.json"
        self.scene.write_text(json.dumps({"fps": 29.97, "court": "wnba"}))
        self.data = dict(
            joints=np.random.default_rng(1).normal(size=(8, 3, 29, 3)),
            ball_pos=np.ones((8, 3)),
            ball_quat=np.tile([1.0, 0.0, 0.0, 0.0], (8, 1)),
        )
        np.savez(self.clip / "gt.npz", **self.data)

    def args(self, extra):
        return [str(self.movie), "--clip", str(self.clip), *extra.split()]

    def read(self, extra=""):
        return preview.load_motion(preview.parser().parse_args(self.args(extra)))

    def test_exact_selected_segment(self):
        actual, court, fps = self.read("--first 3 --frames 2 --actors 2 0")
        self.assertEqual((court.name, fps), ("wnba", 29.97))
        np.testing.assert_array_equal(actual["joints"], self.data["joints"][3:5, [2, 0]])
        for k in ("ball_pos", "ball_quat"):
            np.testing.assert_array_equal(actual[k], self.data[k][3:5])

    def test_bad_windows_actors_and_mixed_settings(self):
        for extra in (
            "--first -1",
            "--frames 0",
            "--first 6 --frames 3",
            "--actors -1",
            "--actors 3",
            "--actors 1 1",
            "--seed 1",
            "--fps 30",
        ):
            with self.subTest(extra=extra), self.assertRaises(ValueError):
                self.read(extra)

    def test_corrupt_samples(self):
        self.data["ball_quat"][4, 2] = np.nan
        np.savez(self.clip / "gt.npz", **self.data)
        with self.assertRaisesRegex(ValueError, "non-finite"):
            self.read()
        self.data["ball_pos"] = self.data["ball_pos"][:-1]
        np.savez(self.clip / "gt.npz", **self.data)
        with self.assertRaisesRegex(ValueError, "synchronized"):
            self.read()

    def test_simulation_without_asset_preparation(self):
        args = preview.parser().parse_args(
            ["out.mp4", "--start", "behind_back_drive", "--duration", "0.25", "--fps", "24", "--actors", "0"]
        )
        data, court, fps = preview.load_motion(args)
        self.assertEqual(data["joints"].shape, (6, 1, 29, 3))
        self.assertEqual((fps, court.name), (24.0, "nba"))
        for view in ("side", "oblique", "wide"):
            target, offset, width = preview.camera(data, court, view, fps)
            self.assertEqual(target.shape, (6, 3))
            self.assertEqual(offset.shape, (3,))
            if view == "wide":
                np.testing.assert_allclose(np.ptp(target, axis=0), 0)
                self.assertGreater(width, 0.0)
            else:
                self.assertIsNone(width)

    def test_wide_contains_high_arc_and_hoop(self):
        data, court, fps = self.read()
        data["joints"][:] = (5.0, 1.0, 1.0)
        data["ball_pos"][:] = [5.0, 1.0, 2.0]
        data["ball_pos"][4] = [10.0, 1.0, 6.0]
        targets, offset, width = preview.camera(data, court, "wide", fps)
        up = np.array([0.0, offset[2], -offset[1]]) / np.linalg.norm(offset)
        self.assertLess(abs(court.backboard_x(1) - targets[0, 0]), width / 2.0)
        self.assertLess((data["ball_pos"][4] - targets[0]) @ up + court.ball_radius, width * 9 / 32.0)

    def test_single_player_clip(self):
        self.data["joints"] = self.data["joints"][:, :1]
        np.savez(self.clip / "gt.npz", **self.data)
        data, _, _ = self.read()
        self.assertEqual(data["joints"].shape, (8, 1, 29, 3))

    @patch("shutil.which", return_value="ffmpeg")
    def test_gap_does_not_replace_existing_movie(self, _):
        self.movie.write_bytes(b"previous preview")
        with patch.object(preview, "render"), patch("subprocess.run") as encode:
            with self.assertRaisesRegex(RuntimeError, "Missing preview frame 1"):
                preview.main(self.args("--frames 2"))
            encode.assert_not_called()
        self.assertEqual(self.movie.read_bytes(), b"previous preview")

    @patch("shutil.which", return_value="ffmpeg")
    def test_failed_encode_preserves_last_preview(self, _):
        def fake_render(*args):
            (args[-1] / "f0001.jpg").write_bytes(b"mock image")

        self.movie.write_bytes(b"previous preview")
        with patch.object(preview, "render", side_effect=fake_render), patch("subprocess.run", side_effect=OSError("failed encode")):
            with self.assertRaisesRegex(OSError, "failed encode"):
                preview.main(self.args("--frames 1"))
        self.assertEqual(self.movie.read_bytes(), b"previous preview")
        self.assertFalse(list(self.clip.glob(".preview-*")))
