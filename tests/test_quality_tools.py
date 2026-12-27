"""Offline batch metrics and optional local reference tracks."""

import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import numpy as np

from tools.motion_catalog import sample
from tools.realism import rom_check, scorecard


class QualityTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.args = ["--workers", "1", "--seeds", "1", "--dur", "0.5", "--starts", "halfcourt", "--out", str(self.root / "report")]

    def test_batch_and_comparison(self):
        with redirect_stdout(io.StringIO()), patch.object(rom_check, "available", return_value=False):
            scorecard.main(self.args)
            summary = json.loads((self.root / "report.json").read_text())
            self.assertFalse(summary["rom"])
            self.assertEqual(summary["ok"], 1)
            actions = summary["actions"]
            self.assertGreater(len(actions), 1)
            self.assertAlmostEqual(sum(s["share"] for s in actions.values()), 1)
            self.assertEqual(sum(s["frames"] for s in actions.values()), 15 * 13)
            action, other = list(actions)[:2]
            actions[action]["flip_rate"] = 999.0
            previous = self.root / "before.json"
            previous.write_text(json.dumps(summary))
            scorecard.main([*self.args, "--compare", str(previous), "--only", action])
            report = (self.root / "report.md").read_text()
            self.assertIn("999→", report)
            self.assertNotIn(f"| {other} |", report)
            self.assertIn("ROM gates skipped", report)
            self.assertIn(other, json.loads((self.root / "report.json").read_text())["actions"])

    def test_raised_thigh_uses_matching_abduction_cell(self):
        angle = np.radians(110)
        thigh = np.array([np.sin(angle), -0.04, -np.cos(angle)])
        thigh /= np.linalg.norm(thigh)
        poses = np.tile(np.r_[thigh, [0, 0, -1]], (160, 1))
        angles = rom_check.readable("leg", poses)
        np.testing.assert_allclose(angles["hip_flex"], 110)
        self.assertTrue(np.all(np.abs(angles["hip_abd"]) < 3))
        cones = rom_check.build_cones({"leg": poses})
        excess = rom_check.cone_excess(cones, "leg", poses)
        np.testing.assert_allclose(excess["knee"], 0)

    def test_bilateral_flags_count_side_frames(self):
        counts = {"_frames": 10, "arm.elbow": 20, "leg.pose": 10, "neck.yaw": 10, "trunk.twist": 5}
        self.assertEqual(rom_check.flag_rate(counts, "arm.elbow"), 1)
        self.assertEqual(rom_check.flag_rate(counts, "leg.pose"), 0.5)
        self.assertEqual(rom_check.flag_rate(counts, "neck.yaw"), 1)
        self.assertEqual(rom_check.flag_rate(counts, "trunk.twist"), 0.5)

    def test_optional_envelope(self):
        clips = self.root / "clips"
        clips.mkdir()
        for action in ("dunk", "stepback", "layup", "dribble", "clap", "walk"):
            data, _ = sample(action)
            np.savez(clips / f"{action}.npz", joints=data["joints"])
        path = self.root / "reference.npz"
        with redirect_stdout(io.StringIO()):
            rom_check.build(clips, output=path)
            scorecard.main([*self.args, "--reference", str(path)])
        summary = json.loads((self.root / "report.json").read_text())
        self.assertTrue(summary["rom"])
        self.assertTrue(all(row["rom_pose_out"] is not None for row in summary["actions"].values()))
        tracks = sample("layup")[0]["joints"][:, None]
        env = rom_check.Envelope(path)
        self.assertLess(np.max(rom_check.frame_scores(env, tracks)["pose"]), 1e-4)
        np.savez(self.root / "gt.npz", joints=tracks)
        flags = rom_check.clip_flags(self.root, self.root / "flags.json", env)
        self.assertEqual(flags, json.loads((self.root / "flags.json").read_text()))
        with self.assertRaisesRegex(ValueError, "Frame endpoints"):
            rom_check.check_clip(self.root, frames=(-1, 10), reference=path)


class PairedProbes(unittest.TestCase):
    def test_offball_only_tracks_controlled_ticks(self):
        from tools.realism.off_ball import compare

        report = compare([1], duration=1)
        for mode in ("directed", "autonomous"):
            metrics = report["means"][mode]
            self.assertGreater(metrics["controlled_ticks"], 0)
            self.assertLessEqual(metrics["controlled_ticks"], 120)
            self.assertGreater(metrics["nearest_teammate_m"], 0)
            self.assertGreaterEqual(metrics["open_fraction"], 0)
            self.assertLessEqual(metrics["open_fraction"], 1)
        self.assertNotEqual(report["means"]["directed"], report["means"]["autonomous"])

    def test_layup_requires_unchanged_ball_and_event_timing(self):
        from copy import deepcopy
        from types import SimpleNamespace

        from tools.realism.review_layup import verify

        event = {"tick": 10, "type": "shot", "player": 2, "other": None, "team": 0, "attrs": {"kind": "layup"}}
        frame = {"ball_pos": [1, 2, 3], "ball_vel": [2, 3, 4], "ball_quat": [0, 0, 0, 1], "ball_holder": 2}
        play = SimpleNamespace(events=[event], frames=[frame], metadata={"matching": {"selections": [1]}})
        baseline = deepcopy(play)
        baseline.events[0]["attrs"]["closest_defender_dist_m"] = 1.2
        self.assertEqual(verify(play, baseline), 2)
        baseline.frames[0]["ball_pos"][0] += 1
        with self.assertRaises(AssertionError):
            verify(play, baseline)
        baseline.events[0]["tick"] += 1
        with self.assertRaisesRegex(ValueError, "event timing"):
            verify(play, baseline)
