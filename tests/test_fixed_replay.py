"""Fixed-clock possession replay retains events and samples across video rates."""

import math
import tempfile
import unittest
from pathlib import Path

import numpy as np

from sim2rim.sim.replay import Replay, record


class FixedReplayTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.replay = record(
            duration=4,
            seed=1,
            start="stepback_three",
            required_event="shot",
            max_event_attempts=1,
        )
        cls.rates = (24, 30, 60, 29.97)
        cls.samples = {fps: cls.replay.sample(fps) for fps in cls.rates}

    def assertReplayValueEqual(self, actual, expected):
        """Handle arrays and the JSON equivalents of tuples without weakening values."""
        if isinstance(actual, dict) and isinstance(expected, dict):
            self.assertEqual(set(actual), set(expected))
            for key in actual:
                with self.subTest(field=key):
                    self.assertReplayValueEqual(actual[key], expected[key])
        elif isinstance(actual, np.ndarray) or isinstance(expected, np.ndarray):
            np.testing.assert_array_equal(actual, expected)
        elif isinstance(actual, (list, tuple)) and isinstance(expected, (list, tuple)):
            self.assertEqual(len(actual), len(expected))
            for a, b in zip(actual, expected):
                self.assertReplayValueEqual(a, b)
        else:
            self.assertEqual(actual, expected)

    def test_stepback_event_ticks_survive_output_rate_changes(self):
        reference = self.samples[60]
        reference_events = [{k: v for k, v in e.items() if k != "frame"} for e in reference["events"]]
        self.assertTrue(any(e["type"] == "shot" for e in reference_events))
        self.assertTrue(any(e["type"] == "stepback" for e in reference_events))
        self.assertTrue(any(e["type"] == "made" for e in reference_events))
        for fps, sampled in self.samples.items():
            with self.subTest(fps=fps):
                self.assertEqual(sampled["fps"], fps)
                self.assertEqual(len(sampled["frames"]), math.ceil(4 * fps))
                events = [{k: v for k, v in e.items() if k != "frame"} for e in sampled["events"]]
                self.assertReplayValueEqual(events, reference_events)
                for event in sampled["events"]:
                    self.assertIsInstance(event["tick"], (int, np.integer))
                    self.assertEqual(event["t"], event["tick"] / 120)
                    expected_frame = min(len(sampled["frames"]) - 1, math.ceil(event["t"] * fps - 1e-9))
                    self.assertEqual(event["frame"], expected_frame)
                selection = sampled["selection"]
                self.assertEqual(selection["initial_seed"], 1)
                self.assertEqual(selection["simulation_seed"], 1)
                self.assertEqual(selection["attempts"], 1)
                shot = next(e for e in sampled["events"] if e["type"] == "shot")
                self.assertEqual(selection["frame"], shot["frame"])

    def test_common_times_have_identical_world_state(self):
        # All three rates sample 1/6-second boundaries exactly. Their possession,
        # poses and ball path must come from the same solved tick timeline.
        for boundary in range(24):
            frames = [self.samples[fps]["frames"][boundary * fps // 6] for fps in (24, 30, 60)]
            for frame in frames:
                self.assertAlmostEqual(frame["t"], boundary / 6, places=12)
            for frame in frames[1:]:
                for field in ("joints", "pos", "vel", "yaw", "ball_pos", "ball_vel", "ball_quat"):
                    with self.subTest(time=boundary / 6, field=field):
                        np.testing.assert_allclose(frame[field], frames[0][field], rtol=0, atol=1e-6)
                for field in (
                    "action",
                    "loco",
                    "ball_holder",
                    "ball_state",
                    "score",
                    "possession",
                    "foot_contact",
                ):
                    self.assertReplayValueEqual(frame[field], frames[0][field])

    def test_fractional_rate_timestamps_are_actual_sample_times(self):
        sampled = self.samples[29.97]
        times = np.array([f["t"] for f in sampled["frames"]])
        np.testing.assert_allclose(times, np.arange(len(times)) / 29.97, rtol=0, atol=1e-12)
        self.assertTrue(np.all(np.diff(times) > 0))
        self.assertLess(times[-1], 4)
        for frame in sampled["frames"]:
            for key in ("joints", "ball_pos", "ball_vel", "ball_quat"):
                self.assertTrue(np.isfinite(frame[key]).all(), key)
            self.assertAlmostEqual(np.linalg.norm(frame["ball_quat"]), 1, places=5)

    def test_saved_replay_preserves_frames_events_and_selection(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "possession.npz"
            self.replay.save(path)
            self.assertTrue(path.is_file())
            restored = Replay.load(path)
            for fps in (24, 29.97):
                with self.subTest(fps=fps):
                    sampled = restored.sample(fps)
                    self.assertIsNone(sampled.get("game"))
                    for field in ("frames", "events", "selection", "fps"):
                        self.assertReplayValueEqual(sampled[field], self.samples[fps][field])


if __name__ == "__main__":
    unittest.main()
