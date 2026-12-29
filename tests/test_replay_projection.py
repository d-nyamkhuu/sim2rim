"""Boundary conditions for production labels derived from native ticks."""

import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from sim2rim.bridge import simulate
from sim2rim.core.cache import file_digest
from sim2rim.engine import rules
from sim2rim.engine.timeline import HZ
from sim2rim.sim.replay_events import sampled_events
from sim2rim.sim.replay_frames import sampled_frames
from sim2rim.sim.replay_kinematics import velocity


class ReplayProjection(unittest.TestCase):
    def test_velocity_ignores_discontinuities_and_isolated_ticks(self):
        points = np.array([0., 1., 99., 8., 6., 4.], dtype=np.float32)
        measured = velocity(points, cuts=[2, 3])
        self.assertEqual(measured.dtype, points.dtype)
        np.testing.assert_array_equal(measured, np.array([1, 1, 0, -2, -2, -2]) * HZ)

    def test_cut_precedes_simultaneous_events_and_tail_cannot_complete_pass(self):
        replay = rules.simulate("transition", seed=2, duration=0.1)
        replay.meta["cuts"] = [4, 11]
        replay.events = [
            {"tick": 4, "actor": 0, "type": "pass", "target": 2, "kind": "chest"},
            {"tick": 10, "actor": 2, "type": "catch"},
        ]
        sampled = replay.sample(30)
        events = sampled_events(replay, sampled, keep_trailing=True)
        self.assertEqual(
            [(e["type"], e["frame"], e["observed"]) for e in events],
            [("camera_cut", 1, True), ("pass", 1, True), ("catch", 2, False), ("camera_cut", 2, False)],
        )
        self.assertEqual(sampled_events(replay, sampled, keep_trailing=False), events[:2])
        self.assertNotIn("intended_outcome", events[1]["attrs"])
        frames = sampled_frames(replay, sampled, events)
        self.assertEqual([frame["cut"] for frame in frames], [False, True, False])
        self.assertNotEqual(frames[-1]["action"][2], "catch")

    def test_simulation_key_covers_projection_sources(self):
        with tempfile.TemporaryDirectory() as cache:
            def key():
                result = simulate(duration=0.1, warmup=0, cache_dir=cache)
                return result["replay_metadata"]["stage_keys"]["simulation"]

            original = key()
            for module in ("frames", "replay_actions", "replay_events", "replay_frames", "replay_kinematics"):
                def changed(path, module=module):
                    return "changed" if path.name == f"{module}.py" else file_digest(path)

                with self.subTest(module=module), patch("sim2rim.core.cache.file_digest", changed):
                    self.assertNotEqual(key(), original)
