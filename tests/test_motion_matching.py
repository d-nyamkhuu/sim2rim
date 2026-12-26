"""Exercise selection and retargeting on a fresh directed 120 Hz possession."""

import json
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path

import numpy as np

from sim2rim import scorecard
from sim2rim.core.geom import unit
from sim2rim.core.skeleton import BONES, JOINTS, J
from sim2rim.sim.matching import apply_matching, catalog_digest
from sim2rim.sim.replay import record
from tools.motion_catalog import build


class MatchingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        cls.root = Path(temp.name)
        build(cls.root)
        cls.play = record(
            duration=6, seed=1, start="horns_split", outcomes=["make_layup"], required_event="made:layup", max_event_attempts=1
        )
        cls.original = np.stack([f["joints"] for f in cls.play.frames])
        cls.frames = deepcopy(cls.play.frames)
        cls.events = deepcopy(cls.play.events)
        cls.info = apply_matching(cls.frames, cls.events, cls.play.people, cls.root)
        cls.matched = np.stack([f["joints"] for f in cls.frames])

    def test_layup_and_contest(self):
        json.dumps(self.info, allow_nan=False)
        self.assertEqual(self.info["clips_indexed"], 176)
        shots = {selection["action"]: selection for selection in self.info["selections"]}
        action = shots["layup"]
        self.assertEqual(action["release"], 498)
        self.assertEqual([c["role"] for c in action["clips"]], ["approach", "approach", "transition", "finish"])
        self.assertIn(action["clips"][2]["action"], ("catch", "running_catch"))
        self.assertEqual(shots["contest"]["clips"][-1]["action"], "contest")
        finish = action["clips"][-1]
        self.assertEqual(finish["file"], "layup.npz")
        for key, target in (("plant", [424, 40]), ("takeoff", [476, 70]), ("release", [498, 94]), ("landing", [557, 130])):
            self.assertEqual(finish["anchors"][key], target)
        # Flight starts on the release event. The grip meets the surface on
        # that tick and the ball then separates from the hand.
        for tick in (498, 499):
            distance = np.linalg.norm(self.matched[tick, 0, J["r_hand"]] - self.frames[tick]["ball_pos"])
            if tick == 498:
                self.assertAlmostEqual(distance, self.play.court.ball_radius, places=4)
            else:
                self.assertGreater(distance, self.play.court.ball_radius)
        comparison = self.info["comparison"]
        self.assertGreater(comparison["procedural"]["max_hand_error_m"], 0.045)
        self.assertLess(comparison["matched"]["max_hand_error_m"], 0.002)
        self.assertLess(comparison["matched"]["max_joint_step_m"], 0.15)
        self.assertEqual(comparison["matched"]["max_foot_slide_mps"], comparison["procedural"]["max_foot_slide_mps"])
        self.assertGreater(comparison["whole_play"]["held_ticks"], comparison["held_ticks"])
        self.assertGreater(comparison["whole_play"]["matched_max_hand_error_m"], comparison["matched"]["max_hand_error_m"])
        self.assertGreater(comparison["mean_joint_change_m"], 0.01)
        self.assertGreater(np.linalg.norm(self.matched[330, 0] - self.original[330, 0]), 0.05)
        self.assertGreater(np.linalg.norm(self.matched[500, 5] - self.original[500, 5]), 0.05)

    def test_world_and_anatomy(self):
        self.assertEqual(self.play.events, self.events)
        for key in ("pos", "vel", "yaw", "ball_pos", "ball_vel", "ball_quat", "foot_contact", "airborne", "action", "loco", "score"):
            np.testing.assert_array_equal([f[key] for f in self.frames], [f[key] for f in self.play.frames])
        np.testing.assert_array_equal(self.original[:, :, J["pelvis"]], self.matched[:, :, J["pelvis"]])
        self.assertTrue(np.isfinite(self.matched).all())

        def lengths(joints, a, b):
            return np.linalg.norm(joints[:, :, J[a]] - joints[:, :, J[b]], axis=-1)

        for a, b in BONES:
            np.testing.assert_allclose(lengths(self.original, a, b), lengths(self.matched, a, b), atol=3e-6)
        contacts = np.stack([f["foot_contact"] for f in self.frames])
        for col, side in enumerate("lr"):
            parts = [J[f"{side}_{k}"] for k in ("ankle", "heel", "toe")]
            planted = contacts[:, :, col]
            np.testing.assert_array_equal(self.matched[planted][:, parts], self.original[planted][:, parts])

    def test_grip_and_recovery(self):
        # The nearest pad can touch with a large gap underneath the palm.
        # Check each hand independently, including the shooting side.
        heights = [person["height"] for person in self.play.people]
        events = [dict(event, frame=event["tick"]) for event in self.events]
        _, arms, palms = scorecard.frame_metrics(self.frames, 120, heights, events, self.play.court.ball_radius)
        gaps = palms[438:498, 0, :, scorecard.PALM.index("gap")]
        self.assertTrue(np.all(np.nanmedian(gaps, axis=0) < 4))
        self.assertLess(np.max(arms[438:498, 0, :, scorecard.ARM.index("hand_bend")]), 85)

        def drop(poses):
            neck = poses[:, 0, J["neck"]]
            up = unit(neck - poses[:, 0, J["chest"]])
            shoulders = poses[:, 0, [J["l_shoulder"], J["r_shoulder"]]]
            return ((neck[:, None] - shoulders) * up[:, None]).sum(-1)

        np.testing.assert_allclose(drop(self.matched), drop(self.original), atol=3e-6)
        # Beyond the release, make room for flexion on shorter rigged arms.
        pose = self.matched[510:520, 0]
        arm = np.linalg.norm(pose[:, J["r_wrist"]] - pose[:, J["r_shoulder"]], axis=-1)
        self.assertLess(arm.max(), 0.30 * heights[0])

    def test_reflection_and_cut(self):
        frames, people = deepcopy(self.play.frames), deepcopy(self.play.people)
        cut = 390
        frames[cut]["cut"] = True
        people[0]["left_handed"] = True
        swap = [J[("l" if n[0] == "r" else "r") + n[1:]] if n.startswith(("l_", "r_")) else J[n] for n in JOINTS]
        for frame in frames:
            frame["joints"] = frame["joints"][:, swap] * [1, -1, 1]
            frame["ball_pos"][1] *= -1
            frame["foot_contact"] = frame["foot_contact"][:, ::-1]
            frame["yaw"] *= -1
        original = np.stack([f["joints"] for f in frames[:cut]])
        info = apply_matching(frames, self.events, people, str(self.root / "manifest.json"))
        np.testing.assert_array_equal(original, [f["joints"] for f in frames[:cut]])
        shot = next(s for s in info["selections"] if s["action"] == "layup")
        self.assertEqual(shot["clips"][-1]["file"], "layup_mirrored.npz")
        self.assertLess(info["comparison"]["matched"]["max_hand_error_m"], 0.002)

    def test_interrupted_windup_and_cache_identity(self):
        frames = deepcopy(self.play.frames[:490])
        info = apply_matching(frames, [], self.play.people, self.root)
        self.assertFalse(any(s["action"] == "layup" for s in info["selections"]))
        np.testing.assert_array_equal([f["joints"][0] for f in frames], self.original[:490, 0])
        self.assertEqual(self.info["catalog_sha256"], catalog_digest(str(self.root)))
        name = self.root / "layup.npz"
        original = name.read_bytes()
        try:
            name.write_bytes(original + b"edit")
            self.assertNotEqual(self.info["catalog_sha256"], catalog_digest(self.root))
        finally:
            name.write_bytes(original)
