"""Contract between the standalone motion library, simulator vocabulary and physical events."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from sim2rim.core.geom import G, unit
from sim2rim.core.skeleton import BONES, JOINTS, J
from sim2rim.export.master import ACTION_MAP, MOVE_LABELS
from sim2rim.sim.motion import A
from tools.motion_catalog import ACTIONS, BODY, FPS, LOCOMOTION, RADIUS, build


class CatalogTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(folder.cleanup)
        root = Path(folder.name)
        with (
            patch("sim2rim.sim.mocap.get_library", side_effect=AssertionError("external motion requested")),
            patch("sim2rim.sim.action_capture.library", side_effect=AssertionError("external action requested")),
        ):
            build(root)
        cls.index = json.loads((root / "manifest.json").read_text())
        cls.clips = {}
        cls.events = {}
        for entry in cls.index["clips"]:
            name = entry["action"]
            with np.load(root / entry["file"], allow_pickle=False) as clip:
                cls.clips[name, entry["mirrored"]] = dict(clip)
            cls.events[name] = entry["events"]

    def test_registry_and_distinct_clips(self):
        self.assertEqual(set(ACTION_MAP), set(A))
        self.assertEqual(MOVE_LABELS, LOCOMOTION)
        self.assertTrue({"sit", "sit_fwd", "sit_arms", "stand", "stand_clap"}.issubset(ACTIONS))
        self.assertEqual(set(A), set(self.index["registered_actions"]))
        self.assertTrue(set(A).union(LOCOMOTION).issubset(ACTIONS))
        self.assertEqual(len(self.clips), 2 * len(ACTIONS))
        seen = set()
        for (action, mirrored), clip in self.clips.items():
            self.assertEqual(str(clip["action"]), action)
            self.assertEqual(bool(clip["mirrored"]), mirrored)
            self.assertEqual(clip["joint_names"].tolist(), JOINTS)
            self.assertEqual(clip["source"], "synthetic")
            self.assertEqual(int(clip["fps"]), FPS)
            j = clip["joints"]
            self.assertEqual(j.shape, (len(clip["time_s"]), 29, 3))
            np.testing.assert_allclose(clip["time_s"], np.arange(len(j)) / FPS)
            if not mirrored:
                seen.add(j.round(5).tobytes())
        self.assertEqual(len(seen), len(ACTIONS))

    def test_mirror_and_kinematics(self):
        sides = {"l": "r", "r": "l"}
        swap = [J[sides[key[0]] + key[1:]] if key.startswith(("l_", "r_")) else J[key] for key in JOINTS]
        for name in ACTIONS:
            clip = self.clips[name, False]
            other = self.clips[name, True]
            with self.subTest(action=name):
                for field in ("hand_contact", "foot_contact"):
                    np.testing.assert_array_equal(clip[field], other[field][:, ::-1])
                for field in ("ball_pos", "rim_center"):
                    if field in clip:
                        np.testing.assert_allclose(other[field], clip[field] * [1, -1, 1])
                j = clip["joints"]
                np.testing.assert_allclose(other["joints"], j[:, swap] * [1, -1, 1])
                self.assertTrue(np.isfinite(j).all())
                self.assertGreaterEqual(j[:, :, 2].min(), 0)
                self.assertLess(np.linalg.norm(np.diff(j, axis=0), axis=-1).max() * FPS, 15.0)
                for a, b in BONES:
                    l = np.linalg.norm(j[:, J[a]] - j[:, J[b]], axis=-1)
                    self.assertLess(np.ptp(l), 1.0e-6)
                ankle, elbow, wrist, hand = [j[:, [J["l_" + part], J["r_" + part]]] for part in ("ankle", "elbow", "wrist", "hand")]
                feet = clip["foot_contact"]
                np.testing.assert_allclose(ankle[feet, 2], BODY.ankle_h, atol=1.0e-6)
                np.testing.assert_allclose(np.diff(ankle, axis=0)[feet[1:] & feet[:-1]], 0, atol=1.0e-6)
                self.assertGreater((unit(wrist - elbow) * unit(hand - wrist)).sum(-1).min(), np.cos(np.deg2rad(80)))
                if "ball_pos" in clip:
                    ball = clip["ball_pos"]
                    self.assertGreaterEqual(ball[:, 2].min(), RADIUS - 1.0e-6)
                    gap = np.linalg.norm(hand - ball[:, None], axis=-1) - RADIUS
                    self.assertTrue(clip["hand_contact"].any())
                    np.testing.assert_allclose(gap[clip["hand_contact"]], 0, atol=1.0e-6)
                    for start, end in [(elbow, wrist), (wrist, hand)]:
                        vec = end - start
                        u = np.clip(((ball[:, None] - start) * vec).sum(-1) / (vec * vec).sum(-1), 0, 1)
                        dist = np.linalg.norm(start + u[:, :, None] * vec - ball[:, None], axis=-1)
                        self.assertGreaterEqual(dist.min(), RADIUS - 1.0e-6)

    def test_event_alignment(self):
        for name, events in self.events.items():
            d = self.clips[name, False]
            with self.subTest(action=name):
                if name in A:
                    if A[name].release is not None:
                        self.assertIn("release", events)
                    if A[name].catch is not None:
                        self.assertTrue({"contact", "catch"}.intersection(events))
                flags = d["hand_contact"]
                for event, tick in events.items():
                    self.assertTrue(0 <= tick < len(flags))
                    if event in ("contact", "catch", "release"):
                        self.assertTrue(flags[tick].any())
                    if event == "release":
                        self.assertFalse(flags[tick + 1 :].any())
                    if event.startswith("bounce"):
                        self.assertAlmostEqual(d["ball_pos"][tick, 2], RADIUS)
                    if event.startswith("push_"):
                        i = event.split("_")[1]
                        end = events["receive_" + i]
                        bounce = events["bounce_" + i]
                        path = d["ball_pos"]
                        self.assertFalse(flags[tick + 1 : end].any())
                        for a, b in ((tick, bounce), (bounce, end)):
                            accel = np.diff(path[a : b + 1], n=2, axis=0) * FPS**2
                            np.testing.assert_allclose(accel + [0, 0, G], 0, atol=1.0e-6)
                if "takeoff" in events:
                    a, b = events["takeoff"], events["landing"]
                    self.assertFalse(d["foot_contact"][a + 1 : b].any())
                    accel = np.diff(d["joints"][a : b + 1, J["pelvis"]], n=2, axis=0) * FPS**2
                    np.testing.assert_allclose(accel + [0, 0, G], 0, atol=1.0e-6)
                if "rim_center" in d:
                    path = d["ball_pos"][events["release"] :]
                    target = d["rim_center"]
                    self.assertGreater(path[0, 2], target[2] + RADIUS)
                    hit = np.flatnonzero(path[:, 2] < target[2])[0]
                    self.assertLess(np.linalg.norm(path[hit, :2] - target[:2]), 0.10)
