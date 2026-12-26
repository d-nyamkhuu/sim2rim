"""Checks for the independent, hand-authored motion library."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from sim2rim.core.court import get_court
from sim2rim.core.geom import G, unit
from sim2rim.core.skeleton import BONES, JOINTS, J
from tools.build_synthetic_motion import ACTIONS, BODY, FPS, build, mirror


class SyntheticMotionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(folder.cleanup)
        out = Path(folder.name)
        build(out)
        cls.clips = {}
        cls.events = {}
        manifest = json.loads((out / "manifest.json").read_text())
        for entry in manifest["clips"]:
            with np.load(out / entry["file"], allow_pickle=False) as data:
                cls.clips[entry["action"], entry["mirrored"]] = dict(data)
            cls.events[entry["action"]] = entry["events"]

    def test_format_and_mirroring(self):
        self.assertEqual(len(self.clips), 2 * len(ACTIONS))
        for action in ACTIONS:
            clip = self.clips[action, False]
            self.assertEqual(clip["source"], "synthetic")
            j = clip["joints"]
            self.assertEqual(j.shape[1:], (29, 3))
            self.assertTrue(np.isfinite(j).all())
            self.assertEqual(clip["joint_names"].tolist(), JOINTS)
            np.testing.assert_allclose(clip["time_s"], np.arange(len(j)) / FPS)
            other = self.clips[action, True]
            np.testing.assert_allclose(other["joints"][:, J["l_hand"]], j[:, J["r_hand"]] * [1, -1, 1])
            flipped = mirror(other)
            for key in ("joints", "hand_contact", "foot_contact", "ball_pos"):
                if key in clip:
                    np.testing.assert_array_equal(flipped[key], clip[key])

    def test_bones_and_planted_feet(self):
        for key, clip in self.clips.items():
            with self.subTest(clip=key):
                j = clip["joints"]
                for a, b in BONES:
                    length = np.linalg.norm(j[:, J[a]] - j[:, J[b]], axis=-1)
                    np.testing.assert_allclose(length, length[0], atol=1e-6)
                feet = j[:, [J["l_ankle"], J["r_ankle"]]]
                planted = clip["foot_contact"]
                np.testing.assert_allclose(feet[planted, 2], BODY.ankle_h, atol=1e-6)
                np.testing.assert_allclose(np.diff(feet, axis=0)[planted[1:] & planted[:-1]], 0, atol=1e-6)
                self.assertGreaterEqual(feet[..., 2].min(), BODY.ankle_h - 1e-6)

    def test_ball_and_hand_contacts(self):
        for (action, mirrored), clip in self.clips.items():
            with self.subTest(action=action, mirrored=mirrored):
                if action == "defensive_slide":
                    self.assertNotIn("ball_pos", clip)
                    self.assertFalse(clip["hand_contact"].any())
                    continue
                ball, radius = clip["ball_pos"], clip["ball_radius"]
                hands = clip["joints"][:, [J["l_hand"], J["r_hand"]]]
                gap = np.linalg.norm(hands - ball[:, None], axis=-1) - radius
                self.assertGreaterEqual(gap.min(), -1e-6)
                np.testing.assert_allclose(gap[clip["hand_contact"]], 0, atol=1e-6)
                self.assertGreaterEqual(ball[:, 2].min(), radius - 1e-6)
                for event, frame in self.events[action].items():
                    if event.startswith("bounce"):
                        self.assertAlmostEqual(ball[frame, 2], radius)
                    if event == "release":
                        self.assertTrue(clip["hand_contact"][frame].any())
                        self.assertFalse(clip["hand_contact"][frame + 1 :].any())
                        end = self.events[action].get("bounce", len(ball) - 1)
                        accel = np.diff(ball[frame : end + 1], n=2, axis=0) * FPS**2
                        np.testing.assert_allclose(accel[:, :2], 0, atol=1e-7)
                        np.testing.assert_allclose(accel[:, 2], -G, atol=1e-7)

    def test_shot_trajectories_and_landings(self):
        rim_height = get_court("nba").rim_height
        for action in ("set_shot", "jump_shot", "layup"):
            clip = self.clips[action, False]
            events = self.events[action]
            released = clip["ball_pos"][events["release"] :]
            self.assertGreater(released[:, 2].max() - clip["ball_radius"], rim_height)
            self.assertLess(events["guide_off"], events["release"])
            if action == "set_shot":
                self.assertTrue(clip["foot_contact"].all())
                continue
            start, end = events["takeoff"], events["landing"]
            self.assertFalse(clip["foot_contact"][start + 1 : end].any())
            self.assertEqual(clip["foot_contact"][end].sum(), 1)
            pelvis = clip["joints"][start : end + 1, J["pelvis"]]
            accel = np.diff(pelvis, n=2, axis=0) * FPS**2
            np.testing.assert_allclose(accel[:, :2], 0, atol=1e-7)
            np.testing.assert_allclose(accel[:, 2], -G, atol=1e-7)
            travel = pelvis[-1, 0] - pelvis[0, 0]
            if action == "jump_shot":
                self.assertLess(travel, -0.1)
                self.assertLess(events["release"] - start, 0.15 * FPS)
            else:
                self.assertGreater(travel, 1.0)

    def test_weight_transfer_and_catch(self):
        for action in ("chest_pass", "bounce_pass"):
            clip = self.clips[action, False]
            events = self.events[action]
            plant = events["step_plant"]
            self.assertLess(plant, events["release"])
            self.assertFalse(clip["foot_contact"][plant - 1, 0])
            self.assertTrue(clip["foot_contact"][plant, 0])
            self.assertGreater(clip["joints"][plant, J["l_ankle"], 0] - clip["joints"][0, J["l_ankle"], 0], 0.3)
        clip = self.clips["catch", False]
        events = self.events["catch"]
        self.assertGreater(clip["ball_pos"][events["catch"], 2], 1.75)
        self.assertLess(clip["ball_pos"][events["gather"], 2], 1.2)
        self.assertLess(events["catch"], events["step_plant"])
        self.assertLess(events["step_plant"], events["gather"])

    def test_wrist_and_foot_limits(self):
        for key, clip in self.clips.items():
            with self.subTest(clip=key):
                j = clip["joints"]
                elbow, wrist, hand = (j[:, [J["l_" + part], J["r_" + part]]] for part in ("elbow", "wrist", "hand"))
                alignment = (unit(wrist - elbow) * unit(hand - wrist)).sum(axis=-1)
                self.assertGreater(alignment.min(), np.cos(np.deg2rad(80)))
                self.assertGreaterEqual(j[:, [J["l_toe"], J["r_toe"], J["l_heel"], J["r_heel"]], 2].min(), 0)
                self.assertTrue((j[:, J["l_ankle"], 1] > j[:, J["r_ankle"], 1]).all())

    def test_dribble_flights(self):
        for action in ("pound_dribble", "crossover"):
            clip, events = self.clips[action, False], self.events[action]
            for i in (1, 2):
                push, bounce, receive = (events[f"{event}_{i}"] for event in ("push", "bounce", "receive"))
                path = clip["ball_pos"][push : receive + 1]
                np.testing.assert_allclose(np.diff(path[:, :2], n=2, axis=0), 0, atol=1e-8)
                for segment in (path[: bounce - push + 1], path[bounce - push :]):
                    np.testing.assert_allclose(np.diff(segment[:, 2], n=2) * FPS**2, -G, atol=1e-7)
                self.assertEqual(clip["hand_contact"][push].argmax() != clip["hand_contact"][receive].argmax(), action == "crossover")
