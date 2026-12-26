"""Regression checks for pose review, independent of rendering or asset packs."""

import csv
import json
import unittest
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np

if not (find_spec("scipy") and find_spec("trimesh")):
    raise unittest.SkipTest("requires the production extra")

from tools.realism import pose_audit as audit
from tools.realism.audit_report import classify


class TestPoseAudit(unittest.TestCase):
    def test_report_deduplicates_sides_rules_and_players(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "measures").mkdir()
            (root / "models.txt").write_text("body0\nbody1\n")
            cases = [
                {
                    "kind": "recording",
                    "name": "start",
                    "player": i,
                    "frames": 2,
                    "labels": ["run", "idle"],
                }
                for i in (1, 3)
            ]
            (root / "cases.json").write_text(json.dumps(cases))
            keys = list(audit.RULES)
            x = np.full((4, 2, len(keys)), np.nan, np.float32)
            x[:, :, keys.index("elbow_flex")] = 150.0  # Exactly the limit
            x[1, :, keys.index("elbow_lead")] = 30.0
            x[1, 1, keys.index("elbow_flex")] = 160.0
            x[3, 0, keys.index("elbow_lead")] = 25.0
            np.savez(root / "measures/0.npz", model="body0", x=x, keys=keys)
            with self.assertRaises(ValueError):
                classify(root, partial=False, cuda=False)
            np.savez(root / "measures/1.npz", model="body1", x=x, keys=keys)
            classify(root, partial=False, cuda=False)
            with (root / "results/extended_cases.csv").open() as file:
                (row,) = list(csv.DictReader(file))
            self.assertEqual(row["any_frames"], "4")
            self.assertEqual(row["elbow_frames"], "4")
            self.assertEqual(row["elbow_flex"], "2")
            self.assertEqual(row["elbow_lead"], "6")

    def test_sweep_needs_two_clear_endpoints_and_a_live_interval(self):
        shape = np.zeros((6, 2, 3))
        shape[:, 0, 0] = [-2, 2, -2, 2, -2, 2]
        shape[:, 1, 0] = [3, 3, 3, 0, 3, 3]
        valid = np.array([True, False, True, True, True])
        expected = [np.nan, 1000, np.nan, np.nan, np.nan, 1000]
        np.testing.assert_allclose(audit.swept_depth(shape, [1.0, 0.5], valid), expected)
        # Translation shared by the player and ball must cancel out.
        ball = np.arange(18).reshape(6, 3)
        np.testing.assert_allclose(audit._near_sweep(shape + ball[:, None], ball, 1.0, valid), expected)

    def test_rim_tube_and_open_center(self):
        hoop = np.array([12.0, 0.0, 3.0])
        court = SimpleNamespace(rim_radius=0.22, rim_tube=0.01, rim_center=lambda sign: hoop)
        path = hoop + np.array([[0.23, 0.0, 0.1], [0.23, 0.0, -0.1], [0.0, 0.0, -0.1], [0.0, 0.0, 0.1]])
        depths = audit._rim(path[:, None], path, court, np.array([True, False, True]))
        np.testing.assert_allclose(depths, [np.nan, 10, np.nan, 0])

    def test_gesture_and_transition_windows_do_not_bridge_cuts(self):
        links = np.array([True, False, True, True])
        active = np.ones(5, bool)
        np.testing.assert_array_equal(audit.sustained(active, links, 3), [0, 0, 1, 1, 1])
        active[:3] = False
        np.testing.assert_array_equal(audit.window(active, links, 3), [0, 0, 1, 1, 1])
        active[-1] = False
        np.testing.assert_array_equal(audit.window(active, links, 3, future_only=True), [0, 0, 1, 1, 0])
        self.assertFalse(audit.consecutive(active, links).any())

    def test_finger_flexion_and_extension_have_opposite_signs(self):
        bones, transforms = {}, {}
        angles = np.radians([30.0, -20.0])
        for digit in audit.rp._FINGERS:
            for i in (1, 2, 3):
                name = f"{digit}{i:02d}_l"
                bones[name] = SimpleNamespace(matrix_local=np.eye(4), length=0.025)
                rotation = np.tile(np.eye(3), (2, 1, 1))
                if i > 1 and digit == "index_":
                    rotation[:, 1, 1] = rotation[:, 2, 2] = np.cos(angles)
                    rotation[:, 2, 1] = np.sin(angles)
                    rotation[:, 1, 2] = -np.sin(angles)
                transforms[name] = rotation, np.zeros((2, 3))
        origin = np.zeros((2, 3))
        extension, bend, _, _ = audit._fingers(
            bones, transforms, origin, np.tile([0.0, 0.0, 1.0], (2, 1)), origin, "l"
        )
        np.testing.assert_allclose(extension, [0.0, 20.0], atol=1e-6)
        np.testing.assert_allclose(bend, [30.0, 20.0])

    def feet(self, sole, *, cut=None, flex=False):
        n = len(sole)
        links = np.ones(n - 1, bool)
        if cut:
            links[cut - 1] = False
        result = {}

        def put(key, side, value, valid=True):
            result[key, side] = np.where(valid, value, np.nan)

        ankle = np.zeros((n, 3))
        hip = ankle + [0.0, 0.0, 1.0]
        knee = hip * 0.5
        if flex:
            knee[3:, 0] = 0.3
        pose = {key: (None, hip, knee) for key in ("pelvis", "spine_03", "head", "thigh_l", "thigh_r")}
        pose.update({key: (None, ankle, None) for key in ("foot_l", "foot_r")})
        audit._feet(pose, {"l": sole, "r": sole}, 30.0, links, 2.0, put)
        return result

    def test_material_point_slide_distinguishes_pivot_and_slide(self):
        sole = np.zeros((4, 4, 3))
        sole[:, :, 0] = np.arange(4)[:, None] / 30.0
        np.testing.assert_allclose(self.feet(sole)["plant_slide", "l"], [np.nan, np.nan, 1.0, 1.0])
        self.assertTrue(np.isnan(self.feet(sole, cut=2)["plant_slide", "r"]).all())
        sole[:, 0, 0] = 0.0
        self.assertEqual(self.feet(sole)["plant_slide", "r"][-1], 0.0)

    def test_landing_looks_for_subsequent_knee_flexion_in_same_cut(self):
        sole = np.zeros((8, 4, 3))
        sole[:2, :, 2] = 0.08
        key = "landing_stiff", "l"
        self.assertGreater(self.feet(sole)[key][2], audit.RULES[key[0]].limit)
        self.assertLess(self.feet(sole, flex=True)[key][2], audit.RULES[key[0]].limit)
        self.assertTrue(np.isnan(self.feet(sole, cut=2)[key]).all())
        self.assertGreater(self.feet(sole, flex=True, cut=3)[key][2], audit.RULES[key[0]].limit)
