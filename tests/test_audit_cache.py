"""Cache invalidation and neighbour contact, without a Blender installation."""

import unittest
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from sim2rim.core.court import get_court
from sim2rim.core.skeleton import NJ

if not (find_spec("scipy") and find_spec("trimesh")):
    raise unittest.SkipTest("requires the production extra")

from tools.realism import audit_clip, pose_audit


class TestAuditCache(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.model = self.root / "body.npz"
        self.model.write_bytes(b"first model")
        self.court = get_court("nba")
        self.record = {
            "joints": np.zeros((2, 2, NJ, 3)),
            "height": np.array([1.8, 2.0]),
            "action": np.full((2, 2), "idle"),
            "cut": np.array([True, False]),
            "ball_pos": np.zeros((2, 3)),
            "ball_holder": np.full(2, -1),
            "events": "[]",
            "fps": 24,
        }

    def test_neighbour_moves_without_reposing_subject(self):
        x = np.full((2, 2, len(pose_audit.RULES)), np.nan, np.float32)
        shape = np.zeros((2, 1, 3)), np.array([0.03])
        column = list(pose_audit.RULES).index("player_contact")
        with patch.object(audit_clip, "_measure_player", return_value=(x, shape)) as measure:
            args = self.record, self.model, 0, self.court
            before = audit_clip.measure_player(*args, cache=self.root)
            self.record["joints"][1, 1] += 10
            after = audit_clip.measure_player(*args, cache=self.root)
            self.assertEqual(measure.call_count, 1)
            self.assertGreater(before[1, 0, column], 0)
            self.assertEqual(after[1, 0, column], 0)
            self.assertEqual(after[0, 0, column], before[0, 0, column])
            self.assertTrue(np.isnan(after[:, 1, column]).all())

    def test_key_follows_geometry_and_motion(self):
        def key(isolated=False):
            return audit_clip._cache_key(self.record, self.model, 0, self.court, isolated)

        keys = [key(), key(True)]
        self.model.write_bytes(b"second model")
        keys.append(key())
        self.record["joints"][0, 0, 0, 1] += 0.01
        keys.append(key())
        self.record["ball_pos"][1, 2] += 0.01
        keys.append(key())
        self.record["cut"][1] = True
        keys.append(key())
        self.court = get_court("fiba")
        keys.append(key())
        self.assertEqual(len(set(keys)), len(keys))
