import csv
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from sim2rim.core.skeleton import J
from tools.motion_catalog import sample
from tools.realism import clip_similarity, group_clips, rom_check


class TrackTests(unittest.TestCase):
    def test_mirror_and_trim_groups(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            pose = sample("layup")[0]["joints"].astype(float)
            np.savez(root / "source.npz", joints=pose)
            np.savez(root / "mirror.npz", joints=rom_check.mirror_joints(pose))
            np.savez(root / "trim.npz", joints=pose[5:-5] + [1, 0, 0])
            other = pose.copy()
            other[:, J["head_top"], 2] += 0.5
            np.savez(root / "other.npz", joints=other)
            data = json.loads(json.dumps(clip_similarity.compare(root)))
            self.assertEqual(data["same"]["3"]["2"], [1.0, 5])
            self.assertEqual(data["mir"]["0"]["2"], [1.0, 0])
            path = root / "similarity.json"
            path.write_text(json.dumps(data))
            group_clips.main([str(path), str(root / "groups.csv")])
            with (root / "groups.csv").open() as table:
                rows = list(csv.DictReader(table))
            self.assertEqual([r["group_size"] for r in rows], ["3", "1", "3", "3"])
            self.assertEqual(rows[0]["variant_group"], rows[2]["variant_group"])
