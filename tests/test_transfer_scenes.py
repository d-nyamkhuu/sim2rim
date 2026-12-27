"""Checks for the fixed temporal sampler used in the player transfer study."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from tools.evaluation.transfer_scenes import sample


class TransferScenesTest(unittest.TestCase):
    def test_sampling_retains_original_image_and_rejects_wrong_index(self):
        with TemporaryDirectory() as folder:
            src = Path(folder) / "rim_03"
            dst = Path(folder) / "subset"
            (src / "labels").mkdir(parents=True)
            (src / "frames").mkdir()
            scene = dict(width=640, height=360, seed=3, n_frames=41)
            (src / "scene.json").write_text(json.dumps(scene))
            rows = []
            for i in range(41):
                image = f"frames/rgb_{i + 1:04d}.jpg"
                rows.append(json.dumps(dict(frame=i, image=image)))
                (src / image).write_bytes(bytes([i]))
            labels = src / "labels/master.jsonl"
            labels.write_text("\n".join(rows))
            indices = sample(src, dst, 41, (640, 360))
            self.assertEqual(indices, [0, 4, 9, 13, 18, 22, 27, 31, 36, 40])
            records = list(map(json.loads, (dst / "labels/master.jsonl").read_text().splitlines()))
            self.assertEqual([r["frame"] for r in records], list(range(10)))
            self.assertEqual([r["source_frame"] for r in records], indices)
            self.assertEqual((dst / records[-1]["image"]).read_bytes(), bytes([40]))
            self.assertEqual(json.loads((dst / "scene.json").read_text())["source_n_frames"], 41)
            self.assertEqual(json.loads((src / "scene.json").read_text()), scene)
            labels.write_text("\n".join(reversed(rows)))
            with self.assertRaisesRegex(ValueError, "Unexpected frame"):
                sample(src, Path(folder) / "bad", 41, (640, 360))
