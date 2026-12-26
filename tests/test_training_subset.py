"""Subset preparation and split integrity, offline with no optional ML packages."""

import json
from pathlib import Path
import tarfile
import tempfile
import unittest

from examples.clip_data import check_groups, clip_dirs, require_samples
from examples.prepare_hf_subset import _safe_extract_clip, prepare_subset


class TrainingSubsetTest(unittest.TestCase):
    def test_held_out_groups(self):
        for key, left, right in (
            ("seed", 1, 1),
            ("world_input_key", "world", "world"),
            ("multiview_group", "train_clip_09", "val_clip_09"),
        ):
            with self.subTest(key), self.assertRaisesRegex(ValueError, key):
                check_groups([{"split": "train", key: left}, {"split": "val", key: right}])
        with self.assertRaisesRegex(ValueError, "val"):
            require_samples([1], [], "pose")

    def test_bulk_rig_views_stay_together(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for camera in ("left", "right"):
                view = root / "clips/train/rig/views" / camera
                view.mkdir(parents=True)
                (view / "scene.json").write_text('{"seed": 0}')
            self.assertEqual([p.name for p in clip_dirs(root, "train")], ["left", "right"])
            duplicate = root / "clips/test/duplicate"
            duplicate.mkdir(parents=True)
            (duplicate / "scene.json").write_text('{"seed": 0}')
            with self.assertRaisesRegex(ValueError, "seed=0"):
                clip_dirs(root, "train")

    def test_local_jsonl_annotation_subset(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "data").mkdir()
            row = dict(clip_id="train_rig_high", split="train", multiview_group="train_rig",
                       annotation_shard="shard.tar.gz", mask_shard="masks.tar", seed=4)
            (root / "data/train.jsonl").write_text(json.dumps(row))
            scene = root / "scene.json"
            scene.write_text('{"fps": 17, "seed": 4, "world_input_key": "key"}')
            with tarfile.open(root / "shard.tar.gz", "w:gz") as archive:
                archive.add(scene, "train_rig_high/scene.json")
                archive.add(scene, "train_rig/world.npz")
            with tarfile.open(root / "masks.tar", "w") as archive:
                archive.add(scene, "train_rig_high/labels/masks/inst_0001.png")
            out = root / "materialized"
            manifest = prepare_subset(str(root), out, splits=("train",), skip_frames=True, only_with_masks=True)
            self.assertEqual(len(manifest), 1)
            self.assertEqual(manifest[0]["fps"], 17)
            self.assertEqual(manifest[0]["world_input_key"], "key")
            self.assertTrue(manifest[0]["has_masks"])
            self.assertEqual(manifest[0]["extracted_frames"], 0)
            self.assertTrue((clip_dirs(out, "train")[0] / "world.npz").is_file())
            with self.assertRaises(FileExistsError):
                prepare_subset(str(root), out, splits=("train",), skip_frames=True)

    def test_extraction_stays_in_clip(self):
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaisesRegex(ValueError, "Unsafe"):
                _safe_extract_clip(None, [tarfile.TarInfo("a/../a2/label")], "a", Path(folder) / "a")
