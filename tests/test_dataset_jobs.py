"""Failure recovery, distributed slices and stable labels for dataset jobs."""
import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from sim2rim import BulkSpec, ClipConfig, generate_dataset, run_bulk
from tests.test_bulk import _fake_rendered_clip
from tests.test_job_cache import small_scene


class DatasetJobs(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.spec = BulkSpec(out_dir=str(self.root), splits={"train": (1, 2), "val": (10, 1)},
                             formats=["coco", "yolo", "mot"], shard_size=1, hf_export=True,
                             base=ClipConfig(duration=.1, overlay=False))

    def run_jobs(self, **overrides):
        with patch("sim2rim.pipeline.generate_clip", _fake_rendered_clip):
            return run_bulk(replace(self.spec, **overrides), progress=lambda _: None)

    def test_disjoint_workers_merge_and_reshard(self):
        first = self.run_jobs(worker_slice=(0, 2))
        second = self.run_jobs(worker_slice=(1, 2))
        self.assertEqual([first["succeeded"], second["succeeded"]], [2, 1])
        self.assertFalse((self.root / "splits").exists())
        result = run_bulk(self.spec, shards_only=True, progress=lambda _: None)
        self.assertEqual(result["succeeded"], 3)
        self.assertEqual(result["hf"]["splits"]["train"]["clips"], 2)
        splits = self.root / "splits"
        shard = splits / "train/coco/shards.json"
        images = list((splits / "train/yolo/detect/shard_0000/images").glob("*.jpg"))
        self.assertTrue(images[0].is_file())
        before = shard.read_text()
        for rel in json.loads(before)["instances_keypoints.json"]:
            self.assertTrue((self.root / rel).is_file())
        with patch("sim2rim.export.bulk._merge_coco_shard", side_effect=OSError("full")), self.assertRaises(OSError):
            self.run_jobs()
        self.assertEqual(shard.read_text(), before)
        card = self.root / "hf/README.md"
        previous = card.read_text()
        with patch("sim2rim.export.hf._write_split_table", side_effect=OSError("full")), self.assertRaises(OSError):
            self.run_jobs()
        self.assertEqual(card.read_text(), previous)
        self.run_jobs(splits={"train": (1, 1)}, formats=["events"])
        self.assertFalse((splits / "val").exists())
        self.assertFalse((splits / "yolo_detect.yaml").exists())
        self.assertFalse(shard.exists())

    def test_index_uses_observed_camera_and_environment(self):
        cfg = replace(self.spec.base, render=False, environment="outdoor", cameras=["director", "baseline_low"])
        with patch("sim2rim.pipeline.randomize_scene", small_scene):
            run_bulk(replace(self.spec, base=cfg, hf_export=False, splits={"train": (2, 1)}), progress=lambda _: None)
        rows = [json.loads(line) for line in (self.root / "splits/train/clips.jsonl").read_text().splitlines()]
        self.assertEqual([row["camera"] for row in rows], cfg.cameras)
        self.assertTrue(all(row["environment"] == "outdoor" for row in rows))

    def test_failed_forced_reruns_and_missing_markers_are_not_successes(self):
        self.run_jobs(merge=False, hf_export=False)
        with patch("sim2rim.pipeline.generate_clip", side_effect=ValueError("data")):
            result = run_bulk(replace(self.spec, resume=False), progress=lambda _: None)
        self.assertEqual((result["succeeded"], result["failed"]), (0, 3))
        with patch("sim2rim.pipeline.generate_clip"):
            result = run_bulk(replace(self.spec, splits={"train": (8, 1)}), progress=lambda _: None)
        self.assertEqual((result["succeeded"], result["failed"]), (0, 1))

    def test_event_retry_tracks_seed_when_remote_results_are_out_of_order(self):
        calls = []

        class Unordered:
            def run_clips(self, jobs, progress):
                results = []
                for cfg, directory in jobs:
                    calls.append((cfg.seed, cfg.max_event_attempts))
                    if cfg.seed == 1 and cfg.max_event_attempts == 8:
                        results.append((directory, "EventNotFound: block"))
                    else:
                        _fake_rendered_clip(cfg, directory)
                        results.append((directory, None))
                return results[::-1]

        spec = replace(self.spec, event_mix={"block": 1.0}, merge=False, hf_export=False)
        result = run_bulk(spec, backend=Unordered(), progress=lambda _: None)
        self.assertEqual(calls, [(1, 8), (2, 8), (10, 8), (1, 32)])
        self.assertEqual(result["succeeded"], 3)

    def test_flat_dataset_order_does_not_depend_on_resume(self):
        with patch("sim2rim.pipeline.generate_clip", _fake_rendered_clip):
            def generate(seed, count):
                return generate_dataset(str(self.root), count, seed0=seed, base=self.spec.base,
                                        progress=lambda _: None, resume=True)
            generate(2, 1)
            paths = generate(1, 3)
        self.assertEqual([Path(path).name for path in paths], [f"clip_{i:06d}" for i in range(1, 4)])
        self.assertEqual(json.loads((self.root / "index.json").read_text())["clips"],
                         [f"clips/clip_{i:06d}" for i in range(1, 4)])

    def test_worker_rejects_stale_recipe_before_writing(self):
        self.run_jobs(worker_slice=(0, 2))
        path = self.root / "manifest.jsonl"
        before = path.read_bytes()
        with self.assertRaisesRegex(ValueError, "Worker slice differs"):
            self.run_jobs(worker_slice=(1, 2), splits={"train": (1, 4)})
        self.assertEqual(path.read_bytes(), before)
        self.assertEqual(self.run_jobs(worker_slice=(1, 2))["succeeded"], 1)

    def test_shard_publication_preserves_worker_permissions(self):
        probe = self.root / "mode"
        probe.mkdir()
        self.run_jobs()
        for folder in ("hf", "splits"):
            self.assertEqual((self.root / folder).stat().st_mode, probe.stat().st_mode)
            (self.root / folder).chmod(0o750)
        self.run_jobs()
        for folder in ("hf", "splits"):
            self.assertEqual((self.root / folder).stat().st_mode & 0o777, 0o750)
