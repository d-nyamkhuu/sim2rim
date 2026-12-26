"""Tests for bulk generation recipes, stratification, resume, multi-GPU local execution, and sharded exports."""
from __future__ import annotations

import json
import os
import tarfile
import tempfile
import threading
import time
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import sim2rim as hs
from sim2rim.backends.local import LocalBackend, parse_gpus
from sim2rim.cli import main as cli_main
from sim2rim.export.bulk import (
    BulkSpec,
    export_shards,
    parse_mix,
    parse_splits,
    plan_bulk,
    resolve_formats,
    run_bulk,
    summarize_plan,
)
from sim2rim.pipeline import ClipConfig, is_clip_done, mark_clip_done, prune_clip

_ENV0 = dict(os.environ)


def _fake_rendered_clip(cfg: ClipConfig, out_dir: str, progress=print, env=None) -> str:
    """Fast synthetic clip generator producing realistic outputs + intermediates for bulk/shard tests."""
    root = Path(out_dir)
    (root / "frames").mkdir(parents=True, exist_ok=True)
    (root / "frames_id").mkdir(parents=True, exist_ok=True)
    (root / "assets").mkdir(parents=True, exist_ok=True)
    (root / "frames" / "rgb_0001.jpg").write_bytes(b"jpg")
    (root / "frames_id" / "id_0001.png").write_bytes(b"id")
    (root / "assets" / "floor.png").write_bytes(b"floor")
    (root / "blender.log").write_text("ok\n")
    (root / "video.mp4").write_bytes(b"mp4data")
    (root / "scene.json").write_text(json.dumps(dict(seed=cfg.seed, n_frames=1)))
    if not cfg.video_only:
        (root / "labels" / "coco").mkdir(parents=True, exist_ok=True)
        (root / "labels" / "yolo" / "detect" / "labels").mkdir(parents=True, exist_ok=True)
        cid = root.name
        (root / "labels" / "mot" / cid).mkdir(parents=True, exist_ok=True)
        (root / "labels" / "mot" / cid / "gt.txt").write_text("1,1,0,0,10,10,1,1,1\n")
        (root / "labels" / "clip.json").write_text(json.dumps(dict(seed=cfg.seed, n_frames=1)))
        (root / "labels" / "master.jsonl").write_text(json.dumps(dict(frame=0)) + "\n")
        coco = dict(
            images=[dict(id=1, file_name="frames/rgb_0001.jpg", width=640, height=360)],
            annotations=[dict(id=1, image_id=1, category_id=1, bbox=[0, 0, 10, 10])],
            categories=[dict(id=1, name="player")],
        )
        (root / "labels" / "coco" / "instances_keypoints.json").write_text(json.dumps(coco))
        (root / "labels" / "yolo" / "detect" / "data.yaml").write_text("path: .\ntrain: images\nnames: {0: player}\n")
        (root / "labels" / "yolo" / "detect" / "labels" / "rgb_0001.txt").write_text("0 0.5 0.5 0.1 0.1\n")
    if cfg.prune_intermediates:
        prune_clip(str(root), keep_frames=cfg.keep_frames)
    mark_clip_done(str(root), cfg)
    return str(root)


class BulkGenerationTests(unittest.TestCase):
    def test_task_and_format_resolution(self):
        fmts, vo = resolve_formats(tasks=["detect", "track"])
        self.assertEqual(fmts, ["coco", "yolo", "mot", "tracknet"])
        self.assertFalse(vo)

        fmts, vo = resolve_formats(tasks=["video"])
        self.assertEqual(fmts, [])
        self.assertTrue(vo)

        fmts, vo = resolve_formats(tasks=["events"], formats=["crops"])
        self.assertEqual(fmts, ["events", "crops"])
        self.assertFalse(vo)

        with self.assertRaises(ValueError):
            resolve_formats(tasks=["nonexistent_task"])
        with self.assertRaises(ValueError):
            resolve_formats(formats=["bad_fmt"])

    def test_stratified_plan_hours_mixes_and_multiview(self):
        spec = BulkSpec(
            out_dir="unused",
            hours=10.0,
            env_mix=parse_mix("arena=0.5,gym=0.3,outdoor=0.2"),
            camera_mix=parse_mix("broadcast_main=0.5,tactical_wide=0.25,baseline_low=0.25"),
            event_mix=parse_mix("block=0.08,tov_charge=0.05,dunk=0.10"),
            tasks=["detect", "pose", "track"],
            base=ClipConfig(duration=20.0, fps=24.0, renderer="eevee", overlay=False, prune_intermediates=True),
        )
        rows = plan_bulk(spec)
        self.assertEqual(rows, plan_bulk(spec))  # strictly deterministic
        summary = summarize_plan(rows)
        self.assertEqual(summary["total_clips"], 1800)
        self.assertEqual(summary["total_hours"], 10.0)
        self.assertEqual(summary["splits"]["train"]["clips"], 1440)
        self.assertEqual(summary["splits"]["train"]["hours"], 8.0)
        self.assertEqual(summary["splits"]["val"]["clips"], 180)
        self.assertEqual(summary["splits"]["val"]["hours"], 1.0)
        self.assertEqual(summary["splits"]["test"]["clips"], 180)
        self.assertEqual(summary["splits"]["test"]["hours"], 1.0)
        # Disjoint seed ranges across splits
        self.assertEqual((summary["splits"]["train"]["seed_min"], summary["splits"]["train"]["seed_max"]), (0, 1439))
        self.assertEqual((summary["splits"]["val"]["seed_min"], summary["splits"]["val"]["seed_max"]), (1_000_000, 1_000_179))
        self.assertEqual((summary["splits"]["test"]["seed_min"], summary["splits"]["test"]["seed_max"]), (2_000_000, 2_000_179))
        # Exact stratified counts on train (1440)
        train_rows = [r for r in rows if r["split"] == "train"]
        self.assertEqual(Counter(r["config"]["environment"] for r in train_rows), dict(arena=720, gym=432, outdoor=288))
        self.assertEqual(Counter(r["config"]["camera"] for r in train_rows), dict(broadcast_main=720, tactical_wide=360, baseline_low=360))
        ev_counts = Counter(r["config"]["required_event"] for r in train_rows)
        self.assertEqual(ev_counts["block"], 115)
        self.assertEqual(ev_counts["tov_charge"], 72)
        self.assertEqual(ev_counts["dunk"], 144)
        self.assertEqual(ev_counts[None], 1440 - (115 + 72 + 144))

        # Multi-camera divides required clip count by number of views
        mv_spec = BulkSpec(
            out_dir="unused",
            hours=10.0,
            base=ClipConfig(duration=20.0, cameras=["broadcast_main", "tactical_wide", "baseline_low"]),
        )
        mv_rows = plan_bulk(mv_spec)
        self.assertEqual(len(mv_rows), 600)
        self.assertEqual(summarize_plan(mv_rows)["total_hours"], 10.0)

    def test_summary_uses_native_clock_and_first_sample_of_partial_frames(self):
        base = ClipConfig(duration=.1, fps=24, cameras=["director", "baseline_low"])
        rows = plan_bulk(BulkSpec(out_dir="unused", n_clips=1, base=base))
        self.assertEqual(summarize_plan(rows)["total_frames"], 6)

    def test_explicit_splits_validation_and_json_roundtrip(self):
        splits = parse_splits("train=0:3600,val=100000:450,test=200000:450")
        self.assertEqual(splits, dict(train=(0, 3600), val=(100000, 450), test=(200000, 450)))
        with self.assertRaises(ValueError):
            parse_splits("train=0:100,val=50:20")
        with self.assertRaises(ValueError):
            BulkSpec(out_dir="x", n_clips=10, event_mix={"block": 0.6, "dunk": 0.6}).validate()
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "recipe.json"
            spec = BulkSpec(out_dir=tmp, splits=dict(train=(0, 4), val=(100, 2)), env_mix=dict(arena=0.5, gym=0.5), tasks=["detect"])
            p.write_text(json.dumps(spec.to_dict()))
            loaded = BulkSpec.from_json(p)
            self.assertEqual(loaded.splits, spec.splits)
            self.assertEqual(loaded.env_mix, spec.env_mix)
            self.assertEqual(loaded.tasks, ["detect"])

    def test_resumable_bulk_run_pruning_retries_and_sharded_hf_export(self):
        with tempfile.TemporaryDirectory() as tmp:
            calls = []
            flaky_once = {"done": False}

            def mock_gen(cfg, out_dir, progress=print, env=None, **_kw):
                calls.append(cfg.seed)
                if cfg.seed == 1 and not flaky_once["done"]:
                    flaky_once["done"] = True
                    raise RuntimeError("transient gpu error")
                return _fake_rendered_clip(cfg, out_dir, progress=progress)

            spec = BulkSpec(
                out_dir=tmp,
                splits=dict(train=(0, 3), val=(100, 2)),
                env_mix=dict(arena=0.5, gym=0.5),
                tasks=["detect", "track"],
                shard_size=2,
                hf_export=True,
                retries=2,
                base=ClipConfig(duration=4.0, fps=24.0, overlay=False, prune_intermediates=True),
            )
            with patch("sim2rim.pipeline.generate_clip", side_effect=mock_gen):
                res1 = run_bulk(spec, backend="local", progress=lambda *a: None)
            self.assertEqual(res1["succeeded"], 5)
            self.assertEqual(res1["failed"], 0)
            self.assertEqual(calls.count(1), 2)  # retried once and succeeded

            # Pruning removed frames_id & assets while keeping final video, frames, labels, and _DONE.json
            c0 = Path(tmp) / "clips" / "train" / "clip_0000000"
            self.assertTrue(is_clip_done(str(c0)))
            self.assertFalse((c0 / "frames_id").exists())
            self.assertFalse((c0 / "assets").exists())
            self.assertTrue((c0 / "video.mp4").is_file())

            # Sharded COCO, YOLO, MOT, and Hugging Face Hybrid dataset exist per split
            coco_shards = json.loads((Path(tmp) / "splits" / "train" / "coco" / "shards.json").read_text())
            self.assertEqual(len(coco_shards["instances_keypoints.json"]), 2)  # 3 train clips with shard_size=2 -> 2 shards
            yolo_yaml = (Path(tmp) / "splits" / "train" / "yolo" / "detect" / "data.yaml").read_text()
            self.assertIn("shard_0000/images", yolo_yaml)
            self.assertIn("shard_0001/images", yolo_yaml)
            self.assertTrue((Path(tmp) / "splits" / "train" / "mot" / "splits_txt" / "train.txt").is_file())
            hf_root = Path(tmp) / "hf"
            self.assertTrue((hf_root / "README.md").is_file())
            self.assertTrue((hf_root / "videos" / "train" / "shard_0000" / "train_clip_0000000.mp4").is_file())
            ann_tar = hf_root / "annotations" / "train" / "shard_0000.tar.gz"
            self.assertTrue(ann_tar.is_file())
            with tarfile.open(ann_tar, "r:gz") as tf:
                names = set(tf.getnames())
            self.assertIn("train_clip_0000000/labels/master.jsonl", names)
            self.assertIn("train_clip_0000000/labels/clip.json", names)
            self.assertIn("train_clip_0000000/scene.json", names)

            # Second run with resume=True skips all 5 completed clips
            calls.clear()
            with patch("sim2rim.pipeline.generate_clip", side_effect=mock_gen):
                res2 = run_bulk(spec, backend="local", progress=lambda *a: None)
            self.assertEqual(calls, [])
            self.assertEqual(res2["skipped"], 5)
            self.assertEqual(res2["succeeded"], 5)

    def test_local_multi_gpu_backend(self):
        self.assertEqual(parse_gpus("0,1,2,3"), ["0", "1", "2", "3"])
        self.assertEqual(parse_gpus([0, 2]), ["0", "2"])
        seen_gpus = []
        with tempfile.TemporaryDirectory() as tmp:
            def fake_gen(cfg, out_dir, progress=print, env=None):
                seen_gpus.append(((env or {}).get("CUDA_VISIBLE_DEVICES"), threading.get_ident()))
                time.sleep(0.05)  # keep both workers busy so each one takes jobs
                return _fake_rendered_clip(cfg, out_dir)

            backend = LocalBackend(gpus="0,1", workers=2, use_threads=True)
            jobs = [(ClipConfig(seed=i), os.path.join(tmp, f"c{i}")) for i in range(4)]
            with patch("sim2rim.pipeline.generate_clip", side_effect=fake_gen):
                out = backend.run_clips(jobs, progress=lambda *a: None)
            self.assertEqual([err for _, err in out], [None, None, None, None])
            self.assertEqual({g for g, _ in seen_gpus}, {"0", "1"})
            # every worker stays bound to one GPU, and the process environment is never mutated
            by_worker = {}
            for g, w in seen_gpus:
                by_worker.setdefault(w, set()).add(g)
            self.assertTrue(all(len(gs) == 1 for gs in by_worker.values()))
            self.assertEqual(os.environ.get("CUDA_VISIBLE_DEVICES"), _ENV0.get("CUDA_VISIBLE_DEVICES"))

    def test_worker_env_is_scoped_for_cpu_threads_and_serial_jobs(self):
        with patch.dict(os.environ), patch("sim2rim.pipeline.generate_clip") as generate:
            for key in ("SIM2RIM_THREADS", "SIM2RIM_BLENDER_DAEMON"):
                os.environ.pop(key, None)
            jobs = [(ClipConfig(seed=i), f"clip-{i}") for i in range(2)]
            for workers in (1, 2):
                backend = LocalBackend(workers=workers, use_threads=True)
                backend.run_clips(jobs, progress=lambda _: None)
                for call in generate.call_args_list:
                    self.assertEqual(call.kwargs["env"]["SIM2RIM_BLENDER_DAEMON"], "1")
                    if workers > 1:
                        self.assertIn("SIM2RIM_THREADS", call.kwargs["env"])
                generate.reset_mock()
                self.assertNotIn("SIM2RIM_THREADS", os.environ)
                self.assertNotIn("SIM2RIM_BLENDER_DAEMON", os.environ)

    def test_gpu_routing_honors_visibility_and_single_clip_selection(self):
        with patch.dict(os.environ, CUDA_VISIBLE_DEVICES=""), patch("subprocess.check_output") as probe:
            self.assertEqual(parse_gpus("auto"), [])
            probe.assert_not_called()
        with patch("sim2rim.cli.generate_clip") as generate:
            self.assertEqual(cli_main(["generate", "--out", "unused", "--gpus", "2,3"]), 0)
            env = generate.call_args.kwargs["env"]
            self.assertEqual(env["SIM2RIM_DEVICE"], "gpu")
            self.assertEqual(env["CUDA_VISIBLE_DEVICES"], "2")

    def test_bulk_cli_dry_run_and_top_level_exports(self):
        self.assertIs(hs.BulkSpec, BulkSpec)
        self.assertIs(hs.run_bulk, run_bulk)
        self.assertIs(hs.export_shards, export_shards)
        with tempfile.TemporaryDirectory() as tmp:
            rc = cli_main([
                "bulk", "--out", tmp, "--hours", "1", "--duration", "20", "--fps", "24",
                "--tasks", "detect,pose", "--env-mix", "arena=0.5,gym=0.5",
                "--event-mix", "block=0.1,dunk=0.1", "--dry-run",
            ])
            self.assertEqual(rc, 0)
            lines = (Path(tmp) / "manifest.jsonl").read_text().splitlines()
            self.assertEqual(len(lines), 180)
            self.assertTrue((Path(tmp) / "bulk_spec.json").is_file())


class RecipeOverrides(unittest.TestCase):
    def test_recipe_dry_run_and_camera_override(self):
        with tempfile.TemporaryDirectory() as out:
            path = Path(out, "recipe.json")
            spec = BulkSpec(out_dir="x", splits={"train": (0, 4)}, env_mix={"arena": 1.},
                            base=ClipConfig(cameras=["tactical_wide", "baseline_low"], solve_contacts=True,
                                            formats=["events"], render=False))
            path.write_text(json.dumps(spec.to_dict()))
            for options, expected in ((["--camera", "director"], "director"),
                                      (["--camera-mix", "baseline_low=1"], "baseline_low")):
                rc = cli_main(["bulk", "--spec", str(path), "--out", out, "--dry-run",
                               "--n", "1", "--env", "gym", "--autonomous", *options])
                self.assertEqual(rc, 0)
                rows = Path(out, "manifest.jsonl").read_text().splitlines()
                self.assertEqual(len(rows), 1)
                cfg = json.loads(rows[0])["config"]
                self.assertEqual(cfg["environment"], "gym")
                self.assertEqual(cfg["camera"], expected)
                self.assertIsNone(cfg["cameras"])
                self.assertTrue(cfg["autonomous"] and cfg["solve_contacts"])
                self.assertEqual(cfg["formats"], ["events"])

    def test_explicit_labels_override_video_only_recipe(self):
        with tempfile.TemporaryDirectory() as out:
            recipe = Path(out, "video.json")
            spec = BulkSpec(out_dir="x", n_clips=1, base=ClipConfig(video_only=True))
            recipe.write_text(json.dumps(spec.to_dict()))
            for options in (["--tasks", "detect"], ["--formats", "coco"]):
                cli_main(["bulk", "--out", out, "--spec", str(recipe), "--dry-run", *options])
                config = json.loads(Path(out, "manifest.jsonl").read_text())["config"]
                self.assertFalse(config["video_only"])
                self.assertIn("coco", config["formats"])

    def test_invalid_plans_fail_before_workers_launch(self):
        for opts in ({"base": ClipConfig(camera="bad")},
                     {"base": ClipConfig(cameras=["director", "director"])},
                     {"base": ClipConfig(render=False), "tasks": ["video"]},
                     {"splits": {"../train": (0, 1)}}, {"camera_mix": {"director": float("nan")}}):
            with self.subTest(opts=opts), self.assertRaises(ValueError):
                plan_bulk(BulkSpec(out_dir="unused", n_clips=1, **opts))


if __name__ == "__main__":
    unittest.main()
