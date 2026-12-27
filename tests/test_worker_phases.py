"""Portable assets, decoupled CPU/GPU phases and Hugging Face export."""
from __future__ import annotations

import json
import os
import shutil
import tarfile
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from sim2rim.cli import main as cli_main
from sim2rim.core.paths import clip_root_dir, portabilize_scene, resolve_scene_paths
from sim2rim.engine.rules import PHASES as PHASE_STARTS
from sim2rim.export.bulk import BulkSpec, parse_worker_slice, plan_bulk, run_bulk
from sim2rim.export.formats import export_all
from sim2rim.export.hf import export_hf_dataset
from sim2rim.export.post import _frame_pool
from sim2rim.pipeline import (
    CPU_READY_MARKER,
    DONE_MARKER,
    PHASES,
    PREPARED_MARKER,
    RENDERED_MARKER,
    ClipConfig,
    generate_clip,
    is_phase_done,
    prepare_clip,
)
from sim2rim.render.context import STAGES


class PortablePathsTests(unittest.TestCase):
    def test_portabilize_and_resolve_single_and_multiview_across_move(self):
        with tempfile.TemporaryDirectory() as tmp1, tempfile.TemporaryDirectory() as tmp2:
            src_assets = Path(tmp1, "repo_assets")
            dst_assets = Path(tmp2, "other_assets")
            (src_assets / "humans").mkdir(parents=True)
            (dst_assets / "humans").mkdir(parents=True)
            clip_src = Path(tmp1, "clip_a")
            (clip_src / "assets").mkdir(parents=True)
            (clip_src / "views" / "broadcast_main").mkdir(parents=True)
            (clip_src / "multiview.json").write_text(json.dumps({"views": [{"path": "views/broadcast_main"}]}))

            raw = dict(
                env=dict(type="arena", board_texture=str(clip_src / "assets" / "boards.png"),
                         hdri=str(src_assets / "hdri" / "indoor" / "sky.hdr")),
                floor=dict(texture=str(clip_src / "assets" / "floor.png"),
                           roughness_texture=str(clip_src / "assets" / "floor_rough.png"),
                           logo=str(clip_src / "assets" / "logo_team_0.png")),
                hoop=dict(shot_clock_texture=str(clip_src / "assets" / "shot_00001.png")),
                ball=dict(texture=str(clip_src / "assets" / "ball.png")),
                teams=[dict(team=0, logo=str(clip_src / "assets" / "logo_team_0.png"))],
                people=[dict(pid=0, human_npz=str(src_assets / "humans" / "v5x_test.npz"),
                             skin_texture=str(src_assets / "mh_data" / "skin.png"),
                             eye_texture=str(src_assets / "mh_data" / "eye.png"),
                             kit_front_texture=str(clip_src / "assets" / "kit_front_0.png"))],
            )
            portable = portabilize_scene(raw, clip_src, assets_dir=src_assets)
            self.assertEqual(portable["floor"]["texture"], "assets/floor.png")
            self.assertEqual(portable["env"]["hdri"], "@assets/hdri/indoor/sky.hdr")
            self.assertEqual(portable["people"][0]["human_npz"], "@assets/humans/v5x_test.npz")
            self.assertEqual(portable["teams"][0]["logo"], "assets/logo_team_0.png")

            # Move the clip directory to an entirely different host path + different ASSETS_DIR
            clip_dst = Path(tmp2, "moved_clip")
            shutil.copytree(clip_src, clip_dst)
            view_dst = clip_dst / "views" / "broadcast_main"
            self.assertEqual(clip_root_dir(view_dst), clip_dst.resolve())

            resolved = resolve_scene_paths(portable, view_dst, assets_dir=dst_assets)
            self.assertEqual(resolved["floor"]["texture"], str(clip_dst.resolve() / "assets/floor.png"))
            self.assertEqual(resolved["ball"]["texture"], str(clip_dst.resolve() / "assets/ball.png"))
            self.assertEqual(resolved["env"]["hdri"], str(dst_assets / "hdri/indoor/sky.hdr"))
            self.assertEqual(resolved["people"][0]["human_npz"], str(dst_assets / "humans/v5x_test.npz"))
            self.assertEqual(resolved["people"][0]["kit_front_texture"], str(clip_dst.resolve() / "assets/kit_front_0.png"))


class DecoupledPhasesAndHfExportTests(unittest.TestCase):
    def test_stages_and_phases_constants(self):
        for st in ("build", "build_labels", "rgb_labels"):
            self.assertIn(st, STAGES)
        self.assertEqual(PHASES, ("all", "prepare", "cpu-build", "render", "finish"))

    def test_worker_slice_partition_is_complete_and_disjoint(self):
        self.assertEqual(parse_worker_slice("1/4"), (1, 4))
        with self.assertRaises(ValueError):
            parse_worker_slice("4/4")
        with self.assertRaises(ValueError):
            parse_worker_slice("0/0")
        spec = BulkSpec(out_dir="unused", n_clips=10, base=ClipConfig(duration=4.0))
        rows = plan_bulk(spec)
        seen = []
        for k in range(4):
            part = [r["clip_id"] for i, r in enumerate(rows) if i % 4 == k]
            seen.extend(part)
        self.assertEqual(len(seen), len(rows))
        self.assertEqual(set(seen), {r["clip_id"] for r in rows})

    def test_no_id_pass_validation_and_export_without_masks(self):
        with self.assertRaises(ValueError):
            BulkSpec(out_dir="x", n_clips=2, tasks=["seg"], base=ClipConfig(id_pass=False)).validate()

        with tempfile.TemporaryDirectory() as tmp:
            cfg = ClipConfig(seed=5, duration=0.5, fps=10.0, quality="preview", render=False,
                             mpfb=False, id_pass=False, scenario_share=0.0,
                             formats=["coco", "yolo", "mot", "tracknet", "events", "ava"])
            prepare_clip(cfg, tmp, progress=lambda *a: None)
            scene = json.loads((Path(tmp) / "scene.json").read_text())
            self.assertNotIn(scene["start"], PHASE_STARTS)
            self.assertEqual(scene["floor"]["texture"], "assets/floor.png")

            # Fake render_labels.json + RGB frames (no frames_id/!) and verify export_all(id_pass=False)
            (Path(tmp) / "frames").mkdir(exist_ok=True)
            for fi in range(scene["n_frames"]):
                Image.new("RGB", (scene["width"], scene["height"]), (80, 90, 100)).save(
                    Path(tmp) / "frames" / f"rgb_{fi + 1:04d}.jpg"
                )
            (Path(tmp) / "render_labels.json").write_text(json.dumps(dict(
                frames=[dict(frame=fi, objects={}, sideline_people=[]) for fi in range(scene["n_frames"])],
                frame_start=0, frame_end=scene["n_frames"], id_colors={},
            )))
            export_all(tmp, formats=cfg.formats, rendered=True, id_pass=False)
            self.assertFalse((Path(tmp) / "labels" / "masks").exists())
            self.assertTrue((Path(tmp) / "labels" / "master.jsonl").is_file())
            self.assertTrue((Path(tmp) / "labels" / "coco" / "instances_keypoints.json").is_file())
            self.assertTrue((Path(tmp) / "labels" / "tracknet" / "Label.csv").is_file())

    def test_full_decoupled_lifecycle_across_directory_move_and_hf_export(self):
        with tempfile.TemporaryDirectory() as tmp_cpu, tempfile.TemporaryDirectory() as tmp_gpu:
            clip_cpu = Path(tmp_cpu) / "clips" / "train" / "clip_0000000"
            cfg = ClipConfig(seed=0, duration=0.4, fps=10.0, quality="preview", render=True,
                             mpfb=False, id_pass=True, scenario_share=0.0, overlay=False,
                             prune_intermediates=True, formats=["coco", "yolo", "mot", "events"])

            # Phase 1: prepare (pure CPU; mock human_variant so CI runs without MakeHuman base assets)
            with patch("sim2rim.pipeline.human_variant", return_value=None):
                generate_clip(cfg, str(clip_cpu), progress=lambda *a: None, phase="prepare")
            self.assertTrue((clip_cpu / PREPARED_MARKER).is_file())
            self.assertTrue(is_phase_done(str(clip_cpu), "prepare", cfg))
            self.assertFalse(is_phase_done(str(clip_cpu), "cpu-build", cfg))
            # Verify scene.json paths are portable
            scene = json.loads((clip_cpu / "scene.json").read_text())
            self.assertFalse(os.path.isabs(scene["floor"]["texture"]))

            blender_calls = []

            def fake_run_blender(bcfg, cdir, stage="all", load_blend=None, env=None, **_kw):
                blender_calls.append(dict(stage=stage, load_blend=load_blend, device=(env or {}).get("SIM2RIM_DEVICE")))
                cpath = Path(cdir)
                sc = json.loads((cpath / "scene.json").read_text())
                if stage in ("build", "build_labels"):
                    (cpath / "scene.blend").write_bytes(b"FAKE_COMPRESSED_BLEND")
                if stage in ("build_labels", "labels", "all", "cpu", "rgb_labels"):
                    (cpath / "render_labels.json").write_text(json.dumps(dict(
                        frames=[dict(frame=fi, objects={}, sideline_people=[]) for fi in range(sc["n_frames"])],
                        frame_start=0, frame_end=sc["n_frames"], id_colors={"floor": [20, 20, 20]},
                    )))
                if stage in ("rgb", "rgb_id", "all", "rgb_labels"):
                    (cpath / "frames").mkdir(exist_ok=True)
                    for fi in range(sc["n_frames"]):
                        Image.new("RGB", (sc["width"], sc["height"]), (100, 120, 140)).save(
                            cpath / "frames" / f"rgb_{fi + 1:04d}.jpg"
                        )
                if stage in ("id", "rgb_id", "all", "cpu"):
                    (cpath / "frames_id").mkdir(exist_ok=True)
                    for fi in range(sc["n_frames"]):
                        Image.new("RGBA", (sc["width"], sc["height"]), (20, 20, 20, 255)).save(
                            cpath / "frames_id" / f"id_{fi + 1:04d}.png"
                        )

            # Phase 2: cpu-build (CPU Blender: builds scene.blend + render_labels.json)
            with patch("sim2rim.pipeline.run_blender", side_effect=fake_run_blender):
                generate_clip(cfg, str(clip_cpu), progress=lambda *a: None, phase="cpu-build")
            self.assertTrue((clip_cpu / CPU_READY_MARKER).is_file())
            self.assertTrue(is_phase_done(str(clip_cpu), "cpu-build", cfg))
            self.assertEqual(blender_calls[-1]["stage"], "build_labels")
            self.assertEqual(blender_calls[-1]["device"], "cpu")

            # Simulate copying prepared + cpu-built directory to a separate GPU machine
            clip_gpu = Path(tmp_gpu) / "clips" / "train" / "clip_0000000"
            shutil.copytree(clip_cpu, clip_gpu)

            # Phase 3: render (GPU Blender: loads scene.blend, runs ONLY rgb_id, skips post/finish!)
            with patch("sim2rim.pipeline.run_blender", side_effect=fake_run_blender):
                generate_clip(cfg, str(clip_gpu), progress=lambda *a: None, env={"SIM2RIM_DEVICE": "gpu"}, phase="render")
            self.assertTrue((clip_gpu / RENDERED_MARKER).is_file())
            self.assertTrue(is_phase_done(str(clip_gpu), "render", cfg))
            self.assertEqual(blender_calls[-1]["stage"], "rgb_id")
            self.assertEqual(blender_calls[-1]["load_blend"], str(clip_gpu / "scene.blend"))
            self.assertFalse((clip_gpu / "video.mp4").exists())  # GPU did not run ffmpeg/finish

            # Phase 4: finish (CPU postprocess + encode + export + prune scene.blend)
            def fake_encode(cdir, fps):
                p = Path(cdir) / "video.mp4"
                p.write_bytes(b"mp4bytes")
                return str(p)

            with patch("sim2rim.pipeline.encode_video", side_effect=fake_encode):
                generate_clip(cfg, str(clip_gpu), progress=lambda *a: None, phase="finish")
            self.assertTrue((clip_gpu / DONE_MARKER).is_file())
            self.assertTrue(is_phase_done(str(clip_gpu), "finish", cfg))
            self.assertFalse((clip_gpu / "scene.blend").exists())  # pruned after finish
            self.assertFalse((clip_gpu / "frames_id").exists())
            self.assertTrue((clip_gpu / "labels" / "masks" / "inst_0001.png").is_file())

            # Export Hugging Face Hybrid layout and verify README YAML, table, sharded MP4, annotation & mask tarballs
            manifest_rows = [dict(
                clip_id="train_0000000", split="train", seed=0,
                rel_dir="clips/train/clip_0000000", config=cfg.__dict__,
            )]
            hf_res = export_hf_dataset(tmp_gpu, manifest_rows, shard_size=10, progress=lambda *a: None)
            hf_root = Path(hf_res["root"])
            card = (hf_root / "README.md").read_text()
            self.assertIn("configs:", card)
            self.assertIn("data_files:", card)
            self.assertTrue((hf_root / "videos" / "train" / "shard_0000" / "train_clip_0000000.mp4").is_file())
            ann_tar = hf_root / "annotations" / "train" / "shard_0000.tar.gz"
            mask_tar = hf_root / "masks" / "train" / "shard_0000.tar"
            self.assertTrue(ann_tar.is_file())
            self.assertTrue(mask_tar.is_file())
            with tarfile.open(mask_tar, "r") as tf:
                self.assertIn("train_clip_0000000/labels/masks/inst_0001.png", tf.getnames())
            with tarfile.open(ann_tar, "r:gz") as tf:
                names = set(tf.getnames())
                self.assertIn("train_clip_0000000/labels/master.jsonl", names)
                self.assertIn("train_clip_0000000/gt.npz", names)
                self.assertIn("train_clip_0000000/labels/coco/instances_keypoints.json", names)

    def test_thread_cap_env_var_and_cli_flags(self):
        with patch.dict(os.environ, {"SIM2RIM_THREADS": "2"}):
            pool = _frame_pool()
            self.assertEqual(pool._max_workers, 2)
        with tempfile.TemporaryDirectory() as tmp:
            rc = cli_main([
                "bulk", "--out", tmp, "--n", "8", "--duration", "30", "--fps", "24",
                "--scenario-share", "0.0", "--no-id-pass", "--phase", "prepare",
                "--worker-slice", "1/4", "--hf-export", "--tasks", "detect,pose",
                "--camera-mix", "broadcast_main=0.4,broadcast_left=0.2,broadcast_right=0.2,broadcast_opposite=0.2",
                "--dry-run",
            ])
            self.assertEqual(rc, 0)
            spec = json.loads((Path(tmp) / "bulk_spec.json").read_text())
            # Ephemeral invocation flags (`phase`, `worker_slice`) must NOT be persisted into bulk_spec.json,
            # so subsequent `--spec bulk_spec.json --phase finish` runs cover the full dataset.
            self.assertEqual(spec["phase"], "all")
            self.assertIsNone(spec["worker_slice"])
            self.assertTrue(spec["hf_export"])
            self.assertEqual(spec["base"]["scenario_share"], 0.0)
            self.assertFalse(spec["base"]["id_pass"])

            # Subsequent `--spec` invocation with `--phase finish` must see all 8 clips (not slice 1/4).
            fin_spec = BulkSpec.from_json(Path(tmp) / "bulk_spec.json", phase="finish")
            self.assertIsNone(fin_spec.worker_slice)
            self.assertEqual(fin_spec.phase, "finish")
            res = run_bulk(fin_spec, dry_run=True, progress=lambda *a: None)
            self.assertEqual(res["planned"], 8)
