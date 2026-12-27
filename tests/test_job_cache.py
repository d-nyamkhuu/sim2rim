"""Production marker behavior with small real simulations and exports."""
import json
import os
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from sim2rim import ClipConfig, generate_clip
from sim2rim.clip import view_dirs
from sim2rim.pipeline import config_fingerprint, is_clip_done, is_phase_done


def small_scene(cfg, game, rng, folder, environment):
    root = Path(folder) / "assets"
    root.mkdir()
    (root / "ball.png").write_bytes(b"texture")
    return dict(env=dict(type=environment), teams=[], ball=dict(texture="assets/ball.png"), court_style={}, hoop={})


class JobTests(unittest.TestCase):
    def setUp(self):
        directory = self.enterContext(tempfile.TemporaryDirectory())
        self.root = Path(directory) / "clip"
        self.cfg = ClipConfig(seed=1, duration=.1, fps=30, start="inbound", environment="outdoor", court="nba",
                              cameras=["broadcast_main", "tactical_wide"], width=320, height=180, quality="preview",
                              mpfb=False, render=False, formats=["events"], overlay=False)
        self.enterContext(patch("sim2rim.pipeline.randomize_scene", side_effect=small_scene))

    def run_phase(self, phase, cfg=None):
        return generate_clip(cfg or self.cfg, self.root, progress=lambda _: None, phase=phase)

    def test_spectator_inventory_invalidates_render_only(self):
        from sim2rim.clip_cache import clip_keys, stage_matches
        from sim2rim.core.paths import clip_root_dir

        cfg = replace(self.cfg, render=True, video_only=True)
        self.run_phase("prepare", cfg)
        custom = self.root.parent / "external"
        crowd = custom / "crowd"
        crowd.mkdir(parents=True)
        mesh = crowd / "c1_00.npz"
        mesh.write_bytes(b"first")
        (crowd / "c1_01.npz").write_bytes(b"second")
        override = {"SIM2RIM_ASSETS_DIR": str(custom)}

        def build(cfg, folder, **kwargs):
            self.assertEqual(kwargs["stage"], "build")
            (clip_root_dir(folder) / "scene.blend").write_bytes(b"scene")

        def keys():
            return clip_keys(self.root, config_fingerprint(cfg), cfg.formats)

        with patch("sim2rim.pipeline.run_blender", build):
            generate_clip(cfg, self.root, progress=lambda _: None, env=override, phase="cpu-build")
        # The per-job override must be reflected in the marker and then reset.
        self.assertFalse(is_phase_done(self.root, "cpu-build", cfg))
        self.assertTrue(is_phase_done(self.root, "cpu-build", cfg, env=override))
        with patch.dict(os.environ, override):
            self.assertTrue(is_phase_done(self.root, "cpu-build", cfg))
            original = keys()
            marker = json.loads((self.root / "_CPU_READY.json").read_text())
            crowd.rename(custom / "unmounted")
            self.assertTrue(stage_matches(self.root, marker, "render", offline=True))
            self.assertFalse(stage_matches(self.root, marker, "render"))
            (custom / "unmounted").rename(crowd)
            for name, data in (("c1_00.npz", b"other"), ("c1_02.npz", b"extra")):
                with self.subTest(name=name):
                    path = crowd / name
                    path.write_bytes(data)
                    changed = keys()
                    self.assertEqual({k for k in original if original[k] != changed[k]}, {"render", "master", "export"})
                    self.assertTrue(is_phase_done(self.root, "prepare", cfg))
                    self.assertFalse(is_phase_done(self.root, "cpu-build", cfg))
                    if path == mesh:
                        path.write_bytes(b"first")
                    else:
                        path.unlink()
                    self.assertTrue(is_phase_done(self.root, "cpu-build", cfg))
            mesh.unlink()
            self.assertFalse(is_phase_done(self.root, "cpu-build", cfg))

    def test_worker_asset_root_checks_scene_files_before_reusing_build(self):
        cfg = replace(self.cfg, render=True, video_only=True)
        worker = self.root.parent / "worker"
        worker.mkdir()
        override = {"SIM2RIM_ASSETS_DIR": str(worker)}

        def scene(*args):
            value = small_scene(*args)
            value["env"]["hdri"] = "@assets/sky.hdr"
            return value

        def build(cfg, folder, **kwargs):
            from sim2rim.core.paths import clip_root_dir
            (clip_root_dir(folder) / "scene.blend").write_bytes(b"scene")

        with (patch.dict(os.environ, SIM2RIM_ASSETS_DIR=str(self.root.parent)),
              patch("sim2rim.pipeline.randomize_scene", scene),
              patch("sim2rim.pipeline.run_blender", side_effect=build) as blender):
            (self.root.parent / "sky.hdr").write_bytes(b"day")
            (worker / "sky.hdr").write_bytes(b"day")
            self.run_phase("prepare", cfg)
            generate_clip(cfg, self.root, progress=lambda _: None, env=override, phase="cpu-build")
            self.assertTrue(is_phase_done(self.root, "cpu-build", cfg, env=override))
            (worker / "sky.hdr").write_bytes(b"night")
            self.assertTrue(is_phase_done(self.root, "cpu-build", cfg))
            for phase in ("prepare", "cpu-build"):
                self.assertFalse(is_phase_done(self.root, phase, cfg, env=override))
            with self.assertRaisesRegex(ValueError, "matching inputs"):
                generate_clip(cfg, self.root, progress=lambda _: None, env=override, phase="render")
            blender.assert_called_once()

    def test_choose_extras_from_the_body_supplied_to_blender(self):
        import numpy as np
        from sim2rim.pipeline import pick_extras

        worker = self.root.parent / "worker"
        worker.mkdir()
        for where, name in ((self.root.parent, "host"), (worker, "worker")):
            np.savez(where / "body.npz", extras=json.dumps([dict(kind="eyes", name=name)]))

        def scene(cfg, game, rng, folder, environment):
            value = small_scene(cfg, game, rng, folder, environment)
            extras = pick_extras(rng, self.root.parent / "body.npz", False)
            value["people"] = [dict(human_npz="@assets/body.npz", **extras)]
            return value

        cfg = replace(self.cfg, render=True, video_only=True)
        override = {"SIM2RIM_ASSETS_DIR": str(worker)}
        with (patch.dict(os.environ, SIM2RIM_ASSETS_DIR=str(self.root.parent)),
              patch("sim2rim.pipeline.randomize_scene", scene)):
            generate_clip(cfg, self.root, progress=lambda _: None, env=override, phase="prepare")
            data = json.loads(Path(view_dirs(self.root)[0], "scene.json").read_text())
            self.assertEqual(data["people"][0]["eyes"], "worker")
            self.assertTrue(is_phase_done(self.root, "prepare", cfg, env=override))

            # Simulation reads the host body even when a render-only override
            # was supplied. Preparation can precede transfer to a new worker.
            for render in (False, True):
                if render:
                    (worker / "body.npz").unlink()
                current = replace(cfg, render=render, video_only=False)
                generate_clip(current, self.root, progress=lambda _: None, env=override, phase="prepare")
                data = json.loads(Path(view_dirs(self.root)[0], "scene.json").read_text())
                self.assertEqual(data["people"][0]["eyes"], "host")
                self.assertTrue(is_phase_done(self.root, "prepare", current))
                if render:
                    self.assertFalse(is_phase_done(self.root, "prepare", current, env=override))
                    (worker / "body.npz").write_bytes((self.root.parent / "body.npz").read_bytes())
                self.assertTrue(is_phase_done(self.root, "prepare", current, env=override))

    def test_external_hdri_is_resolved_before_staging_and_checked_by_content(self):
        from sim2rim.pipeline import pick_hdri

        custom = self.root.parent / "skies"
        sky = custom / "outdoor" / "sky.hdr"
        sky.parent.mkdir(parents=True)
        sky.write_bytes(b"day")
        cfg = replace(self.cfg, hdri_dir=os.path.relpath(custom))

        def scene(cfg, game, rng, folder, environment):
            value = small_scene(cfg, game, rng, folder, environment)
            value["env"]["hdri"] = pick_hdri(cfg, rng, environment)
            return value

        with patch("sim2rim.pipeline.randomize_scene", scene):
            self.run_phase("prepare", cfg)
            data = json.loads(Path(view_dirs(self.root)[0], "scene.json").read_text())
            self.assertEqual(data["env"]["hdri"], str(sky))
            self.assertTrue(is_phase_done(self.root, "prepare", cfg))
            sky.write_bytes(b"dusk")
            self.assertFalse(is_phase_done(self.root, "prepare", cfg))
            self.run_phase("prepare", cfg)
            sky.unlink()
            self.assertFalse(is_phase_done(self.root, "prepare", cfg))
            self.run_phase("finish", cfg)
            self.assertTrue(is_clip_done(self.root, cfg))
            sky.write_bytes(b"dawn")
            self.assertFalse(is_clip_done(self.root, cfg))

    def test_saved_blend_is_required_for_retained_rig_and_view_markers(self):
        from PIL import Image
        from sim2rim.core.paths import clip_root_dir

        cfg = replace(self.cfg, render=True, video_only=True, save_blend=True)

        def rgb(cfg, folder, stage, views, **kwargs):
            if cfg.save_blend:
                (clip_root_dir(folder) / "scene.blend").write_bytes(b"scene")
            for view in views:
                frames = Path(view, "frames")
                frames.mkdir()
                for i in range(3):
                    Image.new("RGB", (320, 180)).save(frames / f"rgb_{i + 1:04d}.jpg")

        def encode(folder, fps):
            Path(folder, "video.mp4").write_bytes(b"movie")

        with patch("sim2rim.pipeline.run_blender", rgb), patch("sim2rim.pipeline.encode_video", encode):
            scene = self.root / "scene.blend"
            unsaved = replace(cfg, save_blend=False)
            for phase in ("prepare", "render"):
                self.run_phase(phase, unsaved)
            self.assertFalse(scene.exists())
            self.assertTrue(is_phase_done(self.root, "render", unsaved))
            self.assertFalse(is_phase_done(self.root, "prepare", cfg))
            for phase in ("cpu-build", "render"):
                with self.assertRaisesRegex(ValueError, "matching inputs"):
                    self.run_phase(phase, cfg)
            self.assertFalse(is_phase_done(self.root, "render", cfg))
            with self.assertRaisesRegex(ValueError, "render passes"):
                self.run_phase("finish", cfg)
            # Direct Blender passes do not have orchestrator markers.
            for name in ("_PREPARED.json", "_RENDERED.json"):
                (self.root / name).unlink()
            with self.assertRaisesRegex(ValueError, "render passes"):
                self.run_phase("finish", cfg)
            self.run_phase("all", unsaved)
            with self.assertRaisesRegex(ValueError, "matching inputs"):
                self.run_phase("render", cfg)
            for phase in ("prepare", "render", "finish"):
                self.run_phase(phase, cfg)
            self.assertTrue(is_clip_done(self.root, cfg))
            scene.write_bytes(b"damaged")
            self.assertFalse(is_phase_done(self.root, "render", cfg))
            with self.assertRaisesRegex(ValueError, "render passes"):
                self.run_phase("finish", cfg)
            scene.unlink()
            for folder in (self.root, *view_dirs(self.root)):
                self.assertFalse(is_clip_done(folder, cfg))
            for phase in ("prepare", "render", "finish"):
                self.run_phase(phase, cfg)
            self.assertEqual(scene.read_bytes(), b"scene")
            self.assertTrue(is_clip_done(self.root, cfg))
            pruned = replace(cfg, prune_intermediates=True)
            self.assertTrue(is_phase_done(self.root, "render", pruned))
            self.run_phase("finish", pruned)
            self.assertFalse(scene.exists())
            self.assertTrue(is_clip_done(self.root, pruned))

    def test_simulation_only_skips_spectator_library(self):
        with patch("sim2rim.clip_cache.spectator_files", side_effect=AssertionError("unexpected spectator lookup")):
            self.run_phase("all")
            self.assertTrue(is_clip_done(self.root, self.cfg))

    def test_fingerprint(self):
        same = replace(self.cfg, blender_cmd="another host", cache_dir=self.root, formats=[], max_event_attempts=100)
        key = config_fingerprint(self.cfg)
        self.assertEqual(config_fingerprint(same), key)
        for option, value in dict(autonomous=True, solve_contacts=True, scenario_share=.8, pace=1.5,
                                  cameras=["broadcast_left"], lens_distortion=True, id_pass=False,
                                  renderer="eevee", defense="press", required_event="pass").items():
            with self.subTest(option=option):
                self.assertNotEqual(config_fingerprint(replace(self.cfg, **{option: value})), key)

    def test_all_phases_without_blender_and_pruned_multiview_resume(self):
        cfg = replace(self.cfg, prune_intermediates=True)
        with patch("sim2rim.pipeline.run_blender", side_effect=AssertionError("unexpected Blender")):
            for phase in ("prepare", "cpu-build", "render", "finish"):
                self.run_phase(phase, cfg)
                self.assertTrue(is_phase_done(self.root, phase, cfg))
        self.assertFalse((self.root / "assets").exists())
        for folder in view_dirs(self.root):
            self.assertTrue(is_clip_done(folder, cfg))

    def test_mutated_products_in_either_view_invalidate_resume(self):
        self.run_phase("all")
        for folder in view_dirs(self.root):
            for name in ("scene.json", "gt.npz", "labels/master.jsonl", "labels/events/Labels-v2.json"):
                with self.subTest(view=folder, name=name):
                    path = Path(folder, name)
                    original = path.read_bytes()
                    path.write_bytes(b"bad")
                    self.assertFalse(is_clip_done(self.root, self.cfg))
                    self.assertFalse(is_clip_done(self.root))
                    path.write_bytes(original)
                    self.assertTrue(is_clip_done(self.root, self.cfg))
        (self.root / "multiview.json").write_text(json.dumps({"views": []}))
        self.assertFalse(is_clip_done(self.root, self.cfg))

    def test_damaged_shared_archive_cannot_be_resumed(self):
        self.run_phase("prepare")
        self.run_phase("cpu-build")
        (self.root / "world.npz").write_bytes(b"truncated")
        self.assertFalse(is_phase_done(self.root, "prepare", self.cfg))
        with self.assertRaisesRegex(ValueError, "matching inputs"):
            self.run_phase("render")

    def test_malformed_stage_keys_are_cache_misses(self):
        self.run_phase("prepare")
        path = self.root / "_PREPARED.json"
        meta = json.loads(path.read_text())
        meta["stage_keys"] = []
        path.write_text(json.dumps(meta))
        self.assertFalse(is_phase_done(self.root, "prepare", self.cfg))
        with self.assertRaisesRegex(ValueError, "matching inputs"):
            self.run_phase("render")

    def test_changed_scene_invalidates_preparation(self):
        self.run_phase("prepare")
        path = Path(view_dirs(self.root)[1], "scene.json")
        data = json.loads(path.read_text())
        data["clip_config"]["lens_distortion"] = True
        path.write_text(json.dumps(data))
        self.assertFalse(is_phase_done(self.root, "prepare", self.cfg))

    def test_failed_phase_preserves_previous_generation_and_rejects_wrong_config(self):
        self.run_phase("prepare")
        self.run_phase("finish")
        note = self.root / "note.txt"
        note.write_text("keep")
        with self.assertRaisesRegex(ValueError, "matching inputs"):
            self.run_phase("finish", replace(self.cfg, seed=4))
        with patch("sim2rim.pipeline.finish_clip", side_effect=RuntimeError("encoder failed")):
            with self.assertRaisesRegex(RuntimeError, "encoder failed"):
                self.run_phase("finish", replace(self.cfg, prune_intermediates=True))
        self.assertTrue(is_clip_done(self.root, self.cfg))
        self.assertEqual(note.read_text(), "keep")

    def test_atomic_format_extension_after_pruning(self):
        from sim2rim.export.formats import export_from_master

        cfg = replace(self.cfg, prune_intermediates=True)
        self.run_phase("all", cfg)
        more = replace(cfg, formats=["coco", "mot"])

        def partial(folder, *args, **kwargs):
            if Path(folder).name == cfg.cameras[1]:
                raise RuntimeError("disk full")
            export_from_master(folder, *args, **kwargs)

        with patch("sim2rim.export.formats.export_from_master", partial), self.assertRaisesRegex(RuntimeError, "disk full"):
            self.run_phase("finish", more)
        self.assertTrue(is_clip_done(self.root, cfg))
        for view in view_dirs(self.root):
            self.assertFalse(Path(view, "labels/coco").exists())
        with patch("sim2rim.pipeline.prepare_clip", side_effect=AssertionError("resimulated")):
            self.run_phase("all", more)
        self.assertTrue(is_clip_done(self.root, replace(cfg, formats=["events", "coco", "mot"])))
        for view in view_dirs(self.root):
            self.assertTrue(Path(view, "labels/coco/instances_keypoints.json").is_file())

    def test_partial_render_cannot_reuse_stale_frames_or_publish(self):
        cfg = replace(self.cfg, render=True, video_only=True)
        self.run_phase("prepare", cfg)

        def rgb(cfg, folder, stage, views, **kwargs):
            self.assertEqual(stage, "rgb")
            for view in views:
                frames = Path(view, "frames")
                frames.mkdir()
                for i in range(count):
                    (frames / f"rgb_{i + 1:04d}.jpg").write_bytes(b"test")

        with patch("sim2rim.pipeline.run_blender", rgb):
            count = 3
            self.run_phase("render", cfg)
            count = 2
            with self.assertRaisesRegex(RuntimeError, "all requested frames"):
                self.run_phase("render", cfg)
        self.assertTrue(is_phase_done(self.root, "render", cfg))
        Path(view_dirs(self.root)[1], "frames/rgb_0002.jpg").unlink()
        self.assertFalse(is_phase_done(self.root, "render", cfg))
        with self.assertRaisesRegex(ValueError, "render passes"):
            self.run_phase("finish", cfg)

    def test_offline_finish_and_resume_detects_replaced_shared_asset(self):
        cfg = replace(self.cfg, prune_intermediates=True)

        def scene(*args):
            value = small_scene(*args)
            value["env"]["hdri"] = "@assets/sky.hdr"
            return value

        shared = self.root.parent / "sky.hdr"
        with patch("sim2rim.pipeline.randomize_scene", scene), patch.dict(os.environ, SIM2RIM_ASSETS_DIR=str(self.root.parent)):
            shared.write_bytes(b"sky")
            self.run_phase("prepare", cfg)
            shared.unlink()
            self.assertFalse(is_phase_done(self.root, "prepare", cfg))
            self.run_phase("finish", cfg)
            self.run_phase("finish", cfg)
            self.assertTrue(is_clip_done(self.root, cfg))
            shared.write_bytes(b"changed")
            self.assertFalse(is_clip_done(self.root, cfg))

    def test_repair_postprocessed_render_and_add_crops_after_dropping_frames(self):
        from PIL import Image

        cfg = replace(self.cfg, render=True, id_pass=False)

        def rgb(cfg, folder, stage, views, **kwargs):
            for view in views:
                frames = Path(view, "frames")
                frames.mkdir()
                for i in range(3):
                    Image.new("RGB", (320, 180)).save(frames / f"rgb_{i + 1:04d}.jpg")
                Path(view, "render_labels.json").write_text(json.dumps({"frames": [{"objects": {}}] * 3}))

        def encode(folder, fps):
            Path(folder, "video.mp4").write_bytes(b"movie")

        with patch("sim2rim.pipeline.run_blender", side_effect=rgb) as render, patch("sim2rim.pipeline.encode_video", encode):
            self.run_phase("prepare", cfg)
            self.run_phase("render", cfg)
            self.run_phase("finish", cfg)
            path = Path(view_dirs(self.root)[0], "labels/events/Labels-v2.json")
            path.unlink()
            self.run_phase("finish", cfg)
            self.assertTrue(path.is_file())
            dropped = replace(cfg, keep_frames=False)
            self.run_phase("finish", dropped)
            self.assertEqual(render.call_count, 1)
            more = replace(dropped, formats=["events", "crops"])
            self.assertFalse(is_phase_done(self.root, "prepare", more))
            with self.assertRaisesRegex(FileNotFoundError, "Re-render"):
                self.run_phase("finish", more)
            self.run_phase("all", more)
            self.assertEqual(render.call_count, 2)
            self.assertTrue(is_clip_done(self.root, more))
            self.assertTrue(Path(view_dirs(self.root)[0], "labels/crops/crops.jsonl").is_file())

    def test_combined_render_routes_ray_labels_separately_from_gpu_frames(self):
        cases = (("gpu", "1", True, False, {("rgb_id", "gpu"), ("labels", "cpu")}),
                 ("gpu", "1", False, False, {("rgb", "gpu"), ("labels", "cpu")}),
                 ("gpu", "1", True, True, {("rgb", "gpu")}),
                 ("gpu", "0", False, False, {("rgb_labels", "gpu")}),
                 ("cpu", "1", True, False, {("all", "cpu")}))
        for device, split, masks, video, expected in cases:
            cfg = replace(self.cfg, render=True, id_pass=masks, video_only=video)
            env = {"SIM2RIM_DEVICE": device, "SIM2RIM_SPLIT_LABELS": split}
            with (self.subTest(device=device, split=split, masks=masks, video=video),
                  patch("sim2rim.pipeline.run_blender") as run,
                  patch("sim2rim.pipeline._complete_passes", return_value=True),
                  patch("sim2rim.export.post.postprocess_frames"),
                  patch("sim2rim.pipeline.finish_clip")):
                generate_clip(cfg, self.root, progress=lambda _: None, env=env)
                self.assertEqual({(c.kwargs["stage"], c.kwargs["env"]["SIM2RIM_DEVICE"]) for c in run.call_args_list},
                                 expected)
                self.assertEqual(env["SIM2RIM_DEVICE"], device)
