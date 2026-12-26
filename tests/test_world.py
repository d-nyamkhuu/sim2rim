"""World timeline, calibration, rendered pose and format reuse regressions."""
from __future__ import annotations

import json
import os
import tarfile
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

from sim2rim.camera import project
from sim2rim.clip import Clip
from sim2rim.core.skeleton import BONES, J
from sim2rim.export.formats import export_all, export_from_master, write_court_masks
from sim2rim.export.hf import _iter_annotation_files, _write_tar_shard
from sim2rim.export.master import build_master
from sim2rim.pipeline import ClipConfig, generate_clip, is_clip_done, is_phase_done, mark_clip_done, prepare_clip, prune_clip
from sim2rim.world import WORLD_VERSION


def _scene(cfg, game, rng, folder, environment):
    people = [{"pid": p.pid, "jersey_color": [1, 0, 0], "human_npz": "@assets/body.npz"} for p in game.people]
    return {"env": {"type": environment}, "people": people, "teams": [], "ball": {}, "court_style": {}, "hoop": {}}


class WorldTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.cfg = ClipConfig(seed=1, duration=.1, fps=30, start="inbound", environment="outdoor", court="nba",
                              camera="tactical_wide", lens_distortion=True, width=320, height=180, quality="preview",
                              fixed_clock=True, mpfb=False, render=False, formats=[], overlay=False)
        self.rig = replace(self.cfg, camera=None, cameras=["broadcast_main", self.cfg.camera])

    def prepare(self, cfg):
        folder = self.root / ("rig" if cfg.cameras else "single")
        with patch("sim2rim.pipeline.randomize_scene", side_effect=_scene):
            prepare_clip(cfg, folder, progress=lambda _: None)
        return Clip(folder)

    def assert_reprojects(self, folder, world):
        _, frames = build_master(folder, rendered=True, id_pass=False)
        for i, row in enumerate(frames):
            cam = row["camera"]
            K, R = (np.reshape(cam[k], (3, 3)) for k in ("K", "R"))
            for k, actor in enumerate(row["objects"]):
                xyz = np.reshape(actor["keypoints_3d"], (-1, 3))
                np.testing.assert_array_equal(xyz, world.arrays["landmarks"][i, k])
                uv, _ = project(K, R, cam["t"], xyz, cam["dist_coeffs"])
                np.testing.assert_allclose(uv.ravel(), actor["keypoints_2d"], atol=1e-9)
            uv, _ = project(K, R, cam["t"], row["ball"]["xyz"], cam["dist_coeffs"])
            np.testing.assert_allclose(uv[0], row["ball"]["uv"], atol=1e-9)
        return frames

    def test_shared_rendered_world_projection_and_slice(self):
        single, rig = self.prepare(self.cfg), self.prepare(self.rig)
        self.assertEqual(rig.views[1].world_path, rig.world_path)
        shard = self.root / "test.tar"
        _write_tar_shard(shard, [("train_rig_" + v.path.name, str(v)) for v in rig.views], _iter_annotation_files, mode="w")
        with tarfile.open(shard) as tf:
            self.assertEqual([p for p in tf.getnames() if p.endswith("world.npz")], ["train_rig/world.npz"])
        world = single.load_world()
        self.assertEqual(world.meta["input_key"], rig.load_world().meta["input_key"])
        self.assertEqual(world.meta["version"], WORLD_VERSION)
        self.assertEqual(world.meta["court"]["name"], "nba")
        self.assertEqual(world.meta["events"], single.scene["events"])
        self.assertEqual(world.meta["people"][0]["jersey_color"], [1, 0, 0])
        self.assertEqual(world.meta["clock"]["tick_hz"], 120)
        self.assertEqual(world.meta["pose_source"], "simulation")
        np.testing.assert_array_equal(world.arrays["track_ids"], [p["pid"] for p in single.scene["people_meta"]])
        self.assertEqual(world.arrays["foot_contact"].shape, (3, 13, 2))
        np.testing.assert_array_equal(world.arrays["timestamps"], np.arange(3) / 30)
        for clip in (single, rig):
            w = clip.load_world()
            landmarks = w.arrays["joints"].copy()
            landmarks[:, :, J["r_wrist"], 2] += .14
            rigs = [{"pid": int(pid), "bones": ["hand_r"]} for pid in w.arrays["track_ids"]]
            transforms = np.broadcast_to(np.eye(4)[:3], (3, len(rigs), 3, 4)).copy()
            transforms[..., 3] = landmarks[:, :, J["r_wrist"]]
            w.set_rendered_pose(landmarks, rigs, transforms)
            w.save(clip.world_path)
        world = rig.load_world()
        self.assertEqual(world.meta["pose_source"], "rendered")
        for key in ("joints", "landmarks", "bone_transforms", "rig_transforms", "hand_ball_gap"):
            np.testing.assert_array_equal(world.arrays[key], single.load_world().arrays[key])
        for idx, (head, tail) in enumerate(BONES):
            matrix = world.arrays["bone_transforms"][:, :, idx]
            np.testing.assert_allclose(matrix[..., 3], world.arrays["landmarks"][:, :, J[head]])
            np.testing.assert_allclose(matrix[..., 3] + matrix[..., 1], world.arrays["landmarks"][:, :, J[tail]], atol=1e-6)
        np.testing.assert_array_equal(world.view(self.cfg.camera)["joints"], world.arrays["joints"])
        np.testing.assert_array_equal(world.view(self.cfg.camera, rendered=True)["joints"], world.arrays["landmarks"])
        self.assertEqual(self.assert_reprojects(single, world), self.assert_reprojects(rig.views[1], world))
        self.assert_reprojects(rig.views[0], world)
        sliced = rig.views[1].slice(1, 2, self.root / "trimmed")
        self.assertEqual(list(sliced.load_world().meta["cameras"]), [self.cfg.camera])
        np.testing.assert_array_equal(sliced.load_gt()["timestamps"], [0, 1 / 30])
        np.testing.assert_array_equal(sliced.load_world().arrays["joints"], world.arrays["joints"][1:])

    def test_legacy_overrides_and_overscan_visibility(self):
        for clip in (self.prepare(self.cfg), self.prepare(self.rig).views[1]):
            clip.world_path.unlink()
            gt = clip.load_gt()
            # A pinhole point just beyond the sensor maps inside the overscanned barrel image.
            gt["cam_K"][:] = [[320, 0, 160], [0, 320, 90], [0, 0, 1]]
            gt["cam_R"][:] = np.eye(3)
            gt["cam_t"][:] = 0
            gt["dist_coeffs"][:] = [-.15, .02, 0, 0, 0]
            np.savez(clip.gt_path, **gt)
            xyz = [-161 / 32, 0, 10]
            obj = {"kp3d": {"nose": xyz}, "kp_vis": [2] * len(J)}
            (clip.path / "render_labels.json").write_text(json.dumps({"frames": [{"objects": {"person_0": obj}}]}))
            _, frames = build_master(clip, rendered=True, id_pass=False)
            person = frames[0]["objects"][0]
            np.testing.assert_array_equal(np.reshape(person["keypoints_3d"], (-1, 3))[J["nose"]], xyz)
            self.assertGreater(person["keypoints_2d"][2 * J["nose"]], 0)
            self.assertEqual(person["keypoints_vis"][J["nose"]], 2)

    def test_court_mask_includes_overscanned_centre_line(self):
        # Move the centre line to pinhole x = -1, still visible after barrel distortion.
        camera = {"K": [320., 0., 160., 0., 320., 90., 0., 0., 1.], "R": np.diag([1., -1., -1.]),
                  "t": [-161 / 32, 0., 10.], "dist_coeffs": [-.15, .02, 0., 0., 0.]}
        for enabled in (False, True):
            clip = {"width": 320, "height": 180, "court": {"name": "nba"}, "lens_overscan": enabled}
            write_court_masks(self.root, clip, [{"frame": 0, "camera": camera}])
            with Image.open(self.root / "labels/court_lines/lines_0001.png") as mask:
                self.assertEqual(bool(mask.getpixel((4, 90))), enabled)

    def test_format_change_reuses_pruned_render_and_invalidates_changed_assets(self):
        cfg = replace(self.cfg, render=True, keep_frames=False, prune_intermediates=True)
        with patch.dict(os.environ, SIM2RIM_ASSETS_DIR=str(self.root)):
            asset = self.root / "body.npz"
            asset.write_bytes(b"first")
            clip = self.prepare(cfg)
            (clip.path / "video.mp4").touch()
            (clip.path / "frames_id").mkdir()
            for i in range(3):
                Image.new("RGBA", (320, 180), (120, 20, 20, 255)).save(clip.path / f"frames_id/id_{i + 1:04d}.png")
            data = {"frames": [{"objects": {}}] * 3, "id_colors": {"person_0": [120, 20, 20]}}
            (clip.path / "render_labels.json").write_text(json.dumps(data))
            export_all(clip, formats=[], rendered=True)
            prune_clip(clip, keep_frames=False)
            mark_clip_done(clip, cfg)
            before = json.loads((clip.path / "_DONE.json").read_text())["stage_keys"]
            cfg = replace(cfg, formats=["coco", "events"])
            with patch("sim2rim.pipeline.prepare_clip", side_effect=AssertionError("reran simulation")), \
                    patch("sim2rim.pipeline.run_blender", side_effect=AssertionError("reran renderer")):
                for phase in ("prepare", "cpu-build", "render"):
                    self.assertTrue(is_phase_done(clip, phase, cfg))
                    generate_clip(cfg, clip, progress=lambda _: None, phase=phase)
                self.assertFalse(is_phase_done(clip, "finish", cfg))
                generate_clip(cfg, clip, progress=lambda _: None, phase="finish")
                generate_clip(replace(cfg, formats=["events"]), clip, progress=lambda _: None)
            self.assertTrue(is_clip_done(clip, cfg))
            after = json.loads((clip.path / "_DONE.json").read_text())["stage_keys"]
            self.assertEqual(before["render"], after["render"])
            self.assertNotEqual(before["export"], after["export"])
            self.assertTrue((clip.path / "labels/events/Labels-v2.json").is_file())
            anns = json.loads((clip.path / "labels/coco/instances_keypoints.json").read_text())["annotations"]
            self.assertTrue(any("segmentation" in ann for ann in anns))
            with self.assertRaisesRegex(FileNotFoundError, "RGB frame"):
                export_from_master(clip, ["crops"])
            (clip.path / "labels/masks/inst_0001.png").unlink()
            with self.assertRaisesRegex(FileNotFoundError, "instance mask"):
                export_from_master(clip, ["court"])
            previous = clip.scene
            clip.scene_path.write_text(json.dumps(dict(previous, env={"type": "arena"})))
            self.assertFalse(is_clip_done(clip, cfg))
            clip.scene_path.write_text(json.dumps(previous))
            asset.write_bytes(b"second")
            self.assertFalse(is_clip_done(clip, cfg))
            asset.write_bytes(b"first")
            clip.gt_path.unlink()
            self.assertFalse(is_clip_done(clip, cfg))

    @unittest.skipUnless(os.environ.get("SIM2RIM_TEST_BLENDER") == "1", "requires Blender Python and MakeHuman")
    def test_blender_shared_pose_and_masks(self):
        from sim2rim.export.post import postprocess_frames
        from sim2rim.render.blender_main import main
        results = []
        for cfg in (self.cfg, self.rig):
            dest = self.root / ("rig" if cfg.cameras else "single")
            prepare_clip(replace(cfg, render=True, samples=1), dest, progress=lambda _: None)
            clip = Clip(dest)
            main([str(clip.views[0]), "--views", ",".join(map(str, clip.views)), "--stage", "all"])
            world = clip.load_world()
            self.assertEqual(world.meta["pose_source"], "rendered")
            self.assertGreater(np.max(np.abs(world.arrays["landmarks"] - world.arrays["joints"])), .01)
            self.assertGreater(world.arrays["rig_transforms"].shape[1], 13)
            for view in clip.views:
                postprocess_frames(str(view))
                self.assert_reprojects(view, world)
                _, rows = export_all(view, formats=[], rendered=True)
                self.assertGreater(sum(p["visible_pixels"] for p in rows[0]["objects"]), 0)
                if view.scene["camera"] == self.cfg.camera:
                    masks = [np.array(Image.open(p)) for p in sorted((view.path / "labels/masks").glob("inst_*.png"))]
                    results.append((world.arrays["rig_transforms"], rows, masks))
        np.testing.assert_array_equal(results[0][0], results[1][0])
        self.assertEqual(results[0][1], results[1][1])
        np.testing.assert_array_equal(results[0][2], results[1][2])


if __name__ == "__main__":
    unittest.main()
