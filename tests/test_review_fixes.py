"""Regression tests for review fixes: bulk recipes/resume/shards, backend timeouts, and label exporters."""
from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from sim2rim.camera import floor_homography
from sim2rim.cli import main as cli_main
from sim2rim.export.bulk import BulkSpec, export_shards, plan_bulk, run_bulk
from sim2rim.export.formats import write_ava
from sim2rim.export.master import INST_VALUES, InstanceMaskStore, _court_kp_set, _instance_palette, mask_rle
from sim2rim.pipeline import BlenderDaemon, ClipConfig, is_clip_done, run_blender
from tests.test_bulk import _fake_rendered_clip


class BulkCliSpecTests(unittest.TestCase):
    def _run(self, argv):
        seen = {}

        def fake_run_bulk(spec, **_kw):
            seen["spec"] = spec
            return {}

        with patch("sim2rim.cli.run_bulk", fake_run_bulk):
            cli_main(argv)
        return seen["spec"]

    def test_recipe_values_survive_unless_flag_is_typed(self):
        with tempfile.TemporaryDirectory() as tmp:
            spec_p = Path(tmp, "r.json")
            spec_p.write_text(json.dumps(dict(out_dir="x", n_clips=4, shard_size=7, hf_export=True, resume=False,
                                              retries=5, seed0=50, base=dict(renderer="eevee", fps=24))))
            s = self._run(["bulk", "--out", tmp, "--spec", str(spec_p)])
            self.assertEqual((s.shard_size, s.hf_export, s.resume, s.retries, s.seed0), (7, True, False, 5, 50))
            self.assertEqual((s.base.renderer, s.base.fps), ("eevee", 24))
            s = self._run(["bulk", "--out", tmp, "--spec", str(spec_p), "--renderer", "cycles", "--shard-size", "100",
                           "--seed", "0"])
            self.assertEqual((s.base.renderer, s.shard_size, s.seed0, s.hf_export), ("cycles", 100, 0, True))


class ResumeFingerprintTests(unittest.TestCase):
    def test_changed_config_is_not_done(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = ClipConfig(seed=3, duration=4.0, fps=24.0, overlay=False, formats=["coco", "mot"])
            _fake_rendered_clip(cfg, tmp)
            self.assertTrue(is_clip_done(tmp, cfg))
            self.assertTrue(is_clip_done(tmp, ClipConfig(**{**cfg.__dict__, "overlay": True})))  # storage-only field
            self.assertTrue(is_clip_done(tmp, ClipConfig(**{**cfg.__dict__, "formats": ["coco"]})))  # subset
            self.assertFalse(is_clip_done(tmp, ClipConfig(**{**cfg.__dict__, "formats": ["coco", "yolo"]})))
            self.assertFalse(is_clip_done(tmp, ClipConfig(**{**cfg.__dict__, "duration": 6.0})))
            self.assertFalse(is_clip_done(tmp, ClipConfig(**{**cfg.__dict__, "environment": "gym"})))
            self.assertFalse(is_clip_done(tmp, ClipConfig(**{**cfg.__dict__, "renderer": "eevee"})))

    def test_legacy_marker_compares_recorded_fields(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = ClipConfig(seed=3, duration=4.0, fps=24.0, formats=["coco"])
            _fake_rendered_clip(cfg, tmp)
            marker = Path(tmp, "_DONE.json")
            meta = json.loads(marker.read_text())
            meta.pop("fingerprint")
            marker.write_text(json.dumps(meta))
            self.assertTrue(is_clip_done(tmp, cfg))
            self.assertFalse(is_clip_done(tmp, ClipConfig(**{**cfg.__dict__, "fps": 30.0})))


class SplitValidationTests(unittest.TestCase):
    def test_overlapping_splits_rejected_outside_the_string_parser(self):
        with self.assertRaises(ValueError):
            BulkSpec(out_dir="x", splits={"train": (0, 10), "test": (5, 10)}).validate()
        with self.assertRaises(ValueError):
            BulkSpec(out_dir="x", n_clips=30, split_seed_stride=10).validate()
        rows = plan_bulk(BulkSpec(out_dir="x", splits={"train": (0, 5), "test": (5, 5)}))
        self.assertEqual(len({r["seed"] for r in rows}), 10)


class ShardExportTests(unittest.TestCase):
    def _clips(self, root, seeds):
        rows = []
        for s in seeds:
            rel = f"clips/train/clip_{s:07d}"
            cfg = ClipConfig(seed=s, duration=1.0, fps=24.0, overlay=False, formats=["coco", "yolo", "mot"])
            _fake_rendered_clip(cfg, str(Path(root, rel)))
            rows.append(dict(clip_id=f"train_{s:07d}", split="train", seed=s, rel_dir=rel, config=cfg.__dict__))
        return rows

    def test_reshard_after_resume_has_no_duplicates_and_unique_coco_ids(self):
        with tempfile.TemporaryDirectory() as tmp:
            rows = self._clips(tmp, [0, 2, 3])
            export_shards(tmp, rows, shard_size=2, formats=["coco", "yolo", "mot"])
            rows = sorted(rows + self._clips(tmp, [1]), key=lambda r: r["seed"])
            export_shards(tmp, rows, shard_size=2, formats=["coco", "yolo", "mot"])
            labels = sorted(p.name for p in Path(tmp, "splits/train/yolo/detect").glob("shard_*/labels/*.txt"))
            self.assertEqual(len(labels), 4)
            self.assertEqual(len(set(labels)), 4)
            ids = []
            for shard in sorted(Path(tmp, "splits/train/coco").glob("instances_keypoints_shard_*.json")):
                js = json.loads(shard.read_text())
                ids += [im["id"] for im in js["images"]]
            self.assertEqual(len(ids), len(set(ids)))
            for yaml_p in (Path(tmp, "splits/train/yolo/detect/data.yaml"), Path(tmp, "splits/yolo_detect.yaml")):
                txt = yaml_p.read_text()
                self.assertIn("train:", txt)
                self.assertIn("val:", txt)
                self.assertNotIn("path:", txt)

    def test_rare_event_clip_retried_with_deeper_search(self):
        with tempfile.TemporaryDirectory() as tmp:
            calls = []

            class Backend:
                def run_clips(self, jobs, progress=print):
                    out = []
                    for cfg, cdir in jobs:
                        calls.append(cfg.max_event_attempts)
                        if cfg.max_event_attempts < 32:
                            out.append((cdir, "EventNotFound: no block"))
                        else:
                            _fake_rendered_clip(cfg, cdir)
                            out.append((cdir, None))
                    return out

            spec = BulkSpec(out_dir=tmp, n_clips=1, split_ratios={"train": 1.0}, event_mix={"block": 1.0}, merge=False)
            res = run_bulk(spec, backend=Backend(), progress=lambda *a: None)
            self.assertEqual(calls, [8, 32])
            self.assertEqual(res["failed"], 0)
            self.assertEqual(res["succeeded"], 1)


class BlenderTimeoutTests(unittest.TestCase):
    def test_subprocess_timeout(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = ClipConfig(blender_cmd=f"{sys.executable} -c 'import time; time.sleep(30)'")
            with patch.dict(os.environ, {"SIM2RIM_BLENDER_TIMEOUT": "1", "SIM2RIM_BLENDER_DAEMON": "0"}):
                with self.assertRaises(TimeoutError):
                    run_blender(cfg, tmp)

    def test_daemon_timeout_kills_hung_job(self):
        with tempfile.TemporaryDirectory() as tmp:
            hang = [sys.executable, "-c", "import sys, time\nfor _ in sys.stdin: time.sleep(30)"]
            d = BlenderDaemon(hang)
            try:
                with self.assertRaises(TimeoutError):
                    d.run_job({"clip_dir": tmp}, os.path.join(tmp, "log.txt"), timeout=1.0)
                self.assertIsNone(d.proc)
            finally:
                d.close()


class RigPoseSpeedupTests(unittest.TestCase):
    def test_skin_matches_add_at_reference_bit_for_bit(self):
        from sim2rim.render.rig_pose import _skin

        def reference(hand_mesh, transforms):  # the pre-optimisation implementation
            verts, names, bone_ids, vertex_ids, weights = hand_mesh
            known = [names.index(n) for n in transforms if n in names]
            sel = np.isin(bone_ids, known)
            total = np.bincount(vertex_ids[sel], weights=weights[sel], minlength=len(verts))
            use = total > 0.5
            T = len(next(iter(transforms.values()))[0])
            skin = np.zeros((T, len(verts), 3))
            for n, (delta, head, rh) in transforms.items():
                if n not in names:
                    continue
                m = (bone_ids == names.index(n)) & use[vertex_ids]
                ids = vertex_ids[m]
                w = weights[m] / total[ids]
                np.add.at(skin, (slice(None), ids), ((delta @ (verts[ids] - rh).T).transpose(0, 2, 1) + head[:, None]) * w[None, :, None])
            return skin[:, use]

        rng = np.random.default_rng(3)
        V, B, T = 300, 6, 40
        names = [f"b{i}" for i in range(B)]
        vid = np.repeat(np.arange(V), 2)
        bid = np.concatenate([rng.choice(B, 2, replace=False) for _ in range(V)])
        w = rng.uniform(0.2, 1.0, len(vid))
        w[rng.random(len(w)) < 0.05] = 0.01  # some vertices fall below the 0.5 total-weight cut
        mesh = (rng.normal(size=(V, 3)), names, bid, vid, w)
        tr = {n: (rng.normal(size=(T, 3, 3)), rng.normal(size=(T, 3)), rng.normal(size=3)) for n in names[:-1]}
        self.assertTrue(np.array_equal(_skin(mesh, tr), reference(mesh, tr)))


class LabelExportTests(unittest.TestCase):
    def test_ava_uses_integer_seconds_and_keeps_5hz(self):
        with tempfile.TemporaryDirectory() as tmp:
            obj = dict(in_view=True, bbox=[10, 10, 50, 90], movement="run", action="dribble", track_id=3)
            frames = [dict(frame=i, objects=[obj]) for i in range(60)]
            write_ava(tmp, dict(width=100, height=100, fps=24.0, clip_id="c"), frames)
            rows = Path(tmp, "labels/ava/actions.csv").read_text().split()
            self.assertEqual(sorted({r.split(",")[1] for r in rows}), ["0", "1", "2"])
            dense = Path(tmp, "labels/ava/actions_5hz.csv").read_text().split()
            self.assertGreater(len(dense), len(rows))

    def test_floor_landmark_needs_floor_pixels(self):
        K = np.array([[100.0, 0, 50], [0, 100.0, 50], [0, 0, 1]])
        R, t = np.eye(3), np.array([0.0, 0.0, 10.0])
        xyz = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 1.0, 0.5]])
        samples = np.array([INST_VALUES["floor"], 0, 3, 0])  # floor, unlabelled scenery, person, raised point
        _, vis = _court_kp_set(xyz, K, R, t, None, 100, 100, None, samples)
        self.assertEqual(vis, [2, 1, 1, 2])

    def test_mask_store_keeps_only_summaries(self):
        with tempfile.TemporaryDirectory() as tmp:
            os.makedirs(Path(tmp, "frames_id"))
            colors = {"person_0": (255, 0, 0), "ball": (0, 255, 0), "floor": (0, 0, 255)}
            rng = np.random.default_rng(0)
            for fi in range(3):
                im = np.zeros((40, 60, 4), np.uint8)
                im[..., 3] = 255
                im[..., 2] = 255
                y, x = rng.integers(0, 20), rng.integers(0, 30)
                im[y:y + 15, x:x + 10, :3] = (255, 0, 0)
                Image.fromarray(im).save(Path(tmp, "frames_id", f"id_{fi + 1:04d}.png"))
            K = np.array([[50.0, 0, 30.0], [0, 50.0, 20.0], [0, 0, 1]])  # cx = W/2, cy = H/2 as sim2rim cameras
            gt = {"cam_K": np.tile(K, (3, 1, 1))}
            store = InstanceMaskStore(tmp)
            out = store.decode_all(3, _instance_palette(colors), gt, [None] * 3, [1, INST_VALUES["ball"]],
                                   sample_points=lambda fi: [[0.5, 0.5], [-1, 0]], rle_ids=[1])
            self.assertEqual(store.cache, {})
            for fi, (inst, _, counts, bboxes, samples) in enumerate(out):
                self.assertIsNone(inst)
                full = store.get(fi + 1)
                self.assertEqual(store.rle(fi + 1, 1, bboxes[1]), mask_rle(full, 1, bboxes[1]))
                self.assertEqual(int(counts[1]), int((full == 1).sum()))
                self.assertEqual(int(samples[1]), -1)

    def test_floor_homography_is_finite_when_origin_depth_is_zero(self):
        K = np.array([[1000.0, 0, 640], [0, 1000.0, 360], [0, 0, 1]])
        Hm = floor_homography(K, np.eye(3), np.array([1.0, 2.0, 0.0]))
        self.assertTrue(np.isfinite(Hm).all())


if __name__ == "__main__":
    unittest.main()
