"""Tests for new broadcast cameras, multiview venue clearance, portable paths, decoupled CPU/GPU phases, and HF export."""
from __future__ import annotations

import importlib
import json
import os
from pathlib import Path
import shutil
import sys
import tarfile
import tempfile
import types
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from sim2rim.camera import CAMERA_TYPES, CameraOperator
from sim2rim.cli import main as cli_main
from sim2rim.core.court import get_court
from sim2rim.core.paths import clip_root_dir, portabilize_scene, resolve_scene_paths
from sim2rim.export.bulk import BulkSpec, parse_worker_slice, plan_bulk, run_bulk
from sim2rim.export.formats import export_all
from sim2rim.export.hf import export_hf_dataset
from sim2rim.export.post import _frame_pool, look_params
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
from sim2rim.sim.scenarios import PHASE_STARTS


def _import_arena_with_bpy_stub():
    """Import `sim2rim.render.arena` in pure-Python test environments without Blender."""
    if "bpy" in sys.modules:
        import sim2rim.render.arena as arena
        return arena
    fake_bpy = types.ModuleType("bpy")
    with patch.dict(sys.modules, {"bpy": fake_bpy}):
        sys.modules.pop("sim2rim.render.bl_dsl", None)
        sys.modules.pop("sim2rim.render.arena", None)
        return importlib.import_module("sim2rim.render.arena")


def _dummy_frames(n: int = 12):
    pos = np.zeros((10, 2))
    pos[:, 0] = np.linspace(-4, 4, 10)
    vel = np.zeros((10, 2))
    return [
        dict(ball_pos=np.array([0.0, 0.0, 1.5]), ball_vel=np.zeros(3), pos=pos, vel=vel,
             ball_state="dribble", attack_side=1, dead=False, ball_holder=0, cut=False)
        for _ in range(n)
    ]


class BroadcastCameraTests(unittest.TestCase):
    def test_new_broadcast_cameras_positions_tracking_and_director_rule(self):
        for cam in ("broadcast_left", "broadcast_right", "broadcast_opposite"):
            self.assertIn(cam, CAMERA_TYPES)
        court = get_court("nba")
        frames = _dummy_frames(15)

        left = CameraOperator(court, np.random.default_rng(1), kind="broadcast_left", fps=24.0).track(frames)
        right = CameraOperator(court, np.random.default_rng(2), kind="broadcast_right", fps=24.0).track(frames)
        opp = CameraOperator(court, np.random.default_rng(3), kind="broadcast_opposite", fps=24.0).track(frames)

        # Left/right wing sit on -y broadcast sideline at negative/positive x; opposite sits on +y sideline
        self.assertLess(left[0].pos[0], -4.5)
        self.assertLess(left[0].pos[1], -court.half_width - 9.0)
        self.assertGreater(right[0].pos[0], 4.5)
        self.assertLess(right[0].pos[1], -court.half_width - 9.0)
        self.assertGreater(opp[0].pos[1], court.half_width + 9.0)
        # All three look toward the court (z downward, y inward)
        self.assertGreater(left[0].fwd[1], 0.3)
        self.assertGreater(right[0].fwd[1], 0.3)
        self.assertLess(opp[0].fwd[1], -0.3)
        # Broadcast look_params treats all three as broadcast cameras (eligible for scorebug / subtle broadcast noise)
        for cam in ("broadcast_left", "broadcast_right", "broadcast_opposite"):
            saw_bug = any(look_params(s, cam)["scorebug"] for s in range(25))
            self.assertTrue(saw_bug, f"{cam} should be broadcast-eligible in post.look_params")

        # Director obeys the 180-degree axis rule: includes slash wing cams, never picks broadcast_opposite
        op = CameraOperator(court, np.random.default_rng(7), kind="director", fps=24.0)
        picks = {op._director_pick(i) for i in range(400)}
        self.assertIn("broadcast_left", picks)
        self.assertIn("broadcast_right", picks)
        self.assertNotIn("broadcast_opposite", picks)


class VenueClearanceTests(unittest.TestCase):
    def test_arena_gym_and_outdoor_clearance_for_opposite_multiview(self):
        arena = _import_arena_with_bpy_stub()
        L, W = 14.3, 7.6

        # Single-sideline camera still skips only its own side
        cp_near = np.array([[0.0, -(W + 14.0), 8.0]])
        env = {}
        skip_near = arena.compute_skip_stands(env, cp_near, L, W, side_margin=2.5, keep_both_sides=True)
        self.assertEqual(skip_near, {"near"})

        # Opposite-sideline multiview keeps BOTH stands built in arena (uses camera-bay cutouts instead of blank walls)
        cp_both = np.array([[0.0, -(W + 14.0), 8.0], [0.0, W + 14.0, 8.0]])
        env_both = {}
        skip_both = arena.compute_skip_stands(env_both, cp_both, L, W, side_margin=2.5, keep_both_sides=True)
        self.assertNotIn("near", skip_both)
        self.assertNotIn("far", skip_both)

        # Camera-bay cutouts clear obstructed rows around the camera while retaining the bulk of the stand/crowd
        st = arena.Stand("far", L, W, 50.0, 4.2, 0.95, 16, 0.85, 0.40, front_apron=0.58)
        all_pos, _, _, _ = st.spots()
        low_cam = np.array([[0.0, W + 16.0, 6.2]])
        kept_pos, _, _, _ = st.spots(cam_pos=low_cam)
        self.assertLess(len(kept_pos), len(all_pos))  # bay was cleared
        self.assertGreater(len(kept_pos), len(all_pos) * 0.6)  # majority of crowd remains intact

        # Gym: high broadcast cameras (z >= 6m) clear bleachers on BOTH sides; low courtside camera still skips
        self.assertEqual(arena.compute_skip_stands({}, cp_both, L, W, side_margin=2.0, max_side_z=4.6), set())
        cp_low = np.array([[0.0, -(W + 2.5), 1.4]])
        self.assertEqual(arena.compute_skip_stands({}, cp_low, L, W, side_margin=2.0, max_side_z=4.6), {"near"})

        # Outdoor fences: avoid obstructing +y camera
        self.assertEqual(set(arena.outdoor_fence_sides(cp_near, W)), {"far", "left", "right"})
        cp_far = np.array([[0.0, W + 14.0, 8.0]])
        self.assertEqual(set(arena.outdoor_fence_sides(cp_far, W)), {"near", "left", "right"})
        self.assertEqual(set(arena.outdoor_fence_sides(cp_both, W)), {"left", "right"})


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


class BlenderMainBlendHandoffTests(unittest.TestCase):
    def test_save_and_load_compressed_blend_roundtrip(self):
        """Verify `_save_scene_blend` writes compressed portable blend + metadata and `_load_scene_blend` restores it."""
        with tempfile.TemporaryDirectory() as tmp:
            clip = Path(tmp) / "clip"
            (clip / "assets").mkdir(parents=True)
            floor_img = clip / "assets" / "floor.png"
            floor_img.write_bytes(b"png")
            ext_img = Path(tmp) / "skin.png"
            ext_img.write_bytes(b"skin")

            class _Scene(dict):
                camera = types.SimpleNamespace(name="cam", data=types.SimpleNamespace())

            scene = _Scene()
            saved = {}

            class _Img:
                def __init__(self, path, source="FILE"):
                    self.filepath = str(path)
                    self.source = source
                    self.packed_file = None
                    self.packed = False

                def pack(self):
                    self.packed = True
                    self.packed_file = b"packed"

            img_local = _Img(floor_img)
            img_ext = _Img(ext_img)
            objs = {
                "p0_body": types.SimpleNamespace(name="p0_body"),
                "ball": types.SimpleNamespace(name="ball"),
                "rim_L": types.SimpleNamespace(name="rim_L"),
            }

            fake_bpy = types.ModuleType("bpy")
            fake_bpy.context = types.SimpleNamespace(scene=scene)
            fake_bpy.data = types.SimpleNamespace(images=[img_local, img_ext], objects=objs)
            fake_bpy.path = types.SimpleNamespace(abspath=lambda p: p)

            def _save_as_mainfile(filepath, compress=False, relative_remap=True):
                saved["filepath"] = filepath
                saved["compress"] = compress
                saved["relative_remap"] = relative_remap
                Path(filepath).write_bytes(b"BLEND")

            def _open_mainfile(filepath):
                saved["opened"] = filepath

            fake_bpy.ops = types.SimpleNamespace(
                wm=types.SimpleNamespace(save_as_mainfile=_save_as_mainfile, open_mainfile=_open_mainfile)
            )
            fake_mathutils = types.ModuleType("mathutils")
            fake_mathutils.__path__ = []
            fake_mathutils.Matrix = object
            fake_mathutils.Vector = object
            fake_bvhtree = types.ModuleType("mathutils.bvhtree")
            fake_bvhtree.BVHTree = object
            fake_kdtree = types.ModuleType("mathutils.kdtree")
            fake_kdtree.KDTree = object

            with patch.dict(sys.modules, {"bpy": fake_bpy, "mathutils": fake_mathutils,
                                          "mathutils.bvhtree": fake_bvhtree, "mathutils.kdtree": fake_kdtree}):
                for mod in ("sim2rim.render.blender_main", "sim2rim.render.bl_dsl", "sim2rim.render.arena",
                            "sim2rim.render.garments", "sim2rim.render.hoop_mesh", "sim2rim.render.human_rig",
                            "sim2rim.render.passes", "sim2rim.render.faces"):
                    sys.modules.pop(mod, None)
                bm = importlib.import_module("sim2rim.render.blender_main")
                ctx = types.SimpleNamespace(clip_root=str(clip), glass={"backboard_L"}, load_blend=str(clip / "scene.blend"),
                                            log=lambda *a: None)
                people = [dict(pid=0, objs=[objs["p0_body"]])]
                table = {"person_0": (20, 67, 114), "ball": (114, 20, 67)}

                out_blend = bm._save_scene_blend(ctx, people, table)
                self.assertEqual(out_blend, str(clip / "scene.blend"))
                self.assertTrue(Path(out_blend).is_file())
                self.assertTrue(saved["compress"])
                self.assertFalse(saved["relative_remap"])
                self.assertEqual(img_local.filepath, "//assets/floor.png")
                self.assertTrue(img_ext.packed)

                # Now simulate loading on GPU host: setup_render & build_camera run, people/ball/hoops/table restored
                setup_called = []
                with patch.object(bm, "setup_render", side_effect=lambda c: setup_called.append("setup")), \
                     patch.object(bm, "build_camera", side_effect=lambda c, cam=None: cam):
                    ctx.glass = set()
                    l_people, l_ball, l_hoops, l_cam, l_table = bm._load_scene_blend(ctx)
                self.assertEqual(saved["opened"], out_blend)
                self.assertEqual(setup_called, ["setup"])
                self.assertEqual(ctx.glass, {"backboard_L"})
                self.assertEqual(l_table, table)
                self.assertEqual(len(l_people), 1)
                self.assertEqual(l_people[0]["pid"], 0)
                self.assertIs(l_ball, objs["ball"])
                self.assertIn("rim_L", l_hoops)
                self.assertIs(l_cam, scene.camera)

                # Shadow-light selection helper caps arena/gym grids to 4 symmetric lights
                for nx, ny, exp_n in ((2, 1, 2), (4, 1, 4), (3, 2, 4), (4, 3, 4), (5, 2, 4)):
                    cells = bm._shadow_light_indices(nx, ny, max_shadows=4)
                    self.assertEqual(len(cells), exp_n)
                    if ny >= 2:
                        self.assertEqual({j for _, j in cells}, {0, ny - 1})


class OptimizationEquivalenceTests(unittest.TestCase):
    def test_steady_rotation_matches_scipy_reference(self):
        from scipy.spatial.transform import Rotation
        from sim2rim.render.rig_pose import _HAND_TURN_RATE, _steady_rotation

        rng = np.random.default_rng(42)
        T, fps = 120, 30.0
        parent = Rotation.random(T, random_state=rng).as_matrix()
        R = Rotation.random(T, random_state=rng).as_matrix()
        seg = np.zeros(T, dtype=int)
        seg[40:80] = 1
        seg[80:] = 2

        # Reference scipy per-frame implementation
        rel = Rotation.from_matrix(np.einsum("tji,tjk->tik", parent, R))
        q = rel.as_quat()
        lim = _HAND_TURN_RATE / fps
        ref_q = q.copy()
        for t in range(1, T):
            if seg[t] != seg[t - 1]:
                continue
            prev = Rotation.from_quat(ref_q[t - 1])
            step = (prev.inv() * Rotation.from_quat(q[t])).as_rotvec()
            ang = np.linalg.norm(step)
            if ang > lim:
                ref_q[t] = (prev * Rotation.from_rotvec(step * (lim / ang))).as_quat()
        ref = parent @ Rotation.from_quat(ref_q).as_matrix()

        got = _steady_rotation(R, parent, seg, fps)
        self.assertTrue(np.allclose(got, ref, atol=1e-6), f"max diff {np.abs(got - ref).max()}")

    def test_hand_skin_table_and_local_rotation_identity(self):
        from scipy.spatial.transform import Rotation
        from sim2rim.render.rig_pose import _prep_hand_skin, _skin

        rng = np.random.default_rng(7)
        n_verts, T = 40, 15
        verts = rng.normal(0, 0.1, (n_verts, 3))
        names = ["spine", "hand_r", "index01_r", "thumb01_r"]
        # Assign vertices 10..29 to hand/finger bones with mixed weights
        v_ids = np.concatenate([np.arange(10, 30), np.arange(15, 25)])
        b_ids = np.concatenate([np.full(10, 1), np.full(10, 2), np.full(10, 3)])
        w_val = np.concatenate([np.full(10, 1.0), np.full(10, 0.6), np.full(10, 0.4)])
        hand_mesh = (verts, names, b_ids, v_ids, w_val)

        R_wrist = Rotation.random(T, random_state=rng).as_matrix()
        eye_T = np.broadcast_to(np.eye(3), (T, 3, 3))
        # Build local transforms and wrist-rotated transforms: delta = R @ local_delta, head = R @ local_head
        local_xforms, world_xforms = {}, {}
        for bn in ("hand_r", "index01_r", "thumb01_r"):
            ld = Rotation.random(T, random_state=rng).as_matrix() if bn != "hand_r" else eye_T
            lh = rng.normal(0, 0.05, (T, 3)) if bn != "hand_r" else np.zeros((T, 3))
            rh = rng.normal(0, 0.05, 3)
            local_xforms[bn] = (ld, lh, rh)
            world_xforms[bn] = (R_wrist @ ld, np.einsum("tij,tj->ti", R_wrist, lh), rh)

        table = _prep_hand_skin(hand_mesh, list(local_xforms.keys()))
        skin_local = _skin(hand_mesh, local_xforms, _table=table)
        skin_world_direct = _skin(hand_mesh, world_xforms)
        skin_world_rot = skin_local @ R_wrist.swapaxes(-1, -2)
        self.assertEqual(skin_local.shape, (T, 20, 3))
        self.assertTrue(np.allclose(skin_world_direct, skin_world_rot, atol=1e-5),
                        f"max diff {np.abs(skin_world_direct - skin_world_rot).max()}")

    def test_scene_ray_bvh_aabb_culling_scale_and_tri_to_poly(self):
        """Verify `_SceneRayBVH.ray_cast` handles non-uniform scale, closest hit, axis-aligned rays, and tri->poly map."""
        class _Vec:
            def __init__(self, xyz):
                self.v = np.asarray(xyz, dtype=np.float64)

            @property
            def length(self):
                return float(np.linalg.norm(self.v))

            def __truediv__(self, s):
                return _Vec(self.v / s)

            def __iter__(self):
                return iter(self.v.tolist())

        class _Mat:
            def __init__(self, m):
                self.m = np.asarray(m, dtype=np.float64)

            def __matmul__(self, other):
                if self.m.shape == (4, 4):
                    return _Vec((self.m[:3, :3] @ other.v) + self.m[:3, 3])
                return _Vec(self.m @ other.v)

        class _StubBVH:
            def __init__(self, hit_z_local, tri_idx=0):
                self.hit_z = hit_z_local
                self.tri_idx = tri_idx
                self.calls = 0

            def ray_cast(self, o_l, d_l, max_d):
                self.calls += 1
                if abs(d_l.v[2]) < 1e-9:
                    return (None, None, None, None)
                t = (self.hit_z - o_l.v[2]) / d_l.v[2]
                if 0.0 <= t <= max_d:
                    loc = _Vec(o_l.v + t * d_l.v)
                    return (loc, _Vec((0, 0, 1)), self.tri_idx, t)
                return (None, None, None, None)

        fake_bpy = types.ModuleType("bpy")
        fake_mathutils = types.ModuleType("mathutils")
        fake_mathutils.__path__ = []
        fake_mathutils.Vector = _Vec
        fake_bvhtree = types.ModuleType("mathutils.bvhtree")
        fake_bvhtree.BVHTree = object
        with patch.dict(sys.modules, {"bpy": fake_bpy, "mathutils": fake_mathutils, "mathutils.bvhtree": fake_bvhtree}):
            for mod in ("sim2rim.render.passes", "sim2rim.render.bl_dsl"):
                sys.modules.pop(mod, None)
            passes = importlib.import_module("sim2rim.render.passes")

            # Object A: closer plane at world z=2 (local z=1 with scale z=2), tri_idx=5 -> poly_idx=2
            M_a = np.diag([1.0, 1.0, 2.0, 1.0])
            inv_a = np.linalg.inv(M_a)
            bvh_a = _StubBVH(hit_z_local=1.0, tri_idx=5)
            ob_a = types.SimpleNamespace(name="hair_card")
            t2p_a = np.array([0, 0, 1, 1, 2, 2], dtype=np.int32)

            # Object B: off to the side (AABB x in [10, 12]), should be AABB-culled (0 BVH calls!)
            M_b = np.eye(4)
            bvh_b = _StubBVH(hit_z_local=0.5, tri_idx=0)
            ob_b = types.SimpleNamespace(name="far_obj")

            rb = object.__new__(passes._SceneRayBVH)
            rb._active = [
                (-1.0, -1.0, 1.9, 1.0, 1.0, 2.1, bvh_a, _Mat(M_a), _Mat(inv_a), _Mat(inv_a[:3, :3]), ob_a, t2p_a),
                (10.0, 10.0, 0.0, 12.0, 12.0, 2.0, bvh_b, _Mat(M_b), _Mat(M_b), _Mat(M_b[:3, :3]), ob_b, None),
            ]
            # Shoot axis-aligned ray straight down (dx=0, dy=0, dz=-1) from (0, 0, 5)
            hit, loc, _nrm, idx, hob = rb.ray_cast((0.0, 0.0, 5.0), (0.0, 0.0, -1.0), 10.0)
            self.assertTrue(hit)
            self.assertIs(hob, ob_a)
            self.assertEqual(idx, 2)  # mapped from tri_idx=5 via tri_to_poly!
            self.assertTrue(np.allclose(list(loc), [0.0, 0.0, 2.0], atol=1e-6))
            self.assertEqual(bvh_a.calls, 1)
            self.assertEqual(bvh_b.calls, 0)


if __name__ == "__main__":
    unittest.main()
