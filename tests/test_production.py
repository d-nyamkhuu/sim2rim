"""Small end-to-end production checks with real procedural assets, without Blender."""
from importlib.util import find_spec
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np


@unittest.skipUnless(all(find_spec(name) for name in ("cv2", "PIL", "scipy")), "requires the production extra")
class ProductionTest(unittest.TestCase):
    def test_camera_order_preserves_standalone_settings_and_blur(self):
        from sim2rim import ClipConfig, generate_clip

        names = ["broadcast_main", "tactical_wide"]
        for quality in ("default", "preview"):
            with self.subTest(quality=quality), TemporaryDirectory() as tmp:
                standalone = {}
                for i, order in enumerate(([names[0]], [names[1]], names, names[::-1])):
                    root = Path(tmp) / str(i)
                    rig = len(order) > 1
                    cfg = ClipConfig(seed=1, duration=.1, fps=30, court="nba", start="halfcourt",
                                     environment="gym", width=320, height=180, quality=quality,
                                     camera=None if rig else order[0], cameras=order if rig else None,
                                     render=False, mpfb=False, formats=[])
                    generate_clip(cfg, str(root), progress=lambda _: None)
                    for camera in order:
                        folder = root / "views" / camera if rig else root
                        render = json.loads((folder / "scene.json").read_text())["render"]
                        rows = list(map(json.loads, (folder / "labels/master.jsonl").read_text().splitlines()))
                        if rig:
                            self.assertEqual((render, rows), standalone[camera])
                        else:
                            standalone[camera] = render, rows
                            self.assertEqual(any(r["ball"]["blur_px"] for r in rows), quality == "default")
                self.assertNotEqual(*(standalone[name][0]["shutter"] for name in names))

    def test_environments_and_labels(self):
        from sim2rim.engine.timeline import JOINTS
        from sim2rim import ClipConfig, generate_clip
        from sim2rim.export import ALL_FORMATS, resolve_formats
        from sim2rim.pipeline import ENVIRONMENTS, is_clip_done
        from sim2rim.world import WorldTimeline

        self.assertEqual(set(ENVIRONMENTS), {"arena", "gym", "practice", "outdoor"})
        self.assertEqual(resolve_formats(["all"]), (list(ALL_FORMATS), False))
        for seed, (venue, court) in enumerate(zip(sorted(set(ENVIRONMENTS)), ("nba", "ncaa", "fiba", "wnba"))):
            with self.subTest(venue=venue), TemporaryDirectory() as directory:
                root = Path(directory) / "clip"
                cameras = ["broadcast_main", "baseline_low"]
                cfg = ClipConfig(seed=seed, duration=0.1, fps=30, start="halfcourt", cameras=cameras,
                                 environment=venue, court=court, render=False, mpfb=False, lens_distortion=True)
                generate_clip(cfg, str(root), progress=lambda _: None)
                self.assertTrue(is_clip_done(str(root), cfg))
                world = WorldTimeline.load(root / "world.npz")
                self.assertEqual(world.meta["joints"], list(JOINTS))
                self.assertEqual(world.meta["clock"]["tick_hz"], 120)
                self.assertEqual(world.arrays["joints"].shape, (3, 13, 29, 3))
                self.assertEqual(world.arrays["hand_contact"].shape, (3, 13, 2))
                for camera in cameras:
                    view = root / "views" / camera
                    scene = json.loads((view / "scene.json").read_text())
                    self.assertEqual(scene["env"]["type"], venue)
                    self.assertEqual(scene["court"], court)
                    self.assertTrue((root / scene["floor"]["texture"]).is_file())
                    self.assertEqual(scene["camera"], camera)
                    for team in (0, 1):
                        jerseys = {p["number"] for p in scene["people"] if p["team"] == team}
                        self.assertEqual(len(jerseys), 5)
                    for player, metadata in zip(scene["people"], world.meta["people_meta"], strict=True):
                        for key in ("build", "hand", "left_handed"):
                            self.assertEqual(player[key], metadata[key])
                        self.assertEqual(player["left_handed"], player["hand"] == "left")
                    rows = [json.loads(line) for line in (view / "master.jsonl").read_text().splitlines()]
                    self.assertEqual(len(rows), 3)
                    for i, row in enumerate(rows):
                        self.assertEqual(row["game"]["shot_clock"], world.arrays["shot_clock"][i])
                        self.assertEqual(row["game"]["paused"], world.arrays["paused"][i])
                        self.assertEqual(len(row["objects"]), 13)
                        for actor in row["objects"]:
                            pid = actor["track_id"]
                            self.assertEqual(actor["hand_contact"], world.arrays["hand_contact"][i, pid].tolist())
                            self.assertEqual(actor["team"], pid % 2 if pid < 10 else -1)
                            player = scene["people"][pid]
                            for key in ("build", "hand", "left_handed"):
                                self.assertEqual(actor[key], player[key])
                            if pid < 10:
                                self.assertEqual(actor["jersey_number"], player["number"])
                    with np.load(view / "gt.npz", allow_pickle=False) as gt:
                        for key in ("joints", "ball_pos", "foot_contact", "hand_contact", "game_clock", "shot_clock"):
                            np.testing.assert_array_equal(gt[key], world.arrays[key])
                        self.assertEqual(gt["dist_coeffs"].shape, (3, 5))
                    for path in ("coco/instances_keypoints.json", "yolo/pose/labels/rgb_0001.txt",
                                 "events/Labels-v2.json", "tracknet/Label.csv", "ava/actions.csv",
                                 "camera/cameras.json", "play_by_play.json"):
                        self.assertTrue((view / "labels" / path).is_file(), path)

    def test_mpfb_report_describes_selected_bodies_even_without_extension(self):
        from contextlib import redirect_stdout
        from io import StringIO
        from unittest.mock import patch
        from sim2rim import pipeline
        from sim2rim.assets import humans

        cfg = pipeline.ClipConfig(seed=1, start="reverse_layup", duration=0.1, blender_cmd="test-blender")
        with TemporaryDirectory() as root:
            variant = Path(root) / f"v{humans.VERSION}x_m_body.npz"
            np.savez(variant)
            output = StringIO()
            with (patch.dict(pipeline._MPFB_OK, clear=True),
                  patch.object(pipeline.subprocess, "run") as probe,
                  patch.object(pipeline, "human_variant", return_value=str(variant)),
                  redirect_stdout(output)):
                probe.return_value.stdout = "MPFB_MISSING"
                pipeline.prepare_clip(cfg, root, progress=lambda _: None)
            self.assertIn("13 cached MPFB, 0 NumPy", output.getvalue())
            self.assertNotIn("without hair", output.getvalue())
            self.assertNotIn("setup.sh", output.getvalue())

            mixed = StringIO()
            with redirect_stdout(mixed):
                pipeline._report_body_selection([dict(human_npz=variant),
                                                 dict(human_npz=f"v{humans.VERSION}n_m_body.npz")])
            self.assertIn("1 cached MPFB, 1 NumPy", mixed.getvalue())
            self.assertIn("setup.sh", mixed.getvalue())

    def test_prebake_reports_only_unrequested_numpy_fallback(self):
        from contextlib import redirect_stdout
        from io import StringIO
        from unittest.mock import patch
        from sim2rim import cli
        from sim2rim.assets import humans

        for args in ([], ["--no-mpfb"]):
            output = StringIO()
            with (self.subTest(args=args), patch("sim2rim.pipeline._mpfb_cmd", return_value=None),
                  patch.object(humans, "prebake_all_variants") as bake, redirect_stdout(output)):
                self.assertEqual(cli.main(["prebake-humans", *args]), 0)
                self.assertIsNone(bake.call_args.kwargs["blender_cmd"])
                self.assertEqual("prebaking NumPy" in output.getvalue(), not args)

    def test_pivot_from_simultaneous_plant(self):
        from sim2rim.sim.footwork import GatherTracker
        tracker = GatherTracker()
        tracker.update(3, (True, True), 0)
        tracker.update(3, (False, True), 1)
        self.assertEqual((tracker.pivot, tracker.steps), (1, 0))
        tracker.update(3, (True, True), 2)
        self.assertEqual((tracker.pivot, tracker.steps), (1, 1))
        tracker.update(4, (True, False), 3)
        tracker.update(4, (True, True), 4)
        tracker.update(4, (False, True), 5)
        self.assertEqual(tracker.pivot, 0)

    def test_clock_showcase_uses_the_arena_board_from_the_start(self):
        from unittest.mock import patch
        from sim2rim import pipeline

        # Seed 8 normally draws a fan board in a practice gym.
        cfg = pipeline.ClipConfig(seed=8, start="buzzer_beater", duration=0.1, render=False, mpfb=False)
        with TemporaryDirectory() as root, patch.object(pipeline, "simulate", wraps=pipeline.simulate) as run:
            pipeline.prepare_clip(cfg, root, progress=lambda _: None)
            scene = json.loads((Path(root) / "scene.json").read_text())
            self.assertEqual(run.call_args.kwargs["environment"], "arena")
            self.assertEqual(run.call_args.kwargs["board_shape"], scene["hoop"]["board_shape"])
            self.assertTrue(scene["hoop"]["shot_clock"])


    def test_build_scales_rest_mesh_and_bones_without_mutating_cached_bodies(self):
        from sim2rim.render.body_profile import fit_build

        class Body(dict):
            pass

        # Planted shoes, pelvis, receiving hand, head. Every point is shared
        # between the rest mesh and skeleton to detect mismatched transforms.
        points = np.array([[.2, 0., .1], [-.16, 0., 1.], [.6, -.3, 1.3], [.1, 0., 1.9]])
        body = Body(height=2., verts=points, bone_heads=points, bone_tails=points)
        for width in (.93, 1., 1.08):
            fitted = fit_build(body, width)
            self.assertIsInstance(fitted, Body)
            self.assertAlmostEqual(fitted["verts"][1, 0], -.16 * width)
            self.assertAlmostEqual(fitted["verts"][2, 0], .6 + .24 * (width - 1))
            for key in ("verts", "bone_heads", "bone_tails"):
                np.testing.assert_array_equal(fitted[key], fitted["verts"])
                np.testing.assert_array_equal(fitted[key][[0, 3]], points[[0, 3]])
                np.testing.assert_array_equal(fitted[key][:, 1:], points[:, 1:])
            self.assertEqual(body["verts"][1, 0], -.16)
        for width in (-1., np.inf, np.nan):
            with self.assertRaises(ValueError):
                fit_build(body, width)

    def test_visibility_requires_pixels_of_the_correct_person(self):
        from sim2rim.export.master import _joint_support

        mask = np.full((12, 18), 250, dtype=np.uint8)
        mask[4, 5] = 3
        mask[4, 6] = 9
        mask[11, 17] = 3
        uv = np.array([[[3.8, 4.5], [8.1, 4.5], [0.1, 0.1], [17.9, 11.9]]] * 2)
        support = _joint_support(mask, uv, [3, 9])
        np.testing.assert_array_equal(support, [[True, False, False, True], [False, True, False, False]])

    def test_visibility_preserves_ray_occlusions_and_maskless_records(self):
        from sim2rim.core.skeleton import J
        from sim2rim.export.master import FrameMasks, _Footwork, _FrameView, _person_record

        joints = np.zeros((1, 1, len(J), 3))
        joints[..., 2] = 1.
        joints[0, 0, 0, 0] = -1.  # outside the sensor
        gt = dict(joints=joints, yaw=np.zeros((1, 1)), airborne=np.zeros((1, 1)),
                  pos=np.zeros((1, 1, 2)), vel=np.zeros((1, 1, 2)), ball_holder=[-1])
        person = dict(pid=0, kind="player", team=0, role="PG", number=14, height=1.93)
        labels = dict(action_labels=[["idle"]], loco_labels=[["stand"]])
        rays = {"person_0": {"kp_vis": [2, 1] + [2] * (len(J) - 2)}}
        support = np.ones((1, len(J)), dtype=bool)
        support[0, 2] = False
        masks = FrameMasks(support, None, np.zeros(256, int), {}, None)
        for measured, expected in ((None, [0, 1, 2, 2]), (masks, [0, 1, 1, 2])):
            view = _FrameView(0, np.eye(3), np.eye(3), np.zeros(3), np.zeros(3), None, 20, 20, rays=rays, masks=measured)
            record = _person_record(view, 0, person, gt, labels, _Footwork())
            self.assertEqual(record["keypoints_vis"][:4], expected)
