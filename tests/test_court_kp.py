"""Unit tests for the DINOv3 57-keypoint court detection & 3D calibration pipeline.

Pure NumPy/OpenCV/SciPy tests run offline in the local CPU environment. PyTorch /
Transformers / ONNX tests run automatically whenever those packages are installed.
"""
from __future__ import annotations

import json
import unittest
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np


class CourtSchemaAndCalibrationTest(unittest.TestCase):
    def test_schema_matches_sim2rim_all_leagues(self):
        from sim2rim.core.court import COURTS, ROBOFLOW33_FLIP
        from tools.court_kp.schema import (
            EXT57_HFLIP,
            EXT57_NAMES,
            EXT57_ROT180,
            FLOOR_INDICES,
            HOOP_INDICES,
            court_world_xyz,
            ext57_to_roboflow33,
        )

        self.assertEqual(len(FLOOR_INDICES) + len(HOOP_INDICES), 57)
        for league, c in COURTS.items():
            sim_ext = c.keypoints()
            self.assertEqual([n for n, _ in sim_ext], list(EXT57_NAMES))
            sim_xyz = np.stack([p for _, p in sim_ext], axis=0)
            ours_xyz = court_world_xyz(league)
            np.testing.assert_allclose(ours_xyz, sim_xyz, atol=1e-6)

            # Verify Roboflow-33 v22 subset (33 unique floor points, far/+y before near/-y)
            rf_ours = ext57_to_roboflow33(ours_xyz)
            self.assertEqual(rf_ours.shape, (33, 3))
            self.assertGreater(rf_ours[0, 1], 0.0)   # RF 0 = corner_far_L (+y, top-left in broadcast)
            self.assertLess(rf_ours[5, 1], 0.0)      # RF 5 = corner_near_L (-y, bottom-left)
            self.assertGreater(rf_ours[27, 1], 0.0)  # RF 27 = corner_far_R (+y, top-right)
            self.assertLess(rf_ours[32, 1], 0.0)     # RF 32 = corner_near_R (-y, bottom-right)

            # Verify HFLIP is an involution that flips x -> -x while keeping (y, z) unchanged
            hflip_xyz = ours_xyz[list(EXT57_HFLIP)]
            np.testing.assert_allclose(hflip_xyz[:, 0], -ours_xyz[:, 0], atol=1e-6)
            np.testing.assert_allclose(hflip_xyz[:, 1], ours_xyz[:, 1], atol=1e-6)
            np.testing.assert_allclose(hflip_xyz[:, 2], ours_xyz[:, 2], atol=1e-6)

            # Verify HFLIP restricted to Roboflow-33 matches official ROBOFLOW33_FLIP
            rf_hflip = ext57_to_roboflow33(hflip_xyz)
            np.testing.assert_allclose(rf_hflip, rf_ours[ROBOFLOW33_FLIP], atol=1e-6)

            # Verify ROT180 is an involution that maps (x, y, z) -> (-x, -y, z)
            rot_xyz = ours_xyz[list(EXT57_ROT180)]
            np.testing.assert_allclose(rot_xyz[:, 0], -ours_xyz[:, 0], atol=1e-6)
            np.testing.assert_allclose(rot_xyz[:, 1], -ours_xyz[:, 1], atol=1e-6)
            np.testing.assert_allclose(rot_xyz[:, 2], ours_xyz[:, 2], atol=1e-6)
            np.testing.assert_array_equal(np.asarray(EXT57_ROT180)[list(EXT57_ROT180)], np.arange(57))
            np.testing.assert_array_equal(np.asarray(EXT57_HFLIP)[list(EXT57_HFLIP)], np.arange(57))

    @unittest.skipUnless(all(find_spec(m) for m in ("cv2", "scipy")), "requires opencv and scipy")
    def test_3d_pnp_and_homography_recovery_with_noise(self):
        from sim2rim.camera import floor_homography, intrinsics, look_rotation, opencv_extrinsics, project
        from tools.court_kp.calibration import (
            auto_select_league,
            evaluate_homography_iou,
            solve_camera_3d,
            solve_homography,
        )
        from tools.court_kp.schema import court_world_xyz

        W, H = 1280, 720
        K_gt = intrinsics(42.0, 36.0, W, H)
        pos_gt = np.array([-2.0, -18.5, 8.2])
        r, u, f = look_rotation(pos_gt, np.array([-6.0, 0.0, 1.0]))
        R_gt, t_gt = opencv_extrinsics(pos_gt, r, u, f)
        H_gt = floor_homography(K_gt, R_gt, t_gt)

        xyz = court_world_xyz("nba")
        uv, z = project(K_gt, R_gt, t_gt, xyz)
        in_frame = (z > 0.5) & (uv[:, 0] >= 0) & (uv[:, 0] < W) & (uv[:, 1] >= 0) & (uv[:, 1] < H)

        rng = np.random.default_rng(7)
        noisy_uv = uv + rng.normal(0.0, 1.2, size=uv.shape)
        # Inject two gross outliers to verify RANSAC robustness
        in_idx = np.where(in_frame)[0]
        noisy_uv[in_idx[0]] += np.array([120.0, -90.0])
        noisy_uv[in_idx[1]] += np.array([-140.0, 85.0])
        conf = np.where(in_frame, 0.92, 0.02)

        h_res = solve_homography(noisy_uv, conf, league="nba", min_conf=0.35)
        self.assertTrue(h_res.ok)
        hm = evaluate_homography_iou(h_res.H_floor_to_image, H_gt, league="nba", image_size=(W, H))
        self.assertGreater(hm["iou_part"], 0.96)
        self.assertGreater(hm["iou_whole"], 0.94)

        cal = solve_camera_3d(noisy_uv, conf, (W, H), league="nba", min_conf=0.35)
        self.assertTrue(cal.ok)
        self.assertEqual(cal.mode, "pnp_3d")
        self.assertGreater(cal.n_hoop_inliers, 0)
        self.assertLess(cal.reproj_error_px, 3.0)
        self.assertLess(abs(cal.K[0, 0] - K_gt[0, 0]) / K_gt[0, 0], 0.06)
        self.assertLess(float(np.linalg.norm(cal.camera_position - pos_gt)), 0.8)

        # Auto-league should distinguish NBA vs FIBA cleanly on exact NBA points
        auto_res = auto_select_league(uv, conf, (W, H), leagues=("nba", "fiba"))
        self.assertTrue(auto_res.ok)
        self.assertEqual(auto_res.league, "nba")

    @unittest.skipUnless(all(find_spec(m) for m in ("cv2", "PIL", "scipy")), "requires production")
    def test_dataset_discovery_canonicalizes_broadcast_opposite(self):
        from PIL import Image

        from sim2rim import ClipConfig, generate_clip
        from tools.court_kp.calibration import evaluate_homography_iou, solve_homography
        from tools.court_kp.dataset import _apply_affine, _apply_hflip, _apply_photometric_sim2real, discover_court_samples

        with TemporaryDirectory() as directory:
            root = Path(directory)
            for name, cam, seed in (("main", "broadcast_main", 11), ("opp", "broadcast_opposite", 12)):
                clip = root / "clips" / "train" / name
                cfg = ClipConfig(
                    seed=seed, fps=6, duration=0.5, start="halfcourt",
                    camera=cam, court="nba", render=False, mpfb=False,
                )
                generate_clip(cfg, str(clip), progress=lambda _: None)
                (clip / "frames").mkdir(exist_ok=True)
                img = Image.fromarray(np.full((360, 640, 3), 120, dtype=np.uint8))
                for i in range(1, 4):
                    img.save(clip / f"frames/rgb_{i:04d}.jpg")

            cache = root / "cache" / "train.npz"
            samples = discover_court_samples(root, "train", canonicalize=True, cache_path=cache)
            self.assertEqual(len(samples), 6)
            self.assertTrue(cache.is_file())
            reloaded = discover_court_samples(root, "train", canonicalize=True, cache_path=cache)
            self.assertEqual(len(reloaded), 6)

            by_clip = {Path(s.image_path).parent.parent.name: s for s in samples}
            self.assertFalse(by_clip["main"].rotated_180)
            self.assertTrue(by_clip["opp"].rotated_180)

            # Canonicalized opposite-sideline keypoints MUST match canonical H_gt with IoU > 0.99
            s_opp = by_clip["opp"]
            h_res = solve_homography(s_opp.xy, (s_opp.vis > 0).astype(float), league=s_opp.league)
            self.assertTrue(h_res.ok)
            hm = evaluate_homography_iou(h_res.H_floor_to_image, s_opp.H_gt, league=s_opp.league, image_size=(s_opp.width, s_opp.height))
            self.assertGreater(hm["iou_part"], 0.99)

            # Verify augmentations preserve shapes and valid bounds
            arr = np.full((s_opp.height, s_opp.width, 3), 140, dtype=np.uint8)
            rng = np.random.default_rng(0)
            f_im, f_xy, f_vis = _apply_hflip(arr, s_opp.xy, s_opp.vis)
            self.assertEqual(f_xy.shape, (57, 2))
            w_im, w_xy, w_vis = _apply_affine(f_im, f_xy, f_vis, 640, 384, rng, augment=True)
            self.assertEqual(w_im.shape, (384, 640, 3))
            p_im, p_vis = _apply_photometric_sim2real(w_im, w_xy, w_vis, rng)
            self.assertEqual(p_im.shape, (384, 640, 3))
            self.assertEqual(p_vis.shape, (57,))

    @unittest.skipUnless(all(find_spec(m) for m in ("cv2", "PIL", "scipy")), "requires production")
    def test_real_eval_roboflow33_yolo_and_coco(self):
        from PIL import Image

        from sim2rim.camera import intrinsics, look_rotation, opencv_extrinsics, project
        from tools.court_kp.eval_real import evaluate_roboflow33_items, load_roboflow33_coco, load_roboflow33_yolo
        from tools.court_kp.schema import court_world_xyz, ext57_to_roboflow33

        W, H = 640, 360
        K = intrinsics(38.0, 36.0, W, H)
        pos = np.array([0.0, -19.0, 8.5])
        R, t = opencv_extrinsics(pos, *look_rotation(pos, np.array([0.0, 0.0, 0.0])))
        uv57, z57 = project(K, R, t, court_world_xyz("nba"))
        vis57 = np.where((z57 > 0.5) & (uv57[:, 0] >= 0) & (uv57[:, 0] < W) & (uv57[:, 1] >= 0) & (uv57[:, 1] < H), 2, 0)
        uv33 = ext57_to_roboflow33(uv57)
        vis33 = ext57_to_roboflow33(vis57)

        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "images").mkdir()
            (root / "labels").mkdir()
            Image.fromarray(np.zeros((H, W, 3), dtype=np.uint8)).save(root / "images/frame0.jpg")

            # Write Roboflow-33 YOLO txt
            parts = ["0", "0.5", "0.5", "1.0", "1.0"]
            for (x, y), v in zip(uv33, vis33):
                parts.extend([f"{x / W:.6f}", f"{y / H:.6f}", str(int(v))])
            (root / "labels/frame0.txt").write_text(" ".join(parts) + "\n")

            # Write Roboflow-33 COCO json
            coco = {
                "images": [{"id": 1, "file_name": "frame0.jpg", "width": W, "height": H}],
                "annotations": [{
                    "id": 1, "image_id": 1, "category_id": 1,
                    "keypoints": [float(v) for (x, y), vis in zip(uv33, vis33) for v in (x, y, vis)],
                }],
            }
            (root / "coco.json").write_text(json.dumps(coco))

            yolo_items = load_roboflow33_yolo(root / "images", root / "labels")
            coco_items = load_roboflow33_coco(root / "images", root / "coco.json")
            self.assertEqual(len(yolo_items), 1)
            self.assertEqual(len(coco_items), 1)

            def perfect_pred(_rgb):
                return uv57.copy(), (vis57 > 0).astype(np.float64)

            for items in (yolo_items, coco_items):
                rep = evaluate_roboflow33_items(items, perfect_pred, league="nba")
                self.assertEqual(rep["n_images"], 1)
                self.assertAlmostEqual(rep["pck@5px"], 1.0, places=4)
                self.assertGreater(rep["iou_part"], 0.99)

    @unittest.skipUnless(all(find_spec(m) for m in ("cv2", "scipy")), "requires opencv and scipy")
    def test_viz3d_smoothing_height_and_mosaic_geometry(self):
        from sim2rim.camera import floor_homography, intrinsics, look_rotation, opencv_extrinsics, project
        from tools.court_kp.calibration import CalibrationResult
        from tools.court_kp.viz3d import (
            _estimate_height_m,
            _unproject_to_floor,
            _world_to_mosaic_matrix,
            smooth_calibrations,
        )

        W, H = 1280, 720
        K = intrinsics(40.0, 36.0, W, H)
        pos = np.array([0.0, -18.0, 8.0])
        R, t = opencv_extrinsics(pos, *look_rotation(pos, np.array([0.0, 0.0, 0.0])))
        Hm = floor_homography(K, R, t)

        # Unproject foot at (4.0, -2.0, 0) and recover exact player height 2.05m
        foot_world = np.array([[4.0, -2.0, 0.0], [4.0, -2.0, 2.05]])
        uv, _ = project(K, R, t, foot_world)
        xy_rec = _unproject_to_floor(Hm, uv[0])
        np.testing.assert_allclose(xy_rec, [4.0, -2.0], atol=1e-4)
        h_rec = _estimate_height_m(K, R, t, xy_rec, float(uv[1, 1]))
        self.assertAlmostEqual(h_rec, 2.05, places=2)

        # Temporal smoothing preserves smooth trajectories and resets on hard camera cuts
        c0 = CalibrationResult(True, "nba", K, R, t, np.zeros(5), Hm, pos, 1.0, 20, 4, "pnp_3d")
        pos_j = pos + np.array([0.3, 0.0, 0.0])
        c1 = CalibrationResult(True, "nba", K, R, -R @ pos_j, np.zeros(5), floor_homography(K, R, -R @ pos_j), pos_j, 1.0, 20, 4, "pnp_3d")
        pos_cut = pos + np.array([10.0, 0.0, 0.0])
        c2 = CalibrationResult(True, "nba", K, R, -R @ pos_cut, np.zeros(5), floor_homography(K, R, -R @ pos_cut), pos_cut, 1.0, 20, 4, "pnp_3d")
        sm = smooth_calibrations([c0, c1, c2], alpha=0.5)
        self.assertEqual(len(sm), 3)
        np.testing.assert_allclose(sm[2].camera_position, pos_cut, atol=1e-6)  # cut was NOT smeared

        # Mosaic matrix maps court center (0, 0) to exact center of mosaic canvas
        M, mw, mh = _world_to_mosaic_matrix("nba", ppm=50.0, pad_m=1.5)
        center_px = M @ np.array([0.0, 0.0, 1.0])
        self.assertAlmostEqual(center_px[0], mw / 2.0, delta=1.0)
        self.assertAlmostEqual(center_px[1], mh / 2.0, delta=1.0)

    @unittest.skipUnless(all(find_spec(m) for m in ("torch", "transformers")), "requires torch and transformers")
    def test_hf_model_forward_loss_and_save_reload(self):
        import torch
        from transformers import AutoModel, ConvNextConfig, ViTConfig

        from tools.court_kp.hf_model import DINOv3CourtConfig, DINOv3CourtKeypointModel
        from tools.court_kp.train import compute_court_loss, save_hf_checkpoint

        for bcfg in (
            ConvNextConfig(num_channels=3, hidden_sizes=[16, 32, 64, 128], depths=[1, 1, 1, 1]),
            ViTConfig(hidden_size=32, num_hidden_layers=4, num_attention_heads=4, intermediate_size=64, patch_size=16, image_size=64),
        ):
            cfg = DINOv3CourtConfig(
                backbone_config=bcfg.to_dict(),
                num_keypoints=57,
                decoder_dim=32,
                input_width=64,
                input_height=64,
            )
            model = DINOv3CourtKeypointModel(cfg)
            x = torch.randn(2, 3, 64, 64)
            out = model(pixel_values=x)
            self.assertEqual(out.coords.shape, (2, 57, 2))
            self.assertEqual(out.scores.shape, (2, 57))
            self.assertEqual(out.heatmaps.shape, (2, 57, 16, 16))

            gt_coords = torch.rand(2, 57, 2)
            gt_vis = torch.randint(0, 3, (2, 57))
            loss, stats = compute_court_loss(out, gt_coords, gt_vis)
            loss.backward()
            self.assertTrue(torch.isfinite(loss))
            self.assertIn("loss_hm", stats)

            with TemporaryDirectory() as directory:
                save_hf_checkpoint(model, Path(directory))
                reloaded = AutoModel.from_pretrained(directory, trust_remote_code=True).eval()
                with torch.no_grad():
                    out2 = reloaded(pixel_values=x)
                torch.testing.assert_close(out2.coords, model.eval()(pixel_values=x).coords, atol=1e-5, rtol=1e-5)


if __name__ == "__main__":
    unittest.main()
