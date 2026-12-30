import unittest

import numpy as np

from sim2rim.native.camera import VIEWS, Camera, camera_track
from tests.test_timeline import fixture


class CameraTests(unittest.TestCase):
    def test_sensor_geometry(self):
        replay = fixture()
        replay.joints /= 100
        replay.ball /= 100
        for view in VIEWS:
            with self.subTest(view=view):
                track = camera_track(replay, 24, view, 320, 180)
                self.assertEqual(len(track), 24)
                camera = track[5]
                # Independently project via Blender camera-space -Z and physical sensor.
                world = np.array([0.62, 0.34, 1.7, 1.0])
                x, y, z, _ = np.linalg.solve(camera.blender_matrix, world)
                uv = np.array([160.0, 90.0]) + np.array([x, -y]) * camera.lens * 320 / (-36 * z)
                pixels, depth = camera.project(world[:3])
                np.testing.assert_allclose(uv, pixels, atol=1e-8)
                self.assertAlmostEqual(depth, -z)
                cal = camera.metadata()
                ray = cal["R"] @ world[:3] + cal["t"]
                np.testing.assert_allclose(np.array(cal["K"]) @ ray / depth, [*uv, 1.0])

    def test_director_and_cuts(self):
        replay = fixture()
        views = camera_track(replay, 24, "director", 320, 180)
        self.assertEqual([v.shot for v in views[:3]], ["broadcast", "broadcast", "side"])
        close = camera_track(replay, 24, "side", 320, 180)
        replay.ball[10:] += 10000
        later = camera_track(replay, 24, "director", 320, 180)
        self.assertEqual(views[1].metadata(), later[1].metadata())
        self.assertEqual(
            close[1].metadata(), camera_track(replay, 24, "side", 320, 180)[1].metadata()
        )
        with self.assertRaises(ValueError):
            camera_track(replay, 24, "invalid", 320, 180)

    def test_distortion_and_rendered_marker(self):
        lens = (0.28, -0.015, 0.001, -0.002, 0.001)
        camera = Camera(160, 90, np.zeros(3), np.eye(3), 30.0, lens)
        point = np.array([0.36, -0.12, 1.0])
        uv, _ = camera.project(point)
        expected = camera.center + point[:2] * camera.focal
        np.testing.assert_allclose(camera.undistort(uv), expected, atol=1e-4)
        y, x = np.indices((90, 160)) + 0.5
        marker = np.exp(-((x - expected[0]) ** 2 + (y - expected[1]) ** 2) / 4.0)
        result = camera.distort_image(marker[:, :, None])[:, :, 0]
        centroid = np.array([(result * x).sum(), (result * y).sum()]) / result.sum()
        np.testing.assert_allclose(uv, centroid, atol=0.12)
        with self.assertRaises(ValueError):
            Camera(160, 90, np.zeros(3), np.eye(3), 30.0, lens[:4])

    def test_folded_rays_and_wide_angle_lens(self):
        camera = Camera(960, 540, np.zeros(3), np.eye(3), 56.0, (-0.2, 0, 0, 0, 0))
        pixels, _ = camera.project([5**0.5, 0.0, 1.0])
        self.assertGreater(pixels[0], camera.width)
        wide = Camera(960, 540, np.zeros(3), np.eye(3), 18.0, (0.28, 0, 0, 0, 0))
        xy = (wide.undistort([0, 0]) - wide.center) / wide.focal
        uv, _ = wide.project([*xy, 1.0])
        np.testing.assert_allclose(uv, 0, atol=1e-5)

    def test_sample_distortion_pincushion_and_barrel_invertible(self):
        from sim2rim.camera import (
            distort_pixels,
            intrinsics,
            overscan_margin,
            project,
            sample_distortion,
            undistort_pixels,
            warp_radial,
        )

        W, H = 1280, 720
        corners_edges = np.array([
            [0.0, 0.0], [W, 0.0], [0.0, H], [W, H],
            [W * 0.5, 0.0], [0.0, H * 0.5], [W, H * 0.5],
        ])

        # 1. Zooming broadcast telephoto shot (140 -> 90 -> 22 mm, including brief wide frame):
        #    kappa stays truly FOV-independent, slope stays strictly positive, and prefix is duration-invariant.
        K_zoom = np.stack([
            intrinsics(140.0, 36.0, W, H),
            intrinsics(90.0, 36.0, W, H),
            intrinsics(22.0, 36.0, W, H),
        ])
        kappas_bcast = []
        for seed in range(40):
            cam = {"kind": ["broadcast_main"] * 3, "shot_id": np.array([0, 0, 0]), "K": K_zoom}
            dc = sample_distortion(cam, seed)
            self.assertEqual(dc.shape, (3, 5))
            # Clip-duration invariance: truncating the shot keeps earlier frames bit-identical
            dc_short = sample_distortion({"kind": ["broadcast_main"] * 2, "shot_id": np.array([0, 0]), "K": K_zoom[:2]}, seed)
            np.testing.assert_allclose(dc[:2], dc_short)

            # Exact FOV-independent kappa across all 3 focal lengths (140, 90, 22 mm)
            frame_kappas = [dc[t, 0] * (((W / 2.0) / K_zoom[t, 0, 0]) ** 2) for t in range(3)]
            np.testing.assert_allclose(frame_kappas, frame_kappas[0], rtol=1e-6)
            kappas_bcast.append(frame_kappas[0])

            # Round-trip invertibility + dense monotonicity check on EVERY frame (including widest 22 mm!)
            for t in range(3):
                uv_d = distort_pixels(K_zoom[t], corners_edges, dc[t])
                uv_back = undistort_pixels(K_zoom[t], uv_d, dc[t])
                np.testing.assert_allclose(uv_back, corners_edges, atol=1e-5)
                # Dense slope check out to the undistorted corner radius
                u_corner = undistort_pixels(K_zoom[t], np.array([[0.0, 0.0]]), dc[t])[0]
                r_max = float(np.hypot((u_corner[0] - W * 0.5) / K_zoom[t, 0, 0], (u_corner[1] - H * 0.5) / K_zoom[t, 1, 1]))
                rs = np.linspace(0.0, r_max * 1.05, 64)
                slopes = 1.0 + 3.0 * dc[t, 0] * (rs ** 2) + 5.0 * dc[t, 1] * (rs ** 4)
                self.assertGreater(float(slopes.min()), 0.40)

            ox, oy = overscan_margin(K_zoom, dc, W, H)
            area_ratio = ((W + 2 * ox) * (H + 2 * oy)) / float(W * H)
            self.assertLessEqual(area_ratio, 1.35)
            if dc[0, 0] > 0:
                self.assertEqual((ox, oy), (0, 0))  # pincushion requires zero overscan!

        self.assertGreater(sum(k >= 0.005 for k in kappas_bcast), 20)
        self.assertGreater(sum(k < 0.0 for k in kappas_bcast), 3)
        self.assertGreater(max(kappas_bcast), 0.05)

        # 2. Wide zoom (16 -> 70 mm) across 20 seeds: predominantly barrel + bounded overscan (<= 1.6x pixels)
        K_wzoom = np.stack([intrinsics(16.0, 36.0, W, H), intrinsics(70.0, 36.0, W, H)])
        barrel_cnt = 0
        for seed in range(20):
            cam_w = {"kind": ["courtside_handheld"] * 2, "shot_id": np.array([0, 0]), "K": K_wzoom}
            dc_w = sample_distortion(cam_w, seed)
            if dc_w[0, 0] < 0:
                barrel_cnt += 1
            ox, oy = overscan_margin(K_wzoom, dc_w, W, H)
            self.assertLessEqual(((W + 2 * ox) * (H + 2 * oy)) / float(W * H), 1.65)
            for t in range(2):
                uv_d = distort_pixels(K_wzoom[t], corners_edges, dc_w[t])
                np.testing.assert_allclose(undistort_pixels(K_wzoom[t], uv_d, dc_w[t]), corners_edges, atol=1e-5)
        self.assertGreaterEqual(barrel_cnt, 14)

        # 3. Wide tripod_static (14 mm) takes barrel branch, multi-shot changes lens, and synced views decorrelate
        K_tripod_wide = np.stack([intrinsics(14.0, 36.0, W, H)])
        tripod_barrels = sum(
            sample_distortion({"kind": ["tripod_static"], "shot_id": np.array([0]), "K": K_tripod_wide}, s)[0, 0] < 0
            for s in range(20)
        )
        self.assertGreaterEqual(tripod_barrels, 14)

        # Multi-shot + no-K fallback
        dc_multi = sample_distortion({"kind": ["broadcast_main", "baseline_low"], "shot_id": np.array([0, 1])}, 7)
        self.assertEqual(dc_multi.shape, (2, 5))
        self.assertFalse(np.allclose(dc_multi[0], dc_multi[1]))

        # Synchronized views get independent lenses for the same clip seed
        dc_l = sample_distortion({"kind": ["broadcast_left"], "shot_id": np.array([0]), "K": K_zoom[:1]}, 42)
        dc_r = sample_distortion({"kind": ["broadcast_right"], "shot_id": np.array([0]), "K": K_zoom[:1]}, 42)
        self.assertFalse(np.allclose(dc_l[0], dc_r[0]))

        # 4. End-to-end warp_radial vs project() alignment for BOTH pincushion (RGB + nearest mask) and barrel!
        K_pin = intrinsics(90.0, 36.0, 320, 180)
        dc_pin = np.array([0.06 * ((K_pin[0, 0] / 160.0) ** 2), 0.0, 0.0, 0.0, 0.0])
        self.assertEqual(overscan_margin([K_pin], [dc_pin], 320, 180), (0, 0))
        world_pt = np.array([[0.15, -0.08, 1.0]])
        uv_pin, _ = project(K_pin, np.eye(3), np.zeros(3), world_pt, None)
        uv_exp, _ = project(K_pin, np.eye(3), np.zeros(3), world_pt, dc_pin)
        yy, xx = np.indices((180, 320), dtype=np.float64) + 0.5
        marker = np.exp(-((xx - uv_pin[0, 0]) ** 2 + (yy - uv_pin[0, 1]) ** 2) / 4.0)
        warped_rgb = warp_radial(np.repeat(marker[:, :, None], 3, axis=2).astype(np.float32), K_pin, dc_pin)[:, :, 0]
        centroid = np.array([(warped_rgb * xx).sum(), (warped_rgb * yy).sum()]) / warped_rgb.sum()
        np.testing.assert_allclose(centroid, uv_exp[0], atol=0.15)
        # Nearest-neighbour mask path on pincushion
        mask_in = (((xx - uv_pin[0, 0]) ** 2 + (yy - uv_pin[0, 1]) ** 2) <= 9.0).astype(np.uint8) * 7
        warped_mask = warp_radial(mask_in, K_pin, dc_pin, nearest=True)
        self.assertEqual(int(warped_mask[int(uv_exp[0, 1]), int(uv_exp[0, 0])]), 7)
        # Barrel warp with overscan_margin produces zero black border
        K_bar = intrinsics(20.0, 36.0, 320, 180)
        dc_bar = np.array([-0.10 * ((K_bar[0, 0] / 160.0) ** 2), 0.0, 0.0, 0.0, 0.0])
        dc_bar[1] = 0.7 * dc_bar[0] ** 2
        ox, oy = overscan_margin([K_bar], [dc_bar], 320, 180)
        full = np.full((180 + 2 * oy, 320 + 2 * ox, 3), 200, dtype=np.uint8)
        warped_bar = warp_radial(full, K_bar, dc_bar)
        self.assertGreater(int(warped_bar.min()), 190)
