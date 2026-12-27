import unittest

import numpy as np

from sim2rim.engine.camera import VIEWS, Camera, camera_track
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
