import unittest

import numpy as np

from sim2rim.native.camera import Camera
from sim2rim.native.raster import Raster, ball_mesh, triangulate


class RasterTests(unittest.TestCase):
    def setUp(self):
        self.raster = Raster(Camera(100, 60, np.zeros(3), np.eye(3), 36.0))
        self.quad = np.array([[-0.2, 0.2, 1], [0.2, 0.2, 1], [0.2, -0.2, 1], [-0.2, -0.2, 1]])
        self.faces = triangulate([(0, 1, 2, 3)])

    def test_nearest_depth_and_runs(self):
        raster = self.raster
        raster.draw(1, self.quad, self.faces)
        raster.draw(2, self.quad * 2, self.faces)
        self.assertEqual(raster.region(2, False)["bbox"], [0] * 4)
        record = raster.region(1, True)
        self.assertEqual(record["bbox"], [30, 10, 40, 40])
        runs = record["mask"]["counts"]
        mask = np.repeat(np.arange(len(runs)) % 2, runs).reshape((60, 100), order="F")
        np.testing.assert_array_equal(mask, raster.ids == 1)
        points = [[0.0, 0.0, 1.05], [0.0, 0.0, 2.0], [0.5, 0.0, 1.0], [0.0, 0.0, -1.0]]
        self.assertEqual([p[2] for p in raster.keypoints(points, 1, 0.1)], [2, 1, 0, 0])
        raster.draw(3, self.quad * 0.5, self.faces)
        self.assertEqual(raster.region(1, True)["mask"]["counts"], [6000])

    def test_clipped_faces_and_ball(self):
        raster = self.raster
        vertices = self.quad.copy()
        vertices[:2, 2] = -0.5
        raster.draw(0, vertices, self.faces)
        self.assertTrue(np.any(raster.ids == 0))
        self.assertGreaterEqual(raster.depth.min(), 0.1)
        vertices, faces = ball_mesh()
        raster.draw(1, vertices + [0.0, -0.5, 2.0], faces)
        self.assertTrue(np.any(raster.ids == 1))

    def test_masks_match_distorted_image_sensor(self):
        camera = Camera(100, 60, np.zeros(3), np.eye(3), 56.0, (-0.2, 0, 0, 0, 0))
        raster = Raster(camera)
        raster.draw(1, self.quad * [5, 5, 1], self.faces)
        raster.draw(2, self.quad * 0.5 + [5**0.5 / 2, 0.0, 0.0], self.faces)
        self.assertEqual(raster.region(2, False)["bbox"], [0] * 4)
        source = np.ones((60, 100, 3))
        image = camera.distort_image(source)
        self.assertTrue((raster.ids[image[..., 0] == 0] == -1).all())
        self.assertGreater(np.count_nonzero(image == 0), 0)

    def test_opaque_basket_support(self):
        from sim2rim.engine.dimensions import COURTS
        from sim2rim.native.raster import basket_mesh

        court = COURTS["nba"]
        camera = Camera(
            160,
            90,
            np.array([18.0, 0.0, 1.5]),
            np.array([[0.0, 1.0, 0.0], [0.0, 0.0, -1.0], [-1.0, 0.0, 0.0]]),
            36.0,
        )
        raster = Raster(camera)
        raster.draw(-2, *basket_mesh(court))
        ball, triangles = ball_mesh()
        center = np.array([13.0, 0.0, 1.5])
        raster.draw(1, ball + center, triangles)
        self.assertEqual(raster.region(1, False)["bbox"], [0] * 4)
        self.assertEqual(raster.keypoints([center], 1, 0.13)[0][2], 1)

    def test_league_ball_and_board_frames(self):
        from sim2rim.engine.dimensions import board_faces, court_for
        from sim2rim.native.raster import basket_mesh
        for shape in ("fan", "rect"):
            c = court_for("wnba", shape)
            sphere, _ = ball_mesh(c.ball_radius)
            np.testing.assert_allclose(np.linalg.norm(sphere, axis=1), c.ball_radius)
            frame, triangles = basket_mesh(c)
            self.assertLess(triangles.max(), len(frame))
            front = next(board_faces(c, 1))[1]
            np.testing.assert_equal(front[:, 0], c.board)
            np.testing.assert_equal(front[:, 1:], c.board_profile())
            for point in front:
                self.assertTrue((frame == point).all(axis=1).any())
