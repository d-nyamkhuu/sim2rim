"""Regression tests for the production crowd layout. No assets or GPU required."""
import unittest
from importlib.util import find_spec

import numpy as np

from sim2rim.render.seating import Sightlines, Tier, occupancy

L, W = 14.3256, 7.62
# Broadcast + baseline from the seed 13 arena, with a wide and floor camera.
RIG = np.array([[1.066, -25.73, 7.177], [18.464, 2.698, 0.861], [0, -24, 15], [8, -9.35, 1.2]])


def lower(nm, cameras=RIG):
    side = nm in ("near", "far")
    return Tier(nm, Sightlines(nm, L, W, cameras), L + 5 if side else W + 4.2, 4.2 if side else 5,
                0.46, 15, 0.9, 0.34, apron=0.58)


class SeatingTests(unittest.TestCase):
    def test_synchronized_views_keep_all_four_stands(self):
        for nm in ("near", "far", "left", "right"):
            with self.subTest(nm=nm):
                st = lower(nm)
                positions, yaw, rows, s = st.positions()
                self.assertGreater(len(positions), 0.9 * len(lower(nm, []).positions()[0]))
                self.assertEqual(set(rows), set(range(st.rows)))
                fwd = np.stack([np.cos(yaw), np.sin(yaw), np.zeros_like(yaw)], axis=1)
                np.testing.assert_allclose(fwd @ st.sight.v, -1)
                self.assertGreater(np.min(abs(s[:, None] - st.aisles)), 0.85)
                for row in np.unique(rows):
                    self.assertGreaterEqual(np.diff(s[rows == row]).min(), 0.599)
                # A partial camera rig must never depend on its view order.
                np.testing.assert_array_equal(lower(nm, RIG[::-1]).positions()[0], positions)

    def test_low_camera_clears_local_corridor_without_removing_tier(self):
        st = lower("near", [[2, -W - 10, 2.5]])
        positions, _, rows, s = st.positions()
        self.assertLess(len(positions), len(lower("near", []).positions()[0]))
        self.assertTrue(np.any(rows == 0))
        for p, u in zip(positions, s):
            d = -p[1] - W - 0.38
            f = d / 10
            if f <= 1 and p[2] + 1.42 >= f * 2.5:
                self.assertGreater(abs(u + 2 * f), L * (1 - f) + 0.39)
        self.assertTrue(set(s).issubset(set(st.positions(head=0.9)[3])))

    def test_corners_and_bleacher_support(self):
        sideline, end = lower("far"), lower("left")
        for i in range(sideline.rows):
            self.assertAlmostEqual(sideline.half_span(i), L + end.d0 + (i + 1) * end.depth)
            self.assertAlmostEqual(end.half_span(i), W + sideline.d0 + i * sideline.depth - (0 if i else sideline.apron))
        wood = Tier("far", sideline.sight, 15, 3.6, 0.22, 5, 0.78, 0.445, seats=False)
        pos, _, rows, _ = wood.positions()
        self.assertEqual(max(rows), wood.rows - 2)
        np.testing.assert_allclose(pos[:, 2] + 0.445, wood.z0 + (rows + 1) * wood.riser)

    def test_attendance_and_empty_sections(self):
        _, _, rows, s = lower("far").positions()
        for fill in (0, 0.57, 1):
            taken = occupancy(s, rows, fill, np.random.default_rng(13))
            self.assertEqual(taken.sum(), round(len(s) * fill))
            if fill == 0.57:
                self.assertGreater(np.mean(taken[rows == 0]), np.mean(taken[rows == rows.max()]))
                self.assertTrue(all(np.mean(taken[rows == i]) > 0.2 for i in np.unique(rows)))
        self.assertEqual(len(occupancy(s[:0], rows[:0], 0.8, np.random.default_rng(13))), 0)

    @unittest.skipUnless(find_spec("bpy"), "requires Blender")
    def test_tier_mesh_and_courtside_chairs(self):
        import bpy

        from sim2rim.render.arena import _chairs, build_tier
        from sim2rim.render.bl_dsl import get_verts, is_occluder_excluded

        col = bpy.data.collections.new("stand_test")
        self.addCleanup(bpy.data.collections.remove, col)

        def clean():
            for obj in list(col.objects):
                mesh = obj.data
                bpy.data.objects.remove(obj, do_unlink=True)
                bpy.data.meshes.remove(mesh)

        self.addCleanup(clean)
        build_tier(lower("near"), col, None, None)
        self.assertTrue(all(is_occluder_excluded(ob) for ob in col.objects))
        self.assertTrue(any(ob.name.startswith("stair_edges") for ob in col.objects))
        _chairs("floor_test", np.zeros((1, 3)), -np.pi / 2, None, None, col)
        chair = col.objects["floor_test"]
        self.assertFalse(is_occluder_excluded(chair))
        verts = get_verts(chair.data)
        self.assertGreater(verts[verts[:, 2] > 0.65, 1].min(), 0.19)
        self.assertAlmostEqual(verts[:8, 2].max(), 0.445)
        self.assertAlmostEqual(get_verts(col.objects["floor_test_frame"].data)[:, 2].min(), 0.0)
