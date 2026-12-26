"""Ray-only occlusion tests. The geometry regression runs with Blender's bpy."""
from importlib.util import find_spec
from types import SimpleNamespace
import unittest

import numpy as np

from sim2rim.render.occlusion import surface_indices


class OcclusionTests(unittest.TestCase):
    def test_extra_samples_are_unique_and_leave_later_tracks_unchanged(self):
        for count in (0, 12, 40, 43, 2000):
            with self.subTest(count=count):
                rng, reference = np.random.default_rng(2), np.random.default_rng(2)
                initial = reference.choice(count, min(count, 40), replace=False)
                probes = surface_indices(count, 40, rng, refine=True, frame=10, actor=7)
                np.testing.assert_array_equal(probes[:len(initial)], initial)
                self.assertEqual(len(probes), min(200, count))
                self.assertEqual(len(np.unique(probes)), len(probes))
                self.assertTrue(np.all((probes >= 0) & (probes < count)))
                np.testing.assert_array_equal(rng.random(8), reference.random(8))
                repeat = surface_indices(count, 40, np.random.default_rng(2), refine=True, frame=10, actor=7)
                np.testing.assert_array_equal(probes, repeat)

    @unittest.skipUnless(find_spec("bpy"), "requires Blender")
    def test_hidden_arm_triggers_refinement_without_masks(self):
        import bpy
        from sim2rim.core.skeleton import J
        from sim2rim.render.passes import label_pass

        # A narrow foreground strip blocks the wrist and part of a flat
        # test surface. The base 40 vertex probes miss this strip completely.
        window = bpy.context.window
        scene = bpy.data.scenes.new("occlusion_test")
        self.addCleanup(bpy.data.scenes.remove, scene)
        self.addCleanup(setattr, window, "scene", window.scene)
        window.scene = scene

        def plane(name, xs, ys, z):
            vertices = [(x, y, z) for x in xs for y in ys]
            n = len(ys)
            faces = [(i, i+n, i+n+1, i+1) for i in range(len(vertices)-n) if i % n != n-1]
            mesh = bpy.data.meshes.new(name)
            self.addCleanup(bpy.data.meshes.remove, mesh)
            mesh.from_pydata(vertices, [], faces)
            obj = bpy.data.objects.new(name, mesh)
            self.addCleanup(bpy.data.objects.remove, obj, do_unlink=True)
            scene.collection.objects.link(obj)
            return obj

        person = plane("arm", np.linspace(-0.5, 0.5, 200), np.linspace(-0.05, 0.05, 10), 2)
        foreground = plane("foreground", [0.025, 0.06], [-0.1, 0.1], 1)
        ball = plane("ball", [0, 0.01], [0, 0.01], 4)
        joints = np.tile([0., 0., 2.], (1, 1, len(J), 1))
        joints[0, 0, J["r_wrist"], 0] = 0.08
        K = np.array([[100., 0, 32], [0, 100., 32], [0, 0, 1.]])
        gt = dict(joints=joints, cam_K=[K], cam_R=[np.eye(3)], cam_t=np.zeros((1, 3)), cam_pos=np.zeros((1, 3)))
        ctx = SimpleNamespace(clip_dir=".", cfg={"width": 64, "height": 64}, gt=gt,
                              n_frames=1, frame_start=None, frame_end=None, glass=set(), log=lambda *_: None)

        def record(parts):
            return label_pass(ctx, [{"pid": 0, "objs": parts}], ball, {})[0]["objects"]["person_0"]

        covered = record([person])
        self.assertEqual(covered["kp_vis"][J["r_wrist"]], 1)
        self.assertGreater(covered["n_samples"], 40)
        self.assertGreater(covered["occlusion"], 0.02)
        self.assertLess(covered["occlusion"], 0.15)
        # The very same obstruction from the person's own geometry hides
        # the joint but does not count towards external occlusion.
        own = record([person, foreground])
        self.assertEqual(own["kp_vis"][J["r_wrist"]], 1)
        self.assertLessEqual(own["n_samples"], 40)
        self.assertEqual(own["occlusion"], 0.)
