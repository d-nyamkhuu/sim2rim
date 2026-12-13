"""Garment tailoring, shell geometry, hand contact, and crowd fit tests."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from sim2rim.sim.action_capture import ALIASES, apply_capture, library, retarget
from sim2rim.core.ball_surface import panel_height
from sim2rim.assets.textures import BALL_DESIGNS, ball_texture
from sim2rim.sim.motion import A, ActionState, Animator
from sim2rim.broadcast import display_timeline
from sim2rim.camera import CameraOperator, camera_arrays, project
from sim2rim.core.court import get_court
from sim2rim.sim.events import SHOWCASES, EventNotFound, event_selector, matching_event, preferred_start
from sim2rim.sim.game import DRIBBLE_IMPACT, Ball, Game, PossessionPlan
from sim2rim.export import ACTION_MAP, _decode_instance, _instance_palette
from sim2rim.sim.physics import BallPhysics, BallState, plan_shot
from sim2rim.sim.plays import _strip_direction, assign_marks, dead_ball, finish, free_throws, jump_ball, pick_and_roll, inbound_after_make
from sim2rim.sim.scenarios import REST, timeout
from sim2rim.pipeline import ClipConfig, generate_clip, human_variant
from sim2rim.render.faces import gaze_angles
from sim2rim.sim.runner import simulate
from sim2rim.core.skeleton import Body, J, PoseParams, assemble
from tests.metrics import contact_skate, continuity, showcase_metrics




from sim2rim.render import garment_geom, rig_pose


class CloseupGeometryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Pure-NumPy geometry and pose solvers import directly without bpy.
        # Only Blender scene constructors in arena/garments need stand-ins here.
        from unittest.mock import MagicMock
        bindings = ("bpy", "bmesh", "mathutils", "mathutils.bvhtree", "mathutils.kdtree")
        with patch.dict(sys.modules, {name: MagicMock() for name in bindings}):
            from sim2rim.render import arena, garments
        cls.arena, cls.garments = arena, garments
        cls.geom, cls.pose = garment_geom, rig_pose
        # Convenience namespace combining pure-NumPy geometry + pose + Blender garment shell helper.
        merged = {k: v for m in (garment_geom, rig_pose) for k, v in vars(m).items() if not k.startswith("__")}
        cls.rig = SimpleNamespace(**merged, _shell=garments._shell, bpy=garments.bpy)

    def test_sideline_spawn_labels_only_team_benches_and_staff(self):
        class Spectator(dict):
            pass
        pools = dict(sit=[dict(crowd_pose="sit", sole_z=0.)], stand=[dict(crowd_pose="stand", sole_z=0.)])
        for tag, category in (("sp_bench", "bench_player"), ("sp_bench2-1", "bench_player"),
                              ("sp_staff1", "coach"), ("sp_cs1", None)):
            with self.subTest(tag=tag):
                col = Mock()
                with patch.object(self.arena.bpy.data.objects, "new", side_effect=lambda *args: Spectator()):
                    self.arena.spawn(col, pools, np.array([[1., 10., 0.]]), np.zeros(1),
                                     np.random.default_rng(1), kind="coach" if category == "coach" else "sit", tag=tag)
                person = col.objects.link.call_args.args[0]
                self.assertEqual(person.get("ignore_category"), category)
                np.testing.assert_array_equal(person.location, [1., 10., 0.])

    def test_square_corners_meet_without_overlapping_faces(self):
        from sim2rim.render.hoop_mesh import square_bars
        bars = np.array(square_bars())
        lo, hi = bars[:, :2] - bars[:, 2:] / 2, bars[:, :2] + bars[:, 2:] / 2
        for horizontal in (0, 1):
            for vertical in (2, 3):
                overlap = np.minimum(hi[horizontal], hi[vertical]) - np.maximum(lo[horizontal], lo[vertical])
                np.testing.assert_allclose(overlap, [0.05, 0], atol=1e-12)

    def test_net_is_one_closed_manifold_through_the_hem(self):
        from collections import Counter, defaultdict
        from sim2rim.render.hoop_mesh import net_cords, net_shape_offsets
        rim = np.array([12.8, 0., 3.05])
        verts, faces, rows = net_cords(rim, 0.24, 0.42, 0.003)
        edges, adjacent = Counter(), defaultdict(set)
        for face in faces:
            self.assertEqual(len(set(face)), 4)
            for a, b in zip(face, np.roll(face, -1)):
                edges[a, b] += 1
                adjacent[a].add(b)
        # Every edge, even at the hem, has an opposing incident face.
        self.assertTrue(all(n == 1 and edges[b, a] == 1 for (a, b), n in edges.items()))
        visited, pending = {0}, [0]
        while pending:
            new = adjacent[pending.pop()] - visited
            visited.update(new)
            pending.extend(new)
        self.assertEqual(len(visited), len(verts))
        self.assertEqual(set(np.unique(rows)), set(np.arange(7)/6))
        transit = verts.copy()
        for weight, delta in zip((0.11, -0.06, -0.14, 0.055), net_shape_offsets(verts, rim, rows)):
            transit += weight * delta
        np.testing.assert_array_equal(transit[rows == 0], verts[rows == 0])
        a, b = np.array(list(edges)).T
        stretch = np.linalg.norm(transit[a]-transit[b], axis=1) / np.linalg.norm(verts[a]-verts[b], axis=1)
        self.assertGreater(stretch.min(), 0.5)
        self.assertLess(stretch.max(), 2.0)

    def test_shell_relaxation_removes_sawtooth_on_tubular_cuff(self):
        theta = np.arange(32) * np.pi / 16
        normal = np.tile(np.column_stack((np.cos(theta), np.sin(theta), np.zeros(32))), (2, 1))
        v = normal * 0.12
        v[32:, 2] = 0.1 + (-1.)**np.arange(32) * 0.014
        rings = [(i, (i+1)%32, 32+(i+1)%32, 32+i) for i in range(32)]
        self.rig._round_shell_edges(v, normal, rings)
        self.assertLess(np.ptp(v[32:, 2]), 0.002)
        np.testing.assert_allclose(np.linalg.norm(v[:, :2], axis=1), 0.12, atol=0.0001)

    def test_shorts_flare_leaves_a_recessed_cuff_outside_the_thigh(self):
        rig = self.rig
        angles = np.arange(16) * (2 * np.pi / 16)
        radial = np.column_stack((np.cos(angles), np.sin(angles), np.zeros(16)))
        normals = np.tile(radial, (6, 1))
        verts = np.vstack([radial * 0.09 + [x, 0, z] for x in (-0.115, 0.115) for z in (1., 0.8, 0.6)])
        faces = [np.array([r+i, r+(i+1)%16, r+(i+1)%16+16, r+i+16])
                 for r in (0, 16, 48, 64) for i in range(16)]
        uvs = [np.array([[0., 0.], [1., 0.], [1., 1.], [0., 1.]]) for _ in faces]
        ease = np.tile(np.repeat([0., 1., 0.], 16), 2)
        weights = np.column_stack((verts[:, 2], 1 - verts[:, 2]))
        hem = np.flatnonzero(verts[:, 2] == 0.6)
        cloth, skin, _ = rig._flare_shorts(verts.copy(), normals, faces, uvs, weights, ease,
                                           np.zeros(len(verts)), 1., 0.55, 1., 1.)
        outward = ((cloth[:len(verts)] - verts) * normals).sum(1)
        self.assertGreater(outward[hem].min(), 0.01)
        self.assertGreater(outward[hem].mean(), outward[verts[:, 2] == 0.8].mean())
        self.assertTrue(np.all(cloth[hem, 0] * np.sign(verts[hem, 0]) >= 0.005 - 1e-8))
        np.testing.assert_allclose(cloth[:len(verts)][verts[:, 2] == 1.], verts[verts[:, 2] == 1.])
        inner = cloth[len(verts):]
        inset = ((cloth[hem] - inner) * normals[hem]).sum(1)
        self.assertTrue(np.all((inset > 0.008) & (inset <= 0.0111)))
        np.testing.assert_allclose(inner[:, 2] - cloth[hem, 2], 0.010)
        self.assertGreater(((inner - verts[hem]) * normals[hem]).sum(1).min(), 0.006)
        self.assertGreater(outward[verts[:, 2] == 0.8].mean(), 0.018)
        np.testing.assert_array_equal(skin[len(verts):], weights[hem])
        np.testing.assert_array_equal(skin[:len(verts)], weights)
        self.assertEqual(len(faces), 64 + len(hem))
        self.assertEqual([len(f) for f in faces], [len(uv) for uv in uvs])
        for strip in uvs[64:]:
            self.assertGreater(abs(np.linalg.det(np.array(strip)[1:3] - strip[0])), 0.01)
        self.assertFalse(np.isin(rig._boundary_edges(faces), hem).any())

    def test_shorts_clear_knees_and_transfer_calf_weights_on_legacy_clips(self):
        path = Path(__file__).resolve().parents[1] / "assets/humans/v5x_f_african_mu55_w40_h100_a50.npz"
        if not path.is_file():
            self.skipTest(f"Optional baked MPFB cache not present: {path.name}")
        with np.load(path) as d:
            v = d["verts"]
            region = self.rig._Regions(d, v, 1.)
            weights = np.zeros((len(v), len(region.names)))
            weights[d["w_vert"], d["w_bone"]] = d["w_val"]
            for length in (-0.01, 0.075, 0.13):
                ids = region.shorts(length)
                faces = np.split(region.fv, region.counts.cumsum()[:-1])
                used = np.unique(np.concatenate([faces[i] for i in ids]))
                self.assertGreaterEqual(v[used, 2].min() - region.heads["calf_l"][2], np.clip(length, 0.045, 0.12))
                w = self.rig._shorts_weights(weights[used].copy(), region.names)
                np.testing.assert_allclose(w.sum(1), 1)
                for side in ("l", "r"):
                    calf, thigh = [region.names.index(b + side) for b in ("calf_", "thigh_")]
                    np.testing.assert_array_equal(w[:, calf], 0)
                    np.testing.assert_allclose(w[:, thigh], (weights[used, calf] + weights[used, thigh])
                                               / weights[used].sum(1), atol=1e-6)

    def test_jersey_openings_cut_across_faces_with_shared_deformation(self):
        path = Path(__file__).resolve().parents[1] / "assets/humans/v5x_f_african_mu55_w40_h100_a50.npz"
        if not path.is_file():
            self.skipTest(f"Optional baked MPFB cache not present: {path.name}")
        with np.load(path) as d:
            body = d["verts"].astype(float)
            region = self.rig._Regions(d, body, 1.)
            fs = np.split(region.fv, region.counts.cumsum()[:-1])
            ids = d["reg_jersey"]
            edges = self.rig._boundary_edges([fs[i] for i in ids])
            chest = region.heads["spine_03"][2]
            upper = np.unique(edges[np.all(body[edges, 2] > chest, axis=1)])
            strip = np.setdiff1d(region.faces(np.isin(np.arange(len(body)), upper)), ids)
            union = [fs[i] for i in np.r_[ids, strip]]
            used = np.unique(np.concatenate(union))
            faces = [np.searchsorted(used, f) for f in union]
            weights = np.zeros((len(body), len(region.names)))
            weights[d["w_vert"], d["w_bone"]] = d["w_val"]
            uv = [body[f, :2] for f in union]
            v, w, _, panels, loops, bare = self.rig._tailor_openings(
                body[used], weights[used], np.ones(len(used)), faces, uv, len(ids), chest)

        fabric = [f for f, skin in zip(panels, bare) if not skin]
        skin = [f for f, is_skin in zip(panels, bare) if is_skin]
        contour = self.rig._boundary_edges(fabric)
        contour = contour[np.all(v[contour, 2] > chest, axis=1)]
        skin_edges = set(map(tuple, self.rig._boundary_edges(skin)))
        self.assertTrue(all(tuple(e) in skin_edges for e in contour))
        np.testing.assert_allclose(w[np.unique(contour)].sum(1), 1, atol=1e-5)
        for face, tex in zip(panels, loops):
            np.testing.assert_allclose(v[face, :2], tex, atol=1e-7)

        def turns(vertices, edges):
            neighbours = {}
            for a, b in edges:
                neighbours.setdefault(a, []).append(b)
                neighbours.setdefault(b, []).append(a)
            return [np.arccos(np.clip(-self.rig._nrm(vertices[a] - vertices[i])
                                      @ self.rig._nrm(vertices[b] - vertices[i]), -1, 1))
                    for i, (a, b) in neighbours.items()]

        old = edges[np.all(body[edges, 2] > chest, axis=1)]
        self.assertLess(np.percentile(turns(v, contour), 95), 0.5 * np.percentile(turns(body, old), 95))
        collar = self.rig._neckline_distance(v, fabric, chest)
        neck = np.unique(contour[np.all(abs(v[contour, 0]) < 0.10, axis=1)])
        self.assertGreater(len(neck), 8)
        np.testing.assert_allclose(collar[neck], 0, atol=1e-8)

    def test_jersey_has_only_cloth_and_shoulder_skin_is_welded(self):
        rig = self.rig
        path = Path(__file__).resolve().parents[1] / "assets/humans/v5x_f_african_mu55_w40_h100_a50.npz"
        if not path.is_file():
            self.skipTest(f"Optional baked MPFB cache not present: {path.name}")
        with np.load(path) as d:
            v = d["verts"]
            region = rig._Regions(d, v, 1.)
            faces = np.split(region.fv, region.counts.cumsum()[:-1])
            uv = np.split(d["uvs"][d["face_uvs"]], region.counts.cumsum()[:-1])
            jersey = d["reg_jersey"]
            chest = region.heads["spine_03"][2]
            edges = rig._boundary_edges([faces[i] for i in jersey])
            upper = np.unique(edges[np.all(v[edges, 2] > chest, axis=1)])
            strip = np.setdiff1d(region.faces(np.isin(np.arange(len(v)), upper)), jersey)
            w = np.zeros((len(v), len(region.names)))
            w[d["w_vert"], d["w_bone"]] = d["w_val"]
            # A zero-clearance shell isolates the topology from the torso fit.
            with patch.object(garment_geom, "_drape_jersey"):
                cloth, patch_data = garment_geom._shell_geometry(
                    v, np.zeros_like(v), region.counts, region.fv, d["face_uvs"], d["uvs"],
                    jersey, 0., (None, None), w, region.names, uniform_ease=np.zeros(len(v)),
                    jersey_torso=(region.heads["pelvis"][2], chest), strip_ids=strip)
            kept = np.setdiff1d(np.arange(len(faces)), np.r_[jersey, strip])
            body, weights, skin, loops, mats = rig._body_geometry(v, w, faces, uv, d["face_mat"], kept, patch_data)
        # Every outer strip edge has the same two vertex IDs on both incident
        # faces, so smooth shading shares one normal on both sides.
        base = set(map(tuple, rig._boundary_edges([faces[i] for i in kept])))
        outer = base & set(map(tuple, rig._boundary_edges([faces[i] for i in strip])))
        boundary = set(map(tuple, rig._boundary_edges(skin)))
        self.assertGreater(len(outer), 80)
        self.assertTrue(outer.isdisjoint(boundary))
        np.testing.assert_array_equal(mats[len(kept):], 0)
        cv, cw, ease, panels, _ = cloth
        cut = rig._boundary_edges(panels)
        seam = np.unique(cut[np.all(cv[cut, 2] > chest, axis=1)])
        ids = {tuple(body[i]): i for i in np.unique(np.concatenate(skin[len(kept):]))}
        seam_body = [ids[tuple(cv[i])] for i in seam]
        np.testing.assert_allclose(weights[seam_body], cw[seam])
        np.testing.assert_array_equal(ease[seam], 0)
        self.assertTrue(all(len(face) == len(tex) for face, tex in zip(skin, loops)))
        material = object()
        with patch.object(self.garments.bpy.data.meshes, "new") as new_mesh, \
                patch.object(self.garments, "fill_mesh") as fill_mock, \
                patch.object(self.garments, "bind_vertex_weights"):
            self.garments._shell("p0_jersey", cloth, region.names, material, Mock(), chest)
        new_mesh.return_value.materials.append.assert_called_once_with(material)
        uploaded = fill_mock.call_args.args[2]
        self.assertEqual(len(uploaded), len(panels))
        self.assertTrue(all(np.array_equal(a, b) for a, b in zip(uploaded, panels)))

    def test_uniform_and_exposed_skin_share_the_raised_shoulder_seam(self):
        rig = self.rig
        # A strip across ribs, shoulder and upper arm. Adjacent faces on the
        # sleeve opening start with the abrupt bone-weight change of a cut kit.
        x, y = np.meshgrid(np.linspace(-0.05, 0.05, 7), np.linspace(-0.12, 0.12, 13))
        # The bare arm descends out from the shoulder in its rest pose.
        slope = np.where(y < 0, 0.75, -0.40)
        vertices = np.column_stack((x.ravel(), y.ravel(), (slope*y).ravel()))
        faces = np.array([(r*7+c, r*7+c+1, (r+1)*7+c+1, (r+1)*7+c)
                          for r in range(12) for c in range(6)])
        normals = rig._nrm(np.column_stack((np.zeros(y.size), -slope.ravel(), np.ones(y.size))))
        arm = (vertices[:, 1] < -0.01).astype(float)
        weights = np.column_stack((1-arm, arm))
        covered = np.flatnonzero(vertices[faces, 1].mean(1) >= 0)
        ease = rig._sew_uniform(vertices, normals, weights, faces, covered, 1.)
        panel = faces[covered]
        used = np.unique(panel)
        exposed = faces[np.setdiff1d(np.arange(len(faces)), covered)]
        seam = np.intersect1d(used, exposed)
        cloth, cloth_weights = rig._fit_shell_edges(
            vertices, normals, used, np.searchsorted(used, panel), np.full(len(used), 0.011),
            (None, None), weights, uniform_ease=ease)
        np.testing.assert_array_equal(ease[seam], 0)
        np.testing.assert_allclose(weights.sum(1), 1)
        self.assertTrue(np.all((weights[seam, 1] > 0.05) & (weights[seam, 1] < 0.95)))

        def triangulate(quads):
            return np.concatenate((quads[:, [0, 1, 2]], quads[:, [0, 2, 3]]))

        def check_pose(name, upper):
            rotation = rig._swing(np.array([[0., -0.8, -0.6]]), rig._nrm(upper)[None])[0]
            def skin(points, w):
                return w[:, :1]*points + w[:, 1:]*(points @ rotation.T)
            body_pose, kit_pose = skin(vertices, weights), skin(cloth, cloth_weights)
            np.testing.assert_allclose(kit_pose[np.searchsorted(used, seam)], body_pose[seam], atol=1e-8)
            # Even the hypothetical replaced skin under the middle of the panel
            # lies on the inside after blending the extreme arm rotation.
            middle = ease[used] > 0.3
            outward = rig._nrm(skin(normals[used], weights[used]))
            gap = ((kit_pose - body_pose[used])*outward).sum(1)
            self.assertGreater(gap[middle].min(), 0.002, name)

            # Check adjacent posed triangles too: an arm can cut diagonally
            # through the fabric while its corresponding seam vertices agree.
            skin_tris = body_pose[triangulate(exposed)]
            kit_tris = kit_pose[np.searchsorted(used, triangulate(panel))]
            for source, target in ((skin_tris, kit_tris), (kit_tris, skin_tris)):
                p = source.reshape(-1, 1, 3)
                direction = np.roll(source, -1, axis=1).reshape(-1, 1, 3) - p
                a, b, c = target.transpose(1, 0, 2)
                edge1, edge2 = b-a, c-a
                cross = np.cross(direction, edge2)
                det = (edge1*cross).sum(-1)
                inv = np.divide(1, det, out=np.zeros_like(det), where=np.abs(det) > 1e-12)
                delta = p-a
                u = (delta*cross).sum(-1)*inv
                cross = np.cross(delta, edge1)
                v = (direction*cross).sum(-1)*inv
                t = (edge2*cross).sum(-1)*inv
                intersects = (u > 1e-6) & (v > 1e-6) & (u+v < 1-1e-6) & (t > 1e-6) & (t < 1-1e-6)
                self.assertFalse(intersects.any(), name)

        for name in ("hook_shot", "block", "dunk", "jump_shot", "dunk_onehand", "finger_roll", "reverse_layup",
                     "euro_step", "pump_fake", "pass_handoff", "pass_skip", "behind_back", "spin_move", "hesitation"):
            anim = Animator(Body(1.96), np.random.default_rng(4))
            act = ActionState(name, aim=np.array([0.25, -0.15, 3.1]))
            g = Game(get_court("nba"), np.random.default_rng(4))
            player = g.players[0]
            g.give_ball(player, "dribble")
            player.set_action(name, 0.)
            raised = []
            for i in range(round(A[name].duration*60)):
                g.t = i / 60
                ball = g.dribble_ball_pos(player, 1/60) if name in ("behind_back", "spin_move", "hesitation") else None
                j, _, _ = anim.update(i/60, 1/60, np.zeros(2), np.zeros(2), 0., act, ball_world=ball)
                raised.append(j[J["r_elbow"]] - j[J["r_shoulder"]])
            for upper in raised:
                check_pose(name, upper)

    def test_tubular_cuffs_trim_across_bone_and_resample_skin_weights(self):
        rig, count = self.rig, 24
        theta = 2*np.pi*np.arange(count)/count
        axis = rig._nrm(np.array([0.3, 0.4, 0.8]))
        along = rig._nrm(np.cross(axis, [1, 0, 0]))
        across = np.cross(axis, along)
        radial = np.cos(theta)[:, None]*along + np.sin(theta)[:, None]*across
        ripple = 0.013*np.sin(3*theta) + 0.009*(-1.)**np.arange(count)
        heights = np.concatenate((-0.10+ripple, 0.10+ripple, np.full(count, -0.25), np.full(count, 0.25)))
        normals = np.tile(radial, (4, 1))
        vertices = 0.07*normals + heights[:, None]*axis
        weights = np.column_stack((0.5-2*heights, 0.5+2*heights))
        polys = [[i, (i+1)%count, count+(i+1)%count, count+i] for i in range(count)]
        triangles = np.array([[2*count+i, 2*count+(i+1)%count, 3*count+i] for i in range(count)])
        # These radial rays pass through a longitudinal edge of the cylindrical
        # body. Return the underlying triangle, as Blender's BVH does.
        def ray(center, direction):
            i = (radial @ direction).argmax()
            return center + 0.07*radial[i], None, i, 0.07
        cloth, fitted_weights = rig._fit_shell_edges(
            vertices, normals, np.arange(2*count), polys, np.full(2*count, 0.004),
            (SimpleNamespace(ray_cast=ray), triangles), weights, [(-0.25*axis, 0.25*axis)])
        for loop in (slice(0, count), slice(count, 2*count)):
            axial = cloth[loop] @ axis
            self.assertLess(np.ptp(axial), 1e-6)
            np.testing.assert_allclose(np.linalg.norm(cloth[loop]-axial[:, None]*axis, axis=1), 0.074, atol=1e-6)
            np.testing.assert_allclose(fitted_weights[loop, 1], 0.5 + 2*axial, atol=1e-6)
        self.assertGreater(np.max(np.abs(fitted_weights-weights[:2*count])), 0.02)

    def test_gym_referee_apron_geometry(self):
        c = get_court("nba")
        L, W = c.half_length, c.half_width
        env = dict(type="gym", wall_gap_x=2.5, wall_gap_y=3.)
        cfg = dict(env=env, people=[dict(jersey_color=[1, 1, 1])], hoop={})
        ctx = SimpleNamespace(
            cfg=cfg, court=c, rig_positions=np.zeros((1, 3)), n_frames=1, stage="rgb",
            cuts=[], root="", log=lambda *a: None, room_height=lambda: 8., display_cfgs=lambda: [],
        )
        with patch.object(self.arena, "add_box") as add_box, patch.object(self.arena, "boxes_mesh") as meshes, \
                patch.object(self.arena, "quad"), patch.object(self.arena, "material"), \
                patch.object(self.arena, "crowd_material"), patch.object(self.arena, "load_protos"), \
                patch.object(self.arena, "spawn", return_value=0) as spawn:
            self.arena.build_gym(ctx, None)
        boxes = {name: (size, center) for name, size, center, *_ in (call.args for call in add_box.call_args_list)}
        size, center = boxes["scorers_table"]
        self.assertGreaterEqual(center[1] - size[1]/2, W + 1.70 - 1e-8)
        groups = {name: (np.asarray(pos), np.asarray(sizes)) for name, pos, sizes, *_ in
                  (call.args for call in meshes.call_args_list)}
        pads, sizes = groups["wall_pads"]
        self.assertGreaterEqual((abs(pads[:, 0]) - sizes[:, 0]/2).min(), L + 2.64 - 1e-8)
        for side in (-1, 1):
            chairs, _ = groups[f"chairs_bench{side}"]
            self.assertGreater(chairs[:, 1].min() - 0.60, W + 1.4)  # seated knees
            staff = next(call.args[2] for call in spawn.call_args_list if call.kwargs["tag"] == f"sp_staff{side}")
            self.assertGreater(staff[:, 1].min() - 0.4, W + 1.)
        tiers, sizes = next(data for name, data in groups.items() if name.startswith("tier_far_"))
        front = (tiers[:, 1] - sizes[:, 1]/2).min()
        self.assertGreaterEqual(front, W + 3.45)
        self.assertLess(groups["chairs_table"][0][:, 1].max() + 0.1, front)
        self.assertLess((tiers[:, 1] + sizes[:, 1]/2).max(), boxes["wall_far"][1][1] - 0.2)

    def test_crowd_height_knee_span_and_bench_footprint(self):
        assets = Path(__file__).resolve().parents[1] / "assets" / "crowd"
        court = get_court("nba")
        chairs = {}
        def record(col, pos, yaw, mat, protos, rng, fill, tag, crowd=None):
            chairs[tag] = pos
            return len(pos)
        with patch.object(self.arena, "_chairs_people", record), patch.object(self.arena, "spawn", return_value=0), \
                patch.object(self.arena, "add_box"), patch.object(self.arena, "quad"), patch.object(self.arena, "material"):
            self.arena.courtside(None, {}, court, {}, np.random.default_rng(2), np.zeros((1, 3)), [],
                                 self.arena.CrowdController())
        apron = chairs["bench1"][:, 1].min() - court.half_width
        pitch = np.diff(chairs["bench1"][:, 0]).min()
        retained = {"sit": 0, "stand": 0}
        for path in assets.glob("c*.npz"):
            with np.load(path) as data:
                pose = str(data["pose"])
                v = self.arena._fit_spectator(data["V"], pose)
            seated = pose.startswith("sit")
            if seated and not self.arena._fits_seat(v):
                continue
            height = 1.28 if seated else 1.75
            retained["sit" if seated else "stand"] += 1
            self.assertAlmostEqual(v[:, 2].min(), 0.)
            self.assertAlmostEqual(v[:, 2].max(), height)
            if seated:
                shoes = v[v[:, 2] < 0.18]
                max_reach = np.linalg.norm(shoes[:, :2], axis=1).max()*1.05 + 0.047
                self.assertLess(max_reach, min(apron, 1.5), path.name)
                knees = v[v[:, 2] < 0.62]
                for yaw in (-0.035, 0.035):
                    width = np.abs(knees[:, 1]*np.cos(yaw) + knees[:, 0]*np.sin(yaw))
                    self.assertLess(width.max()*1.05 + 0.027, pitch/2, path.name)
        self.assertGreater(retained["sit"], 10)
        self.assertGreater(retained["stand"], 1)

    def test_lower_legwear_clears_real_sock_cuffs(self):
        path = Path(__file__).resolve().parents[1] / "assets/humans/v5x_f_african_mu55_w40_h100_a50.npz"
        if not path.is_file():
            self.skipTest(f"Optional baked MPFB cache not present: {path.name}")
        with np.load(path) as d:
            v = d["verts"].astype(float)
            regions = self.rig._Regions(d, v, 1.)
            body = np.split(d["face_verts"], d["face_counts"].cumsum()[:-1])
            shell = v[np.unique(np.concatenate([body[i] for i in d["reg_socks"]]))]
            shoes = d["x10_verts"]
            faces = np.split(d["x10_faces"], d["x10_counts"].cumsum()[:-1])
            mask = self.rig._sock_cuff_faces(shoes, faces, regions.heads["foot_l"][2])
            mpfb = shoes[np.unique(np.concatenate([f for f, keep in zip(faces, mask) if keep]))]

        for sock, sock_offset in ((mpfb, 0.), (shell, 0.004)):
            regions.fit_sock_limits(sock)
            for kind in ("tights", "leg_sleeve"):
                for side in ("l", "r"):
                    with self.subTest(kind=kind, side=side, sock_offset=sock_offset):
                        ids = regions.accessory({"t": kind, "side": side, "to": 1.})
                        panel = [body[i] for i in ids]
                        head = regions.heads["calf_" + side]
                        axis = self.rig._nrm(regions.tails["calf_" + side] - head)
                        def on_leg(points):
                            return points[points[:, 0] * head[0] > 0]
                        top = ((on_leg(sock) - head) @ axis).min() - sock_offset
                        # Bound every face, including interior vertices, even if
                        # the full normal offset points toward the sock.
                        extent = (on_leg(v[np.unique(np.concatenate(panel))]) - head) @ axis
                        self.assertLess(extent.max() + 0.004, top)
                        edges = self.rig._boundary_edges(panel)
                        cuff = np.unique(edges)
                        cuff = cuff[(v[cuff, 0] * head[0] > 0) & ((v[cuff] - head) @ axis > 0)]
                        self.assertGreater(len(cuff), 8)
                        limbs = ("l", "r") if kind == "tights" else (side,)
                        bones = [f"{part}_{leg}" for leg in limbs for part in ("calf", "thigh")]
                        planes = self.rig._cuff_planes(v, edges, [(regions.heads[b], regions.tails[b]) for b in bones])
                        centers = np.array([planes[i][0] for i in cuff])
                        self.assertLess(np.ptp((centers - head) @ axis), 1e-6)
                        hem = ((centers - head) @ axis).mean()
                        self.assertLess(hem, top)
                        interior = np.setdiff1d(np.unique(np.concatenate(panel)), np.unique(edges))
                        self.assertLess(((on_leg(v[interior]) - head) @ axis).max() + 0.004, hem)

    def test_sock_material_follows_whole_cuff_component(self):
        v = np.array([[0, 0, z] for z in (0, 0.12, 0.19, 0.045, 0.08, 0.11, 0.19, 0.25)])
        faces = [[0, 1, 2], [3, 4, 5], [4, 6, 5], [5, 6, 7]]
        np.testing.assert_array_equal(self.rig._sock_cuff_faces(v, faces, 0.085), [False, True, True, True])

    def test_pitched_shoes_clear_floor_with_blended_calf_weights(self):
        n, height = 3, 2.0
        pose = self.rig
        def poses(v):
            return np.tile(v, (n, 1))
        sol, rest, vertices, groups = {}, {}, [], []
        for side, x in (("l", 0.2), ("r", -0.2)):
            ankle = np.array([x, 0., 0.09])
            knee, hip = ankle + [0, 0, 0.47], ankle + [0, 0, 0.93]
            for name, head, tail in (("thigh", hip, knee), ("calf", knee, ankle),
                                     ("foot", ankle, ankle+[0.16, 0, -0.04]),
                                     ("ball", ankle+[0.16, 0, -0.04], ankle+[0.24, 0, -0.065])):
                bone = name+"_"+side
                rest[bone] = np.eye(3), head, np.linalg.norm(tail-head)
                rotation = pose._axis_rotation(poses([0., 1., 0.]), np.array([-0.6, 0., 0.65]))
                sol[bone] = rotation, poses(head), poses(tail)
            for dx, z in ((-0.08, 0.004), (0.05, 0.001), (0.32, 0.085)):
                # A toe-cap point 84 mm above the flat sole becomes the
                # lowest point at toe-off, with both calf and foot influences.
                weights = []
                for name, weight in (("calf", 0.12), ("foot", 0.88)):
                    weights.append(SimpleNamespace(group=len(groups), weight=weight))
                    groups.append(SimpleNamespace(name=name+"_"+side))
                vertices.append(SimpleNamespace(co=np.array([x+dx/10, dx, z]), groups=weights))
            # Pitch along the actual fore-aft (Y) direction.
            sol["foot_"+side] = (pose._axis_rotation(poses([1., 0., 0.]), np.array([0.7, 0., -0.85])),
                                 poses(ankle), poses(ankle+[0.16, 0, -0.04]))
        shoes = SimpleNamespace(data=SimpleNamespace(vertices=vertices), vertex_groups=groups)
        joints = np.zeros((n, len(J), 3))
        pose._seat_soles(shoes, sol, rest, joints, J, height)
        for k, side in enumerate(("l", "r")):
            z = []
            for v in vertices[3*k:3*k+3]:
                xyz = np.zeros((n, 3))
                for g in v.groups:
                    bone = groups[g.group].name
                    rotation, head, _ = sol[bone]
                    xyz += g.weight * (rotation @ (v.co-rest[bone][1]) + head)
                z.append(xyz[:, 2])
            np.testing.assert_allclose(np.min(z, axis=0), 0.001, atol=1e-7)
            np.testing.assert_allclose(sol["thigh_"+side][2], sol["calf_"+side][1])
            np.testing.assert_allclose(sol["calf_"+side][2], sol["foot_"+side][1])

    def test_grip_tangent_preserves_finger_distances_and_free_hand(self):
        # The ball is above the wrist, with an initial 70 degree sideways
        # bend. Swivelling around the ball ray can relieve that bend.
        wrist = np.zeros((2, 3))
        elbow = np.tile([0., -0.30, 0.], (2, 1))
        shoulder = elbow + [0.02, -0.30, 0.]
        toward = np.tile([0., 0., 1.], (2, 1))
        R = rig_pose._axis_rotation(toward, np.full(2, np.radians(70.)))
        forward = np.array([0., 1., 0.])
        axes = (toward[0], np.array([1., 0., 0.]))
        fingers = np.array([[0.02, 0.16, 0.03], [-0.03, 0.14, 0.02], [0.04, 0.07, 0.05]])
        for side in ("l", "r"):
            sol = {"upperarm_" + side: (R, shoulder, elbow), "lowerarm_" + side: (R, elbow, wrist)}
            grip = rig_pose._grip_tangent(R, toward, np.array([1., 0.]), sol, side, forward, axes)
            np.testing.assert_array_equal(grip[1], R[1])
            self.assertGreater(grip[0, 1, 1], np.cos(np.radians(35.)))
            def distances(rotation):
                return np.linalg.norm(fingers @ rotation.T - 0.15 * toward[0], axis=1)
            np.testing.assert_allclose(distances(grip[0]), distances(R[0]))

    def test_free_fingers_withdraw_from_metal_without_pulling_a_grip_or_crossing_a_cut(self):
        court = get_court("nba")
        ring = court.rim_radius + court.rim_tube
        origin = court.rim_center(-1)
        wrist = np.tile(origin + [ring + 0.08, 0., 0.], (4, 1))
        wrist[0, 0] += 0.05
        rot = np.tile(np.eye(3), (4, 1, 1))
        finger = np.array([-0.08, 0., 0.])
        sol, rest = {}, {}
        for side in "lr":
            shoulder = wrist + [0.05, 0., -0.5]
            elbow = wrist + [0.18, 0., -0.26]
            sol["upperarm_" + side] = rot, shoulder, elbow
            sol["lowerarm_" + side] = rot, elbow, wrist
            sol["hand_" + side] = rot, wrist, wrist + finger
            rest["hand_" + side] = np.eye(3), np.zeros(3), 0.08
        mesh = np.tile(finger, (2, 1)), ["hand_l", "hand_r"], np.arange(2), np.arange(2), np.ones(2)
        ball = np.zeros_like(wrist)
        ball[2] = wrist[2] + finger - [court.ball_radius, 0., 0.]
        rig_pose._clear_hand_rims(sol, rest, {}, {}, mesh, court, ball, [False, True, False, False], 30)
        for side in "lr":
            moved = sol["hand_" + side][1]
            np.testing.assert_array_equal(moved[[0, 2]], wrist[[0, 2]])
            self.assertTrue(np.all(moved[[1, 3], 0] > wrist[[1, 3], 0] + court.rim_tube))

    def test_grip_at_full_extension_preserves_arm_lengths_and_proper_rotations(self):
        shoulder, elbow, wrist = np.array([[0., 0., 0.], [0., 0.31, 0.], [0., 0.6, 0.]])
        targets = np.array([[0., 0.55, 0.], [0.5, 0.7, 0.], [0., 0., 0.]])
        el, wr = rig_pose._grip_ik(shoulder, elbow, wrist, targets)
        np.testing.assert_allclose(np.linalg.norm(el - shoulder, axis=1), 0.31)
        np.testing.assert_allclose(np.linalg.norm(wr - el, axis=1), 0.29)
        forward, palm = np.eye(3)[1:]
        options = rig_pose._grip_candidates(np.eye(3)[None], forward[None], forward, palm, 0.12, np.array([0.22]))
        np.testing.assert_allclose(np.linalg.det(options), 1.)

    def test_grip_path_spreads_a_fast_turn_only_within_a_continuous_hold(self):
        # Both middle grips fit the ball. The slightly cheaper one puts
        # the entire turn on the first edge, which is fine only at a cut.
        for fps in (24, 30, 60):
            with self.subTest(fps=fps):
                step = np.radians(1050 / fps)
                angles = step * np.array([0., 0., 1., 0.5, 1., 1.])
                choices = rig_pose._axis_rotation(np.tile([0., 1., 0.], (6, 1)), angles).reshape(3, 2, 3, 3)
                offset = np.zeros((3, 2, 6))
                cost = np.array([[0., 0.], [0., 0.5], [0., 0.]])
                for segment, expected in (([0, 0, 0], 1), ([0, 1, 1], 0)):
                    _, path = rig_pose._grip_path(choices, choices[..., 1], offset, cost.copy(), segment, fps)
                    self.assertEqual(path[1], expected)

    def test_grip_path_avoids_sudden_wrist_bend_even_if_the_hand_is_stationary(self):
        choices = np.tile(np.eye(3), (3, 2, 1, 1))
        angles = np.radians([0., 0., 65., 32.5, 65., 65.])
        forearm = np.stack([np.sin(angles), np.cos(angles), np.zeros(6)], axis=1).reshape(3, 2, 3)
        cost = np.array([[0., 0.], [0., 0.5], [0., 0.]])
        _, path = rig_pose._grip_path(choices, forearm, np.zeros((3, 2, 6)), cost, [0, 0, 0], 24)
        self.assertEqual(path[1], 1)

    def test_repeated_dribble_contacts_keep_fingers_seated_without_a_wrist_snap(self):
        result = simulate(start="jump_ball", duration=5, fps=24, seed=34)
        for model in ("v5x_m_african_mu55_w40_h75_a50", "v5x_f_african_mu55_w40_h100_a50"):
            with self.subTest(model=model):
                sol, rest, bones, curves, mesh, ball, radius, held = self.posed_hands(result, 5, 24, model)
                hand, wrist, _ = sol["hand_r"]
                forearm = sol["lowerarm_r"][0]
                relative = forearm.transpose(0, 2, 1) @ hand
                self.assert_turn_below(hand[57:92], 45)
                self.assert_turn_below(relative[57:92], 60)
                idx = np.array([60, 61, 71, 72, 87, 88])
                for t in idx[1::2]:
                    self.assert_turn_below(relative[t-1:t+1], 45)
                self.assertTrue(held[idx].all())
                transforms = rig_pose._hand_transforms(hand, rest, "r", bones, curves, idx)
                skin = rig_pose._skin(mesh, transforms) + wrist[idx, None]
                gap = np.linalg.norm(skin - ball[idx, None], axis=2).min(1) - radius
                self.assertLess(np.abs(gap).max(), 0.005)

    def test_shared_grips_clear_both_hands_and_use_the_finger_pads(self):
        from scipy.spatial import cKDTree

        # A hand can clear the ball and still intersect the opposite palm
        # or balance on the thumb with the other fingers curled underneath.
        for start, seed, model, first, last in (
            ("outlet_break", 17, "v5x_f_african_mu90_w72_h100_a50", 62, 68),
            ("buzzer_beater", 44, "v4x_m_mixed_mu85_w45_h100_a50", 13, 22),
        ):
            with self.subTest(start=start):
                result = simulate(start=start, duration=5, fps=24, seed=seed)
                sol, rest, bones, curves, mesh, ball, radius, held = self.posed_hands(result, 0, 24, model)
                idx = np.arange(first, last + 1)
                hands = []
                for side in "lr":
                    R, w, _ = sol["hand_" + side]
                    tf = rig_pose._hand_transforms(R, rest, side, bones, curves, idx)
                    skin = rig_pose._skin(mesh, tf) + w[idx, None]
                    hands.append(skin)
                    gap = np.linalg.norm(skin - ball[idx, None], axis=2).min(1) - radius
                    self.assertGreaterEqual(gap.min(), 0.)
                    self.assertLess(gap.max(), 0.015)
                    thumb, index, middle = [
                        rig_pose._skin(mesh, {k: v for k, v in tf.items() if k.startswith(digit + "_")})
                        for digit in ("thumb", "index", "middle")
                    ]
                    for a, b in zip(thumb, index):
                        self.assertGreater(cKDTree(a).query(b)[0].min(), 0.004)
                    if start == "outlet_break" and side == "r":
                        pads = np.concatenate((index, middle), axis=1) + w[idx, None]
                        self.assertLess(np.linalg.norm(pads - ball[idx, None], axis=2).min(1).max(), radius + 0.015)
                        self.assert_turn_below(sol["lowerarm_r"][0][37:45], 60)
                        self.assert_turn_below(R[60:80], 45)
                for left, right in zip(*hands):
                    self.assertGreater(cKDTree(left).query(right)[0].min(), 0.005)

    def test_fingertip_clearance_preserves_the_planned_wrist_turn(self):
        result = simulate(start="transition", duration=5, fps=24, seed=36)
        for model in ("v5n_m_african_mu55_w45_h100_a50", "v4x_m_caucasian_mu60_w60_h100_a50"):
            with self.subTest(model=model):
                sol, rest, bones, curves, mesh, ball, radius, held = self.posed_hands(result, 0, 24, model)
                R, w, _ = sol["hand_r"]
                idx = np.arange(72, 79)
                self.assertTrue(held[idx].all())
                self.assert_turn_below(R[idx], 45)
                tf = rig_pose._hand_transforms(R, rest, "r", bones, curves, idx)
                skin = rig_pose._skin(mesh, tf) + w[idx, None]
                gap = np.linalg.norm(skin - ball[idx, None], axis=2).min(1) - radius
                self.assertGreaterEqual(gap.min(), 0.)
                self.assertLess(gap.max(), 0.005)

    def test_returning_dribble_prepares_the_palm_before_contact(self):
        for start, seed, pid, side, frame in (("jump_ball", 34, 5, "r", 102), ("zone_offense", 66, 1, "r", 47),
                                              ("pnr", 60, 0, "l", 91)):
            with self.subTest(start=start):
                result = simulate(start=start, duration=5, fps=24, seed=seed)
                sol, rest, bones, curves, mesh, ball, radius, _ = self.posed_hands(
                    result, pid, 24, "v2_m_caucasian_mu50_w55_h60")
                name = "hand_" + side
                rotation, wrist, _ = sol[name]
                forward = rig_pose._nrm(bones["middle_01_" + side].head_local - rest[name][1])
                across = bones["index_01_" + side].head_local - bones["pinky_01_" + side].head_local
                normal = (1 if side == "l" else -1) * rig_pose._nrm(np.cross(forward, across))
                delta = rotation[frame] @ rest[name][0].T
                ray = rig_pose._nrm(ball[frame] - wrist[frame] - delta @ forward * 0.07)
                self.assertGreater(ray @ (delta @ normal), 0.5)
                idx = np.array([frame, frame + 1])
                tf = rig_pose._hand_transforms(rotation, rest, side, bones, curves, idx)
                gap = np.linalg.norm(rig_pose._skin(mesh, tf) + wrist[idx, None] - ball[idx, None], axis=2).min(1) - radius
                self.assertGreater(gap[0], 0.)
                self.assertAlmostEqual(gap[1], 0., delta=0.01)
                self.assert_turn_below(rotation[frame - 2:frame + 3], 45)

    def test_hands_stay_apart_on_the_way_into_a_catch(self):
        result = simulate(start="fullcourt_press", duration=5, fps=30, seed=67)
        sol, rest, bones, curves, mesh, ball, radius, held = self.posed_hands(
            result, 6, 30, "v5x_m_african_mu55_w40_h75_a50")
        first = np.flatnonzero(held)[0]
        idx = np.arange(first - 3, first + 1)
        lateral = rig_pose._nrm(sol["upperarm_l"][1] - sol["upperarm_r"][1])
        gap = np.zeros(3)
        for side, sign in (("l", 1), ("r", -1)):
            hand, wrist, _ = sol["hand_" + side]
            self.assert_turn_below(hand[first - 4:first + 3], 45)
            transforms = rig_pose._hand_transforms(hand, rest, side, bones, curves, idx)
            skin = rig_pose._skin(mesh, transforms) + wrist[idx, None]
            gap += (sign * np.sum(skin[:-1] * lateral[idx[:-1], None], axis=2)).min(axis=1)
            self.assertAlmostEqual(np.linalg.norm(skin[-1] - ball[first], axis=1).min(), radius, delta=0.005)
        self.assertGreater(gap.min(), 0.005)

    def test_high_two_hand_grip_keeps_both_palms_inward_through_gather(self):
        result = simulate(start="outlet_break", duration=4.5, fps=24, seed=17)
        event = next(e for e in result["events"] if e["type"] == "catch")
        self.assert_grip(result, event["player"], event["frame"], 10, 24)

    def test_both_palms_and_smoothed_fingers_track_shooting_grips(self):
        for start, seed, t in (("free_throw", 37, 82), ("pump_fake_drive", 57, 12)):
            with self.subTest(start=start):
                result = simulate(start=start, duration=5, fps=30, seed=seed)
                self.assert_grip(result, result["frames"][t]["ball_holder"], t, 9, 30)

    def test_roll_correction_damps_alternating_twist_without_crossing_a_cut(self):
        # Four corrections (world and local, before and after) can coincide
        # at one frame. Overcorrection used to amplify the next reversal.
        axis = np.tile([0., 1., 0.], (19, 1))
        angles = np.radians([70., -70.] * 9 + [165.])
        forearm = rig_pose._axis_rotation(axis, angles)
        hand = np.tile(np.eye(3), (len(axis), 1, 1))
        solved = rig_pose._share_roll(hand, forearm.copy(), axis, np.arange(18) < 17, np.radians(27))
        self.assert_turn_below(solved[:-1], 35)
        np.testing.assert_array_equal(solved[-1], forearm[-1])
        np.testing.assert_allclose(solved[:, :, 1], axis, atol=1e-10)

    def test_wrist_travel_shares_braking_without_crossing_a_cut(self):
        wrist = np.zeros((7, 3))
        wrist[2, 0] = 0.42
        wrist[5:] = 3.
        mobility = np.ones(7)
        mobility[2] = 0.08
        for _ in range(18):
            rig_pose._ease_displacement(wrist, np.arange(6) != 4, mobility, 30)
        self.assertLess(np.abs(np.diff(wrist[:5], axis=0)).max() * 30, 10.)
        self.assertLess(np.abs(np.diff(wrist[:5], n=2, axis=0)).max() * 30, 8.)
        self.assertGreater(wrist[2, 0], 0.32)
        np.testing.assert_array_equal(wrist[5:], 3.)

    def test_free_fingers_clear_the_ball_during_a_pickup_and_swat(self):
        for start, seed, fps, pid, model, frames in (
            ("euro_step", 56, 24, 4, "v4n_m_caucasian_mu60_w55_h60_a62", [78, 79, 81, 82, 83]),
            ("goaltending", 47, 30, 3, "v2_f_african_mu60_w45_h100", [78, 79, 84]),
        ):
            with self.subTest(start=start):
                result = simulate(start=start, seed=seed, duration=5, fps=fps)
                sol, rest, bones, curves, mesh, ball, radius, _ = self.posed_hands(result, pid, fps, model)
                idx = np.array(frames)
                for side in "lr":
                    name = "hand_" + side
                    rot, wrist, _ = sol[name]
                    tf = rig_pose._hand_transforms(rot, rest, side, bones, curves, idx)
                    skin = rig_pose._skin(mesh, tf) + wrist[idx, None]
                    gap = np.linalg.norm(skin - ball[idx, None], axis=2).min(1) - radius
                    self.assertGreater(gap.min(), 0.)
                    if side == "l":
                        self.assertLess(gap[frames.index(82 if start == "euro_step" else 79)], 0.01)
                    forward = rig_pose._nrm(bones["middle_01_" + side].head_local - rest[name][1])
                    across = bones["index_01_" + side].head_local - bones["pinky_01_" + side].head_local
                    palm = (1 if side == "l" else -1) * rig_pose._nrm(np.cross(forward, across))
                    delta = tf[name][0]
                    ray = rig_pose._nrm(ball[idx] - wrist[idx] - delta @ forward * 0.07)
                    facing = np.sum((delta @ palm) * ray, axis=1)
                    self.assertTrue(np.all(facing[gap < 0.03] > 0.5))

    def test_clap_and_running_catch_keep_opposing_fingers_apart(self):
        from scipy.spatial import cKDTree

        height, fps = 1.94, 30
        for action in ("clap", "running_catch"):
            with self.subTest(action=action):
                body = Body(height)
                animator = Animator(body, np.random.default_rng(502 + list(A).index(action)))
                state, frames = ActionState(action), []
                for i in range(round(A[action].duration * fps) + 1):
                    for sub in range(2):
                        joints, ball, _ = animator.update((i + 0.5 * sub) / fps, 0.5 / fps, np.zeros(2),
                                                           np.zeros(2), 0., state)
                    frames.append(dict(joints=joints[None], ball_pos=ball if ball is not None else [8., 4., 1.],
                                       ball_holder=0 if ball is not None else -1, cut=i == 0))
                events = []
                if A[action].catch is not None:
                    events.append(dict(type="catch", frame=round(A[action].catch * A[action].duration * fps), player=0))
                result = dict(frames=frames, events=events, game=SimpleNamespace(people=[SimpleNamespace(body=body)]))
                sol, rest, bones, curves, mesh, *_ = self.posed_hands(result, 0, fps, "v2_f_african_mu60_w45_h100")
                surfaces = []
                idx = np.array([6, 7, 8, 18, 19, 20] if action == "clap" else [9, 10, 11])
                lateral = rig_pose._nrm(sol["upperarm_l"][1] - sol["upperarm_r"][1])
                ahead = np.cross(lateral, [0., 0., 1.])
                for side, sign in (("l", 1), ("r", -1)):
                    name = "hand_" + side
                    rotation, wrist, _ = sol[name]
                    _, shoulder, elbow = sol["upperarm_" + side]
                    tf = rig_pose._hand_transforms(rotation, rest, side, bones, curves, np.arange(len(wrist)))
                    surfaces.append(rig_pose._skin(mesh, tf) + wrist[:, None])
                    # A smooth, collision-free pose can still lead with both
                    # elbows or present the edges of the fingers to one another.
                    forward = rig_pose._nrm(bones["middle_01_" + side].head_local - rest[name][1])
                    across = bones["index_01_" + side].head_local - bones["pinky_01_" + side].head_local
                    palm = sign * rig_pose._nrm(np.cross(forward, across))
                    delta = tf[name][0][idx]
                    self.assertGreater(np.sum(delta @ palm * (-sign * lateral[idx]), axis=1).min(), 0.9)
                    self.assertGreater(np.sum(delta @ forward * ahead[idx], axis=1).min(), 0.65)
                    self.assertGreater((shoulder[idx, 2] - elbow[idx, 2]).min(), 0.15)
                    self.assertGreater(np.sum((wrist - elbow)[idx] * ahead[idx], axis=1).min(), 0.1)
                    forearm = rig_pose._nrm(wrist[idx] - elbow[idx])
                    self.assertGreater(np.sum(delta @ forward * forearm, axis=1).min(), np.cos(np.radians(45)))
                gaps = np.array([cKDTree(a).query(b)[0].min() for a, b in zip(*surfaces)])
                self.assertGreater(gaps.min(), 0.001)
                if action == "clap":
                    self.assertLess(gaps[idx].max(), 0.01)
                    width = np.sum((sol["hand_l"][1] - sol["hand_r"][1]) * lateral, axis=1)
                    self.assertGreater(width[idx].min(), 0.04)
                    self.assertLess(width[idx].max(), 0.09)
                    self.assertGreater(width[12], 0.18)

    def test_guide_hand_slides_past_the_face_without_losing_its_grip(self):
        result = simulate(start="running_bank", seed=69, duration=5, fps=30)
        for model in ("v5n_m_asian_mu55_w50_h100_a50", "v5x_m_caucasian_mu70_w40_h75_a50"):
            with self.subTest(model=model):
                sol, rest, bones, curves, mesh, ball, radius, held = self.posed_hands(result, 5, 30, model)
                idx = np.arange(129, 134)
                self.assertTrue(held[idx].all())
                hand, wrist, _ = sol["hand_l"]
                tf = rig_pose._hand_transforms(hand, rest, "l", bones, curves, idx)
                skin = rig_pose._skin(mesh, tf) + wrist[idx, None]
                gap = np.linalg.norm(skin - ball[idx, None], axis=2).min(1) - radius
                self.assertGreater(gap.min(), 0.)
                self.assertLess(gap.max(), 0.005)
                head = sol["head"][1][idx]
                self.assertGreater(np.linalg.norm(skin - head[:, None], axis=2).min(), 0.12)
                self.assert_turn_below(hand[126:137], 45)

    def test_wrist_easing_respects_pinned_contacts_and_cuts(self):
        # Straight arm, fixed elbow. The wrist rolls 130 degrees in one
        # frame before contact, then the camera cuts to the opposite pose.
        n = 16
        across, forward, palm = np.eye(3)
        elbow = np.zeros((n, 3))
        shoulder, wrist = elbow - 0.32 * forward, elbow + 0.29 * forward
        rotation = rig_pose._axis_rotation(np.tile(forward, (n, 1)), np.radians([0.] * 6 + [130.] * 5 + [-30.] * 5))
        forearm = np.tile(np.eye(3), (n, 1, 1))
        pinned, segment = np.arange(n) == 7, np.arange(n) >= 11
        for fps in (24, 30, 60):
            hand, fore, el = rig_pose._ease_wrist_turns(
                rotation, forearm, shoulder, elbow, wrist, forward, (palm, across), 1., pinned, segment, fps)
            np.testing.assert_array_equal(hand[pinned], rotation[pinned])
            np.testing.assert_array_equal(hand[11:], rotation[11:])
            np.testing.assert_array_equal(el, elbow)
            np.testing.assert_allclose(fore @ forward, np.tile(forward, (n, 1)), atol=1e-10)
            for R in (hand, fore.transpose(0, 2, 1) @ hand):
                self.assert_turn_below(R[:11], 45)

    def assert_turn_below(self, rotations, degrees):
        trace = np.sum(rotations[1:] * rotations[:-1], axis=(1, 2))
        angles = np.degrees(np.arccos(np.clip((trace - 1) / 2, -1, 1)))
        self.assertLess(angles.max(), degrees, f"sharpest turn at sample {angles.argmax() + 1}")

    def test_elbow_swivel_eases_a_reversal_without_stretching_the_arm(self):
        n = 15
        across, forward, palm = np.eye(3)
        shoulder, wrist = np.zeros((n, 3)), np.tile(0.4 * forward, (n, 1))
        elbow = 0.5 * wrist - 0.22 * across
        elbow[n // 2] = 0.5 * wrist[n // 2] - 0.22 * palm
        axis = rig_pose._nrm(wrist - elbow)
        pose = rig_pose._swing(np.tile(forward, (n, 1)), axis)
        _, fore, moved = rig_pose._ease_wrist_turns(
            pose, pose, shoulder, elbow, wrist, forward, (palm, across), 1.,
            np.zeros(n, bool), np.zeros(n, int), 30)
        for point in (shoulder, wrist):
            np.testing.assert_allclose(np.linalg.norm(moved - point, axis=1), np.linalg.norm(elbow - point, axis=1))
        np.testing.assert_allclose(fore @ forward, rig_pose._nrm(wrist - moved), atol=1e-7)
        self.assertLess(np.linalg.norm(np.diff(moved, axis=0), axis=1).max(), 0.15)

    def test_free_arm_travel_preserves_pins_lengths_and_cut_boundaries(self):
        n = 18
        sh = np.zeros((n, 3))
        el = sh + [0.3, 0., 0.]
        wr = el + [0., 0.3, 0.]
        wr[6:12] = el[6:12] + [0., 0., 0.3]
        rotations = np.tile(np.eye(3), (n, 1, 1))
        sol = {"upperarm_r": (rotations, sh, el), "lowerarm_r": (rotations, el, wr),
               "hand_r": (rotations, wr, wr + [0., 0.1, 0.])}
        pinned, cut = np.arange(n) == 5, np.arange(n) >= 12
        rig_pose._ease_arm_travel(sol, "r", sh + [2., 0., 0.], 0.12, pinned, cut, 24, 1.9)
        _, elbow, wrist = sol["lowerarm_r"]
        np.testing.assert_allclose(wrist[pinned | cut], wr[pinned | cut], atol=1e-10)
        np.testing.assert_allclose(np.linalg.norm(elbow - sh, axis=1), 0.3)
        np.testing.assert_allclose(np.linalg.norm(wrist - elbow, axis=1), 0.3)
        self.assertLess(np.linalg.norm(np.diff(wrist[:12], axis=0), axis=1).max(), 0.25)
        np.testing.assert_array_equal(sol["hand_r"][1], wrist)

    def test_tight_recovery_arc_does_not_fold_the_elbow_over_the_shoulder(self):
        n = 17
        sh = np.zeros((n, 3))
        rot = np.tile(np.eye(3), (n, 1, 1))
        for side, other, sign in (("r", "l", -1.), ("l", "r", 1.)):
            # A fast free wrist goes past the shoulder. Smoothing the
            # straight chord alone collapses the arm against the body.
            wrist = np.tile([0., sign * 0.16, 0.], (n, 1))
            wrist[:8, 2] = 0.32
            el = sh + [0., 0., 0.3]
            el, wrist = rig_pose._grip_ik(sh, el, el + [0., sign * 0.3, 0.], wrist)
            el[11, 2] *= -1  # Same wrist and lengths, opposite elbow pole.
            sol = {"upperarm_" + side: (rot, sh, el), "lowerarm_" + side: (rot, el, wrist),
                   "hand_" + side: (rot, wrist, wrist + [0.1, 0., 0.]),
                   "upperarm_" + other: (rot, sh - [0., sign * 0.4, 0.], el)}
            rig_pose._ease_arm_travel(sol, side, sh + [2., 0., 0.], 0.12, np.zeros(n, bool), np.zeros(n), 30, 1.9)
            _, bend, end = sol["lowerarm_" + side]
            self.assertLess(bend[10, 2], 0.)
            self.assertGreater(np.linalg.norm(end[10]), 0.25)
            np.testing.assert_allclose(np.linalg.norm(bend, axis=1), 0.3)
            np.testing.assert_allclose(np.linalg.norm(end - bend, axis=1), 0.3)

    def test_free_hand_clears_head_without_moving_contact_or_crossing_cut(self):
        n = 18
        head = np.zeros((n, 3))
        shoulder = head + [0.2, 0., -0.25]
        wrist = head + [0.24, 0., 0.]
        wrist[:, 2] = np.linspace(0.7, -0.7, n)
        fixed, segment = np.arange(n) == 6, np.arange(n) >= 11
        for sign in (-1, 1):
            forward = np.tile([-sign, 0., 0.], (n, 1))
            across = [sign, 1., 1.]
            shift = rig_pose._head_clearance(forward, wrist * across, shoulder * across, head, 2., fixed, segment, 30)
            np.testing.assert_array_equal(shift[fixed | segment], 0.)
            self.assertGreater(sign * shift[8, 0], 0.08)
            self.assertLessEqual(np.linalg.norm(np.diff(shift[:11], axis=0), axis=1).max(), 1.6 / 30)

    def test_reverse_layup_release_has_no_wrist_snap_on_either_rig(self):
        result = simulate(start="reverse_layup", duration=5, fps=30, seed=55)
        for model in ("v5x_m_african_mu55_w40_h75_a50", "v5x_f_african_mu55_w40_h100_a50"):
            with self.subTest(model=model):
                sol, *_ = self.posed_hands(result, 0, 30, model)
                for side in "lr":
                    hand = sol["hand_" + side][0]
                    fore = sol["lowerarm_" + side][0]
                    for rotations in (hand, fore.transpose(0, 2, 1) @ hand):
                        self.assert_turn_below(rotations[82:99], 50)

    def test_overhead_reach_requires_approach_and_stops_at_cuts_or_contact(self):
        joints = np.zeros((10, len(J), 3))
        joints[:, J["l_wrist"]] = [0.16, 0., 0.6]
        joints[:, J["r_wrist"]] = [-0.16, 0., 0.6]
        ball = np.zeros((10, 3))
        ball[:, 2] = [1.7, 1.6, 1.1, 1.2, 1.0, 1.1, 1., 1.1, 1.2, 1.]
        free = np.ones(10, bool)
        free[7] = False
        joints[9, J["r_wrist"], 2] = 0.1
        segment = np.arange(10) >= 4
        idx = rig_pose._overhead_reach(joints, J, ball, 0.12, free, segment, 30)
        np.testing.assert_array_equal(idx, [2, 3, 6])

    def test_missed_rebound_palms_face_inward_and_up_without_a_wrist_flip(self):
        result = simulate(start="pregame_warmup", duration=5, fps=24, seed=38)
        for model in ("v5x_m_african_mu90_w45_h100_a50", "v5x_f_african_mu55_w40_h100_a50"):
            with self.subTest(model=model):
                sol, rest, bones, curves, mesh, ball, radius, held = self.posed_hands(result, 4, 24, model)
                idx = np.arange(49, 53)
                self.assertFalse(held[idx].any())
                recovery = np.arange(58, 62)
                lateral = rig_pose._nrm(sol["upperarm_l"][1] - sol["upperarm_r"][1])
                gap = np.zeros(len(recovery))
                for side, other, sign in (("l", "r", 1), ("r", "l", -1)):
                    name = "hand_" + side
                    R, wrist, _ = sol[name]
                    F = sol["lowerarm_" + side][0]
                    for rotation in (R, F.transpose(0, 2, 1) @ R):
                        self.assert_turn_below(rotation[40:63], 45)
                    finger = lambda f: bones[f + "_01_" + side].head_local
                    forward = rig_pose._nrm(finger("middle") - rest[name][1])
                    across = rig_pose._nrm(finger("index") - finger("pinky"))
                    palm = sign * rig_pose._nrm(np.cross(forward, across))
                    transforms = rig_pose._hand_transforms(R, rest, side, bones, curves, idx)
                    rotation = transforms[name][0]
                    # A smooth palm can still be twisted halfway around the forearm.
                    forearm = F[idx] @ rest["lowerarm_" + side][0].T
                    alignment = np.sum((rotation @ across) * (forearm @ across), axis=1)
                    self.assertGreater(alignment.min(), np.cos(np.radians(30)), side)
                    toward = rig_pose._nrm(ball[idx] - wrist[idx] - rotation @ forward * 0.07)
                    inward = rig_pose._nrm(sol["hand_" + other][1][idx] - wrist[idx])
                    for direction in (inward, toward):
                        self.assertGreater(np.sum((rotation @ palm) * direction, axis=1).min(), 0.45, side)
                    skin = rig_pose._skin(mesh, transforms) + wrist[idx, None]
                    self.assertGreater(np.linalg.norm(skin - ball[idx, None], axis=2).min(), radius)
                    # A centreline capsule alone missed the side of the hand
                    # as it passed the temple on the way down.
                    down = np.arange(53, 62)
                    tf = rig_pose._hand_transforms(R, rest, side, bones, curves, down)
                    head = np.stack([result["frames"][i]["joints"][4, J["head"]] for i in down])
                    skin = rig_pose._skin(mesh, tf) + wrist[down, None]
                    self.assertGreater(np.linalg.norm(skin - head[:, None], axis=2).min(), 0.145)
                    self.assertLess(np.linalg.norm(np.diff(wrist[down], axis=0), axis=1).max() * 24, 10.)
                    transforms = rig_pose._hand_transforms(R, rest, side, bones, curves, recovery)
                    skin = rig_pose._skin(mesh, transforms) + wrist[recovery, None]
                    gap += (sign * np.sum(skin * lateral[recovery, None], axis=2)).min(axis=1)
                self.assertGreater(gap.min(), 0.005, "fingers cross as the arms come down")

    def posed_hands(self, result, pid, fps, model):
        path = Path(__file__).resolve().parents[1] / "assets/humans" / (model + ".npz")
        if not path.is_file():
            self.skipTest(f"Optional baked MPFB cache not present: {path.name}")
        self.assertGreaterEqual(pid, 0)
        events = [e for e in result["events"] if e.get("player") == pid and e["type"] in ("shot", "catch", "block", "pass")]
        height = result["game"].people[pid].body.height
        # Reconstruct the rest axes from the baked bones without starting Blender.
        with np.load(path) as d:
            scale = height / float(d["height"])
            heads, tails = d["bone_heads"] * scale, d["bone_tails"] * scale
            names = list(map(str, d["bone_names"]))
            mesh = d["verts"] * scale, names, d["w_bone"], d["w_vert"], d["w_val"]
            axis = rig_pose._nrm(tails - heads)
            basis = rig_pose._axis_rotation(axis, d["bone_rolls"]) @ rig_pose._swing(np.tile([0., 1., 0.], (len(axis), 1)), axis)
        bones = {n: SimpleNamespace(name=n, head_local=h, tail_local=e, length=np.linalg.norm(e-h), matrix_local=m)
                 for n, h, e, m in zip(names, heads, tails, basis)}
        arm = SimpleNamespace(data=SimpleNamespace(bones=bones), pose=SimpleNamespace(bones=bones))
        rest = {n: (b.matrix_local, b.head_local, b.length) for n, b in bones.items()}
        frames = result["frames"]
        joints = np.stack([f["joints"][pid] for f in frames])
        ball = np.stack([f["ball_pos"] for f in frames])
        held = np.array([f["ball_holder"] == pid for f in frames])
        radius = get_court("nba").ball_radius
        sol = rig_pose.solve_pose(rest, joints, J)
        curves = rig_pose._pose_hands(arm, sol, rest, joints, J, ball, events, fps,
                                      np.array([f["cut"] for f in frames]), radius, mesh, held, height)
        return sol, rest, bones, curves, mesh, ball, radius, held

    def assert_grip(self, result, pid, t, count, fps):
        sol, rest, bones, curves, mesh, ball, radius, held = self.posed_hands(
            result, pid, fps, "v5x_f_african_mu55_w40_h100_a50")
        idx = np.arange(t, t + count)
        self.assertTrue(held[idx].all())
        for side, sign in (("l", 1), ("r", -1)):
            name = "hand_" + side
            R, wrist, _ = sol[name]
            finger = lambda f: bones[f + "_01_" + side].head_local
            forward = rig_pose._nrm(finger("middle") - rest[name][1])
            palm = sign * rig_pose._nrm(np.cross(forward, finger("index") - finger("pinky")))
            transforms = rig_pose._hand_transforms(R, rest, side, bones, curves, idx)
            rotation = transforms[name][0]
            toward = rig_pose._nrm(ball[idx] - wrist[idx] - rotation @ forward * 0.07)
            self.assertGreater(np.sum((rotation @ palm) * toward, axis=1).min(), 0.65, side)
            skin = rig_pose._skin(mesh, transforms) + wrist[idx, None]
            gap = np.linalg.norm(skin - ball[idx, None], axis=2).min(1) - radius
            self.assertLess(np.abs(gap).max(), 0.015, side)

    def test_hand_fit_limits_shot_bend_and_swat_contacts_with_fingertips(self):
        rig = self.rig
        n, t, radius = 11, 5, 0.12
        bones, sol, rest, vertices, names = {}, {}, {}, [], []
        for finger, x in (("index", 0.02), ("middle", 0.), ("ring", -0.015), ("pinky", -0.03), ("thumb", 0.045)):
            for segment in range(1, 4):
                name = f"{finger}_{segment:02d}_l"
                origin = np.array([x, 0.08+0.027*(segment-1), 0.])
                end = origin+[0., 0.027, 0.]
                bones[name] = SimpleNamespace(head_local=origin, tail_local=end, length=0.027,
                                              matrix_local=np.eye(4), name=name)
                names.append(name)
                vertices.append(end)
        arm = SimpleNamespace(data=SimpleNamespace(bones=bones), pose=SimpleNamespace(bones=bones))
        rot = rig._axis_rotation(np.tile([1., 0., 0.], (n, 1)), np.full(n, 1.75))
        shoulder, elbow, wrist = np.array([0., -0.45, -0.16]), np.array([0., -0.25, 0.]), np.zeros(3)
        for name, a, b in (("upperarm_l", shoulder, elbow), ("lowerarm_l", elbow, wrist),
                           ("hand_l", wrist, wrist+[0., 0.10, 0.])):
            rest[name] = np.eye(3), a, np.linalg.norm(b-a)
            sol[name] = rot.copy(), np.tile(a,(n,1)), np.tile(b,(n,1))
        names.append("hand_l")
        vertices.append([0., 0.055, 0.015])
        ids = np.arange(len(names))
        mesh = np.array(vertices), names, ids, ids, np.ones(len(ids))
        js, ball = np.zeros((n, len(J), 3)), np.tile([0., 0.13, 0.04], (n,1))
        cuts = np.zeros(n, bool)
        rig._pose_hands(arm, sol, rest, js, J, ball, [dict(type="shot", frame=t)], 30, cuts, radius, mesh, ~cuts)
        along = sol["hand_l"][0][:, :, 1]
        self.assertGreaterEqual((along @ [0,1,0]).min(), np.cos(np.radians(55))-1e-8)
        rig._pose_hands(arm, sol, rest, js, J, ball, [dict(type="block", frame=t, attrs={"hand":"l"})],
                        30, cuts, radius, mesh, cuts)
        rotation, origin, _ = sol["hand_l"]
        tips = origin[t] + mesh[0][:-1] @ rotation[t].T
        self.assertAlmostEqual(np.linalg.norm(tips - ball[t], axis=1).min(), radius, places=5)
        self.assertGreater(np.linalg.norm(origin[t]-ball[t]), radius + 0.06)

    def test_arena_chair_and_staff_clearance_and_neighbor_selection(self):
        arena, rng = self.arena, np.random.default_rng(6)
        chairs, staff = {}, []
        def seated(col, pos, yaw, mat, protos, rng, fill, tag, crowd=None):
            chairs[tag] = pos
            return len(pos)
        def standing(col, protos, pos, yaw, rng, **kw):
            self.assertEqual(kw["kind"], "coach")
            staff.extend(pos)
            return len(pos)
        court = get_court("nba")
        with patch.object(arena, "_chairs_people", seated), patch.object(arena, "spawn", standing), \
                patch.object(arena, "add_box") as add_box, patch.object(arena, "quad"), \
                patch.object(arena, "material"):
            arena.courtside(None, {}, court, {}, rng, np.zeros((1, 3)), [], arena.CrowdController())
        table = next(call.args for call in add_box.call_args_list if call.args[0] == "scorers_table")
        self.assertGreaterEqual(chairs["table"][0, 1] - table[2][1] + 1e-8, 0.88)
        fascia = next(call.args for call in add_box.call_args_list if call.args[0] == "scorers_fascia")
        self.assertGreater(table[2][2] - table[1][2]/2, 0.70)
        self.assertGreater(chairs["table"][0,1] - (fascia[2][1] + fascia[1][1]/2), 1.1)
        for _, y, _ in staff:
            self.assertGreater(chairs["bench1"][0,1]-y, 0.75)
            self.assertGreater(y-(court.half_width+0.7), 0.65)
        stand = arena.Stand("far", 14, 7.5, 15, 4.2, 0.95, 3, 0.85, 0.4, front_apron=0.58)
        pos, _, rows, _ = stand.spots()
        self.assertGreater(pos[rows==0,1].min()-(7.5+4.2), 1.05)
        class Spectator(dict):
            pass
        meshes = [{"crowd_pose":pose, "sole_z":0., "id":i, "desk_clear":i != 1} for i,pose in enumerate(
            ("sit", "sit", "sit", "stand", "stand", "stand_clap"))]
        pools = dict(sit=meshes[:3], stand=meshes[3:])
        for kind, tag in (("sit", "sp"), ("sit", "sp_table"), ("coach", "sp_staff")):
            col = Mock()
            with patch.object(arena.bpy.data.objects, "new", side_effect=lambda *args: Spectator()) as new:
                arena.spawn(col, pools, np.zeros((44,3)), np.zeros(44), rng, kind=kind, tag=tag, stand_frac=0)
                chosen = [c.args[1] for c in new.call_args_list]
                self.assertEqual(len(chosen), 44)
                for call in col.objects.link.call_args_list:
                    self.assertTrue(0.94 <= call.args[0].scale[0] <= 1.05)
                self.assertTrue(all(x is not y for x,y in zip(chosen, chosen[1:])))
                if tag == "sp_table":
                    self.assertTrue(all(x["desk_clear"] for x in chosen))
                if kind == "coach":
                    self.assertTrue(all(x["crowd_pose"] == "stand" for x in chosen))

    def test_bl_dsl_and_render_context_contracts(self):
        from unittest.mock import MagicMock
        from sim2rim.render.context import RenderContext
        with patch.dict(sys.modules, {"bpy": MagicMock()}):
            from sim2rim.render import bl_dsl
        # keys_with_cuts compresses runs and inserts constant-step jumps at cuts.
        vals = np.array([1.0, 1.0, 1.0, 5.0, 5.0, 5.0])
        frames, values, interp = bl_dsl.keys_with_cuts(vals, cuts=[3])
        self.assertIn(3.5, frames)
        self.assertEqual(values[frames == 3.5][0], 5.0)
        # temp_scene_overrides restores both attributes and hide_render even on exception.
        obj = SimpleNamespace(x=1, hide_render=False)
        with self.assertRaises(RuntimeError):
            with bl_dsl.temp_scene_overrides([(obj, {"x": 9})], hide=[obj]):
                self.assertEqual(obj.x, 9)
                self.assertTrue(obj.hide_render)
                raise RuntimeError("boom")
        self.assertEqual(obj.x, 1)
        self.assertFalse(obj.hide_render)
        # is_occluder_excluded unifies glass, net, far bg, and decals.
        class MeshOb(dict):
            type = "MESH"
            def __init__(self, name, **flags):
                super().__init__(**flags)
                self.name = name
        self.assertTrue(bl_dsl.is_occluder_excluded(MeshOb("backboard_L"), {"backboard_L"}))
        self.assertTrue(bl_dsl.is_occluder_excluded(MeshOb("net_R")))
        self.assertTrue(bl_dsl.is_occluder_excluded(MeshOb("x", sim2rim_decal=True)))
        self.assertFalse(bl_dsl.is_occluder_excluded(MeshOb("p0_body")))
        # RenderContext loads without bpy or sys.argv side effects.
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            (p / "scene.json").write_text(json.dumps(dict(court="nba", hoop={}, env={"type": "gym"}, n_frames=3)))
            np.savez(p / "gt.npz", cam_shot=np.array([0, 0, 1]), cut=np.array([0, 0, 0]), cam_pos=np.zeros((3, 3)))
            ctx = RenderContext.from_dir(tmp, stage="labels")
            self.assertEqual(ctx.n_frames, 3)
            self.assertEqual(ctx.camera_cuts, [2])
            self.assertEqual(ctx.cuts, [2])
            ctx.close()


if __name__ == "__main__":
    unittest.main()
