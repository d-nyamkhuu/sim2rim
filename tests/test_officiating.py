"""Officiating rules, multiview triangulation, and lens distortion tests."""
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




class OfficiatingTests(unittest.TestCase):
    def test_synchronized_camera_exports_and_pairwise_triangulation(self):
        from itertools import combinations
        from sim2rim.camera import undistort_pixels

        cameras = ["broadcast_main", "tactical_wide", "baseline_low"]
        for distorted in (False, True):
            with self.subTest(distorted=distorted), tempfile.TemporaryDirectory() as tmp:
                dest = Path(tmp) / "clip"
                cfg = ClipConfig(cameras=cameras, start="buzzer_beater", seed=15, duration=1.5, fps=24,
                                 environment="arena", lens_distortion=distorted, render=False,
                                 mpfb=False, formats=[])
                with patch("sim2rim.pipeline.simulate", wraps=simulate) as engine:
                    generate_clip(cfg, dest, progress=lambda _: None)
                engine.assert_called_once()
                manifest = json.loads((dest / "multiview.json").read_text())
                self.assertEqual([v["camera"] for v in manifest["views"]], cameras)
                self.assertEqual((manifest["n_frames"], manifest["fps"]), (36, 24))
                observations = []
                baseline = events = identity = timeline = None
                for view in manifest["views"]:
                    folder = dest / view["path"]
                    from sim2rim.core.paths import resolve_scene_paths
                    scene = resolve_scene_paths(json.loads((folder / "scene.json").read_text()), folder)
                    self.assertTrue(Path(scene["floor"]["texture"]).is_file())
                    rows = [json.loads(s) for s in (folder / "master.jsonl").read_text().splitlines()]
                    calibration = json.loads((folder / "cameras.json").read_text())["cameras"]
                    with np.load(folder / "gt.npz") as archive:
                        world = {k: archive[k] for k in ("joints", "ball_pos", "ball_vel", "ball_holder", "timestamps", "track_ids")}
                    ids = [[obj["track_id"] for obj in row["objects"]] + [row["ball"]["track_id"]] for row in rows]
                    if observations:
                        for key in world:
                            np.testing.assert_array_equal(world[key], baseline[key])
                        self.assertEqual(scene["events"], events)
                        self.assertEqual(ids, identity)
                        self.assertEqual([(r["time"], r["events"]) for r in rows], timeline)
                    else:
                        baseline, events, identity = world, scene["events"], ids
                        timeline = [(r["time"], r["events"]) for r in rows]
                    self.assertEqual(len(rows), manifest["n_frames"])
                    camera_frames = []
                    for row, cam in zip(rows, calibration, strict=True):
                        K, R = (np.reshape(cam[k], (3, 3)) for k in ("K", "R"))
                        P = K @ np.column_stack((R, cam["t"]))
                        people = [o for o in row["objects"] if "keypoints_vis" in o]
                        uv = np.vstack([row["ball"]["uv"]] + [np.reshape(o["keypoints_2d"], (-1, 2)) for o in people])
                        vis = np.concatenate([[bool(row["ball"]["visibility"])]] +
                                             [np.array(o["keypoints_vis"]) == 2 for o in people])
                        camera_frames.append((P, undistort_pixels(K, uv, cam["dist_coeffs"]), vis))
                    observations.append(camera_frames)
                for a, b in combinations(observations, 2):
                    ball_count = joint_count = 0
                    for i, ((P, x, vis), (Q, y, other_vis)) in enumerate(zip(a, b)):
                        visible = vis & other_vis
                        ball_count += int(visible[0])
                        joint_count += int(visible[1:].sum())
                        u, v = x[visible].T
                        s, t = y[visible].T
                        equations = np.stack([u[:, None]*P[2]-P[0], v[:, None]*P[2]-P[1],
                                              s[:, None]*Q[2]-Q[0], t[:, None]*Q[2]-Q[1]], axis=1)
                        homogeneous = np.linalg.svd(equations)[2][:, -1]
                        xyz = homogeneous[:, :3] / homogeneous[:, 3:]
                        truth = np.vstack([world["ball_pos"][i], world["joints"][i].reshape(-1, 3)])
                        self.assertLess(np.linalg.norm(xyz-truth[visible], axis=1).max(),
                                        0.002 if distorted else 0.001)
                    self.assertGreater(ball_count, 10)
                    self.assertGreater(joint_count, 100)

    def test_clock_rulings_and_score(self):
        for start in ("buzzer_beater", "shot_clock_violation"):
            with self.subTest(start=start):
                result = simulate(start=start, seed=15, fps=24, duration=3.)
                fs, es = result["frames"], result["events"]
                horn = next(i for i, f in enumerate(fs) if f["buzzer_remaining"] == 0)
                timeline = display_timeline(result["court"], start, fs, es, 24)
                self.assertGreater(fs[horn-1]["buzzer_remaining"], 0.)
                self.assertTrue(all(d["shot_text"] != "0.00" for d in timeline[:horn]))
                self.assertEqual(timeline[horn]["shot_text"], "0.00")
                ruling = matching_event(es, event_selector(start))
                if start == "buzzer_beater":
                    shot = next(e for e in es if e["type"] == "shot")
                    made = next(e for e in es if e["type"] == "made")
                    self.assertGreater(fs[shot["frame"]]["buzzer_remaining"], 0.)
                    self.assertLess(shot["frame"], horn)
                    self.assertLess(horn, made["frame"])
                    self.assertEqual(fs[horn]["ball_state"], Ball.FLIGHT)
                    self.assertEqual(timeline[horn]["clock"], "0.00")
                    self.assertTrue(ruling["attrs"]["released_before_buzzer"])
                    self.assertTrue(0.12 <= ruling["attrs"]["margin_s"] <= 0.28)
                    self.assertEqual(fs[-1]["score"][made["team"]], made["attrs"]["points"])
                else:
                    self.assertEqual(fs[horn]["ball_state"], Ball.HELD)
                    self.assertEqual(fs[horn]["ball_holder"], ruling["player"])
                    self.assertLessEqual(abs(ruling["frame"]-horn), 1)
                    self.assertFalse(ruling["attrs"]["released_before_buzzer"])
                    self.assertTrue({"whistle", "turnover"} <=
                                    {e["type"] for e in es if e["frame"] == ruling["frame"]})
                    self.assertFalse(any(e["type"] in ("made", "shot") for e in es))

    def test_buzzer_strip_mesh_and_emission_keys(self):
        from unittest.mock import MagicMock
        from sim2rim.render.context import RenderContext
        from sim2rim.render.hoop_mesh import led_perimeter
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / "scene.json").write_text(json.dumps(dict(court="nba", hoop={}, n_frames=4,
                                                                buzzer_remaining=[0.08, 0.04, 0., 0.])))
            np.savez(folder / "gt.npz", cam_shot=np.zeros(4), cut=np.zeros(4), cam_pos=np.zeros((4, 3)))
            ctx = RenderContext.from_dir(tmp)
            bindings = ("bpy", "bmesh", "mathutils", "mathutils.bvhtree", "mathutils.kdtree")
            with patch.dict(sys.modules, {name: MagicMock() for name in bindings}):
                from sim2rim.render import blender_main as builder
            socket = Mock()
            curve = socket.id_data.animation_data.action.fcurve_ensure_for_datablock.return_value
            curve.keyframe_points = [Mock(), Mock()]
            keys = []
            socket.keyframe_insert.side_effect = lambda data_path, frame: keys.append((frame, socket.default_value))
            shader = SimpleNamespace(type="BSDF_PRINCIPLED", inputs={"Emission Strength": socket})
            led = SimpleNamespace(node_tree=SimpleNamespace(nodes=[shader]))
            with patch.object(builder, "material", return_value=led) as mats, patch.object(builder, "mesh_object") as mesh, \
                    patch.object(builder, "add_box"), patch.object(builder, "beam"), \
                    patch.object(builder, "animate_net"), patch.object(builder, "_hoop_mount"):
                builder.build_hoops(ctx, Mock())
            ctx.close()
            emission = next(c.kwargs["emission"] for c in mats.call_args_list if c.args[0] == "backboard_buzzer_led")
            self.assertGreater(emission[0], 100*max(emission[1:]))
            self.assertEqual(keys[:-1], [(1, 0.)])
            self.assertTrue(all(k.interpolation == "CONSTANT" for k in curve.keyframe_points))
            self.assertEqual(keys[-1][0], 3)
            self.assertGreater(keys[-1][1], 5.)
            strips = [call for call in mesh.call_args_list if call.args[0].startswith("buzzer_led_")]
            self.assertEqual(len(strips), 2)
            for call in strips:
                self.assertIs(call.args[4], led)
                self.assertEqual(len(call.args[2]), 4)
            for shape in ("rect", "fan"):
                c = get_court("nba", shape)
                yz, quads = led_perimeter(c)
                self.assertEqual(len(yz), len(quads)*2)
                self.assertGreater(np.ptp(yz[:, 0]), 0.90*c.backboard_width)
                self.assertTrue(np.all(yz[:, 1] >= c.backboard_bottom))
                for i, face in enumerate(quads):
                    self.assertEqual(face[1:3], (quads[(i+1) % len(quads)][0], quads[(i+1) % len(quads)][3]))

    def test_eevee_glass_backboard_uses_blended_transparent_shader(self):
        from unittest.mock import MagicMock
        from sim2rim.render.context import RenderContext
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / "scene.json").write_text(json.dumps(dict(
                court="nba", hoop={"backboard": "glass"}, render={"engine": "eevee"},
                n_frames=2, buzzer_remaining=[1.0, 1.0],
            )))
            np.savez(folder / "gt.npz", cam_shot=np.zeros(2), cut=np.zeros(2), cam_pos=np.zeros((2, 3)))
            ctx = RenderContext.from_dir(tmp)
            bindings = ("bpy", "bmesh", "mathutils", "mathutils.bvhtree", "mathutils.kdtree")
            with patch.dict(sys.modules, {name: MagicMock() for name in bindings}):
                from sim2rim.render import blender_main as builder
            socket = Mock()
            curve = socket.id_data.animation_data.action.fcurve_ensure_for_datablock.return_value
            curve.keyframe_points = [Mock()]
            shader = SimpleNamespace(type="BSDF_PRINCIPLED", inputs={"Emission Strength": socket})
            led = SimpleNamespace(node_tree=SimpleNamespace(nodes=[shader]))
            glass_mat = SimpleNamespace(surface_render_method="BLENDED")
            with patch.object(builder, "material", return_value=led) as mats, \
                    patch.object(builder, "eevee_glass_material", return_value=glass_mat) as eglass, \
                    patch.object(builder, "mesh_object"), patch.object(builder, "beam"), \
                    patch.object(builder, "animate_net"), patch.object(builder, "_hoop_mount"), \
                    patch.object(builder, "add_box") as boxes:
                builder.build_hoops(ctx, Mock())
            ctx.close()
            eglass.assert_called_once()
            self.assertFalse(any(c.args and c.args[0] == "glass" for c in mats.call_args_list))
            bb_calls = [c for c in boxes.call_args_list if c.args and str(c.args[0]).startswith("backboard_")]
            self.assertEqual(len(bb_calls), 2)
            for c in bb_calls:
                self.assertIs(c.args[3], glass_mat)

    def test_goaltending_is_a_descending_contact_and_single_award(self):
        r = simulate(required_event="goaltending", seed=15, fps=24, duration=3., max_event_attempts=1)
        es, fs = r["events"], r["frames"]
        call = matching_event(es, event_selector("goaltending"))
        attrs, fi = call["attrs"], call["frame"]
        xyz = np.asarray(attrs["contact_xyz"])
        c = r["court"]
        self.assertLess(attrs["ball_vz"], 0.)
        self.assertGreater(xyz[2], c.rim_height)
        rim = c.rim_center(fs[fi]["attack_side"])
        self.assertLess(np.linalg.norm(xyz[:2]-rim[:2]), 0.48)
        self.assertLessEqual(attrs["hand_ball_distance"], c.ball_radius + 0.019)
        self.assertLess(fs[fi]["ball_vel"][2], 0.)
        self.assertGreater(fs[fi]["ball_pos"][2], c.rim_height)
        approach = fs[fi-1]
        self.assertTrue(approach["airborne"][call["player"]])
        self.assertLess(approach["ball_vel"][2], 0.)
        self.assertGreater(approach["ball_pos"][2], c.rim_height)
        pad = Game._hand_pads(approach["joints"][call["player"]])
        self.assertLess(np.linalg.norm(pad-approach["ball_pos"], axis=1).min(), 0.20)
        self.assertEqual([e["type"] for e in es if e["type"] in ("whistle", "made", "referee_signal")],
                         ["whistle", "made", "referee_signal"])
        made = next(e for e in es if e["type"] == "made")
        self.assertTrue(made["attrs"]["awarded"])
        self.assertEqual((made["player"], made["attrs"]["points"]), (call["other"], 2))
        self.assertEqual(sum(fs[-1]["score"]), 2)

    def test_toe_on_line_uses_planted_shoe_and_scores_two(self):
        r = simulate(start="toe_on_line", seed=15, fps=24, duration=3.8)
        catch, shot, made = (next(e for e in r["events"] if e["type"] == t) for t in ("catch", "shot", "made"))
        pid = shot["player"]
        self.assertEqual((catch["player"], made["player"]), (pid, pid))
        self.assertTrue(-0.14 <= shot["attrs"]["foot_to_3pt_line_m"] <= -0.005)
        self.assertEqual((shot["attrs"]["points"], made["attrs"]["points"]), (2, 2))
        plant = next(f for f in reversed(r["frames"][:shot["frame"]]) if not f["airborne"][pid])
        toes = plant["joints"][pid, [J["l_toe"], J["r_toe"]], :2]
        self.assertTrue(any(-0.14 <= r["court"].three_line_distance(t, plant["attack_side"]) <= -0.005 for t in toes))

    def test_screen_gather_lane_and_halfcourt_whistles(self):
        for start, kind in (("moving_screen", "illegal_screen"), ("double_dribble", "double_dribble"),
                            ("three_seconds", "three_seconds"), ("backcourt_violation", "backcourt")):
            with self.subTest(start=start):
                r = simulate(start=start, seed=15, fps=24, duration=4.)
                es, fs = r["events"], r["frames"]
                call = matching_event(es, event_selector(start))
                fi, actor = call["frame"], call["player"]
                self.assertEqual([e["attrs"]["kind"] for e in es if e["type"] == "whistle"], [kind])
                self.assertEqual([e["attrs"]["kind"] for e in es if e["type"] == "turnover"],
                                 ["offensive_foul" if start == "moving_screen" else kind])
                self.assertTrue(fs[fi]["dead"])
                if start == "moving_screen":
                    screen = next(e for e in es if e["type"] == "screen")
                    self.assertLess(screen["frame"], fi)
                    self.assertGreater(np.linalg.norm(fs[fi]["pos"][actor]-fs[screen["frame"]]["pos"][actor]), 0.15)
                    self.assertLess(np.linalg.norm(fs[fi]["pos"][actor]-fs[fi]["pos"][call["other"]]), 0.83)
                elif start == "double_dribble":
                    gather = next(e["frame"] for e in es if e["type"] == "dribble_end")
                    self.assertTrue(0.4 <= (fi - gather)/24 <= 0.5)
                    self.assertTrue(all(f["action"][actor] == "hold" for f in fs[gather+1:fi]))
                    self.assertEqual([fs[gather-1]["ball_state"], fs[fi]["ball_state"]], [Ball.DRIBBLE]*2)
                elif start == "three_seconds":
                    c = r["court"]
                    for f in fs[fi-72:fi+1]:
                        x, y = f["pos"][actor]
                        self.assertTrue(0 < c.half_length-x*f["attack_side"] < c.ft_line_from_baseline)
                        self.assertLess(abs(y), c.lane_width/2)
                        self.assertGreater(c.half_length-f["ball_pos"][0]*f["attack_side"], c.ft_line_from_baseline)
                else:
                    x = np.array([f["pos"][actor, 0]*f["attack_side"] for f in fs[:fi+1]])
                    self.assertLess(x[0], 0.)
                    self.assertGreater(x.max(), 1.)
                    self.assertLess(x[-1], 0.)
                    self.assertLess(fs[fi]["ball_pos"][0]*fs[fi]["attack_side"], 0.)
                    self.assertTrue(all(f["ball_holder"] == actor for f in fs[:fi+1]))

    def test_charge_fall_floor_slide_recovery_and_joint_limits(self):
        r = simulate(start="tov_charge", seed=15, fps=24, duration=5.4)
        fs = r["frames"]
        call = matching_event(r["events"], event_selector("tov_charge"))
        driver, defender = call["player"], call["other"]
        actions = np.array([f["action"] for f in fs])
        joints = np.stack([f["joints"] for f in fs])
        self.assertGreaterEqual(joints[:, :, J["pelvis"], 2][actions != "charge_fall"].min(), 0.60)
        fall = np.flatnonzero(actions[:, defender] == "charge_fall")
        self.assertLessEqual(abs(fall[0]-call["frame"]), 1)
        self.assertEqual(len(fall), fall[-1]-fall[0]+1)
        pose = joints[fall, defender]
        pelvis = pose[:, J["pelvis"]]
        self.assertTrue(0.14 <= pelvis[:, 2].min() < 0.45)
        self.assertGreater(pelvis[-1, 2], 0.85)
        self.assertGreaterEqual(pose[..., 2].min(), 0.)
        away = pelvis[0, :2]-fs[fall[0]]["pos"][driver]
        displacement = (pelvis[:, :2]-pelvis[0, :2]) @ (away / np.linalg.norm(away))
        self.assertTrue(0.60 <= displacement[-1] <= 0.90)
        self.assertLess(np.abs(np.diff(displacement)).max(), 0.09)
        delta = np.diff(joints[fall[0]-1:fall[-1]+2, defender], axis=0)
        self.assertLess(np.linalg.norm(delta[:, J["head"]], axis=-1).max(), 0.22)
        self.assertLess(np.linalg.norm(delta[:, [J["l_hand"], J["r_hand"]]], axis=-1).max(), 0.38)
        for side in ("l", "r"):
            sh, el, wr, heel, toe = [pose[:, J[side+"_"+j]] for j in ("shoulder", "elbow", "wrist", "heel", "toe")]
            foot = toe - heel
            yaw = np.array([fs[i]["yaw"][defender] for i in fall])
            twist = (np.arctan2(foot[:, 1], foot[:, 0])-yaw+np.pi) % (2*np.pi)-np.pi
            self.assertLessEqual(np.degrees(abs(twist)).max(), 45.)
            a, b = sh-el, wr-el
            cos = (a*b).sum(1)/(np.linalg.norm(a, axis=1)*np.linalg.norm(b, axis=1))
            self.assertLessEqual(np.degrees(np.arccos(cos.min())), 172.)
        self.assertEqual(ACTION_MAP["charge_fall"], "defend")


if __name__ == "__main__":
    unittest.main()
