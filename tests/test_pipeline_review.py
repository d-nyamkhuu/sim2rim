"""Simulation, publication and dataset regressions from the project review."""
import json
import os
import sys
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier
from unittest.mock import patch

import numpy as np
from PIL import Image

from sim2rim.core.court import get_court
from sim2rim.export.dataset import generate_dataset, merge_clips
from sim2rim.sim.game import Game
from sim2rim.export import export_all
from sim2rim.clip import staged_clip
from sim2rim.pipeline import ClipConfig, generate_clip
from sim2rim.sim.plays import alley_oop, assign_marks, strip
from sim2rim.export import post
from sim2rim.sim.runner import simulate


def live_game(seed):
    game = Game(get_court("nba"), np.random.default_rng(seed))
    game.place_halfcourt(0)
    assign_marks(game)
    passer, receiver = game.team(0)[0], game.team(0)[-1]
    game.give_ball(passer)
    return game, passer, receiver


class PlayRegressionTests(unittest.TestCase):
    def test_failed_inbound_restarts_for_opponent(self):
        orig_sched = Game.schedule_catch
        calls = [0]

        def skip_first(game, *args, **kwargs):
            calls[0] += 1
            if calls[0] == 1:
                return
            return orig_sched(game, *args, **kwargs)

        with patch.object(Game, "schedule_catch", skip_first):
            events = simulate(start="inbound", seed=3, fps=30, duration=8)["events"]
        inbound = next(e for e in events if e["type"] == "inbound")
        out = next(e for e in events if e["type"] == "out_of_bounds")
        restart = next(e for e in events if e["type"] == "inbound" and e["frame"] > out["frame"])
        self.assertEqual(restart["team"], 1 - inbound["team"])
        self.assertTrue(any(e["frame"] >= restart["frame"] and e["type"] == "pass" for e in events))

    def test_missed_inbound_stays_live_when_recovered_in_bounds(self):
        orig_sched = Game.schedule_catch
        orig_plan = Game.plan_pass_velocity
        calls, pcalls = [0], [0]

        def skip_first(game, *args, **kwargs):
            calls[0] += 1
            if calls[0] == 1:
                return
            return orig_sched(game, *args, **kwargs)

        def short_first(game, src, dst, kind, T=None):
            pcalls[0] += 1
            if pcalls[0] == 1:
                return np.array([-np.sign(src[0]) * 3.0, -np.sign(src[1] if abs(src[1]) > 0.1 else 1.0) * 4.5, 1.5]), 0.8
            return orig_plan(game, src, dst, kind, T)

        with patch.object(Game, "schedule_catch", skip_first), patch.object(Game, "plan_pass_velocity", short_first):
            events = simulate(start="inbound", seed=2, fps=30, duration=6)["events"]
        recovery = next(e for e in events if e["type"] == "recovery")
        self.assertTrue(any(e["type"] == "possession_start" and e["frame"] >= recovery["frame"]
                            and e["team"] == recovery["team"] for e in events))

    def test_live_strip_is_recovered_before_steal(self):
        game, handler, _ = live_game(2)
        game.script = strip(game, handler)
        for _ in range(500):
            game.step()
            if game.script is None:
                break
        events = [e for e in game.events if e.type in ("deflection", "recovery", "steal", "turnover")]
        self.assertEqual([e.type for e in events], ["deflection", "recovery", "steal", "turnover"])
        self.assertLess(events[0].t, events[1].t)
        self.assertIs(game.holder(), game.people[events[1].player])
        self.assertNotEqual(handler.team, game.holder().team)

    def test_lob_requires_contact_and_can_finish(self):
        for seed, expected in ((0, True), (1, False)):
            with self.subTest(seed=seed):
                game, passer, receiver = live_game(seed)
                game.script = alley_oop(game, passer, receiver)
                contacts = []
                orig_plan = game.plan_pass_velocity

                def overthrow_lob(src, dst, kind, T=None):
                    if not expected:
                        dst = dst + np.array([game.side(passer.team) * 3.2, 2.2, 0.35])
                    return orig_plan(src, dst, kind, T)

                ctx_plan = patch.object(game, "plan_pass_velocity", side_effect=overthrow_lob)
                ctx_catch = patch.object(game, "_catch_contact", return_value=None) if not expected else patch.dict({}, {})
                with ctx_plan, ctx_catch:
                    for _ in range(600):
                        incoming = game.ball.flight_kind == "pass" and receiver.act.name == "dunk"
                        game.step()
                        if incoming and game.holder() is receiver:
                            contacts.append(np.linalg.norm(game._hand_pads(receiver.joints) - game.ball.st.pos, axis=1).min())
                        if game.script is None:
                            break
                events = [e.type for e in game.events]
                self.assertEqual("catch" in events, expected)
                self.assertEqual("shot" in events, expected)
                if expected:
                    self.assertLessEqual(min(contacts), game.c.ball_radius + 0.01801)
                    self.assertIn("made", events)
                else:
                    self.assertIn("out_of_bounds", events)

    def test_strip_requires_touch_and_defensive_recovery(self):
        # Control only who recovers so both outcomes exercise the same reaching action.
        for touch, team in ((False, 1), (True, 0), (True, 1)):
            with self.subTest(touch=touch, team=team):
                game, handler, _ = live_game(2)
                recovering = game.team(team)[1]

                def recover(**kwargs):
                    self.assertFalse(any(e.type == "steal" for e in game.events))
                    yield
                    game.give_ball(recovering)
                    return recovering

                with patch.object(game, "_catch_contact", return_value=np.zeros(3) if touch else None), \
                        patch.object(game, "chase_loose_ball", side_effect=recover) as chase:
                    game.script = strip(game, handler)
                    for _ in range(400):
                        game.step()
                        if game.script is None:
                            break
                self.assertIsNone(game.script)
                self.assertEqual(chase.called, touch)
                events = [e.type for e in game.events]
                self.assertEqual("deflection" in events, touch)
                self.assertEqual("turnover" in events, touch and team == 1)
                self.assertEqual("steal" in events, touch and team == 1)
                self.assertIs(game.holder(), recovering if touch else handler)


class OutputRegressionTests(unittest.TestCase):
    def test_parallel_camera_effects_match_frame_seeds_and_scoreboard(self):
        with tempfile.TemporaryDirectory() as tmp:
            clip = Path(tmp)
            frames = clip / "frames"
            frames.mkdir()
            size = (193, 109)
            states = [dict(scores=[7, n], period="Q2", clock=f"9:{n:02d}") for n in (4, 4, 3, 2)]
            cfg = dict(seed=0, camera="broadcast_main", display=states + states[-1:], people=[])
            (clip / "scene.json").write_text(json.dumps(cfg))
            params = post.look_params(0, cfg["camera"])
            self.assertTrue(params["scorebug"])
            quality = 82 if params["softness"] < 0.8 else 90
            w, h = size
            yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
            vignette = 1 - params["vignette"] * (((xx-w/2)/(w/2))**2 + ((yy-h/2)/(w/2))**2)
            np.testing.assert_array_equal(post._vignette(size, params["vignette"])[..., 0], vignette)
            expected = []
            for i, state in enumerate(states, 1):
                frame = frames / f"rgb_{i:04d}.jpg"
                rgb = np.random.default_rng(i).integers(0, 256, (h, w, 3), dtype=np.uint8)
                Image.fromarray(rgb).save(frame)
                graphic, _ = post.scorebug(size, dict(params, bug_scores=state["scores"], period_text="Q2",
                                                      bug_clock=state["clock"]), cfg)
                target = clip / frame.name
                with Image.open(frame) as img:
                    post.apply_look(img, params, np.random.default_rng([0, 77, i]), graphic).save(
                        target, quality=quality, subsampling=1)
                expected.append(target.read_bytes())
            original = [f.read_bytes() for f in sorted(frames.glob("*.jpg"))]
            invalid = frames / "rgb_0005.jpg"
            invalid.write_bytes(b"broken")
            with self.assertRaises(OSError):
                post.postprocess_frames(tmp)
            invalid.unlink()
            self.assertEqual([f.read_bytes() for f in sorted(frames.glob("*.jpg"))], original)
            self.assertFalse((frames / ".post.json").exists())
            self.assertTrue(post.postprocess_frames(tmp))
            self.assertEqual([f.read_bytes() for f in sorted(frames.glob("*.jpg"))], expected)
            self.assertFalse(post.postprocess_frames(tmp))

    def test_rerun_replaces_only_generated_outputs_and_exports_home_team(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "clip"
            (out / "labels/masks").mkdir(parents=True)
            # A stale mask would be decoded by the COCO exporter and fail immediately.
            (out / "labels/masks/inst_0001.png").write_bytes(b"previous mask")
            for name in ("frames", "frames_id", "labels/crops", "labels/mot/clip/img1"):
                (out / name).mkdir(parents=True)
                (out / name / "old.jpg").touch()
            (out / "video.mp4").touch()
            (out / "notes.txt").write_text("keep")

            def scene(cfg, game, rng, folder, env):
                texture = Path(folder) / "assets" / "ball.png"
                texture.parent.mkdir()
                texture.touch()
                return dict(env=dict(type="outdoor"), teams=[dict(team=1, home=True), dict(team=0, home=False)],
                            ball=dict(texture=str(texture)), court_style={}, hoop={})

            cfg = ClipConfig(seed=2, start="inbound", fps=30, duration=2/30, render=False,
                             environment="outdoor", formats=["coco", "mot", "events"])
            with patch("sim2rim.pipeline.randomize_scene", side_effect=scene):
                generate_clip(cfg, out, progress=lambda _: None)
            self.assertEqual((out / "notes.txt").read_text(), "keep")
            for name in ("video.mp4", "frames", "frames_id", "labels/crops", "labels/masks/inst_0001.png"):
                self.assertFalse((out / name).exists(), name)
            self.assertEqual(sorted(p.name for p in (out / "labels/mot/clip/img1").iterdir()),
                             ["000001.jpg", "000002.jpg"])
            clip = json.loads((out / "labels/clip.json").read_text())
            src = json.loads((out / "scene.json").read_text())
            self.assertEqual(clip["clip_id"], "clip")
            self.assertEqual(clip["home_team"], 1)
            from sim2rim.core.paths import resolve_path
            self.assertEqual(clip["scene"]["ball"]["texture"], "assets/ball.png")
            self.assertEqual(resolve_path(clip["scene"]["ball"]["texture"], out), str(out / "assets/ball.png"))
            self.assertEqual(src["ball"]["texture"], clip["scene"]["ball"]["texture"])
            exported = json.loads((out / "labels/events/Labels-v2.json").read_text())["annotations"]
            event = next(e for e in src["events"] if e["type"] == "inbound_setup")
            self.assertEqual(exported[0]["team"], "home" if event["team"] == 1 else "away")
            # Direct simulation-only re-export must likewise ignore old rendered masks.
            (out / "labels/masks").mkdir(parents=True, exist_ok=True)
            (out / "labels/masks/inst_0001.png").write_bytes(b"stale")
            export_all(out, formats=["coco"], rendered=False)
            anns = json.loads((out / "labels/coco/instances_keypoints.json").read_text())["annotations"]
            self.assertFalse(any("segmentation" in a for a in anns))

    def test_failed_render_keeps_previous_generation(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "clip"
            out.mkdir()
            (out / "video.mp4").write_bytes(b"original")

            def fail(cfg, work, stage, **kw):
                (Path(work) / "video.mp4").write_bytes(b"incomplete")
                raise RuntimeError("render interrupted")

            # other tests (local GPU backend) leave SIM2RIM_DEVICE=gpu behind, which takes the split-render path
            with patch.dict(os.environ, {"SIM2RIM_DEVICE": "cpu"}), patch("sim2rim.pipeline.prepare_clip"), \
                    patch("sim2rim.pipeline.run_blender", side_effect=fail):
                with self.assertRaisesRegex(RuntimeError, "interrupted"):
                    generate_clip(ClipConfig(), out)
            self.assertEqual((out / "video.mp4").read_bytes(), b"original")
            self.assertEqual(list(out.parent.iterdir()), [out])

    def test_concurrent_regeneration_publishes_one_consistent_clip(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "clip"
            out.mkdir()
            (out / "note").touch()
            ready = Barrier(2)

            def generate(seed):
                with staged_clip(out) as folder:
                    stage = Path(folder)
                    (stage / "scene.json").write_text(json.dumps({"seed": seed}))
                    (stage / "gt.npz").write_bytes(bytes([seed]))
                    ready.wait(timeout=10)

            with ThreadPoolExecutor(max_workers=2) as pool:
                list(pool.map(generate, [1, 2]))
            seed = json.loads((out / "scene.json").read_text())["seed"]
            self.assertEqual((out / "gt.npz").read_bytes(), bytes([seed]))
            self.assertTrue((out / "note").exists())

    def test_merge_offsets_sparse_ids_and_empty_annotation_sets(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            clips = []
            for i, (images, annotations) in enumerate([([3, 1], [4, 1]), ([1], []), ([1], [1])]):
                clip = root / f"clip_{i}"
                target = clip / "labels/coco"
                target.mkdir(parents=True)
                (clip / "labels/clip.json").write_text("{}")
                data = dict(categories=[], images=[dict(id=n, file_name=f"{n}.jpg") for n in images],
                            annotations=[dict(id=n, image_id=images[0]) for n in annotations])
                (target / "instances_keypoints.json").write_text(json.dumps(data))
                clips.append(clip)
            merge_clips(root, clips)
            data = json.loads((root / "coco/instances_keypoints.json").read_text())
            self.assertEqual([x["id"] for x in data["images"]], [3, 1, 4, 5])
            self.assertEqual([(a["id"], a["image_id"]) for a in data["annotations"]], [(4, 3), (1, 3), (5, 5)])
            merge_clips(root, clips[:1], video_only=True)
            self.assertFalse((root / "coco/instances_keypoints.json").exists())
            self.assertEqual(json.loads((root / "index.json").read_text()), dict(video_only=True, clips=["clip_0"]))

    def test_dataset_jobs_share_seeds_and_preserve_configuration(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = ClipConfig(seed=99, duration=0.5, required_event="pass")
            with patch("sim2rim.pipeline.generate_clip") as run:
                paths = generate_dataset(tmp, 3, seed0=4, base=base, merge=False)
            self.assertEqual([c.args[0].seed for c in run.call_args_list], [4, 5, 6])
            self.assertEqual([c.args[1] for c in run.call_args_list], paths)
            self.assertTrue(all(c.args[0].required_event == "pass" for c in run.call_args_list))
            self.assertEqual(base.seed, 99)

    def test_mpfb_bake_cleans_scratch_on_failure(self):
        from types import SimpleNamespace
        from sim2rim.assets import humans

        with tempfile.TemporaryDirectory() as tmp:
            bake_dir = Path(tmp) / "_bake"
            with patch.object(humans, "BAKE_DIR", str(bake_dir)), \
                    patch("subprocess.run", return_value=SimpleNamespace(returncode=1, stdout="", stderr="boom")):
                with self.assertRaises(RuntimeError):
                    humans.mpfb_bake({"gender": 1.0}, ["blender"], "fail_body")
            self.assertEqual(list(bake_dir.iterdir()), [])

    def test_core_and_clip_api_contracts(self):
        import sim2rim as hs
        from sim2rim.core import SeedStreams, orthonormal_frame, resolve_path, rot_to_quat, to_portable_path

        # SeedStreams determinism & independence
        s1, s2 = SeedStreams(42), SeedStreams(42)
        self.assertEqual(s1["floor"].random(), s2["floor"].random())
        self.assertNotEqual(s1["floor"].random(), s1["logos"].random())
        # Portable path round-trip
        with tempfile.TemporaryDirectory() as tmp:
            tok = to_portable_path(f"{tmp}/assets/floor.png", tmp)
            self.assertEqual(tok, "assets/floor.png")
            self.assertEqual(resolve_path(tok, tmp), str(Path(tmp) / "assets/floor.png"))
            # Clip.slice trims gt.npz and scene.json cleanly
            src = Path(tmp) / "src"
            (src / "assets").mkdir(parents=True)
            (src / "assets" / "floor.png").write_bytes(b"png")
            np.savez(src / "gt.npz", pos=np.arange(10 * 2).reshape(10, 2), static=np.array([1, 2, 3]))
            (src / "scene.json").write_text(json.dumps(dict(
                n_frames=10, fps=10.0, duration=1.0,
                action_labels=[f"a{i}" for i in range(10)],
                score=[[0, 0]] * 10,
                hoop=dict(display_frames=list(range(10))),
                events=[dict(frame=1, t=0.1, type="pass"), dict(frame=5, t=0.5, type="shot")],
                floor=dict(texture=str(src / "assets" / "floor.png")),
            )))
            trimmed = hs.Clip(src).slice(3, 7, Path(tmp) / "cut")
            sc = trimmed.scene
            self.assertEqual(sc["n_frames"], 5)
            self.assertEqual(sc["action_labels"], ["a3", "a4", "a5", "a6", "a7"])
            self.assertEqual(sc["hoop"]["display_frames"], [3, 4, 5, 6, 7])
            self.assertEqual(len(sc["events"]), 1)
            self.assertEqual(sc["events"][0]["frame"], 2)
            self.assertEqual(trimmed.load_gt()["pos"].shape, (5, 2))
            self.assertEqual(trimmed.load_gt()["static"].shape, (3,))
        # rot_to_quat unit norm & orthogonality
        R = orthonormal_frame(np.array([[0, 0, 1], [0, 1, 0]]), np.array([[1, 0, 0], [1, 0, 0]]))
        q = rot_to_quat(R)
        self.assertEqual(q.shape, (2, 4))
        np.testing.assert_allclose(np.linalg.norm(q, axis=-1), 1.0, atol=1e-6)
        # Backend factory
        self.assertIsInstance(hs.get_backend("local"), hs.LocalBackend)


if __name__ == "__main__":
    unittest.main()
