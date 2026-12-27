"""Inclusive clip windows preserve tick alignment and publish only complete records."""

import json
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch

import numpy as np

from sim2rim.clip import Clip


class SliceTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        src = self.root / "source"
        (src / "assets").mkdir(parents=True)
        (src / "assets/floor.png").write_bytes(b"source")
        self.src = Clip(src)
        self.dst = self.root / "dest"
        self.scene = {
            "n_frames": 36,
            "fps": 6,
            "camera": "broadcast_main",
            "clock": {"ticks": 720, "tick_hz": 120},
            "score": [[i, 0] for i in range(36)],
            "clip_config": {"required_event": "catch"},
            "selection": {"required_event": "catch", "tick": 42, "frame": 3},
            "replay_metadata": {
                "cuts": [2, 60, 600],
                "decisions": [{"tick": 20}, {"tick": 43}, {"tick": 515}],
                "clocks": [
                    {"tick": 0, "shot": 24, "game": 720, "paused": False},
                    {"tick": 100, "shot": 22, "game": 719, "paused": True},
                ],
                "stage_keys": {"simulation": "source-key"},
                "required_events": ["catch"],
            },
            "events": [
                {"frame": 2, "tick": 26, "t": 26 / 120, "type": "pass"},
                {
                    "frame": 3,
                    "tick": 42,
                    "t": 42 / 120,
                    "type": "catch",
                    "attrs": {"pass_tick": 26, "contact_tick": 41.25},
                },
                {"frame": 25, "tick": 500, "t": 500 / 120, "type": "bounce"},
            ],
            "env": {"display_frames": list(range(36))},
            "floor": {"texture": str(src / "assets/floor.png")},
        }
        self.src.scene_path.write_text(json.dumps(self.scene))
        gathers = [0] * 3 + [-1, 4, 4] + [-1] * 30
        np.savez(
            self.src.gt_path,
            timestamps=np.arange(36) / 6,
            joints=np.arange(36),
            track_ids=np.arange(36),
            cut=np.isin(np.arange(36), [1, 3, 30]),
            held_footwork=np.column_stack((gathers, [1] * 36, [2] * 36)),
        )

    def test_rebase_clocks_footwork_events_and_selection(self):
        self.scene["replay_metadata"]["required_events"] = ["catch", "pass"]
        self.src.scene_path.write_text(json.dumps(self.scene))
        clip = self.src.slice(2, 24, self.dst)
        s, gt = clip.scene, clip.load_gt()
        self.assertEqual((s["n_frames"], s["clock"]["ticks"]), (23, 460))
        (event,) = s["events"]
        self.assertEqual((event["frame"], event["tick"], event["t"]), (1, 2, 2 / 120))
        self.assertEqual(event["attrs"], {"contact_tick": 1.25})
        self.assertEqual(s["selection"], {"required_event": "catch", "tick": 2, "frame": 1})
        self.assertEqual(s["env"]["display_frames"], list(range(2, 25)))
        meta = s["replay_metadata"]
        self.assertEqual(meta["origin"]["first_tick"], 40)
        self.assertEqual(meta["origin"]["stage_keys"], {"simulation": "source-key"})
        self.assertEqual(meta["cuts"], [20])
        self.assertEqual(meta["decisions"], [{"tick": 3}])
        self.assertEqual(meta["score"], [24, 0])
        self.assertAlmostEqual(meta["clocks"][0]["shot"], 24 - 40 / 120)
        self.assertEqual(meta["clocks"][1]["tick"], 60)
        np.testing.assert_array_equal(gt["held_footwork"][:4, 0], [0, -1, 2, 2])
        np.testing.assert_array_equal(gt["timestamps"], np.arange(23) / 6)
        np.testing.assert_array_equal(gt["track_ids"], np.arange(36))
        floor = Path(s["floor"]["texture"])
        self.assertEqual(floor, self.dst / "assets/floor.png")
        floor.write_bytes(b"changed")
        self.assertEqual((self.src.path / "assets/floor.png").read_bytes(), b"source")
        second = clip.slice(2, 6, self.root / "again").scene
        self.assertNotIn("selection", second)
        self.assertIsNone(second["clip_config"]["required_event"])
        self.assertEqual(second["replay_metadata"]["origin"]["first_tick"], 80)
        self.assertEqual(second["replay_metadata"]["origin"]["required_events"], ["catch", "pass"])
        self.assertEqual(second["replay_metadata"]["origin"]["first_frame"], 4)

    def test_crossover_receive_tick_respects_window_and_nested_slice(self):
        event = {"type": "crossover", "frame": 4, "tick": 77, "t": 77 / 120, "attrs": {"receive": 124}}
        self.scene["events"] = [event]
        self.src.scene_path.write_text(json.dumps(self.scene))
        clip = self.src.slice(2, 10, self.dst)
        (row,) = clip.scene["events"]
        self.assertEqual((row["tick"], row["attrs"]["receive"]), (37, 84))
        (short,) = clip.slice(1, 3, self.root / "again").scene["events"]
        self.assertEqual(short["tick"], 17)
        self.assertNotIn("receive", short["attrs"])

    def test_native_tail_is_retained_but_unobserved_and_cannot_be_selected(self):
        self.scene["events"].append(
            {
                "frame": 25,
                "tick": 490,
                "t": 490 / 120,
                "type": "made",
                "team": 0,
                "attrs": {"points": 3},
                "observed": True,
            }
        )
        self.scene["selection"].update(tick=490, frame=25, required_event="made")
        self.scene["replay_metadata"]["required_events"] = ["made", "catch"]
        self.src.scene_path.write_text(json.dumps(self.scene))
        cut = self.src.slice(2, 24, self.dst)
        tail = cut.scene["events"][-1]
        self.assertEqual((tail["frame"], tail["tick"], tail["observed"]), (22, 450, False))
        self.assertEqual(cut.scene["replay_metadata"]["score"], [27, 0])
        self.assertNotIn("selection", cut.scene)
        self.assertIsNone(cut.scene["clip_config"]["required_event"])
        again = cut.slice(1, 22, self.root / "again")
        origin = again.scene["replay_metadata"]["origin"]
        self.assertEqual(origin["selection"]["tick"], 490)
        self.assertEqual(origin["required_events"], ["made", "catch"])
        self.assertEqual(again.scene["events"][-1]["tick"], 430)

    @unittest.skipUnless(
        all(find_spec(lib) for lib in ("PIL", "cv2", "scipy")), "requires production extra"
    )
    def test_legacy_tail_clamped_to_last_frame_is_unseen_in_archive_and_slice(self):
        from sim2rim import ClipConfig
        from sim2rim.export.formats import export_all
        from sim2rim.pipeline import prepare_clip

        source = Clip(self.root / "legacy")
        cfg = ClipConfig(start="halfcourt", duration=.25, fps=24, render=False, mpfb=False)
        prepare_clip(cfg, str(source.path), progress=lambda _: None)
        # v1 recorded no observed flag and clamped tick 29 to frame 5 (tick 25).
        scene = source.scene
        event = dict(type="catch", team=0, player=2, other=0, attrs={}, tick=29, t=29 / 120, frame=5)
        scene["events"] = [event]
        scene["selection"] = dict(required_event="catch", tick=29, frame=5)
        scene["clip_config"]["required_event"] = "catch"
        source.scene_path.write_text(json.dumps(scene))
        for clip in (source, source.slice(2, 5, self.dst)):
            meta, frames = export_all(clip.path, formats=("events",), rendered=False, id_pass=False)
            self.assertNotIn("selection", meta)
            self.assertFalse(frames[-1]["events"][0]["observed"])
            path = clip.path / "labels/events/Labels-v2.json"
            self.assertEqual(json.loads(path.read_text())["annotations"][0]["visibility"], "not shown")
        self.assertEqual(source.scene, scene)
        cut = Clip(self.dst).scene
        self.assertEqual(cut["events"][0]["tick"], 19)
        self.assertFalse(cut["events"][0]["observed"])
        self.assertNotIn("selection", cut)
        self.assertIsNone(cut["clip_config"]["required_event"])
        self.assertEqual(cut["replay_metadata"]["origin"]["selection"], scene["selection"])

    def test_fractional_tick_origin_survives_repeated_slices(self):
        self.scene.update(fps=29.97, events=[{"frame": 11, "tick": 42, "t": 42 / 120, "type": "catch"}])
        self.scene.pop("selection")
        self.src.scene_path.write_text(json.dumps(self.scene))
        clip = self.src.slice(1, 30, self.dst).slice(1, 20, self.root / "nested")
        s = clip.scene
        (e,) = s["events"]
        self.assertEqual((e["frame"], e["tick"]), (9, 33))
        self.assertAlmostEqual(e["t"], 42 / 120 - 2 / 29.97)
        self.assertAlmostEqual(e["t"], s["clock"]["tick_offset_s"] + e["tick"] / 120)

    def test_reject_overlapping_destinations_and_retain_existing_files_on_error(self):
        alias = self.root / "alias"
        alias.symlink_to(self.src.path, target_is_directory=True)
        for dest in (self.root, self.src.path, alias, self.src.path / "out"):
            with self.assertRaises(ValueError):
                self.src.slice(1, 3, dest)
        existing = self.src.slice(1, 3, self.dst)
        before = existing.gt_path.read_bytes()
        with self.assertRaises(ValueError):
            self.src.slice(1, 99, self.dst)
        with (
            patch("sim2rim.clip.shutil.copytree", side_effect=OSError("full")),
            self.assertRaises(OSError),
        ):
            self.src.slice(3, 8, self.dst)
        self.assertEqual(before, existing.gt_path.read_bytes())
        self.assertEqual(self.src.scene, self.scene)

    def test_retained_rgb_and_id_names_and_scorebug_ocr(self):
        for folder, fmt in (("frames", "rgb_{:04d}.jpg"), ("frames_id", "id_{:04d}.png")):
            path = self.src.path / folder
            path.mkdir()
            for i in range(2, 5):
                (path / fmt.format(i)).write_bytes(str(i).encode())
        marker = {
            "scorebug_fields": {"1": ["A"], "2": ["B"], "3": ["C"]},
            "scorebug_rects": {"3": [1, 2, 3, 4]},
        }
        (self.src.path / "frames/.post.json").write_text(json.dumps(marker))
        clip = self.src.slice(2, 3, self.dst)
        self.assertEqual((clip.path / "frames/rgb_0001.jpg").read_bytes(), b"3")
        self.assertEqual((clip.path / "frames_id/id_0002.png").read_bytes(), b"4")
        post = json.loads((clip.path / "frames/.post.json").read_text())
        self.assertEqual(post["scorebug_fields"], {"0": ["B"], "1": ["C"]})
        self.assertEqual(post["scorebug_rects"], {"1": [1, 2, 3, 4]})
        changed = self.src.slice(2, 3, self.root / "camera", camera_hook=lambda *_: None)
        self.assertFalse((changed.path / "frames").exists())

    @unittest.skipUnless(find_spec("PIL"), "requires production extra")
    def test_missing_frame_cannot_shorten_or_overwrite_overlay(self):
        labels = self.src.path / "labels"
        labels.mkdir()
        (labels / "clip.json").write_text(json.dumps({"n_frames": 2, "events": []}))
        (labels / "master.jsonl").write_text(
            '{"frame":0,"image":"assets/floor.png"}\n{"frame":1,"image":"missing.jpg"}'
        )
        self.src.overlay_path.write_bytes(b"preserve")
        with self.assertRaises(FileNotFoundError):
            self.src.render_overlay()
        self.assertEqual(self.src.overlay_path.read_bytes(), b"preserve")

    @unittest.skipUnless(
        all(find_spec(lib) for lib in ("PIL", "cv2", "scipy")), "requires production extra"
    )
    def test_sliced_and_nested_interactions_agree_with_full_export(self):
        from sim2rim import ClipConfig
        from sim2rim.export.formats import export_all
        from sim2rim.pipeline import prepare_clip

        def edges(clip):
            _, frames = export_all(clip.path, formats=(), rendered=False, id_pass=False)
            return [f["interactions"] for f in frames]

        for start, first, kind in [("zone_offense", 12, "passing"), ("pnr", 24, "screening")]:
            with self.subTest(start=start):
                cfg = ClipConfig(start=start, duration=2, seed=1, fps=30, render=False, mpfb=False)
                source = Clip(self.root / start)
                prepare_clip(cfg, str(source.path), progress=lambda _: None)
                original = edges(source)
                self.assertIn(kind, {e["kind"] for e in original[first]})
                cut = source.slice(first, first + 13, self.root / (start + "-cut"))
                self.assertEqual(edges(cut), original[first:first + 14])
                nested = cut.slice(1, 10, self.root / (start + "-nested"))
                self.assertEqual(edges(nested), original[first + 1:first + 11])
                opening = source.slice(first - 1, first + 2, self.root / (start + "-opening"))
                self.assertEqual(edges(opening), original[first - 1:first + 3])

    @unittest.skipUnless(
        all(find_spec(lib) for lib in ("PIL", "cv2", "scipy")), "requires production extra"
    )
    def test_selected_production_view_republishes_matching_world_and_annotations(self):
        from sim2rim import ClipConfig
        from sim2rim.export.formats import export_all
        from sim2rim.pipeline import prepare_clip

        cfg = ClipConfig(
            start="stepback_three",
            duration=6,
            seed=1,
            fps=6,
            court="nba",
            environment="outdoor",
            required_event="shot",
            render=False,
            mpfb=False,
            cameras=["broadcast_main", "baseline_low"],
        )
        directory = self.root / "multi"
        prepare_clip(cfg, str(directory), progress=lambda _: None)
        src = Clip(directory).views[1]
        cut = src.slice(2, 24, self.dst)
        world = cut.load_world()
        self.assertEqual(list(world.meta["cameras"]), ["baseline_low"])
        self.assertEqual(world.meta["events"], cut.scene["events"])
        self.assertEqual(world.meta["clock"]["ticks"], 460)
        np.testing.assert_array_equal(world.arrays["joints"], src.load_gt()["joints"][2:25])
        meta, frames = export_all(cut.path, formats=("events",), rendered=False, id_pass=False)
        self.assertEqual(len(frames), 23)
        self.assertEqual(meta["selection"]["tick"], src.scene["selection"]["tick"] - 40)
        ann = json.loads((cut.path / "labels/events/Labels-v2.json").read_text())["annotations"]
        shot = next(row for row in ann if row["label"] == "shot")
        self.assertEqual(int(shot["position"]), round(1000 * meta["selection"]["tick"] / 120))
        self.assertEqual(shot["frame"], meta["selection"]["frame"])

    @unittest.skipUnless(
        all(find_spec(lib) for lib in ("PIL", "cv2", "scipy")), "requires production extra"
    )
    def test_geometry_only_relabel_can_run_without_rgb(self):
        cut = self.src.slice(2, 24, self.dst)
        with (
            patch("sim2rim.pipeline.run_blender") as blender,
            patch("sim2rim.export.formats.export_all") as export,
            patch("sim2rim.export.viz.overlay_video") as overlay,
        ):
            cut.relabel(formats=["events"])
            blender.assert_called_once()
            export.assert_called_once()
            overlay.assert_not_called()
            with self.assertRaises(FileNotFoundError):
                cut.relabel(overlay=True)
            blender.assert_called_once()

    @unittest.skipUnless(find_spec("PIL"), "requires production extra")
    def test_overlay_caption_fits_full_hd(self):
        from PIL import Image

        from sim2rim.export.viz import draw_frame

        image = Image.new("RGB", (1920, 1080))
        record = {
            "frame": 0,
            "time": 0,
            "court_kp_roboflow33": {"xy": [], "vis": []},
            "objects": [],
            "ball": {"in_frame": False},
            "hoops": [],
            "camera": {"kind": "baseline_low", "f_mm": 50},
            "game": {"possession_team": 0, "ball_holder": 0, "ball_state": "held", "score": [0, 0]},
        }
        draw_frame(image, record, ["possession_change"])
        ys = np.where(np.asarray(image)[900:, :, 0] > 100)[0] + 900
        self.assertGreater(len(ys), 0)
        self.assertLess(ys.max(), 1079)

    @unittest.skipUnless(
        all(find_spec(lib) for lib in ("PIL", "cv2", "scipy")), "requires production extra"
    )
    def test_unseen_tail_keeps_event_without_visible_claims(self):
        from sim2rim.export.formats import write_events
        from sim2rim.export.master import _interactions
        from sim2rim.export.narration import write_play_by_play

        events = [
            {
                "type": "pass",
                "team": 0,
                "player": 0,
                "other": 1,
                "attrs": {},
                "frame": 0,
                "t": 0.12,
                "observed": False,
            }
        ]
        people = [
            {"pid": i, "team": 0, "role": "guard", "number": i, "kind": "player"} for i in range(2)
        ]
        clip = {"events": events, "fps": 6, "clip_id": "tail", "people": people}
        frames = [
            {
                "frame": 0,
                "time": 0,
                "events": events,
                "objects": [
                    {"track_id": i, "in_view": True, "action": "idle", "action_raw": "idle"}
                    for i in range(2)
                ],
                "game": {"ball_holder": 0, "ball_state": "held", "dead_ball": False},
            }
        ]
        write_events(self.root, clip, frames)
        write_play_by_play(self.root, clip, frames)
        _interactions(frames, None, None)
        self.assertFalse(frames[0]["interactions"])
        (ann,) = json.loads((self.root / "labels/events/Labels-v2.json").read_text())["annotations"]
        self.assertEqual((ann["observed"], ann["visibility"]), (False, "not shown"))
        commentary = json.loads((self.root / "labels/play_by_play.json").read_text())
        self.assertEqual([item["event"] for item in commentary["narration"]], ["ball_state"])
