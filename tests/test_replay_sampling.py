"""Corner cases for replay clocks, interpolation and offline playback."""

import json
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch

import numpy as np

from sim2rim.bridge import simulate
from sim2rim.core.court import get_court
from sim2rim.engine import game
from sim2rim.sim.diagnostics import planted_speed
from sim2rim.sim.replay import Replay, record


def example():
    frames = []
    for i in range(6):
        state = {
            "t": i / 120,
            "yaw": np.deg2rad([179.0 if i == 0 else -179.0]),
            "ball_quat": np.array([1.0 if i == 0 else -1.0, 0, 0, 0]),
            "ball_holder": 0 if i < 2 else -1,
            "action": ["dribble" if i < 2 else "catch"],
            "dribble_phase": (0.99 if i == 0 else 0.01) if i < 2 else None,
            "cut": i == 3,
            "score": (0, 0),
            "held_footwork": (1 if i >= 1 else -1, 0, 1),
            "shot_clock": 2 - i / 120 if i < 2 else 24.0,
            "buzzer_remaining": None,
        }
        for field in ("pos", "vel", "joints", "ball_pos", "ball_vel"):
            state[field] = np.full(3, i, float)
        frames.append(state)
    return Replay(
        frames,
        [{"tick": 5, "t": 5 / 120, "type": "catch"}],
        get_court("nba"),
        [],
        "inbound",
        6 / 120,
        0,
        {},
    )


class ReplaySamplingTests(unittest.TestCase):
    def test_half_tick_uses_short_angles_and_does_not_anticipate_state(self):
        replay = example()
        frames = replay.sample(240)["frames"]
        halfway = frames[1]
        np.testing.assert_allclose(halfway["ball_pos"], 0.5)
        np.testing.assert_allclose(halfway["yaw"], np.pi)
        np.testing.assert_allclose(halfway["ball_quat"], [1, 0, 0, 0])
        self.assertAlmostEqual(halfway["dribble_phase"], 0)
        self.assertAlmostEqual(halfway["shot_clock"], 2 - 1 / 240)
        self.assertEqual(frames[3]["shot_clock"], frames[2]["shot_clock"])
        self.assertEqual(frames[3]["ball_holder"], 0)
        self.assertEqual(frames[4]["ball_holder"], -1)
        self.assertEqual(frames[3]["held_footwork"][0], 2)
        frames[0]["ball_pos"][0] = 999
        frames[0]["action"][0] = "changed"
        self.assertEqual(replay.frames[0]["ball_pos"][0], 0)
        self.assertEqual(replay.frames[0]["action"][0], "dribble")

    def test_cuts_happen_once_and_do_not_interpolate(self):
        replay = example()
        slow = replay.sample(240)["frames"]
        np.testing.assert_array_equal(slow[5]["joints"], slow[4]["joints"])
        self.assertEqual([i for i, f in enumerate(slow) if f["cut"]], [6])
        low = replay.sample(60)
        self.assertEqual([i for i, f in enumerate(low["frames"]) if f["cut"]], [2])
        self.assertEqual(low["frames"][1]["held_footwork"][0], 1)
        self.assertEqual(low["events"][0]["frame"], 2)
        self.assertEqual(low["events"][0]["tick"], 5)

    def test_tail_cut_does_not_anticipate_state_while_tail_event_is_retained(self):
        replay = example()
        for frame in replay.frames:
            frame["cut"] = False
        replay.frames[-1]["cut"] = True
        low = replay.sample(60)
        self.assertFalse(any(frame["cut"] for frame in low["frames"]))
        self.assertTrue(replay.frames[-1]["cut"])
        self.assertEqual(low["frames"][-1]["t"], 4 / 120)
        self.assertEqual(low["events"][0]["tick"], 5)
        self.assertEqual(low["events"][0]["frame"], 2)

    def test_legacy_events_without_visibility_are_checked_on_the_native_grid(self):
        replay = example()
        replay.selection = {"required_event": "catch", "tick": 5}
        low = replay.sample(60)
        self.assertFalse(low["events"][0]["observed"])
        self.assertNotIn("selection", low)
        self.assertTrue(replay.sample(120)["events"][0]["observed"])
        legacy = replay.sample(60, legacy_timing=True)
        self.assertNotIn("observed", legacy["events"][0])
        self.assertEqual(legacy["selection"]["frame"], 2)
        self.assertNotIn("observed", replay.events[0])

    def test_slide_metric_excludes_cuts_and_airborne_frames(self):
        xyz = np.zeros((5, 1, 29, 3))
        xyz[:, 0, :, 0] = np.array([0, 1, 4, 8, 12])[:, None]
        contacts = np.ones((5, 1, 2), bool)
        airborne = np.array([[False], [False], [False], [True], [False]])
        speed = planted_speed(xyz, contacts, airborne, np.array([False, False, True, False, False]), 120)
        np.testing.assert_allclose(speed[:, 0], [np.nan, 120, np.nan, np.nan, np.nan])

    def test_invalid_clock_fails_before_simulation(self):
        for rate in [0, -1, np.nan, np.inf]:
            with self.assertRaises(ValueError):
                simulate(fixed_clock=True, fps=rate)
        with self.assertRaises(ValueError):
            record(duration=0.001)

    def test_partial_last_frame_and_tail_selection_follow_native_grid(self):
        opts = {"duration": 0.25, "seed": 1, "start": "halfcourt"}
        recording = record(**opts)
        recording.events.append({"type": "pass", "tick": 28, "t": 28 / 120, "observed": True})
        recording.selection = {"required_event": "pass", "tick": 28}
        for fps in (25, 29.97, 240):
            with self.subTest(fps=fps):
                native = simulate(**opts, fps=fps)
                video = recording.sample(fps)
                self.assertEqual([f["t"] for f in video["frames"]], [f["t"] for f in native["frames"]])
                np.testing.assert_allclose(
                    [f["ball_pos"] for f in video["frames"]],
                    [f["ball_pos"] for f in native["frames"]], atol=1e-6,
                )
                self.assertTrue(video["events"][-1]["observed"])
                self.assertEqual(video["selection"]["frame"], video["events"][-1]["frame"])
        self.assertEqual(recording.sample(25)["selection"]["frame"], 6)
        legacy = recording.sample(25, legacy_timing=True)
        self.assertEqual([f["t"] for f in legacy["frames"]], [i / 25 for i in range(6)])
        self.assertEqual(legacy["selection"]["frame"], 5)
        self.assertFalse(legacy["events"][-1]["observed"])
        hidden = recording.sample(24)
        self.assertNotIn("selection", hidden)
        self.assertFalse(hidden["events"][-1]["observed"])

    def test_native_game_opens_without_simulating(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "native.npz"
            native = game.simulate(seed=13, duration=0.1)
            native.save(path)
            with patch("sim2rim.bridge.simulate", side_effect=AssertionError):
                play = Replay.load(path)
                sampled = play.sample(30)
            self.assertEqual(play.clock["simulation_seed"], 13)
            video = play.sample(25)
            self.assertEqual([f["t"] for f in video["frames"]], list(native.sample(25)["time"]))
            play.save(path)
            self.assertEqual(len(Replay.load(path).sample(25)["frames"]), 3)
            np.testing.assert_array_equal(
                np.stack([f["joints"] for f in sampled["frames"]]), native.joints[::4]
            )
            np.testing.assert_array_equal(
                np.stack([f["ball_pos"] for f in sampled["frames"]]), native.ball[::4]
            )

    @unittest.skipUnless(
        all(find_spec(lib) for lib in ("cv2", "PIL", "scipy")), "requires the production extra"
    )
    def test_cli_round_trip_with_saved_baseline_and_cache(self):
        from sim2rim.cli import main

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            args = [
                "--out",
                folder,
                "--start",
                "inbound",
                "--duration",
                "0.15",
                "--cache-dir",
                str(root / "cache"),
                "--seed",
                "83",
                "--solve-contacts",
            ]
            main(["replay", *args])
            current, baseline = root / "replay.npz", root / "baseline.npz"
            self.assertIn("contacts", Replay.load(current).metadata)
            self.assertNotIn("contacts", Replay.load(baseline).metadata)
            self.assertEqual(Replay.load(baseline).clock["initial_seed"], 83)
            with patch("sim2rim.bridge.simulate", side_effect=AssertionError):
                main(
                    [
                        "replay",
                        "--out",
                        str(root / "pair"),
                        "--load",
                        str(current),
                        "--compare",
                        str(baseline),
                    ]
                )
            self.assertEqual(
                (root / "pair/index.html").read_text(encoding="utf-8"),
                (root / "index.html").read_text(encoding="utf-8"),
            )
            with patch("sys.stderr"), self.assertRaises(SystemExit):
                main(["replay", *args, "--compare", str(current)])
            main(["replay", *args, "--out", str(root / "explicit"), "--compare", str(current)])
            self.assertIn("contacts", Replay.load(root / "explicit/baseline.npz").metadata)
            cached = next((root / "cache" / "simulation").glob("*.npz"))
            self.assertEqual(Replay.load(cached).clock, Replay.load(baseline).clock)
            with patch("sys.stderr"), self.assertRaises(SystemExit):
                main(["replay", "--out", folder, "--load", str(current), "--seed=83"])
            saved = baseline.read_bytes()
            plain = ["replay", *args[:-1], "--seed", "84"]
            main(["replay", "--out", folder, "--load", str(baseline)])
            self.assertEqual(baseline.read_bytes(), saved)
            with patch.object(Replay, "save", side_effect=OSError), patch("sys.stderr"), self.assertRaises(SystemExit):
                main(plain)
            self.assertEqual(baseline.read_bytes(), saved)
            # Even a late failure while publishing a staged file must roll back the pair.
            original = current.read_bytes()
            replace = Path.replace

            def fail_publish(path, dest):
                if path.name == "index.html" and dest == root / "index.html":
                    raise OSError("publish failed")
                return replace(path, dest)

            with patch.object(Path, "replace", fail_publish), patch("sys.stderr"), self.assertRaises(SystemExit):
                main(plain)
            self.assertEqual(current.read_bytes(), original)
            self.assertEqual(baseline.read_bytes(), saved)
            main(plain)
            self.assertFalse(baseline.exists())
            self.assertEqual(Replay.load(current).clock["initial_seed"], 84)
            baseline.write_bytes(saved)
            main([*plain, "--compare", str(baseline)])
            self.assertEqual(baseline.read_bytes(), saved)
            main(plain)
            self.assertEqual(baseline.read_bytes(), saved)
            main(["replay", *args])
            baseline.write_bytes(b"replaced by user")
            main(plain)
            self.assertEqual(baseline.read_bytes(), b"replaced by user")

    @unittest.skipUnless(
        all(find_spec(lib) for lib in ("cv2", "PIL", "scipy")), "requires the production extra"
    )
    def test_cli_records_without_capture_and_reopens_without_simulation(self):
        from sim2rim.cli import main

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            main(["replay", "--out", folder, "--start", "inbound", "--duration", "0.1"])
            html = (root / "index.html").read_text(encoding="utf-8")
            self.assertNotIn("__REPLAY_JSON__", html)
            payload = json.loads(
                html.split('id="replay-data" type="application/json">', 1)[1].split("</script>", 1)[0]
            )
            self.assertEqual(len(payload["frames"]), 12)
            self.assertEqual(payload["fps"], 120)
            with patch("sim2rim.bridge.simulate", side_effect=AssertionError):
                main(["replay", "--out", str(root / "again"), "--load", str(root / "replay.npz")])
            self.assertEqual((root / "again/index.html").read_text(encoding="utf-8"), html)
