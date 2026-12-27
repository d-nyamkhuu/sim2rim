import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from sim2rim.engine.timeline import HZ, J, JOINTS, Replay, rng


def fixture():
    ticks = np.arange(HZ, dtype=float)
    return Replay(
        np.broadcast_to(ticks[:, None, None, None], (HZ, 2, 29, 3)).copy(),
        np.repeat(ticks[:, None], 3, axis=1),
        np.where(ticks < 7, -1, 1),
        np.zeros((HZ, 2, 2), dtype=bool),
        np.zeros((HZ, 2, 2), dtype=bool),
        [{"tick": 7, "type": "catch", "actor": 1},
         {"tick": 7, "type": "gather", "actor": 1},
         {"tick": 119, "type": "whistle", "actor": -1}],
        [{"id": i, "team": 0, "role": "guard", "height": 1.94} for i in range(2)],
        {"seed": 8, "scenario": "catch", "cuts": [10]},
    )


class TimelineTests(unittest.TestCase):
    def test_common_frames_and_events(self):
        replay = fixture()
        self.assertEqual(len(J), len(JOINTS))
        self.assertEqual(len(J), 29)
        for fps in (24, 30, 60, 120):
            sample = replay.sample(fps)
            for name in ("joints", "ball", "owner", "feet", "hands"):
                np.testing.assert_array_equal(sample[name], getattr(replay, name)[::HZ // fps])
            np.testing.assert_array_equal(sample["time"][::fps // 6], np.arange(6) / 6)
            self.assertEqual([event["tick"] for event in sample["events"]], [7, 7, 119])
            self.assertEqual(sample["events"][2]["frame"], fps - 1)
        self.assertEqual(replay.sample(30)["events"][0]["frame"], 2)
        self.assertNotIn("frame", replay.events[0])

    def test_fractional_rate_and_cuts(self):
        replay = fixture()
        sample = replay.sample(29.97)
        self.assertEqual(len(sample["time"]), 30)
        self.assertAlmostEqual(sample["time"][1], 1 / 29.97)
        self.assertAlmostEqual(sample["joints"][1, 0, 0, 0], HZ / 29.97)
        self.assertEqual(sample["events"][0]["frame"], 2)
        sample = replay.sample(240)
        np.testing.assert_array_equal(sample["ball"][[13, 19, 20, 239], 0], [6.5, 9, 10, 119])
        np.testing.assert_array_equal(sample["owner"][[13, 14]], [-1, 1])
        for fps in (0, -2, float("nan"), True):
            with self.assertRaises(ValueError):
                replay.sample(fps)

    def test_roundtrip_cli_and_archive(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "runs" / "sample.npz"
            replay = fixture()
            replay.save(path)
            clone = Replay.load(path)
            for name in ("joints", "ball", "feet", "hands", "owner", "events", "actors", "meta"):
                np.testing.assert_equal(getattr(clone, name), getattr(replay, name))
            original = path.read_bytes()
            clone.save(path)
            self.assertEqual(path.read_bytes(), original)
            summary = json.loads(subprocess.check_output(
                [sys.executable, "-m", "sim2rim", "inspect", str(path)]
            ))
            self.assertEqual(summary["ticks"], HZ)
            self.assertEqual(summary["actors"], replay.actors)
            with np.load(path, allow_pickle=False) as archive:
                contents = dict(archive)
            header = json.loads(contents["metadata"].item())
            header["format"] = "rim.replay/999"
            contents["metadata"] = json.dumps(header)
            np.savez(path, **contents)
            with self.assertRaisesRegex(ValueError, "Unsupported"):
                Replay.load(path)

    def test_source_frame_is_distinct_from_output_frame(self):
        from sim2rim.engine.diagnostics import common_frames

        replay = fixture()
        replay.events[0]["frame"] = 87
        replay.events[1]["source_frame"] = 91
        replay.events[2].update(frame=230, source_frame=230)
        with TemporaryDirectory() as tmp:
            archive = Path(tmp)/"legacy.npz"
            replay.save(archive)
            loaded = Replay.load(archive)
            self.assertEqual(loaded.events, replay.events)
            sampled = loaded.sample(30)["events"]
            self.assertEqual([e["frame"] for e in sampled], [2, 2, 29])
            self.assertEqual([e["source_frame"] for e in sampled], [87, 91, 230])
            self.assertTrue(common_frames(loaded))
            self.assertEqual(loaded.events, replay.events)
        replay.events[0]["source_frame"] = 23
        with self.assertRaisesRegex(ValueError, "source_frame"):
            replay.validate()
        with self.assertRaisesRegex(ValueError, "source_frame"):
            replay.sample(30)

    def test_invalid_recordings(self):
        for change in (
            lambda r: r.actors[1].update(id=0),
            lambda r: r.actors[1].update(height=-1),
            lambda r: r.events[0].update(actor=2),
            lambda r: r.events[0].update(tick=10),
            lambda r: r.events[-1].update(tick=120),
            lambda r: r.meta.update(cuts=[4, 4]),
            lambda r: r.owner.fill(-2),
            lambda r: r.ball.fill(np.nan),
            lambda r: setattr(r, "feet", r.feet[:, 0]),
        ):
            replay = fixture()
            change(replay)
            with self.assertRaises(ValueError):
                replay.validate()

    def test_random_streams(self):
        first = rng(417, "steps").random(10)
        other = rng(417, "kit").random(10)
        self.assertFalse(np.array_equal(first, other))
        np.testing.assert_array_equal(rng(417, "steps").random(10), first)


if __name__ == "__main__":
    unittest.main()
