"""Small synthetic footage and saved cameras, no source recordings required."""

import csv
import json
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from tools.review_nba_frames import J, main
from tools.review_offball_frames import OffBall


@unittest.skipUnless(shutil.which("ffprobe") and shutil.which("ffmpeg"), "requires FFmpeg")
class FootageTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.study = self.root / "study.json"
        self.dest = self.root / "review"
        self.args = [str(self.study), "--out", str(self.dest)]
        subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-f",
                "lavfi",
                "-i",
                "testsrc2=size=96x54:rate=30",
                "-frames:v",
                "6",
                "-threads",
                "1",
                str(self.root / "source video.mp4"),
            ],
            check=True,
        )
        frames = self.root / "run/frames"
        frames.mkdir(parents=True)
        for i in range(5):
            Image.new("RGB", (96, 54), "teal").save(frames / f"rgb_{i + 1:04d}.jpg")
        meta = {"n_frames": 5, "fps": 30, "people_meta": [{"height": 2}] * 3, "events": [{"type": "shot", "frame": 2, "player": 0}]}
        (self.root / "run/scene.json").write_text(json.dumps(meta))
        pos = np.zeros((5, 3, 2))
        pos[:, 1, 0] = -3
        vel = np.zeros_like(pos)
        vel[:, 1, 0] = 2
        jt = np.zeros((5, 3, 29, 3))
        jt[:, :, J["l_shoulder"], 2] = jt[:, :, J["r_shoulder"], 2] = 1
        jt[1:, 1, J["l_heel"], 0] = jt[1:, 1, J["l_toe"], 0] = 0.02
        airborne = np.zeros((5, 3), bool)
        airborne[2, 1] = True
        np.savez(
            self.root / "run/gt.npz",
            pos=pos,
            vel=vel,
            joints=jt,
            airborne=airborne,
            cut=[0, 0, 0, 0, 1],
            cam_R=[[[1, 0, 0], [0, 0, -1], [0, 1, 0]]] * 5,
            cam_t=[[0, 0, 10]] * 5,
            cam_K=[[[100, 0, 48], [0, 100, 27], [0, 0, 1]]] * 5,
        )
        self.play = {
            "key": "test",
            "title": "Clip </script>",
            "source": "source video.mp4",
            "release": 3,
            "previous": {"path": "run", "frame": 1, "player": 0},
            "updated": {"path": "run"},
        }

    def build(self, layout=None):
        self.study.write_text(json.dumps({"plays": [self.play]}))
        main(argv=self.args, **({"layout": layout} if layout else {}))
        with (self.dest / "test/frames.csv").open() as f:
            return list(csv.DictReader(f))

    def video(self, name):
        result = subprocess.check_output(
            ["ffprobe", "-v", "error", "-show_entries", "stream=duration,codec_type", "-of", "json", str(self.dest / name)]
        )
        streams = json.loads(result)["streams"]
        self.assertEqual([s["codec_type"] for s in streams], ["video"])
        return float(streams[0]["duration"])

    def test_shot(self):
        (self.root / "tilt.csv").write_text("source_frame,broadcast_deg\n3,12\n")
        self.play.update(knots=[[2, 40, 27], [4, 43, 26]], angles="tilt.csv", cues=[[2, "Lift"]])
        rows = self.build()
        self.assertEqual([r["previous_frame"] for r in rows], ["", "0", "1", "2", "3"])
        self.assertEqual([r["updated_frame"] for r in rows], list("01234"))
        self.assertEqual(rows[2]["source_frame"], "3")
        self.assertEqual(float(rows[2]["relative_to_release_s"]), 0)
        self.assertEqual(float(rows[2]["broadcast_deg"]), 12)
        self.assertEqual(float(rows[2]["updated_deg"]), 0)
        self.assertEqual(rows[2]["reference_cue"], "Lift")
        page = (self.dest / "index.html").read_text()
        self.assertNotIn("Clip </script>", page)
        self.assertIn("source%20video.mp4", page)
        self.assertAlmostEqual(self.video("comparison.mp4"), 5 / 30, delta=0.01)

    def test_offball(self):
        actor = {"guide": [50, 25], "joints": [[0, 0, 0]] * 15 + [[10, 12, 0.8], [9, 11, 0.79]]}
        rows = [{"frame": n, "t": n / 30, "actors": [actor, {**actor, "hidden": True}]} for n in range(1, 6)]
        (self.root / "court.json").write_text(json.dumps({"to_first_frame": [[[1, 0, 1], [0, 1, 2], [0, 0, 1]]] * 5}))
        self.play.update(previous={"path": "run"}, tracks="tracks.json", court="court.json", defender=1, off_ball=2)
        (self.root / "tracks.json").write_text(json.dumps(rows))
        data = self.build(OffBall)
        self.assertEqual(float(data[0]["broadcast_defender_l_ankle_x_px"]), 11)
        self.assertEqual(data[0]["broadcast_defender_r_ankle_y_px"], "")
        self.assertEqual(data[0]["broadcast_off_ball_l_ankle_x_px"], "")
        self.assertEqual(float(data[1]["updated_defender_shooter_gap_m"]), 3)
        self.assertEqual(float(data[1]["previous_defender_velocity_toward_shooter_mps"]), 2)
        self.assertEqual([r["updated_defender_l_contact_travel_m"] for r in data], ["", "0.02", "", "", ""])
        self.assertAlmostEqual(self.video(OffBall.filename), 10 / 30, delta=0.01)

    def test_misaligned(self):
        self.play["release"] = 0
        with self.assertRaisesRegex(ValueError, "window"):
            self.build()
        self.play.update(release=3, rate=24)
        with self.assertRaisesRegex(ValueError, "cadence"):
            self.build()
        self.assertFalse(self.dest.exists())
