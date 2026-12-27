import csv
import json
import shutil
import subprocess
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from sim2rim.engine.export import FORMATS, export
from sim2rim.engine.play import plan
from sim2rim.engine.routes import request
from sim2rim.engine.world import annotate


class ExportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.master = annotate(plan(request()), fps=2, width=320, height=180, masks=True)[
            "broadcast"
        ]

    def test_load_formats(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            output = export(self.master, root, [f for f in FORMATS if f != "crops"])
            self.assertTrue(all(path.is_file() for path in output))
            coco = json.loads((root / "coco.json").read_text())
            self.assertEqual(len(coco["images"]), len(self.master["frames"]))
            annotation = coco["annotations"][0]
            self.assertEqual(len(annotation["keypoints"]), 51)
            self.assertEqual(annotation["area"], sum(annotation["segmentation"]["counts"][1::2]))
            self.assertEqual(coco["categories"][0]["keypoints"][1], "left_eye")
            pose = (root / "pose" / "labels" / "000001.txt").read_text().splitlines()[0].split()
            self.assertEqual(len(pose), 56)
            self.assertIn("kpt_shape: [17, 3]", (root / "pose" / "data.yaml").read_text())
            people = json.loads((root / "person_keypoints.json").read_text())["annotations"]
            self.assertTrue(all("num_keypoints" in row for row in people))
            box = (root / "labels" / "000001.txt").read_text().splitlines()[0].split()
            self.assertEqual(len(box), 5)
            self.assertEqual(pose[:5], box)
            self.assertAlmostEqual(float(box[3]) * 320, annotation["bbox"][2])
            mot = (root / "gt" / "gt.txt").read_text().splitlines()[0].split(",")
            self.assertEqual(len(mot), 9)
            self.assertEqual(int(mot[2]) - 1, annotation["bbox"][0])
            with (root / "tracknet.csv").open() as data:
                rows = list(csv.DictReader(data))
                self.assertEqual(len(rows), len(coco["images"]))
                for index, row in enumerate(rows):
                    u, v, vis = self.master["frames"][index]["ball"]["keypoints"][0]
                    expected = [index, 1, int(u), int(v)] if vis == 2 else [index, 0, 0, 0]
                    self.assertEqual(list(map(int, row.values())), expected)
            self.assertIn("catch", (root / "play_by_play.txt").read_text())
            self.assertEqual(json.loads((root / "events.json").read_text()), self.master["events"])
            self.assertIn("east_rim", json.loads((root / "court.json").read_text())["xyz"])
            self.assertIn("ball", json.loads((root / "masks.json").read_text())[0])
            actions = json.loads((root / "actions.json").read_text())
            self.assertTrue(all(a["start"] < a["stop"] for a in actions))
            self.assertTrue(any(a["action"] == "possession" for a in actions))

    def test_conflicts_do_not_leave_partial_files(self):
        with TemporaryDirectory() as tmp:
            existing = Path(tmp) / "events.json"
            existing.write_text("preserve")
            with self.assertRaises(FileExistsError):
                export(self.master, tmp, ("coco", "events"))
            self.assertEqual(existing.read_text(), "preserve")
            self.assertFalse((Path(tmp) / "coco.json").exists())

    def test_invalid_options(self):
        with TemporaryDirectory() as tmp:
            for options in ([], ["unknown"], ["mot", "mot"], ["crops"]):
                with self.assertRaises(ValueError):
                    export(self.master, tmp, options)

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "FFmpeg required")
    def test_video_crops(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            video = root / "clip.mkv"
            count = len(self.master["frames"])
            subprocess.run(
                [
                    "ffmpeg",
                    "-nostdin",
                    "-v",
                    "error",
                    "-f",
                    "lavfi",
                    "-i",
                    "testsrc=s=320x180:r=2",
                    "-frames:v",
                    str(count),
                    "-c:v",
                    "ffv1",
                    str(video),
                ],
                check=True,
            )
            paths = export(self.master, root, ("crops", "coco", "pose", "tracknet"), video=video)
            image = root / "images" / "000001.png"
            crop = root / "crops" / "actor_000" / "000001.png"
            self.assertIn(crop, paths)
            self.assertEqual(
                image.read_bytes(), (root / "pose" / "images" / image.name).read_bytes()
            )
            self.assertEqual(image.read_bytes(), (root / "tracknet" / "0.png").read_bytes())

            def decode(path):
                return subprocess.check_output(
                    [
                        "ffmpeg",
                        "-nostdin",
                        "-v",
                        "error",
                        "-i",
                        str(path),
                        "-pix_fmt",
                        "rgb24",
                        "-f",
                        "rawvideo",
                        "-",
                    ]
                )

            import numpy as np

            rgb = np.frombuffer(decode(image), np.uint8).reshape(180, 320, 3)
            x, y, w, h = self.master["frames"][0]["players"][0]["bbox"]
            self.assertEqual(decode(crop), rgb[y : y + h, x : x + w].tobytes())
            short = root / "short.mkv"
            subprocess.run(
                [
                    "ffmpeg",
                    "-nostdin",
                    "-v",
                    "error",
                    "-i",
                    str(video),
                    "-frames:v",
                    str(count - 1),
                    "-c:v",
                    "copy",
                    str(short),
                ],
                check=True,
            )
            with self.assertRaisesRegex(ValueError, "frame count"):
                export(self.master, root / "short", ("crops",), video=short)
            self.assertEqual(list((root / "short").iterdir()), [])
            wrong_rate = annotate(plan(request()), fps=3, width=320, height=180)["broadcast"]
            with self.assertRaisesRegex(ValueError, "frame rate"):
                export(wrong_rate, root, ("crops",), video=video)
