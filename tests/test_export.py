import csv
import json
import subprocess
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from rim.export import export, FORMATS
from rim.play import plan
from rim.routes import request
from rim.world import annotate


class ExportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.master = annotate(plan(request()), fps=2, width=320, height=180,
                              masks=True)["broadcast"]

    def test_load_formats(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            output = export(self.master, root, [f for f in FORMATS if f != "crops"])
            self.assertTrue(all(path.is_file() for path in output))
            coco = json.loads((root/"coco.json").read_text())
            self.assertEqual(len(coco["images"]), len(self.master["frames"]))
            annotation = coco["annotations"][0]
            self.assertEqual(len(annotation["keypoints"]), 51)
            self.assertEqual(annotation["area"], sum(annotation["segmentation"]["counts"][1::2]))
            self.assertEqual(coco["categories"][0]["keypoints"][1], "left_eye")
            pose = (root/"pose"/"000001.txt").read_text().splitlines()[0].split()
            self.assertEqual(len(pose), 56)
            box = (root/"labels"/"000001.txt").read_text().splitlines()[0].split()
            self.assertEqual(len(box), 5)
            self.assertEqual(pose[:5], box)
            self.assertAlmostEqual(float(box[3])*320, annotation["bbox"][2])
            mot = (root/"gt"/"gt.txt").read_text().splitlines()[0].split(",")
            self.assertEqual(len(mot), 9)
            self.assertEqual(int(mot[2])-1, annotation["bbox"][0])
            with (root/"tracknet.csv").open() as data:
                self.assertEqual(len(list(csv.DictReader(data))), len(coco["images"]))
            self.assertIn("catch", (root/"play_by_play.txt").read_text())
            self.assertEqual(json.loads((root/"events.json").read_text()), self.master["events"])
            self.assertIn("east_rim", json.loads((root/"court.json").read_text())["xyz"])
            self.assertIn("ball", json.loads((root/"masks.json").read_text())[0])
            actions = json.loads((root/"actions.json").read_text())
            self.assertTrue(all(a["start"] < a["stop"] for a in actions))
            self.assertTrue(any(a["action"] == "possession" for a in actions))

    def test_invalid_options(self):
        with TemporaryDirectory() as tmp:
            for options in ([], ["unknown"], ["mot", "mot"], ["crops"]):
                with self.assertRaises(ValueError):
                    export(self.master, tmp, options)

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "FFmpeg required")
    def test_video_crops(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            video = root/"clip.mkv"
            count = len(self.master["frames"])
            subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-f", "lavfi", "-i",
                            "testsrc=s=320x180:r=2", "-frames:v", str(count),
                            "-c:v", "ffv1", str(video)], check=True)
            paths = export(self.master, root, ("crops", "coco"), video=video)
            image = root/"images"/"000001.png"
            crop = root/"crops"/"actor_000"/"000001.png"
            self.assertIn(crop, paths)

            def decode(path):
                return subprocess.check_output(["ffmpeg", "-nostdin", "-v", "error",
                    "-i", str(path), "-pix_fmt", "rgb24", "-f", "rawvideo", "-"])

            import numpy as np
            rgb = np.frombuffer(decode(image), np.uint8).reshape(180, 320, 3)
            x, y, w, h = self.master["frames"][0]["players"][0]["bbox"]
            self.assertEqual(decode(crop), rgb[y:y+h, x:x+w].tobytes())
            wrong_rate = annotate(plan(request()), fps=3, width=320, height=180)["broadcast"]
            with self.assertRaisesRegex(ValueError, "frame rate"):
                export(wrong_rate, root, ("crops",), video=video)
