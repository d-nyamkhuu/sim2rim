import csv
import json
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
            output = export(self.master, root, FORMATS)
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
