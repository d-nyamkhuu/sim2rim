"""Rims and backboards carry the same exact masks as people and the ball."""

from importlib.util import find_spec
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np


@unittest.skipUnless(all(find_spec(lib) for lib in ("PIL", "cv2", "pycocotools")), "requires production extra")
class HoopMasks(unittest.TestCase):
    def export(self, folder, hoops, inst):
        from sim2rim.export.formats import write_coco

        hidden = dict(in_frame=False, visible_fraction=0.)
        frame = dict(frame=0, image="frames/rgb_0001.jpg", camera={}, objects=[], ball=hidden, hoops=hoops,
                     court_kp_roboflow33=dict(xy=[0.]*66, vis=[0]*33))
        write_coco(folder, dict(width=inst.shape[1], height=inst.shape[0], clip_id="c",
                                court_kp_roboflow33_names=[]), [frame], inst_cache={1: inst})
        return json.loads(Path(folder, "labels/coco/instances_keypoints.json").read_text())["annotations"]

    def test_each_visible_part_matches_its_id_pixels(self):
        from pycocotools import mask as coco
        from sim2rim.export.master import INST_VALUES

        inst = np.zeros((40, 60), np.uint8)
        inst[5:20, 30:50] = INST_VALUES["backboard_R"]
        inst[15:18, 35:45] = INST_VALUES["rim_R"]
        inst[12:30, 40:43] = 1  # A player reaches across both parts.
        hoops = []
        for part in ("rim", "backboard"):
            ys, xs = np.nonzero(inst == INST_VALUES[f"{part}_R"])
            box = [float(v) for v in (xs.min(), ys.min(), xs.max()+1, ys.max()+1)]
            hoops.append(dict(category=part, side="R", bbox=box, occlusion=0., visible_pixels=len(xs), bbox_visible=box))
        # A glass board is absent from the ID pass and keeps its amodal box.
        hoops.append(dict(category="backboard", side="L", bbox=[2., 2., 12., 9.], occlusion=0.))
        with TemporaryDirectory() as folder:
            rim, board, glass = self.export(folder, hoops, inst)
        for row, category, value in ((rim, 4, "rim_R"), (board, 5, "backboard_R")):
            self.assertEqual(row["category_id"], category)
            seg = coco.frPyObjects(row["segmentation"], *inst.shape)
            self.assertEqual(row["area"], (inst == INST_VALUES[value]).sum())
            np.testing.assert_array_equal(coco.decode(seg).astype(bool), inst == INST_VALUES[value])
        self.assertNotIn("segmentation", glass)
        self.assertEqual(glass["area"], 70.)


if __name__ == "__main__":
    unittest.main()
