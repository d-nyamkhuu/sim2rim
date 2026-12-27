"""Officials use the public numeric jersey sentinel even in older unnumbered scenes."""

from importlib.util import find_spec
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from sim2rim import simulate


class OfficialLabels(unittest.TestCase):
    def test_public_roster_preserves_jerseys_and_officiating_positions(self):
        teams = [{"numbers": [0, 1, 2, 3, 4]}, {"numbers": [95, 96, 97, 98, 99]}]
        play = simulate(.1, 30, 1, teams=teams)
        roster = play["people"]
        self.assertEqual([a["number"] for a in roster], [0, 95, 1, 96, 2, 97, 3, 98, 4, 99, -1, -1, -1])
        self.assertEqual([a["role"] for a in roster[10:]], ["lead", "trail", "center"])
        self.assertEqual([a.number for a in play["game"].people], [a["number"] for a in roster])

    @unittest.skipUnless(all(find_spec(name) for name in ("PIL", "cv2", "scipy")), "requires production extra")
    def test_new_and_saved_official_labels_are_numeric(self):
        from sim2rim import Clip, ClipConfig, generate_clip
        from sim2rim.export.formats import export_all, export_from_master

        with TemporaryDirectory() as root:
            cfg = ClipConfig(seed=1, duration=.1, fps=30, start="halfcourt", camera="tactical_wide",
                             environment="outdoor", court="nba", render=False, mpfb=False, formats=["coco"])
            clip = Clip(Path(root) / "officials")
            generate_clip(cfg, str(clip.path), progress=lambda _: None)
            scene = clip.scene
            labels = clip.path / "labels"
            master = labels / "master.jsonl"

            def check_coco():
                annotations = json.loads((labels / "coco/instances_keypoints.json").read_text())["annotations"]
                refs = [a["jersey_number"] for a in annotations if a["category_id"] == 2]
                self.assertTrue(refs)
                np.testing.assert_array_equal(np.asarray(refs, dtype=int), [-1] * len(refs))

            def check_master():
                people = json.loads((labels / "clip.json").read_text())["people"]
                expected = [p["number"] for p in scene["people"]]
                self.assertEqual(expected[-3:], [-1] * 3)
                self.assertEqual([p["number"] for p in people], expected)
                for row in map(json.loads, master.read_text().splitlines()):
                    self.assertEqual([a["jersey_number"] for a in row["objects"]], expected)
                check_coco()

            self.assertEqual([p["number"] for p in scene["people_meta"][-3:]], [-1] * 3)
            check_master()
            # Simulate an older scene and its matching world with unnumbered officials.
            world = clip.load_world()
            for source in (scene, world.meta):
                for actor in source["people_meta"][-3:]:
                    actor["number"] = None
            world.save(clip.world_path)
            clip.scene_path.write_text(json.dumps(scene))
            export_all(clip.path, formats=["coco"], rendered=False)
            self.assertEqual(clip.scene, scene)
            check_master()
            rows = list(map(json.loads, master.read_text().splitlines()))
            for row in rows:
                for actor in row["objects"][-3:]:
                    actor["jersey_number"] = None
            master.write_text("".join(json.dumps(row) + "\n" for row in rows))
            export_from_master(clip.path, ["coco"], rendered=False)
            check_coco()
