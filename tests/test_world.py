import copy
import json
import unittest
from unittest.mock import patch

from sim2rim.engine.play import plan
from sim2rim.engine.routes import request
from sim2rim.native.skin import skin
from sim2rim.native.world import annotate, validate


class WorldTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.replay = plan(request())
        cls.options = {
            "fps": 2,
            "width": 320,
            "height": 180,
            "masks": True,
            "distortion": (-0.2, 0.04, 0.002, -0.001, 0.01),
        }
        cls.master = annotate(cls.replay, "side", **cls.options)["side"]

    def test_common_world(self):
        with patch("sim2rim.native.world.skin", wraps=skin) as evaluate:
            data = annotate(self.replay, ("broadcast", "side"), **self.options)
        self.assertEqual(evaluate.call_count, len(self.master["frames"]) * len(self.replay.actors))
        self.assertEqual(self.master, data["side"])
        self.assertEqual(data["broadcast"]["events"], self.master["events"])
        validate(json.loads(json.dumps(self.master, sort_keys=True, allow_nan=False)))
        for frame, other in zip(self.master["frames"], data["broadcast"]["frames"]):
            self.assertEqual(frame["ball"]["xyz"], other["ball"]["xyz"])
            self.assertGreater(frame["ball"]["bbox"][2], 0)
            for player, peer in zip(frame["players"], other["players"]):
                self.assertEqual(player["xyz"], peer["xyz"])
                self.assertNotEqual(player["xyz"], player["simulation_xyz"])
                self.assertNotEqual(player["keypoints"], peer["keypoints"])
                _x, y, w, h = player["bbox"]
                self.assertGreater(w * h, 0)
                self.assertLess(y + h, self.master["height"])

    def test_reject_corruption(self):
        for change in (
            lambda f: f["players"][0].update(id=1),
            lambda f: f["ball"]["mask"]["counts"].append(1),
            lambda f: f["ball"].update(bbox=[0] * 4),
            lambda f: f["ball"]["keypoints"][0].__setitem__(0, 9.0e9),
            lambda f: f["players"][0]["keypoints"][2].__setitem__(2, -1),
            lambda f: f["camera"].update(distortion=[0.0] * 5),
            lambda f: f["camera"]["R"][0].__setitem__(1, 2.0),
            lambda f: f["court"].clear(),
        ):
            master = copy.deepcopy(self.master)
            change(master["frames"][0])
            with self.assertRaises(ValueError):
                validate(master)
        with self.assertRaises(ValueError):
            annotate(self.replay, ("side", "side"))

    def test_header_validation(self):
        for field, value in (
            ("view", "missing"),
            ("masks", 1),
            ("width", 0),
            ("ticks", 360.5),
            ("fps", True),
        ):
            with self.assertRaises(ValueError):
                validate({**self.master, field: value})
        bad = copy.deepcopy(self.master)
        bad["actors"][0]["role"] = ""
        with self.assertRaises(ValueError):
            validate(bad)
