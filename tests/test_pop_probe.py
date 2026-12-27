import unittest

import numpy as np

from sim2rim.core.skeleton import J
from tools.realism.pop_probe import measure


class PopProbeTests(unittest.TestCase):
    def test_cut_and_translation(self):
        frames = [
            dict(joints=np.full((1, len(J), 3), float(i)), cut=i == 2, airborne=[i > 0], loco=["run"], vel=np.array([[3, 4]]))
            for i in range(4)
        ]
        frames[1]["joints"][0, J["l_knee"], 2] += 0.5
        self.assertEqual(measure(frames, 30), ([("run", True, "knee", 5.0)], 2))
        self.assertEqual(measure(frames, 24), ([], 2))
        frames[1]["joints"][0, J["head_top"], 2] += 1
        self.assertEqual(measure(frames, 30)[0][0][2], "head_top")
