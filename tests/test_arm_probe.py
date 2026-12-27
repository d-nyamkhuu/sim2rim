import unittest

import numpy as np

from sim2rim import simulate
from tools.realism import arm_probe


class ArmProbeTests(unittest.TestCase):
    def test_actions_and_palms(self):
        game = simulate(duration=1.2, fps=30, seed=0, required_event="shot_start:layup")
        arrays, flips = arm_probe.samples(game)
        arms = np.concatenate([v for k, v in arrays.items() if k.startswith("arm_")])
        self.assertEqual(arms.shape, (36 * 13 * 2, 3))
        palms = np.concatenate([v for k, v in arrays.items() if k.startswith("palm_")])
        self.assertEqual(palms.shape[1], 4)
        self.assertTrue(np.isfinite(palms).all())
        self.assertTrue(np.all(np.abs(palms[:, :2]) <= [90, 180]))
        self.assertTrue(np.isin(palms[:, 3], [0, 1]).all())
        self.assertTrue(all(t > 0 and not game["frames"][t]["cut"] for _, t, *_ in flips))
