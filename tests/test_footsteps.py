import unittest

import numpy as np

from sim2rim.core.skeleton import J
from tools.realism import footsteps


class FootstepTests(unittest.TestCase):
    def test_steps_in_initial_basis(self):
        pose = np.zeros((4, len(J), 3))
        pose[:, J["l_hip"], 0] = -1
        pose[:, J["l_heel"], 1] = pose[:, J["l_toe"], 1] = 0.4
        pose[-1, J["pelvis"], 1] = 0.5
        pose[2:, [J["r_heel"], J["r_toe"]], 2] = 0.1
        end, runs = footsteps.steps(pose, 30)
        np.testing.assert_allclose(end, [0.5, 0])
        self.assertEqual(len(runs), 2)
        self.assertEqual(runs[0][:3], (0, 1 / 30, "R"))
        np.testing.assert_allclose(runs[1][3], [0.4, 0])
