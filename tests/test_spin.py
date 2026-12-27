import unittest

import numpy as np

from sim2rim.engine.physics import flight
from sim2rim.engine.spin import matrices, rotation_track
from sim2rim.engine.timeline import JOINTS, Replay


class SpinTests(unittest.TestCase):
    def test_backspin_decay_impact_and_catch(self):
        launch = [5., 0., -1.]
        trace = flight([0., 0., 1.6], launch, 89)
        n = len(trace.positions)
        impulse = trace.events[0]
        k = impulse["tick"]
        hands = np.zeros((n, 1, 2), bool)
        hands[0] = hands[-3:] = True
        replay = Replay(
            np.zeros((n, 1, len(JOINTS), 3)), trace.positions, np.full(n, -1),
            np.zeros_like(hands), hands, [
                dict(type="release", velocity=launch, tick=0, actor=0), dict(impulse, actor=0)],
            [dict(id=0, role="shooter", height=1.96, team=0)], dict(seed=1, scenario="test"))
        q, omega = rotation_track(replay)
        self.assertLess(omega[0, 1], 0.)
        self.assertGreater(omega[k-1, 1], omega[0, 1])
        self.assertGreater(omega[k, 1] - omega[k-1, 1], 4.)
        np.testing.assert_allclose(np.linalg.norm(q, axis=1), 1.)
        np.testing.assert_allclose(q[-1], q[-3])
        np.testing.assert_allclose(omega[-1], 0.)
        self.assertLess(matrices(q)[1, 0, 2], 0.)
        delayed = dict(impulse, contact_tick=k, actor=0)
        replay.events[-1] = delayed
        delayed_q = rotation_track(replay)[0]
        np.testing.assert_equal(q[:k], delayed_q[:k])
        self.assertGreater(np.linalg.norm(q[k]-delayed_q[k]), 1e-6)
