from copy import deepcopy
import unittest

import numpy as np

from sim2rim.engine.diagnostics import audit, locked_differences
from sim2rim.engine.physics import ballistic
from sim2rim.engine.timeline import J, JOINTS, Replay


def track():
    n = 12
    ball = ballistic([0, 0, 1.2], [3, 0, 2], np.arange(n))
    return Replay(
        np.zeros((n, 1, len(JOINTS), 3)), ball, np.full(n, -1),
        np.ones((n, 1, 2), bool), np.zeros((n, 1, 2), bool), [],
        [dict(id=0, team=0, role="shooter", height=1.9)],
        dict(scenario="layup", seed=1, xy=np.zeros((n, 1, 2)).tolist(),
             yaw=np.zeros((n, 1)).tolist(), windows=dict(catch=[7, 9])))


class DiagnosticTests(unittest.TestCase):
    def test_with_planted_heel_sliding_toe_and_cuts(self):
        r = track()
        r.joints[2:, 0, J["l_toe"], 0] = .02
        r.joints[3:, 0, J["l_toe"], 0] = 0
        r.joints[4:, 0, J["r_heel"], 2] = .05
        r.joints[5:, 0, J["r_heel"], 1] = 2
        r.joints[7:, 0, J["r_toe"], 0] = 1
        r.meta["cuts"] = [7]
        slide = audit(r)["slide_cm"]
        self.assertAlmostEqual(slide["max"], 4)
        self.assertEqual(slide["n"], 4)

    def test_flight_and_transitions(self):
        r = track()
        self.assertTrue(audit(r)["common_frames"])
        self.assertEqual(audit(r)["flight_delta_mps"]["over_005_mps_ticks"], [])
        r.ball[5, 0] += .1
        r.joints[3, 0, J["l_toe"], 1] += .1
        self.assertEqual(audit(r)["flight_delta_mps"]["over_005_mps_ticks"], [4, 5, 6])
        self.assertAlmostEqual(audit(r)["joint_velocity_jump_mps"]["max"], 24)

    def test_net_impulse_and_free_flight_afterward(self):
        r = track()
        r.ball[5:] = ballistic(r.ball[5], [.45, 0., -1.8], np.arange(len(r)-5))
        self.assertEqual(audit(r)["flight_delta_mps"]["over_005_mps_ticks"], [5])
        r.events = [dict(type="net", actor=0, tick=5, contact_tick=5.)]
        self.assertEqual(audit(r)["flight_delta_mps"]["over_005_mps_ticks"], [])
        r.ball[8, 0] += .1
        self.assertEqual(audit(r)["flight_delta_mps"]["over_005_mps_ticks"], [7, 8, 9])

    def test_ownership_and_uncensored_touch_gap(self):
        r = track()
        r.owner[8:] = 0
        self.assertEqual(audit(r)["ownership_flags"], [8])
        self.assertEqual(audit(r)["missed"], ["catch"])
        r.events = [dict(type="catch", tick=8, actor=0)]
        r.joints[8, 0, J["r_hand"]] = r.ball[8] - [0, 0, .14]
        self.assertEqual(audit(r)["ownership_flags"], [])
        self.assertTrue(audit(r)["in_window"])
        self.assertAlmostEqual(audit(r)["event_gap_cm"]["max"], 2)
        self.assertEqual(audit(r)["supporting_gap_cm"], {"n": 0})
        r.hands[8, 0, 1] = True
        self.assertAlmostEqual(audit(r)["supporting_gap_cm"]["max"], 2)
        r.events[0]["tick"] += 1
        self.assertIn(8, audit(r)["ownership_flags"])
        r.meta["source_start"] = 300
        self.assertEqual(audit(r)["ownership_flags"], [])

    def test_locked_requires_exact_survival(self):
        r = track()
        clone = deepcopy(r)
        clone.joints += .002
        clone.hands[:] = True
        self.assertEqual(locked_differences(r, clone), [])
        clone.ball[0, 0] += 1e-10
        clone.meta["yaw"][2][0] += 1e-12
        del clone.meta["xy"]
        self.assertEqual(locked_differences(r, clone), ["ball", "xy", "yaw"])


    def test_cut_does_not_consult_previous_owner(self):
        r = track()
        r.owner[:] = 0
        r.meta["cuts"] = [5]
        r.events = [dict(type="catch", actor=0, tick=5)]
        self.assertEqual(audit(r)["ownership_flags"], [])
        r.meta["source_start"] = 100
        r.events[0]["tick"] = 6
        self.assertEqual(audit(r)["ownership_flags"], [])
        # A repeated catch inside a continuous shot is still invalid.
        r.events[0]["tick"] = 7
        self.assertEqual(audit(r)["ownership_flags"], [7])
        r.owner[:] = -1
        r.events = [dict(type="pass", actor=0, tick=5)]
        self.assertEqual(audit(r)["ownership_flags"], [])
        r.events[0]["tick"] = 6
        self.assertEqual(audit(r)["ownership_flags"], [6])

    def test_lagged_catch_cannot_validate_previous_shot(self):
        r = track()
        r.meta.update(source_start=77, cuts=[6])
        r.owner[5:] = 0
        r.events = [dict(type="catch", actor=0, tick=6)]
        self.assertEqual(audit(r)["ownership_flags"], [5])

    def test_dribble_stops_at_cut(self):
        r = track()
        r.owner[:] = 0
        r.meta["cuts"] = [6]
        r.events = [dict(type="dribble", actor=0, tick=1)]
        r.ball[6:] = [5., 0., 1.]
        flight = audit(r)["flight_delta_mps"]
        self.assertEqual(flight["over_005_mps_ticks"], [])
        self.assertEqual(flight["n"], 3)
        # A new dribble in the second shot should still be checked.
        r.events.append(dict(type="dribble", actor=0, tick=6))
        self.assertEqual(audit(r)["flight_delta_mps"]["over_005_mps_ticks"], [7, 8, 9, 10])
