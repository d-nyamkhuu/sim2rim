"""Contact regressions at the simulation clock, before output resampling."""

import unittest

import numpy as np

from sim2rim.core.court import get_court
from sim2rim.core.skeleton import Body, J, PoseParams, assemble
from sim2rim.sim.constraints import solve_contacts


class CoupledReach(unittest.TestCase):
    def setUp(self):
        self.court = get_court("nba")
        self.people = [{"pid": 0, "height": 2.}]
        # The arm starts fully extended. A 3 cm reach requires a weight shift.
        self.pose = assemble(Body(), PoseParams(np.array([0., 0., 1.]), 0.,
                                               r_wrist=np.array([.64, -.228, 1.55]), r_hand_dir=[1., 0., 0.]))

    def frame(self, held, cut=False):
        return {
            "joints": self.pose[None].copy(), "foot_contact": np.ones((1, 2), bool),
            "airborne": np.array([False]), "cut": cut,
            "ball_pos": self.pose[J["r_hand"]] + [self.court.ball_radius+.03, 0, 0],
            "ball_holder": 0 if held else -1, "ball_state": "held" if held else "flight",
        }

    def test_root_reaches_while_both_feet_remain_planted(self):
        frames = [self.frame(6 <= i < 14) for i in range(32)]
        for t in range(14, len(frames)):
            frames[t]["ball_pos"][0] += .1*(t-13)
        result = solve_contacts(frames, [{"type": "shot", "tick": 14, "player": 0}], self.people, self.court)
        self.assertAlmostEqual(result["before"]["hand_gap_m"], .03)
        self.assertLess(result["after"]["hand_gap_m"], .001)
        joints = np.stack([f["joints"][0] for f in frames])
        shift = joints[:, J["pelvis"], 0]
        self.assertGreater(shift[8], .028)
        self.assertGreater(shift[15], 0.)
        self.assertLess(np.max(np.abs(np.diff(shift))), .005)
        np.testing.assert_allclose(joints[-1], self.pose, atol=1e-6)
        for side in "lr":
            for part in ("toe", "heel"):
                index = J[f"{side}_{part}"]
                np.testing.assert_allclose(joints[:, index] - self.pose[index], 0., atol=1e-6)

    def test_cut_isolates_an_adjacent_single_tick(self):
        frames = [self.frame(True), self.frame(False, cut=True)]
        frames[1]["joints"] += [3., 0., 0.]
        untouched = frames[1]["joints"].copy()
        result = solve_contacts(frames, [], self.people, self.court)
        np.testing.assert_allclose(frames[1]["joints"], untouched, atol=1e-6)
        self.assertGreater(frames[0]["joints"][0, J["pelvis"], 0], .028)
        self.assertEqual(result["after"]["joint_jump_mps"], 0.)
        self.assertEqual(result["after"]["foot_slide_mps"], 0.)
        self.assertEqual(result["after"]["grounded_slide_mps"], 0.)

    def test_second_grip_cannot_hide_behind_correct_palm(self):
        frame = self.frame(True)
        frame["hand_contact"] = np.ones((1, 2), bool)
        palm = frame["joints"][0, J["l_hand"]]
        distance = np.linalg.norm(palm - frame["ball_pos"]) - self.court.ball_radius
        info = solve_contacts([frame], [], self.people, self.court)
        self.assertAlmostEqual(info["before"]["hand_gap_m"], distance)
        gap = np.linalg.norm(frame["joints"][0, J["l_hand"]] - frame["ball_pos"]) - self.court.ball_radius
        self.assertAlmostEqual(info["after"]["hand_gap_m"], gap)
        self.assertLess(gap, distance)

    def test_side_step_for_crossing_ball_eases_from_both_grasps(self):
        from sim2rim.sim.constraints import _detour, _pads
        joints = np.tile(self.pose, (25, 1, 1, 1))
        ball = np.tile(.5*(self.pose[J["r_hand"]]+self.pose[J["r_wrist"]]), (25, 1))
        ball[:, 1] += np.linspace(-self.court.ball_radius, self.court.ball_radius, len(ball))
        gap, normal = _pads(joints, ball, self.court.ball_radius)
        grasp = np.zeros_like(gap, bool)
        grasp[[0, -1], 0, 1] = True
        offset, _ = _detour(joints, gap, normal, grasp, 11)
        shift = np.linalg.norm(offset[:, 0, 1], axis=-1)
        self.assertGreater(shift[12], .10)
        self.assertLess(max(shift[1], shift[-2]), .005)
        self.assertEqual(shift[0]+shift[-1], 0.)

    def test_flexed_trailing_leg_can_open_without_lifting_to_hip_height(self):
        from sim2rim.sim.constraints import _swing_target
        hip = np.array([0., 0., .90])
        ankle = np.array([.53, 0., .682])
        np.testing.assert_array_equal(_swing_target(hip, ankle, .50, .90, 1.), ankle)
        # A fixed pivot stays put, even when a different reach is requested.
        np.testing.assert_array_equal(_swing_target(hip, ankle, .50, .55, 0.), ankle)

    def test_raised_heel_cannot_hide_sliding_toe(self):
        frames = [self.frame(False) for _ in range(3)]
        for i, frame in enumerate(frames):
            frame["joints"][0, J["r_heel"], 2] = .09
            frame["joints"][0, J["r_toe"], 0] += (0., .002, .05)[i]
        frames[2]["airborne"][0] = True
        before = solve_contacts(frames, [], self.people, self.court)["before"]
        self.assertEqual(before["foot_slide_mps"], 0.)
        self.assertAlmostEqual(before["grounded_slide_mps"], .24)
        self.assertEqual(before["grounded_slide_mps_tick"], 1)
        self.assertEqual(before["grounded_slide_part"], "r_toe")

    def test_ball_body_clearance_does_not_move_flight(self):
        frames = [self.frame(False) for _ in range(8)]
        for f in frames:
            f["ball_pos"] = self.pose[J["head"]] + [.23, 0., 0.]
        ball = np.stack([f["ball_pos"] for f in frames])
        result = solve_contacts(frames, [], self.people, self.court)
        self.assertGreater(result["before"]["ball_body_overlap_m"], .01)
        self.assertLess(result["after"]["ball_body_overlap_m"], .001)
        np.testing.assert_array_equal(ball, [f["ball_pos"] for f in frames])


if __name__ == "__main__":
    unittest.main()
