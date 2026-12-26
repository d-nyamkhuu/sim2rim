"""Contact regressions at the simulation clock, before output resampling."""

import json
import unittest
from copy import deepcopy

import numpy as np

from sim2rim.core.court import get_court
from sim2rim.core.skeleton import Body, J, PoseParams, assemble
from sim2rim.sim.action_capture import WRIST_MAX_BEND
from sim2rim.sim.constraints import solve_contacts
from sim2rim.sim.game import Game
from sim2rim.sim.replay import record


class LayupContacts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.play = record(duration=6, seed=1, start="horns_split", outcomes=["make_layup"],
                          required_event="made:layup", max_event_attempts=1)
        cls.frames = deepcopy(cls.play.frames)
        cls.events = deepcopy(cls.play.events)
        cls.results = solve_contacts(cls.frames, cls.events, cls.play.people, cls.play.court)

    def test_contact_and_recovery(self):
        json.dumps(self.results, allow_nan=False)
        before, after = self.results["before"], self.results["after"]
        self.assertEqual(before["hand_overlap_m_tick"], 484)
        self.assertGreater(before["hand_overlap_m"], .045)
        self.assertLess(after["hand_overlap_m"], .001)
        self.assertLess(after["hand_gap_m"], .001)
        self.assertLess(after["foot_slide_mps"], .01)
        self.assertLess(after["grounded_slide_mps"], before["grounded_slide_mps"])
        self.assertAlmostEqual(after["grounded_slide_mps"], .19, places=2)
        self.assertEqual(after["grounded_slide_mps_tick"], 405)
        self.assertEqual(after["grounded_slide_player"], 5)
        self.assertEqual(after["grounded_slide_part"], "r_toe")
        self.assertLess(after["body_intersections"], before["body_intersections"])
        self.assertEqual(after["body_overlap_m"], 0.)
        self.assertEqual(after["ball_body_overlap_m"], 0.)
        self.assertLess(after["joint_jump_mps"], .7*before["joint_jump_mps"])

        def gap(tick):
            frame = self.frames[tick]
            pads = Game._hand_pads(frame["joints"][0])
            return np.linalg.norm(pads - frame["ball_pos"], axis=1).min() - self.play.court.ball_radius

        self.assertLess(abs(gap(484)), .001)
        self.assertLess(abs(gap(497)), .001)
        self.assertGreater(gap(498), .01)

    def test_authoritative_game_and_ball(self):
        self.assertEqual(self.play.events, self.events)
        for key in ("pos", "vel", "yaw", "foot_contact", "airborne", "ball_holder", "ball_state",
                    "ball_pos", "ball_vel", "ball_quat", "cut", "score"):
            with self.subTest(key=key):
                np.testing.assert_array_equal([f[key] for f in self.frames], [f[key] for f in self.play.frames])

    def test_anthropometry_and_flexion(self):
        joints = np.stack([f["joints"] for f in self.frames]).astype(float)
        bodies = [Body(p["height"], p["build"]) for p in self.play.people]
        self.assertTrue(np.isfinite(joints).all())
        for side in "lr":
            def direction(start, end, bone, side=side):
                v = joints[:, :, J[f"{side}_{end}"]] - joints[:, :, J[f"{side}_{start}"]]
                lengths = np.linalg.norm(v, axis=-1)
                target = [getattr(b, bone) for b in bodies]
                np.testing.assert_allclose(lengths, np.broadcast_to(target, lengths.shape), atol=2e-6)
                return v / lengths[..., None]

            thigh = direction("hip", "knee", "thigh")
            shank = direction("knee", "ankle", "shank")
            upper = direction("shoulder", "elbow", "upper_arm")
            forearm = direction("elbow", "wrist", "forearm")
            hand = direction("wrist", "hand", "hand")
            for a, b, limit in ((thigh, shank, np.radians(150)), (upper, forearm, np.radians(150)), (forearm, hand, WRIST_MAX_BEND)):
                self.assertGreaterEqual(np.min((a*b).sum(-1)), np.cos(limit) - 2e-5)
            for part in ("toe", "heel"):
                self.assertGreaterEqual(joints[:, :, J[f"{side}_{part}"], 2].min(), 0.)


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
