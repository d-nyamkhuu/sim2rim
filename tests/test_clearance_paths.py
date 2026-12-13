"""Body and ball clearance beyond the original hand contact checks."""
import unittest

import numpy as np

from sim2rim.core.skeleton import J
from sim2rim.render import rig_pose as rp
from sim2rim.sim.action_capture import _plant_retreat, _space_ball_carrier, clear_ball_corridor


class TestClearancePaths(unittest.TestCase):
    def test_defender_yields_to_flight_without_moving_ball_or_planted_feet(self):
        pose = np.zeros((9, 1, len(J), 3))
        pose[:, 0, J["neck"], 2] = .55
        for side, sign in (("l", 1), ("r", -1)):
            pose[:, 0, J[side+"_shoulder"]] = [0., sign*.18, .48]
            pose[:, 0, J[side+"_hip"]] = [0., sign*.10, 0.]
            pose[:, 0, J[side+"_knee"]] = [0., sign*.10, -.45]
        ball = np.zeros((9, 3))
        ball[:, 0] = np.arange(-4, 5) * .16
        ball[:, 1:] = [.03, .36]
        saved = ball.copy()
        cuts = np.arange(9) == 7
        clear_ball_corridor(pose, ball, np.full(9, -1), [1.95], cuts, 30., .1194)
        np.testing.assert_array_equal(ball, saved)
        np.testing.assert_array_equal(pose[:, 0, J["l_ankle"]], 0.)
        np.testing.assert_array_equal(pose[7:, 0, J["pelvis"]], 0.)
        self.assertTrue((pose[3:6, 0, J["neck"], 1] < -.2).all())

    def test_low_dribble_avoids_shoe_and_preserves_height_and_contact(self):
        from sim2rim.sim.action_capture import _round_lower_body

        pose = np.zeros((11, len(J), 3))
        pose[:, :, 2] = 1.
        for side, y in (("l", .2), ("r", -.2)):
            for part, x, z in (("hip", 0., .95), ("knee", .15, .56), ("ankle", 0., .11),
                               ("heel", -.07, .04), ("toe", .21, .04)):
                pose[:, J[side+"_"+part]] = (x, y, z)
        ball = np.tile([.29, .24, .14], (11, 1))
        own = np.arange(11) < 8
        offset = _round_lower_body(pose, ball, own, 1.96, .1194, np.zeros_like(ball),
                                    np.zeros(11, int), 30.)
        np.testing.assert_array_equal(offset[~own], 0.)
        np.testing.assert_array_equal(offset[:, 2], 0.)
        gaps = np.linalg.norm(ball + offset - pose[:, J["l_toe"]], axis=1)
        self.assertGreater(gaps[own].min(), .1194 + .025*1.96)

    def test_fractional_arm_keys_correct_a_hidden_collision_without_changing_endpoints(self):
        from sim2rim.core.court import get_court
        from unittest.mock import patch

        def pair(x, y, z):
            return np.tile([x, y, z], (2, 1)).astype(float)
        rotation = np.tile(np.eye(3), (2, 1, 1))
        wrist = pair(.38, .2, 1.33)
        elbow = pair(.16, .26, 1.25)
        pose = {
            "pelvis": (rotation, pair(0, 0, 1), None),
            "neck_01": (rotation, pair(0, 0, 1.55), None),
            "head": (rotation, pair(0, 0, 1.7), None),
            "upperarm_l": (rotation, pair(0, .19, 1.49), elbow),
            "upperarm_r": (rotation, pair(0, -.19, 1.49), None),
            "lowerarm_l": (rotation, elbow, wrist),
            "hand_l": (rotation, wrist, None)}
        rest = {k: (np.eye(3), np.zeros(3), .25) for k in pose}
        ball = wrist + [[-.22, .09, 0.], [.22, .09, 0.]]
        args = pose, rest, {}, {}, (), get_court("nba"), ball
        with patch.object(rp, "_hand_transforms", return_value={}), patch.object(
                rp, "_skin", return_value=np.zeros((7, 1, 3))):
            result = rp._arm_inbetweens(*args, [True, False], 1.94, "l")
            cut = rp._arm_inbetweens(*args, [True, True], 1.94, "l")
        self.assertEqual(cut, {})
        times, y = result['pose.bones["hand_l"].location', 1]
        np.testing.assert_allclose(y[times % 1 == 0], .2)
        self.assertLess(float(y[times == 1.5][0]), .17)

    def test_close_encounter_keeps_carrier_pinned_and_respects_cuts(self):
        pose = np.zeros((7, 2, len(J), 3))
        pose[:, :, :, 2] = 1.
        pose[:, :, J["neck"], 2] = 1.52
        pose[:, :, J["head"], 2] = 1.65
        pose[:, 1, :, 1] = .17
        ball = np.tile([.8, 0., 1.], (len(pose), 1))
        held = np.array([0, 0, 0, -1, -1, -1, -1])
        segment = np.array([0, 0, 0, 1, 1, 1, 1])
        before = pose.copy()
        swapped = pose[:, ::-1].copy()
        for data, owner in ((pose, held), (swapped, np.where(held < 0, -1, 1))):
            _space_ball_carrier(data, ball, owner, [1.9, 1.9], segment, 30., .1194)
        np.testing.assert_allclose(pose, swapped[:, ::-1])
        np.testing.assert_array_equal(pose[:, 0], before[:, 0])
        np.testing.assert_array_equal(pose[3:], before[3:])
        self.assertGreater(pose[1, 1, J["pelvis"], 1], .30)
        delta = pose[:, 1] - before[:, 1]
        np.testing.assert_allclose(delta, np.broadcast_to(delta[:, :1], delta.shape))

    def test_planted_foot_does_not_follow_each_frame_of_a_retreat(self):
        move = np.zeros((14, 3))
        move[:, 0] = np.linspace(0., .11, len(move))
        pose = np.broadcast_to(move[:, None], (len(move), len(J), 3)).copy()
        ball = np.tile([1.5, 1.5, 1.5], (len(move), 1))
        segment = np.zeros(len(move), int)
        _plant_retreat(pose, move, np.zeros(len(move), bool), segment, 1.9, 30., ball, .1194)
        np.testing.assert_allclose(pose[:, J["pelvis"]], move)
        for side in "lr":
            for name in ("ankle", "heel", "toe"):
                x = pose[:, J[side + "_" + name], 0]
                np.testing.assert_allclose(x[2:-2], .055, atol=1e-8)

    def test_high_reach_clears_temple_without_displacing_grip(self):
        def point(x, y, z):
            return np.tile([x, y, z], (4, 1))
        rotation = np.tile(np.eye(3), (4, 1, 1))
        sh, el, wr = point(0., .18, 1.45), point(0., .14, 1.73), point(0., .10, 2.01)
        pose = {"upperarm_l": (rotation, sh, el), "lowerarm_l": (rotation, el, wr),
                "hand_l": (rotation, wr, wr)}
        head = point(0., 0., 1.73)
        head[0] += [.5, 0., 0.]
        rp._protect_raised_elbow(pose, "l", head, 1.95, np.array([True, True, False, False]),
                                 np.array([0, 1, 1, 1]), 30.)
        adjusted = pose["lowerarm_l"][1]
        self.assertGreater(adjusted[1, 1], .17)
        np.testing.assert_array_equal(adjusted[[0, 2, 3]], el[[0, 2, 3]])
        np.testing.assert_array_equal(pose["hand_l"][1], wr)
        np.testing.assert_array_equal(pose["hand_l"][0], rotation)

    def test_folded_grip_opens_elbow_without_sliding_the_hand_on_the_ball(self):
        for side, sign in (("l", 1.), ("r", -1.)):
            with self.subTest(side=side):
                def point(x, y, z):
                    return np.tile([x, y * sign, z], (5, 1))
                shoulder = point(.0, .20, 1.49)
                elbow = point(-.08, .41, 1.65)
                wrist = point(.05, .25, 1.46)
                ball = point(.17, .34, 1.28)
                # Isolate the fold between a cut and a release.
                wrist[[0, 3, 4], 0] = .24
                held = np.array([True, True, False, True, True])
                segment = np.array([0, 1, 1, 1, 1])
                rotation = np.tile(np.eye(3), (5, 1, 1))
                pose = {
                    "upperarm_" + side: (rotation, shoulder, elbow),
                    "upperarm_" + ("r" if side == "l" else "l"): (rotation, point(.0, -.20, 1.49), None),
                    "lowerarm_" + side: (rotation, elbow, wrist),
                    "hand_" + side: (rotation, wrist, wrist),
                    "pelvis": (rotation, point(.0, .0, 1.), None),
                    "neck_01": (rotation, point(.0, .0, 1.55), None)}
                forward = rp._nrm(np.array([.76, -.44 * sign, -.48]))
                rp._open_folded_grip(pose, side, ball, .1194, segment, 30., held, forward)
                _, new_el, new_wr = pose["lowerarm_" + side]
                hand = pose["hand_" + side][0]
                still = [0, 2, 3, 4]
                np.testing.assert_allclose(new_wr[still], wrist[still])
                np.testing.assert_allclose(new_el[still], elbow[still])
                np.testing.assert_allclose(hand[still], rotation[still])

                def norm(v):
                    return np.linalg.norm(v, axis=1)

                self.assertGreater(norm(new_wr - shoulder)[1], norm(wrist - shoulder)[1] + .04)
                np.testing.assert_allclose(norm(new_el - shoulder), norm(elbow - shoulder))
                np.testing.assert_allclose(norm(new_wr - new_el), norm(wrist - elbow))
                # In hand coordinates the centre must stay fixed for every finger.
                np.testing.assert_allclose(np.einsum("tji,tj->ti", hand, ball - new_wr), ball - wrist)

    def test_elbow_swivel_clears_midline_and_preserves_endpoints_and_lengths(self):
        def point(x, y, z):
            return np.tile([x, y, z], (4, 1)).astype(float)
        shoulder = point(.02, .17, 1.48)
        wrist = point(.25, .04, 1.28)
        elbow = point(.02, .06, 1.19)
        sol = {k: (None, v, None) for k, v in {
            "pelvis": point(0, 0, 1), "neck_01": point(0, 0, 1.57),
            "upperarm_l": shoulder, "upperarm_r": point(.02, -.17, 1.48)}.items()}
        corrected = rp._clear_arm_bend(sol, shoulder, elbow, wrist, point(0, 0, 1.68),
                                       1.94, np.ones(3, bool), 30., "l")
        for end in (shoulder, wrist):
            np.testing.assert_allclose(np.linalg.norm(end-corrected, axis=1), np.linalg.norm(end-elbow, axis=1))
        self.assertGreater(np.min(np.linalg.norm(corrected[:, :2], axis=1)), .19)
        np.testing.assert_allclose(corrected[1:], corrected[:-1])
