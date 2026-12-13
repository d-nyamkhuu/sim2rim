"""Body and ball clearance beyond the original hand contact checks."""
import unittest
from types import SimpleNamespace

import numpy as np

from sim2rim.core.skeleton import J
from sim2rim.render import rig_pose as rp
from sim2rim.sim.action_capture import _plant_retreat, _protect_grip, _space_ball_carrier, clear_ball_corridor


class TestClearancePaths(unittest.TestCase):
    def test_clavicle_moves_only_when_it_improves_reach(self):
        rest = {}
        joints = np.zeros((5, len(J), 3))
        for name, z in (("pelvis", .9), ("spine_01", 1.), ("spine_02", 1.15),
                        ("spine_03", 1.35), ("neck_01", 1.6)):
            rest[name] = np.eye(3), np.array([0., 0., z]), .1
        for name, z in (("pelvis", .9), ("spine", 1.), ("chest", 1.35), ("neck", 1.6)):
            joints[:, J[name], 2] = z
        for side, x in (("l", .2), ("r", -.2)):
            rest["upperarm_" + side] = np.eye(3), np.array([x, 0., 1.5]), .30
            rest["lowerarm_" + side] = np.eye(3), np.array([x, 0., 1.2]), .30
            joints[:, J[side + "_shoulder"]] = [x, 0., 1.56]
            joints[:, J[side + "_elbow"]] = [x, -.08, 1.2]
            joints[:, J[side + "_wrist"]] = [x, 0., .87 if side == "l" else 2.13]
        result = rp.retarget_joints(rest, joints, J)
        np.testing.assert_allclose(result[:, J["l_shoulder"], 2], 1.5)
        self.assertTrue(np.all(result[:, J["r_shoulder"], 2] > 1.53))
        for side in "lr":
            np.testing.assert_array_equal(result[:, J[side+"_wrist"]], joints[:, J[side+"_wrist"]])

    def test_short_shuffle_lifts_the_moving_shoe_only(self):
        joints = np.zeros((9, len(J), 3))
        joints[:, J["pelvis"], 2] = 1.
        cuts = np.zeros(9, bool)
        for side in "lr":
            fixed = "l" if side == "r" else "r"
            joints[:, [J[side+"_toe"], J[side+"_heel"]], 0] = np.array([0., 0., 0., 0., .06, .13, .13, .13, .13])[:, None]
            for fps in (24, 30):
                lifts = rp._step_lifts(joints, J, 1.95, cuts, fps)
                self.assertEqual(set(lifts), {side})
                self.assertGreater(lifts[side][4], .025)
                self.assertEqual(lifts[side][0] + lifts[side][-1], 0.)
                self.assertLessEqual(np.max(lifts[side]), .043)
            cuts[4] = True
            self.assertFalse(rp._step_lifts(joints, J, 1.95, cuts, 30))
            cuts[4] = False
            joints[:, J[fixed+"_toe"], 0] = joints[:, J[side+"_toe"], 0]
            joints[:, J[fixed+"_heel"], 0] = joints[:, J[side+"_heel"], 0]
            self.assertFalse(rp._step_lifts(joints, J, 1.95, cuts, 30))
            joints[:, :, 0] = 0.

    def test_pivot_and_fall_do_not_create_a_step(self):
        joints = np.zeros((7, len(J), 3))
        joints[:, J["pelvis"], 2] = 1.
        joints[:, J["l_heel"], 0] = np.arange(7) * .04
        self.assertFalse(rp._step_lifts(joints, J, 1.9, None, 30))
        joints[:, J["l_toe"], 0] = joints[:, J["l_heel"], 0]
        joints[:, J["pelvis"], 2] = .35
        self.assertFalse(rp._step_lifts(joints, J, 1.9, None, 30))

    def test_swivel_rounds_a_reversal_without_stretch_or_cut_leakage(self):
        shoulder = np.zeros((3, 3))
        wrist = np.tile([0., 0., .4], (3, 1))
        elbow = np.array([[0., .2, .2], [.16, .12, .2], [0., .2, .2]])
        free = np.ones(3, bool)
        valid = np.ones(2, bool)
        eased = rp._ease_free_elbow(shoulder, elbow, wrist, free, valid, 30)
        self.assertLess(eased[1, 0], elbow[1, 0])
        for endpoint in (shoulder, wrist):
            np.testing.assert_allclose(np.linalg.norm(eased-endpoint, axis=1), np.linalg.norm(elbow-endpoint, axis=1))
        for mask, links in (([True, False, True], valid), (free, [True, False])):
            result = rp._ease_free_elbow(shoulder, elbow, wrist, np.array(mask), np.array(links), 30)
            np.testing.assert_array_equal(result, elbow)

    def test_deviated_wrist_relaxes_without_turning_contact_frames(self):
        wrist = np.tile([0., .3, 0.], (7, 1))
        elbow = np.zeros_like(wrist)
        shoulder = np.tile([0., 0., -.3], (7, 1))
        rotation = rp._axis_rotation(np.tile([0., 0., 1.], (7, 1)), np.full(7, np.radians(65)))
        axes = np.eye(3)[1], (np.eye(3)[2], np.eye(3)[0]), None
        free = np.array([False, True, True, True, True, True, False])
        relaxed = rp._relax_free_wrist(rotation, shoulder, elbow, wrist, axes, 1., free, np.ones(6, bool), 30)
        np.testing.assert_array_equal(relaxed[~free], rotation[~free])
        self.assertGreater(relaxed[3, 1, 1], .75)

    def test_shallow_grip_requires_sustained_unsupported_contact(self):
        n = 6
        rot = np.tile(np.eye(3), (n, 1, 1))
        wrist = np.zeros((n, 3))
        hands = {"l": (rot, wrist, None, None, rot[:, :, 1], rot[:, :, 2])}
        held = {"l": np.array([True, False, True, True, True, True])}
        valid = np.array([True, True, False, True, False])
        rest = {"hand_l": (np.eye(3), np.zeros(3), .1)}
        bones = {}
        for digit in ("middle", "index"):
            for i in range(1, 4):
                origin = np.array([.01, .11 + .03*i, 0.])
                bones[f"{digit}_{i:02d}_l"] = SimpleNamespace(
                    head_local=origin, tail_local=origin + [0., .03, 0.], matrix_local=np.eye(3))
        ball = np.tile([0., 0., .14], (n, 1))
        self.assertTrue(rp._center_loose_grip(hands, held, valid, ball, .1194, rest, bones, {}))
        np.testing.assert_array_equal(wrist[[0, 1, 2, 5]], 0.)
        self.assertTrue(np.all(wrist[3:5, 1] < -.04))
        self.assertFalse(rp._center_loose_grip(hands, held, valid, ball, .1194, rest, bones, {}))

        # A longer hold can still be supported by the thumb alone after
        # the initial correction. Two adjacent short holds must stay separate.
        held["l"][:] = True
        wrist[:] = 0.
        valid[0] = False

        def refine():
            return rp._center_loose_grip(hands, held, valid, ball, .1194, rest, bones, {}, refine=True)

        self.assertFalse(refine())
        valid[2] = True
        self.assertTrue(refine())
        np.testing.assert_array_equal(wrist[[0, 5]], 0.)
        self.assertTrue(np.all(wrist[1:5, 1] < -.04))
        wrist[:] = 0.
        ball[4:] = [.12, .07, .14]
        self.assertTrue(refine())
        self.assertGreater(wrist[4, 0], .05)
        np.testing.assert_array_equal(wrist[5], 0.)

    def test_contested_grip_yields_only_the_free_reach(self):
        joints = np.zeros((9, 2, len(J), 3))
        joints[:, 0, J["l_hand"]] = [.12, 0., 0.]
        joints[:, 0, J["r_hand"]] = [-.4, 0., 0.]
        joints[:, 1, J["l_shoulder"]] = [.8, .12, 0.]
        joints[:, 1, J["l_elbow"]] = [.55, -.08, 0.]
        joints[:, 1, J["l_wrist"]] = [.29, 0., 0.]
        joints[:, 1, J["l_hand"]] = [.19, 0., 0.]
        joints[:, 1, J["r_hand"]] = [.6, .4, 0.]
        original = joints.copy()
        holder = np.full(len(joints), -1)
        holder[4] = 0
        holder[6] = 1
        ball = np.zeros((len(joints), 3))
        _protect_grip(joints, ball, holder, [1.95, 1.92], np.arange(9) >= 3, 30, .1194)
        np.testing.assert_array_equal(joints[:, 0], original[:, 0])
        np.testing.assert_array_equal(joints[[0, 1, 2, 6]], original[[0, 1, 2, 6]])
        np.testing.assert_array_equal(joints[:, 1, J["r_hand"]], original[:, 1, J["r_hand"]])
        self.assertGreater(joints[4, 1, J["l_hand"], 0], .36)
        # The defender stays clear through the follow-through. Their own
        # catch on frame six takes priority over the remaining withdrawal.
        np.testing.assert_array_equal(joints[5, 1, J["l_hand"]], joints[4, 1, J["l_hand"]])
        for a, b in (("shoulder", "elbow"), ("elbow", "wrist"), ("wrist", "hand")):
            def length(pose):
                return np.linalg.norm(pose[:, 1, J["l_"+a]] - pose[:, 1, J["l_"+b]], axis=1)
            np.testing.assert_allclose(length(joints), length(original))

        # A near miss at the palms still needs space for extended fingers.
        joints = original.copy()
        joints[:, 0, J["l_hand"], 0] = .03
        _protect_grip(joints, ball, holder, [1.95, 1.92], np.arange(9) >= 3, 30, .1194)
        self.assertGreater(joints[5, 1, J["l_hand"], 0], .31)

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

    def test_gather_anticipates_a_guide_hand_only_within_the_same_play(self):
        pose = np.zeros((8, 2, len(J), 3))
        pose[..., 2] = 1.
        pose[:, 1, :, 0] = .9
        pose[:, 0, J["l_hand"], 0] = .4
        pose[:, 1, J["r_hand"], 0] = .53
        pose[5:, 0, J["l_hand"], 0] = .06
        ball = np.tile([-.06, 0., 1.], (len(pose), 1))
        held = np.zeros(len(pose), int)
        for cut in (False, True):
            data = pose.copy()
            segment = np.arange(len(pose)) >= (5 if cut else 8)
            _space_ball_carrier(data, ball, held, [1.9, 1.9], segment, 30., .1194)
            np.testing.assert_array_equal(data[:, 0], pose[:, 0])
            if cut:
                np.testing.assert_array_equal(data, pose)
            else:
                self.assertGreater(data[4, 1, J["r_hand"], 0], .57)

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
