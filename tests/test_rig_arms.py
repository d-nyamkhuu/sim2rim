"""Check articulated hands using the same hinge and rest axes as the pose audit."""
import unittest
from importlib.util import find_spec
from tempfile import TemporaryDirectory

import numpy as np

if not (find_spec("scipy") and find_spec("trimesh")):
    raise unittest.SkipTest("requires the production extra")

from sim2rim.assets import humans
from sim2rim.core.court import get_court
from sim2rim.engine.anatomy import norm, unit
from sim2rim.engine.rules import simulate
from sim2rim.engine.timeline import HZ, J
from sim2rim.render import rig_pose as rp
from sim2rim.render.rig_contact import _orbit_grip
from tests.plays import rebound
from tools.realism.audit_clip import load_rig


class ArmMotion(unittest.TestCase):
    def test_release_follows_the_last_supported_hand_without_crossing_a_cut(self):
        ball = np.zeros((8, 3))
        joints = np.ones((8, len(J), 3))
        segment = np.zeros(len(ball))
        release = dict(type="shot", frame=5)

        def cues():
            return list(rp._release_cues([release], joints, J, ball, segment, 30, .12))

        for side in "lr":
            with self.subTest(side=side):
                joints[:] = 1.
                joints[4, J[side+"_hand"]] = [0., 0., -.12]
                self.assertEqual(cues(), [(5, "shot", [side])])
        segment[5:] = 1
        self.assertEqual(cues(), [])
        segment[:] = 0
        release["type"] = "pass"
        joints[3, J["l_hand"]] = [.12, 0., 0.]
        self.assertEqual(cues(), [(5, "pass", ["r"])])
        joints[4, J["l_hand"]] = [.12, 0., 0.]
        self.assertEqual(cues(), [(5, "pass", ["l", "r"])])
        release["observed"] = False
        self.assertEqual(cues(), [])

    def test_residual_roll_keeps_finger_distances_when_the_elbow_cannot_move(self):
        # An elbow at the end of its safe swivel arc can still rotate
        # the forearm-hand assembly around the ball. The second frame
        # places the wrist beside the ribs so only the palm can turn.
        elbow = np.zeros((3, 3))
        shoulder = elbow + [0., 0., .32]
        wrist = elbow + [.30, 0., 0.]
        ball = elbow + [.54, .04, 0.]
        pelvis = np.array([[.0, .6, -.2], [.34, .2, -.2], [.0, .6, -.2]])
        fore = unit(wrist-elbow)
        fwd, palm, thumb = np.eye(3)
        cases = [(sign, side, angle, limit) for sign, side in ((1., "r"), (-1., "l"))
                 for angle, limit in ((90., 84.9), (-85., -79.9))]
        for sign, side, angle, limit in cases:
            with self.subTest(side=side, angle=angle):
                rotation = rp._axis_rotation(fore, sign*np.radians([angle, angle, 30.]))
                contact = wrist + rotation @ np.array([.16, .032, .01])
                sol = {"upperarm_"+side: (None, shoulder, elbow),
                       "lowerarm_"+side: (rotation.copy(), elbow, wrist),
                       "hand_"+side: (rotation.copy(), wrist, wrist + .1*fore),
                       "pelvis": (None, pelvis), "neck_01": (None, pelvis + [0., 0., .6])}
                rp._turn_forearm_grip(sol, side, (fwd, (palm, thumb), None), ball,
                                       shoulder + [0., 0., .4], 2., np.zeros(3), 60)
                R, wr, _ = sol["hand_"+side]
                F = sol["lowerarm_"+side][0]
                np.testing.assert_allclose(F[0], R[0], atol=1.e-10)
                np.testing.assert_array_equal(F[1:], rotation[1:])
                roll = rp._forearm_twist(R, thumb, shoulder, elbow, wr, sign)[0]
                np.testing.assert_allclose(np.degrees(roll), [limit, limit, 30.], atol=.01)
                np.testing.assert_allclose(norm(wr-elbow), .3, atol=1.e-10)
                np.testing.assert_array_equal(wr[1:], wrist[1:])
                np.testing.assert_array_equal(R[2], rotation[2])
                finger = wr + R @ np.array([.16, .032, .01])
                np.testing.assert_allclose(norm(finger-ball), norm(contact-ball), atol=1.e-10)

    def test_elbow_swivel_preserves_lengths_across_extension_and_roll_fade(self):
        # Elbow at the apex of two equal segments. Sweep through the
        # 15..25 degree fade used when first aiming the palm, then go
        # nearly straight, where a large swivel costs very little motion.
        half = np.radians(np.r_[np.linspace(30., 1., 146), .05, 0.]) / 2
        c, s, z = np.cos(half), np.sin(half), np.zeros_like(half)
        shoulder = np.zeros((len(c), 3))
        elbow = .3 * np.column_stack((c, s, z))
        wrist = .6 * np.column_stack((c, z, z))
        fore = unit(wrist - elbow)
        up = np.column_stack((-s, -c, z))
        for sign in (-1., 1.):
            for angle in (-86., 91.):
                with self.subTest(sign=sign, angle=angle):
                    turn = rp._axis_rotation(fore, np.full(len(c), sign * np.radians(angle)))
                    thumb = np.einsum("tij,tj->ti", turn, up)
                    pole = rp._fit_elbow_roll(shoulder, elbow, wrist, thumb, fore, sign, np.zeros(len(c)), 30)
                    np.testing.assert_allclose(norm(pole - shoulder), .3, atol=1.e-10)
                    np.testing.assert_allclose(norm(pole - wrist), .3, atol=1.e-10)
                    np.testing.assert_array_equal(pole[-1], elbow[-1])
                    self.assertLess(norm(np.diff(pole - elbow, axis=0)).max(), .001)
                    corrected = rp._thumb_roll(shoulder, pole, wrist, thumb, sign)[0]
                    target = -80. if angle < 0 else 85.
                    np.testing.assert_allclose(np.degrees(corrected[:-1]), target, atol=.11)

    def test_unobserved_tail_does_not_pin_an_early_tip_or_block(self):
        from types import SimpleNamespace
        from unittest.mock import patch

        from sim2rim.bridge import simulate as video

        clip = video(duration=.975, fps=24, seed=1, hand="right", start="jump_ball")
        event = next(e for e in clip["events"] if e["type"] == "tip")
        self.assertFalse(event["observed"])
        self.assertEqual(event["frame"], len(clip["frames"])-1)
        pid = event["player"]
        frames = clip["frames"]
        self.assertFalse(frames[-1]["hand_contact"][pid].any())
        joints = np.array([f["joints"][pid] for f in frames])
        ball = np.array([f["ball_pos"] for f in frames])
        arm = SimpleNamespace(data=SimpleNamespace(bones={}))
        for name in ("tip", "deflection", "block"):
            with self.subTest(name=name), patch.object(rp, "_overhead_reach", return_value=[]) as reach:
                rp._pose_hands(arm, {}, {}, joints, J, ball, [dict(event, type=name)], 24,
                               None, .1194, None, np.zeros(len(ball), bool))
                # The final sample remains free to follow its native motion.
                self.assertTrue(reach.call_args.args[4][-1])

    def test_mirrored_free_wrist_corrections_reduce_the_same_anatomical_roll(self):
        # With the elbow bent 90 degrees, thumb-up points back towards
        # the shoulder. The same anatomical turn has opposite world signs.
        n = 8
        elbow = np.zeros((n, 3))
        shoulder = elbow + [0., 0., .3]
        wrist = elbow + [.3, 0., 0.]
        forward, palm, thumb = np.eye(3)
        free = np.ones(n, bool)
        for sign in (-1., 1.):
            with self.subTest(sign=sign):
                R = rp._axis_rotation(unit(wrist-elbow), np.full(n, sign*np.radians(120)))
                corrected = rp._relax_free_wrist(R, shoulder, elbow, wrist,
                                                 (forward, (palm, thumb), None), sign, free, free[1:], 30)
                roll, _, _ = rp._forearm_twist(corrected, thumb, shoulder, elbow, wrist, sign)
                self.assertGreater(np.degrees(roll).min(), 80.)
                self.assertLess(np.degrees(roll).max(), 95.)

    @unittest.skipUnless(humans.has_base_data(), "requires MakeHuman base data")
    def test_seated_grip_keeps_wrist_elbow_and_roll_in_range(self):
        with TemporaryDirectory() as root:
            model, _ = humans.make_variant("test", muscle=.70, height=1.,
                                           race={"african": 1., "asian": 0., "caucasian": 0.}, out_dir=root)
            for start in ("stepback_three", "pump_fake_drive", "spin_move", "behind_back_drive", "halfcourt"):
                with self.subTest(start=start):
                    self.check_grip(start, model)
            # A forearm can flip between 30 fps samples, so check the
            # halfcourt rebound at 60 fps as well.
            with self.subTest(start="halfcourt", fps=60):
                self.check_grip("halfcourt", model, fps=60)

    @unittest.skipUnless(humans.has_base_data(), "requires MakeHuman base data")
    def test_shooting_fingers_hold_the_cup_then_extend_and_relax(self):
        with TemporaryDirectory() as root:
            model, _ = humans.make_variant("test", out_dir=root)
            replay = simulate(start="halfcourt", outcomes=["make_jumper"], seed=13,
                              duration=2., warmup=.6, hand="right")
            event = next(e for e in replay.events if e["type"] == "release")
            self.assertEqual(event["actor"], 0)
            height = replay.actors[0]["height"]
            with np.load(model) as data:
                arm, rest, mesh = load_rig(data, height)
        joints = replay.joints[::4, 0].astype(float)
        ball = replay.ball[::4].astype(float)
        t = round(event["tick"]/4)
        sol = rp.solve_pose(rest, joints, J)
        curves = rp._pose_hands(arm, sol, rest, joints, J, ball, [dict(type="shot", frame=t)],
                                30, None, replay.meta["ball_radius"], mesh, replay.owner[::4] == 0, height)
        bones = arm.data.bones
        R = sol["hand_r"][0]
        tf = rp._hand_transforms(R, rest, "r", bones, curves, np.arange(len(joints)))
        base = tf["index_01_r"][1]
        across = base-tf["pinky_01_r"][1]
        forward = unit(tf["middle_01_r"][1])
        facing = unit(np.cross(forward, across))
        if facing[0] @ tf["thumb_01_r"][1][0] < 0:
            facing *= -1
        self.assertGreater(facing[t-4:t, 2].mean(), .14)
        tip = bones["index_03_r"]
        delta, origin, _ = tf["index_03_r"]
        end = origin + delta @ (tip.tail_local-tip.head_local)
        curl = np.degrees(np.arccos(np.sum(forward*unit(end-base), axis=1)))
        self.assertGreater(curl[t], 39.)
        self.assertLess(curl[t+5], 25.)
        self.assertGreater(curl[t+15], curl[t+5] + 5.)

    @unittest.skipUnless(humans.has_base_data(), "requires MakeHuman base data")
    def test_unowned_tips_touch_the_finger_mesh_at_impact(self):
        with TemporaryDirectory() as root:
            model, _ = humans.make_variant("test", out_dir=root)
            for kind, request in (("tip", {"start": "jump_ball"}), ("deflection", {"outcomes": ["deflection"]})):
                with self.subTest(kind=kind):
                    self.assertIn(kind, rp.HAND_EVENTS)
                    replay = simulate(seed=1, duration=2., hand="right", warmup=.6, **request)
                    event = next(e for e in replay.events if e["type"] == "tip")
                    actor, tick = event["actor"], event["tick"]
                    height = replay.actors[actor]["height"]
                    with np.load(model) as data:
                        arm, rest, mesh = load_rig(data, height)
                    radius = replay.meta["ball_radius"]
                    # At 60 fps both tips coincide with an output sample.
                    joints = replay.joints[::2, actor].astype(float)
                    ball = replay.ball[::2].astype(float)
                    side = "lr"[replay.hands[tick, actor].argmax()]
                    self.assertTrue(replay.hands[tick, actor].any())
                    self.assertEqual(tick % 2, 0)
                    releases = [{"type": kind, "frame": tick//2}]
                    sol = rp.solve_pose(rest, joints, J)
                    curves = rp._pose_hands(arm, sol, rest, joints, J, ball, releases, 60, None,
                                            radius, mesh, replay.owner[::2] == actor, height)
                    R, wrist, _ = sol["hand_"+side]
                    frames = np.array([tick//2])
                    tf = rp._hand_transforms(R, rest, side, arm.data.bones, curves, frames)
                    skin = rp._skin(mesh, tf) + wrist[frames, None]
                    self.assertAlmostEqual(norm(skin-ball[frames, None]).min(), radius, delta=.001)
                    # Opening into the swat must not flick a single finger
                    # for one frame and immediately snap it back again.
                    for digit in ("index", "pinky"):
                        key = f'pose.bones["{digit}_02_{side}"].rotation_quaternion'
                        q = np.stack([curves[key, i] for i in range(4)], axis=1)
                        turn = 2*np.arccos(np.clip(abs((q[:-1]*q[1:]).sum(1)), 0., 1.))
                        self.assertLess(np.degrees(turn).max(), 5.)

    @unittest.skipUnless(humans.has_base_data(), "requires MakeHuman base data")
    def test_rebounder_keeps_the_palm_and_fingers_on_the_ball(self):
        # Each play once broke a different limit.
        cases = (
            (88, 30, "ball held against the stomach"),
            (128, 30, "forearm at its roll limit"),
            (135, 30, "wrist bending fast on a one-handed catch"),
            (98, 60, "fingers leaving the ball on the release sample"),
        )
        with TemporaryDirectory() as root:
            model, _ = humans.make_variant("test", muscle=.70, height=1.,
                                           race={"african": 1., "asian": 0., "caucasian": 0.}, out_dir=root)
            for seed, fps, reason in cases:
                with self.subTest(seed=seed, fps=fps, reason=reason):
                    self.check_grip("halfcourt", model, fps, seed)

    def test_release_sample_stays_gripped_only_while_the_hand_touches(self):
        radius = .12
        ball = np.zeros((6, 3))
        hand = np.zeros((6, 3))
        hand[:, 0] = [.12, .12, .17, .12, .12, .12]
        owned = np.array([False, True, True, False, False, False])
        segment = np.zeros(6)
        np.testing.assert_array_equal(rp._gripping(hand, ball, radius, owned, segment), [0, 1, 1, 1, 0, 0])
        away = hand.copy()
        away[3, 0] = .14
        np.testing.assert_array_equal(rp._gripping(away, ball, radius, owned, segment), [0, 1, 1, 0, 0, 0])
        segment[3:] = 1
        np.testing.assert_array_equal(rp._gripping(hand, ball, radius, owned, segment), [0, 1, 1, 0, 0, 0])

    def test_orbiting_a_grip_faces_the_ball_without_changing_its_distance(self):
        forward, palm = np.eye(3)[:2]
        ball = np.zeros((3, 3))
        angle = np.radians([20., 70., 70.])
        # Place the palm centre 14 cm out, turned away by each angle.
        centre = -.14 * np.column_stack((np.sin(angle), np.cos(angle), np.zeros(3)))
        wrist = centre - .07 * forward
        start = wrist.copy()
        axes = np.tile(forward, (3, 1)), np.tile(palm, (3, 1))
        self.assertTrue(_orbit_grip(wrist, ball, *axes, np.array([True, True, False])))
        np.testing.assert_array_equal(wrist[[0, 2]], start[[0, 2]])
        moved = wrist[1] + .07 * forward
        self.assertAlmostEqual(norm(moved), .14)
        self.assertAlmostEqual(np.degrees(np.arccos(-moved @ palm / .14)), 30.)
        self.assertFalse(_orbit_grip(wrist, ball, *axes, np.array([True, True, False])))

    def check_grip(self, start, model, fps=30, seed=None):
        halfcourt = start == "halfcourt"
        # Without the final elbow swivel, the forearm of the rebounder at
        # seed 324 rolls past -150 degrees at both frame rates.
        seed = seed or (324 if halfcourt else 1)
        replay = simulate(start=start, seed=seed, duration=6. if halfcourt else 3.,
                          warmup=.6, hand="right")
        actor = rebound(replay)[0] if halfcourt else 0
        height = replay.actors[actor]["height"]
        court = get_court("nba")
        stride = HZ // fps
        joints = replay.joints[::stride, actor].astype(float)
        ball = replay.ball[::stride].astype(float)
        possession = replay.owner[::stride] == actor
        events = [{"frame": round(e["tick"]/stride), "type": "shot"} for e in replay.events
                  if e["actor"] == actor and e["type"] == "release"]
        with np.load(model) as data:
            arm, rest, mesh = load_rig(data, height)
        sol = rp.solve_pose(rest, joints, J)
        curves = rp._pose_hands(arm, sol, rest, joints, J, ball, events, fps, None,
                                court.ball_radius, mesh, possession, height)
        bones = arm.data.bones
        for i, side in enumerate("lr"):
            R, wrist, _ = sol["hand_"+side]
            _, shoulder, elbow = sol["upperarm_"+side]
            across = bones["index_01_"+side].head_local - bones["pinky_01_"+side].head_local
            forward = bones["middle_01_"+side].head_local - rest["hand_"+side][1]
            D = R @ rest["hand_"+side][0].T
            roll, bend, axis = rp._forearm_twist(D, unit(across), shoulder, elbow, wrist, 2*i-1)
            wrist_angle = np.arccos(np.clip(np.sum(axis * (D @ unit(forward)), axis=1), -1., 1.))
            self.assertLess(np.degrees(bend).max(), 150.)
            self.assertLess(np.degrees(wrist_angle).max(), 55.)
            self.assertGreaterEqual(np.degrees(roll).min(), -80.)
            self.assertLessEqual(np.degrees(roll).max(), 85.)
            frames = np.flatnonzero(replay.hands[::stride, actor, i])
            self.assertTrue(len(frames))
            # Contact alone could be made with the back of the hand.
            normal = unit(np.cross(forward, across))
            if normal @ (bones["thumb_01_"+side].head_local - rest["hand_"+side][1]) < 0:
                normal = -normal
            toward = unit(ball-wrist-.07*(D @ unit(forward)))
            facing = np.sum((D @ normal)*toward, axis=1)
            self.assertGreater(facing[frames].min(), np.cos(np.radians(57)))
            # Measure wrist travel relative to the moving forearm. Rotation
            # matrices remove the quaternion sign ambiguity between keys.
            forearm = sol["lowerarm_"+side][0]
            local = forearm.transpose(0, 2, 1) @ R
            cosine = .5*(np.sum(local[1:]*local[:-1], axis=(1, 2))-1.)
            self.assertGreater(cosine.min(), np.cos(np.radians(45)))
            tf = rp._hand_transforms(R, rest, side, bones, curves, frames)
            skin = rp._skin(mesh, tf) + wrist[frames, None]
            gap = norm(skin - ball[frames, None]).min(axis=1) - court.ball_radius
            self.assertLess(abs(gap).max(), .003)
