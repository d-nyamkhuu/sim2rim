"""The stand label describes locomotion, not a command to freeze all joints."""
import unittest

import numpy as np

from sim2rim.bridge import simulate
from sim2rim.engine.timeline import HZ
from tools.motion_inventory import measure


class MotionInventory(unittest.TestCase):
    def test_idle_label_stays_while_breathing_or_frozen(self):
        result = simulate(start="free_throw", fps=HZ, seed=1, duration=.5)
        for frame in result["frames"]:
            self.assertEqual(frame["action"][0], "hold")
            self.assertIn("idle", frame["action"])
        live = measure(result)
        idle = live["by_action"]["stand"]
        self.assertGreater(idle["actor_ticks"], HZ)
        self.assertLess(idle["stationary_pose_ticks"], .1*idle["actor_ticks"])
        self.assertGreater(live["by_action"]["hold"]["palm_landmark_error_m"]["n"], 0)
        for frame in result["frames"]:
            frame["joints"] = result["frames"][0]["joints"].copy()
        frozen = measure(result)["by_action"]["stand"]
        self.assertEqual(frozen["actor_ticks"], idle["actor_ticks"])
        self.assertGreater(frozen["stationary_pose_ticks"], .9*idle["actor_ticks"])

    def test_cuts_do_not_count_as_joint_velocity_spikes(self):
        r = simulate(start="halfcourt", fps=HZ, seed=4, duration=.5)
        frames = r["frames"]
        original = measure(r)
        for f in frames[20:]:
            f["joints"] += [100., -20., 0.]
        self.assertGreater(measure(r)["overall"]["speed_mps"]["max"], 1000.)
        frames[20]["cut"] = True
        edited = measure(r)
        for key in ("speed_mps", "velocity_change_mps"):
            self.assertLessEqual(edited["overall"][key]["max"], original["overall"][key]["max"]+.01)
        self.assertTrue(np.isfinite(edited["peaks"]["speed"]["mps"]))

    def test_recovery_swing_and_reversal_are_not_single_tick_snaps(self):
        from sim2rim.engine.timeline import J
        # Stepback recovery used to put the heel through a complete stride
        # in two ticks. The reverse-layup defender abruptly changed the arm
        # swing amplitude while turning through zero forward speed.
        for start, who, tick, joint in (("stepback_three", 0, 232, "r_toe"),
                                         ("reverse_layup", 3, 519, "l_hand")):
            with self.subTest(start=start):
                clip = simulate(start=start, seed=1, fps=HZ, duration=6.)
                frames = clip["frames"][tick-8:tick+8]
                track = [f["joints"][who, J[joint]] for f in frames]
                self.assertLess(np.linalg.norm(np.diff(track, axis=0), axis=1).max()*HZ, 16.)

    def test_braking_into_a_jump_and_exit_do_not_drag_a_planted_shoe(self):
        for start, outcomes in (("halfcourt", ["alley_oop"]), ("transition", None)):
            with self.subTest(start=start):
                r = simulate(start=start, outcomes=outcomes, seed=1, fps=HZ, duration=6.)
                peak = measure(r)["overall"]["grounded_slide_mps"]["max"]
                self.assertLess(peak, .10)

    def test_short_reversal_and_gather_limit_limb_speed(self):
        for start in ("outlet_break", "double_dribble"):
            r = simulate(start=start, seed=1, fps=HZ, duration=6.)
            self.assertLess(measure(r)["peaks"]["speed"]["mps"], 21.)

    def test_dribbles_clear_stride_and_defender_at_floor_impact(self):
        from sim2rim.engine.timeline import J
        for start, outcome, actor, tick in (("halfcourt", "steal_pass", 1, 177),
                                            ("transition", None, 0, 285),
                                            ("transition", None, 0, 345),
                                            ("onehand_dunk", None, 1, 96),
                                            ("fullcourt_press", None, 4, 561)):
            with self.subTest(start=start, tick=tick):
                clip = simulate(start=start, outcomes=outcome, seed=1, fps=HZ, duration=6.)
                frames = clip["frames"][tick-10:tick+10]
                p = np.stack([f["joints"][actor] for f in frames])
                ball = np.stack([f["ball_pos"] for f in frames])
                for a, b, z in (("r_ankle", "r_knee", 0.), ("r_heel", "r_toe", .05)):
                    axis = p[:, J[b]]-p[:, J[a]]
                    delta = ball-p[:, J[a]]-[0., 0., z]
                    u = np.clip((axis*delta).sum(1)/(axis*axis).sum(1), 0., 1.)
                    separation = np.linalg.norm(delta-u[:, None]*axis, axis=1)
                    self.assertGreater(separation.min(), .19)

    def test_spin_and_behind_back_clear_the_stride_on_both_hands(self):
        for start in ("spin_move", "behind_back_drive"):
            for hand in ("left", "right"):
                with self.subTest(start=start, hand=hand):
                    clip = simulate(start=start, seed=1, fps=HZ, duration=6., hand=hand)
                    clip["frames"] = clip["frames"][:128]
                    audit = measure(clip)["overall"]
                    self.assertGreater(audit["ball_to_shin_or_shoe_axis_m"]["min"], .18)
                    self.assertLess(audit["palm_landmark_error_m"]["max"], .04)
                    self.assertLess(audit["speed_mps"]["max"], 21.)
                    releases = [e["tick"] for e in clip["events"] if e["type"] == "dribble_start"]
                    primary = int(hand == "right")
                    for i in range(2):
                        hands = clip["frames"][releases[i]]["hand_contact"][0]
                        active = primary if i == 0 or start == "spin_move" else 1-primary
                        self.assertTrue(hands[active])

    def test_behind_back_tuck_reaches_around_the_hip_without_an_elbow_snap(self):
        from sim2rim.engine.rules import simulate as native
        from sim2rim.engine.timeline import J
        for hand in ("left", "right"):
            with self.subTest(hand=hand):
                r = native(seed=1, start="behind_back_drive", hand=hand, duration=2., warmup=.6)
                stop = next(e["tick"] for e in r.events if e["type"] == "dribble") + 1
                arm = r.joints[:stop, 0]
                sh, el, wr, palm = (arm[:, J[hand[0]+"_"+part]]
                                    for part in ("shoulder", "elbow", "wrist", "hand"))
                self.assertTrue(r.hands[:stop, 0, int(hand == "right")].all())
                radial = palm-r.ball[:stop]
                gap = np.linalg.norm(radial, axis=1)
                np.testing.assert_allclose(gap, r.meta["ball_radius"], atol=1e-6)
                # Check the opening tick too, when the grip turns from
                # the top of the ball towards the behind-the-back push.
                self.assertLess(np.linalg.norm(np.diff(radial, axis=0), axis=1).max(), .015)
                for point in (el, wr, palm):
                    speed = np.linalg.norm(np.diff(point-sh, axis=0), axis=1)*HZ
                    self.assertLess(speed.max(), 9.)
                self.assertLess((el-sh)[:, 2].max(), .10)

    def test_behind_back_gather_clears_the_chest(self):
        from sim2rim.engine.rules import simulate as native
        from sim2rim.engine.timeline import J
        for hand in ("left", "right"):
            with self.subTest(hand=hand):
                r = native(seed=1, start="behind_back_drive", hand=hand, duration=2., warmup=.6)
                tick = next(e["tick"] for e in r.events if e["type"] == "gather")
                self.assertTrue(r.hands[tick+1, 0].all())
                j = r.joints[tick-12:tick+13, 0]
                root = j[:, J["pelvis"]]
                spine = j[:, J["neck"]] - root
                spine /= np.linalg.norm(spine, axis=1, keepdims=True)
                elbow = j[:, J[hand[0]+"_elbow"]] - root
                wrist = j[:, J[hand[0]+"_wrist"]] - root
                for fraction in (0., .25, .5, .75, 1.):
                    point = elbow + fraction*(wrist-elbow)
                    radius = np.linalg.norm(np.cross(point, spine), axis=1)
                    self.assertGreater(radius.min(), .09*r.actors[0]["height"])

    def test_reaimed_dribble_metadata_reproduces_flight(self):
        from sim2rim.engine import physics
        from sim2rim.engine.game import Game
        game = Game("live", 1, 2., 1., "right", "man", "nba")
        game.drive(np.array([12., -2.]), cycles=4)
        replay = game.replay()
        np.testing.assert_array_equal(game.replay().ball, replay.ball)
        self.assertEqual(game.replay().events, replay.events)
        self.assertGreater(abs(game.ball[:len(replay)]-replay.ball).max(), .01)
        changed = np.flatnonzero(np.linalg.norm(replay.ball-game.ball[:len(replay)], axis=1) > .01)
        start, send, _, _, _ = next(d for d in game.dribbles if d[0] < changed[0] < d[2])
        for crop in (start+10, send+8):
            game.end = crop
            np.testing.assert_allclose(game.replay().ball, replay.ball[:crop+1], atol=1e-6)
        for release in (e for e in replay.events if e["type"] == "dribble"):
            t = release["tick"]
            n = min(47, len(replay)-t-1)
            trace = physics.flight(replay.ball[t], release["velocity"], n)
            np.testing.assert_allclose(trace.positions, replay.ball[t:t+n+1], atol=1e-6)
            for event in trace.events:
                contact = next(e for e in replay.events if e["tick"] == t+event["tick"] and e["type"] == "bounce")
                self.assertAlmostEqual(contact["contact_tick"], event["contact_tick"]+t)
                for field in ("position", "velocity", "spin_delta"):
                    np.testing.assert_allclose(contact[field], event[field], atol=1e-6)

    def test_receive_and_pivot_leads_the_return_past_the_turning_thigh(self):
        from sim2rim.engine.timeline import J
        clip = simulate(start="running_bank", seed=1, fps=HZ, duration=6.)
        # The first pass after the score arrives overhead. Check the initial
        # tuck against the face and the rising bounce against the thigh.
        clip["frames"] = clip["frames"][648:715]
        report = measure(clip)["overall"]
        self.assertGreater(report["ball_to_head_center_m"]["min"], .24)
        self.assertLess(report["palm_landmark_error_m"]["max"], .01)
        self.assertLess(report["speed_mps"]["max"], 19.)
        p = np.stack([f["joints"][5] for f in clip["frames"]])
        ball = np.stack([f["ball_pos"] for f in clip["frames"]])
        axis = p[:, J["r_hip"]]-p[:, J["r_knee"]]
        delta = ball-p[:, J["r_knee"]]
        u = np.clip((axis*delta).sum(1)/(axis*axis).sum(1), 0., 1.)
        self.assertGreater(np.linalg.norm(delta-u[:, None]*axis, axis=1).min(), .235)

    def test_post_inbound_pivot_protects_the_rising_dribble_from_the_guard(self):
        clip = simulate(start="stepback_three", hand="left", seed=1, fps=HZ, duration=6.2)
        events = clip["events"]
        start = next(e["tick"] for e in events if e["type"] == "hesitation")
        bounce = next(e["tick"] for e in events if e["type"] == "floor_bounce" and e["tick"] > start)
        catch = next(e for e in events if e["type"] == "dribble_end" and e["tick"] > bounce)
        self.assertTrue(clip["frames"][catch["tick"]]["hand_contact"][catch["player"]].any())
        clip["frames"] = clip["frames"][start:catch["tick"]+1]
        metrics = measure(clip)["overall"]
        self.assertGreater(metrics["ball_to_shin_or_shoe_axis_m"]["min"], .19)
        self.assertLess(metrics["palm_landmark_error_m"]["max"], .04)

    def test_turn_direction_keeps_post_catch_bounce_outside_the_legs(self):
        for scene in ("toe_on_line", "free_throw", "make_three", "make_floater", "stepback_three"):
            with self.subTest(scene=scene):
                req = dict(start="halfcourt", outcomes=[scene]) if scene.startswith("make_") else dict(start=scene)
                clip = simulate(**req, seed=1, fps=HZ, duration=6.)
                metrics = measure(clip)["overall"]
                self.assertGreater(metrics["ball_to_shin_or_shoe_axis_m"]["min"], .18)
                self.assertLess(metrics["palm_landmark_error_m"]["max"], .04)
