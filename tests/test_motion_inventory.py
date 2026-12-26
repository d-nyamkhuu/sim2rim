"""The stand label describes locomotion, not a command to freeze all joints."""
import unittest

import numpy as np

from rim.timeline import HZ
from sim2rim.bridge import simulate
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
        from rim.timeline import J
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
