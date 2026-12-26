"""Officiating decisions must be supported by the exported player and ball data."""

import unittest

import numpy as np

from sim2rim import simulate
from sim2rim.broadcast import display_timeline
from sim2rim.core.skeleton import J
from sim2rim.sim.events import event_selector, matching_event


class Officiating(unittest.TestCase):
    def test_clock_rulings_and_score(self):
        for start in ("buzzer_beater", "shot_clock_violation"):
            with self.subTest(start=start):
                result = simulate(start=start, seed=15, fps=24, duration=3.0)
                fs, es = result["frames"], result["events"]
                horn = next(i for i, f in enumerate(fs) if f["buzzer_remaining"] == 0)
                timeline = display_timeline(result["court"], start, fs, es, 24)
                self.assertGreater(fs[horn - 1]["buzzer_remaining"], 0.0)
                self.assertTrue(all(d["shot_text"] != "0.00" for d in timeline[:horn]))
                self.assertEqual(timeline[horn]["shot_text"], "0.00")
                ruling = matching_event(es, event_selector(start))
                if start == "buzzer_beater":
                    shot = next(e for e in es if e["type"] == "shot")
                    made = next(e for e in es if e["type"] == "made")
                    self.assertGreater(fs[shot["frame"]]["buzzer_remaining"], 0.0)
                    self.assertLess(shot["frame"], horn)
                    self.assertLess(horn, made["frame"])
                    self.assertEqual(fs[horn]["ball_state"], "flight")
                    self.assertEqual(timeline[horn]["clock"], "0.00")
                    self.assertTrue(ruling["attrs"]["released_before_buzzer"])
                    self.assertTrue(0.12 <= ruling["attrs"]["margin_s"] <= 0.28)
                    self.assertEqual(fs[-1]["score"][made["team"]], made["attrs"]["points"])
                else:
                    self.assertEqual(fs[horn]["ball_state"], "held")
                    self.assertEqual(fs[horn]["ball_holder"], ruling["player"])
                    self.assertLessEqual(abs(ruling["frame"] - horn), 1)
                    self.assertFalse(ruling["attrs"]["released_before_buzzer"])
                    self.assertTrue({"whistle", "turnover"} <= {e["type"] for e in es if e["frame"] == ruling["frame"]})
                    self.assertFalse(any(e["type"] in ("made", "shot") for e in es))

    def test_toe_on_line_uses_planted_shoe_and_scores_two(self):
        r = simulate(start="toe_on_line", seed=15, fps=24, duration=3.8)
        catch, shot, made = (next(e for e in r["events"] if e["type"] == t) for t in ("catch", "shot", "made"))
        pid = shot["player"]
        self.assertEqual((catch["player"], made["player"]), (pid, pid))
        self.assertTrue(-0.14 <= shot["attrs"]["foot_to_3pt_line_m"] <= -0.005)
        self.assertEqual((shot["attrs"]["points"], made["attrs"]["points"]), (2, 2))
        plant = next(f for f in reversed(r["frames"][: shot["frame"]]) if not f["airborne"][pid])
        toes = plant["joints"][pid, [J["l_toe"], J["r_toe"]], :2]
        self.assertTrue(any(-0.14 <= r["court"].three_line_distance(t, plant["attack_side"]) <= -0.005 for t in toes))

    def test_goaltending_is_a_descending_contact_and_single_award(self):
        r = simulate(required_event="goaltending", seed=15, fps=24, duration=3.0, max_event_attempts=1)
        es, fs = r["events"], r["frames"]
        call = matching_event(es, event_selector("goaltending"))
        attrs, fi = call["attrs"], call["frame"]
        xyz = np.asarray(attrs["contact_xyz"])
        c = r["court"]
        self.assertLess(attrs["ball_vz"], 0.0)
        self.assertGreater(xyz[2], c.rim_height)
        rim = c.rim_center(fs[fi]["attack_side"])
        self.assertLess(np.linalg.norm(xyz[:2] - rim[:2]), 0.48)
        self.assertLessEqual(attrs["hand_ball_distance"], c.ball_radius + 0.019)
        self.assertLess(fs[fi]["ball_vel"][2], 0.0)
        self.assertGreater(fs[fi]["ball_pos"][2], c.rim_height)
        approach = fs[fi - 1]
        self.assertTrue(approach["airborne"][call["player"]])
        self.assertLess(approach["ball_vel"][2], 0.0)
        self.assertGreater(approach["ball_pos"][2], c.rim_height)
        pad = approach["joints"][call["player"], [J["l_hand"], J["r_hand"]]]
        self.assertLess(np.linalg.norm(pad - approach["ball_pos"], axis=1).min(), 0.20)
        self.assertEqual(
            [e["type"] for e in es if e["type"] in ("whistle", "made", "referee_signal")], ["whistle", "made", "referee_signal"]
        )
        made = next(e for e in es if e["type"] == "made")
        self.assertTrue(made["attrs"]["awarded"])
        self.assertEqual((made["player"], made["attrs"]["points"]), (call["other"], 2))
        self.assertEqual(sum(fs[-1]["score"]), 2)

        self.assertEqual(fs[fi]["action"][call["player"]], "rim_swat")

    def test_exact_swat_contact_on_both_ends(self):
        for side in (-1, 1):
            r = simulate(seed=15, fps=120, duration=2.0, start="goaltending", attack_sign=side)
            call = matching_event(r["events"], event_selector("goaltending"))
            attrs, fi = call["attrs"], call["frame"]
            contact = r["frames"][fi]
            np.testing.assert_allclose(attrs["contact_xyz"], contact["ball_pos"])
            hands = contact["joints"][call["player"], [J["l_hand"], J["r_hand"]]]
            self.assertAlmostEqual(attrs["hand_ball_distance"], np.linalg.norm(hands - contact["ball_pos"], axis=1).min())
            self.assertGreater(side * contact["ball_pos"][0], 10.0)

    def test_screen_gather_lane_and_halfcourt_whistles(self):
        for start, kind in (
            ("moving_screen", "illegal_screen"),
            ("double_dribble", "double_dribble"),
            ("three_seconds", "three_seconds"),
            ("backcourt_violation", "backcourt"),
        ):
            with self.subTest(start=start):
                r = simulate(start=start, seed=15, fps=24, duration=4.0)
                es, fs = r["events"], r["frames"]
                call = matching_event(es, event_selector(start))
                fi, actor = call["frame"], call["player"]
                self.assertEqual([e["attrs"]["kind"] for e in es if e["type"] == "whistle"], [kind])
                self.assertEqual(
                    [e["attrs"]["kind"] for e in es if e["type"] == "turnover"], ["offensive_foul" if start == "moving_screen" else kind]
                )
                self.assertTrue(fs[fi]["dead"])
                if start == "moving_screen":
                    screen = next(e for e in es if e["type"] == "screen")
                    self.assertLess(screen["frame"], fi)
                    self.assertGreater(np.linalg.norm(fs[fi]["pos"][actor] - fs[screen["frame"]]["pos"][actor]), 0.15)
                    self.assertLess(np.linalg.norm(fs[fi]["pos"][actor] - fs[fi]["pos"][call["other"]]), 0.83)
                elif start == "double_dribble":
                    gather = next(e["frame"] for e in es if e["type"] == "dribble_end")
                    self.assertTrue(0.4 <= (fi - gather) / 24 <= 0.5)
                    self.assertTrue(all(f["action"][actor] == "hold" for f in fs[gather + 1 : fi]))
                    self.assertEqual([fs[gather - 1]["ball_state"], fs[fi]["ball_state"]], ["dribble"] * 2)
                elif start == "three_seconds":
                    c = r["court"]
                    for f in fs[fi - 72 : fi + 1]:
                        x, y = f["pos"][actor]
                        self.assertTrue(0 < c.half_length - x * f["attack_side"] < c.ft_line_from_baseline)
                        self.assertLess(abs(y), c.lane_width / 2)
                        self.assertGreater(c.half_length - f["ball_pos"][0] * f["attack_side"], c.ft_line_from_baseline)
                else:
                    x = np.array([f["pos"][actor, 0] * f["attack_side"] for f in fs[: fi + 1]])
                    self.assertLess(x[0], 0.0)
                    self.assertGreater(x.max(), 1.0)
                    self.assertLess(x[-1], 0.0)
                    self.assertLess(fs[fi]["ball_pos"][0] * fs[fi]["attack_side"], 0.0)
                    self.assertTrue(all(f["ball_holder"] == actor for f in fs[: fi + 1]))
