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
