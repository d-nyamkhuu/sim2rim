"""Officiating decisions must be supported by the exported player and ball data."""

import unittest

import numpy as np

from sim2rim import simulate
from sim2rim.broadcast import display_timeline
from sim2rim.core.skeleton import J
from sim2rim.export.master import ACTION_MAP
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
                    self.assertTrue(shot["attrs"]["released_before_buzzer"])
                    self.assertEqual(ruling["player"], shot["player"])
                    self.assertEqual(ruling["attrs"]["points"], made["attrs"]["points"])
                    self.assertEqual(shot["attrs"]["buzzer_remaining"], ruling["attrs"]["margin_s"])
                    self.assertIn("period_end", [e["type"] for e in es])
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
        call = next(e for e in r["events"] if e["type"] == "toe_on_line")
        self.assertAlmostEqual(call["attrs"]["foot_to_3pt_line_m"], shot["attrs"]["foot_to_3pt_line_m"], places=5)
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
                    self.assertEqual(screen["attrs"]["end_tick"], call["tick"])
                    self.assertGreater(np.linalg.norm(fs[fi]["pos"][actor] - fs[screen["frame"]]["pos"][actor]), 0.15)
                    self.assertLess(np.linalg.norm(fs[fi]["pos"][actor] - fs[fi]["pos"][call["other"]]), 0.83)
                elif start == "double_dribble":
                    gather = next(e["frame"] for e in es if e["type"] == "dribble_end")
                    self.assertTrue(0.4 <= (fi - gather) / 24 <= 0.5)
                    grip = next(e for e in es if e["type"] == "gather")
                    self.assertLessEqual(abs(grip["frame"] - gather), 1)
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

    def test_charge_fall_floor_slide_recovery_and_joint_limits(self):
        r = simulate(start="tov_charge", seed=15, fps=24, duration=5.4)
        fs = r["frames"]
        call = matching_event(r["events"], event_selector("tov_charge"))
        driver, defender = call["player"], call["other"]
        turnover = next(e for e in r["events"] if e["type"] == "turnover")
        self.assertEqual(turnover["attrs"]["kind"], "offensive_foul")
        action = next(e for e in r["events"] if e["attrs"].get("kind") == "charge_fall")
        self.assertEqual((action["player"], action["other"], action["frame"]), (defender, driver, call["frame"]))
        actions = np.array([f["action"] for f in fs])
        joints = np.stack([f["joints"] for f in fs])
        self.assertGreaterEqual(joints[:, :, J["pelvis"], 2][actions != "charge_fall"].min(), 0.60)
        fall = np.flatnonzero(actions[:, defender] == "charge_fall")
        self.assertLessEqual(abs(fall[0] - call["frame"]), 1)
        self.assertEqual(len(fall), fall[-1] - fall[0] + 1)
        pose = joints[fall, defender]
        pelvis = pose[:, J["pelvis"]]
        self.assertTrue(0.14 <= pelvis[:, 2].min() < 0.45)
        self.assertGreater(pelvis[-1, 2], 0.85)
        self.assertGreaterEqual(pose[..., 2].min(), 0.0)
        away = pelvis[0, :2] - fs[fall[0]]["pos"][driver]
        displacement = (pelvis[:, :2] - pelvis[0, :2]) @ (away / np.linalg.norm(away))
        self.assertTrue(0.60 <= displacement[-1] <= 0.90)
        self.assertLess(np.abs(np.diff(displacement)).max(), 0.09)
        delta = np.diff(joints[fall[0] - 1 : fall[-1] + 2, defender], axis=0)
        self.assertLess(np.linalg.norm(delta[:, J["head"]], axis=-1).max(), 0.22)
        self.assertLess(np.linalg.norm(delta[:, [J["l_hand"], J["r_hand"]]], axis=-1).max(), 0.38)
        for side in ("l", "r"):
            sh, el, wr, heel, toe = [pose[:, J[side + "_" + j]] for j in ("shoulder", "elbow", "wrist", "heel", "toe")]
            foot = toe - heel
            yaw = np.array([fs[i]["yaw"][defender] for i in fall])
            twist = (np.arctan2(foot[:, 1], foot[:, 0]) - yaw + np.pi) % (2 * np.pi) - np.pi
            self.assertLessEqual(np.degrees(abs(twist)).max(), 45.0)
            a, b = sh - el, wr - el
            cos = (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))
            self.assertLessEqual(np.degrees(np.arccos(cos.min())), 172.0)
        self.assertEqual(ACTION_MAP["charge_fall"], "defend")

    def test_count_and_made_three_gestures(self):
        from sim2rim.engine.rules import simulate as native

        for kind, cause in (("ref_count", "inbound"), ("ref_three", "score")):
            r = native(duration=3.0, seed=15, require_event="referee_signal:" + kind, max_event_attempts=1)
            event = next(e for e in r.events if e.get("kind") == kind)
            trigger = next(e for e in r.events if e["type"] == cause)
            self.assertEqual(event[cause + "_tick"], trigger["tick"])
            who, tick = event["actor"], event["tick"]
            self.assertGreaterEqual(who, 10)
            self.assertFalse(r.hands[tick, who].any())
            points = r.joints[tick, who]
            if cause == "score":
                self.assertEqual(trigger["points"], 3)
                for side in ("l", "r"):
                    self.assertGreater(points[J[side + "_hand"], 2], points[J["head"], 2])
            else:
                throw = next(e for e in r.events if e["type"] == "pass")
                self.assertLessEqual(tick, throw["tick"])
                self.assertGreater(np.linalg.norm(points[J["r_hand"]] - points[J["r_shoulder"]]), 0.5)

    def test_contact_actions_survive_hand_retargeting(self):
        from sim2rim.bridge import sample
        from sim2rim.engine.rules import simulate as native
        from sim2rim.engine.timeline import J as joints

        r = native(start="inbound", seed=15, duration=3.0)
        baseline = sample(r, 30)
        count = next(e for e in baseline["events"] if e["attrs"].get("kind") == "ref_count")
        who = count["player"]
        for frame in baseline["frames"]:
            within = count["attrs"]["begin_tick"] <= frame["t"] * 120 <= count["attrs"]["end_tick"]
            self.assertEqual(frame["action"][who] == "ref_count", within)
        r.joints[:, :, [joints["l_hand"], joints["r_hand"]], 2] += 0.3
        fitted = sample(r, 30)
        self.assertEqual([f["action"] for f in baseline["frames"]], [f["action"] for f in fitted["frames"]])

    def test_huddle_rest_is_grounded_and_reaches_each_knee(self):
        self.assertEqual(ACTION_MAP["hands_on_knees"], "rest")
        for start in ("timeout", "break"):
            result = simulate(seed=15, duration=7.0, fps=24, start=start)
            rests = [e for e in result["events"] if e["attrs"].get("kind") == "hands_on_knees"]
            self.assertEqual({e["team"] for e in rests}, {0, 1})
            for e in rests:
                actor = e["player"]
                frame = result["frames"][round((e["tick"] + e["attrs"]["end_tick"]) / 10)]
                self.assertEqual(frame["action"][actor], "hands_on_knees")
                self.assertFalse(frame["airborne"][actor])
                self.assertTrue(frame["paused"])
                p = frame["joints"][actor]
                for side in ("l", "r"):
                    self.assertLess(np.linalg.norm(p[J[side + "_hand"]] - p[J[side + "_knee"]]), 0.15)

    def test_action_and_offensive_foul_selection(self):
        for request in ("action:hands_on_knees", "action:charge_fall", "turnover:offensive_foul"):
            r = simulate(seed=15, duration=3.0, fps=24, required_event=request, max_event_attempts=1)
            e = matching_event(r["events"], event_selector(request))
            self.assertTrue(e["observed"])
            if request.startswith("action:"):
                self.assertEqual(r["frames"][e["frame"]]["action"][e["player"]], e["attrs"]["kind"])

    def test_official_signals_stay_on_the_exported_crew(self):
        from sim2rim.engine.rules import simulate as native

        for name in ("ref_three", "ref_count", "ref_charge"):
            r = native(seed=15, require_event="referee_signal:" + name, duration=3.0, n_refs=1)
            signal = next(e for e in r.events if e.get("kind") == name)
            self.assertEqual(signal["actor"], 10)
            if name == "ref_charge":
                whistle = next(e for e in r.events if e["type"] == "whistle")
                self.assertEqual(whistle["actor"], signal["actor"])
        r = native(seed=15, start="inbound", duration=3.0, n_refs=0)
        self.assertNotIn("referee_signal", [e["type"] for e in r.events])

    def test_recovery_steps_do_not_drag_a_planted_heel(self):
        from sim2rim.engine.rules import simulate as native
        from sim2rim.engine.timeline import J as joints

        r = native(seed=1, start="tov_charge", duration=5.0)
        e = next(e for e in r.events if e.get("kind") == "charge_fall")
        span = slice(e["tick"], e["end_tick"] + 1)
        who = e["actor"]
        support = r.feet[span, who]
        self.assertTrue(support.any(axis=1).all())
        self.assertTrue((~support).any(axis=0).all())
        heels = r.joints[span, who][:, [joints["l_heel"], joints["r_heel"]]]
        planted = support & (heels[..., 2] < 0.025)
        speed = 120.0 * np.linalg.norm(np.diff(heels[..., :2], axis=0), axis=2)
        self.assertLess(speed[planted[:-1] & planted[1:]].max(), 0.04)
