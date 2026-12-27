import unittest

import numpy as np

from sim2rim.engine.game import Game
from sim2rim.engine.rules import EventSearchError, simulate
from sim2rim.engine.whistles import opening


def trial(reason):
    g = Game("live", 1, 9.0, 1.0, "right", "man", "nba")
    opening(g, "halfcourt", reason)
    return g


class Plays(unittest.TestCase):
    def test_interception(self):
        for reason in ("steal_dribble", "steal_pass", "deflection"):
            g = trial(reason)
            e = next(e for e in g.events if e.get("outcome") == reason)
            k = e["tick"]
            self.assertTrue(g.hands[k, e["actor"]].any())
            if reason == "deflection":
                self.assertEqual(g.possession, 0)
                self.assertEqual(g.owner[k], -1)
                self.assertEqual(g.handler, 2)
            else:
                self.assertEqual(g.handler, 1)
                self.assertEqual(g.possession, 1)
                self.assertEqual(g.owner[k - 1], 0 if reason == "steal_dribble" else -1)
                self.assertEqual(g.owner[k], 1)

    def test_calls_change_possession(self):
        for reason in (
            "tov_travel",
            "moving_screen",
            "tov_charge",
            "shot_clock_violation",
            "tov_bad_pass_oob",
            "tov_step_out",
            "double_dribble",
            "three_seconds",
            "backcourt_violation",
        ):
            with self.subTest(reason=reason):
                g = trial(reason)
                call = next(e for e in g.events if e["type"] == "whistle")
                self.assertEqual(call["kind"], reason)
                self.assertEqual(g.handler % 2, 1)
                self.assertEqual(g.possession, 1)
                self.assertEqual(g.shot_clock, 24.0)
                self.assertAlmostEqual(g.game_clock, 720.0 - call["tick"] / 120)
                self.assertIn("inbound", [e["type"] for e in g.events])

    def test_bonus(self):
        for reason, count in (("foul_shooting", 2), ("and_one", 1), ("foul_reach", 0)):
            g = trial(reason)
            attempts = [e["attempts"] for e in g.events if e["type"] == "award"]
            self.assertEqual(sum(attempts), count)
            self.assertEqual(g.possession, int(count > 0 and g.handler % 2 == 1))
            self.assertEqual(
                g.score[0],
                (2 if reason == "and_one" else 0)
                + sum(
                    e["type"] == "score" and e["kind"] == "free_throw" for e in g.events
                ),
            )

    def test_official_points(self):
        for reason, points in (
            ("buzzer_beater", 3),
            ("toe_on_line", 2),
            ("goaltending", 2),
        ):
            r = simulate(reason, duration=3.0, require_event=reason)
            self.assertEqual(r.meta["score"], [points, 0])
            if reason == "goaltending":
                tip = next(e for e in r.events if e["type"] == "tip")
                k = tip["tick"]
                self.assertGreater(r.ball[k - 1, 2], r.ball[k, 2])
                self.assertTrue(r.hands[k, 1].any())

    def test_cropped_event_exhaustion(self):
        with self.assertRaises(EventSearchError) as e:
            simulate(
                "three_seconds",
                duration=1.0,
                require_event="three_seconds",
                max_event_attempts=2,
            )
        self.assertEqual(len(e.exception.attempts), 2)
        r = simulate(
            "inbound", duration=2.0, require_event="pass:bounce", max_event_attempts=1
        )
        self.assertTrue(any(e["type"] == "bounce" for e in r.events))
        self.assertTrue(np.any(r.owner == -1))

    def test_steals_charge_the_player_who_lost_the_ball(self):
        from sim2rim import simulate as sample

        for outcome, kind in (("steal_pass", "steal_pass"), ("steal_dribble", "lost_ball"), ("deflection", None)):
            with self.subTest(outcome=outcome):
                events = sample(seed=1, start="halfcourt", outcomes=[outcome], duration=4, fps=24)["events"]
                first = [e for e in events if e["type"] in ("steal", "turnover")][:2]
                if kind is None:
                    self.assertFalse([e for e in first if e["tick"] < 240])
                    continue
                steal, turnover = first
                self.assertEqual((steal["type"], turnover["type"]), ("steal", "turnover"))
                self.assertEqual(turnover["attrs"]["kind"], kind)
                self.assertEqual((turnover["tick"], turnover["player"]), (steal["tick"], steal["other"]))
                self.assertNotEqual(turnover["team"], steal["team"])

    def test_live_ball_audit(self):
        from sim2rim.engine.diagnostics import audit

        for outcome in ("steal_pass", "steal_dribble", "deflection"):
            replay = simulate(outcomes=outcome, duration=2.0)
            result = audit(replay)
            self.assertEqual(result["ownership_flags"], [])
            self.assertEqual(result["flight_delta_mps"]["over_005_mps_ticks"], [])
            # Losing a catch record must not be masked by the steal record.
            replay.events = [e for e in replay.events if e["type"] != "catch"]
            self.assertTrue(audit(replay)["ownership_flags"])

    def test_mirrored_inbound_and_line_ruling(self):
        r = simulate(
            "inbound", seed=13, pace=1.5, court="fiba", hand="left", duration=1.0
        )
        self.assertLess(r.joints[0, 0, 0, 1], -7.5)
        self.assertIn("bounce", [e["type"] for e in r.events])
        shot = simulate("toe_on_line", duration=2.5)
        release, score = [e for e in shot.events if e["type"] in ("release", "score")]
        self.assertEqual(release["kind"], "jumper")
        self.assertEqual(score["outcome"], "make_jumper")

    def test_foul_signal_uses_a_free_arm(self):
        from sim2rim.engine.diagnostics import audit
        from sim2rim.engine.timeline import J

        play = simulate(
            outcomes="foul_reach", require_event="referee_signal:ref_foul", duration=2.0
        )
        e = next(e for e in play.events if e["type"] == "referee_signal")
        t, who = e["tick"], e["actor"]
        self.assertFalse(play.hands[t, who].any())
        self.assertGreater(
            play.joints[t, who, J["r_hand"], 2], play.joints[t, who, J["head"], 2]
        )
        self.assertEqual(audit(play)["length_flags_per_actor_second"], 0.0)
