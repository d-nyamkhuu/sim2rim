import unittest

import numpy as np

from sim2rim.engine.game import Game
from sim2rim.engine.moves import EVENTS, opening
from sim2rim.engine.timeline import HZ


class MoveTests(unittest.TestCase):
    def move(self, event, hand="right"):
        game = Game("live", 1, 4., 1., hand, "man", "nba")
        opening(game, event)
        return game

    def test_openings_are_continuous(self):
        for name in EVENTS:
            for hand in ("left", "right"):
                with self.subTest(name=name, hand=hand):
                    g = self.move(name, hand)
                    xy = g.floor.xy[:g.t+1, :10]
                    i, j = np.triu_indices(10, 1)
                    self.assertGreater(np.linalg.norm(xy[:, i]-xy[:, j], axis=2).min(), .7)
                    self.assertLess(np.linalg.norm(np.diff(xy, axis=0), axis=2).max()*HZ, 7.)
                    self.assertGreaterEqual(g.ball[:g.t+1, 2].min(), .12)

    def test_crossover_bounces_to_opposite_hand(self):
        for hand in ("left", "right"):
            g = self.move("crossover", hand)
            e = next(e for e in g.events if e["type"] == "crossover")
            a, b = e["tick"], e["receive"]
            self.assertTrue(g.hands[a, 0, int(hand == "right")])
            self.assertTrue(g.hands[b, 0, int(hand != "right")])
            self.assertLess(g.ball[a:b, 2].min(), .16)
            self.assertFalse(g.hands[a+1:b].any())

    def test_hesitation_slows_then_bursts(self):
        g = self.move("hesitation")
        e = next(e for e in g.events if e["type"] == "hesitation")
        speed = np.linalg.norm(np.diff(g.floor.xy[:g.t+1, 0], axis=0), axis=1)*HZ
        self.assertLess(speed[e["tick"]:e["end"]].max(), .6)
        self.assertGreater(speed[e["end"]:].max(), 2.)

    def test_skip_crosses_after_double_team(self):
        g = self.move("pass:skip")
        double = next(e for e in g.events if e["type"] == "double_team")
        xy = g.floor.xy[double["tick"]]
        for guard in (double["actor"], double["other"]):
            self.assertLess(np.linalg.norm(xy[guard]-xy[double["target"]]), 1.5)
        e = next(e for e in g.events if e.get("kind") == "skip")
        self.assertGreater(e["tick"], double["tick"])
        self.assertGreater(abs(g.ball[e["tick"], 1]-g.ball[g.t, 1]), 8.)
        self.assertEqual(g.handler, e["target"])

    def test_help_stays_through_skip_release_at_both_pace_limits(self):
        for pace in (.6, 1.8):
            for defense in ("man", "zone_32"):
                g = Game("live", 7, 4., pace, "left", defense, "nba")
                opening(g, "pass:skip")
                join = next(e["tick"] for e in g.events if e["type"] == "double_team")
                send = next(e["tick"] for e in g.events if e.get("kind") == "skip")
                xy = g.floor.xy[join:send+1]
                gaps = np.linalg.norm(xy[:, [3, 9]] - xy[:, 8:9], axis=2)
                self.assertLess(gaps.max(), 1.5)
                self.assertGreater(gaps.min(), .7)
                self.assertGreater(abs(g.ball[send, 1]-g.ball[g.t, 1]), 8.)

    def test_roller_reaches_receiving_spot_on_pass_release(self):
        for pace in (.6, 1.8):
            g = Game("live", 7, 4., pace, "right", "man", "nba")
            opening(g, "roll")
            send = next(e["tick"] for e in g.events if e["type"] == "pass")
            np.testing.assert_allclose(g.floor.xy[send, 8], [10., .86])

    def test_horns_cut_preserves_facing_at_both_catches(self):
        from sim2rim.engine.rules import simulate
        r = simulate("horns_split", 1, duration=6., outcomes=["make_layup"])
        speed = np.linalg.norm(np.diff(r.joints, axis=0), axis=-1)*HZ
        for event in r.events:
            if event["type"] == "catch" and event["tick"] < 300:
                tick = event["tick"]
                self.assertLess(speed[tick-1, [0, 6]].max(), 13.)
        self.assertLess(speed[:, [0, 6]].max(), 20.)

    def test_pick_does_not_switch_back_at_same_tick(self):
        from sim2rim.engine.rules import simulate
        r = simulate("pnr", duration=1.2, defense="switch", require_event="switch")
        exchanges = [e for e in r.events if e["type"] == "switch"]
        self.assertEqual(len(exchanges), 1)
        self.assertEqual(exchanges[0]["target"], 8)
        self.assertEqual(exchanges[0]["other_target"], 0)

    def pick(self, defense, seed, pace=1., hand="right"):
        g = Game("live", seed, 4., pace, hand, defense, "nba")
        opening(g, "roll")
        return g, next(e for e in g.events if e["type"] == "screen")

    def test_big_plays_the_named_pick_coverage(self):
        seen = {}
        for seed in range(1, 13):
            for pace in (.6, 1., 1.8):
                g, screen = self.pick("man", seed, pace, "left" if seed % 2 else "right")
                name, t = screen["pnr_coverage"], screen["tick"]
                with self.subTest(seed=seed, pace=pace, coverage=name):
                    xy = g.floor.xy[:g.t+1, :10]
                    hoop = g.rim()[:2]
                    # Deeper than the screener by this many metres at the pick.
                    depth = np.linalg.norm(xy[t, 8]-hoop)-np.linalg.norm(xy[t, 9]-hoop)
                    ahead = np.linalg.norm(xy[t:t+120, 9]-xy[t:t+120, 0], axis=1).min()
                    swapped = [e for e in g.events if e["type"] == "switch"]
                    if name == "drop":
                        self.assertGreater(depth, 2.8)
                        self.assertGreater(ahead, 2.5)
                    elif name == "hedge":
                        self.assertLess(depth, 2.)
                        self.assertLess(ahead, 2.1)
                    self.assertEqual(len(swapped), int(name == "switch"))
                    self.assertEqual(list(g.floor.marks), [4, 1, 2, 3, 0] if name == "switch" else [0, 1, 2, 3, 4])
                    i, j = np.triu_indices(10, 1)
                    self.assertGreater(np.linalg.norm(xy[:, i]-xy[:, j], axis=2).min(), .7)
                    self.assertLess(np.linalg.norm(np.diff(xy, axis=0), axis=2).max()*HZ, 7.)
                seen[seed] = seen.get(seed, name)
                self.assertEqual(seen[seed], name)
        self.assertEqual(set(seen.values()), {"drop", "switch", "hedge"})
        for defense, name in (("switch", "switch"), ("trap", "trap"), ("press", None),
                              ("zone_23", None), ("zone_32", None)):
            self.assertEqual(self.pick(defense, 1)[1]["pnr_coverage"], name)

    def test_backdoor_and_switch(self):
        g = self.move("backdoor_cut")
        e = next(e for e in g.events if e["type"] == "backdoor_cut")
        self.assertLess(g.floor.xy[e["tick"], 0, 0], g.floor.xy[e["tick"], 1, 0])
        self.assertGreater(g.xy[0, 0], g.xy[1, 0])
        self.assertEqual(g.handler, 0)
        g = self.move("switch")
        self.assertEqual(list(g.floor.marks), [0, 4, 2, 3, 1])
        self.assertLess(np.linalg.norm(g.xy[3]-g.xy[8]), 1.8)
        self.assertLess(np.linalg.norm(g.xy[9]-g.xy[2]), 1.8)
