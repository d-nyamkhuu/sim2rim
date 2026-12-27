import unittest

import numpy as np

from sim2rim.engine.diagnostics import audit, ownership, palm_distance
from sim2rim.engine.game import Game, simulate
from sim2rim.engine.timeline import HZ, J


class GameTests(unittest.TestCase):
    def test_directed_into_live(self):
        r = simulate()
        self.assertEqual(len(r), 6*HZ)
        self.assertEqual(len(r.actors), 13)
        self.assertEqual(r.meta["score"], [2, 0])
        self.assertFalse(r.meta["cuts"])
        self.assertFalse(ownership(r))
        self.assertLess(abs(palm_distance(r)[r.hands]).max(), .04)
        names = [e["type"] for e in r.events]
        for key in ("pass", "gather", "release", "score", "inbound"):
            self.assertIn(key, names)
        self.assertLess(names.index("release"), names.index("score"))
        self.assertLess(names.index("score"), names.index("inbound"))
        self.assertIn("catch", names[names.index("inbound"):])
        throw = next(e for e in r.events if e.get("inbound"))
        x = r.joints[throw["tick"], throw["actor"], J["pelvis"], 0]
        self.assertGreater(abs(x), 14.3256)
        self.assertIn("net", names)
        self.assertEqual(audit(r)["flight_delta_mps"]["over_005_mps_ticks"], [])

    def test_continuity_through_changes_of_possession(self):
        r = simulate("live", 1, 22.)
        self.assertEqual(ownership(r), [])
        self.assertFalse(r.meta["cuts"])
        self.assertTrue(all(r.meta["score"]))
        self.assertTrue(any(e["type"] == "dribble" for e in r.events))
        xy = r.joints[:, :, J["pelvis"], :2]
        self.assertLess(np.linalg.norm(np.diff(xy, axis=0), axis=-1).max()*HZ, 8.)
        i, j = np.triu_indices(10, 1)
        # The only exception to open-floor spacing is a pair closing
        # into a supported seal, including the entry and exit steps.
        gap = np.linalg.norm(xy[:, i]-xy[:, j], axis=2)
        seal = np.zeros_like(gap, bool)
        for e in r.events:
            if e.get("kind") != "box_out" or "contact_start_tick" not in e:
                continue
            guard, cutter = e["actor"], e["target"]
            self.assertNotEqual(guard%2, cutter%2)
            pair = (i == min(guard, cutter)) & (j == max(guard, cutter))
            a, b = e["contact_start_tick"], e["contact_end_tick"]+1
            self.assertEqual(e["contact_model"], "rib_capsules")
            self.assertLessEqual(e["tick"], a)
            self.assertLessEqual(b-1, e["end_tick"])
            self.assertGreaterEqual(b-a, 24)
            self.assertTrue(r.feet[a:b, [guard, cutter]].any(2).all())
            # Permit only the contiguous approach and retreat surrounding
            # this pressure. A second crossing remains an error.
            start = max(a-30, e["tick"])
            stop = min(b+30, e["end_tick"]+1)
            close = np.flatnonzero(gap[start:stop, pair] < .70)+start
            self.assertTrue(np.all(np.diff(close) == 1))
            seal[close, pair] = True
            for joint in ("chest", "head"):
                d = r.joints[:, guard, J[joint]]-r.joints[:, cutter, J[joint]]
                self.assertGreater(np.linalg.norm(d, axis=1).min(), .215)
            self.assertLess(gap[a:b, pair].max(), .50)
        self.assertGreater(gap.min(), .41)
        self.assertGreater(gap[~seal].min(), .70)
        self.assertLess(np.linalg.norm(np.diff(r.ball, axis=0), axis=-1).max()*HZ, 22.)

    def test_missed_shot_recovery(self):
        def miss(g):
            if g.possession == 0:
                g.shot("jumper", make=False)
        r = simulate("live", 8, 5., opening=miss)
        names = [e["type"] for e in r.events]
        self.assertLess(names.index("miss"), names.index("rebound"))
        self.assertFalse(ownership(r))
        self.assertFalse(r.meta["cuts"])

    def test_repeatable_alternate_court(self):
        a, b = [simulate("live", 5, 3., pace=1.5, defense="zone", court="fiba") for _ in range(2)]
        self.assertEqual(a.meta, b.meta)
        self.assertEqual(a.events, b.events)
        np.testing.assert_array_equal(a.joints, b.joints)
        self.assertEqual(a.meta["defense"], "zone_23")

    def test_short_clock_and_dead_ball(self):
        game = Game("live", 4, 5., 1., "left", "switch", "nba")
        game.shot_clock = .34
        game.shot()
        events = [e["type"] for e in game.events]
        self.assertNotIn("release", events)
        self.assertIn("violation", events)
        self.assertEqual(game.handler%2, 1)
        self.assertEqual(game.shot_clock, 24.)
        clock = game.game_clock
        game.shot("free_throw", make=True, restart=False)
        self.assertEqual(game.game_clock, clock)

    def test_late_clock_releases_in_time(self):
        def opening(g):
            g.shot_clock = 1.43
        r = simulate("live", 12, 1.5, opening=opening)
        release = next(e for e in r.events if e["type"] == "release")
        self.assertLess(release["tick"], 1.43*HZ)

    def test_miss_landing_out_stops_play(self):
        g = Game("live", 6, 6., 1., "right", "man", "nba")
        xy = g.xy.copy()
        xy[0], xy[1] = [13.3, 2.4], [12.8, 3.6]
        g.set_start(xy, 0)
        g.hold(30)
        g.finish_shot(g.t, [1.55, .2, 3.5], "jumper")
        events = {e["type"]: e for e in g.events}
        self.assertEqual(events["out_of_bounds"]["tick"], events["bounce"]["tick"])
        self.assertNotIn("rebound", events)
        self.assertEqual(events["inbound"]["actor"]%2, 1)
        self.assertLess(np.linalg.norm(np.diff(g.ball[:g.t+1], axis=0), axis=1).max()*HZ, 19.)

    def test_clock_records_lineup_and_action(self):
        for name, seconds in (("ncaa", 1200), ("nba", 720), ("fiba", 600), ("wnba", 600)):
            g = Game("live", 7, 3., 1., "right", "switch", name)
            g.pass_to(2)
            state = g.clocks[0]
            self.assertEqual((state["game"], state["handler"], state["target"]), (seconds, 0, 2))
            self.assertEqual(state["action"], "pass")
            self.assertEqual(state["marks"], [0, 1, 2, 3, 4])

    def test_guard_in_passing_lane(self):
        g = Game("live", 1, 2., 1., "right", "man", "nba")
        g.floor.xy[:181, :3] = [[4., 0], [7., 0], [10., 0]]
        g.set_start(g.xy, 0)
        g.floor.locked[:3] = 180
        g.floor.facing[:181, 0] = [1., 0]
        g.floor.facing[:181, 1:3] = [-1., 0]
        g.pass_to(2, contested=True)
        self.assertEqual(g.handler, 1)
        self.assertEqual(g.events[-1]["type"], "catch")
        self.assertEqual(g.events[-1]["tick"], g.t)
        self.assertIn("steal", [e["type"] for e in g.events])
        self.assertLess(np.linalg.norm(g.ball[g.t, :2]-g.xy[1]), .7)

    def test_rim_hit_resets_offensive_clock_by_competition(self):
        for court, reset in (("nba", 14.), ("ncaa", 20.)):
            g = Game("live", 1, 6., 1., "right", "man", court)
            g.shot("jumper", make=False)
            self.assertTrue(g.events[-1]["offensive"])
            self.assertIn("rim_hit", [e["type"] for e in g.events])
            self.assertEqual(g.shot_clock, reset)

    def test_airborne_contest_aborts_on_closing_path(self):
        g = Game("live", 3, 2., 1., "right", "man", "nba")
        g.floor.xy[0, :2] = [[5., 0], [6.5, 0]]
        self.assertTrue(g._jump(0, 61))
        g.floor.velocity[1] = [-3., 0]
        self.assertFalse(g._jump(1, 54, against=0))
        self.assertFalse(g.floor.jump[:, 1].any())
        g.floor.velocity[1] = [.2, 0]
        self.assertTrue(g._jump(1, 54, against=0))
        velocity = np.diff(g.floor.xy[:55, 1], axis=0)*HZ
        np.testing.assert_allclose(velocity[:, 0], .2)
        np.testing.assert_allclose(np.diff(g.floor.jump[:55, 1], n=2)*HZ**2, -9.81)

    def test_palm_rolls_between_grips(self):
        for scenario in ("layup", "outlet", "live"):
            r = simulate(scenario, 1, 6.)
            palms = r.joints[:, :, [J["l_hand"], J["r_hand"]]]
            relative = palms-r.ball[:, None, None]
            active = r.hands[1:] & r.hands[:-1]
            speed = np.linalg.norm(np.diff(relative, axis=0), axis=-1)*HZ
            self.assertLess(speed[active].max(), 6.)
            self.assertLess(abs(palm_distance(r)[r.hands]).max(), .04)

    def test_invalid_inputs(self):
        for kw in (dict(scenario="unknown"), dict(duration=0), dict(court="fake"),
                   dict(pace=0.), dict(hand="either"), dict(defense="none")):
            with self.assertRaises(ValueError):
                simulate(**kw)

    def test_live_skip_pass_leaves_time_for_a_release(self):
        for remaining in (1.90, 2.00):
            with self.subTest(remaining=remaining):
                game = Game("live", 0, 2., 1., "right", "man", "nba")
                xy = game.xy.copy()
                xy[:10] = [[0., -5.], [1., -5.5], [6.63, 5.], [4., -3.], [3., -1.],
                           [4., -1.], [-1., -1.], [-1.1, .1], [1., 3.], [2., 3.]]
                game.set_start(xy, 0)
                game.shot_clock = remaining
                replay = game.play()
                skip = any(e.get("kind") == "skip" for e in replay.events)
                self.assertEqual(skip, remaining == 2.)
                self.assertFalse(any(e["type"] == "violation" for e in replay.events))
                shot = next(e for e in replay.events if e["type"] == "release")
                self.assertLess(shot["tick"], remaining*HZ)
