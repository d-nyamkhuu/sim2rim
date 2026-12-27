import unittest

import numpy as np

from sim2rim.engine.game import Game
from sim2rim.engine.rules import SETS
from sim2rim.engine.staging import opening


def live(seed=1, duration=6.0):
    return Game("live", seed, duration, 1.0, "right", "man", "nba")


class Openings(unittest.TestCase):
    def test_set_combinations(self):
        for start in SETS:
            with self.subTest(start=start):
                game = live()
                opening(game, start, None)
                types = [e["type"] for e in game.events]
                self.assertIn("catch", types)
                self.assertEqual(game.handler % 2, 0)
                self.assertEqual(game.owner[game.t], game.handler)
                self.assertGreater(np.min(game.ball[: game.t + 1, 2]), 0.119)
                if start == "dho":
                    self.assertEqual(types[-1], "handoff")
                    self.assertLess(np.linalg.norm(game.xy[0] - game.xy[2]), 1.1)
                if start == "horns_split":
                    self.assertEqual(types.count("pass"), 2)
                    self.assertEqual(game.handler, 0)

    def test_tip(self):
        for start in ("jump_ball", "tipoff"):
            game = live()
            opening(game, start, None)
            toss, tip, catch = (next(e for e in game.events if e["type"] == name) for name in ("pass", "tip", "catch"))
            self.assertEqual(toss["actor"], 10)
            k = tip["tick"]
            self.assertTrue(game.floor.jump[k, 8] > 0)
            self.assertGreater(game.ball[k - 1, 2], game.ball[k, 2])
            self.assertTrue(game.hands[k, 8].any())
            self.assertTrue((game.owner[toss["tick"] : catch["tick"]] == -1).all())
            self.assertEqual(game.handler, 0)

    def test_stoppages_and_return(self):
        for start in ("period_end", "game_end", "timeout", "break"):
            game = live(duration=11.0)
            opening(game, start, None)
            events = {e["type"]: e for e in game.events}
            self.assertIn(start, events)
            a, b = np.triu_indices(10, 1)
            track = game.floor.xy[: game.t + 1]
            self.assertGreaterEqual(np.linalg.norm(track[:, a] - track[:, b], axis=-1).min(), 0.77)
            if start == "break":
                self.assertIn(events[start]["kind"], ("quarter_break", "halftime"))
            if start.endswith("end"):
                self.assertEqual(game.game_clock, 0.0)
                self.assertTrue(game.clocks[-1]["paused"])
            else:
                resume = events["timeout_end" if start == "timeout" else "period_start"]
                self.assertLess(events[start]["tick"], resume["tick"])
                self.assertLess(resume["tick"], events["inbound"]["tick"])
                self.assertEqual(game.handler, 2)
                self.assertEqual((game.drives, game.passes, game.previous), (0, 0, -1))
                self.assertTrue(all(c["paused"] for c in game.clocks if c["tick"] >= events[start]["tick"]))

    def test_timeout_walks_begin_and_end_separately(self):
        game = live(seed=15, duration=11.0)
        opening(game, "timeout", None)
        events = {e["type"]: e["tick"] for e in game.events}
        poses = game.floor.xy[: events["timeout_end"] + 1, :10]
        self.assertGreater(np.ptp(poses[0, :, 1]), 2.5)
        catch = next(e["tick"] for e in game.events if e["type"] == "catch")
        route = poses[catch : catch + 384]
        departure = np.argmax(np.linalg.norm(route - route[0], axis=2) > 0.16, axis=0)
        arrival = np.argmax(np.linalg.norm(route - route[-1], axis=2) < 0.16, axis=0)
        self.assertGreater(np.ptp(departure), 24)
        self.assertGreater(np.ptp(arrival), 24)

    def test_handshakes_and_walk_on(self):
        from sim2rim.engine.rules import simulate
        from sim2rim.engine.timeline import J

        a = simulate("game_end", duration=5.0, require_event="handshake")
        shakes = [e for e in a.events if e["type"] == "handshake"]
        self.assertEqual(len(shakes), 5)
        for e in shakes:
            t, i, j = e["tick"], e["actor"], e["target"]
            self.assertNotEqual(i % 2, j % 2)
            self.assertLess(
                np.linalg.norm(a.joints[t, i, J["r_hand"]] - a.joints[t, j, J["r_hand"]]),
                0.045,
            )
            self.assertFalse(a.hands[t, [i, j]].any())
        b = simulate("tipoff", duration=6.0, require_event="period_start,tip")
        self.assertGreater(
            np.linalg.norm(b.joints[0, :10, 0, :2] - b.joints[425, :10, 0, :2], axis=-1).min(),
            3.0,
        )
        tip = next(e["tick"] for e in b.events if e["type"] == "tip")
        self.assertEqual(next(c["tick"] for c in b.meta["clocks"] if not c["paused"]), tip)

    def test_dead_clock_shots(self):
        for start in ("pregame_warmup", "free_throw"):
            game = live()
            opening(game, start, None)
            self.assertEqual(game.game_clock, 720.0)
            self.assertEqual(game.score, [int(start == "free_throw"), 0])
            self.assertTrue(all(entry["paused"] for entry in game.clocks))

    def test_perimeter_search(self):
        from sim2rim.engine.rules import simulate

        clip = simulate(
            "halfcourt",
            outcomes="make_three",
            require_event="made:three",
            max_event_attempts=1,
            duration=3.0,
        )
        self.assertEqual(clip.meta["score"], [3, 0])
        self.assertEqual(clip.meta["event_attempts"], [{"seed": 1}])

    def test_three_after_tip_or_opponent_score(self):
        from sim2rim.engine.rules import simulate

        for start, order, team in (
            ("jump_ball", "make_three", 0),
            ("halfcourt", "make_layup,make_three", 1),
        ):
            clip = simulate(start, outcomes=order, duration=14.0, require_event="made:three")
            makes = [e for e in clip.events if e["type"] == "score"]
            self.assertEqual(makes[team]["actor"] % 2, team)
            self.assertEqual(makes[team]["points"], 3)
            self.assertEqual(makes[team]["outcome"], "make_three")

    def test_huddle_at_benches_after_court_rotation(self):
        from sim2rim.engine.rules import simulate
        from sim2rim.render.context import bench_colors

        for sign in (-1, 1):
            r = simulate("timeout", seed=15, duration=11.0, attack_sign=sign)
            t = next(e["tick"] for e in r.events if e["type"] == "catch")
            until = next(e["tick"] for e in r.events if e["type"] == "timeout_end")
            bench = r.joints[t:until, :10, 0, :2]
            self.assertGreater(np.min(bench[-1, :, 1]), 6.6)
            self.assertGreater((r.joints[90, 0, 0, 0] - r.joints[0, 0, 0, 0]) * sign, 0.)
            people = [{"team": t, "jersey_color": [t, 0., 0.]} for t in (0, 1)]
            colors = bench_colors(dict(people=people, replay_metadata=r.meta))
            for actor in range(10):
                side = int(bench[-1, actor, 0] > 0)
                self.assertEqual(colors[side][0], actor % 2)
            self.assertLess(np.linalg.norm(np.diff(bench, axis=0), axis=2).max() * 120.0, 3.3)
            inbound = next(e["tick"] for e in r.events if e["type"] == "inbound")
            lineup = r.joints[inbound, :10, 0, :2]
            self.assertGreater(sign * lineup[1::2, 0].mean(), sign * lineup[::2, 0].mean())
            for team in (0, 1):
                centered = lineup[team::2] - lineup[team::2].mean(axis=0)
                self.assertGreater(np.linalg.svd(centered, compute_uv=False)[1], 1.0)
