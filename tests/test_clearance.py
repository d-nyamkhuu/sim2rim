"""Check the executed poses, not just the steering or ball targets."""
import unittest

import numpy as np

from sim2rim.engine import rules
from sim2rim.engine.diagnostics import ownership, palm_distance
from sim2rim.engine.timeline import HZ, J


def clip(name, seed):
    options = dict(start=name) if name in rules.STARTS else dict(start="halfcourt", outcomes=[name])
    return rules.simulate(**options, duration=6., warmup=.6, seed=seed)


class ClearanceTests(unittest.TestCase):
    def check_window(self, replay, start, stop):
        window = slice(start, stop + 1)
        heads = replay.joints[window, :, J["head"]]
        gap = np.linalg.norm(replay.ball[window, None] - heads, axis=2)
        self.assertGreater(gap.min(), .22)
        self.assertEqual(ownership(replay), [])
        self.assertFalse(replay.meta["cuts"])
        self.assertLess(np.linalg.norm(np.diff(heads, axis=0), axis=2).max()*HZ, 10.)
        self.assertLess(abs(palm_distance(replay)[stop][replay.hands[stop]]).max(), .04)

    def test_retrieve_below_the_net(self):
        for seed in (1, 2, 3, 4):
            with self.subTest(seed=seed):
                r = clip("make_three", seed)
                net = next(e["tick"] for e in r.events if e["type"] == "net")
                catch = next(e for e in r.events if e["type"] == "catch" and e["tick"] > net)
                self.assertEqual(catch["actor"] % 2, 1)
                self.check_window(r, net, catch["tick"])

    def test_pass_clears_crossing_players_and_reaches_receiver(self):
        from sim2rim.engine.physics import ballistic

        for name, seed, inbound in (("jump_ball", 1, False), ("drive_kick", 3, False),
                                    ("pnr", 2, False), ("tov_step_out", 3, False),
                                    ("tov_charge", 2, False), ("alley_oop", 2, True),
                                    ("putback", 1, True), ("double_dribble", 1, True)):
            with self.subTest(name=name, seed=seed):
                r = clip(name, seed)
                launch = next(e for e in r.events if e["type"] == "pass"
                              and e.get("inbound") == inbound)
                start = launch["tick"]
                catch = next(e for e in r.events if e["type"] == "catch" and e["tick"] > start)
                stop = catch["tick"]
                self.assertEqual(catch["actor"], launch["target"])
                self.assertTrue((r.owner[start:stop] == -1).all())
                self.assertEqual(r.owner[stop], launch["target"])
                expected = ballistic(r.ball[start], launch["velocity"], np.arange(stop-start+1))
                np.testing.assert_allclose(r.ball[start:stop+1], expected, atol=1e-6)
                self.check_window(r, start-19, stop)

    def test_tips_and_dead_ball_returns(self):
        for name, seed in (("jump_ball", 1), ("tipoff", 2), ("goaltending", 2),
                           ("foul_shooting", 4), ("pregame_warmup", 3)):
            with self.subTest(name=name, seed=seed):
                r = clip(name, seed)
                catch = max(e["tick"] for e in r.events if e["type"] == "catch")
                self.check_window(r, 0, catch)
                self.assertLess(abs(palm_distance(r)[r.hands]).max(), .04)

    def test_collect_a_loose_ball_in_traffic(self):
        for name, seed in (("inbound", 5), ("post_iso", 5), ("miss_three", 6),
                           ("miss_jumper", 6), ("dho", 7),
                           ("pregame_warmup", 8), ("outlet_break", 8)):
            with self.subTest(name=name, seed=seed):
                r = clip(name, seed)
                catches = [e["tick"] for e in r.events if e["type"] == "catch"]
                if name == "pregame_warmup":
                    self.assertGreaterEqual(len(catches), 2)
                self.check_window(r, 0, catches[-1])

    def test_rebound_sidestep_and_sideline_save(self):
        from sim2rim.engine.game import Game

        g = Game("live", 1, 3., 1., "right", "man", "nba")
        floor = g.floor
        y = floor.half[1]
        for focus, crossing in ((np.array([0., 0.]), np.array([-.25, 0.])),
                                (np.array([0., y-.1]), np.array([-.25, y-.15])),
                                (np.array([floor.half[0]+.34, 0.]), np.array([0., 0.]))):
            floor.xy[0, 1] = focus - [1., 0.]
            targets, _ = floor._goals(0, g.xy[0], "rebound", -1, focus, 1, crossing)
            gap = np.linalg.norm(targets[1]-focus)
            self.assertGreaterEqual(gap, .37)
            self.assertLess(gap, .69)
            self.assertTrue((np.abs(targets[1]) < floor.half).all())
            self.assertGreater(np.linalg.norm(targets[1]+[.14, 0.]-crossing), .32)

    def test_expired_period_recovery(self):
        r = rules.simulate(start="buzzer_beater", duration=5., seed=0, pace=.6,
                           hand="right", attack_sign=1, max_event_attempts=1)
        ticks = {e["type"]: e["tick"] for e in r.events}
        self.assertLess(ticks["release"], ticks["buzzer"])
        self.assertLess(ticks["buzzer"], ticks["score"])
        self.assertLess(ticks["score"], ticks["catch"])
        self.assertNotIn("inbound", ticks)
        self.assertEqual(sum(e["type"] == "possession" for e in r.events), 1)
        self.check_window(r, ticks["score"], ticks["catch"])

    def test_shooting_foul_near_expiry_keeps_the_shooter(self):
        from sim2rim.engine.game import Game
        from sim2rim.engine.whistles import opening

        for reason, attempts in (("foul_shooting", 2), ("and_one", 1)):
            g = Game("live", 1, 15., 1., "right", "man", "nba")
            g.game_clock = .8
            opening(g, "halfcourt", reason)
            shooters = [e["actor"] for e in g.events if e["type"] == "free_throw"]
            self.assertEqual(shooters, [0]*attempts)

    def test_horns_entry_and_bounce_clear_bystanders(self):
        for defense, pace, seed in (("man", 1., 1), ("switch", 1.5, 3),
                                    ("press", .6, 2), ("trap", 1.8, 4),
                                    ("zone_23", .6, 2), ("zone_32", .6, 1)):
            with self.subTest(defense=defense, pace=pace, seed=seed):
                r = rules.simulate("horns_split", seed, duration=3., warmup=.6, pace=pace,
                                   defense=defense, hand="left" if seed % 2 == 0 else "right")
                entry, feed = [e for e in r.events if e["type"] == "pass"][:2]
                self.assertTrue(feed["bounce"])
                self.assertEqual((feed["actor"], feed["target"]), (8, 0))
                for e in (entry, feed):
                    a = e["tick"]
                    b = next(c["tick"] for c in r.events if c["type"] == "catch" and c["tick"] > a)
                    self.assertEqual(r.owner[b], e["target"])
                    if e is feed:
                        cut = next(c["tick"] for c in r.events if c["type"] == "backdoor_cut")
                        self.assertEqual(b-cut, 178)
                    self.assertEqual(sum(c["type"] == "bounce" and a < c["tick"] < b
                                         for c in r.events), int(e["bounce"]))
                    others = [i for i in range(10) if i not in (e["actor"], e["target"])]
                    pose = r.joints[a:b+1, others]
                    # Include cloth around the torso and shorts. A test of
                    # the shin alone misses the rising half of a bounce.
                    segments = [("pelvis", "chest", .38), ("chest", "head", .34)]
                    for side in ("l_", "r_"):
                        segments.extend([(side+"heel", side+"toe", .22),
                                         (side+"ankle", side+"knee", .24),
                                         (side+"knee", side+"hip", .29),
                                         (side+"hand", side+"elbow", .22),
                                         (side+"elbow", side+"shoulder", .23)])
                    for start, end, minimum in segments:
                        p = pose[:, :, J[start]]
                        axis = pose[:, :, J[end]] - p
                        gap = r.ball[a:b+1, None] - p
                        u = (gap*axis).sum(-1)/(axis*axis).sum(-1)
                        delta = gap - np.clip(u, 0., 1.)[..., None]*axis
                        self.assertGreater(np.linalg.norm(delta, axis=2).min(), minimum, start)
