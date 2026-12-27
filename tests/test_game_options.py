import unittest

import numpy as np

from sim2rim.engine.game import simulate
from sim2rim.engine.timeline import HZ


class GameOptions(unittest.TestCase):
    def test_orientation_transforms_every_actor_and_flight(self):
        r = simulate("layup", 1, 4., attack_sign=-1)
        self.assertEqual(r.meta["attack_sign"], -1)
        self.assertLess(r.meta["rim"][0], 0)
        self.assertLess(r.meta["request"]["actors"][0]["xy"][0], 0)
        np.testing.assert_allclose(r.actors[0]["xy"], r.joints[0, 0, 0, :2], atol=.00001)
        event = next(e for e in r.events if e["type"] == "pass")
        t = event["tick"]
        np.testing.assert_allclose((r.ball[t+1, :2]-r.ball[t, :2])*HZ, event["velocity"][:2], atol=.00001)
        dead = next(e for e in r.events if e["type"] == "bounce")
        self.assertLess(dead["position"][0], 0.)

    def test_reverse_end_rotates_angular_impulse(self):
        def impulse(g):
            g.event("tip", spin_delta=[.1, .2, .3])
        r = simulate("live", 1, .3, opening=impulse, attack_sign=-1)
        tip = next(e for e in r.events if e["type"] == "tip")
        self.assertEqual(tip["spin_delta"], [-.1, -.2, .3])

    def test_warmup_preserves_recording_clock(self):
        r = simulate("live", 2, 2., warmup=1.4)
        self.assertEqual(r.meta["warmup_ticks"], 168)
        self.assertEqual(len(r), 240)
        self.assertEqual(r.events[0]["tick"], 0)
        self.assertEqual(r.meta["clocks"][0]["game"], 720.)
        self.assertTrue(np.isfinite(r.joints).all())

    def test_seeded_roster_and_handed_controls(self):
        from sim2rim.engine.game import Game
        from sim2rim.engine.team import lineup
        people = lineup(3)
        self.assertEqual(people, lineup(3))
        self.assertNotEqual(people, lineup(8))
        for team in (0, 1):
            self.assertEqual(len({p["number"] for p in people if p["team"] == team}), 5)
        for p in people:
            self.assertTrue(.93 <= p["build"] <= 1.08)
            self.assertEqual(p["left_handed"], p["hand"] == "left")
        g = Game("live", 3, 5., 1., "left", "man", "nba")
        self.assertEqual(g.primary, 0)
        g.pass_to(2)
        g.drive([8., 1.], cycles=1)
        self.assertEqual(g.primary, int(g.actors[2]["hand"] == "right"))
        self.assertTrue(g.hands[g.t, 2, g.primary])

    def test_positive_pace_scales_events_inside_physical_limits(self):
        rates = [.2, .84, 1.19, 1.47, 3.]
        times = []
        for pace in rates:
            r = simulate("live", 1, 1., pace=pace, hand="random")
            self.assertEqual(r.meta["pace"], pace)
            self.assertTrue(.6 <= r.meta["effective_pace"] <= 1.8)
            times.append(next(e["tick"] for e in r.events if e["type"] == "pass"))
        self.assertTrue(all(a > b for a, b in zip(times, times[1:])))

    def test_directed_preroll_preserves_running_approach(self):
        from unittest.mock import patch
        from sim2rim.engine.game import solve
        with patch("sim2rim.engine.game.solve", wraps=solve) as solver:
            r = simulate("layup", 1, 2., warmup=.3)
        lead = r.meta["warmup_ticks"]
        for actor in (0, 1, 2):
            xy = solver.call_args_list[actor].args[1]
            before = np.diff(xy[:lead+1], axis=0)*HZ
            velocity = r.actors[actor]["velocity"]
            np.testing.assert_allclose(before, np.broadcast_to(velocity, before.shape))
            np.testing.assert_allclose(xy[lead], r.actors[actor]["xy"])
        self.assertGreater(np.linalg.norm(r.actors[0]["velocity"]), 3.)

    def test_invalid_options(self):
        for kw in (dict(warmup=-.1), dict(warmup=np.nan), dict(attack_sign=0)):
            with self.assertRaises(ValueError):
                simulate("live", **kw)
