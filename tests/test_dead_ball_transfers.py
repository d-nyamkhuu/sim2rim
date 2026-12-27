"""Referee tosses and dead-ball exchanges must not count as team passes."""

from importlib.util import find_spec
import unittest

from sim2rim.engine import rules
from sim2rim import simulate
from sim2rim.sim.events import EventNotFound


class DeadBallTransfers(unittest.TestCase):
    def test_toss_and_returns_cannot_satisfy_pass_requests(self):
        for start, duration, kind in (
            ("jump_ball", 1, "jump_ball_toss"),
            ("shot_clock_violation", 3, "dead_ball_transfer"),
            ("timeout", 2.5, "dead_ball_transfer"),
        ):
            with self.subTest(start=start):
                opts = dict(start=start, duration=duration, seed=1, max_event_attempts=1)
                with self.assertRaises(EventNotFound):
                    simulate(fps=24, required_event="pass", **opts)
                with self.assertRaises(rules.EventSearchError):
                    rules.simulate(require_event="pass", **opts)
                result = simulate(fps=24, required_event=f"action:{kind}", **opts)
                actions = [e["attrs"]["kind"] for e in result["events"] if e["type"] == "action"]
                self.assertIn(kind, actions)
                self.assertTrue(all(f["pass_target"] is None for f in result["frames"]))
                if kind == "jump_ball_toss":
                    release = result["selection"]["frame"]
                    windup = result["frames"][release - 1]
                    self.assertEqual(windup["ball_holder"], 10)
                    self.assertEqual(windup["action"][10], "jump_ball")
                    toss = result["frames"][release]
                    self.assertEqual(toss["action"][10], "jump_ball")
                    self.assertEqual(toss["ball_state"], "flight")
                else:
                    self.assertIn("dead_ball_receipt", actions)
                    self.assertFalse(any(e["type"] == "catch" for e in result["events"]))

    def test_real_throw_in_qualifies_after_dead_ball_return(self):
        play = simulate(6, 24, 1, start="shot_clock_violation", required_event="pass", max_event_attempts=1)
        transfer = next(e for e in play["events"] if e["attrs"].get("kind") == "dead_ball_transfer")
        inbound = next(e for e in play["events"] if e["type"] == "inbound")
        delivery = next(e for e in play["events"] if e["type"] == "pass")
        self.assertLess(transfer["tick"], inbound["tick"])
        self.assertLess(inbound["tick"], delivery["tick"])
        self.assertEqual(play["selection"]["tick"], delivery["tick"])
        self.assertEqual((delivery["player"], delivery["other"]), (1, 3))
        self.assertEqual(delivery["attrs"]["intended_outcome"], "complete")
        self.assertTrue(delivery["attrs"]["inbound"])
        self.assertEqual(play["frames"][delivery["frame"] - 1]["pass_target"], 3)

    @unittest.skipUnless(all(find_spec(name) for name in ("PIL", "cv2")), "requires production extra")
    def test_saved_targets_events_and_slice_state_use_recorded_teams(self):
        from sim2rim.export.master import _interactions

        objects = [dict(track_id=i, team=t, action_raw="idle") for i, t in enumerate((0, 0, 1, -1))]
        # Old recordings use contiguous team IDs. A legal 0 -> 1 pass must survive.
        events = [dict(type="pass", player=0, other=i) for i in (1, 2, 3)]
        frame = dict(objects=objects, events=events, game=dict(ball_holder=0, dead_ball=True, ball_state="held"))
        _interactions([frame], None, [2], opening=[dict(type="pass", player=3, other=0)])
        self.assertEqual(frame["interactions"], [dict(kind="passing", src=0, dst=1)])
        frame.update(events=[], game=dict(ball_holder=-1, dead_ball=False, ball_state="flight"))
        _interactions([frame], None, None, initial={"passing": [0, 2]})
        self.assertEqual(frame["interactions"], [])
