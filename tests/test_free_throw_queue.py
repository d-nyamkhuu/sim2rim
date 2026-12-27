"""A free-throw start leaves field-goal plans for subsequent possessions."""

import unittest

from sim2rim.engine.rules import simulate


class FreeThrowQueueTests(unittest.TestCase):
    def test_ordered_goals_follow_free_throw(self):
        replay = simulate(start="free_throw", seed=1, duration=16, outcomes=["make_three", "make_jumper"])
        requests = replay.meta["directed_requests"]
        self.assertEqual([e["outcome"] for e in requests[:3]], [None, "make_three", "make_jumper"])
        outcomes = [e["outcome"] for e in replay.events if e.get("outcome")]
        self.assertEqual(outcomes[:2], ["make_free_throw", "make_three"])
        self.assertEqual([e["kind"] for e in replay.events if e["type"] == "release"].count("free_throw"), 1)

    def test_short_clip_preserves_opening(self):
        replay = simulate(start="free_throw", duration=3, outcomes=["steal_pass"])
        self.assertEqual(len(replay), 360)
        self.assertEqual([r["outcome"] for r in replay.meta["directed_requests"]], [None])
        self.assertFalse(any(e.get("outcome") == "steal_pass" for e in replay.events))

    def test_missed_free_throw_keeps_followup(self):
        replay = simulate(
            start="free_throw",
            seed=1,
            duration=16,
            require_event="missed:free_throw",
            outcomes=["make_three", "make_jumper"],
        )
        requests = replay.meta["directed_requests"]
        self.assertEqual([e["outcome"] for e in requests[:2]], [None, "make_three"])
        outcomes = [e["outcome"] for e in replay.events if e.get("outcome")]
        self.assertEqual(outcomes[0], "miss_free_throw")
        self.assertIn("make_three", outcomes[1:])
        self.assertEqual([e["kind"] for e in replay.events if e["type"] == "release"].count("free_throw"), 1)
