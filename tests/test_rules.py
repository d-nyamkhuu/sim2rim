import unittest
from types import SimpleNamespace

from rim.rules import (
    CORE,
    DEFAULT_WEIGHTS,
    OUTCOMES,
    PHASES,
    STARTS,
    EventSearchError,
    Infeasible,
    _defense,
    _random_start,
    sample_outcome,
    search,
    simulate,
    trial_seed,
)


class Requests(unittest.TestCase):
    def test_catalog(self):
        self.assertEqual(len(set(OUTCOMES)), 23)
        self.assertEqual(len(set(STARTS)), 38)

    def test_order_independent_weights(self):
        a = {"dunk": 0.2, "alley_oop": 0.4, "block": 0.4}
        b = dict(reversed(list(a.items())))
        self.assertEqual(set(DEFAULT_WEIGHTS), set(OUTCOMES))
        self.assertTrue(set(a) < {sample_outcome(s, a) for s in range(100)})
        self.assertNotIn("dunk", {sample_outcome(s, {"dunk": 0}) for s in range(100)})
        for s in range(50):
            self.assertEqual(sample_outcome(s, a), sample_outcome(s, b))
        self.assertEqual(sample_outcome(1, {"block": 1e308}), "block")
        for bad in (
            {name: 0.0 for name in OUTCOMES},
            {"oops": 1},
            {"block": float("inf")},
            {"block": -1},
        ):
            with self.assertRaises(ValueError):
                sample_outcome(1, bad)

    def test_retry_exclusively_on_realized_events(self):
        def trial(seed):
            if seed == 6:
                raise Infeasible("catch")
            events = [{"type": "pass", "kind": "bounce"}]
            if seed == trial_seed(6, 2):
                events.append(
                    {"type": "score", "kind": "layup", "outcome": "make_layup"}
                )
            return SimpleNamespace(events=events, meta={"request": "make_layup"})

        with self.assertRaises(EventSearchError) as exhausted:
            search(trial, 6, "make_layup", 2)
        self.assertEqual(
            [a["seed"] for a in exhausted.exception.attempts], [6, trial_seed(6, 1)]
        )
        requested = "pass:bounce,make_layup,made:layup"
        result = search(trial, 6, requested, 3)
        self.assertEqual(result.meta["event_attempts"][-1], {"seed": trial_seed(6, 2)})
        with self.assertRaisesRegex(ValueError, "positive"):
            search(trial, 1, "miss", 0)
        with self.assertRaisesRegex(ValueError, "configuration"):
            search(lambda _: self.fail_config(), 1, "dunk", 1)

    def fail_config(self):
        raise ValueError("configuration")

    def test_streams_are_not_neighboring_seeds(self):
        self.assertEqual(trial_seed(7, 0), 7)
        draws = {trial_seed(seed, idx) for seed in range(32) for idx in range(4)}
        self.assertEqual(len(draws), 128)
        weights = {"make_layup": 0.5, "dunk": 0.5}
        self.assertTrue(
            any(
                sample_outcome(seed + 1, weights) != sample_outcome(seed, weights, 1)
                for seed in range(20)
            )
        )

    def test_phase_only_probability(self):
        self.assertEqual({_random_start(s, 1.0) for s in range(100)}, set(PHASES))
        self.assertEqual({_random_start(s, 0.0) for s in range(100)}, set(CORE))
        self.assertEqual(
            {_defense(s, None) for s in range(100)},
            {"man", "zone_23", "zone_32", "press"},
        )
        self.assertEqual(_defense(1, "switch"), "switch")

    def test_pick_and_roll_to_lob(self):
        clip = simulate(
            start="pnr",
            outcomes=["alley_oop"],
            seed=7,
            defense="man",
            duration=8.0,
            require_event="alley_oop",
        )
        self.assertTrue(any(e["type"] == "screen" for e in clip.events))
        self.assertTrue(
            any(e["type"] == "pass" and e.get("kind") == "lob" for e in clip.events)
        )
        self.assertTrue(any(e.get("outcome") == "alley_oop" for e in clip.events))
