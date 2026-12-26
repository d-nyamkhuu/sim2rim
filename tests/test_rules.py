import unittest
from types import SimpleNamespace

from rim.rules import (
    OUTCOMES,
    STARTS,
    EventSearchError,
    Infeasible,
    sample_outcome,
    search,
    trial_seed,
)


class Requests(unittest.TestCase):
    def test_catalog(self):
        self.assertEqual(len(set(OUTCOMES)), 23)
        self.assertEqual(len(set(STARTS)), 38)

    def test_order_independent_weights(self):
        a = {"dunk": 0.2, "alley_oop": 0.4, "block": 0.4}
        b = dict(reversed(list(a.items())))
        self.assertEqual({sample_outcome(s, a) for s in range(50)}, set(a))
        for s in range(50):
            self.assertEqual(sample_outcome(s, a), sample_outcome(s, b))
        self.assertEqual(sample_outcome(1, {"block": 1e308}), "block")
        for bad in (
            {},
            {"oops": 1},
            {"dunk": 0},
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
