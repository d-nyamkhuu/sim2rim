import unittest
from types import SimpleNamespace

from sim2rim.engine.rules import (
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

    def test_required_signals_and_free_throw(self):
        for request in (
            "referee_signal:ref_charge",
            "referee_signal:ref_travel",
            "referee_signal:ref_point",
            "referee_signal:ref_foul",
            "referee_signal:timeout",
            "referee_signal:goaltending",
            "referee_signal:ref_whistle",
            "missed:free_throw",
        ):
            with self.subTest(request=request):
                clip = simulate(
                    require_event=request, duration=3.0, max_event_attempts=1
                )
                name, kind = request.split(":")
                if name == "missed":
                    name = "miss"
                self.assertTrue(
                    any(
                        e["type"] == name and e.get("kind") == kind for e in clip.events
                    )
                )

    def test_realized_coverage_and_move_metadata(self):
        crossover = simulate(require_event="crossover", autonomous=True, duration=3.0)
        self.assertFalse(crossover.meta["autonomous"])
        self.assertEqual(crossover.meta["directed_requests"][0]["tick"], 0)
        self.assertEqual(crossover.meta["directed_requests"][0]["move"], "crossover")
        for start, defense in (
            ("fullcourt_press", "press"),
            ("zone_offense", "zone_23"),
            ("pnr", "switch"),
        ):
            game = simulate(
                start,
                duration=2.0,
                defense="random",
                require_event="switch" if start == "pnr" else None,
            )
            self.assertEqual(game.meta["defense"], defense)
