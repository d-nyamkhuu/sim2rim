import unittest

from sim2rim import simulate
from tools.realism import finish_probe as probe


class FinishProbeTests(unittest.TestCase):
    def test_shot_scope_and_gates(self):
        game = simulate(duration=4, required_event="shot_start:euro_step", fps=30, seed=0)
        result = probe.measure(game, "euro_step")
        self.assertTrue(result["made"])
        self.assertGreater(result["pre"], 0)
        self.assertGreater(result["planted_intervals"], 0)
        self.assertLess(result["skate"], 0.1)
        self.assertGreater(result["legacy_skate"], 1.0)
        self.assertGreater(result["gather"], result["release"])
        row = dict(kind="euro_step", ok=True, **result)
        stats = probe.summary([row, row, dict(kind="euro_step", ok=False)])["euro_step"]
        self.assertEqual(stats["n"], 2)
        absent = dict(row, skate=None, planted_intervals=0)
        empty = probe.summary([absent, absent])["euro_step"]
        self.assertEqual(empty["skate_samples"], 0)
        self.assertIsNone(empty["skate"])
        self.assertIn("skate", probe.gate(empty, stats))
        partial = probe.summary([absent, dict(row, skate=3)])["euro_step"]
        self.assertEqual(partial["skate"], 3)
        self.assertEqual(probe.gate(stats, {}), ["missing or different sample count"])
        current = dict(stats, made=0, release=stats["release"] + 0.4, skate=2, both_high=3, tilt_air=stats["tilt_air"] + 20)
        self.assertEqual(probe.gate(current, stats), ["made", "release", "skate", "both_high", "tilt_air"])
        score = next(e for e in game["events"] if e["type"] == "made")
        score["type"] = "missed"
        game["events"].extend([dict(score, type="shot_start"), dict(score, type="made")])
        self.assertFalse(probe.measure(game, "euro_step")["made"])
        score["observed"] = False
        with self.assertRaisesRegex(ValueError, "incomplete shot"):
            probe.measure(game, "euro_step")
