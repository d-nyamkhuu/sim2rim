import unittest

from tools.action_coverage import observe, requests, summarize


class ActionCoverageTests(unittest.TestCase):
    def test_witness_tracks_actor_id_and_training_counts(self):
        record = {
            "people": [{"pid": 23}, {"pid": 41}],
            "frames": [{"action": ["idle", "set_shot"], "loco": ["stand", "stand"]},
                       {"action": ["jump_shot", "idle"], "loco": ["airborne", "run"]}],
        }
        samples = observe(record)
        report = summarize([dict(request={}, error="missing event"), samples])
        evidence = report["evidence"]
        witness = evidence["action"]["set_shot"]
        self.assertEqual((witness["case"], witness["frame"], witness["pid"]), (1, 0, 41))
        self.assertEqual(evidence["training"]["shoot"]["count"], 2)
        self.assertEqual(evidence["training"]["stand"]["count"], 2)
        self.assertNotIn("idle", evidence["training"])
        self.assertIn("sprint", report["missing"]["loco"])
        self.assertIn("pass", report["missing"]["training"])
        self.assertFalse(any(report["unknown"].values()))
        self.assertEqual(report["cases"][0]["error"], "missing event")

    def test_each_selected_game_can_be_reconstructed(self):
        cases = list(requests(9))
        self.assertTrue(all(req["seed"] == 9 and req["fps"] == 30 for req in cases))
        self.assertTrue(any(req.get("start") == "outlet" for req in cases))
        self.assertTrue(any(req.get("required_event") == "shot:set_shot" for req in cases))

    def test_unmapped_motion_is_reported(self):
        sample = observe({"people": [{"pid": 42}],
                          "frames": [{"action": ["new_label"], "loco": ["new_move"]}]})
        report = summarize([sample])
        self.assertEqual(report["unknown"]["action"], ["new_label"])
        self.assertEqual(report["unknown"]["loco"], ["new_move"])
