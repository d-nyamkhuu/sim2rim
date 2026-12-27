"""Headless checks for the event and geometry inputs to the visual QA tools."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from sim2rim.bridge import OUTCOMES, simulate
from tools import build_scenario_gallery as gallery
from tools import motion_metrics, sweep


class VisualQATests(unittest.TestCase):
    def test_gallery_registry_and_observed_sequence(self):
        self.assertEqual(len(gallery.ALL_CLIPS), 37)
        self.assertEqual(set(gallery.GALLERY_OUTCOMES), set(OUTCOMES))
        for mapping in (gallery.TABLE, gallery.CLIP_ENV, gallery.SEQS):
            self.assertEqual(set(mapping), set(gallery.ALL_CLIPS))
        cfg = gallery.clip_spec("make_three", 1)
        result = simulate(duration=4, seed=1, fps=cfg["fps"], start="halfcourt", outcomes=["make_three"])
        events = result["events"]
        args = events, result["frames"], cfg["fps"]
        self.assertIsNotNone(gallery._propose_window("make_three", *args))
        self.assertIsNone(gallery._propose_window("make_jumper", *args))
        next(e for e in events if e["type"] == "made")["observed"] = False
        self.assertIsNone(gallery._propose_window("make_three", *args))
        self.assertIsNone(gallery._match_subsequence(events, gallery.SEQS["make_three"]))

    def test_subset_indexes_previous_clips_and_rejects_stale_renders(self):
        with tempfile.TemporaryDirectory() as folder:
            base = Path(folder)
            manifest = base / "manifest.json"
            entries = {"inbound": {"seed": 1}, "dunk": {"seed": 2}}
            manifest.write_text(json.dumps(entries))
            for name, entry in entries.items():
                (base / f"{name}.mp4").touch()
                (base / name).mkdir()
                (base / name / "done.ok").write_text(json.dumps(entry))
            with patch.multiple(gallery, WORK_DIR=base, GALLERY_DIR=base, MANIFEST_PATH=manifest):
                self.assertEqual(set(gallery._publish_targets(["inbound"])), set(entries))
                entries["inbound"]["seed"] = 3
                manifest.write_text(json.dumps(entries))
                with self.assertRaisesRegex(RuntimeError, "stale"):
                    gallery._publish_targets(["inbound"])

    def test_sweep_matches_typed_outcome(self):
        result = sweep.run(("halfcourt", "make_three", 0, 5))
        self.assertTrue(result["hit"])
        self.assertFalse(result["probs"])

    def test_motion_report(self):
        result = simulate(start="halfcourt", duration=4, seed=1, fps=24)
        report = motion_metrics.tactical_metrics(result)
        self.assertGreater(report["min_pelvis_sep_m"], 0.0)
        self.assertIn("moving_impacts", report)
