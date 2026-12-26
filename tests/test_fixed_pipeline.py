"""The optional fixed clock reaches simulation and cannot reuse a legacy cache."""

import hashlib
import json
import tempfile
import unittest
from dataclasses import asdict, replace
from pathlib import Path
from unittest.mock import patch

import numpy as np

from sim2rim.cli import main
from sim2rim.pipeline import ClipConfig, _marker_matches_cfg, config_fingerprint, prepare_clip


class FixedClockPipelineTests(unittest.TestCase):
    def test_cli_defaults_and_opt_in(self):
        for command in ("generate", "simulate"):
            for flags, enabled in (([], False), (["--fixed-clock"], True)):
                with self.subTest(command=command, enabled=enabled), patch("sim2rim.cli.generate_clip") as generate:
                    self.assertEqual(main([command, "--out", "unused", *flags]), 0)
                    cfg = generate.call_args.args[0]
                    self.assertEqual(cfg.fixed_clock, enabled)
                    self.assertEqual(cfg.render, command == "generate")

    def test_bulk_recipe_preserves_and_overrides_clock(self):
        with tempfile.TemporaryDirectory() as tmp:
            recipe = Path(tmp) / "recipe.json"
            for recipe_clock, flags, expected in ((True, [], True), (False, ["--fixed-clock"], True), (False, [], False)):
                recipe.write_text(json.dumps(dict(out_dir=tmp, n_clips=1, base=dict(fixed_clock=recipe_clock))))
                with self.subTest(recipe_clock=recipe_clock, flags=flags), patch("sim2rim.cli.run_bulk", return_value={}) as run:
                    self.assertEqual(main(["bulk", "--out", tmp, "--spec", str(recipe), *flags]), 0)
                    self.assertEqual(run.call_args.args[0].base.fixed_clock, expected)

    def test_old_fingerprints_and_markers_still_work_for_legacy_clock(self):
        cfg = ClipConfig(seed=17, duration=3.0)
        old = asdict(cfg)
        for field in ("fixed_clock", "blender_cmd", "save_blend", "keep_frames", "prune_intermediates", "overlay",
                      "formats", "max_event_attempts"):
            old.pop(field)
        historical_hash = hashlib.sha256(json.dumps(old, sort_keys=True).encode()).hexdigest()[:16]
        self.assertEqual(config_fingerprint(cfg), historical_hash)
        fixed = replace(cfg, fixed_clock=True)
        self.assertNotEqual(config_fingerprint(fixed), historical_hash)
        legacy_marker = dict(seed=cfg.seed, duration=cfg.duration, fps=cfg.fps)
        self.assertTrue(_marker_matches_cfg(legacy_marker, cfg))
        self.assertFalse(_marker_matches_cfg(legacy_marker, fixed))
        self.assertFalse(_marker_matches_cfg(dict(fingerprint=historical_hash), fixed))

    def test_prepare_writes_clock_and_sample_times(self):
        def scene(cfg, game, rng, folder, environment):
            return dict(env=dict(type="outdoor"), people=[], teams=[], ball={}, court_style={}, hoop={})

        cfg = ClipConfig(seed=1, duration=0.1, fps=30, start="inbound", environment="outdoor", court="nba",
                         camera="tactical_wide", fixed_clock=True, mpfb=False, render=False)
        with tempfile.TemporaryDirectory() as tmp, patch("sim2rim.pipeline.randomize_scene", side_effect=scene):
            prepare_clip(cfg, tmp, progress=lambda _: None)
            meta = json.loads((Path(tmp) / "scene.json").read_text())
            self.assertTrue(meta["clip_config"]["fixed_clock"])
            self.assertEqual(meta["clock"]["tick_hz"], 120)
            self.assertEqual(meta["clock"]["initial_seed"], cfg.seed)
            with np.load(Path(tmp) / "gt.npz", allow_pickle=False) as gt:
                np.testing.assert_allclose(gt["timestamps"], np.arange(3) / 30)


if __name__ == "__main__":
    unittest.main()
