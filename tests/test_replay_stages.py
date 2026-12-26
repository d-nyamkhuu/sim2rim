"""Integration of the fixed clock, optional pose stages, offline comparison and caching."""

import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np

from sim2rim.cli import main
from sim2rim.pipeline import ClipConfig, config_fingerprint, prepare_clip
from sim2rim.sim.replay import Replay, record
from sim2rim.sim.runner import simulate


class ReplayStageTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.cache = self.root / "cache"

    def test_opt_in_flags_and_bulk_overrides(self):
        flags = ["--solve-contacts", "--motion-catalog", "catalog", "--autonomous", "--cache-dir", "cache"]
        for cmd in ("generate", "simulate", "dataset"):
            target = "sim2rim.export.dataset.generate_dataset" if cmd == "dataset" else "sim2rim.cli.generate_clip"
            with self.subTest(cmd=cmd), patch(target, return_value=[None] * 10) as run:
                self.assertEqual(main([cmd, "--out", "unused", *flags]), 0)
                cfg = run.call_args.kwargs["base"] if cmd == "dataset" else run.call_args.args[0]
                self.assertTrue(cfg.fixed_clock and cfg.solve_contacts and cfg.autonomous)
                self.assertEqual(cfg.motion_catalog, "catalog")
                self.assertEqual(cfg.cache_dir, "cache")
        recipe = self.root / "recipe.json"
        recipe.write_text(json.dumps({"out_dir": str(self.root), "n_clips": 1, "base": {"solve_contacts": True}}))
        with patch("sim2rim.cli.run_bulk", return_value={}) as run:
            self.assertEqual(main(["bulk", "--out", str(self.root), "--spec", str(recipe), "--autonomous"]), 0)
            cfg = run.call_args.args[0].base
            self.assertTrue(cfg.fixed_clock and cfg.solve_contacts and cfg.autonomous)

    def test_stage_order_cache_and_catalog_content(self):
        catalog = self.root / "catalog"
        catalog.mkdir()
        (catalog / "manifest.json").write_text(json.dumps({
            "version": 3, "source": "synthetic", "fps": 120, "units": "m", "clips": [{"file": "pose.npz"}],
        }))
        source = catalog / "pose.npz"
        source.write_bytes(b"pose 1")
        cfg = ClipConfig(motion_catalog=catalog, cache_dir=self.cache, solve_contacts=True)
        fingerprint = config_fingerprint(cfg)
        self.assertEqual(fingerprint, config_fingerprint(replace(cfg, cache_dir="moved")))
        options = {"duration": 0.1, "warmup": 0, "motion_catalog": catalog, "solve_contacts": True, "cache_dir": self.cache}
        seen = []

        def match(frames, events, people, path, *, fps, radius):
            self.assertEqual((len(frames), fps, path), (12, 120, catalog))
            frames[0]["joints"] += 0.05
            seen.append(frames[0]["joints"].copy())
            return {"source": source.read_text()}

        def solve(frames, events, people, court, *, fps):
            self.assertEqual(fps, 120)
            np.testing.assert_array_equal(frames[0]["joints"], seen[-1])
            frames[0]["joints"] += 0.01
            return {"before": 1, "after": 0}

        with (
            patch("sim2rim.sim.matching.apply_matching", side_effect=match) as matcher,
            patch("sim2rim.sim.constraints.solve_contacts", side_effect=solve) as solver,
        ):
            play = record(**options, keep_baseline=True)
            raw = play.baseline
            self.assertEqual(set(raw.metadata["stage_keys"]), {"simulation"})
            np.testing.assert_allclose(play.frames[0]["joints"] - raw.frames[0]["joints"], 0.06, atol=1e-6)
            with patch("sim2rim.sim.replay._run", side_effect=AssertionError("reran an unchanged game")):
                cached = simulate(**options, fps=60)
                self.assertEqual(cached["replay_metadata"], play.metadata)
                np.testing.assert_array_equal(cached["frames"][0]["joints"], play.frames[0]["joints"])
                source.write_bytes(b"pose 2")
                self.assertNotEqual(fingerprint, config_fingerprint(cfg))
                changed = simulate(**options, fps=30)
                self.assertEqual(changed["replay_metadata"]["matching"], {"source": "pose 2"})
                old, new = play.metadata["stage_keys"], changed["replay_metadata"]["stage_keys"]
                self.assertEqual(old["simulation"], new["simulation"])
                self.assertNotEqual(old["matching"], new["matching"])
                self.assertNotEqual(old["contacts"], new["contacts"])
            self.assertEqual((matcher.call_count, solver.call_count), (2, 2))

    def test_damaged_entry_is_rebuilt_and_fresh_and_cached_samples_share_roster(self):
        options = {"duration": 0.1, "warmup": 0, "cache_dir": self.cache}
        first = simulate(**options)
        key = first["replay_metadata"]["stage_keys"]["simulation"]
        path = self.cache / "simulation" / f"{key}.npz"
        path.write_bytes(b"interrupted output")
        repaired = simulate(**options)
        self.assertEqual(first["people"], repaired["people"])
        with patch("sim2rim.sim.replay._run", side_effect=AssertionError("entry still broken")):
            cached = simulate(**options)
            self.assertEqual(cached["people"], first["people"])
            self.assertNotIn("game", cached)

    def test_cached_ticks_prepare_at_a_new_rate_with_the_same_roster(self):
        cfg = ClipConfig(seed=2, duration=0.2, fps=30, start="inbound", environment="outdoor", court="wnba",
                         camera="tactical_wide", cache_dir=self.cache, render=False, mpfb=False)

        def scene(cfg, game, rng, folder, environment):
            return {"env": {"type": "outdoor"}, "people": [], "teams": [], "ball": {}, "court_style": {}, "hoop": {}}

        a, b = self.root / "a", self.root / "b"
        with patch("sim2rim.pipeline.randomize_scene", side_effect=scene):
            prepare_clip(cfg, a, progress=lambda _: None)
            with patch("sim2rim.sim.replay._run", side_effect=AssertionError("cache miss")):
                prepare_clip(replace(cfg, fps=60, camera="broadcast_main"), b, progress=lambda _: None)
        first, second = [json.loads((root / "scene.json").read_text()) for root in (a, b)]
        for field in ("people_meta", "defense_scheme", "clock", "replay_metadata"):
            self.assertEqual(first[field], second[field])
        with np.load(a / "gt.npz") as gt, np.load(b / "gt.npz") as other:
            for field in ("joints", "ball_pos", "ball_quat"):
                np.testing.assert_array_equal(gt[field], other[field][::2])

    def test_cli_baseline_and_archives_reopen_without_simulation(self):
        main(["replay", "--out", str(self.root), "--duration", "0.1", "--start", "inbound", "--solve-contacts",
              "--autonomous", "--weights", '{"make_layup": 1}'])
        path, baseline = self.root / "replay.npz", self.root / "baseline.npz"
        solved, raw = Replay.load(path), Replay.load(baseline)
        self.assertEqual(solved.events, raw.events)
        self.assertIn("after", solved.metadata["contacts"])
        self.assertNotIn("contacts", raw.metadata)
        self.assertNotIn("strategy", solved.metadata)
        folder = self.root / "again"
        with patch("sim2rim.sim.replay._run", side_effect=AssertionError):
            main(["replay", "--out", str(folder), "--load", str(path), "--compare", str(baseline)])
        self.assertEqual((folder / "index.html").read_bytes(), (self.root / "index.html").read_bytes())

    def test_directed_plan_beats_autonomy_and_legacy_v1_still_loads(self):
        raw = record(duration=0.1, warmup=0, autonomous=True, outcomes=["make_layup"])
        self.assertNotIn("strategy", raw.metadata)
        archive = self.root / "old.npz"
        raw.metadata.clear()
        raw.save(archive)
        with np.load(archive, allow_pickle=False) as data:
            self.assertNotIn("metadata", json.loads(str(data["metadata"])))
        loaded = Replay.load(archive)
        self.assertEqual(loaded.metadata, {})
        np.testing.assert_array_equal(loaded.frames[0]["joints"], raw.frames[0]["joints"])


if __name__ == "__main__":
    unittest.main()
