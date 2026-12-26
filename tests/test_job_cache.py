"""Production marker behavior with small real simulations and exports."""
from dataclasses import replace
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from sim2rim import ClipConfig, generate_clip
from sim2rim.clip import view_dirs
from sim2rim.pipeline import config_fingerprint, is_clip_done, is_phase_done


def small_scene(cfg, game, rng, folder, environment):
    root = Path(folder) / "assets"
    root.mkdir()
    (root / "ball.png").write_bytes(b"texture")
    return dict(env=dict(type=environment), teams=[], ball=dict(texture="assets/ball.png"), court_style={}, hoop={})


class JobTests(unittest.TestCase):
    def setUp(self):
        directory = self.enterContext(tempfile.TemporaryDirectory())
        self.root = Path(directory) / "clip"
        self.cfg = ClipConfig(seed=1, duration=.1, fps=30, start="inbound", environment="outdoor", court="nba",
                              cameras=["broadcast_main", "tactical_wide"], width=320, height=180, quality="preview",
                              mpfb=False, render=False, formats=["events"], overlay=False)
        self.enterContext(patch("sim2rim.pipeline.randomize_scene", side_effect=small_scene))

    def run_phase(self, phase, cfg=None):
        return generate_clip(cfg or self.cfg, self.root, progress=lambda _: None, phase=phase)

    def test_fingerprint(self):
        same = replace(self.cfg, blender_cmd="another host", cache_dir=self.root, formats=[], max_event_attempts=100)
        key = config_fingerprint(self.cfg)
        self.assertEqual(config_fingerprint(same), key)
        for option, value in dict(autonomous=True, solve_contacts=True, scenario_share=.8, pace=1.5,
                                  cameras=["broadcast_left"], lens_distortion=True, id_pass=False,
                                  renderer="eevee", defense="press", required_event="pass").items():
            with self.subTest(option=option):
                self.assertNotEqual(config_fingerprint(replace(self.cfg, **{option: value})), key)

    def test_all_phases_without_blender_and_pruned_multiview_resume(self):
        cfg = replace(self.cfg, prune_intermediates=True)
        with patch("sim2rim.pipeline.run_blender", side_effect=AssertionError("unexpected Blender")):
            for phase in ("prepare", "cpu-build", "render", "finish"):
                self.run_phase(phase, cfg)
                self.assertTrue(is_phase_done(self.root, phase, cfg))
        self.assertFalse((self.root / "assets").exists())
        for folder in view_dirs(self.root):
            self.assertTrue(is_clip_done(folder, cfg))

    def test_mutated_products_in_either_view_invalidate_resume(self):
        self.run_phase("all")
        for folder in view_dirs(self.root):
            for name in ("scene.json", "gt.npz", "labels/master.jsonl", "labels/events/Labels-v2.json"):
                with self.subTest(view=folder, name=name):
                    path = Path(folder, name)
                    original = path.read_bytes()
                    path.write_bytes(b"bad")
                    self.assertFalse(is_clip_done(self.root, self.cfg))
                    self.assertFalse(is_clip_done(self.root))
                    path.write_bytes(original)
                    self.assertTrue(is_clip_done(self.root, self.cfg))
        (self.root / "multiview.json").write_text(json.dumps({"views": []}))
        self.assertFalse(is_clip_done(self.root, self.cfg))

    def test_changed_scene_invalidates_preparation(self):
        self.run_phase("prepare")
        path = Path(view_dirs(self.root)[1], "scene.json")
        data = json.loads(path.read_text())
        data["clip_config"]["lens_distortion"] = True
        path.write_text(json.dumps(data))
        self.assertFalse(is_phase_done(self.root, "prepare", self.cfg))
