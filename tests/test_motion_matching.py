"""Exercise synthetic matching and contact solving on native recordings."""

import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np

from sim2rim.bridge import simulate
from sim2rim.core.skeleton import BONES, J
from sim2rim.pipeline import ClipConfig, config_fingerprint
from sim2rim.sim.matching import apply_matching, catalog_digest
from tools.motion_catalog import build


def field(result, name):
    return np.stack([f[name] for f in result["frames"]])


class MatchingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(folder.cleanup)
        cls.root = Path(folder.name)
        build(cls.root)
        cls.options = {"duration": 3, "seed": 1, "start": "layup", "motion_catalog": cls.root, "cache_dir": cls.root / "cache"}
        cls.matched = simulate(**cls.options, keep_baseline=True, fps=120)
        cls.original = cls.matched["baseline"]
        cls.solved = simulate(**cls.options, solve_contacts=True, fps=120)

    def test_launch_alignment_and_anatomy(self):
        info = self.matched["replay_metadata"]["matching"]
        json.dumps(info, allow_nan=False)
        self.assertEqual(info["clips_indexed"], 178)
        shot = next(e for e in self.original["events"] if e["type"] == "shot")
        layup = next(s for s in info["selections"] if s["action"] == "layup")
        self.assertEqual(layup["release"], shot["tick"])
        self.assertIn("approach", [c["role"] for c in layup["clips"]])
        finish = layup["clips"][-1]
        self.assertEqual(finish["anchors"]["release"][0], shot["tick"])
        self.assertEqual(finish["file"], "layup.npz")
        transition = next(c for c in layup["clips"] if c["role"] == "transition")
        catch = next(e for e in self.original["events"] if e["type"] == "catch")
        first_time = transition["source"][0]
        self.assertEqual(transition["anchors"]["catch"], [catch["tick"], first_time + catch["tick"] - transition["first"]])
        self.assertGreater(info["comparison"]["mean_joint_change_m"], .01)
        before = field(self.original, "joints")
        matched = field(self.matched, "joints")
        np.testing.assert_array_equal(before[:, :, J["pelvis"]], matched[:, :, J["pelvis"]])
        for side, label in enumerate("lr"):
            mask = field(self.original, "foot_contact")[:, :, side]
            for part in ("ankle", "heel", "toe"):
                k = J[f"{label}_{part}"]
                np.testing.assert_array_equal(before[mask][:, k], matched[mask][:, k])
        mask = field(self.original, "hand_contact").any(-1)
        np.testing.assert_array_equal(before[mask][:, :J["l_hip"]], matched[mask][:, :J["l_hip"]])
        approach = slice(catch["tick"] - 18, catch["tick"] + 1)
        player = catch["player"]
        np.testing.assert_array_equal(before[approach, player, :J["l_hip"]], matched[approach, player, :J["l_hip"]])
        for result in (self.matched, self.solved):
            after = field(result, "joints")
            for a, b in BONES:
                def length(joints, a=a, b=b):
                    return np.linalg.norm(joints[:, :, J[a]] - joints[:, :, J[b]], axis=-1)
                np.testing.assert_allclose(length(after), length(before), atol=3e-6)
            for key in ("ball_pos", "ball_vel", "ball_holder", "foot_contact", "hand_contact", "score", "action"):
                np.testing.assert_array_equal(field(self.original, key), field(result, key))
            for key in ("tick", "type", "player"):
                self.assertEqual([e[key] for e in self.original["events"]], [e[key] for e in result["events"]])

    def test_collision_correction_is_continuous_through_liftoff(self):
        # A shoe overlapping a nearby actor released its entire collision
        # correction on the tick after toe-off. A planted reach correction
        # could also leave the pelvis abruptly as the support foot changed.
        for start, outcome, actor, side, tick in (
            ("fullcourt_press", None, 1, "l", 121),
            ("halfcourt", "steal_pass", 1, "r", 177),
            ("halfcourt", "putback", 7, "l", 488),
        ):
            with self.subTest(start=start, outcome=outcome):
                options = dict(self.options, start=start, duration=6., outcomes=outcome)
                r = simulate(**options, solve_contacts=True, fps=120)
                p = field(r, "joints")[tick-12:tick+12, actor]
                for part in ("knee", "ankle"):
                    change = np.diff(p[:, J[f"{side}_{part}"]], n=2, axis=0)*120
                    self.assertLess(np.linalg.norm(change, axis=1).max(), 18.)
                after = r["replay_metadata"]["contacts"]["after"]
                self.assertLess(after["hand_gap_m"], .001)
                self.assertLess(after["grounded_slide_mps"], .025)

    def test_euro_step_defender_lifts_the_swing_foot_without_knee_snap(self):
        options = dict(self.options, start="euro_step", duration=6.)
        result = simulate(**options, solve_contacts=True, fps=120)
        pose = field(result, "joints")[95:113, 1]
        # The defender's new closeout shifts toe-off by one tick. Anchor
        # the same eight unsupported samples to the actual transition.
        right = field(result, "foot_contact")[:, 1, 1]
        liftoff, = np.flatnonzero(right[94:104] & ~right[95:105])+95
        self.assertFalse(right[liftoff:liftoff+8].any())
        velocity = np.diff(pose[:, J["r_knee"]], axis=0)*120
        self.assertLess(np.linalg.norm(velocity, axis=-1).max(), 16.)
        self.assertLess(np.linalg.norm(np.diff(velocity, axis=0), axis=-1).max(), 8.)
        self.assertGreater(pose[9, J["r_toe"], 2], .04)
        for a, b in (("r_hip", "r_knee"), ("r_knee", "r_ankle")):
            length = np.linalg.norm(pose[:, J[a]]-pose[:, J[b]], axis=-1)
            self.assertLess(np.ptp(length), 3e-6)

    def test_dunk_recovery_takes_one_side_of_the_ball(self):
        from sim2rim.sim.constraints import _pads
        result = simulate(**dict(self.options, start="onehand_dunk", duration=6.),
                          solve_contacts=True, fps=120)
        frames = slice(270, 290)
        pose = field(result, "joints")[frames]
        self.assertFalse(field(result, "hand_contact")[frames, 0, 1].any())
        for part in ("r_hand", "r_wrist"):
            velocity = np.diff(pose[:, 0, J[part]], axis=0)*120
            self.assertLess(np.linalg.norm(velocity, axis=-1).max(), 9.)
            self.assertLess(np.linalg.norm(np.diff(velocity, axis=0), axis=-1).max(), 3.)
        gap, _ = _pads(pose, field(result, "ball_pos")[frames], result["court"].ball_radius)
        self.assertGreater(gap[:, 0, 1].min(), -.001)
        contacts = result["replay_metadata"]["contacts"]
        self.assertGreater(contacts["before"]["free_hand_overlap_m"], .08)
        self.assertLess(contacts["after"]["hand_gap_m"], .001)

    def test_free_throw_and_contest(self):
        for start in ("free_throw", "halfcourt"):
            options = dict(self.options, start=start, duration=3.0)
            with self.subTest(start=start):
                result = simulate(**options, fps=120)
                names = {s["action"] for s in result["replay_metadata"]["matching"]["selections"]}
                self.assertIn("free_throw" if start == "free_throw" else "contest", names)

    def test_running_contest_preserves_the_reach_during_a_short_stride(self):
        for outcome in ("foul_shooting", "and_one"):
            with self.subTest(outcome=outcome):
                options = dict(self.options, start="halfcourt", outcomes=[outcome])
                result = simulate(**options, fps=120, solve_contacts=True, keep_baseline=True)
                native = result["baseline"]
                actor = next(e["player"] for e in result["events"] if e["type"] == "contest")
                # A seven-tick stride was squeezing a 52-tick contest leap
                # between toe-off and touchdown, snapping the hand upward.
                self.assertTrue(field(native, "airborne")[72:79, actor].all())
                selections = result["replay_metadata"]["matching"]["selections"]
                self.assertFalse(any(s["action"] == "contest" and s["player"] == actor
                                     and s["start"] <= 73 <= s["end"] for s in selections))
                hand = field(result, "joints")[66:81, actor, J["r_hand"]]
                self.assertLess(np.linalg.norm(np.diff(hand, axis=0), axis=1).max()*120, 12.)
                for key in ("foot_contact", "hand_contact", "action", "ball_pos"):
                    np.testing.assert_array_equal(field(native, key), field(result, key))

    def test_projection_uses_native_hands(self):
        info = self.solved["replay_metadata"]["contacts"]
        self.assertLess(info["after"]["foot_slide_mps"], .01)
        self.assertLessEqual(info["after"]["body_intersections"], info["before"]["body_intersections"])
        ball = field(self.solved, "ball_pos")
        joints = field(self.solved, "joints")
        mask = field(self.solved, "hand_contact")
        palms = joints[:, :, [J["l_hand"], J["r_hand"]]]
        distances = np.linalg.norm((palms - ball[:, None, None])[mask], axis=-1)
        np.testing.assert_allclose(distances, self.solved["court"].ball_radius, atol=.001)

    def test_mirrored_takeoff_and_cut(self):
        result = simulate(**self.options, fps=120, hand="left")
        layup = next(s for s in result["replay_metadata"]["matching"]["selections"] if s["action"] == "layup")
        self.assertEqual(layup["clips"][-1]["file"], "layup_mirrored.npz")
        cut = layup["start"] - 8
        result["frames"][cut]["cut"] = True
        original = field(result, "joints")
        apply_matching(result["frames"], result["events"], result["people"], self.root)
        np.testing.assert_array_equal(original[:cut], field(result, "joints")[:cut])

    def test_tick_cache_across_fps(self):
        with patch("sim2rim.sim.constraints.solve_contacts", side_effect=AssertionError("recomputed contacts")), \
             patch("sim2rim.sim.matching.apply_matching", side_effect=AssertionError("recomputed matching")):
            for fps in (24, 30, 60):
                sampled = simulate(**self.options, fixed_clock=True, solve_contacts=True, fps=fps)
                np.testing.assert_array_equal(field(sampled, "joints"), field(self.solved, "joints")[::120 // fps])
        self.assertEqual(set(self.solved["replay_metadata"]["stage_keys"]), {"simulation", "matching", "contacts"})

    def test_fingerprint_includes_clip_content(self):
        cfg = ClipConfig(motion_catalog=self.root)
        fingerprint = config_fingerprint(cfg)
        self.assertEqual(fingerprint, config_fingerprint(replace(cfg, motion_catalog=self.root / "manifest.json")))
        self.assertNotEqual(fingerprint, config_fingerprint(replace(cfg, solve_contacts=True)))
        path = self.root / "layup.npz"
        contents = path.read_bytes()
        try:
            path.write_bytes(contents + b"edit")
            self.assertNotEqual(fingerprint, config_fingerprint(cfg))
        finally:
            path.write_bytes(contents)
        with self.assertRaisesRegex(ValueError, "Invalid clip filename"):
            data = json.loads((self.root / "manifest.json").read_text())
            data["clips"][0]["file"] = "../invalid.npz"
            path = self.root / "bad.json"
            path.write_text(json.dumps(data))
            catalog_digest(path)
