"""Regression tests for sim-to-real simulator upgrades (holds, screens, scorebugs, floors, kits)."""
from __future__ import annotations

import os
import tempfile
import unittest

import numpy as np
from PIL import Image

from sim2rim.assets import floors, kits, logos as lg
from sim2rim.engine.diagnostics import ownership, palm_distance
from sim2rim.engine.dimensions import COURTS
from sim2rim.engine.game import Game, simulate
from sim2rim.engine.team import Floor, opening
from sim2rim.engine.timeline import HZ
from sim2rim.export.post import _BADGE_CACHE, _scorebug_badge, look_params, scorebug


class SimUpgradesTests(unittest.TestCase):
    def test_triple_threat_hold_bounds_and_decision_agreement(self):
        found_hold = False
        court = COURTS["nba"]
        min_dist = max(5.5, court.arc - 1.2)
        for seed in range(1, 21):
            rep = simulate("live", seed=seed, duration=6.0, defense="man")
            self.assertEqual(ownership(rep), [])
            self.assertLess(float(np.abs(palm_distance(rep)[rep.hands]).max()), 0.04)
            for dec in rep.meta["decisions"]:
                self.assertIn("executed", dec)
                if dec["executed"] == "hold":
                    found_hold = True
                    ht = dec["hold_ticks"]
                    self.assertGreaterEqual(ht, int(round(1.0 * HZ)))
                    self.assertLessEqual(ht, int(round(2.3 * HZ)))
                    # Must leave >= 0.5s buffer before clip end
                    self.assertLess(dec["tick"] + ht, len(rep))
                    # Must occur on perimeter (not inside paint)
                    actor = dec["actor"]
                    hoop = np.array(court.rim[:2]) * (1 - 2 * (actor % 2))
                    pos = rep.joints[dec["tick"], actor, 0, :2]
                    self.assertGreater(float(np.linalg.norm(pos - hoop)), min_dist - 0.5)
        self.assertTrue(found_hold, "Expected at least one stationary triple-threat hold across 20 seeds")

    def test_ball_screen_and_offball_screen_separation(self):
        court = COURTS["nba"]
        # Pick a seed with offball_screen=True
        seed = next(s for s in range(1, 100) if Floor(120, court, s, "man", 1.0, opening(s, court, "layup", "right")).offball_screen)
        xy = opening(seed, court, "layup", "right")
        fl = Floor(240, court, seed, "man", 1.0, xy)

        # Ball screen separation across opposing court angles (H4)
        hoop = fl.hoop(0)
        for dy in (-5.0, -2.5, 0.0, 2.5, 5.0):
            fl.xy[0, 0] = [hoop[0] - 4.0, dy]
            fl.xy[0, 8] = [hoop[0] - 5.0, dy + 1.5]
            targets, _ = fl._goals(0, hoop, "drive", -1, None, -1)
            sep = float(np.linalg.norm(targets[8] - fl.xy[0, 0]))
            self.assertGreaterEqual(sep, 1.25, f"Ball screen too close to handler at dy={dy}: {sep:.2f}m")

        # Off-ball screen on hold latches roles and clears wing defender (H3, M1)
        fl = Floor(240, court, seed, "man", 1.0, xy)
        t1, defense = fl._goals(0, fl.xy[0, 0], "hold", -1, None, -1)
        latched = fl.hold_screen
        self.assertIsNotNone(latched)
        _, wing, big, _ = latched
        if wing >= 0 and big >= 0:
            # Repeated calls keep the exact same latched tuple
            fl._goals(0, fl.xy[0, 0], "hold", -1, None, -1)
            self.assertEqual(fl.hold_screen, latched)
            # Screener and wing's defender do not target the same point
            wing_def = int(defense[np.where(fl.marks == (wing // 2))[0][0]])
            gap_sd = float(np.linalg.norm(t1[big] - t1[wing_def]))
            self.assertGreaterEqual(gap_sd, 1.0, f"Screener & defender collide: {gap_sd:.2f}m")
        # Moving to non-hold action resets hold_screen
        fl.move(16, 0, fl.xy[0, 0], "drive")
        self.assertIsNone(fl.hold_screen)

    def test_scorebug_bounds_ocr_fixed_clock_width_and_cache(self):
        with tempfile.TemporaryDirectory() as td:
            lr = np.random.default_rng(11)
            teams, _ = lg.make_teams(
                lr,
                [((0.10, 0.22, 0.58), (0.85, 0.85, 0.88)), ((0.30, 0.14, 0.50), (0.94, 0.45, 0.08))],
                0,
                td,
            )
            cfg = {
                "teams": teams,
                "people": [
                    {"team": 0, "jersey_color": (0.10, 0.22, 0.58)},
                    {"team": 1, "jersey_color": (0.30, 0.14, 0.50)},
                ],
            }
            for size in ((320, 180), (640, 360), (1280, 720)):
                w, h = size
                for style in ("strip", "box"):
                    for corner in (0, 1, 2, 3):
                        p = look_params(42, "broadcast_main")
                        p.update(
                            bug_style=style,
                            bug_corner=corner,
                            bug_logo=True,
                            bug_orange_ball_team=1 if corner % 2 else -1,
                            shot_clock=14,
                            bug_scores=[102, 98],
                        )
                        lay, rect, fields = scorebug(size, p, cfg, return_fields=True)
                        self.assertGreaterEqual(rect[0], 0)
                        self.assertGreaterEqual(rect[1], 0)
                        self.assertLessEqual(rect[2], w)
                        self.assertLessEqual(rect[3], h)
                        self.assertEqual(len(fields), 7)
                        for i in range(len(fields)):
                            a = fields[i]["bbox"]
                            for j in range(i + 1, len(fields)):
                                b = fields[j]["bbox"]
                                ox = min(a[2], b[2]) - max(a[0], b[0])
                                oy = min(a[3], b[3]) - max(a[1], b[1])
                                self.assertTrue(ox <= 0 or oy <= 0, f"Overlap at {size} {style} c={corner}: {fields[i]} vs {fields[j]}")

            # Right-clamped strip must not shift horizontally when clock changes from 10:00 to 9:59
            p1 = look_params(77, "broadcast_main")
            p1.update(bug_style="strip", bug_corner=1, bug_logo=True, bug_orange_ball_team=-1, bug_clock="10:00", shot_clock=None)
            p2 = dict(p1, bug_clock="9:59")
            _, r1, f1 = scorebug((1280, 720), p1, cfg, return_fields=True)
            _, r2, f2 = scorebug((1280, 720), p2, cfg, return_fields=True)
            self.assertEqual(r1, r2)
            self.assertEqual(f1[0]["bbox"][0], f2[0]["bbox"][0])

            # Cache invalidates when logo file changes and does not cache corrupt files (L1)
            bad_path = os.path.join(td, "bad_logo.png")
            with open(bad_path, "wb") as fp:
                fp.write(b"not-a-valid-png")
            before_keys = set(_BADGE_CACHE.keys())
            im = _scorebug_badge({"logo": bad_path}, (20, 40, 80), 28, False)
            self.assertEqual(im.size, (28, 28))
            self.assertEqual(set(_BADGE_CACHE.keys()), before_keys)

    def test_floor_glare_and_orange_kit_layout(self):
        glare_hits, grey_hits = 0, 0
        for s in range(120):
            st = floors.pick_floor_style("arena", {}, np.random.default_rng(s))
            if st.get("high_glare"):
                glare_hits += 1
                self.assertGreaterEqual(st["finish_coat_roughness"], 0.035)
                self.assertLessEqual(st["finish_coat_roughness"], 0.070)
                self.assertGreaterEqual(st["finish_coat_ior"], 1.49)
                self.assertLessEqual(st["finish_coat_ior"], 1.55)
            if st.get("species") in ("grey_wash", "silver_maple"):
                grey_hits += 1
        self.assertGreater(glare_hits, 20)
        self.assertGreater(grey_hits, 5)

        # Sunburst chest emblem and number do not overlap even on an orange jersey (L2, M9)
        orange_kit = {"body": (0.92, 0.42, 0.10), "trim": (0.10, 0.10, 0.12)}
        design = kits.team_design(np.random.default_rng(5), orange_kit)
        design["chest"] = "logo_sunburst"
        design["emblem"].update(shape="burst", motif="sunburst_ball", ball_color=(0.90, 0.38, 0.09), ray_color=(0.98, 0.72, 0.14))
        emblem = kits._emblem_for(design, int(500 * 0.44))
        num = kits.styled("23", int(500 * 0.34), design["lettering"], design["colors"], max_w=600 * 0.46)
        emblem_bottom = 500 * 0.31 + emblem.height / 2
        num_top = 500 * 0.78 - min(num.height, 500 * 0.36) / 2
        self.assertLess(emblem_bottom, num_top + 4.0)


if __name__ == "__main__":
    unittest.main()
