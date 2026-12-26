"""Renderer labels must follow the same recorded motion at every output rate."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from rim import rules
from rim.timeline import HZ, JOINTS
from sim2rim.bridge import simulate
from sim2rim.core.skeleton import JOINTS as LABELS
from sim2rim.sim.events import EventNotFound


class ProductionBridge(unittest.TestCase):
    def test_preserves_native_pose_and_contacts(self):
        source = rules.simulate("inbound", seed=2, duration=1.2, court="fiba")
        with patch.object(rules, "simulate", return_value=source):
            result = simulate(1.2, 25, seed=2, start="inbound", court="fiba", board_shape="fan")
        frames = result["frames"]
        self.assertEqual(tuple(LABELS), JOINTS)
        self.assertEqual(result["court"].board_shape, "fan")
        self.assertEqual([p["pid"] for p in result["people"]], list(range(13)))
        expected = source.sample(25)
        for key, raw in [
            ("joints", "joints"),
            ("ball_pos", "ball"),
            ("ball_holder", "owner"),
            ("hand_contact", "hands"),
            ("foot_contact", "feet"),
        ]:
            np.testing.assert_array_equal([f[key] for f in frames], expected[raw])
        self.assertEqual(frames[0]["game_clock"], 600)
        self.assertEqual(frames[0]["pass_target"], 2)
        self.assertTrue(frames[0]["paused"])
        self.assertEqual(frames[-1]["possession"], 0)
        self.assertLess(frames[-1]["game_clock"], 600)

    def test_three_and_shot_measurements(self):
        result = simulate(2.4, HZ, 1, required_event="make_three")
        shot = next(e for e in result["events"] if e["type"] == "shot")
        f = result["frames"][shot["tick"]]
        self.assertEqual(f["action"][shot["player"]], "jump_shot")
        np.testing.assert_allclose(f["ball_vel"], shot["attrs"]["velocity"])
        self.assertGreater(shot["attrs"]["apex_m"], 3.0)
        self.assertGreater(shot["attrs"]["closest_defender_dist_m"], 0.0)
        self.assertEqual(shot["attrs"]["points"], 3)
        self.assertEqual(result["selection"]["type"], "made")
        i = result["selection"]["frame"]
        self.assertEqual(result["frames"][i - 1]["score"], (0, 0))
        self.assertEqual(result["frames"][i]["score"], (3, 0))
        q = np.stack([row["ball_quat"] for row in result["frames"]])
        np.testing.assert_allclose(np.linalg.norm(q, axis=1), 1.0)
        self.assertGreater(np.linalg.norm(q[shot["tick"]] - q[shot["tick"] + 1]), 0.0)

    def test_cache_reuses_ticks_and_repairs_corrupt_entry(self):
        with tempfile.TemporaryDirectory() as tmp:
            opts = {"duration": 1.2, "start": "transition", "seed": 2, "cache_dir": tmp}
            dense = simulate(fps=120, **opts)
            with patch.object(rules, "simulate", side_effect=AssertionError("expected cached replay")):
                slow = simulate(fps=24, **opts)
            for a, b in zip(dense["frames"][::5], slow["frames"], strict=True):
                for k in ("joints", "ball_vel", "ball_quat", "guarding_pid"):
                    np.testing.assert_array_equal(a[k], b[k])
                self.assertEqual(a["held_footwork"][1:], b["held_footwork"][1:])
            path = next(Path(tmp).rglob("*.npz"))
            path.write_bytes(b"corrupt")
            self.assertEqual(simulate(fps=24, **opts)["events"], slow["events"])

    def test_stoppages_and_unrealized_events(self):
        with self.assertRaises(EventNotFound) as exc:
            simulate(0.2, seed=3, required_event="make_three", max_event_attempts=2)
        self.assertEqual([a["seed"] for a in exc.exception.attempts], [3, rules.trial_seed(3, 1)])
        timeout = simulate(0.4, start="timeout")
        self.assertTrue(all(e["attrs"]["phase"] == "timeout" for e in timeout["events"]))
        self.assertTrue(all(f["paused"] for f in timeout["frames"]))
        violation = simulate(1.8, required_event="shot_clock_violation")
        self.assertEqual(violation["selection"]["type"], "violation")
        self.assertEqual(violation["frames"][-1]["buzzer_remaining"], 0.0)
