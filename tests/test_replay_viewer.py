"""Offline diagnostics share the batch tools' geometry and exact tick coordinates."""

import json
import tempfile
import unittest
from copy import deepcopy
from dataclasses import replace
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch

import numpy as np

from sim2rim import scorecard
from sim2rim.core.skeleton import J
from sim2rim.replay_diagnostics import audit_inputs, pose_findings, scorecard_findings
from sim2rim.sim.action_capture import _encounter_shape
from sim2rim.sim.replay import Replay, record
from sim2rim.viewer import write_viewer


class ReplayViewerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.source = record(duration=0.1, seed=2, start="inbound")

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.play = replace(self.source, frames=deepcopy(self.source.frames), game=None)

    def _payload(self, **kwargs):
        path = self.root / "index.html"
        write_viewer(self.play, path, **kwargs)
        page = path.read_text(encoding="utf-8")
        self.assertNotIn("__REPLAY_JSON__", page)
        self.assertNotIn("<script src=", page)
        return json.loads(
            page.split('<script id="replay-data" type="application/json">')[1].split("</script>")[0]
        )

    def test_single_replay_and_comparison_geometry(self):
        self.assertIsNone(self._payload()["baseline"])
        self.play.start = "</script><button>Unsafe</button>"
        self.play.frames[4]["joints"][0] = self.play.frames[4]["joints"][1]
        data = self._payload(baseline=self.source)
        self.assertEqual(data["start"], self.play.start)
        self.assertEqual(data["baseline"]["start"], "inbound")
        self.assertEqual(len(data["frames"]), len(data["baseline"]["frames"]))
        self.assertTrue(data["frames"][4]["overlaps"])
        self.assertTrue(any(i["type"] == "body_overlap" for i in data["issues"]))
        frame = np.array(data["frames"][4]["joints"])
        locations, radii = _encounter_shape(frame)
        points = []
        for a, b, profile in data["volumes"]:
            points.extend(np.linspace(frame[:, J[a]], frame[:, J[b]], len(profile)))
        np.testing.assert_allclose(np.stack(points, axis=1), locations, atol=1e-10)
        np.testing.assert_array_equal(np.concatenate([p[2] for p in data["volumes"]]), radii)

    def test_reject_mismatched_comparisons(self):
        for other in (
            replace(self.play, frames=self.play.frames[1:]),
            replace(self.play, court=replace(self.play.court, length=20)),
        ):
            with self.assertRaisesRegex(ValueError, "same court and tick count"):
                self._payload(baseline=other)
        with self.assertRaisesRegex(ValueError, "requires a comparison"):
            self._payload(baseline_pose_audit=self.root)

    def test_scorecard_jumps_to_deepest_offending_tick_and_uses_action_gate(self):
        for tick, depth in ((2, -0.04), (8, -0.12)):
            self.play.frames[tick]["joints"][3, J["l_toe"], 2] = depth
        row = next(
            i for i in scorecard_findings(self.play) if i["type"] == "floor_pen" and i["tick"] == 8
        )
        self.assertEqual(row["player"], 3)
        inputs, _ = audit_inputs(self.play)
        body, arms, palm = scorecard.frame_metrics(
            self.play.frames, 120, inputs["height"], json.loads(inputs["events"])
        )
        stats = scorecard.aggregate(
            [{"ok": True, "acts": inputs["action"], "body": body, "arms": arms, "palm": palm}]
        )
        self.assertEqual(
            row["statistic"], scorecard.check(row["action"], stats[row["action"]])["floor_pen"]
        )

    @unittest.skipUnless(find_spec("scipy") and find_spec("trimesh"), "requires the production extra")
    def test_pose_audit_round_trip_retains_player_side_and_rejects_stale_motion(self):
        from tools.realism import audit_clip, pose_audit

        path = self.root / "replay.npz"
        audit = self.root / "report"
        self.play.save(path)
        rules = list(pose_audit.RULES)
        measures = np.full((len(self.play.frames), 2, len(rules)), np.nan, np.float32)
        measures[:, :, rules.index("elbow_flex")] = 80
        measures[2, 0, rules.index("wrist_bend")] = 60
        measures[7, 1, rules.index("wrist_bend")] = 70
        with patch.object(audit_clip, "measure_player", return_value=measures) as measure:
            audit_clip.main([str(path), "body.npz", "--player", "2", "--output", str(audit)])
        self.assertEqual(measure.call_args.args[0]["fps"], 120)
        self.assertEqual(audit_inputs(Replay.load(path))[1], audit_inputs(self.play)[1])
        result = self._payload(pose_audit=audit)
        (finding,) = result["audit"]
        self.assertEqual(
            (finding["tick"], finding["player"], finding["side"], finding["value"]), (7, 2, "r", 70)
        )
        self.play.frames[5]["joints"][2, J["neck"], 2] += 0.001
        with self.assertRaisesRegex(ValueError, "does not match"):
            pose_findings(self.play, audit)

    @unittest.skipUnless(find_spec("scipy") and find_spec("trimesh"), "requires the production extra")
    def test_audit_reads_production_scene_and_uses_recorded_court(self):
        from tools.realism import audit_clip, pose_audit

        path = self.root / "gt.npz"
        report = self.root / "report"
        data, _ = audit_inputs(self.play)
        np.savez(path, **{k: data[k] for k in ("ball_pos", "ball_holder", "joints", "cut")})
        scene = {
            "people_meta": self.play.people,
            "events": self.play.events,
            "court": "wnba",
            "fps": 30,
            "action_labels": data["action"].tolist(),
        }
        (self.root / "scene.json").write_text(json.dumps(scene), encoding="utf-8")
        measures = np.zeros((len(self.play.frames), 2, len(pose_audit.RULES)), np.float32)
        with patch.object(audit_clip, "measure_player", return_value=measures) as measure:
            audit_clip.main([str(path), "身体.npz", "--player", "1", "--output", str(report)])
        self.assertEqual(measure.call_args.args[3].name, "wnba")
        self.assertEqual(measure.call_args.args[0]["fps"], 30)
        self.assertEqual((report / "models.txt").read_text(encoding="utf-8"), "身体\n")
