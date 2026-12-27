"""Labels, elbows and loose balls checked on the poses a clip publishes."""

import json
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from sim2rim.engine.anatomy import norm, unit
from sim2rim.engine.body import SWIVEL_RATE, _steady_pole
from sim2rim.engine.timeline import HZ, J
from sim2rim import simulate


def play(seed, **options):
    return simulate(8., HZ, seed, max_event_attempts=1, **options)


def poses(result):
    return (np.stack([f["joints"] for f in result["frames"]]),
            np.stack([f["ball_pos"] for f in result["frames"]]))


def body_gap(joints, ball):
    """Distance from the ball centre to each player's trunk line and head."""
    low, high = joints[:, :10, J["pelvis"]], joints[:, :10, J["neck"]]
    along = high-low
    u = ((ball[:, None]-low)*along).sum(-1)/(along*along).sum(-1)
    trunk = norm(ball[:, None]-low-np.clip(u, 0., 1.)[..., None]*along)
    return np.minimum(trunk, norm(ball[:, None]-joints[:, :10, J["head"]])).min()


class PublishedPose(unittest.TestCase):
    def test_shot_value_matches_the_published_shoes(self):
        for seed in (50024, 50059, 50083, 50111, 50120):
            with self.subTest(seed=seed):
                shots = [e["attrs"] for e in play(seed)["events"]
                         if e["type"] == "shot" and e["attrs"].get("points") in (2, 3)
                         and e["attrs"].get("foot_to_3pt_line_m") is not None]
                self.assertTrue(shots)
                for shot in shots:
                    self.assertEqual(shot["points"] == 3, shot["foot_to_3pt_line_m"] > 0., shot)

    def test_elbow_turns_gradually_as_the_arm_sweeps_past_its_pole(self):
        t = np.linspace(-1., 1., 81)
        direction = unit(np.column_stack((3.*t, np.full_like(t, .05), np.ones_like(t))))
        pole = np.tile([0., 0., 1.], (len(t), 1))

        def swing(p):
            radial = unit(p-direction*(p*direction).sum(1)[:, None])
            return np.arccos(np.clip((radial[1:]*radial[:-1]).sum(1), -1., 1.))

        travel = np.arccos(np.clip((direction[1:]*direction[:-1]).sum(1), -1., 1.))
        self.assertGreater(swing(pole).max(), .5)
        self.assertLess((swing(_steady_pole(direction, pole))-travel).max(), SWIVEL_RATE/HZ+1e-6)
        # A slow swivel is left exactly as requested.
        steady = np.tile([0., 1., 0.], (len(t), 1))
        np.testing.assert_array_equal(_steady_pole(direction, steady), steady)

    def test_elbows_do_not_snap_in_catches_and_lifts(self):
        # A steal, a tipoff, and two lifts from a dribble into an overhead pass.
        for seed, options in ((8117, dict(start="jump_ball")), (2027, dict(start="tipoff")),
                              (50011, {}), (50022, {})):
            with self.subTest(seed=seed):
                joints, _ = poses(play(seed, **options))
                elbows = joints[:, :10, [J["l_elbow"], J["r_elbow"]]]
                self.assertLess((norm(np.diff(elbows, axis=0))*HZ).max(), 18.)

    def test_ball_does_not_pass_through_a_player(self):
        # Made baskets, a ball bouncing out of bounds, and intercepted passes.
        for seed, options in ((5077, dict(start="halfcourt", outcomes=["steal_pass"])),
                              (1009, dict(start="running_bank")), (50145, {}),
                              (8117, dict(start="jump_ball")), (8117, dict(start="tipoff"))):
            with self.subTest(seed=seed):
                self.assertGreater(body_gap(*poses(play(seed, **options))), .15)

    @unittest.skipUnless(all(find_spec(name) for name in ("PIL", "cv2", "scipy")), "requires production extra")
    def test_action_segments_name_the_dataset_split(self):
        from sim2rim import ClipConfig
        from sim2rim.export.bulk import BulkSpec, plan_bulk
        from sim2rim.export.formats import write_events
        from sim2rim.pipeline_config import config_fingerprint

        rows = plan_bulk(BulkSpec(out_dir="unused", splits=dict(train=(0, 1), val=(10, 1), test=(20, 1))))
        self.assertEqual([r["config"]["split"] for r in rows], ["train", "val", "test"])
        self.assertEqual(config_fingerprint(ClipConfig(split="val")), config_fingerprint(ClipConfig()))
        with TemporaryDirectory() as root:
            for split, subset in (("train", "training"), ("val", "validation"), ("test", "testing"),
                                  ("extra", "extra"), (None, "training")):
                clip = dict(events=[], fps=30, clip_id="clip", **(dict(split=split) if split else {}))
                write_events(root, clip, [])
                saved = json.loads((Path(root) / "labels/events/action_segments_activitynet.json").read_text())
                self.assertEqual(saved["database"]["clip"]["subset"], subset)


if __name__ == "__main__":
    unittest.main()
