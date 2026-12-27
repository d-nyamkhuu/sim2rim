"""Small deterministic proposal fixtures. No downloads, GPUs, video or Torch required."""

import json
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path

if not (find_spec("cv2") and find_spec("scipy")):
    raise unittest.SkipTest("requires production")

import numpy as np

from tools.evaluation import player_detector as d


def example(n=2):
    boxes = np.array([[20 * i, 0, 20 * i + 20, 60] for i in range(n)], float)
    logits = np.linspace(-1, 1, n, dtype=np.float32)
    features = np.stack((-logits, np.ones_like(logits)), 1)
    return d.Regions(boxes, logits, features)


class PlayerDetectorTest(unittest.TestCase):
    def test_score_and_gradient(self):
        regions = example()
        pool = d.Pool.from_examples([(regions, regions.boxes[:1]), (regions, np.empty((0, 4)))])
        self.assertEqual(pool.labels.tolist(), [True, False, False, False])
        self.assertEqual(regions.ranked(), regions.ranked(np.zeros(2)))
        pool = d.Pool.from_examples([(regions, regions.boxes[:1])])
        fitted = d.fit({1: pool}, 17)
        self.assertEqual(regions.ranked()[0][1], regions.boxes[1].tolist())
        self.assertEqual(regions.ranked(fitted)[0][1], regions.boxes[0].tolist())
        background = d.Pool.from_examples([(regions, np.empty((0, 4)))])
        with self.assertRaisesRegex(ValueError, "positive and negative"):
            d.fit({0: background}, 17)

    def test_equal_sampling_budget(self):
        regions = example(20)
        pool = d.Pool.from_examples([(regions, regions.boxes[:5])])
        for n in (1, 2):
            draws = pool.draw(np.random.default_rng(17), n)
            self.assertEqual(draws.shape, (300, 64 // n))
            self.assertTrue((pool.labels[draws].sum(1) == 16 // n).all())
            np.testing.assert_array_equal(draws, pool.draw(np.random.default_rng(17), n))
            self.assertFalse(np.array_equal(draws, pool.draw(np.random.default_rng(23), n)))

    def test_folds_predictions_and_deployment(self):
        regions = example(101)
        groups = {"one": ["a", "b"], "two": ["c"]}
        frames = [d.t.Frame(g, 0, "wide", "reset", None, regions.boxes[:1], [None]) for g in "abc"]
        pool = d.Pool.from_examples([(regions, regions.boxes[:1])])
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder) / "run"
            report = d.experiment(out, frames, [regions] * 3, groups, {"single": pool, "varied": pool}, 17)
            self.assertEqual(report["folds"]["one"]["real_train"], ["c"])
            self.assertEqual(report["folds"]["two"]["real_train"], ["a", "b"])
            self.assertEqual(len(report["deployment"]), 5)
            self.assertEqual(report["results"]["pretrained"]["all"]["ap50"], 0)
            self.assertEqual(report["results"]["mixed-varied"]["all"]["players"], 3)
            for name, digest in report["heads_sha256"].items():
                self.assertEqual(d.t.digest(out / name), digest)
            for name, count in (("detections", 100), ("uncapped", 101)):
                rows = [json.loads(s) for s in (out / (name + ".jsonl")).read_text().splitlines()]
                self.assertEqual(len(rows), 18)
                for row in rows:
                    self.assertEqual(len(row["detections"]), count)
                    self.assertIn(row["game"], groups[row["game_id"]])
                    fold = report["folds"][row["game_id"]]
                    self.assertNotIn(row["game"], fold["real_train"])
                    if name == "uncapped" and row["condition"] != "pretrained":
                        weights = np.load(out / fold["checkpoints"][row["condition"]])
                        self.assertEqual(row["detections"], json.loads(json.dumps(regions.ranked(weights))))

    def test_first_annotation_limits_training_only(self):
        frames = [d.t.Frame(g, i, "wide", "reset", None, None, []) for g in "abc" for i in (50, 12)]
        eligible = d.eligible_frames(frames, first_only=True)
        self.assertEqual(eligible, [1, 3, 5])
        splits = list(d.training_sets(frames, {"one": ["a", "b"], "two": ["c"]}, eligible))
        self.assertEqual(splits, [("one", [5], [0, 1, 2, 3]), ("two", [1, 3], [4, 5])])

    def test_stages_reset_momentum_and_share_draws(self):
        regions = example(8)
        pool = d.Pool.from_examples([(regions, regions.boxes[:3])])
        first = d.fit({0: pool}, 17)
        common = {"pretrained": None, "synthetic-varied": first.copy()}
        heads = d.real_heads(pool, {"varied": pool}, common, 17, staged=True)
        np.testing.assert_array_equal(heads["real"], first)
        np.testing.assert_array_equal(common["synthetic-varied"], first)
        np.testing.assert_array_equal(heads["real-then-real"], heads["synthetic-varied-then-real"])
        self.assertFalse(np.array_equal(heads["real-then-real"], first))

    def test_prediction_uses_native_coordinates_and_warns_on_partial_reads(self):
        from types import SimpleNamespace
        from unittest.mock import patch

        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            args = SimpleNamespace(head=path/"head.npy", device="cpu", weights=None, image=None, video="clip", out=path/"out.jsonl", min_score=None)
            args.video = path / "clip.mp4"
            args.video.touch()
            np.save(args.head, np.zeros(1798, np.float32))
            regions = example()
            regions.features = np.zeros((2, 1798), np.float32)
            with patch.object(d, "Extractor") as extractor, patch.object(d.cv2, "VideoCapture") as video:
                extractor.return_value.return_value = regions
                extractor.return_value.info = {"test": True}
                stream = video.return_value
                stream.isOpened.return_value = True
                stream.get.return_value = 2
                stream.read.side_effect = [(True, np.zeros((720, 1280, 3), np.uint8)), (False, None)]
                with self.assertWarnsRegex(UserWarning, "truncation"):
                    d.predict(args)
                stream.release.assert_called_once()
                self.assertEqual(extractor.return_value.call_args.args[0].shape, (360, 640, 3))
                row = json.loads(args.out.read_text())
                self.assertEqual(row["detections"], [[1.0, [40, 0, 80, 120]], [-1.0, [0, 0, 40, 120]]])

                meta = json.loads((path / "out.jsonl.meta.json").read_text())
                self.assertEqual(meta["count_status"], "mismatch")
                self.assertEqual((meta["expected_frames"], meta["decoded_frames"]), (2, 1))
                self.assertEqual(meta["head_sha256"], d.t.digest(args.head))
                self.assertEqual((row["width"], row["height"], row["coordinates"]), (1280, 720, "decoded_xyxy_pixels"))

                args.out = path / "odd.jsonl"
                stream.get.return_value = 0
                stream.read.side_effect = [(True, np.zeros((360, 320, 3), np.uint8)), (False, None)]
                with self.assertWarnsRegex(UserWarning, "Non-16:9"):
                    d.predict(args)
                meta = json.loads((path / "odd.jsonl.meta.json").read_text())
                self.assertEqual(meta["count_status"], "unknown")

                args.out = path / "retry.jsonl"
                stream.read.side_effect = [(False, None)]
                with self.assertRaisesRegex(ValueError, "No decodable"):
                    d.predict(args)
                self.assertFalse(args.out.exists())

                args.image = path / "test.png"
                args.out = path / "image.jsonl"
                args.min_score = 0
                d.cv2.imwrite(str(args.image), np.zeros((360, 640, 3), np.uint8))
                d.predict(args)
                self.assertEqual(json.loads(args.out.read_text())["detections"], [[1.0, [20, 0, 40, 60]]])
                meta = json.loads((path / "image.jsonl.meta.json").read_text())
                self.assertEqual(meta["count_status"], "matched")
                self.assertEqual(meta["source_sha256"], d.t.digest(args.image))
                self.assertEqual(meta["min_score"], 0)
                self.assertEqual(meta["detector_sha256"], d.t.digest(Path(d.__file__)))
                self.assertEqual(meta["extractor"], {"test": True})
                self.assertEqual(meta["export_sha256"], d.t.digest(args.out))

    def test_unique_labels_respect_partial_players_and_proposal_order(self):
        # Two halves touching the image boundary each meet the exact 0.50 IoU cutoff.
        r = example(2)
        target = np.array([[0, 0, 40, 60]], float)
        ordinary = d.Pool.from_examples([(r, target)])
        self.assertEqual(ordinary.labels.tolist(), [True, True])
        unique = d.Pool.from_examples([(r, target)], one_to_one=True)
        self.assertEqual(unique.labels.tolist(), [False, True])
        r.logits[:] = 0
        self.assertEqual(d.Pool.from_examples([(r, target)], one_to_one=True).labels.tolist(), [True, False])
        empty = d.Pool.from_examples([(r, np.empty((0, 4)))], one_to_one=True)
        self.assertFalse(empty.labels.any())

    def test_unique_labels_match_second_best_unclaimed_player(self):
        # The second proposal's best match is already taken. A neighboring player still qualifies.
        r = example(3)
        r.boxes[:] = [[0, 0, 12, 60], [4, 0, 24, 60], [12, 0, 32, 60]]
        r.logits[:] = [3, 2, 1]
        target = np.array([[0, 0, 20, 60], [10, 0, 30, 60]], float)
        pool = d.Pool.from_examples([(r, target)], one_to_one=True)
        self.assertEqual(pool.labels.tolist(), [True, True, False])
