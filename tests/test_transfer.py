"""Offline tests of the transfer protocol. No private footage or weights required."""

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np

from tools.evaluation import transfer as t


class TransferTest(unittest.TestCase):
    def test_annotation_manifest(self):
        games, rows = t.read_labels(t.HERE / "nba_players.csv", t.HERE / "nba_sources.json")
        self.assertEqual(set(games), {"doncic", "james", "jokic"})
        self.assertEqual([len(r) for r in rows.values()], [8] * 3)
        self.assertEqual(sum(len(b) for game in rows.values() for _, _, b in game.values()), 187)
        for game in rows.values():
            for _, _, boxes in game.values():
                self.assertLessEqual(len(boxes), 10)

    def test_duplicate_recording_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "sources.json"
            path.write_text(json.dumps({"one": {"sha256": "same"}, "two": {"sha256": "same"}}))
            with self.assertRaisesRegex(ValueError, "distinct"):
                t.read_labels(None, path)

    def test_ranking_matches_each_player_once_and_keeps_background(self):
        box = [0, 0, 30, 75]
        boxes = np.array([box, [80, 100, 100, 140]])
        frame = t.Frame("game", 0, "wide", "shot", None, boxes, [1.0, None])
        empty = t.Frame("game", 1, "tight", "shot", None, np.empty((0, 4)), [])
        result = t.evaluate([(frame, [(0.2, box), (0.8, box), (-0.1, boxes[1])]), (empty, [(0.9, box)])])
        # Ordered as FP, TP, duplicate FP, TP below threshold. AP includes all four predictions.
        self.assertEqual(result["all"]["ap50"], 0.5)
        self.assertEqual(result["all"]["precision"], 1 / 3)
        self.assertEqual(result["all"]["recall"], 0.5)
        self.assertEqual(result["height_at_720p"]["150-249"]["tp"], 1)
        self.assertEqual(result["height_at_720p"]["80-149"]["recall"], 0)
        self.assertIsNone(result["height_at_720p"]["<80"]["recall"])
        self.assertEqual(result["apparent_heights_per_second"]["1-2"]["tp"], 1)
        self.assertEqual(result["apparent_heights_per_second"]["unknown"]["players"], 1)
        self.assertEqual(result["camera"]["tight"]["fp"], 1)
        self.assertIsNone(result["camera"]["tight"]["ap50"])
        self.assertEqual(result["motion"]["shot"]["players"], 2)
        self.assertEqual(t.scores(2, [])["ap50"], 0.0)

    def test_features_training_and_dense_detector(self):
        image = np.random.default_rng(1).integers(0, 256, (360, 640), dtype=np.uint8)
        boxes = np.array([[310, 100, 350, 180]])
        positive, negative = t.features([(image, boxes)], 2, 11)
        self.assertEqual(positive.shape, (2, 756))
        self.assertEqual(negative.shape, (8, 756))
        model = t.fit([(positive, negative)])
        self.assertGreater(np.mean(positive @ model[:-1]), np.mean(negative @ model[:-1]))
        detections = t.detect(image, model)
        self.assertGreater(len(detections), 0)
        self.assertLessEqual(len(detections), 100)
        self.assertEqual(t.apparent_speeds(image, image, boxes, 30), [0.0])

    def test_timing_requires_evidence(self):
        with tempfile.TemporaryDirectory() as folder:
            clip = Path(folder)
            self.assertEqual(t.render_cost(clip), (None, None))
            log = clip / "blender_rgb.log"
            log.write_text("cycles device OPTIX ['NVIDIA A10']\n[sim2rim   10.5s] rgb done\n")
            self.assertEqual(t.render_cost(clip), ("NVIDIA A10", 10.5))
            log.write_text("cycles device CPU\n[sim2rim 10.5s] rgb done")
            self.assertEqual(t.render_cost(clip), ("cpu", 0.0))

    def test_usable_time_excludes_fully_occluded_frames(self):
        with tempfile.TemporaryDirectory() as folder:
            clip = Path(folder)
            (clip / "labels").mkdir()
            scene = {"camera": "test", "width": 640, "height": 360, "seed": 0, "fps": 30, "n_frames": 2}
            (clip / "scene.json").write_text(json.dumps(scene))
            player = {"category": "player", "in_view": True, "bbox": [10, 10, 50, 90], "visible_pixels": 0}
            visible = {**player, "visible_pixels": 800, "bbox_visible": [20, 15, 45, 85]}
            with (clip / "labels/master.jsonl").open("w") as f:
                for i, objects in enumerate(([player], [player, visible])):
                    name = f"{i}.png"
                    cv2.imwrite(str(clip / name), np.zeros((360, 640), np.uint8))
                    print(json.dumps({"frame": i, "image": name, "objects": objects}), file=f)
            ledger = []
            frames = list(t.synthetic_frames(clip, ledger))
            self.assertEqual(len(frames), 1)
            self.assertEqual(frames[0][1].tolist(), [visible["bbox_visible"]])
            self.assertEqual(ledger[0]["usable_seconds"], 1 / 30)
            self.assertIsNone(ledger[0]["gpu_seconds"])

    def test_domain_membership_by_held_game(self):
        # Tag each source's feature matrix with its own identity, then inspect every call to fit.
        games = {"first": {"fps": 30}, "second": {"fps": 30}}
        rows = {name: {0: None} for name in games}
        records = [t.Frame(g, 0, "wide", "shot", None, np.empty((0, 4)), []) for g in games]
        tags = [(np.full((1, 1), i), np.full((1, 1), -i)) for i in (1, 2, 3)]
        fitted = []

        def fake_features(frames, repeats, seed):
            list(frames)
            return tags.pop(0)

        def fake_synthetic(root, ledger):
            ledger.append({"usable_seconds": 4, "gpu_seconds": 30})
            return []

        def fake_fit(domains):
            fitted.append([int(pos[0, 0]) for pos, _ in domains])
            return np.zeros(1)

        with (
            tempfile.TemporaryDirectory() as folder,
            patch.object(t, "read_labels", return_value=(games, rows)),
            patch.object(t, "real_frames", return_value=records),
            patch.object(t, "synthetic_frames", side_effect=fake_synthetic),
            patch.object(t, "features", side_effect=fake_features),
            patch.object(t, "fit", side_effect=fake_fit),
            patch.object(t, "detect", return_value=[]),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            out = Path(folder)
            args = SimpleNamespace(labels=t.HERE / "nba_players.csv", sources=None, real=None, synthetic=None, seed=1, out=out)
            t.run(args)
            self.assertEqual(fitted, [[3], [2], [2, 3], [1], [1, 3]])
            report = json.loads((out / "report.json").read_text())
            self.assertEqual(report["rgb_gpu_hours_per_usable_hour"], 7.5)
            self.assertEqual(set(report["results"]), {"real", "synthetic", "mixed"})
            for result in report["results"].values():
                self.assertEqual(result["all"]["frames"], 2)
                self.assertEqual(set(result["game"]), set(games))
