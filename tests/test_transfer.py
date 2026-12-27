"""Offline tests of the transfer protocol. No private footage or weights required."""

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from importlib.util import find_spec

if not (find_spec("cv2") and find_spec("scipy")):
    raise unittest.SkipTest("requires production")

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

    def test_budget_rejects_short_pools_and_odd_sizes(self):
        pool = (np.arange(8), np.arange(24))
        for size in (0, 1, 8):
            with self.subTest(size=size), self.assertRaisesRegex(ValueError, "budget-positives"):
                t.sample_windows(pool, size, 17)
        pos, neg = t.sample_windows(pool, 4, 17)
        self.assertEqual((len(set(pos)), len(set(neg))), (4, 16))
        np.testing.assert_array_equal(pos, t.sample_windows(pool, 4, 17)[0])

    def test_pyramid_training_matches_dense_inference(self):
        image = np.random.default_rng(1).integers(0, 256, (360, 640), dtype=np.uint8)
        # Height 64 is the unscaled layer. Seed 17 keeps this frame unflipped.
        boxes = np.array([[40, 80, 72, 144]])
        positive, negative = t.pyramid_features([(image, boxes)], 1, 17)
        expected = t.hog(image)[20:33:2, 10:15:2].ravel()
        np.testing.assert_array_equal(positive[0], expected)
        self.assertEqual(negative.shape, (4 * t.NEGATIVE_POOL_FACTOR, 756))
        model = np.r_[expected, 0].astype(np.float32)
        stats = {}
        ranked = t.detect(image, model, diagnostics=stats)
        self.assertEqual(ranked, stats["post_nms"][:100])
        self.assertEqual(ranked[0][1], boxes[0].tolist())
        self.assertAlmostEqual(ranked[0][0], expected @ expected, places=4)
        self.assertEqual(stats["nms_input"], 1500)
        self.assertEqual(stats["above_prefilter"], stats["scanned"])
        self.assertGreater(len(stats["post_nms"]), len(ranked))
        for height, _, shape in t.pyramid(image):
            y, x = np.indices(shape).reshape(2, -1)
            xy = (np.column_stack([x, y]) * 4 / (64 / height)).astype(int)
            np.testing.assert_array_equal(t.scan_boxes(height, shape)[:, :2], xy)

    def test_mining_preserves_domains_budget_and_warm_start(self):
        domains = [(np.array([[offset]]), (offset + np.arange(32))[:, None]) for offset in (0, 100)]
        model = np.array([1., 0.])
        with patch.object(t, "fit", return_value=model) as fit:
            t.fit_mined(domains)
        first, second = fit.call_args_list
        self.assertEqual(first.kwargs["steps"] + second.kwargs["steps"], t.BUDGET_STEPS)
        self.assertIs(second.kwargs["initial"], model)
        for i, (positive, pool) in enumerate(domains):
            self.assertIs(first.args[0][i][0], positive)
            self.assertIs(second.args[0][i][0], positive)
            np.testing.assert_array_equal(first.args[0][i][1], pool[:4])
            np.testing.assert_array_equal(second.args[0][i][1], pool[[3, 2, 31, 30]])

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
            bgr = np.full((360, 640, 3), [10, 30, 80], np.uint8)
            cv2.imwrite(str(clip / "1.png"), bgr)
            images = list(t.synthetic_frames(clip, [], color=True))
            np.testing.assert_array_equal(images[0][0], bgr)
            np.testing.assert_array_equal(images[0][1], frames[0][1])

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

    def test_mining_never_sees_held_game(self):
        games = {"one": {"fps": 30}, "two": {"fps": 30}}
        rows = {name: {0: None} for name in games}
        records = [t.Frame(g, 0, "wide", "shot", None, np.empty((0, 4)), []) for g in games]
        pools = [(np.full((2, 1), i), np.full((64, 1), -i)) for i in (1, 2, 3)]
        with (
            tempfile.TemporaryDirectory() as folder,
            patch.object(t, "read_labels", return_value=(games, rows)),
            patch.object(t, "real_frames", return_value=records),
            patch.object(t, "pyramid_features", side_effect=pools),
            patch.object(t, "fit_mined", return_value=np.zeros(2)) as fit,
            patch.object(t, "detect", return_value=[]),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            def synthetic(root, ledger):
                ledger.append({"usable_seconds": 4, "gpu_seconds": 30})
                return []

            args = SimpleNamespace(labels=t.HERE / "nba_players.csv", sources=None, real=None, synthetic=None,
                                   seed=1, out=Path(folder), training="mined", budget_positives=2)
            with patch.object(t, "synthetic_frames", side_effect=synthetic):
                t.run(args)
            for call, tags in zip(fit.call_args_list, [[3], [2], [2, 3], [3], [1], [1, 3]], strict=True):
                self.assertEqual(sum(len(p) for p, n in call.args[0]), 2)
                self.assertEqual(sum(len(n) for p, n in call.args[0]), 64)
                for (pos, neg), tag in zip(call.args[0], tags, strict=True):
                    self.assertTrue(np.all(pos == tag))
                    self.assertTrue(np.all(neg == -tag))

    def test_groups_require_independent_games(self):
        sources = {"angle1": {"game_id": "game"}, "angle2": {"game_id": "game"}}
        with self.assertRaisesRegex(ValueError, "independent"):
            t.game_groups(sources)
        sources["other"] = {}
        self.assertEqual(t.game_groups(sources), {"game": ["angle1", "angle2"], "other": ["other"]})

    def test_recordings_share_fold_and_only_train_partition_is_used(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            # Three small locally generated recordings for two games. No user footage.
            manifest = {}
            labels = ["game,frame,camera,motion,boxes_xyxy_640x360"]
            for seed, game in enumerate(("angle1", "angle2", "unrelated")):
                path = root / f"{game}.mp4"
                writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 12, t.SIZE)
                if not writer.isOpened():
                    self.skipTest("no MP4 encoder")
                image = np.random.default_rng(seed).integers(0, 256, (360, 640, 3), np.uint8)
                writer.write(image)
                writer.write(image)
                writer.release()
                manifest[game] = dict(fps=12, sha256=t.digest(path), game_id="first" if seed < 2 else "second")
                labels.append(f"{game},0,wide,pass,240 120 280 200")
            (root / "sources.json").write_text(json.dumps(manifest))
            (root / "labels.csv").write_text("\n".join(labels))
            games, rows = t.read_labels(root / "labels.csv", root / "sources.json")
            cache = root / "frames"
            live = list(t.real_frames(root, games, rows, extract=cache))
            cached = list(t.real_frames(cache, games, rows))
            for a, b in zip(live, cached, strict=True):
                self.assertEqual((a.game, a.index, a.speeds), (b.game, b.index, b.speeds))
                np.testing.assert_array_equal(a.gray, b.gray)
                self.assertIsNotNone(a.speeds[0])
                capture = cv2.VideoCapture(str(root / f"{a.game}.mp4"))
                ok, expected = capture.read()
                capture.release()
                self.assertTrue(ok)
                np.testing.assert_array_equal(cv2.imread(str(cache / a.game / "000000.png")), expected)
            self.assertEqual(json.loads((cache / "frames.json").read_text())["opencv"], cv2.__version__)
            with self.assertRaises(FileExistsError):
                list(t.real_frames(root, games, rows, extract=cache))
            with self.assertRaisesRegex(ValueError, "source manifest"):
                list(t.real_frames(cache, dict(games, angle1=dict(games["angle1"], fps=24)), rows))
            (cache / "angle1/000000.png").write_bytes(b"wrong")
            with self.assertRaisesRegex(ValueError, "Unexpected cached image"):
                list(t.real_frames(cache, games, rows))
            for split in ("train", "val", "test"):
                clip = root / "clips" / split / "clip"
                (clip / "labels").mkdir(parents=True)
                (clip / "labels/master.jsonl").write_text("")
            clip = root / "clips/train/clip"
            scene = dict(seed=1, camera="main", fps=12, n_frames=1, width=640, height=360)
            (clip / "scene.json").write_text(json.dumps(scene))
            cv2.imwrite(str(clip / "image.jpg"), np.roll(image, 15, axis=0))
            row = dict(frame=0, image="image.jpg", objects=[dict(category="player", in_view=True, bbox=[100, 50, 150, 135])])
            (clip / "labels/master.jsonl").write_text(json.dumps(row))
            args = SimpleNamespace(real=root, labels=root / "labels.csv", sources=root / "sources.json",
                                   synthetic=root, out=root / "output", seed=17)
            with contextlib.redirect_stdout(io.StringIO()):
                t.run(args)
            report = json.loads((args.out / "report.json").read_text())
            self.assertEqual(report["folds"]["first"]["real_train"], ["unrelated"])
            self.assertEqual(report["folds"]["second"]["real_train"], ["angle1", "angle2"])
            self.assertEqual(len(report["synthetic"]), 1)
            self.assertEqual(report["results"]["mixed"]["group"]["first"]["frames"], 2)
            detections = (args.out / "detections.jsonl").read_text().splitlines()
            self.assertEqual(len(detections), 9)

            args.budget_positives = 2
            args.out = root / "budget"
            # Supply two distinct training windows for the one synthetic player.
            row["objects"].append(dict(category="player", in_view=True, bbox=[200, 50, 240, 140]))
            (clip / "labels/master.jsonl").write_text(json.dumps(row))
            with patch.object(t, "fit", wraps=t.fit) as fit, contextlib.redirect_stdout(io.StringIO()):
                t.run(args)
            self.assertEqual(fit.call_count, 6)
            for index, call in enumerate(fit.call_args_list):
                domains = call.args[0]
                self.assertEqual(call.kwargs["steps"], t.BUDGET_STEPS)
                sizes = [(len(pos), len(neg)) for pos, neg in domains]
                self.assertEqual(sizes, [(1, 4), (1, 4)] if index % 3 == 2 else [(2, 8)])
            report = json.loads((args.out / "report.json").read_text())
            self.assertEqual(report["budget_per_fit"]["full_batch_steps"], t.BUDGET_STEPS)
            self.assertEqual(report["folds"]["first"]["real_train"], ["unrelated"])
            self.assertTrue(np.isfinite(np.load(args.out / "first-mixed.npy")).all())

    def test_nested_and_direct_held_out_synthetic_paths_are_excluded(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            clip = root / "job/clips/test/clip"
            (clip / "labels").mkdir(parents=True)
            (clip / "labels/master.jsonl").touch()
            for path in (root, clip):
                with self.subTest(path=path), self.assertRaisesRegex(ValueError, "No usable"):
                    list(t.synthetic_frames(path, []))
