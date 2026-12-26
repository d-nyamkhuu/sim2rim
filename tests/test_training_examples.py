"""Check the example consumers against current production-format exports."""

from importlib.util import find_spec
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np


@unittest.skipUnless(all(find_spec(name) for name in ("cv2", "PIL", "scipy")), "requires production")
class TrainingExampleTest(unittest.TestCase):
    def test_temporal_and_pose_targets(self):
        from examples import train_action_spotting as action, train_pose3d_lift as pose, train_tracknet as tracking
        from sim2rim import ClipConfig, generate_clip

        with TemporaryDirectory() as directory:
            root = Path(directory)
            clip = root / "clips/train/shot"
            config = ClipConfig(seed=1, fps=12, duration=1.5, start="finger_roll", render=False, mpfb=False)
            generate_clip(config, str(clip), progress=lambda _: None)
            # Only the indices are used by these loaders. No Blender or training required.
            (clip / "frames").mkdir(exist_ok=True)
            for i in range(1, 19):
                (clip / f"frames/rgb_{i:04d}.jpg").touch()
            samples, _ = action.discover_ava_samples(root, "train")
            self.assertEqual({s["image_path"].name for s in samples}, {"rgb_0001.jpg", "rgb_0013.jpg"})
            windows = action.discover_event_windows(root, "train")
            self.assertEqual(len(windows), 1)
            self.assertEqual(windows[0]["frame_paths"][-1].name, "rgb_0015.jpg")
            events = json.loads((clip / "labels/events/Labels-v2.json").read_text())["annotations"]
            expected = {e["label"] for e in events if e["frame"] <= 14} & set(action.CORE_EVENTS)
            self.assertTrue(expected)
            self.assertEqual({action.CORE_EVENTS[i] for i in windows[0]["target"].nonzero()[0]}, expected)
            items = tracking.discover_tracknet_triplets(root, "train")
            self.assertEqual(len(items), 16)
            self.assertEqual(items[0]["frames"][1].name, "rgb_0002.jpg")
            (clip / "frames/rgb_0003.jpg").unlink()
            self.assertEqual(len(tracking.discover_tracknet_triplets(root, "train")), 13)
            x, y = pose.load_pose_pairs(root, "train", max_samples=4)
            self.assertEqual(x.shape, (4, 87))
            self.assertEqual(y.shape, (4, 29, 3))
            self.assertTrue(np.isfinite(x).all() and np.isfinite(y).all())
            np.testing.assert_array_equal(y[:, 0], 0)

    def test_segmentation_excludes_crowds_and_boxes_without_masks(self):
        from examples import train_segmentation as seg

        with TemporaryDirectory() as directory:
            root = Path(directory)
            clip = root / "clips/train/masked"
            for name in ("frames", "labels/coco", "labels/court_lines"):
                (clip / name).mkdir(parents=True)
            (clip / "scene.json").write_text('{"seed":1}')
            image = {"id": 1, "file_name": "frames/rgb_0001.jpg", "width": 4, "height": 4}
            ann = {"image_id": 1, "category_id": 1, "bbox": [0, 0, 4, 4], "segmentation": {"size": [4, 4], "counts": [0, 16]}}
            annotations = [ann, dict(ann, iscrowd=1), dict(ann, segmentation=[])]
            (clip / image["file_name"]).touch()
            (clip / "labels/court_lines/lines_0001.png").touch()
            (clip / "labels/coco/instances_keypoints.json").write_text(json.dumps(dict(images=[image], annotations=annotations)))
            self.assertEqual(seg.discover_instance_samples(root, "train")[0]["annotations"], [ann])
            self.assertEqual(len(seg.discover_court_line_samples(root, "train")), 1)

    @unittest.skipUnless(find_spec("yaml"), "requires PyYAML")
    def test_yolo_multiview_assembly(self):
        import yaml
        from examples.train_yolo import build_yolo_dataset

        with TemporaryDirectory() as directory:
            root = Path(directory)
            for seed, split in enumerate(("train", "val")):
                for rig in ("a", "b"):
                    view = root / "clips" / split / rig / "views/baseline"
                    (view / "frames").mkdir(parents=True)
                    (view / "scene.json").write_text(json.dumps(dict(seed=seed)))
                    (view / "frames/rgb_0001.jpg").touch()
                    for task in ("detect", "pose", "court"):
                        labels = view / "labels/yolo" / task / "labels"
                        labels.mkdir(parents=True)
                        (labels / "rgb_0001.txt").touch()
            for task, count in (("detect", 0), ("pose", 17), ("court", 33)):
                path, counts = build_yolo_dataset(root, task, root / task)
                self.assertEqual(counts, {"train": 2, "val": 2})
                cfg = yaml.safe_load(path.read_text())
                self.assertNotEqual(cfg["train"], cfg["val"])
                self.assertEqual(len(cfg.get("flip_idx", [])), count)
                self.assertEqual(len(list((path.parent / cfg["train"]).glob("*.jpg"))), 2)

    def test_pose_lifting_skips_unavailable_root(self):
        from examples.train_pose3d_lift import load_pose_pairs

        with TemporaryDirectory() as directory:
            root = Path(directory)
            clip = root / "clips/train/offscreen"
            (clip / "labels").mkdir(parents=True)
            (clip / "scene.json").write_text('{"seed":1}')
            person = dict(in_view=True, keypoints_vis=[0] + [2] * 28, keypoints_2d=[0] * 58, keypoints_3d=[0] * 87)
            row = dict(camera=dict(R=np.eye(3).tolist(), t=[0, 0, 0]), objects=[person])
            (clip / "labels/master.jsonl").write_text(json.dumps(row))
            self.assertEqual(len(load_pose_pairs(root, "train")[0]), 0)

    @unittest.skipUnless(find_spec("torch"), "requires PyTorch")
    def test_tracknet_saturated_half_precision_loss_and_gradients(self):
        import torch
        from examples.train_tracknet import weighted_bce

        logits = torch.tensor([-100, -20, 20, 100], dtype=torch.float16, requires_grad=True)
        loss = weighted_bce(logits, torch.tensor([0., 1., 0., 1.]))
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(torch.isfinite(logits.grad).all())
        self.assertGreater(abs(logits.grad[1]), 0)

    def test_spawn_worker_serialization(self):
        import pickle
        from examples.train_action_spotting import AVACropDataset, EventWindowDataset
        from examples.train_segmentation import Sim2RimInstanceDataset, CourtLineDataset, collate_instances
        from examples.train_tracknet import TrackNetDataset

        for item in (AVACropDataset([], 31), EventWindowDataset([]), Sim2RimInstanceDataset([]),
                     CourtLineDataset([], (64, 32)), TrackNetDataset([], 64, 32), collate_instances):
            self.assertEqual(type(pickle.loads(pickle.dumps(item))), type(item))
