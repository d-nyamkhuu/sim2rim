"""Verification follows the selected exports and detects missing requested products."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from sim2rim import ClipConfig, generate_clip, verify_clip
from sim2rim.clip import view_dirs
from tests.test_job_cache import small_scene


class SelectedExportTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())) / "clip"
        self.enterContext(patch("sim2rim.pipeline.randomize_scene", small_scene))

    def test_partial_multiview_with_redraw(self):
        cfg = ClipConfig(seed=1, duration=.1, fps=30, environment="outdoor", cameras=["director", "baseline_low"],
                         render=False, mpfb=False, formats=["events", "tracknet"])
        generate_clip(cfg, self.root, progress=lambda _: None)
        views = list(map(Path, view_dirs(self.root)))
        for view in views:
            (view / "frames").mkdir()
            Image.new("RGB", (960, 540)).save(view / "frames/rgb_0002.jpg")
        report = verify_clip(self.root, progress=None)
        self.assertTrue(report.ok, report.errors)
        self.assertEqual(list(report.summary["views"]), cfg.cameras)
        self.assertTrue(all((view / "verify_0001.png").is_file() for view in views))
        (views[1] / "labels/events/Labels-v2.json").unlink()
        report = verify_clip(self.root, progress=None)
        self.assertFalse(report.ok)
        self.assertIn("baseline_low", report.errors[0])

    def test_empty_mot_sequence_and_missing_expected_format(self):
        cfg = ClipConfig(seed=3, duration=.1, fps=30, environment="outdoor", render=False, mpfb=False, formats=["mot"])
        generate_clip(cfg, self.root, progress=lambda _: None)
        (self.root / "labels/mot/clip/gt/gt.txt").write_text("")
        self.assertFalse(verify_clip(self.root, progress=None).ok)
        path = self.root / "labels/master.jsonl"
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        path.write_text("".join(json.dumps({**row, "objects": []}) + "\n" for row in rows))
        report = verify_clip(self.root, progress=None)
        self.assertTrue(report.ok, report.errors)
        self.assertEqual(report.summary["mot_rows"], 0)
        (self.root / "labels/mot").rename(self.root / "removed")
        self.assertFalse(verify_clip(self.root, progress=None).ok)

    def test_video_only_product_integrity(self):
        def rgb(cfg, folder, **kwargs):
            (Path(folder) / "frames").mkdir()
            Image.new("RGB", (320, 180)).save(Path(folder, "frames/rgb_0001.jpg"))

        def encode(folder, fps):
            Path(folder, "video.mp4").write_bytes(b"encoded")

        cfg = ClipConfig(seed=3, duration=1/30, fps=30, environment="outdoor", video_only=True,
                         mpfb=False, width=320, height=180)
        with patch("sim2rim.pipeline.run_blender", rgb), patch("sim2rim.pipeline.encode_video", encode):
            generate_clip(cfg, self.root, progress=lambda _: None)
        self.assertTrue(verify_clip(self.root, progress=None).ok)
        (self.root / "video.mp4").write_bytes(b"damaged")
        self.assertFalse(verify_clip(self.root, progress=None).ok)

    def test_missing_implicit_narration_and_yolo_link(self):
        cfg = ClipConfig(seed=3, duration=.1, fps=30, environment="outdoor", render=False,
                         mpfb=False, formats=["events", "yolo"])
        generate_clip(cfg, self.root, progress=lambda _: None)
        self.assertTrue(verify_clip(self.root, progress=None).ok)
        (self.root / "labels/play_by_play.json").unlink()
        (self.root / "labels/yolo/pose/images/rgb_0002.jpg").unlink()
        report = verify_clip(self.root, progress=None)
        self.assertIn("Missing play-by-play", report.errors)
        self.assertIn("yolo pose images do not cover all frames", report.errors)

    def test_late_coco_annotation_is_checked(self):
        cfg = ClipConfig(seed=3, duration=.1, fps=30, environment="outdoor", render=False, mpfb=False, formats=["coco"])
        generate_clip(cfg, self.root, progress=lambda _: None)
        path = self.root / "labels/coco/instances_keypoints.json"
        data = json.loads(path.read_text())
        data["annotations"] = [{"id": i, "image_id": 1, "category_id": 3, "bbox": [0, 0, 5, 5]} for i in range(4001)]
        data["annotations"][-1]["bbox"][2] = -1
        path.write_text(json.dumps(data))
        self.assertIn("bad bbox", verify_clip(self.root, progress=None).errors[0])
