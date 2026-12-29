"""Verify exported clip label files with real consumers (COCO, YOLO, MOT, TrackNet, Events)."""
from __future__ import annotations

from dataclasses import dataclass, field
import json
import os
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from ..clip import view_dirs
from .master import INST_VALUES


@dataclass
class VerificationReport:
    clip_dir: str
    ok: bool = True
    errors: list[str] = field(default_factory=list)
    summary: dict = field(default_factory=dict)
    redraw_path: str | None = None

    def fail(self, msg: str) -> None:
        self.ok = False
        self.errors.append(msg)


def _read_yolo(path: str | os.PathLike) -> list[list[float]]:
    with open(path) as f:
        return [[float(x) for x in line.split()] for line in f if line.strip()]


def verify_clip(clip_dir: str | os.PathLike, *, redraw_frame: int | None = None,
                redraw: bool = True, progress=print) -> VerificationReport:
    """Check all selected formats in one view or a synchronized clip."""
    rep = VerificationReport(clip_dir=str(clip_dir))
    try:
        if Path(clip_dir, "multiview.json").is_file():
            rep.summary["views"] = {}
            for view in view_dirs(clip_dir):
                if Path(view, "multiview.json").exists():
                    rep.fail(f"Invalid nested camera rig at {view}")
                    continue
                result = verify_clip(view, redraw_frame=redraw_frame, redraw=redraw, progress=progress)
                rep.summary["views"][Path(view).name] = result.summary
                for error in result.errors:
                    rep.fail(f"{Path(view).name}: {error}")
            if not rep.summary["views"]:
                rep.fail("Empty camera rig")
        else:
            _verify_view(rep, redraw_frame, redraw)
    except (OSError, ValueError, KeyError, TypeError, IndexError, AttributeError) as exc:
        rep.fail(f"Invalid or incomplete export: {exc}")
    if progress:
        progress(f"[sim2rim/verify] {clip_dir}: {'ALL OK' if rep.ok else 'FAILED'} {rep.summary}")
        for err in rep.errors:
            progress(f"  FAIL: {err}")
    return rep


@dataclass
class _View:
    """One exported view, as each checker sees it."""

    report: VerificationReport
    meta: dict  # the _DONE.json marker, empty for legacy clips
    labels: Path
    clip_id: str
    width: int
    height: int
    frames: int
    formats: set[str]

    def fail(self, message):
        self.report.fail(message)

    @property
    def summary(self):
        return self.report.summary


def _verify_view(rep, redraw_frame, redraw):
    marker = Path(rep.clip_dir, "_DONE.json")
    meta = json.loads(marker.read_text()) if marker.is_file() else {}
    if meta.get("render") and _check_video(rep, meta):
        return
    labels = Path(rep.clip_dir, "labels")
    clip = json.loads((labels / "clip.json").read_text())
    formats = {*meta.get("formats", ()), *(p.name for p in labels.iterdir() if p.is_dir())}
    view = _View(rep, meta, labels, clip["clip_id"], clip["width"], clip["height"], clip["n_frames"], formats)

    _check_products(view)
    coco = _check_coco(view) if "coco" in formats else None
    expected_mot = _check_master(view)
    if "yolo" in formats:
        _check_yolo(view)
    mot = _check_mot(view, expected_mot) if "mot" in formats else None
    tracknet = _check_tracknet(view) if "tracknet" in formats else None
    if (labels / "ava/actions.csv").is_file():
        _check_ava(view)
    if "events" in formats:
        view.summary["events"] = len(json.loads((labels / "events/Labels-v2.json").read_text())["annotations"])
    if redraw:
        _redraw(view, view.frames // 2 if redraw_frame is None else redraw_frame, coco, mot, tracknet)


def _check_video(rep, meta):
    """Check the encoded video. Return whether the clip has no labels to check."""
    video = Path(rep.clip_dir, "video.mp4")
    if not video.is_file() or not video.stat().st_size:
        rep.fail("Missing or empty video.mp4")
    if not meta.get("video_only"):
        return False
    from ..clip_cache import products_match
    if "product_key" in meta and not products_match(rep.clip_dir, meta, "finished"):
        rep.fail("Video products changed since encoding")
    rep.summary.update(video_only=True)
    return True


def _check_products(view):
    """Check the camera sequence and the presence of files that no other checker reads."""
    formats, meta, labels = view.formats, view.meta, view.labels
    if meta or "camera" in formats:
        cameras = json.loads((labels / "camera/cameras.json").read_text())["cameras"]
        if [row["frame"] for row in cameras] != list(range(view.frames)):
            view.fail("Camera frame sequence mismatch")
    if "ava" in formats and not (labels / "ava/actions.csv").is_file():
        view.fail("Missing AVA actions")
    if {"events", "play_by_play"} & formats and not (labels / "play_by_play.json").is_file():
        view.fail("Missing play-by-play")
    if "crops" in formats and meta.get("render") and not (labels / "crops/crops.jsonl").is_file():
        view.fail("Missing crop index")
    if "court" in formats and meta.get("render") and meta.get("id_pass"):
        if not all((labels / f"court_lines/lines_{i + 1:04d}.png").is_file() for i in range(view.frames)):
            view.fail("Missing court-line masks")


def _coco_mask_error(view, coco, ann):
    """Compare an annotation's RLE with the instance PNG that it came from."""
    x, y, w, h = ann["bbox"]
    mask = coco.annToMask(ann)
    ys, xs = np.nonzero(mask)
    if len(xs) and (xs.min() < x - 1 or xs.max() > x + w + 1 or ys.min() < y - 1 or ys.max() > y + h + 1):
        return "mask outside bbox ann"
    if len(xs):
        if ann["iscrowd"]:
            reference = np.zeros((view.height, view.width), dtype=bool)
            reference[int(y):int(y + h), int(x):int(x + w)] = True
        else:
            part = {3: "ball", 4: "rim", 5: "backboard"}.get(ann["category_id"])
            value = (ann["track_id"] + 1 if part is None else
                     INST_VALUES[part if part == "ball" else f"{part}_{ann['side']}"])
            reference = np.array(Image.open(view.labels / f"masks/inst_{ann['image_id']:04d}.png")) == value
        if (reference != mask.astype(bool)).any():
            return "RLE mismatch ann"
    return None


def _check_coco(view):
    try:
        from pycocotools.coco import COCO
    except ModuleNotFoundError as exc:
        raise ImportError("pycocotools is required for COCO verification. Install the production extra.") from exc
    coco = COCO(str(view.labels / "coco/instances_keypoints.json"))
    view.summary.update(coco_images=len(coco.imgs), coco_anns=len(coco.anns))
    if len(coco.imgs) != view.frames:
        view.fail(f"coco image count {len(coco.imgs)} != {view.frames}")
    exact = masks = 0
    for key, ann in coco.anns.items():
        x, y, w, h = ann["bbox"]
        if w <= 0 or h <= 0 or x < -0.5 or y < -0.5 or x + w > view.width + 0.5 or y + h > view.height + 0.5:
            view.fail(f"bad bbox {ann['bbox']}")
            break
        if "segmentation" in ann:
            masks += 1
            if error := _coco_mask_error(view, coco, ann):
                view.fail(f"{error} {key}")
                break
            exact += 1
        if ann["category_id"] in (1, 2):
            kp = np.array(ann["keypoints"]).reshape(-1, 3)
            if kp.shape != (17, 3) or ann["num_keypoints"] != int((kp[:, 2] > 0).sum()):
                view.fail(f"keypoint shape/num mismatch ann {key}")
                break
    view.summary["coco_masks_exact"] = f"{exact}/{masks}"
    view.summary["coco_court_anns"] = len(COCO(str(view.labels / "coco/court_keypoints.json")).anns)
    return coco


def _check_master(view):
    """Check the master records and return how many MOT rows they imply."""
    # Amodal boxes come from the mesh, visible boxes from the ID mask: for an unoccluded, untruncated person they
    # must agree up to a few pixels. A large excess means stray geometry is leaking into bbox / MOT / AVA boxes.
    compared = bloated = expected_mot = count = 0
    with open(view.labels / "master.jsonl") as stream:
        for line in stream:
            frame = json.loads(line)
            if frame["frame"] != count:
                view.fail("Master frame sequence mismatch")
            count += 1
            for person in frame["objects"]:
                if "mot" in view.formats and person["in_view"]:
                    x0, y0, x1, y1 = person["bbox"]
                    expected_mot += int(x1 - x0 >= 1 and y1 - y0 >= 1)
                if not person["in_view"] or "bbox_visible" not in person or person["occlusion"] > 0.02 or person["truncation"] > 0.02:
                    continue
                b, v = person["bbox"], person["bbox_visible"]
                tol_x, tol_y = max(6.0, 0.15 * (v[2] - v[0])), max(6.0, 0.15 * (v[3] - v[1]))
                compared += 1
                if v[0] - b[0] > tol_x or b[2] - v[2] > tol_x or v[1] - b[1] > tol_y or b[3] - v[3] > tol_y:
                    bloated += 1
    if count != view.frames:
        view.fail(f"Master frame count {count} != {view.frames}")
    view.summary["amodal_vs_visible"] = f"{compared - bloated}/{compared}"
    if compared and bloated > max(2, 0.02 * compared):
        view.fail(f"{bloated}/{compared} unoccluded person boxes are much larger than their visible pixels")
    return expected_mot


_YOLO_COLUMNS = {"detect": 5, "pose": 5 + 17 * 3, "court": 5 + 33 * 3}


def _check_yolo(view):
    root = view.labels / "yolo"
    for task in _YOLO_COLUMNS:
        # GT-only and --drop-frames clips retain links for each frame.
        # Only require a readable target when RGB was requested and kept.
        images = root / task / "images"
        if images.is_symlink():
            view.fail(f"yolo {task}/images is a directory symlink (Ultralytics resolves it and loses /images/)")
        text = (root / task / "data.yaml").read_text()
        keys = {ln.split(":", 1)[0] for ln in text.splitlines() if ":" in ln and not ln.startswith(" ")}
        if not {"train", "val"} <= keys or "path" in keys:
            view.fail(f"yolo {task}/data.yaml needs train+val keys and no relative path: key")
        names = {p.name for p in images.iterdir() if p.suffix in (".jpg", ".png")}
        if names != {f"rgb_{i + 1:04d}.jpg" for i in range(view.frames)}:
            view.fail(f"yolo {task} images do not cover all frames")
        if view.meta.get("render") and view.meta.get("storage", {}).get("keep_frames"):
            if any(not (images / name).is_file() for name in names):
                view.fail(f"yolo {task} has broken image links")
    for task, columns in _YOLO_COLUMNS.items():
        folder = root / task / "labels"
        files = sorted(os.listdir(folder))
        if set(files) != {f"rgb_{i + 1:04d}.txt" for i in range(view.frames)}:
            view.fail(f"yolo {task} labels do not cover all frames")
        for name in files:
            for row in _read_yolo(folder / name):
                if len(row) != columns:
                    view.fail(f"yolo {task} ncol {len(row)} != {columns}")
                    break
                if not all(0 <= v <= 1 for v in row[1:5]):
                    view.fail(f"yolo {task} box not normalized {row[:5]}")
                    break


def _check_mot(view, expected):
    root = view.labels / "mot" / view.clip_id
    rows = (root / "gt/gt.txt").read_text().split()
    gt = np.loadtxt(rows, delimiter=",", ndmin=2) if rows else np.empty((0, 9))
    if len(gt) != expected:
        view.fail(f"MOT row count {len(gt)} != {expected}")
    if len(gt) and (gt[:, 0].min() < 1 or gt[:, 0].max() > view.frames):
        view.fail("MOT frame range")
    if f"seqLength={view.frames}" not in (root / "seqinfo.ini").read_text():
        view.fail("seqinfo mismatch")
    if len(os.listdir(root / "img1")) != view.frames:
        view.fail("MOT img1 count")
    if len(gt) and ((gt[:, 4] <= 0).any() or (gt[:, 5] <= 0).any() or (gt[:, 2] < 0.5).any() or (gt[:, 3] < 0.5).any()
                    or (gt[:, 2] - 1 + gt[:, 4] > view.width + 0.5).any() or (gt[:, 3] - 1 + gt[:, 5] > view.height + 0.5).any()):
        view.fail("MOT box outside the image or empty")
    view.summary["mot_rows"] = len(gt)
    return gt


def _check_tracknet(view):
    header, *lines = (view.labels / "tracknet/Label.csv").read_text().strip().splitlines()
    if header != "Frame,Visibility,X,Y" or len(lines) != view.frames:
        view.fail("tracknet csv header/length")
    rows = [line.split(",") for line in lines]
    visible = [row for row in rows if row[1] == "1"]
    view.summary["tracknet_visible"] = len(visible)
    if any(not (0 <= float(row[2]) < view.width and 0 <= float(row[3]) < view.height) for row in visible):
        view.fail("tracknet visible ball centre outside the image")
    return rows


def _check_ava(view):
    for line in (view.labels / "ava/actions.csv").read_text().split():
        row = line.split(",")
        if not row[1].isdigit() or not all(0 <= float(v) <= 1 for v in row[2:6]):
            view.fail(f"ava row needs an integer timestamp and normalised box: {line}")
            break


def _redraw(view, index, coco, mot, tracknet):
    """Draw each format's own reading of one frame, so a disagreement is visible."""
    path = Path(view.report.clip_dir, "frames", f"rgb_{index + 1:04d}.jpg")
    if not path.is_file():
        return
    image = Image.open(path).convert("RGB")
    draw = ImageDraw.Draw(image)
    W, H = view.width, view.height
    if coco is not None:
        for ann in coco.loadAnns(coco.getAnnIds(imgIds=[index + 1])):
            x, y, w, h = ann["bbox"]
            draw.rectangle([x, y, x + w, y + h], outline=(0, 255, 0), width=1)
            for u, v, vis in (np.array(ann["keypoints"]).reshape(-1, 3) if "keypoints" in ann else ()):
                if vis:
                    draw.ellipse([u - 2, v - 2, u + 2, v + 2], fill=(255, 255, 255) if vis == 2 else (120, 120, 120))
    if "yolo" in view.formats:
        name = f"labels/rgb_{index + 1:04d}.txt"
        for _, xc, yc, w, h in _read_yolo(view.labels / "yolo/detect" / name):
            draw.rectangle([(xc - w / 2) * W, (yc - h / 2) * H, (xc + w / 2) * W, (yc + h / 2) * H], outline=(255, 0, 255), width=1)
        for row in _read_yolo(view.labels / "yolo/court" / name):
            for i, (u, v, vis) in enumerate(np.array(row[5:]).reshape(-1, 3)):
                if vis:
                    draw.text((u * W, v * H), str(i), fill=(0, 255, 255))
    if mot is not None:
        for row in mot[mot[:, 0] == index + 1]:
            draw.rectangle([row[2] - 1, row[3] - 1, row[2] - 1 + row[4], row[3] - 1 + row[5]], outline=(255, 255, 0), width=1)
    if tracknet is not None and (row := tracknet[index])[1] == "1":
        x, y = float(row[2]), float(row[3])
        draw.ellipse([x - 4, y - 4, x + 4, y + 4], outline=(255, 128, 0), width=2)
    out = os.path.join(view.report.clip_dir, f"verify_{index:04d}.png")
    image.save(out)
    view.report.redraw_path = out
