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


def _verify_view(rep, redraw_frame, redraw):
    clip_dir = rep.clip_dir
    marker = Path(clip_dir, "_DONE.json")
    meta = json.loads(marker.read_text()) if marker.is_file() else {}
    if meta.get("render"):
        video = Path(clip_dir, "video.mp4")
        if not video.is_file() or not video.stat().st_size:
            rep.fail("Missing or empty video.mp4")
        if meta.get("video_only"):
            from ..clip_cache import products_match
            if "product_key" in meta and not products_match(clip_dir, meta, "finished"):
                rep.fail("Video products changed since encoding")
            rep.summary.update(video_only=True)
            return
    lab = os.path.join(clip_dir, "labels")
    clip = json.loads(Path(lab, "clip.json").read_text())
    W, H, T = clip["width"], clip["height"], clip["n_frames"]
    formats = set(meta.get("formats", ()))
    formats.update(p.name for p in Path(lab).iterdir() if p.is_dir())
    if meta or "camera" in formats:
        cameras = json.loads(Path(lab, "camera/cameras.json").read_text())["cameras"]
        if [row["frame"] for row in cameras] != list(range(T)):
            rep.fail("Camera frame sequence mismatch")
    if "ava" in formats and not Path(lab, "ava/actions.csv").is_file():
        rep.fail("Missing AVA actions")
    if {"events", "play_by_play"} & formats and not Path(lab, "play_by_play.json").is_file():
        rep.fail("Missing play-by-play")
    if "crops" in formats and meta.get("render") and not Path(lab, "crops/crops.jsonl").is_file():
        rep.fail("Missing crop index")
    if "court" in formats and meta.get("render") and meta.get("id_pass"):
        if not all(Path(lab, "court_lines", f"lines_{i + 1:04d}.png").is_file() for i in range(T)):
            rep.fail("Missing court-line masks")

    coco = None
    if "coco" in formats:
        try:
            from pycocotools.coco import COCO
        except ModuleNotFoundError as exc:
            raise ImportError("pycocotools is required for COCO verification. Install the production extra.") from exc
        coco = COCO(os.path.join(lab, "coco", "instances_keypoints.json"))
        rep.summary.update(coco_images=len(coco.imgs), coco_anns=len(coco.anns))
        if len(coco.imgs) != T:
            rep.fail(f"coco image count {len(coco.imgs)} != {T}")
        nmask_ok = nmask = 0
        for aid, a in coco.anns.items():
            x, y, w, h = a["bbox"]
            if w <= 0 or h <= 0 or x < -0.5 or y < -0.5 or x + w > W + 0.5 or y + h > H + 0.5:
                rep.fail(f"bad bbox {a['bbox']}")
                break
            if "segmentation" in a:
                m = coco.annToMask(a)
                nmask += 1
                ys, xs = np.nonzero(m)
                if len(xs):
                    if xs.min() < x - 1 or xs.max() > x + w + 1 or ys.min() < y - 1 or ys.max() > y + h + 1:
                        rep.fail(f"mask outside bbox ann {aid}")
                        break
                    if a["iscrowd"]:
                        ref = np.zeros((H, W), dtype=bool)
                        ref[int(y):int(y + h), int(x):int(x + w)] = True
                    else:
                        part = {3: "ball", 4: "rim", 5: "backboard"}.get(a["category_id"])
                        value = (a["track_id"] + 1 if part is None else
                                 INST_VALUES[part if part == "ball" else f"{part}_{a['side']}"])
                        ref = np.array(Image.open(os.path.join(lab, "masks", f"inst_{a['image_id']:04d}.png"))) == value
                    if (ref != m.astype(bool)).sum() == 0:
                        nmask_ok += 1
                    else:
                        rep.fail(f"RLE mismatch ann {aid}")
                        break
            if a["category_id"] in (1, 2):
                kp = np.array(a["keypoints"]).reshape(-1, 3)
                if kp.shape != (17, 3) or a["num_keypoints"] != int((kp[:, 2] > 0).sum()):
                    rep.fail(f"keypoint shape/num mismatch ann {aid}")
                    break
        rep.summary["coco_masks_exact"] = f"{nmask_ok}/{nmask}"
        rep.summary["coco_court_anns"] = len(COCO(os.path.join(lab, "coco", "court_keypoints.json")).anns)

    # Amodal boxes come from the mesh, visible boxes from the ID mask: for an unoccluded, untruncated person they
    # must agree up to a few pixels. A large excess means stray geometry is leaking into bbox / MOT / AVA boxes.
    n_tight = n_bloated = expected_mot = 0
    with open(os.path.join(lab, "master.jsonl")) as mf:
        count = 0
        for line in mf:
            frame = json.loads(line)
            if frame["frame"] != count:
                rep.fail("Master frame sequence mismatch")
            count += 1
            for o in frame["objects"]:
                if "mot" in formats and o["in_view"]:
                    x0, y0, x1, y1 = o["bbox"]
                    expected_mot += int(x1 - x0 >= 1 and y1 - y0 >= 1)
                if not o["in_view"] or "bbox_visible" not in o or o["occlusion"] > 0.02 or o["truncation"] > 0.02:
                    continue
                b, v = o["bbox"], o["bbox_visible"]
                tol_x, tol_y = max(6.0, 0.15 * (v[2] - v[0])), max(6.0, 0.15 * (v[3] - v[1]))
                n_tight += 1
                if v[0] - b[0] > tol_x or b[2] - v[2] > tol_x or v[1] - b[1] > tol_y or b[3] - v[3] > tol_y:
                    n_bloated += 1
    if count != T:
        rep.fail(f"Master frame count {count} != {T}")
    rep.summary["amodal_vs_visible"] = f"{n_tight - n_bloated}/{n_tight}"
    if n_tight and n_bloated > max(2, 0.02 * n_tight):
        rep.fail(f"{n_bloated}/{n_tight} unoccluded person boxes are much larger than their visible pixels")

    if "yolo" in formats:
        ydir = os.path.join(lab, "yolo")
        for sub in ("detect", "pose", "court"):
            if os.path.islink(os.path.join(ydir, sub, "images")):
                rep.fail(f"yolo {sub}/images is a directory symlink (Ultralytics resolves it and loses /images/)")
            yaml_txt = Path(ydir, sub, "data.yaml").read_text()
            keys = {ln.split(":", 1)[0] for ln in yaml_txt.splitlines() if ":" in ln and not ln.startswith(" ")}
            if not {"train", "val"} <= keys or "path" in keys:
                rep.fail(f"yolo {sub}/data.yaml needs train+val keys and no relative path: key")
            # GT-only and --drop-frames clips retain links for each frame.
            # Only require a readable target when RGB was requested and kept.
            images = Path(ydir, sub, "images")
            names = {p.name for p in images.iterdir() if p.suffix in (".jpg", ".png")}
            if names != {f"rgb_{i + 1:04d}.jpg" for i in range(T)}:
                rep.fail(f"yolo {sub} images do not cover all frames")
            if meta.get("render") and meta.get("storage", {}).get("keep_frames"):
                if any(not (images / name).is_file() for name in names):
                    rep.fail(f"yolo {sub} has broken image links")
        for sub, ncol in (("detect", 5), ("pose", 5 + 17 * 3), ("court", 5 + 33 * 3)):
            files = sorted(os.listdir(os.path.join(ydir, sub, "labels")))
            if set(files) != {f"rgb_{i + 1:04d}.txt" for i in range(T)}:
                rep.fail(f"yolo {sub} labels do not cover all frames")
            for f in files:
                for row in _read_yolo(os.path.join(ydir, sub, "labels", f)):
                    if len(row) != ncol:
                        rep.fail(f"yolo {sub} ncol {len(row)} != {ncol}")
                        break
                    if not all(0 <= v <= 1 for v in row[1:5]):
                        rep.fail(f"yolo {sub} box not normalized {row[:5]}")
                        break

    gt = np.empty((0, 9))
    if "mot" in formats:
        mot = os.path.join(lab, "mot", clip["clip_id"])
        rows = Path(mot, "gt", "gt.txt").read_text().split()
        if rows:
            gt = np.loadtxt(rows, delimiter=",", ndmin=2)
        if len(gt) != expected_mot:
            rep.fail(f"MOT row count {len(gt)} != {expected_mot}")
        if len(gt) and (gt[:, 0].min() < 1 or gt[:, 0].max() > T):
            rep.fail("MOT frame range")
        if f"seqLength={T}" not in Path(mot, "seqinfo.ini").read_text():
            rep.fail("seqinfo mismatch")
        if len(os.listdir(os.path.join(mot, "img1"))) != T:
            rep.fail("MOT img1 count")
        if len(gt) and ((gt[:, 4] <= 0).any() or (gt[:, 5] <= 0).any() or (gt[:, 2] < 0.5).any() or (gt[:, 3] < 0.5).any()
                        or (gt[:, 2] - 1 + gt[:, 4] > W + 0.5).any() or (gt[:, 3] - 1 + gt[:, 5] > H + 0.5).any()):
            rep.fail("MOT box outside the image or empty")
        rep.summary["mot_rows"] = len(gt)

    if "tracknet" in formats:
        tn = Path(lab, "tracknet", "Label.csv").read_text().strip().splitlines()
        if tn[0] != "Frame,Visibility,X,Y" or len(tn) != T + 1:
            rep.fail("tracknet csv header/length")
        rep.summary["tracknet_visible"] = sum(1 for r in tn[1:] if r.split(",")[1] == "1")
        if any(not (0 <= float(c[2]) < W and 0 <= float(c[3]) < H) for c in (r.split(",") for r in tn[1:]) if c[1] == "1"):
            rep.fail("tracknet visible ball centre outside the image")
    if os.path.isfile(ava_p := os.path.join(lab, "ava", "actions.csv")):
        for row in Path(ava_p).read_text().split():
            c = row.split(",")
            if not c[1].isdigit() or not all(0 <= float(v) <= 1 for v in c[2:6]):
                rep.fail(f"ava row needs an integer timestamp and normalised box: {row}")
                break
    if "events" in formats:
        rep.summary["events"] = len(json.loads(Path(lab, "events", "Labels-v2.json").read_text())["annotations"])

    if redraw:
        fi = redraw_frame if redraw_frame is not None else T // 2
        if os.path.isfile(img_path := os.path.join(clip_dir, "frames", f"rgb_{fi + 1:04d}.jpg")):
            im = Image.open(img_path).convert("RGB")
            d = ImageDraw.Draw(im)
            if coco is not None:
                for a in coco.loadAnns(coco.getAnnIds(imgIds=[fi + 1])):
                    x, y, w, h = a["bbox"]
                    d.rectangle([x, y, x + w, y + h], outline=(0, 255, 0), width=1)
                    for u, v, vis in (np.array(a["keypoints"]).reshape(-1, 3) if "keypoints" in a else ()):
                        if vis:
                            d.ellipse([u - 2, v - 2, u + 2, v + 2], fill=(255, 255, 255) if vis == 2 else (120, 120, 120))
            if "yolo" in formats:
                for _, xc, yc, w, h in _read_yolo(os.path.join(ydir, "detect", "labels", f"rgb_{fi + 1:04d}.txt")):
                    d.rectangle([(xc - w / 2) * W, (yc - h / 2) * H, (xc + w / 2) * W, (yc + h / 2) * H], outline=(255, 0, 255), width=1)
                for row in _read_yolo(os.path.join(ydir, "court", "labels", f"rgb_{fi + 1:04d}.txt")):
                    for i, (u, v, vis) in enumerate(np.array(row[5:]).reshape(-1, 3)):
                        if vis:
                            d.text((u * W, v * H), str(i), fill=(0, 255, 255))
            for r in gt[gt[:, 0] == fi + 1]:
                d.rectangle([r[2] - 1, r[3] - 1, r[2] - 1 + r[4], r[3] - 1 + r[5]], outline=(255, 255, 0), width=1)
            if "tracknet" in formats and (row := tn[fi + 1].split(","))[1] == "1":
                x, y = float(row[2]), float(row[3])
                d.ellipse([x - 4, y - 4, x + 4, y + 4], outline=(255, 128, 0), width=2)
            out = os.path.join(clip_dir, f"verify_{fi:04d}.png")
            im.save(out)
            rep.redraw_path = out
