"""Fast parallel materializer for Sim2Rim Hugging Face datasets (court keypoints only).

Compared to ``examples/prepare_hf_subset.py``, this script:
  1. Extracts ONLY ``labels/master.jsonl``, ``labels/clip.json``, and ``scene.json``
     from each annotation shard (skipping huge unused COCO/YOLO/MOT/AVA/mask files).
  2. Downloads MP4s and decodes ``--frame-stride`` RGB JPEGs in parallel across
     CPU workers, then deletes temporary MP4 copies to keep Colab disk usage low.

Example:
    # Fast transfer pilot (~10% of dataset at stride 10 -> ~9k train frames in ~2 min)
    python -m tools.court_kp.prepare_data \
      --repo nyamkhuu/sim2rim-hoops-10h-720p --out /content/court_pilot \
      --max-clips-train 100 --max-clips-val 20 --frame-stride 10 --workers 8

    # Full 10h dataset at stride 10 (~85k train / ~11k val frames)
    python -m tools.court_kp.prepare_data \
      --repo nyamkhuu/sim2rim-hoops-10h-720p --out /content/court_10h_s10 \
      --max-clips-train 0 --max-clips-val 0 --frame-stride 10 --workers 8
"""
from __future__ import annotations

import argparse
import json
import shutil
import tarfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from examples.clip_data import check_groups, metadata
from examples.prepare_hf_subset import _component, _file, _table

KEEP_SUFFIXES = ("/labels/master.jsonl", "/labels/clip.json", "/scene.json")


def fast_extract_video_frames(
    video_path: Path,
    frames_dir: Path,
    *,
    stride: int = 1,
    max_frames: int | None = None,
    resize_wh: tuple[int, int] | None = None,
    jpeg_quality: int = 90,
) -> int:
    """Fast OpenCV stride frame extractor using ``grab()`` to skip YUV->RGB decode on unused frames."""
    import cv2

    frames_dir.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")
    saved = 0
    idx = 0
    try:
        while True:
            if not cap.grab():
                break
            if idx % stride == 0:
                ok, frame = cap.retrieve()
                if not ok:
                    break
                if resize_wh is not None and (frame.shape[1], frame.shape[0]) != resize_wh:
                    frame = cv2.resize(frame, resize_wh, interpolation=cv2.INTER_AREA)
                out = frames_dir / f"rgb_{idx + 1:04d}.jpg"
                if not cv2.imwrite(str(out), frame, [int(cv2.IMWRITE_JPEG_QUALITY), jpeg_quality]):
                    raise OSError(f"Could not write {out}")
                saved += 1
                if max_frames is not None and saved >= max_frames:
                    break
            idx += 1
    finally:
        cap.release()
    return saved


def _extract_court_meta(tar_path: Path, clip_ids: list[str], split_dir: Path) -> int:
    wanted = {f"{cid}/" for cid in clip_ids}
    extracted = 0
    with tarfile.open(tar_path, "r:gz") as tf:
        for member in tf:
            if not member.isfile():
                continue
            if not member.name.endswith(KEEP_SUFFIXES):
                continue
            cid, sep, rel = member.name.partition("/")
            if not sep or f"{cid}/" not in wanted:
                continue
            dst_root = (split_dir / cid).resolve()
            target = (dst_root / rel).resolve()
            if not target.is_relative_to(dst_root):
                raise ValueError(f"Unsafe tar path: {member.name}")
            target.parent.mkdir(parents=True, exist_ok=True)
            src = tf.extractfile(member)
            if src is None:
                continue
            with src, target.open("wb") as out:
                shutil.copyfileobj(src, out)
            extracted += 1
    return extracted


def _decode_one_clip(
    repo: str,
    split: str,
    row: dict,
    cdir: Path,
    *,
    frame_stride: int,
    max_frames: int | None,
    keep_video: bool,
    resize_wh: tuple[int, int] | None = None,
    skip_existing: bool = True,
) -> dict | None:
    scene = metadata(cdir)
    frames_dir = cdir / "frames"
    if skip_existing and frames_dir.is_dir():
        existing = len(list(frames_dir.glob("rgb_*.jpg")))
        expected = len(range(0, int(scene.get("n_frames", 900)), frame_stride))
        if max_frames is not None:
            expected = min(expected, max_frames)
        if existing >= expected:
            return {
                "clip_id": row["clip_id"],
                "split": split,
                "clip_dir": f"clips/{split}/{row['clip_id']}",
                "seed": scene.get("seed", row.get("seed")),
                "world_input_key": scene.get("world_input_key"),
                "fps": scene.get("fps"),
                "camera": row.get("camera"),
                "environment": row.get("environment"),
                "renderer": row.get("renderer"),
                "multiview_group": row.get("multiview_group"),
                "extracted_frames": existing,
            }

    n_frames = 0
    for attempt in range(2):
        try:
            if attempt == 0:
                vpath_src = _file(repo, row["video"])
            else:
                from huggingface_hub import hf_hub_download
                vpath_src = Path(hf_hub_download(repo, row["video"], repo_type="dataset", force_download=True))
            if keep_video:
                shutil.copy2(vpath_src, cdir / "video.mp4")
                n_frames = fast_extract_video_frames(
                    cdir / "video.mp4", frames_dir, stride=frame_stride, max_frames=max_frames, resize_wh=resize_wh
                )
            else:
                n_frames = fast_extract_video_frames(
                    vpath_src, frames_dir, stride=frame_stride, max_frames=max_frames, resize_wh=resize_wh
                )
            if n_frames > 0:
                break
        except (OSError, RuntimeError, ValueError) as exc:
            print(f"  [warn] {row['clip_id']} decode attempt {attempt + 1} failed: {exc}", flush=True)
    if n_frames == 0:
        print(f"  [skip] {row['clip_id']}: could not decode video after 2 attempts", flush=True)
        return None
    return {
        "clip_id": row["clip_id"],
        "split": split,
        "clip_dir": f"clips/{split}/{row['clip_id']}",
        "seed": scene.get("seed", row.get("seed")),
        "world_input_key": scene.get("world_input_key"),
        "fps": scene.get("fps"),
        "camera": row.get("camera"),
        "environment": row.get("environment"),
        "renderer": row.get("renderer"),
        "multiview_group": row.get("multiview_group"),
        "extracted_frames": n_frames,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Fast parallel Sim2Rim HF materializer for 57-kp court training.")
    ap.add_argument("--repo", default="nyamkhuu/sim2rim-hoops-10h-720p")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--splits", nargs="+", default=["train", "val"])
    ap.add_argument("--max-clips-train", type=int, default=0, help="0 = all train clips")
    ap.add_argument("--max-clips-val", type=int, default=0, help="0 = all val clips")
    ap.add_argument("--max-clips-test", type=int, default=0, help="0 = all test clips")
    ap.add_argument("--frame-stride", type=int, default=10)
    ap.add_argument("--max-frames-per-clip", type=int, default=None)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--resize-width", type=int, default=None, help="Optional target JPEG width (e.g. 640)")
    ap.add_argument("--resize-height", type=int, default=None, help="Optional target JPEG height (e.g. 360)")
    ap.add_argument("--keep-video", action="store_true")
    args = ap.parse_args()
    resize_wh = (args.resize_width, args.resize_height) if (args.resize_width and args.resize_height) else None

    limits = {"train": args.max_clips_train, "val": args.max_clips_val, "test": args.max_clips_test}
    args.out.mkdir(parents=True, exist_ok=True)
    manifest: list[dict] = []

    for split in args.splits:
        rows = _table(args.repo, _component(split))
        cap = limits.get(split, 0)
        selected = rows[:cap] if cap > 0 else rows
        if not selected:
            continue

        split_dir = args.out / "clips" / split
        split_dir.mkdir(parents=True, exist_ok=True)

        by_ann: dict[str, list[dict]] = defaultdict(list)
        for row in selected:
            cid = _component(row["clip_id"])
            (split_dir / cid).mkdir(parents=True, exist_ok=True)
            by_ann[row["annotation_shard"]].append(row)

        print(f"[{split}] Extracting court labels for {len(selected)} clips across {len(by_ann)} annotation shards...")
        for shard_rel, shard_rows in by_ann.items():
            missing = [r["clip_id"] for r in shard_rows if not (split_dir / r["clip_id"] / "labels" / "master.jsonl").is_file()]
            if not missing:
                print(f"  {shard_rel}: all {len(shard_rows)} clips already extracted (skip)")
                continue
            ann_path = _file(args.repo, shard_rel)
            n_ext = _extract_court_meta(ann_path, missing, split_dir)
            print(f"  {shard_rel}: extracted {n_ext} metadata/master files")

        print(f"[{split}] Decoding MP4 frames (stride={args.frame_stride}, workers={args.workers})...")
        done = 0
        with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
            futs = [
                pool.submit(
                    _decode_one_clip,
                    args.repo,
                    split,
                    row,
                    split_dir / row["clip_id"],
                    frame_stride=args.frame_stride,
                    max_frames=args.max_frames_per_clip,
                    keep_video=args.keep_video,
                    resize_wh=resize_wh,
                )
                for row in selected
            ]
            for fut in as_completed(futs):
                rec = fut.result()
                if rec is not None:
                    manifest.append(rec)
                done += 1
                if done % 25 == 0 or done == len(selected):
                    print(f"  [{split}] decoded {done}/{len(selected)} clips")

    check_groups(manifest)
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    total_f = sum(m["extracted_frames"] for m in manifest)
    print(f"[prepare_data] Done: {len(manifest)} clips, {total_f} frames -> {args.out}")


if __name__ == "__main__":
    main()
