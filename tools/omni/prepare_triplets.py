"""Fast parallel triplet materializer for Sim2Rim-Omni multi-task training.

For each clip in ``nyamkhuu/sim2rim-hoops-10h-720p`` (or any Sim2Rim HF dataset):
  1. Extracts ONLY ``labels/master.jsonl``, ``labels/clip.json``, and ``scene.json``
     from each annotation shard (skipping unused mask/COCO/YOLO/AVA files).
  2. Uses ``cv2.VideoCapture.grab()`` to decode 3 consecutive frames
     ``(t-2, t-1, t)`` at every anchor ``t = 2, 2 + stride, 2 + 2*stride, ...``
     (1-based filenames ``rgb_{f+1:04d}.jpg``), optionally resized to ``640x360``
     (exact 16:9, ~3.5x smaller disk & faster JPEG decode).

Example:
    # Stage-0 smoke subset (~2.1k train / ~700 val triplets in ~1-2 min)
    python -m tools.omni.prepare_triplets \\
      --repo nyamkhuu/sim2rim-hoops-10h-720p --out /content/omni_smoke \\
      --max-clips-train 24 --max-clips-val 8 --frame-stride 10 \\
      --resize-width 640 --resize-height 360 --workers 8

    # Full 10h dataset (~85k train / ~11k val triplets in ~25-30 min, ~6 GB)
    python -m tools.omni.prepare_triplets \\
      --repo nyamkhuu/sim2rim-hoops-10h-720p --out /content/omni_10h_s10 \\
      --max-clips-train 0 --max-clips-val 0 --frame-stride 10 \\
      --resize-width 640 --resize-height 360 --workers 8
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


def target_triplet_indices(
    n_frames: int,
    *,
    stride: int = 10,
    history: int = 3,
    max_triplets: int | None = None,
) -> set[int]:
    """Return 0-based frame indices needed for ``history``-frame windows ending at ``t``."""
    if stride < 1 or history < 1:
        raise ValueError("stride and history must be >= 1")
    wanted: set[int] = set()
    n_win = 0
    for t in range(history - 1, n_frames, stride):
        for dt in range(history):
            wanted.add(t - dt)
        n_win += 1
        if max_triplets is not None and n_win >= max_triplets:
            break
    return wanted


def fast_extract_triplet_frames(
    video_path: Path,
    frames_dir: Path,
    *,
    n_frames_hint: int = 900,
    stride: int = 10,
    history: int = 3,
    max_triplets: int | None = None,
    resize_wh: tuple[int, int] | None = (640, 360),
    jpeg_quality: int = 90,
) -> int:
    """Decode only the required ``(t-2, t-1, t)`` triplet frames using ``grab()``."""
    import cv2

    frames_dir.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")
    total_cap = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    n_total = max(n_frames_hint, total_cap) if total_cap > 0 else n_frames_hint
    wanted = target_triplet_indices(n_total, stride=stride, history=history, max_triplets=max_triplets)
    if not wanted:
        cap.release()
        return 0
    max_idx = max(wanted)

    saved = 0
    idx = 0
    try:
        while idx <= max_idx:
            if not cap.grab():
                break
            if idx in wanted:
                ok, frame = cap.retrieve()
                if not ok:
                    break
                if resize_wh is not None and (frame.shape[1], frame.shape[0]) != resize_wh:
                    frame = cv2.resize(frame, resize_wh, interpolation=cv2.INTER_AREA)
                out = frames_dir / f"rgb_{idx + 1:04d}.jpg"
                if not cv2.imwrite(str(out), frame, [int(cv2.IMWRITE_JPEG_QUALITY), jpeg_quality]):
                    raise OSError(f"Could not write {out}")
                saved += 1
            idx += 1
    finally:
        cap.release()
    return saved


def _extract_meta(tar_path: Path, clip_ids: list[str], split_dir: Path) -> int:
    wanted = {f"{cid}/" for cid in clip_ids}
    extracted = 0
    with tarfile.open(tar_path, "r:gz") as tf:
        for member in tf:
            if not member.isfile() or not member.name.endswith(KEEP_SUFFIXES):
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
    history: int,
    max_triplets: int | None,
    resize_wh: tuple[int, int] | None,
    cleanup_hf_video: bool,
    skip_existing: bool = True,
) -> dict | None:
    scene = metadata(cdir)
    n_hint = int(scene.get("n_frames") or row.get("n_frames") or 900)
    frames_dir = cdir / "frames"
    expected_idxs = target_triplet_indices(n_hint, stride=frame_stride, history=history, max_triplets=max_triplets)
    if skip_existing and frames_dir.is_dir():
        existing = len(list(frames_dir.glob("rgb_*.jpg")))
        if existing >= len(expected_idxs) and len(expected_idxs) > 0:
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

    n_saved = 0
    for attempt in range(2):
        vpath_src: Path | None = None
        try:
            if attempt == 0:
                vpath_src = _file(repo, row["video"])
            else:
                from huggingface_hub import hf_hub_download

                vpath_src = Path(hf_hub_download(repo, row["video"], repo_type="dataset", force_download=True))
            n_saved = fast_extract_triplet_frames(
                vpath_src,
                frames_dir,
                n_frames_hint=n_hint,
                stride=frame_stride,
                history=history,
                max_triplets=max_triplets,
                resize_wh=resize_wh,
            )
            if cleanup_hf_video and vpath_src is not None and not Path(repo).is_dir():
                try:
                    real = vpath_src.resolve()
                    if vpath_src.is_symlink():
                        vpath_src.unlink(missing_ok=True)
                    if real.is_file() and ".cache/huggingface" in str(real):
                        real.unlink(missing_ok=True)
                except OSError:
                    pass
            if n_saved > 0:
                break
        except (OSError, RuntimeError, ValueError) as exc:
            print(f"  [warn] {row['clip_id']} decode attempt {attempt + 1} failed: {exc}", flush=True)

    if n_saved == 0:
        print(f"  [skip] {row['clip_id']}: decode failed after 2 attempts", flush=True)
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
        "extracted_frames": n_saved,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Fast parallel Sim2Rim triplet materializer for Sim2Rim-Omni.")
    ap.add_argument("--repo", default="nyamkhuu/sim2rim-hoops-10h-720p")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--splits", nargs="+", default=["train", "val"])
    ap.add_argument("--max-clips-train", type=int, default=0, help="0 = all train clips")
    ap.add_argument("--max-clips-val", type=int, default=0, help="0 = all val clips")
    ap.add_argument("--max-clips-test", type=int, default=0, help="0 = all test clips")
    ap.add_argument("--frame-stride", type=int, default=10)
    ap.add_argument("--history", type=int, default=3)
    ap.add_argument("--max-triplets-per-clip", type=int, default=None)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--resize-width", type=int, default=640)
    ap.add_argument("--resize-height", type=int, default=360)
    ap.add_argument("--keep-hf-cache", action="store_true", help="Do not delete downloaded MP4 blobs from HF cache")
    args = ap.parse_args()

    resize_wh = (args.resize_width, args.resize_height) if (args.resize_width > 0 and args.resize_height > 0) else None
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

        print(f"[{split}] Extracting master.jsonl for {len(selected)} clips across {len(by_ann)} shards...", flush=True)
        for shard_rel, shard_rows in by_ann.items():
            missing = [
                r["clip_id"]
                for r in shard_rows
                if not (split_dir / r["clip_id"] / "labels" / "master.jsonl").is_file()
            ]
            if not missing:
                print(f"  {shard_rel}: all {len(shard_rows)} clips already extracted (skip)", flush=True)
                continue
            ann_path = _file(args.repo, shard_rel)
            n_ext = _extract_meta(ann_path, missing, split_dir)
            print(f"  {shard_rel}: extracted {n_ext} metadata/master files", flush=True)

        print(
            f"[{split}] Decoding {args.history}-frame triplets (stride={args.frame_stride}, "
            f"resize={resize_wh}, workers={args.workers})...",
            flush=True,
        )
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
                    history=args.history,
                    max_triplets=args.max_triplets_per_clip,
                    resize_wh=resize_wh,
                    cleanup_hf_video=not args.keep_hf_cache,
                )
                for row in selected
            ]
            for fut in as_completed(futs):
                rec = fut.result()
                if rec is not None:
                    manifest.append(rec)
                done += 1
                if done % 25 == 0 or done == len(selected):
                    print(f"  [{split}] decoded {done}/{len(selected)} clips", flush=True)

    check_groups(manifest)
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    total_f = sum(m["extracted_frames"] for m in manifest)
    print(f"[prepare_triplets] Done: {len(manifest)} clips, {total_f} frames -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
