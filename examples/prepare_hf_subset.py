"""Download and materialize a runnable subset of a Sim2Rim Hugging Face dataset.

Pulls clip metadata from ``data/{split}.parquet``, downloads only the requested
MP4 videos and their corresponding ``annotations/<split>/shard_XXXX.tar.gz``
(and optional ``masks/<split>/shard_XXXX.tar``), extracts RGB frames with
``ffmpeg`` or OpenCV, and writes standard Sim2Rim clip directories:

    <out_dir>/
      manifest.json
      clips/<split>/<clip_id>/
        video.mp4
        frames/rgb_0001.jpg ...
        gt.npz
        scene.json
        labels/...

Example:
    uv run python examples/prepare_hf_subset.py \\
        --repo nyamkhuu/sim2rim-hoops-10h-720p \\
        --out ./sim2rim_subset \\
        --splits train val \\
        --max-clips 8 \\
        --frame-stride 5 \\
        --with-masks
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import shutil
import subprocess
import tarfile

if __package__:
    from .clip_data import check_groups, metadata
else:
    from clip_data import check_groups, metadata


def _file(repo: str, name: str) -> Path:
    """Resolve either a local hf/ directory or a dataset on the Hub."""
    if not name or Path(name).is_absolute() or ".." in Path(name).parts:
        raise ValueError(f"Invalid dataset file {name!r}")
    if Path(repo).is_dir():
        return Path(repo) / name
    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download(repo, name, repo_type="dataset"))


def _table(repo: str, split: str) -> list[dict]:
    if Path(repo).is_dir() and (path := Path(repo) / f"data/{split}.jsonl").is_file():
        return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    import pyarrow.parquet as pq

    return pq.read_table(_file(repo, f"data/{split}.parquet")).to_pylist()


def _component(name: str) -> str:
    if not name or Path(name).name != name or name == "..":
        raise ValueError(f"Invalid split or clip ID {name!r}")
    return name


def _safe_extract_clip(tf: tarfile.TarFile, members: list[tarfile.TarInfo], clip_id: str, dst_dir: Path) -> int:
    """Extract only tar members belonging to ``clip_id/`` into ``dst_dir``."""
    prefix = f"{clip_id}/"
    dst_root = dst_dir.resolve()
    count = 0
    for member in members:
        if not member.isfile() or not member.name.startswith(prefix):
            continue
        rel = member.name[len(prefix):]
        target = (dst_root / rel).resolve()
        if not target.is_relative_to(dst_root):
            raise ValueError(f"Unsafe tar path: {member.name}")
        target.parent.mkdir(parents=True, exist_ok=True)
        src = tf.extractfile(member)
        if src is None:
            continue
        with src, target.open("wb") as out:
            shutil.copyfileobj(src, out)
        count += 1
    return count


def extract_video_frames(video_path: Path, frames_dir: Path, *, stride: int = 1, max_frames: int | None = None) -> int:
    """Decode ``video.mp4`` into 1-based ``frames/rgb_0001.jpg`` filenames matching Sim2Rim labels.

    Frame index ``f`` (0-based in ``master.jsonl`` / ``gt.npz`` / ``Label.csv``) maps
    strictly to ``rgb_{f+1:04d}.jpg`` even when ``stride > 1``.
    """
    frames_dir.mkdir(parents=True, exist_ok=True)
    if stride < 1:
        raise ValueError(f"stride must be >= 1, got {stride}")

    # Prefer OpenCV when available (exact 0-based frame index control); fall back to ffmpeg.
    try:
        import cv2
    except ImportError:
        cv2 = None

    if cv2 is not None:
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise RuntimeError(f"Failed to open video: {video_path}")
        saved = 0
        idx = 0
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                if idx % stride == 0:
                    out = frames_dir / f"rgb_{idx + 1:04d}.jpg"
                    if not cv2.imwrite(str(out), frame, [int(cv2.IMWRITE_JPEG_QUALITY), 95]):
                        raise OSError(f"Could not write {out}")
                    saved += 1
                    if max_frames is not None and saved >= max_frames:
                        break
                idx += 1
        finally:
            cap.release()
        return saved

    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise RuntimeError("Install either `opencv-python` or `ffmpeg` to decode MP4 frames.")

    if stride == 1 and max_frames is None:
        cmd = [
            ffmpeg, "-y", "-loglevel", "error",
            "-i", str(video_path),
            "-q:v", "2",
            "-start_number", "1",
            str(frames_dir / "rgb_%04d.jpg"),
        ]
        subprocess.run(cmd, check=True)
        return len(list(frames_dir.glob("rgb_*.jpg")))

    # When stride > 1 without OpenCV, decode all frames to a temp dir and keep 1-based indices.
    tmp_dir = frames_dir / ".tmp_decode"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)
    try:
        cmd = [
            ffmpeg, "-y", "-loglevel", "error",
            "-i", str(video_path),
            "-q:v", "2",
            "-start_number", "1",
            str(tmp_dir / "rgb_%04d.jpg"),
        ]
        subprocess.run(cmd, check=True)
        saved = 0
        for fpath in sorted(tmp_dir.glob("rgb_*.jpg")):
            idx = int(fpath.stem.split("_")[-1]) - 1
            if idx % stride == 0:
                shutil.move(str(fpath), str(frames_dir / fpath.name))
                saved += 1
                if max_frames is not None and saved >= max_frames:
                    break
        return saved
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def _select_rows_with_masks(repo_id: str, rows: list[dict], max_clips: int | None, clip_ids: set[str] | None) -> tuple[list[dict], dict[str, Path]]:
    """Select only rows whose ``clip_id`` genuinely exists inside its ``mask_shard`` tar.

    Iterates mask shards in reverse order so the smallest/densest mask shards
    (e.g. ``shard_0009`` / ``shard_0001``) are checked first, minimizing download size.
    """
    by_mask: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        if clip_ids and row["clip_id"] not in clip_ids:
            continue
        ms = row.get("mask_shard")
        if ms:
            by_mask[ms].append(row)

    selected: list[dict] = []
    downloaded_masks: dict[str, Path] = {}
    for mask_rel in sorted(by_mask.keys(), reverse=True):
        mask_path = _file(repo_id, mask_rel)
        downloaded_masks[mask_rel] = mask_path
        with tarfile.open(mask_path, "r:") as tf:
            masked_cids = {m.name.split("/", 1)[0] for m in tf.getmembers() if m.isfile() and "/labels/masks/" in m.name and m.name.endswith(".png")}
        for row in by_mask[mask_rel]:
            if row["clip_id"] in masked_cids:
                selected.append(row)
                if max_clips is not None and len(selected) >= max_clips:
                    return selected, downloaded_masks
    return selected, downloaded_masks


def prepare_subset(
    repo_id: str,
    out_dir: Path,
    *,
    splits: tuple[str, ...] = ("train", "val"),
    max_clips: int | None = 8,
    frame_stride: int = 5,
    max_frames_per_clip: int | None = None,
    with_masks: bool = False,
    only_with_masks: bool = False,
    only_multiview: bool = False,
    renderer: str | None = None,
    skip_frames: bool = False,
    clip_ids: set[str] | None = None,
) -> list[dict]:
    """Download selected clips and unpack annotations/masks + RGB frames."""
    if frame_stride < 1 or (max_frames_per_clip is not None and max_frames_per_clip < 1):
        raise ValueError("Use positive stride and frame limits")
    if (out_dir / "clips").exists() or (out_dir / "manifest.json").exists():
        raise FileExistsError(f"Use a fresh subset directory to avoid retaining old samples in {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)
    with_masks = with_masks or only_with_masks
    manifest: list[dict] = []

    for split in splits:
        rows = _table(repo_id, _component(split))
        if renderer:
            rows = [r for r in rows if r.get("renderer") == renderer]
        if only_multiview:
            rows = [r for r in rows if r.get("multiview_group")]

        cached_mask_paths: dict[str, Path] = {}
        if only_with_masks:
            selected, cached_mask_paths = _select_rows_with_masks(repo_id, rows, max_clips, clip_ids)
        else:
            selected = []
            for row in rows:
                if clip_ids and row["clip_id"] not in clip_ids:
                    continue
                selected.append(row)
                if max_clips is not None and len(selected) >= max_clips:
                    break

        if not selected:
            print(f"[{split}] No clips matched filters.")
            continue

        by_ann: dict[str, list[dict]] = defaultdict(list)
        by_mask: dict[str, list[dict]] = defaultdict(list)
        for row in selected:
            cid = _component(row["clip_id"])
            if row.get("split", split) != split or not row.get("annotation_shard"):
                raise ValueError(f"Missing annotations or wrong split for {cid}")
            if not row.get("video") and not skip_frames:
                raise ValueError(f"No video for {cid}. Use --skip-frames for annotation-only exports.")
            (out_dir / "clips" / split / cid).mkdir(parents=True)
            by_ann[row["annotation_shard"]].append(row)
            if with_masks and row.get("mask_shard"):
                by_mask[row["mask_shard"]].append(row)

        # 1. Extract annotations per shard (one tar scan per shard)
        for shard_rel, shard_rows in by_ann.items():
            print(f"[{split}] Downloading {shard_rel} ({len(shard_rows)} clips)...")
            ann_path = _file(repo_id, shard_rel)
            with tarfile.open(ann_path, "r:gz") as tf:
                members = tf.getmembers()
                for row in shard_rows:
                    cdir = out_dir / "clips" / split / row["clip_id"]
                    n_files = _safe_extract_clip(tf, members, row["clip_id"], cdir)
                    if group := row.get("multiview_group"):
                        worlds = [m for m in members if m.name == f"{group}/world.npz"]
                        _safe_extract_clip(tf, worlds, group, cdir)
                    print(f"  unpacked {row['clip_id']}: {n_files} annotation files")

        # 2. Optionally extract pixel-exact mask PNGs
        for mask_rel, shard_rows in by_mask.items():
            mask_path = cached_mask_paths.get(mask_rel)
            if mask_path is None:
                print(f"[{split}] Downloading {mask_rel} ({len(shard_rows)} clips)...")
                mask_path = _file(repo_id, mask_rel)
            with tarfile.open(mask_path, "r:") as tf:
                members = tf.getmembers()
                for row in shard_rows:
                    cdir = out_dir / "clips" / split / row["clip_id"]
                    n_masks = _safe_extract_clip(tf, members, row["clip_id"], cdir)
                    print(f"  unpacked {row['clip_id']}: {n_masks} mask PNGs")

        # 3. Download MP4s and decode RGB frames
        for row in selected:
            cdir = out_dir / "clips" / split / row["clip_id"]
            scene = metadata(cdir)
            if scene.get("seed") != row.get("seed", scene.get("seed")):
                raise ValueError(f"Seed mismatch in {cdir}")
            vpath = cdir / "video.mp4"
            if not skip_frames:
                shutil.copy2(_file(repo_id, row["video"]), vpath)
                n_frames = extract_video_frames(
                    vpath, cdir / "frames", stride=frame_stride, max_frames=max_frames_per_clip
                )
                expected = len(range(0, int(scene["n_frames"]), frame_stride))
                if not n_frames or n_frames != min(expected, max_frames_per_clip or expected):
                    raise ValueError(f"Unexpected decoded frame count for {cdir}: {n_frames}")
            else:
                n_frames = 0

            manifest.append({
                "clip_id": row["clip_id"],
                "split": split,
                "clip_dir": str(cdir.relative_to(out_dir)),
                "seed": scene["seed"],
                "world_input_key": scene.get("world_input_key"),
                "fps": scene["fps"],
                "camera": row.get("camera"),
                "environment": row.get("environment"),
                "renderer": row.get("renderer"),
                "multiview_group": row.get("multiview_group"),
                "has_masks": bool(with_masks and row.get("mask_shard") and (cdir / "labels" / "masks").is_dir()),
                "extracted_frames": n_frames,
            })

    check_groups(manifest)
    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2))
    print(f"Prepared {len(manifest)} clips -> {manifest_path}")
    return manifest


def main() -> None:
    ap = argparse.ArgumentParser(description="Download and materialize a Sim2Rim Hugging Face subset.")
    ap.add_argument("--repo", default="nyamkhuu/sim2rim-hoops-10h-720p", help="HF dataset repo ID or local hf/ export directory")
    ap.add_argument("--out", type=Path, default=Path("./sim2rim_subset"), help="Output workspace directory")
    ap.add_argument("--splits", nargs="+", default=["train", "val"], help="Splits to prepare")
    ap.add_argument("--max-clips", type=int, default=8, help="Max clips per split (0 = all)")
    ap.add_argument("--frame-stride", type=int, default=5, help="Extract every Nth frame (1 = all 30 fps frames)")
    ap.add_argument("--max-frames-per-clip", type=int, default=None, help="Optional cap on decoded frames per clip")
    ap.add_argument("--with-masks", action="store_true", help="Also download & unpack pixel-exact mask shards")
    ap.add_argument("--only-with-masks", action="store_true", help="Select only clips that include pixel seg masks")
    ap.add_argument("--only-multiview", action="store_true", help="Select only synchronized 4-camera multiview clips")
    ap.add_argument("--renderer", choices=["eevee", "cycles"], default=None, help="Optional renderer filter")
    ap.add_argument("--skip-frames", action="store_true", help="Skip MP4 download & frame decoding (e.g. for 2D->3D pose)")
    ap.add_argument("--clip-ids", nargs="+", default=None, help="Optional explicit clip IDs to fetch")
    args = ap.parse_args()

    prepare_subset(
        args.repo,
        args.out,
        splits=tuple(args.splits),
        max_clips=None if args.max_clips == 0 else args.max_clips,
        frame_stride=args.frame_stride,
        max_frames_per_clip=args.max_frames_per_clip,
        with_masks=args.with_masks or args.only_with_masks,
        only_with_masks=args.only_with_masks,
        only_multiview=args.only_multiview,
        renderer=args.renderer,
        skip_frames=args.skip_frames,
        clip_ids=set(args.clip_ids) if args.clip_ids else None,
    )


if __name__ == "__main__":
    main()
