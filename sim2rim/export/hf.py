"""Hugging Face Hub Hybrid dataset exporter.

Produces a Hub-ready layout under `<out_dir>/hf/` that stays well under HF Hub's
10k files/folder and 100k files/repo limits while preserving full Dataset Viewer
and DuckDB/SQL support:

    hf/
    ├── README.md                              # HF Dataset Card + YAML configs/data_files
    ├── data/{train,val,test}.parquet          # Clip-level table (or .jsonl if pyarrow absent)
    ├── videos/{train,val,test}/shard_0000/    # Sharded MP4 clips (<= shard_size per dir)
    ├── annotations/{train,val,test}/          # Per-shard .tar.gz of JSON/CSV/TXT/npz labels
    └── masks/{train,val,test}/                # Optional per-shard .tar of PNG pixel masks
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import json
import math
import os
from pathlib import Path
import shutil
import tarfile

from ..clip import view_dirs
from ..core.paths import SCENE_FILE, clip_root_dir
from ..world import WORLD_FILE
from .publication import staged_dataset

_SINGLE_ANNOTATION_FILES = (
    SCENE_FILE,
    "gt.npz",
    "labels/clip.json",
    "labels/master.jsonl",
    "labels/play_by_play.json",
    "labels/camera/cameras.json",
)
_ANNOTATION_DIRS = (
    "labels/coco",
    "labels/tracknet",
    "labels/events",
    "labels/ava",
    "labels/crops",
)
_MASK_DIRS = ("labels/masks", "labels/court_lines")


def _link_or_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def _seq_id(folder: str, split: str) -> str:
    p = Path(folder)
    if p.parent.name == "views" and (p.parent.parent / "multiview.json").is_file():
        base = f"{p.parent.parent.name}_{p.name}"
    else:
        base = p.name
    return f"{split}_{base}"


def _multiview_group(folder: str, split: str) -> str | None:
    p = Path(folder)
    if p.parent.name == "views" and (p.parent.parent / "multiview.json").is_file():
        return f"{split}_{p.parent.parent.name}"
    return None


def _iter_annotation_files(vdir: Path):
    """Yield `(src_path, rel_path_in_clip)` for non-mask annotation files (skipping image symlinks)."""
    for rel in _SINGLE_ANNOTATION_FILES:
        src = vdir / rel
        if src.is_file():
            yield src, rel
    for rel_dir in _ANNOTATION_DIRS:
        base = vdir / rel_dir
        if not base.is_dir():
            continue
        for root, _, files in os.walk(base):
            for fn in sorted(files):
                p = Path(root) / fn
                if p.is_file() and not p.is_symlink():
                    yield p, p.relative_to(vdir).as_posix()
    # YOLO: include data.yaml and labels/*.txt (skip images/ symlinks to raw frames)
    yolo_root = vdir / "labels" / "yolo"
    if yolo_root.is_dir():
        for sub in sorted(os.listdir(yolo_root)):
            sdir = yolo_root / sub
            if not sdir.is_dir():
                continue
            if (y := sdir / "data.yaml").is_file():
                yield y, y.relative_to(vdir).as_posix()
            ldir = sdir / "labels"
            if ldir.is_dir():
                for fn in sorted(os.listdir(ldir)):
                    p = ldir / fn
                    if p.is_file():
                        yield p, p.relative_to(vdir).as_posix()
    # MOT: include gt/*.txt and seqinfo.ini (skip img1/ symlinks)
    mot_root = vdir / "labels" / "mot"
    if mot_root.is_dir():
        for seq in sorted(os.listdir(mot_root)):
            sdir = mot_root / seq
            if not sdir.is_dir():
                continue
            if (ini := sdir / "seqinfo.ini").is_file():
                yield ini, ini.relative_to(vdir).as_posix()
            gdir = sdir / "gt"
            if gdir.is_dir():
                for fn in sorted(os.listdir(gdir)):
                    p = gdir / fn
                    if p.is_file():
                        yield p, p.relative_to(vdir).as_posix()


def _iter_mask_files(vdir: Path):
    """Yield `(src_path, rel_path_in_clip)` for pixel mask PNGs (`labels/masks/`, `labels/court_lines/`)."""
    for rel_dir in _MASK_DIRS:
        base = vdir / rel_dir
        if not base.is_dir():
            continue
        for fn in sorted(os.listdir(base)):
            p = base / fn
            if p.is_file() and not p.is_symlink():
                yield p, p.relative_to(vdir).as_posix()


def _write_tar_shard(tar_path: Path, items: list[tuple[str, str]], file_iter, *, mode: str = "w:gz") -> int:
    """Pack `(clip_id, vdir)` items into a `.tar` or `.tar.gz` shard atomically. Returns number of clips written."""
    entries: list[tuple[Path, str]] = []
    clips_seen: set[str] = set()
    worlds: set[Path] = set()
    for cid, vdir in items:
        vp = Path(vdir)
        if file_iter is _iter_annotation_files:
            root = clip_root_dir(vp)
            world = root / WORLD_FILE
            if world.is_file() and world not in worlds:
                # A shard is independently readable, including when a rig spans two shards.
                group = cid if root == vp.resolve() else cid.removesuffix("_" + vp.name)
                entries.append((world, f"{group}/{WORLD_FILE}"))
                worlds.add(world)
        for src, rel in file_iter(vp):
            entries.append((src, f"{cid}/{rel}"))
            clips_seen.add(cid)
    if not entries:
        return 0
    tar_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = tar_path.with_name(f".{tar_path.name}.{os.getpid()}.tmp")
    open_kw = {"compresslevel": 6} if mode == "w:gz" else {}
    try:
        with tarfile.open(tmp, mode, **open_kw) as tf:
            for src, arcname in entries:
                tf.add(src, arcname=arcname)
        os.replace(tmp, tar_path)
    finally:
        if tmp.exists():
            tmp.unlink()
    return len(clips_seen)


def _write_shard_job(args: tuple[str, list[tuple[str, str]], bool, str]) -> tuple[str, int]:
    """Top-level picklable worker for parallel shard packing."""
    tar_str, shard_items, is_masks, mode = args
    file_iter = _iter_mask_files if is_masks else _iter_annotation_files
    return tar_str, _write_tar_shard(Path(tar_str), shard_items, file_iter, mode=mode)


def _read_json_if_exists(path: Path) -> dict | list | None:
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def _write_split_table(data_dir: Path, split: str, rows: list[dict], progress=print) -> tuple[Path, str]:
    """Write `data/{split}.parquet` via pyarrow, or `data/{split}.jsonl` fallback if pyarrow is absent."""
    data_dir.mkdir(parents=True, exist_ok=True)
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
    except ImportError:
        out = data_dir / f"{split}.jsonl"
        tmp = out.with_suffix(f".{os.getpid()}.tmp")
        with tmp.open("w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        os.replace(tmp, out)
        progress("[sim2rim/hf] pyarrow not installed; wrote JSONL metadata (install with `uv sync --extra hf` for Parquet)")
        return out, "jsonl"
    out = data_dir / f"{split}.parquet"
    tmp = out.with_suffix(f".{os.getpid()}.tmp")
    table = pa.Table.from_pylist(rows)
    pq.write_table(table, tmp, compression="zstd")
    os.replace(tmp, out)
    return out, "parquet"


def _dataset_card(split_files: dict[str, str], summary: dict, *, table_format: str) -> str:
    data_files_yaml = "\n".join(f"      - split: {sp}\n        path: {rel}" for sp, rel in split_files.items())
    total_clips = sum(v["clips"] for v in summary.values())
    total_hours = round(sum(v["hours"] for v in summary.values()), 3)
    has_masks = any(v["mask_shards"] > 0 for v in summary.values())
    split_rows = "\n".join(
        f"| `{sp}` | {v['clips']} | {v['hours']:.2f} h | {v['annotation_shards']} | {v['mask_shards']} |"
        for sp, v in summary.items()
    )
    return f"""---
license: mit
task_categories:
  - object-detection
  - video-classification
  - keypoint-detection
  - image-segmentation
tags:
  - basketball
  - sports-analytics
  - synthetic
  - multi-object-tracking
  - pose-estimation
  - sim2rim
configs:
  - config_name: default
    data_files:
{data_files_yaml}
---

# Sim2Rim Synthetic Basketball Dataset

Generated with [`sim2rim`](https://github.com/d-nyamkhuu/sim2rim) ({total_clips} video clips, {total_hours:.2f} hours total).

## Splits

| Split | Clips | Duration | Annotation Shards (`.tar.gz`) | Mask Shards (`.tar`) |
| :--- | ---: | ---: | ---: | ---: |
{split_rows}

## Directory Layout

- `data/*.{table_format}` — Clip-level index (`clip_id`, `video`, `camera`, `environment`, `court`, `defense`, `events_json`, `play_by_play_json`, `annotation_shard`, `mask_shard`).
- `videos/<split>/shard_XXXX/<clip_id>.mp4` — Sharded H.264 MP4 clips (bounded per directory for Hugging Face Hub limits).
- `annotations/<split>/shard_XXXX.tar.gz` — Per-shard archive of `master.jsonl`, `clip.json`, `gt.npz`, `world.npz` (under the multiview group or single clip ID), `cameras.json`, COCO, YOLO labels, MOT, TrackNet, AVA, Events, and Play-by-Play.
{"- `masks/<split>/shard_XXXX.tar` — Optional pixel-exact instance & court-line PNG masks (stored separately so non-segmentation users can skip downloading them)." if has_masks else "- Pixel mask shards were omitted (`--no-id-pass` or `--video-only`)."}

## Quick Load

```python
from datasets import load_dataset

ds = load_dataset("<your-org>/<your-dataset>", split="train")
print(ds[0]["clip_id"], ds[0]["video"], ds[0]["annotation_shard"])
```
"""


def export_hf_dataset(out_dir: str | Path, manifest_rows: list[dict], *, shard_size: int = 100,
                      video_only: bool = False, progress=print) -> dict:
    """Export completed clips into a Hugging Face Hub-ready Hybrid layout under `<out_dir>/hf/`."""
    root = Path(out_dir)
    with staged_dataset(root / "hf") as hf_root:
        summary = _write_hf(root, hf_root, manifest_rows, shard_size, video_only, progress)
    return dict(root=str(root / "hf"), splits=summary)


def _write_hf(root, hf_root, manifest_rows, shard_size, video_only, progress):

    by_split: dict[str, list[tuple[str, dict]]] = {}
    for row in manifest_rows:
        cdir = root / row["rel_dir"]
        if not cdir.is_dir():
            continue
        for v in view_dirs(str(cdir)):
            if video_only and not os.path.isfile(os.path.join(v, "video.mp4")):
                continue
            if not video_only and not os.path.isfile(os.path.join(v, "labels", "clip.json")):
                continue
            by_split.setdefault(row["split"], []).append((v, row))

    summary: dict[str, dict] = {}
    split_files: dict[str, str] = {}
    table_format = "parquet"

    # Build shard jobs across all splits and pack tar/tar.gz archives in parallel across CPU cores.
    shard_jobs: list[tuple[str, list[tuple[str, str]], bool, str]] = []
    split_chunks: dict[str, list[tuple[int, list[tuple[str, dict]], list[tuple[str, str]]]]] = {}
    for split, items in by_split.items():
        n_shards = max(1, math.ceil(len(items) / shard_size))
        chunks_info = []
        for si in range(n_shards):
            chunk = items[si * shard_size:(si + 1) * shard_size]
            shard_items = [(_seq_id(v, row["split"]), v) for v, row in chunk]
            chunks_info.append((si, chunk, shard_items))
            if not video_only:
                shard_jobs.append((str(hf_root / "annotations" / split / f"shard_{si:04d}.tar.gz"), shard_items, False, "w:gz"))
                shard_jobs.append((str(hf_root / "masks" / split / f"shard_{si:04d}.tar"), shard_items, True, "w"))
        split_chunks[split] = chunks_info

    shard_counts: dict[str, int] = {}
    if shard_jobs:
        max_w = min(len(shard_jobs), max(1, min(8, os.cpu_count() or 1)))
        if max_w > 1 and len(shard_jobs) > 1:
            with ProcessPoolExecutor(max_workers=max_w) as pool:
                for tar_str, cnt in pool.map(_write_shard_job, shard_jobs):
                    shard_counts[tar_str] = cnt
                    if cnt:
                        progress(f"[sim2rim/hf] packed {Path(tar_str).relative_to(hf_root).as_posix()} ({cnt} clips)")
        else:
            for job in shard_jobs:
                tar_str, cnt = _write_shard_job(job)
                shard_counts[tar_str] = cnt

    for split, chunks_info in split_chunks.items():
        table_rows: list[dict] = []
        n_ann_shards = n_mask_shards = 0
        total_sec = 0.0

        for si, chunk, shard_items in chunks_info:
            ann_rel = None
            if not video_only:
                ann_path = hf_root / "annotations" / split / f"shard_{si:04d}.tar.gz"
                if shard_counts.get(str(ann_path), 0):
                    ann_rel = ann_path.relative_to(hf_root).as_posix()
                    n_ann_shards += 1

            mask_rel = None
            if not video_only:
                mask_path = hf_root / "masks" / split / f"shard_{si:04d}.tar"
                if shard_counts.get(str(mask_path), 0):
                    mask_rel = mask_path.relative_to(hf_root).as_posix()
                    n_mask_shards += 1

            vid_shard_dir = hf_root / "videos" / split / f"shard_{si:04d}"
            for (cid, vdir), (_, row) in zip(shard_items, chunk):
                vp = Path(vdir)
                cfg = row["config"]
                scene = _read_json_if_exists(vp / SCENE_FILE) or {}
                pbp = _read_json_if_exists(vp / "labels" / "play_by_play.json")
                vid_src = vp / "video.mp4"
                vid_rel = None
                if vid_src.is_file():
                    vid_dst = vid_shard_dir / f"{cid}.mp4"
                    _link_or_copy(vid_src, vid_dst)
                    vid_rel = vid_dst.relative_to(hf_root).as_posix()
                dur = float(scene.get("duration", cfg.get("duration", 0.0)))
                total_sec += dur
                table_rows.append(dict(
                    clip_id=cid,
                    split=split,
                    seed=int(row["seed"]),
                    multiview_group=_multiview_group(vdir, split),
                    video=vid_rel,
                    camera=scene.get("camera") or cfg.get("camera"),
                    environment=(scene.get("env") or {}).get("type") or cfg.get("environment"),
                    court=scene.get("court") or cfg.get("court"),
                    defense=scene.get("defense") or cfg.get("defense"),
                    start=scene.get("start") or cfg.get("start"),
                    required_event=cfg.get("required_event"),
                    duration=dur,
                    fps=float(scene.get("fps", cfg.get("fps", 30.0))),
                    n_frames=int(scene.get("n_frames", round(dur * float(cfg.get("fps", 30.0))))),
                    width=int(scene.get("width", cfg.get("width") or 0)),
                    height=int(scene.get("height", cfg.get("height") or 0)),
                    renderer=(scene.get("render") or {}).get("engine") or cfg.get("renderer"),
                    annotation_shard=ann_rel,
                    mask_shard=mask_rel,
                    events_json=json.dumps(scene.get("events", [])),
                    play_by_play_json=json.dumps(pbp) if pbp is not None else None,
                ))

        tbl_path, table_format = _write_split_table(hf_root / "data", split, table_rows, progress=progress)
        split_files[split] = tbl_path.relative_to(hf_root).as_posix()
        summary[split] = dict(
            clips=len(table_rows),
            hours=round(total_sec / 3600.0, 4),
            table=split_files[split],
            table_format=table_format,
            annotation_shards=n_ann_shards,
            mask_shards=n_mask_shards,
        )

    if split_files:
        (hf_root / "README.md").write_text(_dataset_card(split_files, summary, table_format=table_format))
    return summary
