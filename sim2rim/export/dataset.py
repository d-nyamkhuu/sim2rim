"""Batch generation + merging per-clip labels into dataset-level files."""
from __future__ import annotations

from dataclasses import replace
import json
import os
from pathlib import Path
import shutil

from ..backends import get_backend
from ..clip import view_dirs
from ..pipeline import ClipConfig, is_clip_done


def generate_dataset(out_dir, n_clips, seed0=0, base: ClipConfig | None = None, progress=print, merge=True,
                     backend="local", resume=False, backend_opts=None):
    os.makedirs(out_dir, exist_ok=True)
    base = base or ClipConfig()
    all_jobs = [(replace(base, seed=seed), os.path.join(out_dir, "clips", f"clip_{seed:06d}")) for seed in range(seed0, seed0 + n_clips)]
    clips, pending = [], []
    for cfg, cd in all_jobs:
        if resume and is_clip_done(cd, cfg):
            clips.append(cd)
        else:
            pending.append((cfg, cd))
    if pending:
        opts = dict(backend_opts or {})
        runner = backend if hasattr(backend, "run_clips") else get_backend(backend, **opts)
        for cd, error in runner.run_clips(pending, progress=progress):
            if error is None:
                clips.append(cd)
            else:
                with open(os.path.join(out_dir, "failures.txt"), "a") as f:
                    f.write(f"{cd}\t{error}\n")
    # Keep index ordering and COCO IDs stable when some earlier seeds were retried.
    completed = set(clips)
    clips = [cd for _, cd in all_jobs if cd in completed]
    if merge and clips:
        merge_clips(out_dir, clips, video_only=base.video_only)
    return clips


def merge_clips(out_dir, clip_dirs, *, video_only=False):
    """Merge per-clip COCO / YOLO / MOT exports into dataset-level structures (symlinks for images)."""
    def sequence_name(folder):
        p = Path(folder)
        return f"{p.parent.parent.name}_{p.name}" if p.parent.name == "views" and (p.parent.parent / "multiview.json").is_file() else p.name

    clip_dirs = [view for folder in clip_dirs for view in view_dirs(folder)]
    if video_only:
        index, clip_dirs = dict(video_only=True, clips=[os.path.relpath(c, out_dir) for c in clip_dirs]), []
    else:
        clip_dirs = [c for c in clip_dirs if os.path.exists(os.path.join(c, "labels", "clip.json"))]
        index = dict(clips=[os.path.relpath(c, out_dir) for c in clip_dirs])

    for name in ("instances_keypoints.json", "court_keypoints.json"):
        merged, img_off, ann_off = None, 0, 0
        for cd in clip_dirs:
            if not os.path.exists(p := os.path.join(cd, "labels", "coco", name)):
                continue
            js, rel = json.loads(Path(p).read_text()), os.path.relpath(cd, out_dir)
            merged = merged or dict(info=dict(description="sim2rim dataset"), images=[], annotations=[], categories=js["categories"])
            idmap = {im["id"]: im["id"] + img_off for im in js["images"]}
            merged["images"].extend(dict(im, id=idmap[im["id"]], file_name=os.path.join(rel, im["file_name"])) for im in js["images"])
            merged["annotations"].extend(dict(a, id=a["id"] + ann_off, image_id=idmap[a["image_id"]]) for a in js["annotations"])
            img_off += max((im["id"] for im in js["images"]), default=0)
            ann_off += max((a["id"] for a in js["annotations"]), default=0)
        if merged is not None:
            os.makedirs(os.path.join(out_dir, "coco"), exist_ok=True)
            with open(os.path.join(out_dir, "coco", name), "w") as f:
                json.dump(merged, f)
        else:
            (Path(out_dir) / "coco" / name).unlink(missing_ok=True)

    for sub in ("detect", "pose", "court"):
        ydir = os.path.join(out_dir, "yolo", sub)
        if os.path.isdir(ydir):
            shutil.rmtree(ydir)
        if not any(os.path.isdir(os.path.join(cd, "labels", "yolo", sub)) for cd in clip_dirs):
            continue
        os.makedirs(os.path.join(ydir, "images"))
        os.makedirs(os.path.join(ydir, "labels"))
        yaml = None
        for cd in clip_dirs:
            if not os.path.isdir(src := os.path.join(cd, "labels", "yolo", sub)):
                continue
            cid, yaml = sequence_name(cd), yaml or (Path(src) / "data.yaml").read_text()
            for f in sorted(os.listdir(os.path.join(src, "labels"))):
                stem = f[:-4]
                if os.path.exists(img := os.path.join(cd, "frames", stem + ".jpg")):
                    os.symlink(os.path.relpath(img, os.path.join(ydir, "images")), os.path.join(ydir, "images", f"{cid}_{stem}.jpg"))
                    shutil.copy(os.path.join(src, "labels", f), os.path.join(ydir, "labels", f"{cid}_{stem}.txt"))
        if yaml:
            (Path(ydir) / "data.yaml").write_text(yaml)

    mdir, seqs = os.path.join(out_dir, "mot", "train"), []
    for cd in clip_dirs:
        cid = sequence_name(cd)
        if os.path.isdir(src := os.path.join(cd, "labels", "mot", cid)):
            os.makedirs(mdir, exist_ok=True)
            if os.path.lexists(dst := os.path.join(mdir, cid)) and os.path.islink(dst):
                os.unlink(dst)  # refresh: the clip may have been re-rendered or moved since the last merge
            if not os.path.lexists(dst):
                os.symlink(os.path.relpath(src, mdir), dst)
            seqs.append(cid)
    if os.path.isdir(mdir):
        for entry in Path(mdir).glob("*"):
            if entry.is_symlink() and entry.name not in set(seqs):
                entry.unlink()
    split = Path(out_dir) / "mot" / "splits_txt" / "train.txt"
    if seqs:
        split.parent.mkdir(exist_ok=True)
        split.write_text("\n".join(seqs) + "\n")
    else:
        split.unlink(missing_ok=True)
    with open(os.path.join(out_dir, "index.json"), "w") as f:
        json.dump(index, f, indent=1)
