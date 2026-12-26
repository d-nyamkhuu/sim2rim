"""Look-dev loop: render pinned stills of four scenes locally and tile them into a contact sheet.
    python tools/lookdev.py <tag> [--set main|final] [--gpus auto|0,1] [--frames 45] [--w 1280 --h 720 --samples 64]
Output: out/_dev/lookdev/<tag>/<scene>/frames/*.jpg and out/_dev/lookdev/<tag>.jpg"""

import argparse
import glob
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from PIL import Image, ImageDraw

from sim2rim.backends.local import LocalBackend, parse_gpus
from sim2rim.export.post import postprocess_frames
from sim2rim.pipeline import ClipConfig, prepare_clip, run_blender

SETS = {
    **{f"rand{b}": [(f"seed{s}", {"seed": s}) for s in range(101 + 4 * b, 105 + 4 * b)] for b in range(3)},
    "cams_a": [
        (f"arena_{c}", {"seed": 50 + i, "environment": "arena", "camera": c, "court": "nba", "start": "halfcourt"})
        for i, c in enumerate(["broadcast_high", "tactical_wide", "baseline_high", "skycam"])
    ],
    "cams_b": [
        (f"gym_{c}", {"seed": 60 + i, "environment": "gym", "camera": c, "court": "ncaa", "start": "halfcourt"})
        for i, c in enumerate(["corner_high", "skycam", "baseline_high", "courtside_handheld"])
    ],
    "scen": [
        ("game_end_arena", {"seed": 31, "environment": "arena", "camera": "broadcast_main", "court": "nba", "start": "game_end"}),
        ("break_gym", {"seed": 32, "environment": "gym", "camera": "tripod_static", "court": "ncaa", "start": "break"}),
        ("warmup_arena", {"seed": 33, "environment": "arena", "camera": "corner_high", "court": "fiba", "start": "pregame_warmup"}),
        ("tipoff_outdoor", {"seed": 34, "environment": "outdoor", "camera": "courtside_handheld", "court": "fiba", "start": "tipoff"}),
    ],
    "final": [
        ("a_arena_broadcast", {"seed": 41, "environment": "arena", "camera": "broadcast_main", "court": "nba", "start": "halfcourt"}),
        ("b_arena_timeout", {"seed": 42, "environment": "arena", "camera": "baseline_high", "court": "wnba", "start": "timeout"}),
        ("c_gym_director", {"seed": 43, "environment": "gym", "camera": "director", "court": "ncaa", "start": "transition"}),
        ("d_outdoor_game_end", {"seed": 44, "environment": "outdoor", "camera": "tripod_static", "court": "fiba", "start": "game_end"}),
    ],
    "main": [
        ("arena_broadcast", {"seed": 11, "environment": "arena", "camera": "broadcast_main", "court": "nba", "start": "halfcourt"}),
        ("arena_low", {"seed": 12, "environment": "arena", "camera": "baseline_low", "court": "nba", "start": "halfcourt"}),
        ("gym", {"seed": 13, "environment": "gym", "camera": "bleacher_phone", "court": "ncaa", "start": "halfcourt"}),
        ("outdoor", {"seed": 14, "environment": "outdoor", "camera": "courtside_handheld", "court": "fiba", "start": "halfcourt"}),
    ],
}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("tag")
    ap.add_argument("--set", choices=SETS, default="main")
    ap.add_argument("--only", default="")
    ap.add_argument("--gpus", default=None, help="local GPU IDs (`auto` or comma list like `0,1`)")
    ap.add_argument("--workers", type=int, default=None, help="parallel local workers (default: GPU count or 1)")
    ap.add_argument("--frames", default="45")
    ap.add_argument("--w", type=int, default=1280)
    ap.add_argument("--h", type=int, default=720)
    ap.add_argument("--samples", type=int, default=64)
    ap.add_argument("--duration", type=float, default=2.0)
    ap.add_argument("--full", action="store_true")
    ap.add_argument("--quality", default="draft")
    a = ap.parse_args()
    root = os.path.join("out", "_dev", "lookdev", a.tag)
    jobs = []
    for name, kw in SETS[a.set]:
        if a.only and name not in a.only.split(","):
            continue
        jobs.append(
            (ClipConfig(duration=a.duration, quality="draft", width=a.w, height=a.h, samples=a.samples, **kw), os.path.join(root, name))
        )
    if not jobs:
        ap.error("No selected scene belongs to this set")
    frames = [int(x) for x in a.frames.split(",")]
    if a.full:  # whole pipeline (labels, ID pass, video) for the pinned scenes
        for cfg, _ in jobs:
            cfg.quality, cfg.width, cfg.height, cfg.samples = a.quality, None, None, None
        print(LocalBackend(gpus=a.gpus, workers=a.workers).run_clips(jobs))
        frames = None
    else:
        gpu_ids = parse_gpus(a.gpus)
        max_workers = max(1, a.workers if a.workers is not None else (len(gpu_ids) or 1))
        frames_csv = ",".join(str(f) for f in frames)

        def _render_still(idx: int, cfg: ClipConfig, od: str) -> str:
            prepare_clip(cfg, od)
            count = json.loads((Path(od) / "scene.json").read_text())["n_frames"]
            if not all(1 <= x <= count for x in frames):
                raise ValueError(f"Expected still frames between 1 and {count}")
            folder = Path(od) / "frames"
            for previous in folder.glob("rgb_*.jpg"):
                previous.unlink()
            (folder / ".post.json").unlink(missing_ok=True)
            env = {"SIM2RIM_FRAMES": frames_csv}
            if gpu_ids:
                gpu_id = gpu_ids[idx % len(gpu_ids)]
                env.update(CUDA_VISIBLE_DEVICES=gpu_id, EGL_VISIBLE_DEVICES=gpu_id, HIP_VISIBLE_DEVICES=gpu_id, SIM2RIM_DEVICE="gpu")
            run_blender(cfg, od, stage="rgb", env=env)
            postprocess_frames(od)
            return od

        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futs = [pool.submit(_render_still, i, cfg, od) for i, (cfg, od) in enumerate(jobs)]
            for fut in as_completed(futs):
                fut.result()
    ims = []
    for _, od in jobs:
        fl = sorted(glob.glob(os.path.join(od, "frames", "rgb_*.jpg")))
        for f in fl if frames else fl[len(fl) // 2 : len(fl) // 2 + 1]:
            im = Image.open(f).convert("RGB")
            ImageDraw.Draw(im).text((8, 8), os.path.basename(od), fill=(255, 255, 0))
            ims.append(im)
    if ims:
        w, h = ims[0].size
        cols = 2
        sheet = Image.new("RGB", (w * cols, h * ((len(ims) + cols - 1) // cols)))
        for i, im in enumerate(ims):
            sheet.paste(im, ((i % cols) * w, (i // cols) * h))
        sheet.save(root + ".jpg", quality=90)
        print("sheet", root + ".jpg")
