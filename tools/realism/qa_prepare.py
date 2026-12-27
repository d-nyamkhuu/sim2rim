"""Prepare a showcase and inspect the shooter's framing in one or more camera views."""

import argparse
import json
import os
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np


def framing(view, scene):
    from sim2rim.camera import project

    selected = scene.get("selection") or {}
    gathers = (e for e in scene["events"] if e["type"] == "shot_start" and e.get("observed", True))
    if selected.get("type") == "shot_start":
        shot = next((e for e in gathers if e["frame"] == selected["frame"] and e.get("tick") == selected.get("tick")), None)
    else:
        shot = next(gathers, None)
    if shot is None:
        raise ValueError("The clip needs an observed shot gather. Increase QA_DUR or choose a shooting play.")
    pid, gather = shot["player"], shot["frame"]
    frames = range(max(0, gather - 12), min(scene["n_frames"], gather + 48))
    visible, heights = 0, []
    with np.load(view / "gt.npz") as data:
        poses = data["joints"][:, pid]
        K, R, t = (data[k] for k in ("cam_K", "cam_R", "cam_t"))
        lens = data["dist_coeffs"] if "dist_coeffs" in data else None
        for i in frames:
            uv, depth = project(K[i], R[i], t[i], poses[i], lens[i] if lens is not None else None)
            if (depth <= 0).any():
                continue
            heights.append(np.ptp(uv[:, 1]))
            visible += int(((uv > 0) & (uv < [scene["width"], scene["height"]])).all())
    median = f"{np.median(heights):.0f}px" if heights else "unavailable"
    env = scene["env"]
    venue = env.get("type") if isinstance(env, dict) else env
    floor = scene.get("floor")
    print(
        f"{view.name}: camera {scene['camera']} shooter pid {pid} gather f{gather} | on-screen height median {median}"
        f" | fully visible {visible}/{len(frames)} frames | env {venue} floor {floor.get('tone') if isinstance(floor, dict) else floor}"
        f" lefty {scene['people_meta'][pid]['left_handed']}"
    )
    return pid


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("seed", type=int)
    parser.add_argument("cameras")
    parser.add_argument("width", type=int, nargs="?", default=1280)
    parser.add_argument("height", type=int, nargs="?", default=720)
    parser.add_argument("--reference", type=Path)
    args = parser.parse_args(argv)
    if os.getenv("QA_NOPASS") == "1":
        parser.error("QA_NOPASS disabled obsolete solver passes. Use saved baseline and refined replays for comparisons.")
    sys.path.insert(0, str(args.repo.resolve()))
    from sim2rim.camera import CAMERA_TYPES
    from sim2rim.pipeline import ClipConfig, prepare_clip
    from tools.realism import rom_check

    names = args.cameras.split(",")
    if len(set(names)) != len(names) or any(n not in (*CAMERA_TYPES, "director") for n in names):
        parser.error("Expected distinct supported camera names")
    views = [args.out / "views" / name for name in names] if len(names) > 1 else [args.out]
    config = ClipConfig(
        seed=args.seed,
        camera=names[0],
        cameras=names if len(names) > 1 else None,
        width=args.width,
        height=args.height,
        duration=float(os.getenv("QA_DUR", "3.6")),
        start=os.getenv("QA_START", "euro_step") or None,
        outcomes=os.environ["QA_OUTCOMES"].split(",") if os.getenv("QA_OUTCOMES") else None,
        required_event=os.getenv("QA_EVENT") or None,
        quality="preview",
        overlay=False,
        video_only=True,
        motion_blur=False,
        formats=[],
    )
    if not args.out.exists() or not any(args.out.iterdir()):
        prepare_clip(config, str(args.out))
    elif any(not (view / name).is_file() for view in views for name in ("scene.json", "gt.npz")):
        parser.error("The existing preparation is incomplete or uses different views. Choose a fresh directory.")
    reference = args.reference or rom_check.REF
    env = rom_check.Envelope(reference) if args.reference or rom_check.available() else None
    if env is None:
        print("Range of motion skipped because no envelope was found")
    for view, camera in zip(views, names):
        scene = json.loads((view / "scene.json").read_text())
        if scene.get("clip_config") != asdict(config) or scene["camera"] != camera:
            parser.error("Existing view differs from the requested configuration. Choose a fresh directory.")
        pid = framing(view, scene)
        if env is not None:
            flags = rom_check.clip_flags(view, view / "rom_flags.json", env)
            mine = [flag for flag in flags if flag["pid"] == pid]
            print(f"{view.name}: {len(flags)} flagged runs ({len(mine)} on the shooter)")
            for flag in mine[:8]:
                print(flag["text"])


if __name__ == "__main__":
    main()
