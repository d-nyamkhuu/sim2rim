"""Render a small labelled clip and verify the decoded outputs. Default duration is one frame."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sim2rim.pipeline import ClipConfig, blender_command, generate_clip


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("seed", type=int, nargs="?", default=1)
    parser.add_argument("duration", type=float, nargs="?", default=1 / 30)
    parser.add_argument("camera", nargs="?", default="broadcast_main")
    parser.add_argument("environment", nargs="?", default="gym")
    args = parser.parse_args()
    cfg = ClipConfig(
        seed=args.seed,
        duration=args.duration,
        quality="preview",
        camera=args.camera,
        environment=args.environment,
        court="nba",
        start="halfcourt",
        width=320,
        height=180,
        samples=1,
        overlay=False,
        mpfb=False,
        formats=["coco", "yolo", "mot", "tracknet", "events", "court"],
        save_blend=True,
    )
    clip = Path(generate_clip(cfg, args.output))
    count = json.loads((clip / "scene.json").read_text())["n_frames"]
    for folder, pattern in (("frames", "rgb_{:04}.jpg"), ("frames_id", "id_{:04}.png"), ("labels/masks", "inst_{:04}.png")):
        paths = sorted((clip / folder).glob("*" + Path(pattern).suffix))
        expected = [clip / folder / pattern.format(i) for i in range(1, count + 1)]
        if paths != expected:
            raise ValueError(f"Unexpected frame sequence in {folder}")
        for path in paths:
            with Image.open(path) as image:
                image.load()
                if image.size != (cfg.width, cfg.height) or image.getbbox() is None:
                    raise ValueError(f"Invalid frame {path}")
    metadata = json.loads((clip / "render_labels.json").read_text())
    if len(metadata["frames"]) != count or any("ball" not in r["objects"] for r in metadata["frames"]):
        raise ValueError("Incomplete Blender labels")
    encoded = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-count_frames",
            "-show_entries",
            "stream=nb_read_frames",
            "-of",
            "csv=p=0",
            str(clip / "video.mp4"),
        ],
        text=True,
    )
    if int(encoded.strip()) != count:
        raise ValueError("Encoded video length differs from the label sequence")
    check = Path(__file__).with_name("check_blender_passes.py").resolve()
    subprocess.run(
        blender_command(cfg) + ["-b", "--factory-startup", "--python-exit-code", "1", "-P", str(check), "--", str(clip)], check=True
    )
    print(f"Verified {count} RGB, ID, mask and video frame(s) in {clip}")


if __name__ == "__main__":
    main()
