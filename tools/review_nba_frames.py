"""Align local footage with two rendered clips and build an offline frame viewer. See docs/FOOTAGE.md."""

import argparse
import csv
import json
import os
import re
import subprocess
import sys
from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import ClassVar
from urllib.parse import quote

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sim2rim.camera import project
from sim2rim.core.skeleton import J


def font(size):
    try:
        return ImageFont.truetype("DejaVuSans.ttf", size)
    except OSError:
        return ImageFont.load_default()


TITLE, LABEL = font(20), font(16)
TILE = (340, 204)


def crop(image, center, span):
    """Sample a fixed-size tile even if the subject extends beyond the image."""
    if not np.isfinite(span) or span <= 0 or np.shape(center) != (2,) or not np.isfinite(center).all():
        raise ValueError("Expected finite crop center and positive span")
    half = np.array(TILE) * span / (2 * TILE[1])
    return image.transform(TILE, Image.Transform.EXTENT, (*np.subtract(center, half), *np.add(center, half)), Image.Resampling.BICUBIC)


def index(value, size, name):
    if type(value) is not int or not 0 <= value < size:
        raise ValueError(f"{name} must be an integer from 0 to {size - 1}")
    return value


class Render:
    def __init__(self, root, config):
        self.directory = root / config["path"]
        scene = json.loads((self.directory / "scene.json").read_text())
        self.count = scene["n_frames"]
        self.fps = float(scene["fps"])
        self.people = scene["people_meta"]
        shot = next((e for e in scene["events"] if e["type"] == "shot" and e.get("observed", True)), {})
        self.anchor = index(config.get("frame", shot.get("frame")), self.count, "render anchor frame")
        self.pid = index(config.get("player", shot.get("player")), len(self.people), "shooter")
        with np.load(self.directory / "gt.npz") as gt:
            for key in ("pos", "joints", "cam_K", "cam_R", "cam_t", "vel", "airborne", "cut"):
                array = gt[key]
                if len(array) != self.count:
                    raise ValueError(f"Wrong {key} frame count in {self.directory}")
                setattr(self, key, array)
            self.lens = gt["dist_coeffs"] if "dist_coeffs" in gt else [None] * self.count

    def image(self, i):
        with Image.open(self.directory / "frames" / f"rgb_{i + 1:04d}.jpg") as im:
            return im.convert("RGB")

    def project(self, i, xyz):
        return project(self.cam_K[i], self.cam_R[i], self.cam_t[i], xyz, self.lens[i])

    def subject(self, image, i, pid):
        xy = self.pos[i, pid]
        xyz = [(*xy, 0), (*xy, self.people[pid]["height"]), self.joints[i, pid, J["spine"]]]
        uv, depth = self.project(i, xyz)
        if min(depth) <= 0:
            return Image.new("RGB", TILE)
        return crop(image, uv[2], max(16, np.linalg.norm(uv[1] - uv[0])) * 1.64)

    def tilt(self, i):
        joints = [J[k] for k in ("l_shoulder", "r_shoulder", "l_hip", "r_hip")]
        uv, depth = self.project(i, self.joints[i, self.pid, joints])
        x, y = uv[:2].mean(axis=0) - uv[2:].mean(axis=0)
        return None if min(depth) <= 0 else np.degrees(np.arctan2(abs(x), -y))


def probe(path):
    raw = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-threads",
            "1",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height:frame=best_effort_timestamp_time",
            "-of",
            "json",
            str(path),
        ]
    )
    data = json.loads(raw)
    stream = data["streams"][0]
    return (stream["width"], stream["height"]), np.array([float(f["best_effort_timestamp_time"]) for f in data["frames"]])


def frames(path, size, first, last):
    cmd = [
        "ffmpeg",
        "-nostdin",
        "-v",
        "error",
        "-threads",
        "1",
        "-noautorotate",
        "-i",
        str(path),
        "-map",
        "0:v:0",
        "-vf",
        rf"select=between(n\,{first}\,{last})",
        "-vsync",
        "0",
        "-frames:v",
        str(last - first + 1),
        "-an",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-threads",
        "1",
        "pipe:1",
    ]
    with subprocess.Popen(cmd, stdout=subprocess.PIPE) as reader:
        length = size[0] * size[1] * 3
        for n in range(first, last + 1):
            buf = reader.stdout.read(length)
            if len(buf) != length:
                raise OSError(f"Missing source frame {n}")
            yield n, Image.frombytes("RGB", size, buf)
        if reader.wait():
            raise RuntimeError(f"Failed to decode {path}")


class Shooters:
    filename = "comparison.mp4"
    slowdown = 1
    viewer: ClassVar = {}
    columns: ClassVar = ["reference_cue", "broadcast_deg", "previous_deg", "updated_deg"]

    def __init__(self, root, play, runs, times, size):
        _old, new = runs
        self.first = play.get("first", play["release"] - new.anchor)
        self.last = play.get("last", play["release"] - new.anchor + new.count - 1)
        self.span = play.get("span", 0.45 * size[1])
        self.knots = np.asarray(play.get("knots", []), dtype=float)
        if self.knots.size and (self.knots.ndim != 2 or self.knots.shape[1] != 3 or np.any(np.diff(self.knots[:, 0]) <= 0)):
            raise ValueError("Expected increasing [frame, x, y] crop guides")
        self.angles = {}
        if "angles" in play:
            with (root / play["angles"]).open(newline="") as f:
                self.angles = {int(r["source_frame"]): float(r["broadcast_deg"]) for r in csv.DictReader(f)}

    def draw(self, board, ref, n, runs, ids, cue):
        draw = ImageDraw.Draw(board)
        old, new = runs
        prev, i = ids
        full = new.image(i)
        for x, image in ((0, ref), (520, full)):
            board.paste(ImageOps.pad(image, (520, 292), method=Image.Resampling.LANCZOS), (x, 35))
        if self.knots.size and self.knots[0, 0] <= n <= self.knots[-1, 0]:
            center = [np.interp(n, self.knots[:, 0], self.knots[:, k]) for k in (1, 2)]
            board.paste(crop(ref, center, self.span), (0, 354))
        else:
            draw.text((16, 435), "See source above", font=LABEL)
        if prev is not None:
            board.paste(old.subject(old.image(prev), prev, old.pid), (350, 354))
        else:
            draw.text((366, 435), "Outside previous clip", font=LABEL)
        board.paste(new.subject(full, i, new.pid), (700, 354))
        for x, caption in [(5, "Source"), (355, "Previous" if prev is None else f"Previous · frame {prev}"), (705, f"Updated · frame {i}")]:
            draw.text((x, 330), caption, font=LABEL)
        draw.text((10, 563), cue, font=LABEL)
        angles = [self.angles.get(n), None if prev is None else old.tilt(prev), new.tilt(i)]
        text = "   ".join(f"{k} {v:.0f}°" for k, v in zip(("Source", "Previous", "Updated"), angles) if v is not None)
        draw.text((540, 563), "Torso tilt   " + text, font=LABEL, fill="#a9dbd9")
        return [cue, *angles]


def build(root, dest, play, layout):
    path = (root / play["source"]).resolve(strict=True)
    size, times = probe(path)
    release = index(play["release"], len(times), "release")
    runs = [Render(root, play[k]) for k in ("previous", "updated")]
    old, new = runs
    rate = Fraction(str(play.get("rate", new.fps)))
    fps = float(rate)
    view = layout(root, play, runs, times, size)
    first, last = view.first, view.last
    if not (0 <= first <= release <= last < len(times)):
        raise ValueError("Source window must cover the anchor and fit the footage")
    if fps <= 0 or abs(new.fps - fps) > 1e-5 or not np.allclose(np.diff(times[first : last + 1]), 1 / fps, rtol=0, atol=2e-5):
        raise ValueError("Source or updated render cadence mismatch")
    start = new.anchor + first - release
    if start < 0 or new.anchor + last - release >= new.count:
        raise ValueError("Updated render does not cover the selected window")
    cues = sorted(play.get("cues", []), reverse=True)
    folder = dest / play["key"]
    folder.mkdir()
    title = play.get("title", play["key"])
    with (folder / "frames.csv").open("w", newline="") as table:
        writer = csv.writer(table)
        writer.writerow(["source_frame", "source_pts_s", "relative_to_release_s", "previous_frame", "updated_frame", *view.columns])
        for n, ref in frames(path, size, first, last):
            delta = times[n] - times[release]
            prev = old.anchor + (n - release if abs(old.fps - fps) <= 1e-5 else round(delta * old.fps))
            ids = (prev if 0 <= prev < old.count else None, new.anchor + n - release)
            cue = next((s for f, s in cues if f <= n), "")
            board = Image.new("RGB", (1040, 590), "#151a20")
            draw = ImageDraw.Draw(board)
            draw.text((10, 5), title, font=TITLE)
            draw.text((540, 9), f"Source {n}    ·    {times[n]:.3f} s    ·    Anchor {delta:+.3f} s", font=LABEL, fill="#cbd7df")
            values = view.draw(board, ref, n, runs, ids, cue)
            board.save(folder / f"{n - first:04d}.jpg", quality=90, subsampling=0)
            writer.writerow([n, f"{times[n]:.6f}", f"{delta:.6f}", *ids, *values])
    return dict(
        key=play["key"],
        title=title,
        first=first,
        count=last - first + 1,
        shot=release - first,
        rate=fps,
        simStart=start,
        url=quote(os.path.relpath(path, dest)),
        **view.viewer,
    )


def encode(dest, plays, layout):
    args, filters = [], []
    for i, play in enumerate(plays):
        rate = Fraction(play["rate"]).limit_denominator(1_000_000) / layout.slowdown
        args.extend(["-threads", "1", "-framerate", str(rate), "-i", f"{play['key']}/%04d.jpg"])
        filters.append(f"[{i}:v]fps=60000/1001,setsar=1[v{i}]")
    inputs = "".join(f"[v{i}]" for i in range(len(plays)))
    filters.append(f"{inputs}concat=n={len(plays)}:v=1:a=0[out]")
    subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            *args,
            "-filter_complex_threads",
            "2",
            "-filter_complex",
            ";".join(filters),
            "-map",
            "[out]",
            "-an",
            "-threads",
            "4",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-crf",
            "19",
            "-preset",
            "veryfast",
            "-movflags",
            "+faststart",
            layout.filename,
        ],
        cwd=dest,
        check=True,
    )


def main(layout=Shooters, argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", type=Path, help="study JSON file")
    parser.add_argument("--out", type=Path, required=True, help="new review directory")
    args = parser.parse_args(argv)
    plays = json.loads(args.study.read_text())["plays"]
    keys = [p["key"] for p in plays]
    if not keys or len(set(keys)) != len(keys) or any(not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_-]*", k) for k in keys):
        parser.error("Each play needs a unique alphanumeric key (letters, digits, underscores or hyphens)")
    if args.out.exists():
        parser.error("Choose a new output directory")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.out.parent) as tmp:
        dest = Path(tmp)
        catalogue = [build(args.study.parent, dest, p, layout) for p in plays]
        template = Path(__file__).with_name("nba_frame_review.html").read_text()
        (dest / "index.html").write_text(template.replace("__PLAYS__", json.dumps(catalogue).replace("<", "\\u003c")))
        encode(dest, catalogue, layout)
        dest.rename(args.out)


if __name__ == "__main__":
    main()
