"""Extract calibrated video frames and visible instance crops once per view."""

import json
import subprocess
import zlib
from fractions import Fraction
from pathlib import Path
from struct import pack
from tempfile import TemporaryDirectory

import numpy as np


def _chunk(kind, data):
    return pack(">I", len(data)) + kind + data + pack(">I", zlib.crc32(kind + data))


def _png(path, rgb):
    h, w, _ = rgb.shape
    # RGB8, a zero filter byte at each scanline, no ancillary colour conversion.
    raw = np.empty((h, 1 + w * 3), np.uint8)
    raw[:, 0] = 0
    raw[:, 1:] = rgb.reshape(h, w * 3)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(
        b"\x89PNG\r\n\x1a\n"
        + _chunk(b"IHDR", pack(">2I5B", w, h, 8, 2, 0, 0, 0))
        + _chunk(b"IDAT", zlib.compress(raw.tobytes(), 2))
        + _chunk(b"IEND", b"")
    )


def extract(master, root, video, crops):
    """Stage files until the final frame has been checked for alignment."""
    source = Path(video).resolve(strict=True)
    if not source.is_file():
        raise ValueError("Expected a local video file")
    probe = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height,avg_frame_rate,time_base:frame=best_effort_timestamp_time",
            "-of",
            "json",
            str(source),
        ],
        timeout=120,
    )
    metadata = json.loads(probe)
    streams = metadata["streams"]
    if not streams:
        raise ValueError("Expected a video stream")
    stream = streams[0]
    w, h = master["width"], master["height"]
    try:
        rate = float(Fraction(stream["avg_frame_rate"]))
        tolerance = float(Fraction(stream["time_base"])) + 1e-6
    except (KeyError, ZeroDivisionError, ValueError) as exc:
        raise ValueError("Missing or invalid video timing") from exc
    if (stream["width"], stream["height"]) != (w, h) or abs(rate - master["fps"]) > 1e-5:
        raise ValueError("Video dimensions or frame rate disagree with calibration")
    frames = metadata.get("frames", [])
    if len(frames) != len(master["frames"]):
        raise ValueError("Video frame count disagrees with labels")
    try:
        times = np.array([float(f["best_effort_timestamp_time"]) for f in frames])
    except (KeyError, ValueError) as exc:
        raise ValueError("Missing video timestamp") from exc
    relative = times - times[0]
    if (
        not np.isfinite(relative).all()
        or np.any(np.diff(times) <= 0)
        or np.max(abs(relative - np.arange(len(times)) / rate)) > tolerance
    ):
        raise ValueError("Video timestamps disagree with labels")
    paths = []
    with TemporaryDirectory(dir=root) as directory:
        temp = Path(directory)
        command = [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-xerror",
            "-err_detect",
            "explode",
            "-noautorotate",
            "-i",
            str(source),
            "-map",
            "0:v:0",
            "-vsync",
            "0",
            "-pix_fmt",
            "rgb24",
            "-f",
            "rawvideo",
            "-",
        ]
        with subprocess.Popen(command, stdout=subprocess.PIPE) as process:
            try:
                for n, frame in enumerate(master["frames"], 1):
                    data = process.stdout.read(3 * w * h)
                    if len(data) != 3 * w * h:
                        raise ValueError(f"Video is missing expected frame {n}")
                    image = np.frombuffer(data, np.uint8).reshape(h, w, 3)
                    path = Path("images") / f"{n:06d}.png"
                    _png(temp / path, image)
                    paths.append(path)
                    if crops:
                        for obj in [*frame["players"], frame["ball"]]:
                            x, y, width, height = obj["bbox"]
                            if width:
                                label = f"actor_{obj['id']:03d}" if "id" in obj else "ball"
                                path = Path("crops") / label / f"{n:06d}.png"
                                _png(temp / path, image[y : y + height, x : x + width])
                                paths.append(path)
                if process.stdout.read(1):
                    raise ValueError("Video is longer than the label sequence")
                if process.wait():
                    raise ValueError("Video decoding failed")
            finally:
                if process.poll() is None:
                    process.kill()
        for path in paths:
            (root / path).parent.mkdir(parents=True, exist_ok=True)
            (temp / path).replace(root / path)
    return [root / path for path in paths]
