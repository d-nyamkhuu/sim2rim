"""Draw two synchronized views and write a seek index for a v3 motion library."""

import argparse
import json
import subprocess
from pathlib import Path

import cv2 as cv
import numpy as np

from sim2rim.core.skeleton import BONES, J

width, height = 1280, 720
dark = (31, 24, 17)
white = (250, 246, 233)
blue = (249, 168, 85)
green = (149, 238, 104)
muted = (185, 162, 142)
grid = (55, 43, 31)
orange = (60, 130, 255)


def line(im, a, b, c, w=1):
    cv.line(im, tuple(a), tuple(b), c, w, cv.LINE_AA)


def dot(im, a, r, c):
    cv.circle(im, tuple(a), r, c, -1, cv.LINE_AA)


def txt(im, t, x, y, s, col, w=1):
    cv.putText(im, t, (x, y), cv.FONT_HERSHEY_SIMPLEX, s, col, w, cv.LINE_AA)


def project(camera, center, scale):
    c, s = np.cos(camera), np.sin(camera)
    v = 0.155
    u = (1 - v * v) ** 0.5
    mat = np.array([[c, s, 0], [v * s, -v * c, -u], [u * s, -u * c, v]])

    def proj(q):
        return (np.asarray(q) - center) @ mat.T * scale + [320, 587, 0]

    return proj


def body(im, d, i, angle, center, scale):
    proj = project(angle, center, scale)

    def xy(q):
        return tuple(np.rint(proj(q)[:2]).astype(int))

    for k in range(-7, 8):
        z = k * 0.50
        x = round(center[0] * 2) * 0.5 + z
        line(im, xy([x, -3.5, 0]), xy([x, 3.5, 0]), grid)
        line(im, xy([center[0] - 3.5, z, 0]), xy([center[0] + 3.5, z, 0]), grid)
    if "rim_center" in d:
        cv.ellipse(im, xy(d["rim_center"]), (int(0.229 * scale), int(0.038 * scale)), 0, 0, 360, orange, 3, cv.LINE_AA)
    if str(d["action"]).startswith("sit"):
        for y in (-0.25, 0.25):
            line(im, xy([-0.21, y, 0.45]), xy([0.32, y, 0.45]), muted, 4)
            for x in (-0.16, 0.27):
                line(im, xy([x, y, 0]), xy([x, y, 0.45]), muted, 2)
        for x in (-0.21, 0.32):
            line(im, xy([x, -0.25, 0.45]), xy([x, 0.25, 0.45]), muted, 4)
    j = d["joints"][i]
    for k, side in enumerate("lr"):
        ankle = j[J[side + "_ankle"]]
        cv.ellipse(im, xy([*ankle[:2], 0]), (33, 6), 0, 0, 360, (20, 14, 10), -1, cv.LINE_AA)
    p = proj(j)
    q = np.rint(p[:, :2]).astype(int)
    edges = []
    for a, b in BONES:
        if b == "head_top":
            continue
        c = blue if a[0:2] == "l_" or b[0:2] == "l_" else white
        w = 16 if a in ["spine", "pelvis", "chest"] or b.endswith("knee") else 11
        edges.append(((p[J[a], 2] + p[J[b], 2]) * 0.5, a, b, c, w))
    for k, side in enumerate("lr"):
        edges.append(
            (p[J[side + "_heel"], 2], side + "_heel", side + "_toe", green if d["foot_contact"][i, k] else (blue if not k else white), 8)
        )
    if "ball_pos" in d:
        ball = d["ball_pos"][i]
        edges.append((proj(ball)[2], "ball", "", orange, 1))
    for _, a, b, color, w in sorted(edges):
        if a == "ball":
            pos = xy(ball)
            radius = round(scale * 0.1194)
            dot(im, pos, radius + 2, dark)
            dot(im, pos, radius, orange)
            for ang in [30, 120]:
                cv.ellipse(im, pos, (int(radius * 0.52), radius), ang, 0, 180, (32, 57, 122), 2, cv.LINE_AA)
            continue
        src, dst = q[J[a]], q[J[b]]
        line(im, src, dst, dark, w + 4)
        line(im, src, dst, color, w)
        dot(im, dst, 7, color)
        dot(im, dst, 3, (63, 49, 36))
        if b == "head":
            dot(im, dst, 19, dark)
            dot(im, dst, 17, white)
            line(im, dst, q[J["nose"]], muted, 5)
    for k, side in enumerate("lr"):
        if d["hand_contact"][i, k]:
            dot(im, q[J[side + "_hand"]], 7, green)


def frames(d, entry, idx, count):
    name = entry["action"]
    pelvis = d["joints"][:, J["pelvis"]]
    follow = np.ptp(pelvis[:, 0]) > 2.54
    scale = 131 if pelvis[:, 2].max() > 1.54 else 154 if pelvis[:, 2].max() > 1.13 else 176
    center = np.array([pelvis[:, 0].mean() + 0.185, pelvis[:, 1].mean(), 0])
    base = np.full((height, width, 3), dark, dtype=np.uint8)
    txt(base, "SIM2RIM     /     MOTION LIBRARY     +     120 HZ", 40, 39, 0.5, green, 1)
    txt(base, name.replace("_", " ").title(), 38, 94, 1.34, white, 3)
    txt(base, f"{idx:02d}    /    {count}", 1100, 50, 0.7, white, 2)
    txt(base, "HALF SPEED", 1100, 89, 0.56, muted, 1)
    line(base, (40, 116), (1240, 116), (81, 62, 49))
    txt(base, "01     THREE-QUARTER", 40, 151, 0.52, muted)
    txt(base, "02     FRONT", 680, 151, 0.52, muted)
    txt(base, entry["group"].upper(), 40, 688, 0.59, white, 1)
    for x, col, word in [(716, green, "Contact"), (855, blue, "Left"), (961, white, "Right")]:
        dot(base, (x, 682), 6, col)
        txt(base, word, x + 18, 688, 0.51, muted)
    last = len(pelvis) - 1
    for i in range(0, last + 1, 2):
        # Include the exact sample for an otherwise missed one-tick touch.
        touch = entry["events"].get("contact")
        if touch == i + 1:
            i = touch
        im = base.copy()
        if follow:
            center[0] = pelvis[i, 0] + 0.152
        for k, angle in enumerate([0.38, np.pi / 2]):
            body(im[:, 640 * k : 640 * (k + 1)], d, i, angle, center, scale)
        im[:122] = base[:122]
        im[644:] = base[644:]
        line(im, (640, 135), (640, 616), (77, 55, 43))
        line(im, (40, 644), (1240, 644), (78, 59, 45), 3)
        line(im, (40, 644), (40 + round(i * 1200 / last), 644), green, 3)
        txt(im, f"{i / 120:.2f} s", 1148, 688, 0.58, white, 1)
        yield im


def add_chapters(root, index, count):
    starts = [round(entry["start_s"] * 30) for entry in index] + [count]
    metadata = [";FFMETADATA1"]
    for i, entry in enumerate(index):
        title = entry["action"].replace("_", " ").title()
        metadata.extend(["[CHAPTER]", "TIMEBASE=1/30", f"START={starts[i]}", f"END={starts[i + 1]}", f"title={title}"])
    output = root / "preview.mp4"
    temporary = root / "preview.chaptered.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-i",
            str(output),
            "-f",
            "ffmetadata",
            "-i",
            "pipe:0",
            "-map",
            "0:v:0",
            "-map_metadata",
            "1",
            "-map_chapters",
            "1",
            "-c",
            "copy",
            "-movflags",
            "+faststart",
            str(temporary),
        ],
        input=("\n".join(metadata) + "\n").encode(),
        check=True,
    )
    temporary.replace(output)


def preview(root):
    entries = [c for c in json.loads((root / "manifest.json").read_text())["clips"] if not c["mirrored"]]
    index = []
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s",
        "1280x720",
        "-r",
        "30",
        "-i",
        "-",
        "-c:v",
        "libx264",
        "-threads",
        "5",
        "-preset",
        "veryfast",
        "-crf",
        "17",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(root / "preview.mp4"),
    ]
    count = 0
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
        for idx, entry in enumerate(entries, 1):
            with np.load(root / entry["file"], allow_pickle=False) as archive:
                d = dict(archive)
            index.append({"action": entry["action"], "group": entry["group"], "start_s": round(count / 30, 4)})
            for frame in frames(d, entry, idx, len(entries)):
                proc.stdin.write(frame.tobytes())
                count += 1
    if proc.returncode:
        raise subprocess.CalledProcessError(proc.returncode, cmd)
    add_chapters(root, index, count)
    (root / "preview_index.json").write_text(json.dumps(index, indent=2) + "\n")
    print(f"{count} frames, {count / 30:.2f} seconds")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, nargs="?", default=Path("datasets/synthetic_motion_v3"))
    preview(parser.parse_args().root)
