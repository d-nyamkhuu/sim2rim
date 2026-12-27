"""Label overlay video: draws boxes, IDs, jersey numbers, skeletons, ball, court keypoints, and events."""
from __future__ import annotations

import json
import os
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from PIL import Image, ImageDraw

from ..assets.textures import font
from ..core.skeleton import COCO17_IDX, COCO17_SKELETON

TEAM_COL = {0: (60, 140, 255), 1: (255, 70, 70), -1: (240, 240, 60)}


def draw_frame(img, r, events_here=()):
    d, (W, H) = ImageDraw.Draw(img, "RGBA"), img.size
    f_small = font(max(10, H // 50))
    pts = np.array(r["court_kp_roboflow33"]["xy"]).reshape(-1, 2)
    for i, v in enumerate(r["court_kp_roboflow33"]["vis"]):
        if v:
            x, y, col = pts[i, 0], pts[i, 1], ((0, 255, 0, 230) if v == 2 else (0, 120, 0, 200))
            d.ellipse([x - 3, y - 3, x + 3, y + 3], outline=col, width=2)
            d.text((x + 4, y - 4), str(i), font=f_small, fill=col)
    for o in r["objects"]:
        if not o["in_view"]:
            continue
        col = TEAM_COL.get(o["team"], (240, 240, 60))
        x0, y0, x1, y1 = o["bbox"]
        d.rectangle([x0, y0, x1, y1], outline=col + (255,), width=2)
        if o.get("bbox_visible"):
            d.rectangle(o["bbox_visible"], outline=col + (110,), width=1)
        tag = (f" #{o['jersey_number']}" + ("*" if o["jersey_visible"] else "")) if o["category"] == "player" else " REF"
        d.text((x0, y0 - 12), f"id{o['track_id']}{tag}{(' ' + o['action']) if o['action'] else ''} occ{o['occlusion']:.1f}",
               font=f_small, fill=col + (255,))
        kp, vis = np.array(o["keypoints_2d"]).reshape(-1, 2)[COCO17_IDX], np.array(o["keypoints_vis"])[COCO17_IDX]
        for a, b in COCO17_SKELETON:
            if vis[a - 1] and vis[b - 1]:
                d.line([tuple(kp[a - 1]), tuple(kp[b - 1])], fill=col + (200,), width=2)
        for i in range(17):
            if vis[i]:
                x, y = kp[i]
                d.ellipse([x - 2, y - 2, x + 2, y + 2], fill=(255, 255, 255, 255) if vis[i] == 2 else (90, 90, 90, 255))
    b = r["ball"]
    if b["in_frame"]:
        x, y, rr = b["uv"][0], b["uv"][1], max(b["radius_px"], 3)
        col = (255, 160, 0, 255) if b["visibility"] else (255, 0, 255, 255)
        d.ellipse([x - rr, y - rr, x + rr, y + rr], outline=col, width=2)
        d.text((x + rr + 2, y - rr), f"ball vc{b['tracknet_vc']} {b['state']}", font=f_small, fill=col)
    for hp in r["hoops"]:
        d.rectangle(hp["bbox"], outline=(255, 255, 255, 180), width=1)
    g = r["game"]
    hdr = (f"f{r['frame']} t={r['time']:.2f}s cam={r['camera']['kind']} f={r['camera']['f_mm']:.0f}mm "
           f"poss={g['possession_team']} holder={g['ball_holder']} {g['ball_state']} score={g['score']}")
    def caption(text, color, bottom=False):
        _, top, _, base = d.textbbox((0, 0), text, font=f_small)
        height = base - top + 6
        y = H - height if bottom else 0
        d.rectangle([0, y, W, y + height], fill=(0, 0, 0, 160))
        d.text((4, y + 3 - top), text, font=f_small, fill=color)

    caption(hdr, (255, 255, 255, 255))
    if events_here:
        caption(" | ".join(events_here), (255, 220, 0, 255), bottom=True)
    return img


def overlay_video(clip_dir: str, out_name: str = "overlay.mp4") -> str:
    lab = os.path.join(clip_dir, "labels")
    with open(os.path.join(lab, "clip.json")) as f:
        clip = json.load(f)
    with open(os.path.join(lab, "master.jsonl")) as f:
        frames = [json.loads(line) for line in f]
    ev_by_frame: dict[int, list[str]] = {}
    for e in clip["events"]:
        if e["type"] != "floor_bounce" and e.get("observed", True):
            for k in range(e["frame"], min(e["frame"] + max(1, int(clip["fps"] * 0.8)), clip["n_frames"])):
                ev_by_frame.setdefault(k, []).append(e["type"])
    if not frames or [r["frame"] for r in frames] != list(range(clip["n_frames"])):
        raise ValueError("Overlay requires a complete sequence of frame labels")
    work = [(os.path.join(clip_dir, r["image"]), r, ev_by_frame.get(r["frame"], [])) for r in frames]
    for path, _, _ in work:
        if not os.path.isfile(path):
            raise FileNotFoundError(f"Overlay requires all RGB frames. Missing {path}")
    out = os.path.join(clip_dir, out_name)
    if os.path.realpath(out) == os.path.realpath(os.path.join(clip_dir, "video.mp4")):
        raise ValueError("Overlay destination cannot overwrite the source video")
    with tempfile.TemporaryDirectory(dir=os.path.dirname(os.path.abspath(out))) as folder:
        temporary = os.path.join(folder, os.path.basename(out))
        _encode_overlay(clip, work, temporary)
        os.replace(temporary, out)
    return out


def _encode_overlay(clip, work, out):
    W, H = int(clip["width"]), int(clip["height"])

    def _render_bytes(item):
        p, r, evs = item
        with Image.open(p) as im:
            img = im.convert("RGB")
        if img.size != (W, H):
            img = img.resize((W, H), Image.BILINEAR)
        return draw_frame(img, r, evs).tobytes()

    proc = subprocess.Popen(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "rgb24",
         "-s", f"{W}x{H}", "-r", str(clip["fps"]), "-i", "-", "-c:v", "libx264", "-preset", "veryfast",
         "-crf", "20", "-pix_fmt", "yuv420p", out], stdin=subprocess.PIPE)
    try:
        workers = min(8, os.cpu_count() or 1)
        if len(work) >= 4 and workers > 1:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                for start in range(0, len(work), workers * 2):
                    for raw in pool.map(_render_bytes, work[start:start + workers * 2]):
                        proc.stdin.write(raw)
        else:
            for item in work:
                proc.stdin.write(_render_bytes(item))
        proc.stdin.close()
        if proc.wait() != 0:
            raise subprocess.CalledProcessError(proc.returncode, proc.args)
    except BaseException:
        if proc.stdin and not proc.stdin.closed:
            proc.stdin.close()
        proc.kill()
        proc.wait()
        raise
