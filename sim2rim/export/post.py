"""Camera / broadcast-chain look applied to rendered RGB frames, exactly once per render."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, wait
import glob
import json
import math
import os
import tempfile

import cv2
import numpy as np
from PIL import Image, ImageDraw

from ..assets.textures import font
from ..broadcast import display_key, team_display_colors

_FRAME_WORKERS: ThreadPoolExecutor | None = None
_FRAME_WORKERS_CAP: int | None = None


def _frame_pool() -> ThreadPoolExecutor:
    """Lazy thread pool honouring `SIM2RIM_THREADS` so multi-worker runs avoid CPU oversubscription."""
    global _FRAME_WORKERS, _FRAME_WORKERS_CAP
    raw = os.environ.get("SIM2RIM_THREADS", "").strip()
    cap = max(1, int(raw)) if raw.isdigit() and int(raw) > 0 else min(12, os.cpu_count() or 1)
    if _FRAME_WORKERS is None or _FRAME_WORKERS_CAP != cap:
        _FRAME_WORKERS = ThreadPoolExecutor(max_workers=cap)
        _FRAME_WORKERS_CAP = cap
    return _FRAME_WORKERS


def look_params(seed: int, camera: str = "") -> dict:
    r = np.random.default_rng([int(seed), 4242])
    phone = "phone" in camera or "handheld" in camera
    broadcast = camera.startswith(("broadcast", "tactical", "director", "baseline_high", "corner"))
    p = dict(
        bloom=float(r.uniform(0.05, 0.18)), bloom_thresh=float(r.uniform(0.84, 0.94)),
        vignette=float(r.uniform(0.03, 0.18 if phone else 0.10)),
        sharpen=float(r.uniform(0.15, 0.45) if phone else r.uniform(0.18, 0.48)),
        contrast=float(r.uniform(0.03, 0.14)),
        noise=float(r.uniform(0.004, 0.012) if phone else r.uniform(0.002, 0.007)),
        chroma_noise=float(r.uniform(0.2, 0.5)), saturation=float(r.uniform(0.82, 1.0)),
        black_lift=float(r.uniform(0.0, 0.03)),
        softness=float(r.choice([1.0, 1.0, 0.95, 0.92, 0.88] if broadcast else [1.0, 0.95, 0.90, 0.85, 0.80])),
        bug_style=str(r.choice(["box", "strip", "strip"])),
        scorebug=bool(broadcast and r.random() < 0.6), bug_corner=int(r.integers(4)),
        bug_scores=[int(r.integers(0, 99)), int(r.integers(0, 99))],
        bug_period=int(r.integers(1, 5)), bug_clock=f"{int(r.integers(0, 12))}:{int(r.integers(0, 60)):02d}",
        halation=float(r.uniform(0.03, 0.10)),
        ca=float(r.uniform(0.0006, 0.0014) if phone else r.uniform(0.0003, 0.0008)),
        split_tone=float(r.uniform(0.008, 0.022)),
    )
    if p["softness"] < 0.99:
        p["softness"] = float(r.uniform(0.88, 0.99) if broadcast else r.uniform(0.80, 0.99))
    return p


def scorebug(size, p, cfg, *, return_fields: bool = False):
    """Fictional broadcast score bug (RGBA layer) + its rectangle `(x0, y0, x1, y1)` (+ OCR fields)."""
    w, h = size
    teams = {t.get("team", i): t for i, t in enumerate(cfg.get("teams", []))}
    names = [teams.get(t, {}).get("abbr", name) for t, name in enumerate(("HME", "AWY"))]
    period = p.get("period_text", f"Q{p['bug_period']}")
    bw, bh, m = int(w * 0.125), int(h * 0.14), int(w * 0.02)
    x0 = m if p["bug_corner"] in (0, 2) else w - m - bw
    y0 = m if p["bug_corner"] in (0, 1) else h - m - bh
    lay, ink = Image.new("RGBA", size, (0, 0, 0, 0)), Image.new("L", size)
    d, ids, entries = ImageDraw.Draw(lay), ImageDraw.Draw(ink), []
    home = next((i for i, team in teams.items() if team.get("home")), 0)
    prefixes = ["home" if i == home else "away" for i in (0, 1)]

    def panel(box, fill):
        box = [box[0], box[1], max(box[0], box[2]), max(box[1], box[3])]
        d.rectangle(box, fill=fill)
        ids.rectangle(box, fill=0)

    def text_field(name, xy, value, face, fill, prefix=None):
        d.text(xy, value, font=face, fill=fill)
        x, y = map(int, xy)
        left, top, right, bottom = face.getbbox(value)
        ox, oy = x + min(0, left), y + min(0, top)
        mask = Image.new("L", (max(1, right - min(0, left) + 2), max(1, bottom - min(0, top) + 2)))
        ImageDraw.Draw(mask).text((xy[0] - ox, xy[1] - oy), value, font=face, fill=255)
        mask = mask.point(lambda v: 255 if v else 0)
        entries.append((name, value if prefix is None else period))
        box = (ox, oy, ox + mask.width, oy + mask.height)
        ink.paste(len(entries), box, mask)
        if prefix is not None:
            mask.paste(0, (0, 0, max(0, min(mask.width, round(face.getlength(prefix)) + x - ox)), mask.height))
            entries.append(("game_clock", p["bug_clock"]))
            ink.paste(len(entries), box, mask)

    def result():
        if p.get("shot_clock") is not None:
            value, face, pad = str(p["shot_clock"]), font(max(1, int(min(bh, h * 0.055) * 0.62))), max(1, w // 250)
            width = math.ceil(max(face.getlength("00"), face.getlength(value))) + 2 * pad
            height = face.getbbox("00")[3] + 2 * pad
            left, _, right, _ = lay.getbbox()
            x = right if right + width <= w else max(0, left - width)
            panel([x, y0, x + width - 1, y0 + height - 1], fill=(35, 35, 38, 255))
            text_field("shot_clock", (x + pad, y0 + pad), value, face, (255, 220, 100, 255))
        rect = list(lay.getbbox())
        if not return_fields:
            return lay, [rect[0], rect[1], rect[2] - 1, rect[3] - 1]
        owner = np.asarray(ink.crop(rect))
        fields = [dict(name=name, text=value, bbox=[int(xs.min()) + rect[0], int(ys.min()) + rect[1],
                                                    int(xs.max()) + 1 + rect[0], int(ys.max()) + 1 + rect[1]])
                  for key, (name, value) in enumerate(entries, 1)
                  for ys, xs in (np.nonzero(owner == key),) if len(xs)]
        return lay, rect, fields

    cols = team_display_colors(cfg)
    if p.get("bug_style") == "strip":
        bw, bh = int(w * 0.30), int(h * 0.055)
        x0, y0, seg, f1 = [int(w * 0.35), int(w * 0.62), m][p["bug_corner"] % 3], h - bh - int(h * 0.05), bw // 5, font(int(bh * 0.62))
        for t in (0, 1):
            xa = x0 + t * 2 * seg
            panel([xa, y0, xa + 2 * seg - 2, y0 + bh], fill=cols[t] + (240,))
            text_field(prefixes[t] + "_abbr", (xa + 5, y0 + bh * 0.12), names[t], f1, (255, 255, 255, 255))
            panel([xa + seg + 2, y0 + 2, xa + 2 * seg - 4, y0 + bh - 2], fill=(245, 245, 245, 245))
            text_field(prefixes[t] + "_score", (xa + seg + 6, y0 + bh * 0.12), str(p["bug_scores"][t]), f1, (15, 15, 15, 255))
        f_clk, clk_str = font(int(bh * 0.42)), f"{period} {p['bug_clock']}"
        clk_end = min(w - 2, max(x0 + bw, int(math.ceil(x0 + 4 * seg + 6 + f_clk.getlength(clk_str) + 6))))
        panel([x0 + 4 * seg, y0, clk_end, y0 + bh], fill=(20, 20, 24, 240))
        text_field("period", (x0 + 4 * seg + 6, y0 + bh * 0.22), clk_str, f_clk, (255, 255, 255, 255), prefix=period + " ")
        return result()

    rh = int(bh * 0.4)
    for t in (0, 1):
        y = y0 + t * rh
        panel([x0, y, x0 + bw, y + rh - 2], fill=cols[t] + (235,))
        text_field(prefixes[t] + "_abbr", (x0 + 6, y + rh * 0.12), names[t], font(int(rh * 0.42)), (255, 255, 255, 255))
        text_field(prefixes[t] + "_score", (x0 + bw * 0.62, y + rh * 0.05), str(p["bug_scores"][t]), font(int(rh * 0.7)), (255, 255, 255, 255))
    panel([x0, y0 + 2 * rh, x0 + bw, y0 + bh], fill=(235, 235, 235, 235))
    text_field("period", (x0 + 6, y0 + 2 * rh + 1), f"{period}  {p['bug_clock']}",
               font(int((bh - 2 * rh) * 0.7)), (20, 20, 20, 255), prefix=period + "  ")
    return result()


def _vignette(size, strength: float) -> np.ndarray:
    w, h = size
    x = (np.arange(w, dtype=np.float32) - w / 2) / (w / 2)
    y = (np.arange(h, dtype=np.float32) - h / 2) / (w / 2)
    return (1 - strength * (x ** 2 + y[:, None] ** 2))[..., None]


def apply_look(img: Image.Image, p: dict, rng: np.random.Generator, bug=None, *, vignette=None, bug_rect=None) -> Image.Image:
    F = np.float32
    a = np.asarray(img if img.mode == "RGB" else img.convert("RGB"), F) * F(1.0 / 255.0)
    h, w = a.shape[:2]
    if (hi := np.clip(a - F(p["bloom_thresh"]), 0.0, 1.0)).max() > 0:
        hb = (cv2.resize(cv2.GaussianBlur(cv2.resize(hi, (max(2, w // 4), max(2, h // 4)), interpolation=cv2.INTER_LINEAR),
                                          (0, 0), w / 360.0), (w, h), interpolation=cv2.INTER_LINEAR)
              if w >= 256 and h >= 256 else cv2.GaussianBlur(hi, (0, 0), w / 90.0))
        a += hb * F(p["bloom"] * 2.5)
        if (hal := float(p.get("halation", 0.0))) > 0 and w >= 256 and h >= 256:
            hh = cv2.resize(cv2.GaussianBlur(cv2.resize(hi, (max(2, w // 8), max(2, h // 8)), interpolation=cv2.INTER_LINEAR),
                                             (0, 0), w / 160.0), (w, h), interpolation=cv2.INTER_LINEAR)
            a += hh * (np.array([1.08, 0.98, 0.88], F) * F(hal * 1.4))
    if (ca := float(p.get("ca", 0.0))) > 1e-5 and w >= 128 and h >= 128:
        cx, cy = w * 0.5, h * 0.5
        for ch, sc in ((0, 1.0 + ca), (2, 1.0 - ca)):
            M = np.array([[sc, 0.0, cx * (1.0 - sc)], [0.0, sc, cy * (1.0 - sc)]], dtype=np.float32)
            a[..., ch] = cv2.warpAffine(a[..., ch], M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    a *= _vignette(img.size, p["vignette"]) if vignette is None else vignette
    lum = a @ np.array([0.299, 0.587, 0.114], F)
    a = lum[..., None] + (a - lum[..., None]) * F(p["saturation"])
    if st := float(p.get("split_tone", 0.0)):
        a += (lum - F(0.45))[..., None] * (np.array([1.0, 0.12, -1.0], F) * F(st))
    if c := p.get("contrast", 0.0):
        np.clip(a, 0.0, 1.0, out=a)
        a += F(c * 1.6) * (a - F(0.42)) * (F(1.0) - (F(2.0) * a - F(1.0)) ** 2)
    if bl := p["black_lift"]:
        a = a * F(1.0 - bl) + F(bl)
    np.clip(a, 0.0, 1.0, out=a)
    diff = a - cv2.GaussianBlur(a, (0, 0), 1.3)
    a += np.where(np.abs(diff) > F(2.0 / 255.0), diff * F(p["sharpen"]), F(0.0))
    n_l, n_c, cn = rng.standard_normal((h, w, 1), dtype=F), rng.standard_normal((h, w, 3), dtype=F), F(p["chroma_noise"])
    a += (F(p["noise"]) * (F(0.6) + F(0.8) * np.sqrt(np.clip(F(1.0) - lum, 0.0, 1.0)))[..., None]) * (n_l * (F(1.0) - cn) + n_c * cn)
    out = Image.fromarray((np.clip(a, 0.0, 1.0) * F(255.0) + F(0.5)).astype(np.uint8))
    if bug is not None and (box := tuple(bug_rect) if bug_rect is not None else bug.getbbox()) is not None:
        crop = bug.crop(box) if bug.size == out.size else bug
        out.paste(crop, (int(box[0]), int(box[1])), crop)
    if (sf := p.get("softness", 1.0)) < 0.99:
        out = out.resize((max(2, int(w * sf)), max(2, int(h * sf))), Image.LANCZOS).resize((w, h), Image.LANCZOS)
    return out


def postprocess_frames(clip_dir: str, force: bool = False) -> bool:
    fdir = os.path.join(clip_dir, "frames")
    marker, files = os.path.join(fdir, ".post.json"), sorted(glob.glob(os.path.join(fdir, "rgb_*.jpg")))
    if not files or (os.path.exists(marker) and not force):
        return False
    with open(os.path.join(clip_dir, "scene.json")) as src:
        cfg = json.load(src)
    camera_look = cfg.get("render", {}).get("camera_look", True)
    distortion = cfg.get("clip_config", {}).get("lens_distortion", False)
    if distortion:
        from ..camera import warp_radial
        with np.load(os.path.join(clip_dir, "gt.npz")) as gt:
            cameras, lenses = gt["cam_K"], gt["dist_coeffs"]
    if not camera_look and not distortion:
        return False
    p = look_params(cfg.get("seed", 0), str(cfg.get("camera", "")))
    q = min(int(cfg.get("render", {}).get("jpeg_quality", 90)), 82 if p.get("softness", 1.0) < 0.8 else 100)
    with Image.open(files[0]) as first:
        size = first.size
    if distortion and "width" in cfg and "height" in cfg:
        size = (int(cfg["width"]), int(cfg["height"]))  # raw frames may be overscanned; the warp crops them to W x H
    vignette, bug, show_shot = _vignette(size, p["vignette"]), None, cfg.get("render", {}).get("scorebug_shot_clock", False)
    if camera_look and p.get("scorebug") and cfg.get("render", {}).get("scorebug", True) and cfg.get("start") != "pregame_warmup":
        if not cfg.get("display") and cfg.get("score"):
            from ..broadcast import display_timeline
            from ..core.court import get_court
            with np.load(os.path.join(clip_dir, "gt.npz")) as gt:
                cfg["display"] = display_timeline(get_court(cfg["court"]), cfg["start"],
                                                  [dict(score=s, dead=d) for s, d in zip(cfg["score"], gt["dead"])],
                                                  cfg.get("events", []), cfg["fps"])
        if cfg.get("display"):
            s0 = cfg["display"][0]
            p.update(bug_scores=s0["scores"], bug_clock=s0["clock"], bug_period=int(s0["period"][1:]),
                     period_text=s0["period"], shot_clock=s0.get("shot_text", s0.get("shot")) if show_shot else None)
        bug, rect, static_fields = scorebug(size, p, cfg, return_fields=True)
        p.update(scorebug_rect=rect, scorebug_fields={}, scorebug_rects={})
    else:
        p["scorebug"] = False
    bug_cache, static_crop = {}, (bug.crop(tuple(rect)) if bug is not None else None)
    if bug is not None and cfg.get("display"):
        for state in cfg["display"]:
            key = display_key(state, show_shot=show_shot)
            if key not in bug_cache:
                lay, frect, flds = scorebug(size, dict(p, bug_scores=key[0], period_text=key[1], bug_clock=key[2], shot_clock=key[3]), cfg, return_fields=True)
                bug_cache[key] = (lay.crop(tuple(frect)), frect, flds)

    with tempfile.TemporaryDirectory(dir=fdir) as tmp:
        def process(f):
            name = os.path.basename(f)
            idx = int(name[4:-4])
            overlay, frame_rect, fields = (bug_cache[display_key(cfg["display"][idx - 1], show_shot=show_shot)]
                                           if bug is not None and cfg.get("display")
                                           else (static_crop, p.get("scorebug_rect"), static_fields if bug is not None else []))
            rng = np.random.default_rng([int(cfg.get("seed", 0)), 77, idx])
            with Image.open(f) as img:
                if distortion:
                    img = Image.fromarray(warp_radial(np.asarray(img.convert("RGB")), cameras[idx - 1], lenses[idx - 1]))
                res = apply_look(img, p, rng, overlay, vignette=vignette if img.size == size else None, bug_rect=frame_rect) if camera_look else img
            res.save(os.path.join(tmp, name), quality=q, subsampling=1)
            return idx - 1, frame_rect, fields

        pool = _frame_pool()
        futures = [pool.submit(process, f) for f in files]
        wait(futures)
        for fut in futures:
            fi, frame_rect, fields = fut.result()
            if bug is not None:
                p["scorebug_fields"][str(fi)] = fields
                if frame_rect != rect:
                    p["scorebug_rects"][str(fi)] = frame_rect
        for f in files:
            os.replace(os.path.join(tmp, os.path.basename(f)), f)
    with open(marker, "w") as out:
        json.dump(p, out)
    return True
