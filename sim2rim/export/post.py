"""Camera / broadcast-chain look applied to rendered RGB frames, exactly once per render."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, wait
import glob
import json
import logging
import math
import os
import tempfile

import cv2
import numpy as np
from PIL import Image, ImageDraw

from ..core.paths import read_scene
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
    p["bug_logo"] = bool(r.random() < 0.78)
    p["bug_orange_ball_team"] = int(r.choice([0, 1])) if r.random() < 0.12 else -1
    return p


_BADGE_CACHE: dict[tuple, Image.Image] = {}


def _scorebug_badge(team_info: dict, col: tuple[int, int, int], size: int,
                    orange_ball: bool) -> Image.Image:
    """Return a crisp `size x size` RGBA circular team logo or orange basketball icon (no unlabelled text)."""
    logo_path = team_info.get("logo") if isinstance(team_info, dict) else None
    file_sig = None
    if not orange_ball and logo_path and isinstance(logo_path, str):
        try:
            st = os.stat(logo_path)
            if os.path.isfile(logo_path):
                file_sig = (logo_path, st.st_mtime_ns, st.st_size)
        except OSError:
            file_sig = None
    key = (file_sig, tuple(col), int(size), bool(orange_ball))
    if (cached := _BADGE_CACHE.get(key)) is not None:
        return cached
    if len(_BADGE_CACHE) > 256:
        _BADGE_CACHE.clear()
    from ..assets import logos as lg
    should_cache = True
    if orange_ball:
        # Realistic NBA broadcast orange basketball/sunburst badge (teaches ball detectors to ignore scorebug icons).
        motif = "sunburst_ball" if (sum(col) % 2 == 0) else "ball_orange"
        ball_col = (0.93, 0.42, 0.08) if (col[0] % 2 == 0) else (0.88, 0.36, 0.07)
        flare_col = (0.98, 0.74, 0.14) if motif == "sunburst_ball" else (0.96, 0.96, 0.96)
        badge = lg.draw_emblem("circle", motif, size, ball_col, flare_col, outline2=(0.12, 0.10, 0.10))
    elif file_sig is not None:
        try:
            with Image.open(logo_path) as src:
                im = src.convert("RGBA")
                bbox = im.getbbox()
                if bbox is not None:
                    im = im.crop(bbox)
                badge = Image.new("RGBA", (size, size), (0, 0, 0, 0))
                scale = min(max(1, size - 2) / max(1, im.width), max(1, size - 2) / max(1, im.height))
                nw, nh = max(1, int(round(im.width * scale))), max(1, int(round(im.height * scale)))
                resized = im.resize((nw, nh), Image.LANCZOS)
                badge.alpha_composite(resized, ((size - nw) // 2, (size - nh) // 2))
        except Exception as exc:  # noqa: BLE001 - any unreadable logo falls back to a drawn badge
            logging.warning("Failed to load scorebug logo %s: %s", logo_path, exc)
            file_sig = None
            should_cache = False
    if not orange_ball and file_sig is None:
        fill = tuple(c / 255.0 for c in col)
        motif = "star" if (sum(col) % 2 == 0) else "hex"
        badge = lg.draw_emblem("circle", motif, size, fill, (0.96, 0.96, 0.96))
    if should_cache:
        _BADGE_CACHE[key] = badge
    return badge


def scorebug(size, p, cfg, *, return_fields: bool = False):
    """Fictional broadcast score bug (RGBA layer) + its rectangle `(x0, y0, x1, y1)` (+ OCR fields)."""
    w, h = size
    teams = {int(t.get("team", i)): t for i, t in enumerate(cfg.get("teams", []))}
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
    show_logo = bool(p.get("bug_logo", False))
    orange_team = int(p.get("bug_orange_ball_team", -1))
    if p.get("bug_style") == "strip":
        bw, bh = int(w * 0.30), int(h * 0.055)
        x0, y0, seg, f1 = [int(w * 0.35), int(w * 0.62), m][p["bug_corner"] % 3], h - bh - int(h * 0.05), bw // 5, font(max(1, int(bh * 0.62)))
        f_clk, clk_str = font(max(1, int(bh * 0.42))), f"{period} {p['bug_clock']}"
        if show_logo and bh >= 12:
            ico = min(max(6, int(bh * 0.76)), max(6, bh - 2))
            ico_pad = max(1, int(bh * 0.12))
            ico_slot = ico + 2 * ico_pad
            max_strip_w = max(1, w - 2 * m)
            f_scale = 1.0
            for _ in range(6):
                f1_s = font(max(1, int(bh * 0.62 * f_scale)))
                f_clk_s = font(max(1, int(bh * 0.42 * f_scale)))
                abbr_w = int(math.ceil(max(f1_s.getlength(names[0]), f1_s.getlength(names[1]))))
                score_w = int(math.ceil(max(f1_s.getlength("99"), f1_s.getlength(str(p["bug_scores"][0])), f1_s.getlength(str(p["bug_scores"][1])))))
                seg_l = max(seg, ico_slot + abbr_w + 8)
                seg_s = max(seg, score_w + 14)
                team_w = seg_l + seg_s
                # Reserve a fixed clock width so right-clamped strips never jitter as digits change.
                clk_w = max(seg, int(math.ceil(max(f_clk_s.getlength("OT 12:00"), f_clk_s.getlength(clk_str)) + 12)))
                if 2 * team_w + clk_w <= max_strip_w or f_scale <= 0.56:
                    break
                f_scale *= 0.88
            x0 = max(m, min(w - m - (2 * team_w + clk_w), x0))
            for t in (0, 1):
                xa = int(x0 + t * team_w)
                panel([xa, y0, xa + team_w - 2, y0 + bh], fill=cols[t] + (240,))
                badge = _scorebug_badge(teams.get(t, {}), cols[t], ico, t == orange_team)
                lay.alpha_composite(badge, (int(xa + ico_pad), int(y0 + max(0, (bh - ico) // 2))))
                text_field(prefixes[t] + "_abbr", (xa + ico_slot + 2, y0 + bh * 0.12), names[t], f1_s, (255, 255, 255, 255))
                panel([xa + seg_l + 2, y0 + 2, xa + team_w - 4, y0 + bh - 2], fill=(245, 245, 245, 245))
                text_field(prefixes[t] + "_score", (xa + seg_l + 6, y0 + bh * 0.12), str(p["bug_scores"][t]), f1_s, (15, 15, 15, 255))
            clk_x = int(x0 + 2 * team_w)
            clk_end = min(w - 2, clk_x + clk_w)
            panel([clk_x, y0, clk_end, y0 + bh], fill=(20, 20, 24, 240))
            text_field("period", (clk_x + 6, y0 + bh * 0.22), clk_str, f_clk_s, (255, 255, 255, 255), prefix=period + " ")
            return result()
        for t in (0, 1):
            xa = x0 + t * 2 * seg
            panel([xa, y0, xa + 2 * seg - 2, y0 + bh], fill=cols[t] + (240,))
            text_field(prefixes[t] + "_abbr", (xa + 5, y0 + bh * 0.12), names[t], f1, (255, 255, 255, 255))
            panel([xa + seg + 2, y0 + 2, xa + 2 * seg - 4, y0 + bh - 2], fill=(245, 245, 245, 245))
            text_field(prefixes[t] + "_score", (xa + seg + 6, y0 + bh * 0.12), str(p["bug_scores"][t]), f1, (15, 15, 15, 255))
        clk_end = min(w - 2, max(x0 + bw, int(math.ceil(x0 + 4 * seg + 6 + f_clk.getlength(clk_str) + 6))))
        panel([x0 + 4 * seg, y0, clk_end, y0 + bh], fill=(20, 20, 24, 240))
        text_field("period", (x0 + 4 * seg + 6, y0 + bh * 0.22), clk_str, f_clk, (255, 255, 255, 255), prefix=period + " ")
        return result()

    rh = int(bh * 0.4)
    if show_logo and rh >= 12:
        row_h = max(1, rh - 2)
        ico = min(max(6, int(row_h * 0.76)), max(6, row_h - 2))
        ico_pad = max(1, int(row_h * 0.12))
        ico_slot = ico + 2 * ico_pad
        bw_eff = min(max(1, w - 2 * m), bw + ico_slot)
        x0 = int(m if p["bug_corner"] in (0, 2) else max(m, w - m - bw_eff))
        for t in (0, 1):
            y = int(y0 + t * rh)
            panel([x0, y, x0 + bw_eff, y + rh - 2], fill=cols[t] + (235,))
            badge = _scorebug_badge(teams.get(t, {}), cols[t], ico, t == orange_team)
            lay.alpha_composite(badge, (int(x0 + ico_pad), int(y + max(0, (row_h - ico) // 2))))
            text_field(prefixes[t] + "_abbr", (x0 + ico_slot + 4, y + rh * 0.12), names[t], font(max(1, int(rh * 0.42))), (255, 255, 255, 255))
            text_field(prefixes[t] + "_score", (x0 + ico_slot + bw * 0.62, y + rh * 0.05), str(p["bug_scores"][t]), font(max(1, int(rh * 0.7))), (255, 255, 255, 255))
        panel([x0, y0 + 2 * rh, x0 + bw_eff, y0 + bh], fill=(235, 235, 235, 235))
        text_field("period", (x0 + 6, y0 + 2 * rh + 1), f"{period}  {p['bug_clock']}",
                   font(max(1, int((bh - 2 * rh) * 0.7))), (20, 20, 20, 255), prefix=period + "  ")
        return result()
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


def _paste_rgba(dst: np.ndarray, rgba: np.ndarray, x0: int, y0: int) -> None:
    """Alpha-blend an RGBA uint8 overlay onto an RGB uint8 array in-place (clipped to bounds)."""
    h, w = dst.shape[:2]
    oh, ow = rgba.shape[:2]
    sx0, sy0 = max(0, -x0), max(0, -y0)
    dx0, dy0 = max(0, x0), max(0, y0)
    cw, ch = min(ow - sx0, w - dx0), min(oh - sy0, h - dy0)
    if cw <= 0 or ch <= 0:
        return
    patch = rgba[sy0:sy0 + ch, sx0:sx0 + cw]
    alpha = patch[..., 3:4].astype(np.uint16)
    roi = dst[dy0:dy0 + ch, dx0:dx0 + cw].astype(np.uint16)
    dst[dy0:dy0 + ch, dx0:dx0 + cw] = ((patch[..., :3].astype(np.uint16) * alpha + roi * (255 - alpha) + 127) // 255).astype(np.uint8)


class _LookEngine:
    """Precomputed OpenCV C++ SIMD look pipeline (~5x faster than per-frame float32 NumPy)."""

    _LUMA = np.array([0.299, 0.587, 0.114], np.float32)
    _W_LUT_U8 = np.rint(((0.6 + 0.8 * np.sqrt(1.0 - np.linspace(0.0, 1.0, 256))) / 1.4) * 255.0).astype(np.uint8)

    def __init__(self, size: tuple[int, int], p: dict, *, vignette: np.ndarray | None = None):
        F = np.float32
        w, h = int(size[0]), int(size[1])
        self.w, self.h, self.p = w, h, p
        vig = (_vignette((w, h), p["vignette"]) if vignette is None else vignette).astype(F)
        self.vig3 = np.repeat(vig, 3, axis=2) if vig.ndim == 3 and vig.shape[2] == 1 else vig

        s = F(p["saturation"])
        st = F(p.get("split_tone", 0.0))
        st_vec = np.array([1.0, 0.12, -1.0], F) * st
        m_col = np.diag([s, s, s]).astype(F) + np.outer(F(1.0) - s + st_vec, self._LUMA).astype(F)
        b_col = (-F(0.45) * st_vec * F(255.0)).astype(F)
        self.m_color = np.hstack([m_col, b_col[:, None]]).astype(F)

        lut_x = np.linspace(0.0, 1.0, 256, dtype=F)
        c = F(p.get("contrast", 0.0))
        lut_y = lut_x + (F(c * 1.6) * (lut_x - F(0.42)) * (F(1.0) - (F(2.0) * lut_x - F(1.0)) ** 2) if c else 0)
        if bl := F(p["black_lift"]):
            lut_y = lut_y * F(1.0 - bl) + bl
        self.tone_lut = np.clip(lut_y * F(255.0) + F(0.5), 0.0, 255.0).astype(np.uint8)

        self.thresh_u8 = round(float(p["bloom_thresh"]) * 255.0)
        self.bloom_w = float(p["bloom"]) * 2.5
        self.hal = float(p.get("halation", 0.0))
        self.hal_rgb = (np.array([1.08, 0.98, 0.88], F) * F(self.hal * 1.4)) if self.hal > 0 else None

        self.ca = float(p.get("ca", 0.0))
        if self.ca > 1e-5 and w >= 128 and h >= 128:
            cx, cy = w * 0.5, h * 0.5
            self.m_ca0 = np.array([[1.0 + self.ca, 0.0, cx * (-self.ca)], [0.0, 1.0 + self.ca, cy * (-self.ca)]], dtype=F)
            self.m_ca2 = np.array([[1.0 - self.ca, 0.0, cx * self.ca], [0.0, 1.0 - self.ca, cy * self.ca]], dtype=F)
        else:
            self.m_ca0 = self.m_ca2 = None

        self.sharpen = float(p.get("sharpen", 0.0))
        self.noise = float(p.get("noise", 0.0))
        self.chroma_noise = F(p.get("chroma_noise", 0.0))
        self.softness = float(p.get("softness", 1.0))

    def _grain_field(self, rng: np.random.Generator) -> np.ndarray:
        """Fast deterministic Gaussian grain from `rng` (~1.5ms vs 33ms for full-res Box-Muller)."""
        F = np.float32
        h, w, cn = self.h, self.w, self.chroma_noise
        th, tw = min(h, 256), min(w, 256)
        tile = np.rint(
            (rng.standard_normal((th, tw, 1), dtype=F) * (F(1.0) - cn)
             + rng.standard_normal((th, tw, 3), dtype=F) * cn) * F(self.noise * 255.0 * 1.4)
        ).astype(np.int16)
        if th == h and tw == w:
            return tile
        # Tile with deterministic per-block flips so no repeating seam appears across 720p/1080p frames.
        out = np.empty((h, w, 3), dtype=np.int16)
        for y0 in range(0, h, th):
            y1 = min(h, y0 + th)
            for x0 in range(0, w, tw):
                x1 = min(w, x0 + tw)
                t = tile
                if int(rng.integers(2)):
                    t = t[::-1]
                if int(rng.integers(2)):
                    t = t[:, ::-1]
                out[y0:y1, x0:x1] = t[:y1 - y0, :x1 - x0]
        return out

    def apply_rgb(self, arr_u8: np.ndarray, rng: np.random.Generator, *,
                  bug_rgba: np.ndarray | None = None, bug_xy: tuple[int, int] | None = None) -> np.ndarray:
        F = np.float32
        h, w = self.h, self.w
        bloom_full = None
        if self.bloom_w > 0 or self.hal > 0:
            hi_u8 = cv2.subtract(arr_u8, (self.thresh_u8, self.thresh_u8, self.thresh_u8, 0))
            if hi_u8.max() > 0:
                if w >= 256 and h >= 256:
                    hi4 = cv2.resize(hi_u8, (max(2, w // 4), max(2, h // 4)), interpolation=cv2.INTER_LINEAR).astype(F)
                    hb4 = cv2.GaussianBlur(hi4, (0, 0), w / 360.0) * F(self.bloom_w)
                    if self.hal_rgb is not None:
                        hi8 = cv2.resize(hi_u8, (max(2, w // 8), max(2, h // 8)), interpolation=cv2.INTER_LINEAR).astype(F)
                        hh8 = cv2.GaussianBlur(hi8, (0, 0), w / 160.0) * self.hal_rgb
                        hb4 += cv2.resize(hh8, (hb4.shape[1], hb4.shape[0]), interpolation=cv2.INTER_LINEAR)
                    bloom_full = cv2.resize(hb4, (w, h), interpolation=cv2.INTER_LINEAR)
                else:
                    bloom_full = cv2.GaussianBlur(hi_u8.astype(F), (0, 0), max(0.5, w / 90.0)) * F(self.bloom_w)

        if self.m_ca0 is not None:
            work = arr_u8.copy()
            work[..., 0] = cv2.warpAffine(arr_u8[..., 0], self.m_ca0, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            work[..., 2] = cv2.warpAffine(arr_u8[..., 2], self.m_ca2, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        else:
            work = arr_u8

        a = work.astype(F)
        if bloom_full is not None:
            cv2.add(a, bloom_full, dst=a)
        cv2.multiply(a, self.vig3, dst=a)
        lum_u8 = cv2.convertScaleAbs(cv2.transform(a, self._LUMA.reshape(1, 3))) if self.noise > 0 else None
        a = cv2.transform(a, self.m_color)
        out = cv2.convertScaleAbs(cv2.max(a, 0.0))
        out = cv2.LUT(out, self.tone_lut)

        if self.sharpen > 0:
            blur = cv2.GaussianBlur(out, (0, 0), 1.3)
            pos = cv2.subtract(out, blur)
            neg = cv2.subtract(blur, out)
            _, pos = cv2.threshold(pos, 2, 0, cv2.THRESH_TOZERO)
            _, neg = cv2.threshold(neg, 2, 0, cv2.THRESH_TOZERO)
            cv2.scaleAdd(pos, self.sharpen, out, dst=out)
            out = cv2.subtract(out, cv2.convertScaleAbs(neg, alpha=self.sharpen))

        if self.noise > 0 and lum_u8 is not None:
            grain = self._grain_field(rng)
            w_map = cv2.LUT(lum_u8, self._W_LUT_U8)
            w_map3 = cv2.merge((w_map, w_map, w_map)).astype(np.int16)
            g = cv2.multiply(grain, w_map3, scale=1.0 / 255.0)
            out = cv2.convertScaleAbs(cv2.max(cv2.add(out.astype(np.int16), g), 0))

        if bug_rgba is not None and bug_xy is not None:
            _paste_rgba(out, bug_rgba, bug_xy[0], bug_xy[1])

        if self.softness < 0.99:
            sf = self.softness
            out = cv2.resize(
                cv2.resize(out, (max(2, int(w * sf)), max(2, int(h * sf))), interpolation=cv2.INTER_AREA),
                (w, h), interpolation=cv2.INTER_CUBIC,
            )
        return out


def apply_look(img: Image.Image, p: dict, rng: np.random.Generator, bug=None, *, vignette=None, bug_rect=None) -> Image.Image:
    rgb = np.asarray(img if img.mode == "RGB" else img.convert("RGB"), dtype=np.uint8)
    h, w = rgb.shape[:2]
    bug_rgba, bug_xy = None, None
    if bug is not None and (box := tuple(bug_rect) if bug_rect is not None else bug.getbbox()) is not None:
        crop = bug.crop(box) if bug.size == (w, h) else bug
        bug_rgba = np.asarray(crop if crop.mode == "RGBA" else crop.convert("RGBA"), dtype=np.uint8)
        bug_xy = (int(box[0]), int(box[1]))
    eng = _LookEngine((w, h), p, vignette=vignette)
    return Image.fromarray(eng.apply_rgb(rgb, rng, bug_rgba=bug_rgba, bug_xy=bug_xy))


def postprocess_frames(clip_dir: str, force: bool = False) -> bool:
    fdir = os.path.join(clip_dir, "frames")
    marker, files = os.path.join(fdir, ".post.json"), sorted(glob.glob(os.path.join(fdir, "rgb_*.jpg")))
    if not files or (os.path.exists(marker) and not force):
        return False
    cfg = read_scene(clip_dir)
    camera_look = cfg.get("render", {}).get("camera_look", True)
    distortion = cfg.get("clip_config", {}).get("lens_distortion", False)
    if distortion:
        from ..camera import warp_radial
        from ..world import read_world_view
        if (gt := read_world_view(clip_dir, cfg)) is not None:
            cameras, lenses = gt["cam_K"], gt["dist_coeffs"]
        else:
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
    bug_cache: dict = {}
    static_rgba = np.asarray(bug.crop(tuple(rect)).convert("RGBA"), dtype=np.uint8) if bug is not None else None
    if bug is not None and cfg.get("display"):
        for state in cfg["display"]:
            key = display_key(state, show_shot=show_shot)
            if key not in bug_cache:
                lay, frect, flds = scorebug(size, dict(p, bug_scores=key[0], period_text=key[1], bug_clock=key[2], shot_clock=key[3]), cfg, return_fields=True)
                bug_cache[key] = (np.asarray(lay.crop(tuple(frect)).convert("RGBA"), dtype=np.uint8), frect, flds)

    engine = _LookEngine(size, p, vignette=vignette) if camera_look else None

    with tempfile.TemporaryDirectory(dir=fdir) as tmp:
        def process(f):
            name = os.path.basename(f)
            idx = int(name[4:-4])
            overlay_rgba, frame_rect, fields = (bug_cache[display_key(cfg["display"][idx - 1], show_shot=show_shot)]
                                                if bug is not None and cfg.get("display")
                                                else (static_rgba, p.get("scorebug_rect"), static_fields if bug is not None else []))
            rng = np.random.default_rng([int(cfg.get("seed", 0)), 77, idx])
            with Image.open(f) as img:
                rgb = np.asarray(img if img.mode == "RGB" else img.convert("RGB"), dtype=np.uint8)
            if distortion:
                rgb = warp_radial(rgb, cameras[idx - 1], lenses[idx - 1])
            if engine is not None:
                bug_xy = (int(frame_rect[0]), int(frame_rect[1])) if overlay_rgba is not None and frame_rect is not None else None
                if (rgb.shape[1], rgb.shape[0]) == (engine.w, engine.h):
                    rgb = engine.apply_rgb(rgb, rng, bug_rgba=overlay_rgba, bug_xy=bug_xy)
                else:
                    rgb = _LookEngine((rgb.shape[1], rgb.shape[0]), p).apply_rgb(rgb, rng, bug_rgba=overlay_rgba, bug_xy=bug_xy)
            Image.fromarray(rgb).save(os.path.join(tmp, name), quality=q, subsampling=1)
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
