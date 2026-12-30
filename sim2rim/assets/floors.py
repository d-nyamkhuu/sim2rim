"""Procedural court floor surfaces (wood, synthetic, asphalt, concrete, acrylic, sport_tile).

Thread-safe: `base_surface` returns `FloorBase(albedo, crisp_mask)` explicitly.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import os

import cv2
import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFilter

from .court_canvas import CourtCanvas
from .gfx import luminance, smooth_noise

F32 = np.float32
WOOD_SPECIES = {
    "maple": ((0.85, 0.70, 0.50), 3.4), "blonde": ((0.89, 0.78, 0.60), 1.8), "honey": ((0.78, 0.52, 0.27), 1.8),
    "amber": ((0.72, 0.43, 0.20), 1.4), "light_ash": ((0.86, 0.75, 0.58), 1.4), "red_oak": ((0.70, 0.43, 0.27), 0.6),
    "walnut": ((0.45, 0.29, 0.18), 0.7), "grey_wash": ((0.61, 0.58, 0.53), 1.8), "silver_maple": ((0.70, 0.69, 0.67), 1.3),
    "espresso": ((0.27, 0.17, 0.11), 0.5),
}
SYNTHETIC_COLORS = [
    (0.50, 0.52, 0.54), (0.62, 0.63, 0.63), (0.36, 0.38, 0.41), (0.16, 0.36, 0.60),
    (0.22, 0.47, 0.68), (0.14, 0.42, 0.30), (0.28, 0.52, 0.36), (0.12, 0.42, 0.45),
    (0.70, 0.62, 0.48), (0.62, 0.30, 0.22), (0.76, 0.66, 0.42),
]
ACRYLIC_PAIRS = [
    ((0.13, 0.30, 0.58), (0.16, 0.40, 0.24)), ((0.17, 0.42, 0.25), (0.10, 0.27, 0.17)),
    ((0.15, 0.33, 0.62), (0.32, 0.50, 0.70)), ((0.58, 0.27, 0.20), (0.17, 0.40, 0.25)),
    ((0.36, 0.38, 0.42), (0.14, 0.30, 0.56)), ((0.34, 0.22, 0.48), (0.18, 0.42, 0.28)),
    ((0.13, 0.30, 0.58), (0.38, 0.39, 0.41)), ((0.17, 0.42, 0.25), (0.58, 0.27, 0.20)),
    ((0.12, 0.38, 0.46), (0.10, 0.20, 0.36)),
]
TILE_PAIRS = [
    ((0.10, 0.28, 0.62), (0.42, 0.44, 0.47)), ((0.62, 0.12, 0.12), (0.10, 0.22, 0.52)),
    ((0.12, 0.42, 0.24), (0.10, 0.25, 0.55)), ((0.80, 0.36, 0.08), (0.10, 0.22, 0.52)),
    ((0.10, 0.10, 0.11), (0.60, 0.10, 0.10)), ((0.12, 0.30, 0.62), (0.78, 0.62, 0.10)),
    ((0.40, 0.42, 0.45), (0.12, 0.12, 0.13)), ((0.20, 0.45, 0.70), (0.12, 0.20, 0.42)),
]


@dataclass
class FloorBase:
    """Explicit result of `base_surface`, passed directly into `finish_floor`."""
    albedo: np.ndarray
    crisp_mask: Image.Image | None = None

    @property
    def image(self) -> Image.Image:
        return Image.fromarray((self.albedo * 255).astype(np.uint8))


_f = lambda c: tuple(float(v) for v in c)
_up = lambda a, w, h: cv2.resize(a.astype(F32), (w, h), interpolation=cv2.INTER_LINEAR)
_mask_f = lambda im: np.asarray(im, F32) * F32(1.0 / 255.0)


def _noise_L(rng, size, cell: float, lo: float = 0.0, hi: float = 1.0, gain: float = 0.5) -> Image.Image:
    w, h = size
    a = np.clip(0.5 + gain * smooth_noise(rng, h, w, cell), 0.0, 1.0)
    return Image.fromarray((np.clip(lo + (hi - lo) * a, 0.0, 1.0) * 255).astype(np.uint8), "L")


def _blobs(rng, size, n, rad, value=(90, 220)) -> Image.Image:
    w, h = size
    m = Image.new("L", (w, h), 0)
    d = ImageDraw.Draw(m)
    for _ in range(int(n)):
        x, y, r, v = rng.uniform(0, w), rng.uniform(0, h), rng.uniform(rad[0], rad[1]), int(rng.integers(*value))
        for _ in range(int(rng.integers(2, 5))):
            rx, ry = r * rng.uniform(0.5, 1.3), r * rng.uniform(0.5, 1.3)
            ox, oy = rng.normal(0, r * 0.35), rng.normal(0, r * 0.35)
            d.ellipse([x + ox - rx, y + oy - ry, x + ox + rx, y + oy + ry], fill=v)
    return m.filter(ImageFilter.GaussianBlur(max(1.0, 0.35 * rad[0])))


def _draw_cracks(rng, size, n, length, width=(1, 2), branch=0.25) -> Image.Image:
    w, h = size
    m = Image.new("L", (w, h), 0)
    d = ImageDraw.Draw(m)
    for _ in range(int(n)):
        stack = [(rng.uniform(0, w), rng.uniform(0, h), rng.uniform(0, 2 * math.pi),
                  int(rng.integers(*length)), max(1, int(rng.integers(width[0], width[1] + 1))))]
        while stack:
            x, y, th, steps, wd = stack.pop()
            pts = [(x, y)]
            for k in range(steps):
                th += rng.normal(0, 0.28)
                st = rng.uniform(4.0, 12.0)
                x, y = x + st * math.cos(th), y + st * math.sin(th)
                pts.append((x, y))
                if wd > 1 and k > 2 and rng.random() < branch / max(steps, 1):
                    stack.append((x, y, th + rng.choice([-1, 1]) * rng.uniform(0.4, 1.1), steps // 2, 1))
                if not (-20 <= x <= w + 20 and -20 <= y <= h + 20):
                    break
            if len(pts) > 1:
                d.line(pts, fill=int(rng.integers(150, 245)), width=wd, joint="curve")
    return m


# --------------------------------------------------------------------------- wood surfaces
def _wood_board_rgb(base, bid: np.ndarray, rng, n_boards: int, var: float, hue_var: float,
                    grain_val: np.ndarray, seam: np.ndarray) -> np.ndarray:
    tone = rng.normal(0.0, var, n_boards).astype(F32)
    heart = rng.random(n_boards) < 0.16
    tone[heart] -= rng.uniform(0.05, 0.14, int(heart.sum())).astype(F32)
    hue = rng.normal(0.0, hue_var, (n_boards, 3)).astype(F32)
    lum = F32(1.0) + tone[bid] + grain_val
    lum = np.where(seam, lum * F32(0.84), lum)
    return np.clip((np.asarray(base, F32)[None, None] + hue[bid]) * lum[..., None], 0.0, 1.0)


def strip_wood(w, h, rng, base, plank_px=6, len_px=(30, 220), var=0.055, grain=0.032, hue_var=0.015, axis=0):
    """Staggered maple/oak strips with variable plank lengths, end-butt seams, and fine grain."""
    pw = max(2, int(round(plank_px)))
    along_len, across_len = (w, h) if axis == 0 else (h, w)
    n_rows = across_len // pw + 2
    lmin, lmax = max(pw * 3, int(len_px[0])), max(pw * 6, int(len_px[1]))
    row_id, seam_end, bid = np.empty((n_rows, along_len), np.int32), np.zeros((n_rows, along_len), bool), 0
    for r in range(n_rows):
        x = -int(rng.integers(0, lmax))
        while x < along_len:
            bl = int(rng.integers(lmin, lmax + 1))
            x0, x1 = max(0, x), min(along_len, x + bl)
            if x1 > x0:
                row_id[r, x0:x1] = bid
                if x > 0:
                    seam_end[r, x] = True
                bid += 1
            x += bl
    across = np.arange(across_len, dtype=np.int32)
    r_idx = across // pw
    bid_2d, seam = row_id[r_idx], (across % pw == 0)[:, None] | seam_end[r_idx]
    if axis == 1:
        bid_2d, seam = bid_2d.T, seam.T
    al = np.arange(along_len, dtype=F32)[None, :] if axis == 0 else np.arange(along_len, dtype=F32)[:, None]
    ac = np.arange(across_len, dtype=F32)[:, None] if axis == 0 else np.arange(across_len, dtype=F32)[None, :]
    ph = rng.uniform(0.0, 6.28, bid).astype(F32)[bid_2d]
    gr = F32(grain) * (np.sin(ac * F32(0.85) + np.sin(al * F32(0.045) + ph) * F32(1.8) + ph)
                       + F32(0.45) * np.sin(al * F32(0.28) + ph * F32(2.3)))
    return _wood_board_rgb(base, bid_2d, rng, bid, var, hue_var, gr, seam)


def parquet_panels(w, h, rng, base, panel_px=46, strips=8, var=0.055, grain=0.03, hue_var=0.014):
    """Alternating horizontal/vertical basketweave parquet panels."""
    P = max(8, int(round(panel_px)))
    sw = max(2, P // max(2, int(strips)))
    yy, xx = np.mgrid[0:h, 0:w]
    px, py, lx, ly = xx // P, yy // P, xx % P, yy % P
    horiz = ((px + py) & 1) == 0
    n_px, n_py, n_st = int(px.max()) + 1, int(py.max()) + 1, P // sw + 1
    bid = ((py * n_px + px) * n_st + np.where(horiz, ly // sw, lx // sw)).astype(np.int32)
    n_tot = n_px * n_py * n_st
    seam = (lx == 0) | (ly == 0) | np.where(horiz, (ly % sw) == 0, (lx % sw) == 0)
    al, ac = np.where(horiz, xx, yy).astype(F32), np.where(horiz, yy, xx).astype(F32)
    ph = rng.uniform(0.0, 6.28, n_tot).astype(F32)[bid]
    gr = F32(grain) * np.sin(ac * F32(0.8) + np.sin(al * F32(0.05) + ph) * F32(1.4) + ph)
    return _wood_board_rgb(base, bid, rng, n_tot, var, hue_var, gr, seam)


def herringbone(w, h, rng, base, plank_px=8, ratio=5, var=0.055, grain=0.03, hue_var=0.015):
    """45-degree interlocking herringbone planks."""
    pw, pl = max(3, int(round(plank_px))), max(3, int(round(plank_px))) * max(3, int(ratio))
    yy, xx = np.mgrid[0:h, 0:w].astype(F32)
    s = F32(0.70710678)
    u, v = np.floor((xx + yy) * s).astype(np.int32), np.floor((yy - xx) * s).astype(np.int32)
    iu, iv = np.floor_divide(u, pw), np.floor_divide(v, pw)
    k = np.floor_divide(iu + iv, ratio)
    horiz = (k & 1) == 0
    b0 = np.where(horiz, iu, iv)
    b1 = np.where(horiz, np.floor_divide(iv - k * ratio, ratio), np.floor_divide(iu - k * ratio, ratio))
    seam = np.where(horiz, ((u - iu * pw) == 0) | ((v % pl) == 0), ((v - iv * pw) == 0) | ((u % pl) == 0))
    n_b = 4096
    bid = ((((b0 * 73856093) ^ (b1 * 19349663) ^ (k * 83492791)) & 0xFFFF) % n_b).astype(np.int32)
    al, ac = np.where(horiz, v, u).astype(F32), np.where(horiz, u, v).astype(F32)
    ph = rng.uniform(0.0, 6.28, n_b).astype(F32)[bid]
    gr = F32(grain) * np.sin(ac * F32(0.75) + np.sin(al * F32(0.05) + ph) * F32(1.3) + ph)
    return _wood_board_rgb(base, bid, rng, n_b, var, hue_var, gr, seam)


def _wood_surface(canvas: CourtCanvas, rng, style: dict) -> FloorBase:
    w, h, ppm = canvas.w, canvas.h, canvas.ppm
    pat, base = style.get("pattern", "strip"), style.get("base", (0.85, 0.70, 0.50))
    var, grain, hue_var = float(style.get("wood_var", 0.05)), float(style.get("grain", 0.032)), float(style.get("hue_var", 0.015))
    if pat == "parquet_panels":
        img = parquet_panels(w, h, rng, base, style.get("panel_m", 0.61) * ppm, style.get("panel_strips", 8), var, grain, hue_var)
    elif pat == "herringbone":
        img = herringbone(w, h, rng, base, style.get("plank_m", 0.08) * ppm, style.get("herringbone_n", 5), var, grain, hue_var)
    else:
        lmin, lmax = style.get("plank_len_m", (0.35, 2.2))
        img = strip_wood(w, h, rng, base, style.get("plank_m", 0.057) * ppm, (lmin * ppm, lmax * ppm),
                         var, grain, hue_var, axis=int(style.get("plank_axis", 0)))
    if (drift := float(style.get("drift", 0.03))) > 0:
        img = np.clip(img * (F32(1.0) + F32(drift) * smooth_noise(rng, h, w, 2.4 * ppm)[..., None]), 0.0, 1.0)
    if stain := style.get("stain"):
        rmap = {"arc_dark": "three", "arc_light": "arc_out", "key_dark": "keys", "court_light": "apron", "court_dark": "court"}
        m = canvas.region_mask(rmap[stain])
        img[m] = np.clip(img[m] * np.asarray(style.get("stain_mult", (0.76, 0.72, 0.66)), F32), 0.0, 1.0)
    return FloorBase(img)


# --------------------------------------------------------------------------- non-wood & outdoor surfaces
def _weather_surface(canvas: CourtCanvas, rng, base_rgb: np.ndarray, *, speck: float = 0.02,
                     mottle_cell: float = 1.6, mottle_amp: float = 0.04, n_stains: int = 0,
                     stain_amp: float = 0.14, n_cracks: int = 0, crack_len=(20, 90), crack_darken: float = 0.55) -> FloorBase:
    w, h, ppm, q = canvas.w, canvas.h, canvas.ppm, 4
    ws, hs = max(2, w // q), max(2, h // q)
    lum = F32(1.0) + _up(smooth_noise(rng, hs, ws, mottle_cell * ppm / q) * F32(mottle_amp), w, h)
    if speck > 0:
        lum += rng.normal(0.0, speck, (h, w)).astype(F32)
    if n_stains > 0:
        lum -= _up(_mask_f(_blobs(rng, (ws, hs), n_stains, (0.2 * ppm / q, 1.2 * ppm / q), value=(60, 190))) * F32(stain_amp), w, h)
    crisp = None
    if n_cracks > 0:
        crisp = _draw_cracks(rng, (w, h), n_cracks, crack_len, width=(1, 2))
        lum *= F32(1.0) - _mask_f(crisp) * F32(crack_darken)
    return FloorBase(np.clip(base_rgb * lum[..., None], 0.0, 1.0), crisp_mask=crisp)


def _two_tone_base(canvas: CourtCanvas, c1, c2, region: str = "court") -> np.ndarray:
    img = np.empty((canvas.h, canvas.w, 3), F32)
    img[:] = np.asarray(c2 if c2 is not None else c1, F32)
    if c2 is not None:
        img[canvas.region_mask(region)] = np.asarray(c1, F32)
    return img


def _synthetic_surface(canvas: CourtCanvas, rng, style: dict) -> FloorBase:
    img = _two_tone_base(canvas, style.get("base", (0.5, 0.52, 0.54)), style.get("base2"), style.get("base2_region", "court"))
    out = _weather_surface(canvas, rng, img, speck=0.012, mottle_cell=2.0, mottle_amp=0.03)
    out.albedo[::max(20, int(round(style.get("seam_m", 1.8) * canvas.ppm))), :] *= F32(0.92)
    return out


def _asphalt_surface(canvas: CourtCanvas, rng, style: dict) -> FloorBase:
    age = float(style.get("age", 0.5))
    img = np.broadcast_to(np.asarray(style.get("base", (0.28, 0.28, 0.30)), F32), (canvas.h, canvas.w, 3)).copy()
    return _weather_surface(canvas, rng, img, speck=0.055 + 0.03 * age, mottle_cell=1.5, mottle_amp=0.08 + 0.06 * age,
                            n_stains=int(rng.poisson(3 + 8 * age)), stain_amp=0.18 * age,
                            n_cracks=int(rng.poisson(2 + 9 * age)), crack_len=(30, int(100 + 180 * age)), crack_darken=0.58)


def _concrete_surface(canvas: CourtCanvas, rng, style: dict) -> FloorBase:
    age, w, h, ppm = float(style.get("age", 0.4)), canvas.w, canvas.h, canvas.ppm
    img = _two_tone_base(canvas, style.get("coat_color") or style.get("base", (0.56, 0.55, 0.52)), style.get("base2"))
    sx, sy = style.get("slab_m", (3.66, 3.66))
    sxp, syp = max(20, int(round(sx * ppm))), max(20, int(round(sy * ppm)))
    yy, xx = np.mgrid[0:h, 0:w]
    slab = (yy // syp) * (w // sxp + 1) + (xx // sxp)
    img = np.clip(img * (F32(1.0) + rng.normal(0.0, 0.025, int(slab.max()) + 1).astype(F32)[slab][..., None]), 0.0, 1.0)
    out = _weather_surface(canvas, rng, img, speck=0.03, mottle_cell=1.4, mottle_amp=0.06,
                           n_stains=int(rng.poisson(2 + 6 * age)), stain_amp=0.14 * age,
                           n_cracks=int(rng.poisson(1 + 5 * age)), crack_len=(20, 110), crack_darken=0.50)
    joint = ((xx % sxp) < 2) | ((yy % syp) < 2)
    out.albedo[joint] *= F32(0.72)
    j_im = Image.fromarray((joint.astype(np.uint8) * 180), "L")
    out.crisp_mask = ImageChops.lighter(out.crisp_mask, j_im) if out.crisp_mask is not None else j_im
    return out


def _acrylic_surface(canvas: CourtCanvas, rng, style: dict) -> FloorBase:
    age = float(style.get("age", 0.35))
    img = _two_tone_base(canvas, style.get("base", (0.15, 0.33, 0.62)), style.get("base2"))
    out = _weather_surface(canvas, rng, img, speck=0.024, mottle_cell=1.8, mottle_amp=0.045,
                           n_stains=int(rng.poisson(2 + 5 * age)), stain_amp=0.12 * age,
                           n_cracks=int(rng.poisson(1 + 4 * age)), crack_len=(20, 90), crack_darken=0.52)
    ax = int(style.get("roller_axis", 0))
    roller = smooth_noise(rng, 1, canvas.w if ax == 0 else canvas.h, 0.55 * canvas.ppm)[0] * F32(0.025)
    out.albedo = np.clip(out.albedo * (F32(1.0) + (roller[None, :, None] if ax == 0 else roller[:, None, None])), 0.0, 1.0)
    return out


def _tile_surface(canvas: CourtCanvas, rng, style: dict) -> FloorBase:
    age, w, h, ppm = float(style.get("age", 0.3)), canvas.w, canvas.h, canvas.ppm
    tp = max(6, int(round(style.get("tile_m", 0.3048) * ppm)))
    img = _two_tone_base(canvas, style.get("base", (0.12, 0.30, 0.62)), style.get("base2"))
    if style.get("tile_key") is not None:
        img[canvas.region_mask("keys")] = np.asarray(style["tile_key"], F32)
        if style.get("tile_center", False):
            img[canvas.region_mask("center")] = np.asarray(style["tile_key"], F32)
    yy, xx = np.mgrid[0:h, 0:w]
    tid = (yy // tp) * (w // tp + 1) + (xx // tp)
    img = np.clip(img * (F32(1.0) + rng.normal(0.0, 0.018 + 0.015 * age, int(tid.max()) + 1).astype(F32)[tid])[..., None], 0.0, 1.0)
    img[((xx % tp) == 0) | ((yy % tp) == 0)] *= F32(0.68)
    return _weather_surface(canvas, rng, img, speck=0.012, mottle_cell=2.0, mottle_amp=0.03,
                            n_stains=int(rng.poisson(1 + 4 * age)), stain_amp=0.10 * age)


_SURFACES = {"wood": _wood_surface, "synthetic": _synthetic_surface, "asphalt": _asphalt_surface,
             "concrete": _concrete_surface, "acrylic": _acrylic_surface, "sport_tile": _tile_surface}


def base_surface(court, rng, style, px_per_m=100, margin_m=2.0) -> FloorBase:
    """Generate the base floor albedo and optional crack/joint mask."""
    sub = np.random.default_rng(int(rng.integers(0, 2 ** 31 - 1)))
    return _SURFACES.get(style.get("surface") or "wood", _wood_surface)(CourtCanvas(court, px_per_m=px_per_m, margin_m=margin_m), sub, style)


# --------------------------------------------------------------------------- style picker
_ENV_SURFACE_WEIGHTS = {
    "outdoor": (["asphalt", "acrylic", "concrete", "sport_tile"], [0.36, 0.27, 0.17, 0.20]),
    "arena": (["wood", "synthetic"], [1.0, 0.0]), "gym": (["wood", "synthetic"], [0.74, 0.26]),
    "practice": (["wood", "synthetic"], [0.68, 0.32]),
}
_ENV_WEAR_RANGE = {"arena": (0.0, 0.3), "gym": (0.1, 0.65), "practice": (0.1, 0.75), "outdoor": (0.3, 1.0)}


def _fix_line(style: dict, surface_cols: list, outdoor: bool):
    lums = [luminance(c) for c in surface_cols]
    lo, hi = min(lums), max(lums)
    line = style.get("line", (0.97, 0.97, 0.97))
    if min(abs(luminance(line) - lo), abs(luminance(line) - hi)) >= (0.35 if outdoor else 0.24):
        return line
    cands = [(0.97, 0.97, 0.97), (0.07, 0.07, 0.08)] + ([(0.95, 0.85, 0.2)] if outdoor else [])
    return max(cands, key=lambda c: min(abs(luminance(c) - lo), abs(luminance(c) - hi)))


def pick_floor_style(env_type: str, style: dict, rng, force=None) -> dict:
    """Sample floor surface options (surface kind, wood species/pattern, stain, roughness, coat, line color)."""
    force, outdoor = dict(force or {}), (env_type == "outdoor")
    kinds, probs = _ENV_SURFACE_WEIGHTS.get(env_type, (["wood", "synthetic"], [0.74, 0.26]))
    surface = force.get("surface") or str(rng.choice(kinds, p=probs))
    wear = float(rng.uniform(*_ENV_WEAR_RANGE.get(env_type, (0.1, 0.6))))
    o: dict = dict(surface=surface, wear=wear)

    if surface == "wood":
        names = list(WOOD_SPECIES)
        wts = np.array([WOOD_SPECIES[n][1] * (2.5 if env_type == "arena" and n in ("maple", "blonde", "light_ash")
                                              else (1.4 if env_type == "arena" and n in ("grey_wash", "silver_maple")
                                                    else (0.5 if env_type == "arena" else 1.0))) for n in names])
        species = force.get("species") or str(rng.choice(names, p=wts / wts.sum()))
        base = np.clip(np.array(WOOD_SPECIES[species][0]) * rng.uniform(0.93, 1.06) * rng.uniform(0.97, 1.03, 3), 0, 1)
        pattern = force.get("pattern") or str(rng.choice(
            ["strip", "wide", "parquet_panels", "herringbone"],
            p=[0.66, 0.12, 0.17, 0.05] if env_type == "arena" else [0.74, 0.12, 0.10, 0.04]))
        o.update(species=species, base=_f(base), pattern=pattern, wood_var=float(rng.uniform(0.028, 0.068)),
                 grain=float(rng.uniform(0.02, 0.045)), hue_var=float(rng.uniform(0.008, 0.028)), drift=float(rng.uniform(0.015, 0.05)))
        if pattern == "strip":
            o.update(plank_m=float(rng.choice([0.057, 0.057, 0.057, 0.051, 0.083])), plank_axis=0 if rng.random() < 0.93 else 1,
                     plank_len_m=(float(rng.uniform(0.25, 0.45)), float(rng.uniform(1.6, 2.6))))
        elif pattern == "wide":
            o.update(plank_m=float(rng.choice([0.10, 0.13, 0.15, 0.19])), plank_axis=0 if rng.random() < 0.9 else 1,
                     plank_len_m=(float(rng.uniform(0.5, 0.9)), float(rng.uniform(2.2, 3.6))))
        elif pattern == "parquet_panels":
            panel_m, strips = [(0.305, 5), (0.305, 6), (0.46, 8), (0.61, 8), (1.07, 14), (1.52, 20), (1.52, 26)][int(rng.integers(7))]
            o.update(panel_m=float(panel_m), panel_strips=int(strips), plank_m=float(panel_m / strips))
        else:
            o.update(plank_m=float(rng.choice([0.07, 0.08, 0.10])), herringbone_n=int(rng.choice([4, 5, 6])))
        cols = [base]
        stain = force.get("stain", None if rng.random() > (0.38 if env_type == "arena" else 0.22) else
                          str(rng.choice(["arc_dark", "arc_light", "key_dark", "court_light", "court_dark"], p=[0.3, 0.3, 0.14, 0.16, 0.10])))
        if stain and luminance(base) >= 0.08:
            k = float(rng.uniform(0.60, 0.84))
            mult = np.array([k, k, k]) * rng.uniform(0.9, 1.0) if rng.random() < 0.15 else np.array([k, k * rng.uniform(0.86, 0.97), k * rng.uniform(0.72, 0.92)])
            o.update(stain=stain, stain_mult=_f(mult))
            cols.append(base * mult)
            for st_set, key in ((("key_dark",), "paint"), (("court_light", "court_dark"), "apron"), (("arc_dark", "arc_light"), "three_paint")):
                if stain in st_set:
                    o[key] = None
        rough = rng.uniform(0.10, 0.22) if env_type == "arena" else rng.uniform(0.15, 0.36)
        coat = rng.uniform(0.68, 0.96) if env_type == "arena" else rng.uniform(0.35, 0.80)
        o.update(finish_roughness=float(rough + 0.10 * wear * rng.random()), finish_coat=float(coat * (1 - 0.22 * wear)))
        glare_rng = np.random.default_rng([int(rng.integers(1 << 30)), 771])
        high_glare = bool(env_type == "arena" and glare_rng.random() < 0.35)
        if high_glare:
            # Physically grounded high-gloss NBA arena polyurethane finish (avoids mirror fireflies).
            g_rough = glare_rng.uniform(0.07, 0.13)
            g_coat = glare_rng.uniform(0.90, 1.0)
            o.update(
                finish_roughness=float(g_rough + 0.06 * wear * glare_rng.random()),
                finish_coat=float(min(1.0, g_coat * (1 - 0.10 * wear))),
                finish_coat_roughness=float(glare_rng.uniform(0.035, 0.070)),
                finish_spec=float(glare_rng.uniform(0.50, 0.62)),
                finish_coat_ior=float(glare_rng.uniform(1.49, 1.55)),
                high_glare=True,
            )
        else:
            o.update(
                finish_coat_roughness=float(glare_rng.uniform(0.060, 0.105)),
                finish_spec=float(glare_rng.uniform(0.45, 0.55)),
                finish_coat_ior=1.50,
                high_glare=False,
            )
    elif surface == "synthetic":
        base = np.clip(np.array(SYNTHETIC_COLORS[int(rng.integers(len(SYNTHETIC_COLORS)))]) * rng.uniform(0.9, 1.1) + rng.normal(0, 0.015, 3), 0.03, 0.95)
        o.update(base=_f(base), seam_m=float(rng.uniform(1.4, 2.1)), finish_roughness=float(rng.uniform(0.28, 0.5)), finish_coat=float(rng.uniform(0.0, 0.25)))
        cols, r = [base], rng.random()
        if r < 0.35:
            two = np.array(SYNTHETIC_COLORS[int(rng.integers(len(SYNTHETIC_COLORS)))])
            if np.abs(two - base).max() < 0.1:
                two = base * 0.72
            reg = "court" if rng.random() < 0.6 else "three"
            o.update(base2=_f(two), base2_region=reg, apron=None)
            if reg == "three":
                o["three_paint"] = None
            cols.append(two)
        elif r < 0.8:
            o["apron"] = None
    elif surface == "asphalt":
        base = np.clip(rng.uniform(0.20, 0.40) * (1 + rng.normal(0, 0.02, 3)) + np.array([0.0, 0.0, 0.01]), 0, 1)
        age = float(rng.uniform(0.15, 1.0))
        o.update(base=_f(base), age=age, finish_roughness=float(rng.uniform(0.8, 0.95)), finish_coat=0.0)
        cols = [base, base * (1.25 + 0.2 * age)]
    elif surface == "concrete":
        base = np.clip(rng.uniform(0.46, 0.66) * np.array([1.0, 0.99, 0.95 + rng.uniform(-0.02, 0.03)]), 0, 1)
        o.update(base=_f(base), age=float(rng.uniform(0.1, 0.9)),
                 slab_m=(float(rng.choice([3.0, 3.66, 4.5, 6.0])), float(rng.choice([3.0, 3.66, 4.5]))),
                 finish_roughness=float(rng.uniform(0.7, 0.9)), finish_coat=0.0)
        cols = [base]
        if rng.random() < 0.5:
            cin, cout = ACRYLIC_PAIRS[int(rng.integers(len(ACRYLIC_PAIRS)))]
            cc = np.clip(np.array(cin) * rng.uniform(0.9, 1.15), 0, 1)
            o["coat_color"] = _f(cc)
            cols.append(cc)
            if rng.random() < 0.5:
                c2 = np.clip(np.array(cout) * rng.uniform(0.9, 1.15), 0, 1)
                o["base2"] = _f(c2)
                cols.append(c2)
    elif surface == "acrylic":
        cin, cout = ACRYLIC_PAIRS[int(rng.integers(len(ACRYLIC_PAIRS)))]
        if rng.random() < 0.25:
            cout = cin
        j = rng.uniform(0.88, 1.15)
        cin, cout = np.clip(np.array(cin) * j + rng.normal(0, 0.015, 3), 0.02, 0.95), np.clip(np.array(cout) * j, 0.02, 0.95)
        o.update(base=_f(cin), base2=_f(cout), age=float(rng.uniform(0.05, 0.9)), roller_axis=int(rng.integers(2)),
                 finish_roughness=float(rng.uniform(0.55, 0.78)), finish_coat=0.0)
        cols = [cin, cout]
    else:
        cin, cout = TILE_PAIRS[int(rng.integers(len(TILE_PAIRS)))]
        if rng.random() < 0.5:
            cin, cout = cout, cin
        if rng.random() < 0.3:
            cout = cin
        cin, cout = np.array(cin), np.array(cout)
        o.update(base=_f(cin), base2=_f(cout), age=float(rng.uniform(0.05, 0.8)), tile_m=0.3048, paint=None,
                 finish_roughness=float(rng.uniform(0.35, 0.55)), finish_coat=0.0)
        cols = [cin, cout]
        if rng.random() < 0.65:
            pk = style.get("paint")
            ck = np.array(pk) if (pk is not None and rng.random() < 0.5) else (cout if not np.allclose(cout, cin) else cin * 0.6 + 0.25)
            o.update(tile_key=_f(ck), tile_center=bool(rng.random() < 0.5))
            cols.append(ck)

    if (pk := o.get("paint", style.get("paint"))) is not None:
        if outdoor and surface in ("asphalt", "concrete"):
            cols.append(np.array(pk))
        elif not outdoor and (pa := style.get("paint_alpha", 0.9)) > 0.5:
            cols.append(np.array(pk) * pa + np.array(cols[0]) * (1 - pa))
    if (ap := o.get("apron", style.get("apron"))) is not None:
        aa = style.get("apron_alpha", 0.85)
        cols.append(np.array(ap) * aa + np.array(cols[0]) * (1 - aa))
    o["line"] = _f(_fix_line(style, cols[:3] if outdoor else cols, outdoor))
    o.update({k: v for k, v in force.items() if k not in ("surface", "species", "pattern", "stain")})
    return o


# --------------------------------------------------------------------------- wear layer + roughness map
def _scuff_layer(rng, canvas: CourtCanvas, n: int, strength: float) -> Image.Image:
    m, L, Wd, ppm = Image.new("L", (canvas.w, canvas.h), 0), canvas.court.length, canvas.court.width, canvas.ppm
    d = ImageDraw.Draw(m)
    near, side = rng.random(n) < 0.6, rng.choice([-1, 1], n)
    x = np.where(near, side * (L / 2 - np.abs(rng.normal(3.0, 2.6, n))), rng.uniform(-L / 2 - 0.5, L / 2 + 0.5, n))
    y = np.where(near, rng.normal(0, 2.8, n), rng.uniform(-Wd / 2 - 0.5, Wd / 2 + 0.5, n))
    r, a0 = rng.uniform(0.25, 2.5, n) * ppm, rng.uniform(0, 360, n)
    span = np.degrees(rng.uniform(0.04, 0.25, n) * ppm / r)
    val = (rng.uniform(50, 230, n) * strength).clip(0, 255).astype(int)
    wd = rng.choice([1, 1, 1, 2], n) if ppm >= 90 else np.ones(n, int)
    px, py = (x + canvas.tw / 2) * ppm, (canvas.th / 2 - y) * ppm
    for i in range(n):
        cx, cy = px[i] - r[i] * math.cos(math.radians(a0[i])), py[i] - r[i] * math.sin(math.radians(a0[i]))
        d.arc([cx - r[i], cy - r[i], cx + r[i], cy + r[i]], a0[i] - span[i] / 2, a0[i] + span[i] / 2, fill=int(val[i]), width=int(wd[i]))
    return m.filter(ImageFilter.GaussianBlur(0.6))


def _leaf_layer(rng, w: int, h: int, ppm: float, n: int) -> Image.Image:
    lay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(lay)
    pal = [(120, 84, 38), (150, 110, 40), (96, 70, 36), (136, 128, 52), (84, 96, 44), (168, 128, 60)]
    ncl = max(1, n // 12 + 1)
    ccx = rng.uniform(0, w, ncl)
    ccy = rng.choice([rng.uniform(0, 0.12 * h), rng.uniform(0.88 * h, h), rng.uniform(0, h)], ncl)
    for _ in range(n):
        k = int(rng.integers(ncl))
        x, y = ((ccx[k] + rng.normal(0, 1.2 * ppm), ccy[k] + rng.normal(0, 0.6 * ppm))
                if rng.random() < 0.7 else (rng.uniform(0, w), rng.uniform(0, h)))
        a, b, th = rng.uniform(0.025, 0.055) * ppm, rng.uniform(0.012, 0.028) * ppm, rng.uniform(0, math.pi)
        c, s = math.cos(th), math.sin(th)
        pts = [(x + c * a * u - s * b * v, y + s * a * u + c * b * v)
               for u, v in ((-1, 0), (-0.4, 0.9), (0.4, 0.8), (1, 0), (0.4, -0.8), (-0.4, -0.9))]
        d.polygon(pts, fill=pal[int(rng.integers(len(pal)))] + (int(rng.integers(170, 245)),))
    return lay


def finish_floor(img: Image.Image, court, style: dict, rng, out_dir=None, margin_m: float = 2.0,
                 *, floor_base: FloorBase | None = None):
    """Apply wear/scuffs/dust on top of the painted court and generate a matching roughness map."""
    img = img.convert("RGB")
    w, h = img.size
    ppm = w / (court.length + 2.0 * margin_m)
    canvas = CourtCanvas(court, px_per_m=ppm, margin_m=margin_m)
    surface = style.get("surface") or "wood"
    outdoor, wear = surface in ("asphalt", "concrete", "acrylic", "sport_tile"), float(style.get("wear", 0.3))
    base_im = floor_base.image if (floor_base is not None and floor_base.albedo.shape[:2] == (h, w)) else None
    crisp = floor_base.crisp_mask if (floor_base is not None and floor_base.crisp_mask and floor_base.crisp_mask.size == (w, h)) else None
    painted, q = img, 8
    ws, hs = max(2, w // q), max(2, h // q)
    r0, coat = float(style.get("finish_roughness", 0.75 if outdoor else 0.3)), float(style.get("finish_coat", 0.0 if outdoor else 0.4))
    dull_s = scuff = None

    if outdoor:
        if base_im is not None and surface != "sport_tile":
            fade_max = 0.50 if surface == "asphalt" else (0.38 if surface == "acrylic" else 0.30)
            lo = 0.10 + 0.18 * wear
            fm = _noise_L(rng, (ws, hs), 1.2 * ppm / q, lo=lo * 0.5, hi=min(fade_max, lo + 0.45 * wear), gain=0.8)
            fine = _noise_L(rng, (w // 2, h // 2), 0.03 * ppm, lo=0.55, hi=1.0, gain=0.9).resize((w, h), Image.BILINEAR)
            img = Image.composite(base_im, img, ImageChops.multiply(fm.resize((w, h), Image.BILINEAR), fine))
        if crisp is not None:
            img.paste((18, 18, 20), None, crisp.point(lambda v: int(v * 0.6)))
        dirt = ImageChops.multiply(_blobs(rng, (ws, hs), rng.poisson(2 + 10 * wear), (0.15 * ppm / q, 0.9 * ppm / q), value=(40, 150)),
                                   _noise_L(rng, (ws, hs), 0.15 * ppm / q, lo=0.3, hi=1.0))
        img.paste((78, 66, 50), None, dirt.resize((w, h), Image.BILINEAR).point(lambda v: int(v * (0.25 + 0.3 * wear))))
    else:
        sub_c, zone = CourtCanvas(court, px_per_m=ppm / q, margin_m=margin_m), Image.new("L", (ws, hs), 0)
        zd, L, lw = ImageDraw.Draw(zone), court.length, court.lane_width / 2
        zd.ellipse([sub_c.to_px((-L * 0.36, lw * 1.1)), sub_c.to_px((L * 0.36, -lw * 1.1))], fill=70)
        for side in (-1, 1):
            bx, ftx = side * L / 2, side * (L / 2 - court.ft_line_from_baseline)
            x0, x1 = sorted((bx, side * (L / 2 - 1.3)))
            zd.rectangle([sub_c.to_px((x0, court.width * 0.42)), sub_c.to_px((x1, -court.width * 0.42))], fill=120)
            x0, x1 = sorted((ftx - side * 2.2, ftx + side * 1.0))
            zd.ellipse([sub_c.to_px((x0, lw * 1.9)), sub_c.to_px((x1, -lw * 1.9))], fill=130)
            x0, x1 = sorted((bx, ftx))
            zd.rectangle([sub_c.to_px((x0, lw)), sub_c.to_px((x1, -lw))], fill=255)
        zone = zone.filter(ImageFilter.GaussianBlur(0.8 * ppm / q))
        zone = ImageChops.multiply(zone, _noise_L(rng, (ws, hs), 1.0 * ppm / q, lo=0.45, hi=1.0, gain=0.8))
        zone = ImageChops.multiply(zone, _noise_L(rng, (ws, hs), 0.12 * ppm / q, lo=0.6, hi=1.0, gain=0.9))
        dull_s = zone.point(lambda v: int(min(255, v * 1.5 * wear)))
        img = Image.composite(Image.blend(img, Image.new("RGB", img.size, (178, 170, 158)), 0.13), img, dull_s.resize((w, h), Image.BILINEAR))
        if (n_sc := int(wear * 480 * (1.0 if surface == "wood" else 1.3))) > 0:
            scuff = _scuff_layer(rng, canvas, n_sc, 0.35 + 0.5 * wear)
            img.paste((26, 24, 23), None, scuff.point(lambda v: int(v * 0.55)))

    edge, inset = Image.new("L", (ws, hs), 255), (margin_m * (0.8 if outdoor else 0.55)) * ppm / q
    ImageDraw.Draw(edge).rectangle([inset, inset, ws - inset, hs - inset], fill=0)
    edge = ImageChops.multiply(edge.filter(ImageFilter.GaussianBlur(max(1.0, inset * 0.55))),
                               _noise_L(rng, (ws, hs), 0.5 * ppm / q, lo=0.1, hi=1.0, gain=0.9))
    img.paste((150, 138, 118) if outdoor else (170, 164, 152), None,
              edge.resize((w, h), Image.BILINEAR).point(lambda v: int(v * (0.45 if outdoor else 0.22) * wear)))
    if outdoor and style.get("leaves", wear > 0.45) and wear > 0.2:
        lay = _leaf_layer(rng, w, h, ppm, int(rng.integers(4, 30 + int(110 * wear))))
        img.paste(lay, (0, 0), lay)

    high_glare = bool(style.get("high_glare", False))
    info = dict(roughness=r0, coat=coat, surface=str(surface), wear=wear)
    if "finish_coat_roughness" in style:
        info["coat_roughness"] = float(style["finish_coat_roughness"])
    if "finish_spec" in style:
        info["spec"] = float(style["finish_spec"])
    if "finish_coat_ior" in style:
        info["coat_ior"] = float(style["finish_coat_ior"])
    if high_glare:
        info["high_glare"] = True
    if style.get("pattern"):
        info["pattern"] = str(style["pattern"])
    rw, rh = max(2, w // 2), max(2, h // 2)
    r = np.full((rh, rw), r0, F32)
    if base_im is not None:
        a = np.asarray(painted.resize((rw, rh), Image.BILINEAR), np.int16)
        b = np.asarray(base_im.resize((rw, rh), Image.BILINEAR), np.int16)
        paint_delta = -0.12 if surface in ("asphalt", "concrete") else (0.02 if high_glare else 0.05)
        r += (np.abs(a - b).max(-1) > 40).astype(F32) * F32(paint_delta)
    dull_wgt = 0.18 if high_glare else 0.30
    for mask_im, wgt in ((dull_s, dull_wgt), (scuff, 0.25), (edge, 0.25 * wear)):
        if mask_im is not None:
            r += _mask_f(mask_im.resize((rw, rh), Image.BILINEAR)) * F32(wgt)
    if outdoor:
        r += _up(smooth_noise(rng, hs, ws, 1.5 * ppm / q), rw, rh) * F32(0.04)
    rough = Image.fromarray((np.clip(r, 0.04, 1.0) * 255).astype(np.uint8), "L")
    if out_dir is not None:
        p = os.path.join(out_dir, "floor_rough.png")
        rough.save(p, compress_level=1)
        info["roughness_texture"] = p
    else:
        info["_roughness_image"] = rough
    return img, info
