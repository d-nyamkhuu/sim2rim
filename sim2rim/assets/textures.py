"""Active procedural textures: court painting, basketballs, scoreboards, and shot clocks."""
from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw

from ..core.ball_surface import panels, sphere_grid
from .court_canvas import CourtCanvas
from .gfx import load_font as font, srgb_u8
from .naming import brand_name as fake_brand

BALL_DESIGNS = {
    "classic": ([(0.80, 0.33, 0.08)], (0.05, 0.04, 0.035), "solid", 6, 6),
    "deep_orange": ([(0.70, 0.25, 0.06)], (0.04, 0.03, 0.03), "solid", 4, 4),
    "nba_brown_leather": ([(0.48, 0.28, 0.17)], (0.05, 0.04, 0.035), "solid", 7, 3),
    "worn_leather": ([(0.52, 0.33, 0.22)], (0.08, 0.06, 0.05), "solid", 5, 4),
    "tan_leather": ([(0.64, 0.38, 0.22)], (0.08, 0.05, 0.03), "solid", 4, 2),
    "dark_composite": ([(0.38, 0.20, 0.11)], (0.02, 0.02, 0.02), "solid", 3, 2),
    "worn": ([(0.55, 0.30, 0.14)], (0.10, 0.08, 0.07), "solid", 2, 4),
    "two_tone": ([(0.85, 0.42, 0.10), (0.90, 0.85, 0.70)], (0.05, 0.04, 0.035), "alt4", 2, 2),
    "orange_black": ([(0.85, 0.38, 0.08), (0.06, 0.06, 0.06)], (0.9, 0.9, 0.85), "alt4", 0.3, 0.8),
    "tricolor": ([(0.75, 0.10, 0.10), (0.92, 0.92, 0.90), (0.10, 0.20, 0.60)], (0.03, 0.03, 0.03), "alt8", 0.0, 0.3),
    "blue_yellow": ([(0.10, 0.25, 0.65), (0.95, 0.78, 0.10)], (0.03, 0.03, 0.03), "alt4", 0.0, 0.2),
    "black_gold": ([(0.07, 0.07, 0.07)], (0.80, 0.65, 0.20), "solid", 0.0, 0.1),
    "white_grey": ([(0.90, 0.90, 0.88), (0.45, 0.45, 0.48)], (0.05, 0.05, 0.05), "alt4", 0.0, 0.1),
    "street": ([(0.10, 0.55, 0.45), (0.90, 0.30, 0.55), (0.95, 0.80, 0.15)], (0.02, 0.02, 0.02), "alt8", 0.0, 0.1),
    "green_rubber": ([(0.15, 0.50, 0.20)], (0.03, 0.03, 0.03), "solid", 0.0, 0.05),
    "purple_rubber": ([(0.40, 0.15, 0.55)], (0.9, 0.9, 0.9), "solid", 0.0, 0.05),
}


def court_texture(court, rng, style, px_per_m=100, margin_m=2.0, *, return_base: bool = False):
    """Floor texture covering the court + apron. Returns `(PIL image, extent_m)` (plus `FloorBase` if requested)."""
    from . import floors
    canvas = CourtCanvas(court, px_per_m=px_per_m, margin_m=margin_m)
    base = floors.base_surface(court, rng, style, px_per_m=px_per_m, margin_m=margin_m)
    pil = Image.fromarray((base.albedo * 255).astype(np.uint8))
    canvas.paint_areas(pil, style)
    canvas.draw_lines(pil, style)
    return (pil, canvas.extent, base) if return_base else (pil, canvas.extent)


def add_volleyball_lines(img, court, px_per_m, margin_m=2.0, color=(0.1, 0.2, 0.7), badminton=False):
    return CourtCanvas(court, px_per_m=px_per_m, margin_m=margin_m).add_volleyball_lines(img, color=color, badminton=badminton)


def pick_ball_design(rng, outdoor=False) -> str:
    names = list(BALL_DESIGNS)
    w = np.array([BALL_DESIGNS[n][4 if outdoor else 3] for n in names], float)
    return str(rng.choice(names, p=w / w.sum()))


def ball_texture(rng, design="classic", size=1024, brand=True, wear=None):
    """Equirectangular 8-gore basketball texture with jittered colors, pebble grain, maker mark, and wear."""
    cols, seam_c, *_ = BALL_DESIGNS.get(design, BALL_DESIGNS["classic"])
    w, h = size, size // 2
    x, y, z = sphere_grid(w, h, bottom_up=False)
    jit = rng.uniform(0.9, 1.1) * rng.uniform(0.95, 1.05, 3)
    pal = [np.clip(np.array(c) * jit, 0, 1) for c in cols]
    sector, distance = panels(x, y, z)
    seam_w = float(rng.uniform(0.017, 0.028))
    col = np.stack(pal)[sector % len(pal)] * (1 + rng.normal(0, float(rng.uniform(0.02, 0.05)), (h, w))[..., None])
    wear = float(rng.uniform(0, 0.6)) if wear is None else wear
    if wear > 0.05:
        lo = rng.normal(0, 1, (h // 32, w // 32))
        blot = np.asarray(Image.fromarray(((lo - lo.min()) / (np.ptp(lo) + 1e-6) * 255).astype(np.uint8)).resize((w, h), Image.BICUBIC), float) / 255.0
        col = col * (1 - 0.45 * wear * np.clip(blot - 0.45, 0, 1)[..., None] * 2) + 0.18 * wear * np.clip(0.3 - blot, 0, 1)[..., None]
    img = Image.fromarray((np.clip(np.where((distance < seam_w)[..., None], np.array(seam_c), col), 0, 1) * 255).astype(np.uint8))
    name = None
    if brand and rng.random() < 0.85:
        name, d, f = fake_brand(rng)[:7], ImageDraw.Draw(img), font(int(h * 0.075))
        ink = srgb_u8(seam_c if np.mean(seam_c) > 0.5 or np.mean(pal[0]) > 0.35 else (0.9, 0.88, 0.8))
        for u in (0.125, 0.625):
            tb = d.textbbox((0, 0), name, font=f)
            d.text((u * w - (tb[2] - tb[0]) / 2, h * 0.24), name, font=f, fill=ink)
            d.text((u * w - (tb[2] - tb[0]) * 0.2, h * 0.24 + (tb[3] - tb[1]) * 1.5), "OFFICIAL", font=font(int(h * 0.03)), fill=ink)
    return img, dict(design=design, brand=name, wear=round(wear, 2), seam_width=seam_w)


def scoreboard_texture(rng, colors=((0.8, 0.1, 0.1), (0.1, 0.2, 0.7)), w=1024, h=576, names=None, logos=None, state=None):
    """Fictional centre-hung / wall scoreboard face."""
    img = Image.new("RGB", (w, h), (6, 6, 9))
    d = ImageDraw.Draw(img)
    names = [str(n)[:5] for n in names] if names else [fake_brand(rng)[:5], fake_brand(rng)[:5]]
    sc = state["scores"] if state else [int(rng.integers(20, 110)), int(rng.integers(20, 110))]
    for k in (0, 1):
        x0 = 20 + k * (w // 2)
        d.rectangle([x0, 20, x0 + w // 2 - 40, h * 0.42], fill=srgb_u8(np.array(colors[k]) * 0.85))
        d.text((x0 + 18, 30), names[k], font=font(int(h * 0.16)), fill=(245, 245, 245))
        if logos:
            s = int(h * 0.42 - 20) - 16
            lg_im = logos[k].convert("RGBA").resize((s, s), Image.LANCZOS)
            img.paste(lg_im, (x0 + w // 2 - 40 - s - 12, 28), lg_im)
        d.text((x0 + w // 4 - 80, h * 0.44), str(sc[k]), font=font(int(h * 0.30)), fill=(255, 190, 40))
    clock = state["clock"] if state else f"{int(rng.integers(0, 12))}:{int(rng.integers(0, 60)):02d}"
    period = state["period"] if state else f"Q{int(rng.integers(1, 5))}"
    f3 = font(int(h * 0.15))
    d.text(((w - d.textbbox((0, 0), clock, font=f3)[2]) / 2, h * 0.80), clock, font=f3, fill=(255, 60, 40))
    d.text((w * 0.47, h * 0.66), period, font=font(int(h * 0.09)), fill=(230, 230, 230))
    return img


def shot_clock_texture(rng, size=256, seconds=None):
    img, txt, f = Image.new("RGB", (size * 2, size), (4, 4, 4)), str(int(rng.integers(1, 25)) if seconds is None else seconds), font(int(size * 0.8))
    d = ImageDraw.Draw(img)
    tb = d.textbbox((0, 0), txt, font=f)
    d.text(((size * 2 - (tb[2] - tb[0])) / 2 - tb[0], (size - (tb[3] - tb[1])) / 2 - tb[1]), txt, font=f, fill=(255, 40, 20))
    return img
