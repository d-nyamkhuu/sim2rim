"""Procedural fictional branding: team logos, wordmarks, sponsor LED boards, gym banners, and floor dressing."""
from __future__ import annotations

import colorsys
import math
import os

from PIL import Image, ImageDraw

from .court_canvas import CourtCanvas
from .gfx import (
    DARK, LIGHT, clip_put, composite_centered, fit_box, keyline, luminance,
    mix_rgb, paste_fit, pick_ink, shear_italic, srgb_u8, team_palette, text_img, warp_arch,
)
from .naming import SPONSOR_KINDS, TITLE_KINDS, brand_name, fake_word, team_identity

SS = 2
FAMILIES = ["roundel", "shield", "monogram", "ballmotion", "split", "icon",
            "ribbon", "polybadge", "burst", "script", "stack"]
TEAM_ICONS = ["star", "ball", "bolt", "crown", "peaks", "trident", "wings", "flame", "compass",
              "claw", "anchor", "horn", "sun", "wave", "chevrons"]
SPONSOR_ICONS = ["ring", "diamond", "bars", "peaks", "wave", "sun", "bolt", "compass", "star", "chevrons", "hex", "ball", "ball"]

_reg_poly = lambda n, rot=-math.pi / 2: [(math.cos(rot + 2 * math.pi * i / n), math.sin(rot + 2 * math.pi * i / n)) for i in range(n)]
_star_poly = lambda n, inner=0.44, rot=-math.pi / 2: [((1.0 if i % 2 == 0 else inner) * math.cos(rot + math.pi * i / n),
                                                       (1.0 if i % 2 == 0 else inner) * math.sin(rot + math.pi * i / n)) for i in range(2 * n)]
_scale_pts = lambda pts, cx, cy, r: [(cx + x * r, cy + y * r) for x, y in pts]

_SHAPES = {
    "circle": _reg_poly(48, 0.0), "diamond": [(0, -1.0), (0.88, 0), (0, 1.0), (-0.88, 0)],
    "hex": _reg_poly(6), "oct": _reg_poly(8, math.pi / 8), "pent": _reg_poly(5),
    "star": _star_poly(5, 0.44), "burst": _star_poly(14, 0.72), "pennant": [(-0.88, -0.70), (0.95, 0.0), (-0.88, 0.70)],
    "crest": [(-0.82, -0.82), (0, -0.98), (0.82, -0.82), (0.85, 0.05), (0.52, 0.66), (0, 1.0), (-0.52, 0.66), (-0.85, 0.05)],
    "shield": [(-0.84, -0.88), (0.84, -0.88), (0.84, -0.05), (0.62, 0.48), (0.28, 0.80), (0, 1.0), (-0.28, 0.80), (-0.62, 0.48), (-0.84, -0.05)],
}
_ICON_POLYS: dict[str, list[tuple[str, list[tuple[float, float]]]]] = {
    "bolt": [("poly", [(0.15, -0.95), (-0.52, 0.08), (-0.02, 0.08), (-0.20, 0.95), (0.55, -0.10), (0.04, -0.10)])],
    "crown": [("poly", [(-0.82, 0.58), (-0.90, -0.35), (-0.42, 0.08), (0.0, -0.68), (0.42, 0.08), (0.90, -0.35), (0.82, 0.58)])],
    "peaks": [("poly", [(-0.92, 0.65), (-0.25, -0.68), (0.42, 0.65)]), ("poly2", [(-0.18, 0.65), (0.36, -0.45), (0.92, 0.65)])],
    "trident": [("poly", [(-0.11, -0.82), (0.11, -0.82), (0.11, 0.88), (-0.11, 0.88)]),
                ("poly", [(-0.66, -0.62), (-0.46, -0.62), (-0.46, 0.08), (0.46, 0.08), (0.46, -0.62), (0.66, -0.62), (0.66, 0.28), (-0.66, 0.28)])],
    "wings": [("poly", [(-0.95, -0.45), (-0.12, -0.05), (-0.12, 0.45), (-0.75, 0.22)]), ("poly", [(0.95, -0.45), (0.12, -0.05), (0.12, 0.45), (0.75, 0.22)])],
    "flame": [("poly", [(0.0, -0.96), (0.55, -0.18), (0.68, 0.42), (0.28, 0.88), (-0.28, 0.88), (-0.68, 0.42), (-0.46, -0.25)]),
              ("poly2", [(0.0, -0.25), (0.26, 0.25), (0.0, 0.72), (-0.26, 0.25)])],
    "compass": [("poly", [(0, -0.95), (0.22, -0.22), (0.95, 0), (0.22, 0.22), (0, 0.95), (-0.22, 0.22), (-0.95, 0), (-0.22, -0.22)])],
    "claw": [("poly", [(-0.62 + i * 0.42, -0.78), (-0.36 + i * 0.42, -0.78), (-0.54 + i * 0.42, 0.78), (-0.74 + i * 0.42, 0.78)]) for i in range(3)],
    "anchor": [("poly", [(-0.12, -0.65), (0.12, -0.65), (0.12, 0.72), (-0.12, 0.72)]),
               ("poly", [(-0.52, -0.35), (0.52, -0.35), (0.52, -0.18), (-0.52, -0.18)]),
               ("poly", [(-0.75, 0.22), (-0.45, 0.72), (0.45, 0.72), (0.75, 0.22), (0.55, 0.14), (0.34, 0.52), (-0.34, 0.52), (-0.55, 0.14)])],
    "horn": [("poly", [(-0.85, -0.65), (-0.32, 0.15), (0.32, 0.15), (0.85, -0.65), (0.68, 0.55), (0.0, 0.82), (-0.68, 0.55)])],
    "chevrons": [("poly", [(-0.78, y), (0.0, y - 0.34), (0.78, y), (0.78, y + 0.24), (0.0, y - 0.10), (-0.78, y + 0.24)]) for y in (-0.25, 0.32)],
    "diamond": [("poly", [(0, -0.92), (0.78, 0), (0, 0.92), (-0.78, 0)]), ("poly2", [(0, -0.44), (0.36, 0), (0, 0.44), (-0.36, 0)])],
    "bars": [("poly", [(-0.75 + i * 0.55, -0.75 + i * 0.25), (-0.35 + i * 0.55, -0.75 + i * 0.25), (-0.35 + i * 0.55, 0.75), (-0.75 + i * 0.55, 0.75)]) for i in range(3)],
    "wave": [("poly", [(-0.92, y), (-0.30, y - 0.28), (0.30, y + 0.22), (0.92, y - 0.08), (0.92, y + 0.18), (0.30, y + 0.48), (-0.30, y - 0.02), (-0.92, y + 0.26)]) for y in (-0.35, 0.20)],
    "stripes": [("poly", [(-0.72 + i * 0.48, -0.78), (-0.42 + i * 0.48, -0.78), (-0.42 + i * 0.48, 0.78), (-0.72 + i * 0.48, 0.78)]) for i in range(3)],
}


def _draw_badge(im: Image.Image, shape: str, cx: float, cy: float, R: float, layers) -> Image.Image:
    d, unit, inner_pts = ImageDraw.Draw(im), _SHAPES.get(shape, _SHAPES["shield"]), None
    for sc, col in layers:
        inner_pts = _scale_pts(unit, cx, cy, R * sc)
        d.polygon(inner_pts, fill=srgb_u8(col, 255))
    mask = Image.new("L", im.size, 0)
    if inner_pts is not None:
        ImageDraw.Draw(mask).polygon(inner_pts, fill=255)
    return mask


def _draw_basketball(d: ImageDraw.ImageDraw, cx: float, cy: float, r: float, fill, seam, w: int = 3) -> None:
    sc = srgb_u8(seam, 255)
    d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=srgb_u8(fill, 255), outline=sc, width=w)
    d.line([(cx - r, cy), (cx + r, cy)], fill=sc, width=w)
    d.line([(cx, cy - r), (cx, cy + r)], fill=sc, width=w)
    d.arc([cx - r * 1.15, cy - r * 0.72, cx - r * 0.15, cy + r * 0.72], -70, 70, fill=sc, width=w)
    d.arc([cx + r * 0.15, cy - r * 0.72, cx + r * 1.15, cy + r * 0.72], 110, 250, fill=sc, width=w)


def draw_icon(kind: str, size: int, fg, accent) -> Image.Image:
    im = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    d, c, r = ImageDraw.Draw(im), size / 2.0, size * 0.44
    if kind == "ball":
        _draw_basketball(d, c, c, r, fg, accent, max(2, size // 28))
    elif kind == "star":
        d.polygon(_scale_pts(_star_poly(5, 0.44), c, c, r), fill=srgb_u8(fg, 255))
    elif kind == "hex":
        d.polygon(_scale_pts(_reg_poly(6), c, c, r), fill=srgb_u8(fg, 255))
        d.polygon(_scale_pts(_reg_poly(6), c, c, r * 0.5), fill=srgb_u8(accent, 255))
    elif kind == "ring":
        d.ellipse([c - r, c - r, c + r, c + r], outline=srgb_u8(fg, 255), width=max(3, size // 8))
        d.ellipse([c - r * 0.32, c - r * 0.32, c + r * 0.32, c + r * 0.32], fill=srgb_u8(accent, 255))
    elif kind == "sun":
        d.polygon(_scale_pts(_star_poly(12, 0.64), c, c, r), fill=srgb_u8(fg, 255))
        d.ellipse([c - r * 0.45, c - r * 0.45, c + r * 0.45, c + r * 0.45], fill=srgb_u8(accent, 255))
    else:
        for role, pts in _ICON_POLYS.get(kind, _ICON_POLYS["diamond"]):
            d.polygon(_scale_pts(pts, c, c, r), fill=srgb_u8(accent if role == "poly2" else fg, 255))
    return im


def draw_emblem(shape: str, motif: str, size: int, fill, outline, *, letter: str = "T", outline2=None) -> Image.Image:
    S = size * SS
    im, c, R = Image.new("RGBA", (S, S), (0, 0, 0, 0)), S / 2.0, S * 0.44
    if motif == "sunburst_ball":
        # Phoenix Suns-style 3D-textured chest graphic: golden/orange flare burst + full basketball with dark seams!
        d = ImageDraw.Draw(im)
        rays = _scale_pts(_star_poly(12, 0.58), c, c, R * 1.05)
        d.polygon(rays, fill=srgb_u8(outline, 255))
        rays_in = _scale_pts(_star_poly(12, 0.68, rot=-math.pi / 2 + math.pi / 12), c, c, R * 0.90)
        d.polygon(rays_in, fill=srgb_u8(fill, 255))
        seam_col = outline2 if outline2 is not None else DARK
        _draw_basketball(d, c, c, R * 0.64, fill, seam_col, max(3, S // 42))
        return im.resize((size, size), Image.LANCZOS)
    if motif == "ball_orange":
        d = ImageDraw.Draw(im)
        seam_col = outline2 if outline2 is not None else DARK
        d.ellipse([c - R * 0.84, c - R * 0.84, c + R * 0.84, c + R * 0.84], fill=srgb_u8(outline, 255))
        _draw_basketball(d, c, c, R * 0.74, fill, seam_col, max(3, S // 38))
        return im.resize((size, size), Image.LANCZOS)
    _draw_badge(im, shape, c, c, R, [(1.0, outline2), (0.92, outline), (0.82, fill)] if outline2 is not None else [(1.0, outline), (0.86, fill)])
    ink = pick_ink(fill, outline, LIGHT, DARK)
    if motif == "letter":
        paste_fit(im, text_img(letter[:1].upper(), int(R * 1.15), ink), R * 0.95, R * 0.95, c, c)
    else:
        composite_centered(im, draw_icon(motif, int(R * 1.1), ink, fill), c, c)
    return im.resize((size, size), Image.LANCZOS)


def _bg_pattern(im_size, mask: Image.Image, rng, fg, alpha: int = 85) -> Image.Image:
    S, lay = im_size[0], Image.new("RGBA", im_size, (0, 0, 0, 0))
    d, pat, col = ImageDraw.Draw(lay), str(rng.choice(["stripes", "diag", "half", "rays"])), srgb_u8(fg, alpha)
    if pat == "stripes":
        for x in range(0, S, (S // 10) * 2):
            d.rectangle([x, 0, x + S // 10, S], fill=col)
    elif pat == "diag":
        step = S // 9
        for k in range(-S, 2 * S, step * 2):
            d.polygon([(k, 0), (k + step, 0), (k + step - S, S), (k - S, S)], fill=col)
    elif pat == "half":
        d.rectangle([S // 2, 0, S, S], fill=col)
    else:
        c = S / 2.0
        for i in range(0, 12, 2):
            a0, a1 = 2 * math.pi * i / 12, 2 * math.pi * (i + 1) / 12
            d.polygon([(c, c), (c + S * math.cos(a0), c + S * math.sin(a0)), (c + S * math.cos(a1), c + S * math.sin(a1))], fill=col)
    out = Image.new("RGBA", im_size, (0, 0, 0, 0))
    clip_put(out, lay, mask)
    return out


def team_logo(rng, identity: dict, size: int = 512, family: str | None = None) -> Image.Image:
    """Generate an RGBA `size x size` fictional team emblem across all 11 visual families."""
    fam, S = family or str(rng.choice(FAMILIES)), size * SS
    p, s, lt, dk = team_palette(identity)
    im, c, R = Image.new("RGBA", (S, S), (0, 0, 0, 0)), S / 2.0, S * (0.45 if fam in ("roundel", "shield", "polybadge", "split", "ribbon", "burst", "stack") else 0.44)
    if fam == "roundel":
        _draw_badge(im, "circle", c, c, R, [(1.0, lt), (0.94, p), (0.64, lt), (0.58, dk)])
        ink_ring = pick_ink(p, lt, s, dk)
        paste_fit(im, warp_arch(text_img(identity["city"].upper(), int(R * 0.22), ink_ring, spacing=0.08), 115), R * 1.45, R * 0.42, c, c - R * 0.63)
        paste_fit(im, warp_arch(text_img(identity["nickname"].upper(), int(R * 0.21), ink_ring, spacing=0.08), 110, valley=True), R * 1.45, R * 0.42, c, c + R * 0.64)
        if rng.random() < 0.55:
            composite_centered(im, draw_icon(str(rng.choice(TEAM_ICONS)), int(R * 0.92), s, p), c, c)
        else:
            _draw_basketball(ImageDraw.Draw(im), c, c, R * 0.46, s, dk, max(3, S // 110))
    elif fam == "monogram":
        if rng.random() < 0.65:
            _draw_badge(im, str(rng.choice(["circle", "hex", "diamond", "shield"])), c, c, R, [(1.0, lt), (0.93, p), (0.85, dk)])
            txt_col, out_col = s, lt
        else:
            txt_col, out_col = p, lt
        t = text_img(identity["abbr"][:int(rng.choice([2, 3]))], int(R * 0.95), txt_col, outline=out_col, ow=0.09, outline2=dk, ow2=0.06, spacing=-0.04)
        paste_fit(im, shear_italic(t, 0.16) if rng.random() < 0.45 else t, R * 1.42, R * 1.10, c, c)
    elif fam == "ballmotion":
        d = ImageDraw.Draw(im)
        for i in range(4):
            y = c - R * 0.42 + i * R * 0.28
            d.polygon([(c - R * 0.95, y), (c + R * 0.1, y - R * 0.14), (c + R * 0.1, y + R * 0.04), (c - R * 0.72, y + R * 0.12)], fill=srgb_u8(p if i % 2 == 0 else s, 255))
        _draw_basketball(d, c + R * 0.22, c - R * 0.08, R * 0.48, p, dk, max(3, S // 110))
        paste_fit(im, shear_italic(text_img(identity["nickname"].upper(), int(R * 0.40), lt, outline=dk, ow=0.11), 0.18), R * 1.72, R * 0.44, c, c + R * 0.48)
    elif fam == "icon":
        paste_fit(im, keyline(draw_icon(str(rng.choice(TEAM_ICONS)), int(R * 1.6), p, s), max(4, S // 64), lt), R * 1.78, R * 1.78, c, c)
    elif fam == "script":
        paste_fit(im, shear_italic(text_img(identity["nickname"].upper(), int(R * 0.56), p, outline=lt, ow=0.09, outline2=dk, ow2=0.05), 0.20), R * 1.82, R * 0.78, c, c - R * 0.08)
        ImageDraw.Draw(im).polygon([(c - R * 0.78, c + R * 0.34), (c + R * 0.85, c + R * 0.22), (c + R * 0.65, c + R * 0.44), (c - R * 0.85, c + R * 0.46)],
                                   fill=srgb_u8(s, 255), outline=srgb_u8(dk, 255), width=max(2, S // 180))
    else:  # shield, polybadge, split, ribbon, burst, stack
        shape = {"shield": "shield", "polybadge": str(rng.choice(["hex", "oct", "pent", "diamond", "crest"])),
                 "split": str(rng.choice(["shield", "circle", "hex"])), "ribbon": str(rng.choice(["circle", "shield", "crest"])),
                 "burst": "burst", "stack": str(rng.choice(["crest", "hex", "shield"]))}[fam]
        mask = _draw_badge(im, shape, c, c, R, [(1.0, lt), (0.93, dk), (0.86, p)])
        if fam == "split":
            lay = Image.new("RGBA", (S, S), (0, 0, 0, 0))
            ImageDraw.Draw(lay).polygon([(0, S), (S, 0), (S, S)], fill=srgb_u8(s, 255))
            clip_put(im, lay, mask)
        elif rng.random() < 0.7:
            im.alpha_composite(_bg_pattern((S, S), mask, rng, s, alpha=70))
        ink = pick_ink(p, lt, s, dk)
        if fam == "ribbon":
            composite_centered(im, draw_icon(str(rng.choice(TEAM_ICONS)), int(R * 0.72), s, dk), c, c - R * 0.24)
            bh = R * 0.34
            ImageDraw.Draw(im).rectangle([c - R * 0.96, c + R * 0.08, c + R * 0.96, c + R * 0.08 + bh], fill=srgb_u8(s, 255), outline=srgb_u8(dk, 255), width=max(3, S // 140))
            paste_fit(im, text_img(identity["nickname"].upper(), int(bh * 0.8), pick_ink(s, dk, lt)), R * 1.72, bh * 0.78, c, c + R * 0.08 + bh / 2)
        elif fam == "stack":
            paste_fit(im, text_img(identity["city"].upper(), int(R * 0.32), ink, outline=dk, ow=0.08), R * 1.35, R * 0.38, c, c - R * 0.28)
            paste_fit(im, text_img(identity["nickname"].upper(), int(R * 0.44), s, outline=dk, ow=0.09), R * 1.48, R * 0.48, c, c + R * 0.16)
        else:
            composite_centered(im, draw_icon(str(rng.choice(TEAM_ICONS)), int(R * 0.72), s, lt), c, c - R * 0.18)
            paste_fit(im, text_img(identity["abbr"] if fam in ("split", "burst") else identity["nickname"].upper(), int(R * 0.36), ink, outline=dk, ow=0.10), R * 1.38, R * 0.42, c, c + R * 0.42)
    return im.resize((size, size), Image.LANCZOS)


def wordmark(rng, text: str, primary, secondary, w: int = 1024, h: int = 256, style: str | None = None) -> Image.Image:
    W, H = w * SS, h * SS
    im = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    st = style or str(rng.choice(["outline", "double", "italic", "shadow", "pill", "arch", "swoosh"]))
    dk, txt = (mix_rgb(primary, (0, 0, 0), 0.78) if luminance(primary) > 0.04 else DARK), text.upper()
    if st == "pill":
        ImageDraw.Draw(im).rounded_rectangle([W * 0.04, H * 0.14, W * 0.96, H * 0.86], radius=H * 0.32,
                                             fill=srgb_u8(primary, 255), outline=srgb_u8(secondary, 255), width=max(4, H // 30))
        paste_fit(im, text_img(txt, int(H * 0.56), pick_ink(primary, secondary, LIGHT, DARK), spacing=0.06), W * 0.82, H * 0.58, W / 2, H / 2)
    else:
        kw = dict(outline=secondary, ow=0.08, **(dict(outline2=dk, ow2=0.06) if st == "double" else dict(shadow=dk, sh=(0.06, 0.07)) if st == "shadow" else {}))
        t = text_img(txt, int(H * 0.66), primary, spacing=0.04, **kw)
        t = shear_italic(t, 0.18) if st in ("italic", "swoosh") else (warp_arch(t, 36) if st == "arch" else t)
        paste_fit(im, t, W * 0.92, H * 0.80, W / 2, H * (0.46 if st == "swoosh" else 0.50))
        if st == "swoosh":
            ImageDraw.Draw(im).polygon([(W * 0.12, H * 0.84), (W * 0.90, H * 0.76), (W * 0.84, H * 0.90), (W * 0.08, H * 0.92)], fill=srgb_u8(secondary, 255))
    return im.resize((w, h), Image.LANCZOS)


def sponsor_logo(rng, w: int = 512, h: int = 128) -> Image.Image:
    hue = float(rng.random())
    bg = colorsys.hsv_to_rgb(hue, rng.uniform(0.55, 0.9), rng.uniform(0.22, 0.78)) if rng.random() < 0.72 else (DARK if rng.random() < 0.65 else LIGHT)
    fg = pick_ink(bg, LIGHT, DARK)
    ac = colorsys.hsv_to_rgb((hue + rng.uniform(0.18, 0.5)) % 1.0, 0.85, 0.92)
    ac = ac if pick_ink(bg, ac, min_contrast=2.4) == ac else fg
    im, name = Image.new("RGBA", (w, h), srgb_u8(bg, 255)), brand_name(rng)
    if rng.random() < 0.35:
        name = f"{name} {SPONSOR_KINDS[int(rng.integers(len(SPONSOR_KINDS)))]}"
    ic_kind = str(rng.choice(SPONSOR_ICONS))
    orange_ball = (0.90, 0.38, 0.09)
    use_orange_ball = (ic_kind == "ball" and rng.random() < 0.75
                       and pick_ink(bg, orange_ball, min_contrast=2.2) == orange_ball)
    ic_fg = orange_ball if use_orange_ball else ac
    ic = draw_icon(ic_kind, int(h * 0.70), ic_fg, DARK if ic_kind == "ball" else bg)
    t, gap = fit_box(text_img(name, int(h * 0.56), fg, spacing=0.05), w * 0.68, h * 0.66), int(h * 0.18)
    x0 = (w - (ic.width + gap + t.width)) / 2.0
    composite_centered(im, ic, x0 + ic.width / 2, h / 2)
    composite_centered(im, t, x0 + ic.width + gap + t.width / 2, h / 2)
    return im.convert("RGB")


def board_strip(rng, identity: dict | None = None, logo: Image.Image | None = None, w: int = 2048, h: int = 128, n: int = 4) -> Image.Image:
    strip, seg = Image.new("RGB", (w, h), (10, 10, 12)), w // n
    for i in range(n):
        if identity is not None and i == 0:
            p, s, lt, dk = team_palette(identity)
            panel = Image.new("RGBA", (seg, h), srgb_u8(p, 255))
            paste_fit(panel, text_img(identity["name"].upper(), int(h * 0.52), pick_ink(p, lt, s, dk), spacing=0.06), seg * 0.72, h * 0.64, seg * 0.54, h / 2)
            if logo is not None:
                paste_fit(panel, logo.convert("RGBA"), h * 0.82, h * 0.82, seg * 0.12, h / 2)
            tile = panel.convert("RGB")
        else:
            tile = sponsor_logo(rng, seg, h)
        strip.paste(tile, (i * seg, 0))
    return strip


def banner(rng, identity: dict, w: int = 256, h: int = 384, logo: Image.Image | None = None) -> Image.Image:
    p, s, lt, dk = team_palette(identity)
    bg = p if rng.random() < 0.7 else lt
    fg = pick_ink(bg, lt, s, dk)
    ac = s if pick_ink(bg, s, min_contrast=2.2) == s else fg
    im = Image.new("RGBA", (w, h), srgb_u8(bg, 255))
    ImageDraw.Draw(im).rectangle([8, 8, w - 9, h - 9], outline=srgb_u8(ac, 255), width=max(3, w // 48))
    if rng.random() < 0.35:
        paste_fit(im, text_img(str(int(rng.integers(1, 56))), int(h * 0.34), fg, outline=ac, ow=0.08), w * 0.76, h * 0.42, w / 2, h * 0.38)
        paste_fit(im, text_img(fake_word(rng, 2, max_len=8).upper(), int(h * 0.12), ac), w * 0.80, h * 0.16, w / 2, h * 0.74)
    else:
        yr, title = str(int(rng.integers(1962, 2026))), TITLE_KINDS[int(rng.integers(len(TITLE_KINDS)))]
        paste_fit(im, text_img(yr, int(h * 0.22), fg), w * 0.78, h * 0.24, w / 2, h * 0.22)
        if logo is not None:
            paste_fit(im, logo.convert("RGBA"), w * 0.46, w * 0.46, w / 2, h * 0.52)
        paste_fit(im, text_img(title, int(h * 0.09), ac), w * 0.82, h * 0.14, w / 2, h * 0.82)
    return im.convert("RGB")


def banner_row(rng, identity: dict, n: int = 6, w: int = 1024, h: int = 256, logo: Image.Image | None = None) -> Image.Image:
    row, seg = Image.new("RGB", (w, h), (30, 30, 34)), w // n
    for i in range(n):
        row.paste(banner(rng, identity, seg, h, logo=logo), (i * seg, 0))
    return row


def dress_floor(rng, img: Image.Image, extent, court, style: dict, identity: dict, logo: Image.Image, outdoor: bool = False) -> dict:
    ppm, margin_m = img.size[0] / extent[0], (extent[0] - court.length) / 2.0
    canvas = CourtCanvas(court, px_per_m=ppm, margin_m=margin_m)
    # Match real NBA oversized center-court logos (up to ~3.0x center circle radius, often covering center-circle lines!)
    dia = float(rng.uniform(2.3, 3.1) if (not outdoor and rng.random() < 0.30) else rng.uniform(1.6, 2.3)) * court.center_circle_radius
    canvas.paste_logo(img, logo, diameter_m=dia, alpha=float(rng.uniform(0.70, 0.90) if outdoor else rng.uniform(0.84, 0.95)), style=style)
    out = dict(center_logo=True, diameter_m=round(dia, 2))
    if not outdoor and rng.random() < 0.75:
        p, s, lt, dk = team_palette(identity)
        ink = pick_ink(style.get("apron") or style.get("base") or (0.8, 0.6, 0.4), lt, s, p, dk)
        wm = fit_box(wordmark(rng, identity["city"] if rng.random() < 0.55 else identity["nickname"], ink, dk, w=1024, h=200),
                     int(court.width * ppm * 0.74), int(margin_m * ppm * 0.58))
        for side in (-1, 1):
            composite_centered(img, wm.rotate(90 if side < 0 else -90, expand=True), *canvas.to_px((side * (court.length / 2 + margin_m * 0.52), 0)))
        out["baseline_wordmark"] = True
    return out


def make_teams(rng, team_colors, home_idx: int, assets_dir: str, size: int = 512):
    fams, teams, imgs = list(rng.choice(FAMILIES, 2, replace=False)), [], []
    for i, (prim, sec) in enumerate(team_colors):
        idt = team_identity(rng, prim, sec)
        im = team_logo(rng, idt, size=size, family=str(fams[i]))
        path = os.path.join(assets_dir, f"logo_team_{i}.png")
        im.save(path, compress_level=1)
        idt.update(team=i, home=(i == home_idx), logo_family=str(fams[i]), logo=path)
        teams.append(idt)
        imgs.append(im)
    return teams, imgs
