"""Contact sheets for sim2rim/logos.py (fictional team logos, wordmarks, sponsor boards, banners, court logos).

    .venv/bin/python tools/asset_sheet_logos.py [--out out/_dev/assets_logos] [--seed 0] [--builtin-font]

Writes sheet_logos.jpg, sheet_families.jpg, sheet_wordmarks.jpg, sheet_boards.jpg, sheet_banners.jpg, sheet_courts.jpg.
--builtin-font forces PIL's built-in face (what the cloud containers have) and adds a _builtin suffix.
"""

import argparse
import os
import sys
import time

import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sim2rim.assets import gfx
from sim2rim.assets import logos as lg
from sim2rim.assets import textures as tx
from sim2rim.core.court import get_court
from sim2rim.pipeline import TEAM_COLORS

BGS = [(120, 120, 124), (196, 148, 92), (238, 238, 236), (24, 26, 32)]  # grey, wood, white, dark


def label(d, xy, txt, fill=(255, 255, 255)):
    d.text(xy, txt, font=gfx.load_font(13), fill=fill)


def sheet_logos(seed, out, sfx):
    cell, cols, rows = 256, 8, 5
    img = Image.new("RGB", (cols * cell, rows * (cell + 64 + 18)), (60, 60, 64))
    d = ImageDraw.Draw(img)
    fams = list(lg.FAMILIES)
    t0 = time.time()
    for i in range(cols * rows):
        rng = np.random.default_rng([seed, 1, i])
        prim, sec = TEAM_COLORS[i % len(TEAM_COLORS)]
        idt = lg.team_identity(rng, prim, sec)
        fam = fams[i % len(fams)]
        logo = lg.team_logo(rng, idt, 512, family=fam)
        x, y = (i % cols) * cell, (i // cols) * (cell + 82)
        bg = BGS[(i // cols + i) % len(BGS)]
        d.rectangle([x, y, x + cell - 1, y + cell + 64 - 1], fill=bg)
        img.paste(logo.resize((cell - 16, cell - 16), Image.LANCZOS), (x + 8, y + 8), logo.resize((cell - 16, cell - 16), Image.LANCZOS))
        small = logo.resize((64, 64), Image.LANCZOS)
        img.paste(small, (x + 8, y + cell), small)
        s32 = logo.resize((32, 32), Image.LANCZOS)
        img.paste(s32, (x + 84, y + cell + 16), s32)
        label(d, (x + 124, y + cell + 6), idt["abbr"], (255, 255, 255) if sum(bg) < 400 else (0, 0, 0))
        label(d, (x + 4, y + cell + 66), f"{fam}: {idt['name']}"[:38])
    print(f"logos: {(time.time() - t0) / (cols * rows) * 1000:.0f} ms each")
    img.save(os.path.join(out, f"sheet_logos{sfx}.jpg"), quality=90)


def sheet_families(seed, out, sfx):
    """Every family x 6 seeds, to check within-family variety."""
    fams = list(lg.FAMILIES)
    cell, n = 170, 8
    img = Image.new("RGB", (n * cell + 90, len(fams) * cell), (110, 110, 114))
    d = ImageDraw.Draw(img)
    for r, fam in enumerate(fams):
        label(d, (4, r * cell + cell // 2), fam)
        for k in range(n):
            rng = np.random.default_rng([seed, 2, r, k])
            prim, sec = TEAM_COLORS[(r * 5 + k) % len(TEAM_COLORS)]
            idt = lg.team_identity(rng, prim, sec)
            logo = lg.team_logo(rng, idt, 256, family=fam).resize((cell - 10, cell - 10), Image.LANCZOS)
            img.paste(logo, (90 + k * cell + 5, r * cell + 5), logo)
    img.save(os.path.join(out, f"sheet_families{sfx}.jpg"), quality=90)


def sheet_wordmarks(seed, out, sfx):
    cols, rows, cw, ch = 4, 6, 512, 128
    img = Image.new("RGB", (cols * cw, rows * (ch + 16)), (60, 60, 64))
    d = ImageDraw.Draw(img)
    t0 = time.time()
    for i in range(cols * rows):
        rng = np.random.default_rng([seed, 3, i])
        prim, sec = TEAM_COLORS[i % len(TEAM_COLORS)]
        idt = lg.team_identity(rng, prim, sec)
        p, s, light, dark = gfx.team_palette(idt)
        style = ("outline", "double", "italic", "shadow", "pill", "arch", "swoosh")[i % 7]
        text = idt["name"].upper() if style == "stacked" and i % 2 == 0 else idt["nickname"].upper()
        mode = i % 3
        if mode == 0:
            bg, col, outl = (238, 238, 236), p, gfx.pick_ink(p, s, light)
        elif mode == 1:
            bg, col, outl = tuple(int(v * 255) for v in p), gfx.pick_ink(p, light, s), gfx.pick_ink(gfx.pick_ink(p, light, s), dark, s)
        else:
            bg, col, outl = (196, 148, 92), p, light
        wm = lg.wordmark(rng, text, col, outl, w=cw, h=ch, style=style)
        x, y = (i % cols) * cw, (i // cols) * (ch + 16)
        d.rectangle([x, y, x + cw - 2, y + ch - 1], fill=bg)
        img.paste(wm, (x, y), wm)
        label(d, (x + 4, y + ch), style)
    print(f"wordmarks: {(time.time() - t0) / (cols * rows) * 1000:.0f} ms each")
    img.save(os.path.join(out, f"sheet_wordmarks{sfx}.jpg"), quality=90)


def sheet_boards(seed, out, sfx):
    n = 7
    img = Image.new("RGB", (2048, n * 140), (30, 30, 30))
    t0 = time.time()
    for i in range(n):
        rng = np.random.default_rng([seed, 4, i])
        idt = logo = None
        if i >= 4:
            idt = lg.team_identity(rng, *TEAM_COLORS[i % len(TEAM_COLORS)])
            logo = lg.team_logo(rng, idt, 256)
        strip = lg.board_strip(rng, identity=idt, logo=logo)
        assert strip.size == (2048, 128) and strip.mode == "RGB"
        img.paste(strip, (0, i * 140))
    print(f"board strips: {(time.time() - t0) / n * 1000:.0f} ms each")
    img.save(os.path.join(out, f"sheet_boards{sfx}.jpg"), quality=90)
    # single panels of every layout, larger
    img = Image.new("RGB", (4 * 520, 5 * 136), (30, 30, 30))
    for r in range(5):
        for k in range(4):
            rng = np.random.default_rng([seed, 5, r, k])
            w = [512, 400, 300, 512][k]
            img.paste(lg.sponsor_logo(rng, w, 128), (k * 520, r * 136))
    img.save(os.path.join(out, f"sheet_sponsors{sfx}.jpg"), quality=90)


def sheet_banners(seed, out, sfx):
    img = Image.new("RGB", (8 * 256 + 0, 384 + 20 + 384), (90, 90, 90))
    t0 = time.time()
    for i in range(8):
        rng = np.random.default_rng([seed, 6, i])
        idt = lg.team_identity(rng, *TEAM_COLORS[(i * 5) % len(TEAM_COLORS)])
        logo = lg.team_logo(rng, idt, 256)
        img.paste(lg.banner(rng, idt, 256, 384, logo=logo), (i * 256, 0))
    print(f"banners: {(time.time() - t0) / 8 * 1000:.0f} ms each (incl. logo)")
    rng = np.random.default_rng([seed, 7])
    idt = lg.team_identity(rng, *TEAM_COLORS[1])
    logo = lg.team_logo(rng, idt, 256)
    row = lg.banner_row(rng, idt, n=6, h=384, logo=logo)
    img.paste(row, (0, 404))
    img.save(os.path.join(out, f"sheet_banners{sfx}.jpg"), quality=90)


def sheet_courts(seed, out, sfx):
    court = get_court("nba")
    tiles = []
    styles = [
        {
            "surface": "wood",
            "base": (0.80, 0.58, 0.36),
            "paint": (0.05, 0.20, 0.55),
            "paint_center": False,
            "apron": (0.05, 0.20, 0.55),
            "baseline_text": "X",
            "line": (0.97, 0.97, 0.97),
        },
        {
            "surface": "wood",
            "base": (0.88, 0.72, 0.52),
            "paint": (0.55, 0.05, 0.10),
            "paint_center": True,
            "apron": None,
            "baseline_text": "X",
            "line": (0.97, 0.97, 0.97),
        },
        {
            "surface": "wood",
            "base": (0.55, 0.33, 0.18),
            "paint": None,
            "apron": (0.95, 0.80, 0.10),
            "baseline_text": "X",
            "line": (0.97, 0.97, 0.97),
        },
        {"surface": "asphalt", "line": (0.95, 0.95, 0.95), "paint": (0.1, 0.4, 0.3)},
    ]
    for i, style in enumerate(styles):
        rng = np.random.default_rng([seed, 8, i])
        prim, sec = TEAM_COLORS[[1, 7, 8, 5][i]]
        idt = lg.team_identity(rng, prim, sec)
        logo = lg.team_logo(rng, idt, 512)
        img, extent = tx.court_texture(court, rng, dict(style, logo_text=None, baseline_text=None), px_per_m=80)
        t0 = time.time()
        lg.dress_floor(rng, img, extent, court, style, idt, logo)
        print(f"dress_floor: {(time.time() - t0) * 1000:.0f} ms")
        tiles.append(img)
        # zoom on the centre
        w, h = img.size
        tiles.append(img.crop((w // 2 - 480, h // 2 - 360, w // 2 + 480, h // 2 + 360)))
    tiles[0].size[0]
    for k in range(0, len(tiles), 2):
        full, zoom = tiles[k], tiles[k + 1]
        sheet = Image.new("RGB", (1400 + 960, 720), (20, 20, 20))
        f = full.resize((1400, int(full.size[1] * 1400 / full.size[0])), Image.LANCZOS)
        sheet.paste(f, (0, (720 - f.size[1]) // 2))
        sheet.paste(zoom, (1400, 0))
        sheet.save(os.path.join(out, f"sheet_court_{k // 2}{sfx}.jpg"), quality=88)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="out/_dev/assets_logos")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--builtin-font", action="store_true")
    ap.add_argument("--only", default="")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    sfx = ""
    if a.builtin_font:
        gfx.load_font = tx.font = lambda size: ImageFont.load_default(size)  # same fallback as the cloud containers
        sfx = "_builtin"
    for name, fn in [
        ("logos", sheet_logos),
        ("families", sheet_families),
        ("wordmarks", sheet_wordmarks),
        ("boards", sheet_boards),
        ("banners", sheet_banners),
        ("courts", sheet_courts),
    ]:
        if a.only and name not in a.only.split(","):
            continue
        fn(a.seed, a.out, sfx)
    print("sheets written to", a.out)


if __name__ == "__main__":
    main()
