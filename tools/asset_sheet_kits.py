"""Contact sheet of the 2D kit decals (sim2rim.kits): several fictional teams x players, on the shirt colour.

Usage: .venv/bin/python tools/asset_sheet_kits.py [out.jpg] [n_seeds] [--fallback-font]
Each row is one team: front decals, back decals, shorts mark; the last row shows referee patches.
"""

import os
import sys

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from sim2rim.assets import gfx, kits
from sim2rim.assets import textures as tx
from sim2rim.pipeline import TEAM_COLORS

args = [a for a in sys.argv[1:] if not a.startswith("--")]
out = args[0] if args else "out/_dev/assets_kits/sheet_decals.jpg"
n_seeds = int(args[1]) if len(args) > 1 else 5
if "--fallback-font" in sys.argv:  # what a container without TTF fonts gets
    from PIL import ImageFont

    gfx.load_font = kits.load_font = tx.font = lambda size: ImageFont.load_default(size)

CELL, NUMS = 150, [14, 7, 23, 0]
rows = []
for seed in range(n_seeds):
    rng = np.random.default_rng([seed, 995])
    ti = np.random.default_rng(seed).choice(len(TEAM_COLORS), 2, replace=False)
    home, away = TEAM_COLORS[ti[0]], TEAM_COLORS[ti[1]]
    team_kits = [{"body": (0.96, 0.96, 0.95), "trim": home[0], "number": home[0]}, {"body": away[0], "trim": away[1], "number": away[1]}]
    prev = None
    for kit in team_kits:
        des = kits.team_design(rng, kit, avoid=prev)
        prev = des
        cells = []
        for j, n in enumerate(NUMS[:3]):
            cells.append(kits.front_decal(n, des))
        for j, n in enumerate(NUMS):
            cells.append(kits.back_decal(n, kits.player_name(np.random.default_rng([seed, 996, j])), des))
        sd = kits.shorts_decal(NUMS[0], des)
        cells.append(sd if sd is not None else Image.new("RGBA", kits.SHORTS_PX, (0, 0, 0, 0)))
        label = f"s{seed} {des['identity']['name']} {des['identity']['nickname']} | {des['lettering_name']} | {des['chest']} | shorts:{des['shorts_mark']}"
        rows.append((kit["body"], kit["trim"], cells, label))
rr = np.random.default_rng(7)
rows.append(((0.5, 0.5, 0.52), (0.05, 0.05, 0.05), [kits.referee_patch(rr) for _ in range(8)], "referee patches"))

W = CELL * 8 + 8
sheet = Image.new("RGB", (W, len(rows) * (CELL + 18) + 4), (30, 30, 34))
d = ImageDraw.Draw(sheet)
f = tx.font(12)
for i, (body, trim, cells, label) in enumerate(rows):
    y = 4 + i * (CELL + 18)
    for j, c in enumerate(cells):
        bg = Image.new("RGBA", (CELL, CELL), gfx.srgb_u8(body) + (255,))
        if j % 4 == 3:  # every 4th cell on the trim colour (chest band / yoke case)
            bg = Image.new("RGBA", (CELL, CELL), gfx.srgb_u8(trim) + (255,))
        k = min((CELL - 6) / c.size[0], (CELL - 6) / c.size[1])
        cc = c.resize((max(1, int(c.size[0] * k)), max(1, int(c.size[1] * k))), Image.LANCZOS)
        bg.alpha_composite(cc, ((CELL - cc.size[0]) // 2, (CELL - cc.size[1]) // 2))
        sheet.paste(bg.convert("RGB"), (4 + j * CELL, y))
    d.text((6, y + CELL + 2), label, font=f, fill=(220, 220, 220))
os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
sheet.save(out, quality=92)
print("wrote", out, sheet.size)
