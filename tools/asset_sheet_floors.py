"""Floor surface look-dev sheets (no Blender):  .venv/bin/python tools/asset_sheet_floors.py [--pipeline]

Writes to out/_dev/assets_floors/ :
  closeup_<group>.png   1:1 crops (4 x 3 m at 100 px/m) of every surface type, final texture (paint, lines, wear),
                        crop placed on the lane / baseline corner so the 5 cm lines give the scale
  courts_indoor.png / courts_outdoor.png   12 full court textures each across seeds (same picker + court_texture +
                        finish_floor as pipeline.randomize_scene)
  rough_sample.png      a few roughness maps
  pipeline_floors.png   (--pipeline) assets/floor.png written by pipeline.prepare_clip for seeds x environments
and prints timings, a determinism check and the line-vs-floor luminance contrast per floor.
"""

import hashlib
import os
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from sim2rim.assets import floors
from sim2rim.assets import textures as tx
from sim2rim.core.court import get_court
from sim2rim.pipeline import TEAM_COLORS

OUT = os.path.join(os.path.dirname(__file__), "..", "out", "_dev", "assets_floors")


def pipeline_style(env_type, rng):
    """Copy of the style block in pipeline.randomize_scene (same draws)."""
    if env_type == "outdoor":
        return {
            "surface": "asphalt" if rng.random() < 0.6 else "sport_tile",
            "base": tuple(rng.uniform([0.25, 0.25, 0.27], [0.4, 0.4, 0.42])) if rng.random() < 0.6 else tuple(rng.uniform(0.1, 0.6, 3)),
            "line": (0.95, 0.95, 0.95) if rng.random() < 0.8 else (0.95, 0.85, 0.2),
            "paint": tuple(rng.uniform(0.1, 0.7, 3)) if rng.random() < 0.6 else None,
            "paint_alpha": 0.85,
        }
    tone = rng.choice(["maple", "maple", "honey", "light", "dark", "gray"])
    base = {
        "maple": (0.80, 0.58, 0.36),
        "honey": (0.76, 0.48, 0.24),
        "light": (0.88, 0.72, 0.52),
        "dark": (0.55, 0.33, 0.18),
        "gray": (0.55, 0.53, 0.50),
    }[tone]
    prim, sec = TEAM_COLORS[int(rng.integers(len(TEAM_COLORS)))]
    return {
        "surface": "wood",
        "base": tuple(np.clip(np.array(base) * rng.uniform(0.9, 1.08), 0, 1)),
        "wood_var": float(rng.uniform(0.04, 0.10)),
        "line": (0.97, 0.97, 0.97) if rng.random() < 0.8 else (0.08, 0.08, 0.08),
        "paint": prim if rng.random() < 0.7 else None,
        "paint_alpha": float(rng.uniform(0.75, 0.95)),
        "paint_center": bool(rng.random() < 0.5),
        "three_paint": prim if rng.random() < 0.12 else None,
        "apron": prim if rng.random() < 0.5 else (sec if rng.random() < 0.5 else None),
        "apron_alpha": float(rng.uniform(0.6, 0.95)),
        "logo_text": None,
        "baseline_text": None,
        "logo_color": sec if np.mean(sec) < 0.6 else prim,
    }


def make_floor(seed, env_type, court="nba", ppm=None, force=None, plain=False):
    """-> (PIL image, style, info, timings dict)"""
    rng = np.random.default_rng(seed)
    c = get_court(court)
    style = pipeline_style(env_type, rng)
    if plain:
        style.update(paint=None, apron=None, three_paint=None)
    fr = np.random.default_rng([int(seed), 994])
    style.update(floors.pick_floor_style(env_type, style, fr, force=force))
    ppm = ppm or int(rng.choice([80, 100, 120]))
    t0 = time.perf_counter()
    floors.base_surface(c, np.random.default_rng(seed + 7), dict(style), px_per_m=ppm)
    t_base = time.perf_counter() - t0
    t0 = time.perf_counter()
    img, _extent, floor_base = tx.court_texture(c, rng, style, px_per_m=ppm, return_base=True)
    t_court = time.perf_counter() - t0
    painted = img.copy()
    t0 = time.perf_counter()
    img, info = floors.finish_floor(img, c, style, fr, None, floor_base=floor_base)
    t_fin = time.perf_counter() - t0
    return img, style, info, {"base": t_base, "court": t_court, "finish": t_fin, "ppm": ppm, "size": img.size, "c": c, "painted": painted}


def line_contrast(img, c, style, ppm, margin=2.0):
    """Min |luminance(line) - luminance(floor next to it)| over sample points on the court lines (final texture)."""
    a = np.asarray(img, np.float32) / 255.0
    lum = 0.2126 * a[..., 0] + 0.7152 * a[..., 1] + 0.0722 * a[..., 2]
    tw, th = c.length + 2 * margin, c.width + 2 * margin
    L, W = c.length / 2, c.width / 2
    off = round(0.12 * ppm)
    r = max(1, int(0.015 * ppm))
    out = []

    def patch(x, y):
        px, py = int((x + tw / 2) * ppm), int((th / 2 - y) * ppm)
        return float(np.median(lum[py - r : py + r + 1, px - r : px + r + 1]))

    def nb(x, y, dx, dy):
        px, py = int((x + tw / 2) * ppm), int((th / 2 - y) * ppm)
        return float(np.median(lum[py + dy * off - 3 : py + dy * off + 4, px + dx * off - 3 : px + dx * off + 4]))

    for t in np.linspace(-0.92, 0.92, 9):
        for x, y, dx, dy in (
            (t * L, W, 0, 1),
            (t * L, -W, 0, -1),
            (L, t * W, -1, 0),
            (-L, t * W, 1, 0),
            (0, t * W, 1, 0),
            (0, t * W, -1, 0),
            (t * L, W, 0, -1),
            (L, t * W, 1, 0),
        ):
            out.append(abs(patch(x, y) - nb(x, y, dx, dy)))
    out = np.array(out)
    return float(np.percentile(out, 10)), float(np.median(out))


def label(im, text):
    d = ImageDraw.Draw(im)
    f = tx.font(15)
    tb = d.textbbox((0, 0), text, font=f)
    d.rectangle([0, 0, tb[2] + 8, tb[3] + 6], fill=(0, 0, 0))
    d.text((4, 2), text, font=f, fill=(255, 255, 0))
    return im


def sheet(tiles, cols, path):
    w, h = tiles[0].size
    rows = (len(tiles) + cols - 1) // cols
    im = Image.new("RGB", (w * cols + 4 * (cols - 1), h * rows + 4 * (rows - 1)), (255, 0, 255))
    for i, t in enumerate(tiles):
        im.paste(t, ((i % cols) * (w + 4), (i // cols) * (h + 4)))
    im.save(path)
    print("wrote", os.path.relpath(path))


CLOSEUPS = {
    "wood_a": [
        ("gym", {"surface": "wood", "pattern": "strip", "species": "maple", "plank_m": 0.057, "stain": None}),
        ("gym", {"surface": "wood", "pattern": "strip", "species": "honey", "plank_m": 0.083, "stain": None}),
        ("gym", {"surface": "wood", "pattern": "wide", "species": "light_ash", "stain": None}),
        ("arena", {"surface": "wood", "pattern": "parquet_panels", "species": "maple", "stain": None, "panel_m": 0.46, "panel_strips": 8}),
        ("arena", {"surface": "wood", "pattern": "parquet_panels", "species": "amber", "stain": None, "panel_m": 1.52, "panel_strips": 26}),
        ("arena", {"surface": "wood", "pattern": "herringbone", "species": "blonde", "stain": None}),
        ("arena", {"surface": "wood", "pattern": "strip", "species": "walnut", "stain": None}),
        ("gym", {"surface": "wood", "pattern": "strip", "species": "grey_wash", "stain": None}),
        ("arena", {"surface": "wood", "pattern": "strip", "species": "espresso", "stain": None}),
    ],
    "wood_b": [
        ("arena", {"surface": "wood", "pattern": "strip", "species": "maple", "stain": "arc_dark"}),
        ("arena", {"surface": "wood", "pattern": "strip", "species": "blonde", "stain": "arc_light"}),
        ("arena", {"surface": "wood", "pattern": "strip", "species": "honey", "stain": "key_dark"}),
        ("arena", {"surface": "wood", "pattern": "parquet_panels", "species": "maple", "stain": "court_light"}),
        ("gym", {"surface": "wood", "pattern": "strip", "species": "red_oak", "stain": None, "wear": 0.9}),
        ("practice", {"surface": "wood", "pattern": "strip", "species": "maple", "stain": None, "wear": 1.0}),
        ("gym", {"surface": "synthetic"}),
        ("practice", {"surface": "synthetic", "wear": 0.8}),
        ("gym", {"surface": "synthetic"}),
    ],
    "outdoor": [
        ("outdoor", {"surface": "asphalt", "age": 0.3}),
        ("outdoor", {"surface": "asphalt", "age": 0.95, "wear": 0.9}),
        ("outdoor", {"surface": "concrete", "age": 0.5, "coat_color": None}),
        ("outdoor", {"surface": "concrete", "age": 0.8, "coat_color": (0.15, 0.35, 0.6)}),
        ("outdoor", {"surface": "acrylic", "age": 0.2}),
        ("outdoor", {"surface": "acrylic", "age": 0.9, "wear": 0.9}),
        ("outdoor", {"surface": "sport_tile", "age": 0.2}),
        ("outdoor", {"surface": "sport_tile", "age": 0.7}),
        ("outdoor", {"surface": "asphalt", "age": 0.6}),
    ],
}


def closeups():
    for group, items in CLOSEUPS.items():
        tiles = []
        for i, (env, force) in enumerate(items):
            seed = 100 + i + 17 * len(group)
            img, style, _info, t = make_floor(seed, env, ppm=100, force=force)
            c, ppm = t["c"], 100
            tw, th = c.length + 4.0, c.width + 4.0
            # 4 x 3 m window on the right lane corner: baseline, lane line, key paint, a bit of apron
            x0 = int((c.length / 2 - 3.3 + tw / 2) * ppm)
            y0 = int((th / 2 - (c.lane_width / 2 + 1.4)) * ppm)
            crop = img.crop((x0, y0, x0 + 400, y0 + 300))
            name = f"{style['surface']}"
            for k in ("species", "pattern", "stain"):
                if style.get(k):
                    name += f" {style[k]}"
            if style.get("plank_m"):
                name += f" {style['plank_m'] * 1000:.0f}mm"
            name += f" w{style['wear']:.1f}"
            tiles.append(label(crop, name))
        sheet(tiles, 3, os.path.join(OUT, f"closeup_{group}.png"))


def courts():
    stats = []
    roughs = []
    for env_group, envs in (("indoor", ["arena", "gym", "practice"]), ("outdoor", ["outdoor"])):
        tiles = []
        for i in range(12):
            seed = 1000 + i * 37 + (500 if env_group == "outdoor" else 0)
            env = envs[i % len(envs)]
            court = ["nba", "fiba", "ncaa", "wnba"][i % 4]
            force = {"surface": "concrete"} if (env_group == "outdoor" and i >= 10) else None  # make sure concrete shows up
            img, style, info, t = make_floor(seed, env, court=court, force=force)
            lo, med = line_contrast(img, t["c"], style, t["ppm"])
            desc = " ".join(str(style.get(k)) for k in ("surface", "species", "pattern", "stain") if style.get(k))
            stats.append((env, seed, desc, t["size"], t["base"], t["court"], t["finish"], lo, med))
            th = img.copy()
            th.thumbnail((520, 320))
            cv = Image.new("RGB", (520, 320), (20, 20, 20))
            cv.paste(th, ((520 - th.width) // 2, (320 - th.height) // 2))
            tiles.append(label(cv, f"{env} {seed} {desc} w{style['wear']:.1f}"))
            if i < 3:
                r = info["_roughness_image"].convert("RGB")
                r.thumbnail((520, 320))
                roughs.append(label(r, f"rough {env} {seed} r0={info['roughness']:.2f}"))
        sheet(tiles, 3, os.path.join(OUT, f"courts_{env_group}.png"))
    sheet(roughs, 3, os.path.join(OUT, "rough_sample.png"))
    print(f"{'env':9s}{'seed':>6s}  {'surface':38s}{'size':>12s} {'base':>6s} {'court':>6s} {'finish':>6s}  line contrast p10/med")
    for env, seed, desc, size, tb, tc, tf, lo, med in stats:
        print(f"{env:9s}{seed:6d}  {desc:38s}{size[0]:6d}x{size[1]:<5d} {tb:6.2f} {tc:6.2f} {tf:6.2f}  {lo:.2f} / {med:.2f}")


def worst_case_timing():
    print("worst case (nba, 120 px/m): seconds for base surface / court_texture (base + paint + lines) / finish")
    cases = [
        ("gym", {"surface": "wood", "pattern": "strip"}),
        ("gym", {"surface": "wood", "pattern": "wide"}),
        ("arena", {"surface": "wood", "pattern": "parquet_panels"}),
        ("arena", {"surface": "wood", "pattern": "herringbone"}),
        ("arena", {"surface": "wood", "pattern": "strip", "stain": "arc_dark"}),
        ("gym", {"surface": "synthetic"}),
        ("outdoor", {"surface": "asphalt"}),
        ("outdoor", {"surface": "concrete"}),
        ("outdoor", {"surface": "acrylic"}),
        ("outdoor", {"surface": "sport_tile"}),
    ]
    for env, force in cases:
        _img, _style, _info, t = make_floor(5, env, ppm=120, force=force)
        print(f"  {force!s:62s} {t['size']}  {t['base']:.2f} / {t['court']:.2f} / {t['finish']:.2f}")


def determinism():
    for env in ("gym", "outdoor"):
        h = [hashlib.md5(make_floor(4242, env, ppm=80)[0].tobytes()).hexdigest() for _ in range(2)]
        print("determinism", env, "OK" if h[0] == h[1] else "MISMATCH", h[0][:10])


def pipeline_floors():
    import json

    from sim2rim.core.paths import resolve_path
    from sim2rim.pipeline import ClipConfig, prepare_clip

    tiles = []
    root = os.path.join(OUT, "_clips")
    for env in ("arena", "gym", "practice", "outdoor"):
        for s in (11, 12, 13):
            d = os.path.join(root, f"{env}_{s}")
            t0 = time.perf_counter()
            prepare_clip(ClipConfig(seed=s, duration=0.2, mpfb=False, environment=env), d, progress=lambda *a: None)
            dt = time.perf_counter() - t0
            sc = json.loads((Path(d) / "scene.json").read_text())
            fl = sc["scene"]["floor"] if "scene" in sc and "floor" in sc["scene"] else sc["floor"]
            im = Image.open(resolve_path(fl["texture"], d)).convert("RGB")
            size = im.size
            im.thumbnail((520, 320))
            cv = Image.new("RGB", (520, 320), (20, 20, 20))
            cv.paste(im, ((520 - im.width) // 2, (320 - im.height) // 2))
            txt = f"{env} {s} {fl.get('surface')} {fl.get('pattern', '')} r{fl['roughness']:.2f} c{fl['coat']:.2f}"
            tiles.append(label(cv, txt))
            print(f"prepare_clip {env:9s} seed {s}: {dt:5.1f}s total  {size}  floor={ {k: v for k, v in fl.items() if k != 'texture'} }")
    sheet(tiles, 3, os.path.join(OUT, "pipeline_floors.png"))


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    closeups()
    courts()
    worst_case_timing()
    determinism()
    if "--pipeline" in sys.argv:
        pipeline_floors()
