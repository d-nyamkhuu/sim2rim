"""Kit graphics: chest wordmark/emblem, front & back numbers, player name, shorts mark, referee patch."""
from __future__ import annotations

import os

import numpy as np
from PIL import Image, ImageChops, ImageDraw

from ..core.rng import SeedStreams
from .gfx import BLACK, GOLD, SILVER, WHITE, color_dist, composite_centered, load_font, luminance, morph_mask, paste_fit, shear_italic, solid_rgba, warp_arch, wcag_contrast
from .logos import draw_emblem
from .naming import player_name, team_identity

FRONT_PX, FRONT_REL = (600, 500), (0.66, 0.55)
BACK_PX, BACK_REL = (560, 600), (0.70, 0.75)
SHORTS_PX, SHORTS_REL = (160, 160), (0.19, 0.19)
PATCH_PX, PATCH_REL = (160, 160), (0.17, 0.17)
CHESTS = ["word_arch", "word_arch", "word_straight", "word_straight", "logo", "number_only"]
_BALL_ORANGES = (
    (0.90, 0.38, 0.09),  # Phoenix Suns bright orange
    (0.82, 0.31, 0.08),  # Classic NBA leather orange
    (0.94, 0.46, 0.12),  # Vivid Knicks/Thunder orange
    (0.72, 0.28, 0.09),  # Deep terracotta leather
)
_SUN_GOLDS = (
    (0.98, 0.72, 0.14),
    (0.95, 0.56, 0.12),
    (0.96, 0.84, 0.28),
)
_SEG = {"0": "abcdef", "2": "abged", "3": "abgcd", "4": "fgbc", "5": "afgcd",
        "6": "afgedc", "7": "abc", "8": "abcdefg", "9": "abcdfg"}
LETTERING = {
    k: dict(font=fn, outline=ol, shadow=sh, italic=it, width=w, fill=fl)
    for k, (fn, ol, sh, it, w, fl) in {
        "block_outline": ("block", "single", False, False, 1.0, "solid"),
        "block_double": ("block", "double", False, False, 1.0, "solid"),
        "block_split": ("block", "single", False, False, 1.05, "split"),
        "block_inline": ("block", "single", False, False, 1.1, "inline"),
        "sans_shadow": ("sans", "none", True, False, 1.0, "solid"),
        "sans_outline": ("sans", "single", False, False, 1.0, "solid"),
        "italic_shadow": ("sans", "single", True, True, 0.95, "solid"),
        "italic_block": ("block", "single", False, True, 0.95, "solid"),
        "condensed": ("sans", "single", False, False, 0.72, "solid"),
        "condensed_double": ("sans", "double", False, False, 0.78, "solid"),
        "extended_plain": ("sans", "none", False, False, 1.3, "solid"),
        "extended_inline": ("sans", "single", False, False, 1.25, "inline"),
    }.items()
}

_t = lambda c: tuple(float(round(float(v), 4)) for v in c[:3])


def kit_colors(rng, body, trim, number=None) -> dict:
    """High-contrast fill/outline/shadow palette for jersey decals."""
    body, trim = _t(body), _t(trim)
    fill = _t(number) if number is not None else trim
    if wcag_contrast(fill, body) < 3.0:
        fill = trim if wcag_contrast(trim, body) >= 3.0 else max((WHITE, BLACK), key=lambda c: wcag_contrast(c, body))
    pool = [WHITE, BLACK, SILVER, GOLD, trim, body]
    ok = [c for c in pool if wcag_contrast(c, fill) >= 2.2 and color_dist(c, fill) > 0.2]
    vis = [c for c in ok if color_dist(c, body) > 0.2 and wcag_contrast(c, body) >= 1.25]
    cand = vis or ok or [max((WHITE, BLACK), key=lambda c: wcag_contrast(c, fill))]
    outline = cand[int(rng.integers(len(cand)))]
    ok2 = [c for c in pool + [fill] if wcag_contrast(c, outline) >= 1.8 and color_dist(c, body) > 0.2]
    outline2 = ok2[int(rng.integers(len(ok2)))] if ok2 else fill
    dark = [c for c in (BLACK, trim, body, outline) if wcag_contrast(c, fill) >= 3.0 and luminance(c) < luminance(fill)]
    shadow = dark[0] if dark else max((WHITE, BLACK), key=lambda c: wcag_contrast(c, fill))
    if color_dist(shadow, body) < 0.2:
        shadow = outline if color_dist(outline, body) > 0.2 else max((WHITE, BLACK), key=lambda c: wcag_contrast(c, fill))
    mix = BLACK if luminance(fill) > 0.25 else WHITE
    fill2 = _t(np.asarray(fill) * 0.6 + np.asarray(mix) * 0.4)
    if wcag_contrast(fill2, body) < 2.0:
        fill2 = _t(np.asarray(fill) * 0.8 + np.asarray(mix) * 0.2)
    return dict(fill=fill, fill2=fill2, outline=_t(outline), outline2=_t(outline2), shadow=_t(shadow), body=body, trim=trim)


def team_design(rng, kit: dict, identity: dict | None = None, jersey_style: str | None = None, avoid: dict | None = None) -> dict:
    """Per-team kit graphics specification."""
    idn = identity if isinstance(identity, dict) else team_identity(rng, kit["body"], kit["trim"])
    city = str(idn.get("city") or idn.get("name") or "ZORVAX").upper().strip()
    nick = str(idn.get("nickname") or "ZORVAXS").upper().strip()
    norm = dict(name=city, nickname=nick, abbreviation=str(idn.get("abbr") or idn.get("abbreviation") or city[:3]).upper().strip()[:4])
    avoid = avoid or {}
    keys = [k for k in LETTERING if k != avoid.get("lettering_name")]
    lname = keys[int(rng.integers(len(keys)))]
    let = dict(LETTERING[lname])
    chests = [c for c in CHESTS if c != avoid.get("chest")]
    chest = chests[int(rng.integers(len(chests)))]
    cols = kit_colors(rng, kit["body"], kit["trim"], kit.get("number"))
    if let["outline"] == "none" and (jersey_style in ("chest_band", "gradient", "pinstripe", "yoke") or wcag_contrast(cols["fill"], cols["body"]) < 4.5):
        let["outline"] = "single"
    word_src = str(rng.choice(["name", "name", "nickname", "abbreviation"]))
    word = norm[word_src]
    if len(word) > 8 and word_src != "abbreviation":
        word = norm["nickname"] if len(norm["nickname"]) <= 8 and word_src == "name" else norm["abbreviation"]
    word_let = dict(let, font="sans")
    if rng.random() < 0.35:
        word_let.update(italic=bool(rng.random() < 0.5), width=float(rng.choice([0.8, 1.0, 1.2])))
    if word_let["fill"] != "solid" and len(word) > 5:
        word_let["fill"] = "solid"
    word_tracking = float(rng.choice([0.0, 0.0, 0.06, 0.14]))
    emblem_spec = dict(
        shape=str(rng.choice(["shield", "circle", "diamond", "hex", "pennant"])),
        motif=str(rng.choice(["letter", "letter", "chevrons", "star", "stripes", "ball"])),
        letter=norm["nickname"][:1],
    )
    name_on_back = bool(rng.random() < 0.7)
    name_arch = bool(rng.random() < 0.6)
    name_plain = bool(rng.random() < 0.5)
    shorts_mark = str(rng.choice(["none", "number", "number", "initials", "emblem"]))
    shorts_leg = str(rng.choice(["l", "r"]))
    # Realistic ~8% per-team frequency for orange sunburst / basketball chest graphics
    # drawn after existing RNG fields to preserve baseline seed draw order.
    ball_rng = np.random.default_rng([int(rng.integers(1 << 30)), 509])
    if avoid.get("chest") not in ("logo_sunburst", "logo_ball_orange") and ball_rng.random() < 0.08:
        chest = "logo_sunburst" if ball_rng.random() < 0.55 else "logo_ball_orange"
        emblem_spec.update(
            shape="burst" if chest == "logo_sunburst" else "circle",
            motif="sunburst_ball" if chest == "logo_sunburst" else "ball_orange",
            ball_color=_t(_BALL_ORANGES[int(ball_rng.integers(len(_BALL_ORANGES)))]),
            ray_color=_t(_SUN_GOLDS[int(ball_rng.integers(len(_SUN_GOLDS)))]),
        )
    return dict(
        identity=norm, lettering_name=lname, lettering=let, word_lettering=word_let, chest=chest, word=word,
        word_tracking=word_tracking, emblem=emblem_spec,
        name_on_back=name_on_back, name_arch=name_arch, name_plain=name_plain,
        shorts_mark=shorts_mark, shorts_leg=shorts_leg, colors=cols,
    )


def _block_digit(ch: str, h: int) -> Image.Image:
    S, H = 4, h * 4
    t, W = int(round(H * 0.215)), int(round(H * (0.42 if ch == "1" else 0.62)))
    im = Image.new("L", (W, H), 0)
    d = ImageDraw.Draw(im)
    if ch == "1":
        d.rectangle([W // 2 - t // 2, 0, W // 2 + t // 2, H], fill=255)
        d.rectangle([0, H - t, W, H], fill=255)
        d.polygon([(0, int(H * 0.14)), (W // 2 + t // 2, 0), (W // 2 + t // 2, int(H * 0.18)), (0, int(H * 0.28))], fill=255)
    elif ch == "7":
        d.rectangle([0, 0, W, t], fill=255)
        d.polygon([(W - t, 0), (W, 0), (int(W * 0.45), H), (int(W * 0.45) - t, H)], fill=255)
    else:
        m = H // 2
        bars = dict(a=(0, 0, W, t), d=(0, H - t, W, H), g=(0, m - t // 2, W, m + t // 2), f=(0, 0, t, m + t // 2),
                    e=(0, m - t // 2, t, H), b=(W - t, 0, W, m + t // 2), c=(W - t, m - t // 2, W, H))
        for k in _SEG.get(ch, ""):
            d.rectangle(bars[k], fill=255)
        chm = int(round(t * 0.65))
        for cx, cy in ((0, 0), (W, 0), (0, H), (W, H)):
            d.polygon([(cx, cy), (cx + (chm if cx == 0 else -chm), cy), (cx, cy + (chm if cy == 0 else -chm))], fill=0)
    return im.resize((max(1, W // S), h), Image.LANCZOS)


def _text_mask(text: str, h: int, font_kind: str, tracking: float = 0.0, width: float = 1.0) -> Image.Image:
    if font_kind == "block" and text.isdigit():
        glyphs, gap = [_block_digit(ch, h) for ch in text], max(2, int(round(h * (0.10 + tracking))))
        out, x = Image.new("L", (max(1, sum(g.width for g in glyphs) + gap * max(0, len(glyphs) - 1)), h), 0), 0
        for g in glyphs:
            out.paste(g, (x, 0))
            x += g.width + gap
    else:
        f, sp = load_font(int(h * 1.25)), tracking * h
        adv = [f.getlength(ch) + sp for ch in text]
        im, x = Image.new("L", (max(1, int(sum(adv) - sp) + h), int(h * 2.0)), 0), h // 4
        d = ImageDraw.Draw(im)
        for ch, a in zip(text, adv):
            d.text((x, h // 4), ch, font=f, fill=255)
            x += a
        out = im.crop(bb) if (bb := im.getbbox()) else im
        out = out.resize((max(1, int(round(out.width * h / max(out.height, 1)))), h), Image.LANCZOS)
    return out.resize((max(1, int(round(out.width * width))), out.height), Image.LANCZOS) if abs(width - 1.0) > 0.02 else out


def styled(text: str, h: int, let: dict, cols: dict, max_w: float | None = None, tracking: float = 0.0, weight: float = 1.0) -> Image.Image:
    """Render styled athletic lettering (outline/double/shadow/split/inline/italic)."""
    mask = _text_mask(text, h, let.get("font", "sans"), tracking=tracking, width=let.get("width", 1.0))
    if max_w and mask.width > max_w:
        mask = mask.resize((int(max_w), max(1, int(mask.height * max_w / mask.width))), Image.LANCZOS)
    w_s = max(1, int(round(h * 0.045 * weight)))
    pad = w_s * 5 + 6
    m = Image.new("L", (mask.width + 2 * pad, mask.height + 2 * pad), 0)
    m.paste(mask, (pad, pad))
    if let.get("italic"):
        m = shear_italic(m, 0.22)
    out, outline_kind = Image.new("RGBA", m.size, (0, 0, 0, 0)), let.get("outline", "none")
    if let.get("shadow"):
        sh = ImageChops.offset(morph_mask(m, w_s if outline_kind != "none" else 0), int(w_s * 1.4), int(w_s * 1.6))
        out = Image.alpha_composite(out, solid_rgba(sh, cols["shadow"]))
    if outline_kind == "double":
        out = Image.alpha_composite(out, solid_rgba(morph_mask(m, int(w_s * 2.1)), cols["outline2"]))
    if outline_kind in ("single", "double"):
        out = Image.alpha_composite(out, solid_rgba(morph_mask(m, w_s), cols["outline"]))
    fill_im = solid_rgba(m, cols["fill"])
    if let.get("fill") == "split":
        fill_im.paste(solid_rgba(m, cols["fill2"]).crop((0, m.height // 2, m.width, m.height)), (0, m.height // 2))
    elif let.get("fill") == "inline":
        fill_im = Image.alpha_composite(fill_im, solid_rgba(morph_mask(m, max(1, w_s), op="erode"), cols["outline"]))
    out = Image.alpha_composite(out, fill_im)
    return out.crop(bb) if (bb := out.getbbox()) else out


def _emblem_for(d, sz):
    emb = d["emblem"]
    motif = emb["motif"]
    if motif in ("sunburst_ball", "ball_orange"):
        fill = emb.get("ball_color") or (0.88, 0.36, 0.09)
        ray = emb.get("ray_color") or (0.97, 0.70, 0.14)
        body = d["colors"]["body"]
        # Ensure the outer burst/ring contrasts clearly against orange or gold jerseys.
        if wcag_contrast(ray, body) < 2.2 or color_dist(ray, body) < 0.25:
            ray = max((WHITE, BLACK), key=lambda c: wcag_contrast(c, body))
        return draw_emblem(emb["shape"], motif, sz, fill, ray, letter=emb.get("letter", "T"), outline2=BLACK)
    return draw_emblem(emb["shape"], motif, sz, d["colors"]["fill"], d["colors"]["outline"],
                       letter=emb.get("letter", "T"), outline2=d["colors"].get("outline2"))


def front_decal(number, design: dict, size=FRONT_PX) -> Image.Image:
    W, H = size
    cols, let, can, chest, num = design["colors"], design["lettering"], Image.new("RGBA", size, (0, 0, 0, 0)), design.get("chest", "number_only"), str(number)
    if chest == "number_only":
        paste_fit(can, styled(num, int(H * 0.66), let, cols, max_w=W * 0.80), W * 0.84, H * 0.9, W / 2, H * 0.52)
        return can
    if chest in ("logo_sunburst", "logo_ball_orange"):
        # Realistic NBA chest graphic (e.g. Phoenix Suns sunburst basketball) kept cleanly above the front number.
        composite_centered(can, _emblem_for(design, int(H * 0.44)), W / 2, H * 0.31)
        paste_fit(can, styled(num, int(H * 0.34), let, cols, max_w=W * 0.46), W * 0.50, H * 0.36, W / 2, H * 0.78)
        return can
    top_h = int(H * 0.34)
    if chest == "logo":
        composite_centered(can, _emblem_for(design, int(H * 0.36)), W / 2, (top_h + int(H * 0.03)) / 2)
    else:
        word = design.get("word", "TEAM")
        wm = styled(word, int(H * (0.185 if len(word) > 4 else 0.22)), design.get("word_lettering", let),
                    cols, max_w=W * 0.86, tracking=design.get("word_tracking", 0.0), weight=1.25)
        if chest == "word_arch":
            wm = warp_arch(wm, H * 0.085, mode="parabolic")
        paste_fit(can, wm, W * 0.87, top_h, W / 2, top_h / 2)
    paste_fit(can, styled(num, int(H * 0.50), let, cols, max_w=W * 0.62), W * 0.66, H * 0.62, W / 2, H * 0.68)
    return can


def back_decal(number, name: str | None, design: dict, size=BACK_PX) -> Image.Image:
    W, H = size
    cols, let, can = design["colors"], design["lettering"], Image.new("RGBA", size, (0, 0, 0, 0))
    if name and design.get("name_on_back", True):
        nl = dict(design.get("word_lettering", let), fill="solid", shadow=False)
        if design.get("name_plain"):
            nl["outline"] = "none" if wcag_contrast(cols["fill"], cols["body"]) >= 4.5 else "single"
        elif nl.get("outline") == "double":
            nl["outline"] = "single"
        nm = styled(name, int(H * 0.115), nl, cols, max_w=W * 0.96, tracking=0.10, weight=1.3)
        if design.get("name_arch"):
            nm = warp_arch(nm, H * 0.05 * min(1.0, nm.width / (W * 0.7)), mode="parabolic")
        paste_fit(can, nm, W * 0.98, H * 0.2, W / 2, H * 0.1)
    paste_fit(can, styled(str(number), int(H * 0.62), let, cols, max_w=W * 0.92), W * 0.96, H * 0.76, W / 2, H * 0.615)
    return can


def shorts_decal(number, design: dict, size=SHORTS_PX) -> Image.Image | None:
    kind = design.get("shorts_mark", "none")
    if kind == "none":
        return None
    W, H = size
    cols, can = design["colors"], Image.new("RGBA", size, (0, 0, 0, 0))
    let = dict(design["lettering"], outline="single" if design["lettering"]["outline"] != "none" else "none", shadow=False, fill="solid")
    if kind == "emblem":
        composite_centered(can, _emblem_for(design, int(H * 0.92)), W / 2, H / 2)
    elif kind == "initials":
        paste_fit(can, styled(design["identity"]["abbreviation"][:3], int(H * 0.42), dict(let, font="sans"), cols, max_w=W * 0.96, weight=1.4), W * 0.98, H * 0.9, W / 2, H / 2)
    else:
        paste_fit(can, styled(str(number), int(H * 0.66), let, cols, max_w=W * 0.94, weight=1.3), W * 0.98, H * 0.95, W / 2, H / 2)
    return can


def referee_patch(rng, size=PATCH_PX) -> Image.Image:
    fill, outline = (0.08, 0.09, 0.12), WHITE
    if rng.random() < 0.4:
        fill = _t(rng.choice(np.array([(0.55, 0.08, 0.08), (0.08, 0.2, 0.5), (0.85, 0.65, 0.1)])))
        if wcag_contrast(fill, WHITE) < 2.5:
            outline = BLACK
    return draw_emblem(str(rng.choice(["shield", "circle", "hex"])),
                       str(rng.choice(["star", "chevrons", "stripes", "ball"])), size[0], fill, outline, outline2=GOLD)


def apply_kits(people: list[dict], kits: list[dict], seed: int, assets_dir: str, teams=None, team_styles=None) -> list[dict]:
    """Write kit decals for every person and populate `kit_*_texture` + `kit_decal` keys."""
    streams = SeedStreams(seed)
    tr, designs, used = streams["kits_team"], [], {}
    for t in range(len(kits)):
        idn = teams[t] if isinstance(teams, (list, tuple)) and len(teams) > t else None
        designs.append(team_design(tr, kits[t], identity=idn, jersey_style=(team_styles[t] or {}).get("jersey") if team_styles else None,
                                   avoid=designs[-1] if designs else None))
    for pe in people:
        pid = int(pe["pid"])
        r = streams["kits_person", pid]
        if pe.get("kind") == "referee":
            if r.random() < 0.6:
                path = os.path.join(assets_dir, f"kit_front_{pid}.png")
                referee_patch(r).save(path, compress_level=1)
                pe.update(kit_front_texture=path, kit_decal=dict(front=dict(w=PATCH_REL[0], h=PATCH_REL[1], dx=0.20, dz=0.13)))
            continue
        t = int(pe["team"])
        if not (0 <= t < len(designs)):
            continue
        des, seen = designs[t], used.setdefault(t, set())
        name = player_name(r)
        while name in seen:
            name = player_name(r)
        seen.add(name)
        fp, bp = os.path.join(assets_dir, f"kit_front_{pid}.png"), os.path.join(assets_dir, f"kit_back_{pid}.png")
        front_decal(pe["number"], des).save(fp, compress_level=1)
        back_decal(pe["number"], name, des).save(bp, compress_level=1)
        lay = dict(front=dict(w=FRONT_REL[0], h=FRONT_REL[1], dx=0.0, dz=0.0), back=dict(w=BACK_REL[0], h=BACK_REL[1], dx=0.0, dz=0.0))
        pe.update(kit_front_texture=fp, kit_back_texture=bp, kit_name=name, kit_design=des)
        if (sd := shorts_decal(pe["number"], des)) is not None:
            sp = os.path.join(assets_dir, f"kit_shorts_{pid}.png")
            sd.save(sp, compress_level=1)
            pe["kit_shorts_texture"] = sp
            lay["shorts"] = dict(w=SHORTS_REL[0], h=SHORTS_REL[1], leg=des["shorts_leg"])
        pe["kit_decal"] = lay
    return designs
