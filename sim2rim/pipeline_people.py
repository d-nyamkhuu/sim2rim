"""Seeded body, hair, uniform and accessory choices for a clip's players and referees."""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from .clip_cache import render_assets_dir
from .core.geom import srgb_to_linear as srgb2lin
from .core.paths import current_assets_dir

TEAM_COLORS = [
    ((0.80, 0.08, 0.12), (1.0, 1.0, 1.0)), ((0.05, 0.20, 0.55), (0.95, 0.75, 0.10)),
    ((0.00, 0.45, 0.25), (1.0, 1.0, 1.0)), ((0.35, 0.10, 0.50), (0.95, 0.65, 0.05)),
    ((0.05, 0.05, 0.06), (0.85, 0.10, 0.10)), ((0.95, 0.45, 0.05), (0.05, 0.10, 0.30)),
    ((0.10, 0.55, 0.80), (0.05, 0.05, 0.10)), ((0.55, 0.05, 0.10), (0.85, 0.70, 0.30)),
    ((0.95, 0.80, 0.10), (0.30, 0.05, 0.40)), ((0.40, 0.40, 0.42), (0.80, 0.05, 0.10)),
    ((0.00, 0.30, 0.30), (0.90, 0.40, 0.10)), ((0.10, 0.10, 0.35), (0.70, 0.75, 0.80)),
]
SKIN = [(0.94, 0.78, 0.66), (0.87, 0.67, 0.54), (0.78, 0.57, 0.44), (0.66, 0.46, 0.33),
        (0.55, 0.37, 0.26), (0.44, 0.29, 0.20), (0.36, 0.23, 0.16), (0.28, 0.18, 0.12)]
HAIR = [(0.05, 0.04, 0.03), (0.1, 0.07, 0.05), (0.25, 0.16, 0.08), (0.45, 0.32, 0.18), (0.6, 0.5, 0.3)]
RACES = ["african", "african", "caucasian", "asian", "mixed"]
RACE_SKIN = {"african": (4, 7), "caucasian": (0, 3), "asian": (0, 4), "mixed": (2, 6)}
RACE_MIX = {
    "african": dict(african=0.85, caucasian=0.1, asian=0.05), "caucasian": dict(african=0.05, caucasian=0.85, asian=0.1),
    "asian": dict(african=0.05, caucasian=0.15, asian=0.8), "mixed": dict(african=0.45, caucasian=0.4, asian=0.15),
}
SKIN_TEX = {
    ("african", "m", "young"): [("young_african_male", (0.31, 0.20, 0.15)), ("mindfront_skin_male_african_middleage", (0.42, 0.27, 0.20))],
    ("african", "f", "young"): [("young_african_female", (0.36, 0.22, 0.16))],
    ("african", "m", "old"): [("middleage_african_male", (0.36, 0.22, 0.15)), ("mindfront_skin_male_african_middleage", (0.39, 0.24, 0.18))],
    ("african", "f", "old"): [("middleage_african_female", (0.36, 0.21, 0.15))],
    ("caucasian", "m", "young"): [("young_caucasian_male", (0.86, 0.63, 0.51)), ("young_caucasian_male2", (0.76, 0.58, 0.48)),
                                  ("toigo_light_skin_male_freckles", (0.85, 0.60, 0.52)), ("mindfront_aksel_skin", (0.79, 0.59, 0.49))],
    ("caucasian", "f", "young"): [("young_caucasian_female", (0.81, 0.62, 0.51)), ("young_caucasian_female2", (0.81, 0.61, 0.50)),
                                  ("toigo_light_skin_female_freckles", (0.80, 0.59, 0.48))],
    ("caucasian", "m", "old"): [("middleage_caucasian_male", (0.79, 0.60, 0.49)), ("mindfront_aksel_skin", (0.78, 0.60, 0.49))],
    ("caucasian", "f", "old"): [("middleage_caucasian_female", (0.80, 0.63, 0.52))],
    ("asian", "m", "young"): [("young_asian_male", (0.76, 0.58, 0.48))],
    ("asian", "f", "young"): [("young_asian_female", (0.82, 0.62, 0.50))],
    ("asian", "m", "old"): [("middleage_asian_male", (0.79, 0.61, 0.50))],
    ("asian", "f", "old"): [("middleage_asian_female", (0.83, 0.66, 0.54))],
}


def skin_texture(rng, race, female, kind, target_srgb):
    """Pick a MakeHuman skin texture + linear tint moving its mean towards target_srgb."""
    from .assets import humans
    sex, age = ("f" if female else "m"), ("old" if kind == "referee" else "young")
    race = "african" if np.mean(target_srgb) < 0.5 else (race if race in ("caucasian", "asian") else "caucasian")
    cands = SKIN_TEX.get((race, sex, age)) or SKIN_TEX[("caucasian", sex, age)]
    name, mean = cands[int(rng.integers(len(cands)))]
    folder = os.path.join(humans.MH_ASSETS, "skins", name)
    if not os.path.isdir(folder):
        return None, (1.0, 1.0, 1.0)
    all_png = [f for f in os.listdir(folder) if f.endswith(".png")]
    pngs = [f for f in all_png if "diffuse" in f.lower()] or all_png
    if not pngs:
        return None, (1.0, 1.0, 1.0)
    ratio = np.clip(srgb2lin(target_srgb) / np.maximum(srgb2lin(mean), 1e-3), 0.5, 3.5)
    return os.path.join(folder, sorted(pngs)[0]), tuple(float(x) for x in ratio)


def eye_texture(rng, skin_srgb):
    """Iris texture (MakeHuman CC0 eye materials): brown for darker skin, any colour for lighter skin."""
    from .assets import humans
    names = ["brown", "brown", "brownlight"] if np.mean(skin_srgb) < 0.6 else humans.EYE_COLORS
    path = os.path.join(humans.MH_ASSETS, "eyes", "materials", f"{names[int(rng.integers(len(names)))]}_eye.png")
    return path if os.path.exists(path) else None


def human_variant(rng, female=False, race="mixed", kind="player", role="SF", blender_cmd=None, *,
                  allow_missing: bool = False, prefer_mpfb: bool = False):
    """Pick (and build on first use) a quantized MakeHuman body variant.

    With baking available the seed alone decides the body. Without it, a
    missing MPFB body falls back to the nearest cached weight with a warning.
    """
    from .assets import humans
    if kind == "referee":
        muscle, height, weights, age = float(rng.choice([0.5, 0.6])), 0.6, [0.5, 0.55], 0.62
        weight = float(rng.choice(weights))
    else:
        muscle = float(rng.choice([0.55, 0.7, 0.9]))
        weights = [0.45, 0.5] if role in ("PF", "C") else [0.4, 0.5]
        weight = float(rng.choice(weights))
        height, age = (1.0 if role in ("C", "PF") else float(rng.choice([0.75, 1.0]))), 0.5
    vname_for = lambda t, w: f"v{humans.VERSION}{t}_{'f' if female else 'm'}_{race}_mu{int(muscle * 100)}_w{int(w * 100)}_h{int(height * 100)}_a{int(age * 100)}"
    if prefer_mpfb and not blender_cmd:
        for w_cand in (weight, *[w for w in weights if w != weight]):
            cached = os.path.join(humans.LIB_DIR, vname_for("x", w_cand) + ".npz")
            if os.path.isfile(cached):
                if w_cand != weight and not allow_missing:
                    _warn_substitute(vname_for("x", weight), vname_for("x", w_cand))
                return cached
    tag = "x" if blender_cmd else "n"
    name = vname_for(tag, weight)
    path = os.path.join(humans.LIB_DIR, name + ".npz")
    if not os.path.exists(path):
        if allow_missing and not humans.has_base_data():
            return None
        humans.make_variant(name, gender=0.0 if female else 1.0, muscle=muscle, weight=weight, height=height,
                            proportions=0.85, race=RACE_MIX[race], age=age, cupsize=0.4, firmness=0.6, blender_cmd=blender_cmd)
    return path


@lru_cache(maxsize=None)
def _warn_substitute(wanted, used):
    """Tell the user once per body. The seed gives another player on a worker that has it."""
    print(f"sim2rim: body {wanted} is not in the library and cannot be baked here, using {used}. "
          "Run `python -m sim2rim prebake-humans` with MPFB so each seed keeps its own body.")


def pick_extras(rng, human_npz, hair):
    """Choose one MPFB-fitted hair style / eyebrows / eyelashes baked into the variant.

    Each part has its own draw, so a missing part cannot change the others."""
    draws = rng.random(4)
    out = dict(hair_style=None, eyebrows=None, eyelashes=None, eyes=None)
    if not human_npz:
        return out
    # A worker can mount a different body library under the same @assets/ paths.
    # Only choose parts actually present in the archive that Blender will load.
    if (worker := render_assets_dir.get()) is not None:
        host = current_assets_dir()
        path = Path(human_npz).absolute()
        if path.is_relative_to(host):
            candidate = Path(current_assets_dir(worker)) / path.relative_to(host)
            # The worker may not have received a freshly baked body yet.
            if candidate.is_file():
                human_npz = candidate
    with np.load(human_npz) as d:
        if "extras" not in d.files:
            return out
        ex = json.loads(str(d["extras"]))
    parts = (("hair", "hair_style"), ("eyebrows", "eyebrows"), ("eyelashes", "eyelashes"), ("eyes", "eyes"))
    for (kind, key), u in zip(parts, draws):
        names = [e["name"] for e in ex if e["kind"] == kind]
        if names and (kind != "hair" or hair):
            out[key] = names[int(u * len(names))]
    return out


def _report_body_selection(people):
    """Baking can be unavailable even when every actor has a cached MPFB body."""
    from .assets import humans

    names = [os.path.basename(p["human_npz"]) for p in people if p["human_npz"]]
    cached = sum(name.startswith(f"v{humans.VERSION}x_") for name in names)
    fallback = sum(name.startswith(f"v{humans.VERSION}n_") for name in names)
    if cached or fallback:
        report = f"sim2rim: body selection by actor: {cached} cached MPFB, {fallback} NumPy"
        if fallback:
            report += " (MPFB baking unavailable for cache misses, see tools/mpfb/setup.sh)"
        print(report)


@dataclass
class TeamKits:
    home: tuple
    away: tuple
    uniforms: list[dict]


def sample_kits(rng) -> TeamKits:
    ti = rng.choice(len(TEAM_COLORS), 2, replace=False)
    t_home, t_away = TEAM_COLORS[ti[0]], TEAM_COLORS[ti[1]]
    light_home = dict(body=(0.96, 0.96, 0.95), trim=t_home[0], number=t_home[0])
    away_kit = dict(body=t_away[0], trim=t_away[1], number=t_away[1])
    if rng.random() < 0.7:
        kits = [light_home, away_kit]
    else:
        kits = [dict(body=t_home[0], trim=t_home[1], number=t_home[1]), away_kit]
        if np.linalg.norm(np.asarray(kits[0]["body"]) - np.asarray(kits[1]["body"])) < 0.45:
            kits[0] = light_home
    if rng.random() < 0.5:
        kits = kits[::-1]
    return TeamKits(t_home, t_away, kits)


def sample_people(cfg, game, rng, kits, *, bake_cmd, variant):
    people, female = [], (game.c.name == "wnba")
    for p in game.people:
        race = RACES[int(rng.integers(len(RACES)))]
        lo, hi = RACE_SKIN[race]
        skin = SKIN[int(rng.integers(lo, hi + 1))]
        fem = female and p.kind == "player"
        has_hair = bool(rng.random() < (0.97 if fem else 0.8))
        buzz = (not has_hair) and bool(rng.random() < 0.5)
        human = variant(rng, female=fem, race=race, kind=p.kind, role=p.role,
                        blender_cmd=bake_cmd, allow_missing=not cfg.render, prefer_mpfb=cfg.mpfb)
        tex_skin, tint = skin_texture(rng, race, fem, p.kind, skin) if cfg.mpfb else (None, (1.0, 1.0, 1.0))
        # The library decides which parts exist. Keep that out of the shared
        # stream, which goes on to draw hair colour, venue and lighting.
        extras = np.random.default_rng([int(cfg.seed), 993, int(p.pid)])
        look = dict(skin_texture=tex_skin, skin_tint=tint, eye_texture=eye_texture(rng, skin), buzz=buzz,
                    **pick_extras(extras, human, has_hair))
        common = dict(pid=p.pid, height=p.body.height, build=p.build, hand=p.hand, left_handed=p.left_handed,
                      human_npz=human, skin=srgb2lin(skin), hair=has_hair or buzz, **look)
        if p.kind == "referee":
            people.append(dict(common, kind="referee", team=-1, number=-1, jersey_color=srgb2lin((0.5, 0.5, 0.52)),
                               shorts_color=srgb2lin((0.03, 0.03, 0.03)), shoe_color=srgb2lin((0.02, 0.02, 0.02)),
                               sock_color=srgb2lin((0.02, 0.02, 0.02)), hair_color=srgb2lin(HAIR[int(rng.integers(len(HAIR)))]),
                               sleeves=True, long_socks=True))
            continue
        kit = kits[p.team]
        shoe = (0.95, 0.95, 0.95) if rng.random() < 0.4 else tuple(rng.uniform(0, 1, 3) * (0.3 + 0.7 * rng.random()))
        people.append(dict(common, kind="player", team=p.team, number=p.number, trim_color=srgb2lin(kit["trim"]),
                           jersey_color=srgb2lin(kit["body"]), shorts_color=srgb2lin(kit["body"]), shoe_color=srgb2lin(shoe),
                           sock_color=srgb2lin(kit["body"] if rng.random() < 0.5 else (0.95, 0.95, 0.95)),
                           hair_color=srgb2lin(HAIR[int(rng.integers(len(HAIR)))]),
                           sleeves=bool(rng.random() < 0.08), long_socks=bool(rng.random() < 0.15), kit=kit))
    return people


def dress_people(seed, xr, people, kits):
    """Apply independent per-actor choices while keeping each team's look consistent."""
    team_style = [dict(jersey=str(xr.choice(["side", "side", "plain", "pinstripe", "chest_band", "yoke", "gradient"])),
                       shorts=str(xr.choice(["side", "side", "plain", "hem", "waist"]))) for _ in range(2)]
    team_len = [float(xr.choice([0.055, 0.065, 0.08, 0.095, 0.11])) for _ in range(2)]
    team_fit = [float(xr.uniform(0.6, 1.3)) for _ in range(2)]
    team_acc_col = [[srgb2lin(o) for o in ((0.02, 0.02, 0.02), (0.95, 0.95, 0.95), kits[k]["trim"], kits[k]["body"])] for k in range(2)]
    for pe in people:
        r = np.random.default_rng([int(seed), 992, int(pe["pid"])])
        if pe["kind"] == "referee":
            grey = srgb2lin((0.5, 0.5, 0.52))
            pe.update(shoe_style="shoes04", shoe_color=srgb2lin((0.25, 0.25, 0.25)), shorts_len=0.055, kit_fit=0.6,
                      acc=[dict(t="undershirt", to=float(r.choice([0.5, 0.5, 0.95])), color=[float(x) for x in grey]),
                           dict(t="tights", to=0.95, color=[0.004, 0.004, 0.004])])
            continue
        t, cols = pe["team"], team_acc_col[pe["team"]]
        pick = lambda: [float(x) for x in cols[int(r.integers(len(cols)))]]
        acc = []
        if r.random() < 0.22:
            acc.append(dict(t="headband", color=pick()))
        if r.random() < 0.30:
            acc.append(dict(t="arm_sleeve", side=str(r.choice(["l", "r"])), color=pick()))
        for sd in ("l", "r"):
            if r.random() < 0.18:
                acc.append(dict(t="wristband", side=sd, color=pick()))
        if r.random() < 0.10:
            acc.append(dict(t="elbow_pad", side=str(r.choice(["l", "r"])), color=pick()))
        u = r.random()
        if u < 0.16:
            acc.append(dict(t="tights", to=float(r.choice([0.12, 0.12, 0.8])), color=pick()))
        elif u < 0.30:
            acc.append(dict(t="leg_sleeve", side=str(r.choice(["l", "r"])), color=pick()))
        elif u < 0.48:
            for sd in (("l", "r") if r.random() < 0.6 else (str(r.choice(["l", "r"])),)):
                acc.append(dict(t="knee_sleeve", side=sd, color=pick()))
        if r.random() < 0.14:
            acc.append(dict(t="undershirt", to=float(r.choice([0.45, 0.6])), color=pick()))
        sock = [(0.95, 0.95, 0.95), (0.03, 0.03, 0.03), kits[t]["body"], kits[t]["trim"]][int(r.integers(4))]
        pe.update(shoe_style=str(r.choice(["shoes05", "shoes05", "shoes06", "shoes02"])), acc=acc, kit_style=team_style[t],
                  kit_fit=float(np.clip(team_fit[t] + r.normal(0, 0.1), 0.3, 1.5)),
                  shorts_len=float(np.clip(team_len[t] + r.normal(0, 0.012), 0.045, 0.12)),
                  sock_color=srgb2lin(sock), long_socks=bool(r.random() < 0.12))
        if r.random() < 0.55:
            pe["shoe_color"] = srgb2lin([kits[t]["trim"], kits[t]["body"], (0.9, 0.9, 0.9), (0.05, 0.05, 0.05), tuple(r.uniform(0.1, 1, 3))][int(r.integers(5))])
    return team_style
