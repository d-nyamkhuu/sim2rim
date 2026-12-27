"""End-to-end clip generation: simulate → camera → randomize scene → render (Blender) → labels."""
from __future__ import annotations

import atexit
import json
import math
import os
import shlex
import shutil
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from .assets import textures as tx
from .camera import CAMERA_TYPES, CameraOperator, camera_arrays
from .clip import staged_clip, view_dirs
from .clip_cache import clip_keys, product_key, products_match, render_assets_dir, stage_matches
from .core.geom import kelvin_rgb, srgb_to_linear as srgb2lin
from .core.paths import ASSETS_DIR, PKG_DIR, clip_root_dir, current_assets_dir, portabilize_scene
from .core.rng import C, I, SeedStreams, U, sample_spec
from .bridge import simulate
from .sim.events import preferred_start
from .world import WORLD_FILE, WORLD_VERSION, WorldTimeline

QUALITY = {
    "preview": dict(width=640, height=360, samples=8, motion_blur=False, max_bounces=3),
    "draft": dict(width=960, height=540, samples=12, motion_blur=True, max_bounces=4),
    "default": dict(width=1280, height=720, samples=20, motion_blur=True, max_bounces=4),
    "high": dict(width=1920, height=1080, samples=48, motion_blur=True, max_bounces=6),
}
ENVIRONMENTS = ["arena", "arena", "arena", "gym", "gym", "practice", "outdoor"]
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
GYM_WALLS = np.array([
    [0.86, 0.84, 0.78], [0.80, 0.74, 0.62], [0.70, 0.70, 0.70], [0.55, 0.55, 0.53], [0.62, 0.70, 0.78],
    [0.78, 0.80, 0.82], [0.45, 0.12, 0.12], [0.12, 0.20, 0.42], [0.85, 0.72, 0.30], [0.30, 0.42, 0.30],
])


_ENV_SPECS = {
    "arena": lambda adir: dict(
        board_texture=os.path.join(adir, "boards.png"), n_lights=I((10, 20)), light_power=U((1800, 4200)),
        light_height=U((14, 22)), light_size=U((1.0, 3.0)), world_color=(0.025, 0.025, 0.03), world_strength=1.0,
        wall_color=lambda r: srgb2lin(r.uniform(0.04, 0.14, 3)), crowd_emit=U((0.05, 0.25)), board_emit=U((0.6, 2.0)),
        fill=U((1200, 3500)), ground_color=lambda r: srgb2lin(r.uniform(0.03, 0.15, 3)),
    ),
    "gym": lambda adir: dict(
        n_lights=I((8, 16)), light_power=U((1200, 3000)), light_height=U((7, 10)), light_size=U((0.6, 1.4)),
        world_color=(0.2, 0.2, 0.2), world_strength=0.3,
        wall_color=lambda r: srgb2lin(np.clip(GYM_WALLS[r.integers(len(GYM_WALLS))] + r.normal(0, 0.03, 3), 0, 1)),
        ceiling=U((8, 12)), ceiling_color=lambda r: srgb2lin(r.uniform(0.5, 0.8, 3)),
        wall_gap_x=U((3, 5)), wall_gap_y=U((3, 6)), stand_rise=0.45, stand_depth=U((2, 4)), stand_z0=0.4,
        skip_stands=lambda r: ["left", "right"] + (["near"] if r.random() < 0.5 else []),
        crowd_emit=0.02, ground_color=lambda r: srgb2lin(r.uniform(0.2, 0.5, 3)), crowd_tiles=3, fill=U((0, 800)),
    ),
    "outdoor": lambda adir: dict(
        sun_strength=U((2.5, 6.0)), sun_elev=U((20, 70)), sun_az=U((0, 360)), sun_angle=U((0.5, 3)),
        world_color=srgb2lin((0.55, 0.7, 0.95)), world_strength=U((0.6, 1.4)),
        ground_color=srgb2lin((0.2, 0.3, 0.12)), light_color=lambda r: kelvin_rgb(float(r.uniform(4800, 6500))),
    ),
}
_HOOP_SPECS = {
    "gym": dict(
        mount=C(("ceiling", "ceiling", "wall", "portable", "stanchion")),
        stanchion_color=lambda r: srgb2lin(r.choice(np.array([(0.75, 0.75, 0.75), (0.1, 0.1, 0.1), (0.9, 0.9, 0.88), (0.2, 0.25, 0.5)]))),
        board_pad=lambda r: bool(r.random() < 0.6),
    ),
    "outdoor": dict(
        mount=C(("gooseneck", "gooseneck", "straight_pole", "double_pole", "portable")),
        pole_setback=U((0.6, 1.6)), pole_thickness=U((0.10, 0.18)), pole_pad=lambda r: bool(r.random() < 0.3),
        stanchion_color=lambda r: srgb2lin(r.choice(np.array([(0.05, 0.05, 0.05), (0.55, 0.56, 0.58), (0.05, 0.25, 0.12), (0.1, 0.15, 0.45), (0.5, 0.08, 0.05)]))),
    ),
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
    """Pick (and build on first use) a quantized MakeHuman body variant."""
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
    if blender_cmd or prefer_mpfb:
        for w_cand in (weight, *[w for w in weights if w != weight]):
            cached = os.path.join(humans.LIB_DIR, vname_for("x", w_cand) + ".npz")
            if os.path.isfile(cached):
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


def pick_extras(rng, human_npz, hair):
    """Choose one MPFB-fitted hair style / eyebrows / eyelashes baked into the variant."""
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
    for kind, key in (("hair", "hair_style"), ("eyebrows", "eyebrows"), ("eyelashes", "eyelashes"), ("eyes", "eyes")):
        names = [e["name"] for e in ex if e["kind"] == kind]
        if names and (kind != "hair" or hair):
            out[key] = names[int(rng.integers(len(names)))]
    return out


def sample_board_shape(seed: int, env_type: str) -> str:
    """Deterministically pick rectangular vs fan backboard for `(seed, env_type)`."""
    return "fan" if SeedStreams(seed)["board_shape"].random() < {"gym": 0.175, "practice": 0.175, "outdoor": 1 / 3}.get(env_type, 0.0) else "rect"


@dataclass
class ClipConfig:
    seed: int = 0
    duration: float = 8.0
    fps: float = 30.0
    court: str | None = None
    start: str | None = None
    outcomes: list | None = None
    outcome_weights: dict | None = None
    defense: str | None = None
    camera: str | None = None
    environment: str | None = None
    quality: str = "draft"
    width: int | None = None
    height: int | None = None
    samples: int | None = None
    motion_blur: bool | None = None
    render: bool = True
    save_blend: bool = False
    keep_frames: bool = True
    prune_intermediates: bool = False
    overlay: bool = True
    hdri_dir: str | None = None
    blender_cmd: str | None = None
    formats: list = field(default_factory=lambda: ["coco", "yolo", "mot", "tracknet", "events", "ava", "court", "crops", "play_by_play"])
    mpfb: bool = True
    pace: float = 1.0
    scenario_share: float = 0.2
    renderer: str = "cycles"
    required_event: str | None = None
    max_event_attempts: int = 8
    video_only: bool = False
    id_pass: bool = True
    lens_distortion: bool = False
    cameras: list[str] | None = None
    fixed_clock: bool = True
    motion_catalog: str | None = None
    solve_contacts: bool = False
    autonomous: bool = False
    cache_dir: str | None = None

    def __post_init__(self):
        if self.motion_catalog is not None:
            self.motion_catalog = os.fspath(self.motion_catalog)
        if self.cache_dir is not None:
            self.cache_dir = os.fspath(self.cache_dir)


def randomize_scene(cfg: ClipConfig, game, rng, clip_dir, env_type=None):
    c, adir = game.c, os.path.join(clip_dir, "assets")
    os.makedirs(adir, exist_ok=True)
    env_type = env_type or cfg.environment or str(rng.choice(ENVIRONMENTS))
    if env_type == "outdoor":
        style = dict(surface="asphalt" if rng.random() < 0.6 else "sport_tile",
                     base=tuple(rng.uniform([0.25, 0.25, 0.27], [0.4, 0.4, 0.42])) if rng.random() < 0.6 else tuple(rng.uniform(0.1, 0.6, 3)),
                     line=(0.95, 0.95, 0.95) if rng.random() < 0.8 else (0.95, 0.85, 0.2),
                     paint=tuple(rng.uniform(0.1, 0.7, 3)) if rng.random() < 0.6 else None, paint_alpha=0.85)
    else:
        tone = rng.choice(["maple", "maple", "honey", "light", "dark", "gray"])
        base = {"maple": (0.80, 0.58, 0.36), "honey": (0.76, 0.48, 0.24), "light": (0.88, 0.72, 0.52),
                "dark": (0.55, 0.33, 0.18), "gray": (0.55, 0.53, 0.50)}[tone]
        prim, sec = TEAM_COLORS[int(rng.integers(len(TEAM_COLORS)))]
        style = dict(surface="wood", base=tuple(np.clip(np.array(base) * rng.uniform(0.9, 1.08), 0, 1)),
                     wood_var=float(rng.uniform(0.04, 0.10)),
                     line=(0.97, 0.97, 0.97) if rng.random() < 0.8 else (0.08, 0.08, 0.08),
                     paint=prim if rng.random() < (0.95 if env_type == "arena" else 0.75) else None, paint_alpha=float(rng.uniform(0.75, 0.95)),
                     paint_center=bool(rng.random() < 0.5), three_paint=prim if rng.random() < 0.12 else None,
                     apron=prim if rng.random() < (0.80 if env_type == "arena" else 0.5) else (sec if rng.random() < 0.5 else None),
                     apron_alpha=float(rng.uniform(0.6, 0.95)),
                     logo_text=tx.fake_brand(rng) if rng.random() < 0.7 else None,
                     baseline_text=tx.fake_brand(rng) if rng.random() < 0.6 else None,
                     logo_color=sec if np.mean(sec) < 0.6 else prim)
    from .assets import floors
    streams = SeedStreams(cfg.seed)
    fr, lr = streams["floor"], streams["logos"]
    style.update(floors.pick_floor_style(env_type, style, fr))
    court_logo = bool(lr.random() < (0.85 if env_type != "outdoor" else 0.15))
    img, extent, floor_base = tx.court_texture(
        c, rng, dict(style, logo_text=None, baseline_text=None) if court_logo else style,
        px_per_m=int(rng.choice([80, 100, 120])), return_base=True)
    img, floor_fx = floors.finish_floor(img, c, style, fr, adir, floor_base=floor_base)
    floor_tex = os.path.join(adir, "floor.png")
    floor = dict(texture=floor_tex, extent=list(extent),
                 roughness=float(rng.uniform(0.18, 0.4) if env_type != "outdoor" else rng.uniform(0.6, 0.9)),
                 coat=float(rng.uniform(0.2, 0.7) if env_type != "outdoor" else 0.0))
    floor.update(floor_fx)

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

    people, female = [], (game.c.name == "wnba")
    bake_cmd = _mpfb_cmd(cfg)
    for p in game.people:
        race = RACES[int(rng.integers(len(RACES)))]
        lo, hi = RACE_SKIN[race]
        skin = SKIN[int(rng.integers(lo, hi + 1))]
        fem = female and p.kind == "player"
        has_hair = bool(rng.random() < (0.97 if fem else 0.8))
        buzz = (not has_hair) and bool(rng.random() < 0.5)
        human = human_variant(rng, female=fem, race=race, kind=p.kind, role=p.role,
                              blender_cmd=bake_cmd, allow_missing=not cfg.render, prefer_mpfb=cfg.mpfb)
        tex_skin, tint = skin_texture(rng, race, fem, p.kind, skin) if cfg.mpfb else (None, (1.0, 1.0, 1.0))
        look = dict(skin_texture=tex_skin, skin_tint=tint, eye_texture=eye_texture(rng, skin), buzz=buzz,
                    **pick_extras(rng, human, has_hair))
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

    if cfg.render and cfg.mpfb and bake_cmd is None:
        _report_body_selection(people)

    br = np.random.default_rng([int(cfg.seed), 998])
    bstyle = tx.pick_ball_design(br, outdoor=env_type == "outdoor")
    bt, ball_info = tx.ball_texture(br, bstyle, wear=float(br.uniform(0.0, 0.35 if env_type == "arena" else 0.9)))
    ball_tex = os.path.join(adir, "ball.png")
    bt.save(ball_tex, compress_level=1)

    temp_k = float(rng.uniform(3600, 6500))
    env_key = "gym" if env_type in ("gym", "practice") else env_type
    env = {"type": env_type, "light_color": kelvin_rgb(temp_k), "light_temp_k": temp_k, **sample_spec(rng, _ENV_SPECS[env_key](adir))}

    xr = np.random.default_rng([int(cfg.seed), 991])
    team_style = [dict(jersey=str(xr.choice(["side", "side", "plain", "pinstripe", "chest_band", "yoke", "gradient"])),
                       shorts=str(xr.choice(["side", "side", "plain", "hem", "waist"]))) for _ in range(2)]
    team_len = [float(xr.choice([0.055, 0.065, 0.08, 0.095, 0.11])) for _ in range(2)]
    team_fit = [float(xr.uniform(0.6, 1.3)) for _ in range(2)]
    team_acc_col = [[srgb2lin(o) for o in ((0.02, 0.02, 0.02), (0.95, 0.95, 0.95), kits[k]["trim"], kits[k]["body"])] for k in range(2)]
    for pe in people:
        r = np.random.default_rng([int(cfg.seed), 992, int(pe["pid"])])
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

    from .assets import kits as kitgfx, logos as lg
    home = 1 if tuple(kits[0]["body"]) == tuple(t_away[0]) else 0
    teams, team_logos = lg.make_teams(lr, [t_away, t_home] if home else [t_home, t_away], home, adir)
    if court_logo:
        floor["branding"] = lg.dress_floor(lr, img, extent, game.c, style, teams[home], team_logos[home], outdoor=env_type == "outdoor")
        floor["logo"] = teams[home]["logo"]
    if env.get("board_texture"):
        lg.board_strip(lr, identity=teams[home], logo=team_logos[home]).save(env["board_texture"], compress_level=1)
    kitgfx.apply_kits(people, kits, cfg.seed, adir, teams=teams, team_styles=team_style)
    if env_type != "outdoor":
        sb_p = os.path.join(adir, "scoreboard.png")
        tx.scoreboard_texture(
            xr, colors=tuple(kits[k]["trim"] if np.mean(kits[k]["body"]) > 0.85 else kits[k]["body"] for k in (0, 1)),
            names=[t["abbr"] for t in teams], logos=team_logos).save(sb_p, compress_level=1)
        env.update(scoreboard_texture=sb_p, scoreboard_emit=float(xr.uniform(1.5, 3.0)))
        if env_type in ("gym", "practice"):
            bn_p, n_ban = os.path.join(adir, "banners.png"), int(lr.integers(4, 8))
            lg.banner_row(lr, teams[home], n=n_ban, logo=team_logos[home]).save(bn_p, compress_level=1)
            env.update(banner_texture=bn_p, banner_count=n_ban)
    if env_type in ("gym", "practice") and xr.random() < 0.55:
        vcol = [(0.1, 0.2, 0.7), (0.75, 0.1, 0.1), (0.05, 0.05, 0.05), (0.1, 0.5, 0.2), (0.9, 0.8, 0.1)][int(xr.integers(5))]
        tx.add_volleyball_lines(img, game.c, img.size[0] / extent[0], color=vcol, badminton=bool(xr.random() < 0.35))
        floor["extra_lines"] = "volleyball"
    img.save(floor_tex, compress_level=1)
    env.update(crowd_fill=float(xr.uniform(0.55, 0.98) if env_type == "arena" else (xr.uniform(0.05, 0.75) if env_type == "gym" else xr.uniform(0.0, 0.08))),
               light_spread=float(xr.uniform(72, 102) if env_type == "arena" else xr.uniform(95, 130)),
               house_light=float(xr.choice([0.04, 0.08, 0.14, 0.22, 0.35]) if env_type == "arena" else xr.choice([0.15, 0.25, 0.4, 0.6, 0.8])))
    if hdri := pick_hdri(cfg, rng, env_type):
        env.update(hdri=hdri, hdri_strength=float(rng.uniform(0.3, 1.2) if env_type == "outdoor" else rng.uniform(0.05, 0.3)),
                   hdri_rot=float(rng.uniform(0, 2 * math.pi)))
    hoop = dict(rim_color=srgb2lin((0.9, 0.3, 0.05) if rng.random() < 0.85 else (0.85, 0.1, 0.05)),
                pad_color=srgb2lin(t_home[0] if rng.random() < 0.6 else (0.1, 0.1, 0.12)),
                backboard="glass" if env_type != "outdoor" or rng.random() < 0.3 else "opaque",
                net_color=srgb2lin((0.95, 0.95, 0.95)))
    if env_type == "arena":
        sc_p = os.path.join(adir, "shotclock.png")
        tx.shot_clock_texture(xr).save(sc_p, compress_level=1)
        hoop.update(mount="stanchion", shot_clock=bool(xr.random() < 0.85), shot_clock_texture=sc_p,
                    stanchion_color=srgb2lin(xr.uniform(0.03, 0.25, 3) if xr.random() < 0.3 else (0.1, 0.1, 0.11)))
    elif env_type in ("gym", "practice"):
        hoop.update(sample_spec(xr, _HOOP_SPECS["gym"]))
        if xr.random() < 0.2 or c.board_shape == "fan":
            hoop.update(backboard="opaque", board_color=srgb2lin((0.92, 0.92, 0.9)),
                        square_color=srgb2lin((0.75, 0.1, 0.05) if xr.random() < 0.6 else (0.05, 0.05, 0.05)))
    else:
        steel = xr.random() < 0.35
        hoop.update(sample_spec(xr, _HOOP_SPECS["outdoor"]),
                    board_color=srgb2lin((0.6, 0.62, 0.64) if steel else xr.choice(np.array([(0.93, 0.93, 0.9), (0.85, 0.82, 0.7), (0.3, 0.2, 0.12)]))),
                    board_metal=0.9 if steel else 0.0, board_rough=0.35 if steel else 0.55,
                    square_color=srgb2lin(xr.choice(np.array([(0.8, 0.1, 0.05), (0.05, 0.05, 0.05), (0.1, 0.2, 0.6), (0.95, 0.5, 0.05)]))),
                    net=str(xr.choice(["nylon", "nylon", "chain", "chain", "worn"])), board_pad=False)
        if hoop["net"] == "worn":
            hoop["net_color"] = srgb2lin((0.6, 0.58, 0.52))
    hoop["board_shape"] = c.board_shape
    if c.board_shape == "fan":
        hoop["backboard"] = "opaque"
    ball = dict(texture=ball_tex, style=bstyle, seam_width=ball_info["seam_width"], roughness=float(rng.uniform(0.45, 0.7)))
    return dict(env=env, floor=floor, people=people, ball=ball, hoop=hoop,
                court_style={k: (list(v) if isinstance(v, tuple) else v) for k, v in style.items()}, teams=teams)


def pick_hdri(cfg, rng, env_type):
    sub = os.path.join(cfg.hdri_dir or os.path.join(ASSETS_DIR, "hdri"), "outdoor" if env_type == "outdoor" else "indoor")
    if not os.path.isdir(sub):
        return None
    files = sorted(f for f in os.listdir(sub) if f.endswith((".hdr", ".exr")))
    return os.path.abspath(os.path.join(sub, files[int(rng.integers(len(files)))])) if files else None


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


_MPFB_OK = {}


def _mpfb_cmd(cfg):
    """Blender command for MPFB body baking, or None when disabled / Blender or extension missing."""
    if not cfg.mpfb or not cfg.render:
        return None
    try:
        cmd = tuple(blender_command(cfg))
    except FileNotFoundError:
        return None
    if cmd not in _MPFB_OK:
        probe = list(cmd) + ["-b", "--factory-startup", "-noaudio", "--python-expr",
                             "import addon_utils; m=[x.__name__ for x in addon_utils.modules()]; "
                             "print('MPFB_PRESENT' if 'bl_ext.user_default.mpfb' in m else 'MPFB_MISSING')"]
        try:
            _MPFB_OK[cmd] = "MPFB_PRESENT" in subprocess.run(probe, capture_output=True, text=True, timeout=120).stdout
        except Exception:
            _MPFB_OK[cmd] = False
    return list(cmd) if _MPFB_OK[cmd] else None


def blender_command(cfg):
    if cfg.blender_cmd:
        return shlex.split(cfg.blender_cmd)
    if env := os.environ.get("SIM2RIM_BLENDER"):
        return shlex.split(env)
    if shutil.which("blender"):
        return ["blender"]
    raise FileNotFoundError(
        "Blender executable not found on PATH. Install Blender 5.3 or set SIM2RIM_BLENDER=/path/to/blender."
    )


_DAEMON_SENTINEL = "__SIM2RIM_DONE__ "
_DAEMON_LOCK = threading.Lock()
_DAEMON_WORKERS: dict[tuple, "BlenderDaemon"] = {}


class BlenderDaemon:
    """Long-lived headless Blender process serving clip jobs without cold startup overhead."""

    def __init__(self, cmd: list[str], env: dict[str, str] | None = None):
        self.cmd = list(cmd) + ["-b", "--factory-startup", "-noaudio", "--python-exit-code", "1",
                                "-P", os.path.join(PKG_DIR, "render", "blender_main.py"), "--", "--daemon"]
        self.env = env
        self.proc: subprocess.Popen | None = None
        self._lock = threading.Lock()

    def _ensure(self) -> subprocess.Popen:
        if self.proc is None or self.proc.poll() is not None:
            self.proc = subprocess.Popen(
                self.cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, bufsize=1, env=self.env,
            )
            # A reader thread lets run_job wait on stdout with a timeout (a hung Blender must not block forever).
            import queue
            self._lines: queue.Queue = queue.Queue()
            threading.Thread(target=self._pump, args=(self.proc, self._lines), daemon=True).start()
        return self.proc

    @staticmethod
    def _pump(proc: subprocess.Popen, lines) -> None:
        for line in proc.stdout:
            lines.put(line)
        lines.put("")

    def run_job(self, req: dict, log_path: str, timeout: float | None = None) -> None:
        import queue
        with self._lock:
            proc = self._ensure()
            assert proc.stdin is not None and proc.stdout is not None
            with open(log_path, "a") as lf:
                lf.write(f"$ [daemon] {json.dumps(req)}\n")
                lf.flush()
                try:
                    proc.stdin.write(json.dumps(req) + "\n")
                    proc.stdin.flush()
                except BrokenPipeError:
                    self.close()
                    proc = self._ensure()
                    assert proc.stdin is not None and proc.stdout is not None
                    proc.stdin.write(json.dumps(req) + "\n")
                    proc.stdin.flush()
                deadline = None if timeout is None else time.monotonic() + timeout
                lines = self._lines
                while True:
                    try:
                        line = lines.get(timeout=None if deadline is None else max(0.0, deadline - time.monotonic()))
                    except queue.Empty:
                        self.proc = None
                        proc.kill()
                        proc.wait()
                        raise TimeoutError(f"blender daemon job exceeded {timeout:.0f}s; killed") from None
                    if not line:
                        rc = proc.wait()
                        self.proc = None
                        raise RuntimeError(f"blender daemon exited unexpectedly ({rc})")
                    if line.startswith(_DAEMON_SENTINEL):
                        res = json.loads(line[len(_DAEMON_SENTINEL):])
                        if not res.get("ok"):
                            raise RuntimeError(f"blender failed: {res.get('error', 'unknown error')}")
                        return
                    lf.write(line)
                    lf.flush()

    def close(self) -> None:
        proc = self.proc
        self.proc = None
        if proc is None or proc.poll() is not None:
            return
        try:
            if proc.stdin:
                proc.stdin.write(json.dumps({"cmd": "quit"}) + "\n")
                proc.stdin.flush()
                proc.stdin.close()
            proc.wait(timeout=5)
        except Exception:
            proc.kill()


def close_blender_daemons() -> None:
    with _DAEMON_LOCK:
        for d in _DAEMON_WORKERS.values():
            d.close()
        _DAEMON_WORKERS.clear()


atexit.register(close_blender_daemons)


def blender_timeout(clip_dir, n_views: int = 1, env=None) -> float | None:
    """Seconds a Blender job may run before it is treated as hung (`SIM2RIM_BLENDER_TIMEOUT`, 0 = none).

    Default: 10 min of scene build plus 2 min per frame per view, far above any normal render speed."""
    raw = (env or os.environ).get("SIM2RIM_BLENDER_TIMEOUT")
    if raw is not None and raw.strip() != "":
        return float(raw) if float(raw) > 0 else None
    try:
        n = int(json.loads(Path(clip_dir, "scene.json").read_text())["n_frames"])
    except (OSError, ValueError, KeyError):
        return None
    return 600.0 + 120.0 * n * max(1, n_views)


def run_blender(cfg, clip_dir, stage="all", log_path=None, views=None, frame_start=None, frame_end=None,
                env=None, load_blend=None):
    log_path = log_path or os.path.join(clip_dir, "blender.log")
    run_env = {**os.environ, **env} if env else None
    eff_env = run_env if run_env is not None else os.environ
    timeout = blender_timeout(clip_dir, len(views or ()), eff_env)
    if eff_env.get("SIM2RIM_BLENDER_DAEMON", "0") == "1":
        base_cmd = tuple(blender_command(cfg))
        dev = eff_env.get("SIM2RIM_DEVICE", "cpu")
        cuda = eff_env.get("CUDA_VISIBLE_DEVICES", "")
        key = (base_cmd, dev, cuda, *(eff_env.get(k) for k in (
            "HIP_VISIBLE_DEVICES", "EGL_VISIBLE_DEVICES", "SIM2RIM_THREADS", "SIM2RIM_ASSETS_DIR")))
        with _DAEMON_LOCK:
            daemon = _DAEMON_WORKERS.get(key)
            if daemon is None:
                d_env = dict(eff_env)
                for tk in ("TMPDIR", "TEMP", "TMP"):
                    if d_env.get(tk, "").endswith("/_tmp"):
                        d_env[tk] = "/tmp"
                daemon = _DAEMON_WORKERS[key] = BlenderDaemon(list(base_cmd), env=d_env)
        req = dict(
            clip_dir=os.path.abspath(clip_dir),
            stage=stage,
            views=[os.path.abspath(v) for v in views] if (views and len(views) > 1) else None,
            frame_start=int(frame_start) if frame_start is not None else None,
            frame_end=int(frame_end) if frame_end is not None else None,
            load_blend=os.path.abspath(load_blend) if load_blend else None,
            frames=eff_env.get("SIM2RIM_FRAMES", ""),
            device=dev,
        )
        daemon.run_job(req, log_path, timeout=timeout)
        return
    cmd = blender_command(cfg) + ["-b", "--factory-startup", "-noaudio", "--python-exit-code", "1", "-P",
                                  os.path.join(PKG_DIR, "render", "blender_main.py"), "--", clip_dir, "--stage", stage]
    if views and len(views) > 1:
        cmd += ["--views", ",".join(views)]
    if frame_start is not None:
        cmd += ["--frame-start", str(int(frame_start))]
    if frame_end is not None:
        cmd += ["--frame-end", str(int(frame_end))]
    if load_blend:
        cmd += ["--load-blend", os.path.abspath(load_blend)]
    with open(log_path, "a") as lf:
        lf.write("$ " + " ".join(cmd) + "\n")
        lf.flush()
        try:
            p = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT, env=run_env, timeout=timeout)
        except subprocess.TimeoutExpired:
            raise TimeoutError(f"blender exceeded {timeout:.0f}s (SIM2RIM_BLENDER_TIMEOUT); killed, see {log_path}") from None
    if p.returncode != 0:
        with open(log_path, "rb") as log:
            log.seek(max(0, os.path.getsize(log_path) - 4096))
            raise RuntimeError(f"blender failed ({p.returncode}):\n{log.read().decode(errors='replace')}")


PHASES = ("all", "prepare", "cpu-build", "render", "finish")
PREPARED_MARKER = "_PREPARED.json"
CPU_READY_MARKER = "_CPU_READY.json"
RENDERED_MARKER = "_RENDERED.json"
DONE_MARKER = "_DONE.json"
# Fields that change *how* a clip is produced or stored but not its content; excluded from the resume fingerprint.
# `max_event_attempts` only bounds the candidate search: a clip that matched its required event is identical either way.
_FINGERPRINT_EXCLUDE = frozenset({"blender_cmd", "save_blend", "keep_frames", "prune_intermediates", "overlay",
                                  "formats", "max_event_attempts", "cache_dir"})


def _keep_blend(cfg):
    return cfg.render and cfg.save_blend and not cfg.prune_intermediates


def _scene_available(clip_dir, cfg, marker):
    if not cfg or not _keep_blend(cfg):
        return True
    # A worker can discard a saved scene, but cannot invent one at finish.
    # Legacy markers did not record this flag, so check the file itself.
    return marker.get("keep_blend", True) and (clip_root_dir(clip_dir) / "scene.blend").is_file()


def _can_save_blend(views, cfg):
    """Blender takes its save flag from the first prepared view, irrespective of marker type."""
    if not cfg or not _keep_blend(cfg):
        return True
    try:
        return json.loads(Path(views[0], "scene.json").read_text()).get("save_blend") is True
    except (OSError, ValueError, AttributeError, IndexError):
        return False


def config_fingerprint(cfg: ClipConfig) -> str:
    """Stable hash of every ClipConfig field that affects a clip's rendered content or labels."""
    import hashlib
    d = {k: v for k, v in asdict(cfg).items() if k not in _FINGERPRINT_EXCLUDE}
    # Every recording uses the same 120 Hz clock, including older configurations.
    d.pop("fixed_clock")
    catalog = d.pop("motion_catalog")
    if catalog is not None:
        from .sim.matching import catalog_digest
        d["motion_catalog_sha256"] = catalog_digest(catalog)
    if not d["solve_contacts"]:
        d.pop("solve_contacts")
    d["engine"] = "rim"
    return hashlib.sha256(json.dumps(d, sort_keys=True, default=_json_default).encode()).hexdigest()[:16]


def prune_clip(clip_dir: str, *, keep_frames: bool = True) -> None:
    """Remove bulky intermediate artifacts once final video and labels have been written."""
    dirs = ("frames_id", "assets") if keep_frames else ("frames_id", "assets", "frames")
    for sub in dirs:
        if os.path.isdir(dd := os.path.join(clip_dir, sub)):
            shutil.rmtree(dd)
    for fn in ("blender.log", "blender_rgb.log", "blender_cpu.log", "blender_build.log",
               "render_labels.json", "scene.blend", "scene.blend1"):
        if os.path.exists(p := os.path.join(clip_dir, fn)):
            os.remove(p)


def _write_marker(clip_dir: str, marker_name: str, payload: dict) -> str:
    target = os.path.join(clip_dir, marker_name)
    tmp = f"{target}.{os.getpid()}.tmp"
    with open(tmp, "w") as f:
        json.dump(payload, f)
    os.replace(tmp, target)
    return target


def _read_marker(clip_dir: str, marker_name: str) -> dict | None:
    marker = os.path.join(clip_dir, marker_name)
    if not os.path.isfile(marker):
        return None
    try:
        meta = json.loads(Path(marker).read_text())
        if not isinstance(meta, dict) or not all(isinstance(meta.get(k, {}), dict) for k in ("stage_keys", "shared_assets")):
            return None
        if not isinstance(meta.get("formats", []), list) or not all(isinstance(f, str) for f in meta.get("formats", [])):
            return None
        return meta
    except (OSError, ValueError):
        return None


def _marker_matches_cfg(meta: dict, cfg: ClipConfig | None) -> bool:
    if cfg is None:
        return True
    return meta.get("fingerprint") == config_fingerprint(cfg)


def _storage(cfg):
    return {key: getattr(cfg, key) for key in ("save_blend", "keep_frames", "overlay", "prune_intermediates")}


def mark_phase_done(clip_dir: str, marker_name: str, cfg: ClipConfig, extra: dict | None = None) -> str:
    """Atomically record phase completion metadata for resumable decoupled bulk runs."""
    payload = dict(seed=cfg.seed, duration=cfg.duration, fps=cfg.fps, render=cfg.render,
                   video_only=cfg.video_only, id_pass=cfg.id_pass, formats=list(cfg.formats),
                   fingerprint=config_fingerprint(cfg), finished_at=round(time.time(), 3))
    shared = {}
    if marker_name in (DONE_MARKER, RENDERED_MARKER):
        root = clip_root_dir(clip_dir)
        for name in (DONE_MARKER, RENDERED_MARKER, PREPARED_MARKER):
            upstream = _read_marker(root, name)
            if upstream and upstream.get("fingerprint") == payload["fingerprint"]:
                shared.update(upstream.get("shared_assets", {}))
                if name == PREPARED_MARKER:
                    # A fresh Blender render discovers its own spectator set.
                    shared.pop("@assets/crowd", None)
                break
    if keys := clip_keys(clip_dir, payload["fingerprint"], cfg.formats, shared_assets=shared, render=cfg.render,
                         preparing=marker_name == PREPARED_MARKER):
        payload["stage_keys"] = keys
        payload["shared_assets"] = shared
        if marker_name == DONE_MARKER:
            payload["storage"] = _storage(cfg)
        if marker_name == DONE_MARKER or (cfg.render and marker_name == RENDERED_MARKER):
            keep_blend = _keep_blend(cfg)
            payload["keep_blend"] = keep_blend
            product = "finished" if marker_name == DONE_MARKER else "render"
            payload["product_key"] = product_key(clip_dir, product, keep_blend=keep_blend)
        elif cfg.render and marker_name == CPU_READY_MARKER:
            payload["product_key"] = product_key(clip_dir, "build")
    if extra:
        payload.update(extra)
    return _write_marker(clip_dir, marker_name, payload)


def mark_clip_done(clip_dir: str, cfg: ClipConfig) -> str:
    """Atomically record completion metadata for resumable bulk runs."""
    return mark_phase_done(clip_dir, DONE_MARKER, cfg)


def is_clip_done(clip_dir: str, cfg: ClipConfig | None = None, *, env: dict | None = None) -> bool:
    """True when `clip_dir` has a valid completion marker and expected output artifacts."""
    meta = _read_marker(clip_dir, DONE_MARKER)
    if meta is None or not _scene_available(clip_dir, cfg, meta):
        return False
    if cfg and "storage" in meta and meta["storage"] != _storage(cfg):
        return False
    if not _marker_matches_cfg(meta, cfg) or not stage_matches(clip_dir, meta, "export", offline=True, env=env):
        return False
    if not products_match(clip_dir, meta, "finished"):
        return False
    if cfg and not cfg.video_only and not set(cfg.formats) <= set(meta.get("formats") or ()):
        return False
    video_only = cfg.video_only if cfg is not None else bool(meta.get("video_only"))
    render = cfg.render if cfg is not None else bool(meta.get("render", True))
    try:
        views = view_dirs(clip_dir)
    except (ValueError, KeyError, TypeError, OSError):
        return False
    if not views:
        return False
    for v in views:
        if video_only:
            if not os.path.isfile(os.path.join(v, "video.mp4")):
                return False
        elif not os.path.isfile(os.path.join(v, "labels", "clip.json")):
            return False
        if render and not video_only and not os.path.isfile(os.path.join(v, "video.mp4")):
            return False
    return True


def is_phase_done(clip_dir: str, phase: str, cfg: ClipConfig | None = None, *, env: dict | None = None) -> bool:
    """True when `clip_dir` has already completed `phase` for `cfg`."""
    if phase not in PHASES:
        raise ValueError(f"Unknown phase {phase!r}; expected one of {', '.join(PHASES)}")
    if phase in ("all", "finish"):
        return is_clip_done(clip_dir, cfg, env=env)
    # A finished clip has already passed the upstream phases even when
    # additional output formats were requested after the raw passes were pruned.
    if is_clip_done(clip_dir, replace(cfg, formats=[]) if cfg else None, env=env):
        return not cfg or not _needs_rgb(clip_dir, cfg)
    try:
        views = view_dirs(clip_dir)
    except (ValueError, KeyError, TypeError, OSError):
        return False
    if not views or not _can_save_blend(views, cfg):
        return False
    if phase == "prepare":
        meta = _read_marker(clip_dir, PREPARED_MARKER)
        if not _prepared_matches(clip_dir, meta, cfg, phase, env=env):
            return False
        return all(os.path.isfile(os.path.join(v, "scene.json")) and os.path.isfile(os.path.join(v, "gt.npz")) for v in views)
    if phase == "cpu-build":
        meta = _read_marker(clip_dir, CPU_READY_MARKER)
        if meta is None or not _marker_matches_cfg(meta, cfg) or not stage_matches(clip_dir, meta, "render", env=env):
            return False
        if not meta.get("render", True):
            return True
        return products_match(clip_dir, meta, "build") and Path(clip_dir, "scene.blend").is_file() and (
            meta.get("video_only") or all(Path(v, "render_labels.json").is_file() for v in views))
    if phase == "render":
        meta = _read_marker(clip_dir, RENDERED_MARKER)
        if meta is None or not _marker_matches_cfg(meta, cfg) or not stage_matches(clip_dir, meta, "render", offline=True, env=env):
            return False
        if not meta.get("render", True):
            return True
        return _scene_available(clip_dir, cfg, meta) and products_match(clip_dir, meta, "render") and _complete_passes(
            views, meta.get("video_only", False), meta.get("id_pass", True))
    return False


def _complete_passes(views, video_only, id_pass):
    """Require every expected frame and ray record before accepting a render."""
    try:
        for view in views:
            folder = Path(view)
            count = json.loads((folder / "scene.json").read_text())["n_frames"]
            if count <= 0:
                return False
            for sub, stem, ext in (("frames", "rgb", "jpg"), ("frames_id", "id", "png")):
                if sub == "frames_id" and (video_only or not id_pass):
                    continue
                images = {p.name for p in (folder / sub).glob(f"{stem}_*.{ext}") if p.is_file() and p.stat().st_size}
                if images != {f"{stem}_{i + 1:04d}.{ext}" for i in range(count)}:
                    return False
            if not video_only:
                rows = json.loads((folder / "render_labels.json").read_text())["frames"]
                if [row.get("frame", i) for i, row in enumerate(rows)] != list(range(count)):
                    return False
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        return False
    return True


def _prepared_matches(clip_dir, marker, cfg, phase, *, env=None):
    if not marker or not _marker_matches_cfg(marker, cfg):
        return False
    offline = phase == "finish"
    if offline and cfg.render and not Path(clip_dir, RENDERED_MARKER).exists():
        # Direct Blender runs add evaluated poses outside the orchestrator.
        return stage_matches(clip_dir, marker, "cameras", offline=True, env=env)
    # A label pass legitimately replaces world.npz with the evaluated pose.
    # Validate against the most recent snapshot of this same camera rig.
    for name in (RENDERED_MARKER, CPU_READY_MARKER):
        latest = _read_marker(clip_dir, name)
        if latest and latest.get("stage_keys", {}).get("cameras") == marker.get("stage_keys", {}).get("cameras"):
            marker = latest
            break
    return stage_matches(clip_dir, marker, "prepared", offline=offline, env=env)


def _require_prepared(clip_dir: str, phase: str, cfg: ClipConfig) -> list[str]:
    views = view_dirs(clip_dir)
    if not views or not all(os.path.isfile(os.path.join(v, "scene.json")) and os.path.isfile(os.path.join(v, "gt.npz")) for v in views):
        raise FileNotFoundError(f"phase={phase!r} requires a prepared clip at {clip_dir} (run --phase prepare first)")
    if phase in ("cpu-build", "render") and not _can_save_blend(views, cfg):
        raise ValueError(f"phase={phase!r} requires matching inputs and settings. Run --phase prepare with --save-blend.")
    for name in (PREPARED_MARKER, CPU_READY_MARKER, RENDERED_MARKER, DONE_MARKER):
        if Path(clip_dir, name).exists():
            marker = _read_marker(clip_dir, name)
            if not _prepared_matches(clip_dir, marker, cfg, phase):
                raise ValueError(f"phase={phase!r} requires matching inputs and settings. Run --phase prepare again.")
            break
    return views


def _needs_rgb(clip_dir, cfg):
    """Adding crops requires the retained RGB pass, even with a valid master."""
    if not cfg.render or cfg.video_only or "crops" not in cfg.formats:
        return False
    marker = _read_marker(clip_dir, DONE_MARKER) or {}
    return "crops" not in marker.get("formats", ()) and any(
        not Path(v, "frames/rgb_0001.jpg").is_file() for v in view_dirs(clip_dir))


def _extend_exports(cfg: ClipConfig, out_dir, *, phase: str) -> bool:
    """A format-only request reuses the finished master and keeps existing formats."""
    old = _read_marker(out_dir, DONE_MARKER)
    if cfg.video_only or not old or not old.get("stage_keys") or not _marker_matches_cfg(old, cfg):
        return False
    if not is_clip_done(out_dir) or set(cfg.formats) == set(old["formats"]):
        return False
    added = sorted(set(cfg.formats) - set(old["formats"]))
    views = view_dirs(out_dir)
    if old.get("storage") != _storage(cfg):
        return False
    if _needs_rgb(out_dir, cfg):
        if phase == "finish":
            raise FileNotFoundError("Crop export needs the RGB frames. Re-render with --phase all.")
        return False
    if phase not in ("all", "finish") or not added:
        return True
    from .export.formats import export_from_master
    combined = replace(cfg, formats=[*old["formats"], *added])
    with staged_clip(out_dir, reuse=True) as stage:
        for folder in view_dirs(stage):
            export_from_master(folder, added, rendered=cfg.render, id_pass=cfg.id_pass)
            mark_clip_done(folder, combined)
        if len(views) > 1:
            mark_clip_done(stage, combined)
    return True


def generate_clip(cfg: ClipConfig, out_dir: str, progress=print, env: dict | None = None, *, phase: str = "all"):
    """Generate one clip (or one decoupled phase: `prepare`, `cpu-build`, `render`, `finish`, or `all`).

    `env` overrides environment variables for the Blender processes of this clip only (e.g. the GPU a worker
    thread is bound to), so concurrent callers never race on `os.environ`."""
    env = dict(env or {})
    token = render_assets_dir.set(env.get("SIM2RIM_ASSETS_DIR") if cfg.render else None)
    try:
        return _generate_clip(cfg, out_dir, progress, env, phase)
    finally:
        render_assets_dir.reset(token)


def _generate_clip(cfg, out_dir, progress, env, phase):
    if phase not in PHASES:
        raise ValueError(f"Unknown phase {phase!r}; expected one of {', '.join(PHASES)}")
    t_start = time.time()
    eff_env = {**os.environ, **env}

    if phase == "finish" and is_clip_done(out_dir, cfg):
        progress(f"[sim2rim] already finished → {out_dir}")
        return os.path.realpath(out_dir)
    if _extend_exports(cfg, out_dir, phase=phase):
        progress(f"[sim2rim] reused saved master records → {out_dir}")
        return os.path.realpath(out_dir)

    if phase == "prepare":
        with staged_clip(out_dir) as clip_dir:
            prepare_clip(cfg, clip_dir, progress)
            mark_phase_done(clip_dir, PREPARED_MARKER, cfg)
        clip_dir = os.path.realpath(out_dir)
        progress(f"[sim2rim] prepare done in {time.time() - t_start:.1f}s → {clip_dir}")
        return clip_dir

    if phase in ("cpu-build", "render", "finish"):
        _require_prepared(out_dir, phase, cfg)
        discard = {"video.mp4", "overlay.mp4", "labels", "master.jsonl", "cameras.json", DONE_MARKER}
        if phase != "finish":
            discard.update(("frames", "frames_id", RENDERED_MARKER))
        if phase == "cpu-build":
            discard.update(("scene.blend", "render_labels.json", CPU_READY_MARKER))
        with staged_clip(out_dir, reuse=True, discard=discard) as clip_dir:
            views = view_dirs(clip_dir)
            view_kw = {"views": views} if len(views) > 1 else {}
            if phase == "cpu-build":
                if cfg.render:
                    stage = "build" if cfg.video_only else "build_labels"
                    run_blender(cfg, views[0], stage=stage, log_path=os.path.join(clip_dir, "blender_build.log"),
                                env={**env, "SIM2RIM_DEVICE": "cpu"}, **view_kw)
                    if not cfg.video_only and not all(Path(v, "render_labels.json").is_file() for v in views):
                        raise RuntimeError("CPU build did not produce all requested ray labels")
                mark_phase_done(clip_dir, CPU_READY_MARKER, cfg, extra=dict(
                    has_blend=cfg.render, has_labels=cfg.render and not cfg.video_only))
            elif phase == "render":
                if cfg.render:
                    # An interrupted or stale build must never supply the labels
                    # or geometry for a fresh render.
                    built = is_phase_done(clip_dir, "cpu-build", cfg)
                    if not built:
                        Path(clip_dir, "scene.blend").unlink(missing_ok=True)
                        Path(clip_dir, CPU_READY_MARKER).unlink(missing_ok=True)
                        for view in views:
                            Path(view, "render_labels.json").unlink(missing_ok=True)
                    if cfg.video_only:
                        stage = "rgb"
                    elif built:
                        stage = "rgb_id" if cfg.id_pass else "rgb"
                    else:
                        stage = "all" if cfg.id_pass else "rgb_labels"
                    run_blender(cfg, views[0], stage=stage, log_path=os.path.join(views[0], "blender_rgb.log"),
                                env=env or None, load_blend=os.path.abspath(Path(out_dir, "scene.blend")) if built else None,
                                **view_kw)
                    if not _complete_passes(views, cfg.video_only, cfg.id_pass):
                        raise RuntimeError("Render did not produce all requested frames and labels")
                mark_phase_done(clip_dir, RENDERED_MARKER, cfg, extra=dict(renderer=cfg.renderer, id_pass=cfg.id_pass))
            else:
                if cfg.render:
                    # Direct Blender runs outside the orchestrator have no
                    # render marker. Both paths still require complete passes.
                    if Path(clip_dir, RENDERED_MARKER).exists():
                        ready = is_phase_done(clip_dir, "render", cfg)
                    else:
                        ready = _complete_passes(views, cfg.video_only, cfg.id_pass)
                    if not ready or not _scene_available(clip_dir, cfg, {}):
                        raise ValueError("Missing or changed render passes. Run --phase render again.")
                    from .export.post import postprocess_frames
                    for view in views:
                        postprocess_frames(view)
                    if not cfg.prune_intermediates and cfg.keep_frames:
                        # Postprocessing changes RGB bytes and writes .post.json.
                        # Keep the retained pass resumable if an export is damaged.
                        mark_phase_done(clip_dir, RENDERED_MARKER, cfg, extra=dict(renderer=cfg.renderer))
                finish_clip(cfg, clip_dir)
        progress(f"[sim2rim] {phase} done in {time.time() - t_start:.1f}s → {out_dir}")
        return os.path.realpath(out_dir)

    with staged_clip(out_dir) as clip_dir:
        prepare_clip(cfg, clip_dir, progress)
        views = view_dirs(clip_dir)
        if cfg.render:
            t0 = time.time()
            stage = "rgb" if cfg.video_only else ("all" if cfg.id_pass else "rgb_labels")
            view_kw = {"views": views} if len(views) > 1 else {}
            split_gpu = (stage in ("all", "rgb_labels") and eff_env.get("SIM2RIM_DEVICE", "cpu").lower() == "gpu"
                         and eff_env.get("SIM2RIM_SPLIT_LABELS", "1") != "0")
            if split_gpu:
                gpu_stage = "rgb_id" if cfg.id_pass else "rgb"
                with ThreadPoolExecutor(max_workers=2) as pool:
                    rgb_f = pool.submit(run_blender, cfg, views[0], stage=gpu_stage,
                                        log_path=os.path.join(views[0], "blender_rgb.log"), env=env or None, **view_kw)
                    lbl_f = pool.submit(run_blender, cfg, views[0], stage="labels",
                                        log_path=os.path.join(views[0], "blender_cpu.log"),
                                        env={**env, "SIM2RIM_DEVICE": "cpu"}, **view_kw)
                    rgb_f.result()
                    lbl_f.result()
            else:
                run_blender(cfg, views[0], stage=stage, env=env or None, **view_kw)
            if not _complete_passes(views, cfg.video_only, cfg.id_pass):
                raise RuntimeError("Render did not produce all requested frames and labels")
            progress(f"[sim2rim] blender done in {time.time() - t0:.1f}s")
            from .export.post import postprocess_frames
            for view in views:
                postprocess_frames(view)
        finish_clip(cfg, clip_dir)
    clip_dir = os.path.realpath(out_dir)
    progress(f"[sim2rim] clip done in {time.time() - t_start:.1f}s → {clip_dir}")
    return clip_dir


def clean_render_outputs(clip_dir):
    for sub in ("frames", "frames_id"):
        if os.path.isdir(dd := os.path.join(clip_dir, sub)):
            shutil.rmtree(dd)
    for f in ("blender.log", "blender_rgb.log", "blender_cpu.log", "blender_build.log", "render_labels.json"):
        if os.path.exists(p := os.path.join(clip_dir, f)):
            os.remove(p)


def finish_clip(cfg: ClipConfig, clip_dir: str):
    """Label exports (+ video and overlay when rendered) from scene.json / gt.npz / render outputs."""
    if (Path(clip_dir) / "multiview.json").is_file():
        if cfg.prune_intermediates:
            if os.path.isdir(ad := os.path.join(clip_dir, "assets")):
                shutil.rmtree(ad)
            for fn in ("scene.blend", "scene.blend1", "blender_build.log"):
                if os.path.exists(p := os.path.join(clip_dir, fn)):
                    os.remove(p)
        for folder in view_dirs(clip_dir):
            finish_clip(cfg, folder)
        mark_clip_done(clip_dir, cfg)
        return
    if cfg.video_only:
        encode_video(clip_dir, cfg.fps)
        if os.path.isdir(labels := os.path.join(clip_dir, "labels")):
            shutil.rmtree(labels)
        if os.path.isfile(overlay := os.path.join(clip_dir, "overlay.mp4")):
            os.remove(overlay)
    else:
        from .export.formats import export_all
        if cfg.render:
            with ThreadPoolExecutor(max_workers=2) as pool:
                vid_fut = pool.submit(encode_video, clip_dir, cfg.fps)
                export_all(clip_dir, formats=cfg.formats, rendered=True, id_pass=cfg.id_pass)
                vid_fut.result()
            if cfg.overlay:
                from .export.viz import overlay_video
                overlay_video(clip_dir)
        else:
            export_all(clip_dir, formats=cfg.formats, rendered=False, id_pass=False)
    if cfg.prune_intermediates:
        prune_clip(clip_dir, keep_frames=cfg.keep_frames)
    elif not cfg.keep_frames and os.path.isdir(fr := os.path.join(clip_dir, "frames")):
        shutil.rmtree(fr)
    mark_clip_done(clip_dir, cfg)


def prepare_clip(cfg: ClipConfig, out_dir: str, progress=print):
    """Simulate the game, track the camera and randomize the scene: writes scene.json + gt.npz + textures."""
    t_start = time.time()
    if cfg.video_only and not cfg.render:
        raise ValueError("video_only requires rendering")
    if cfg.renderer not in ("cycles", "eevee"):
        raise ValueError(f"Unknown renderer {cfg.renderer!r}")
    views = cfg.cameras or []
    if len(set(views)) != len(views) or any(v not in CAMERA_TYPES + ["director"] for v in views):
        raise ValueError("cameras must contain distinct supported camera names")
    rng = np.random.default_rng(cfg.seed)
    court = cfg.court or str(rng.choice(["nba", "nba", "fiba", "ncaa", "wnba"]))
    start = cfg.start
    q = dict(QUALITY[cfg.quality])
    W, H, clip_dir = cfg.width or q["width"], cfg.height or q["height"], os.path.abspath(out_dir)
    progress(f"[sim2rim] simulating {cfg.duration}s seed={cfg.seed} court={court} start={start}")
    clock_starts = ("buzzer_beater", "shot_clock_violation")
    requested = start or preferred_start(cfg.required_event, None)
    env_type = cfg.environment or ("arena" if requested in clock_starts else str(SeedStreams(cfg.seed)["venue"].choice(ENVIRONMENTS)))
    res = simulate(duration=cfg.duration, fps=cfg.fps, seed=cfg.seed, court=court, start=start, outcomes=cfg.outcomes,
                   weights=cfg.outcome_weights, defense=cfg.defense, pace=cfg.pace,
                   board_shape=sample_board_shape(cfg.seed, env_type), environment=env_type,
                   required_event=cfg.required_event, max_event_attempts=cfg.max_event_attempts,
                   fixed_clock=cfg.fixed_clock, motion_catalog=cfg.motion_catalog, solve_contacts=cfg.solve_contacts,
                   scenario_share=cfg.scenario_share, autonomous=cfg.autonomous, cache_dir=cfg.cache_dir)
    start = res["replay_metadata"]["start"]
    clock_showcase = start in clock_starts
    if "selection" in res:
        progress(f"[sim2rim] matched {cfg.required_event} at frame {res['selection']['frame']} on attempt {res['selection']['attempts']}")
    os.makedirs(clip_dir, exist_ok=True)
    frames, n = res["frames"], len(res["frames"])
    people = [SimpleNamespace(**p, body=SimpleNamespace(height=p["height"], build=p["build"])) for p in res["people"]]
    g = SimpleNamespace(c=res["court"], people=people, defense_scheme=res["replay_metadata"]["defense_scheme"])
    cam_kind = views[0] if views else cfg.camera or str(rng.choice(CAMERA_TYPES + ["broadcast_main"] * 4 + ["director"]))
    cut_frames = [i for i, f in enumerate(frames) if f["cut"]]
    # Each named view continues its standalone camera stream for shutter and
    # color settings. A different first camera must not change ball blur labels.
    def track(kind):
        cr = deepcopy(rng)
        camera = CameraOperator(g.c, cr, kind=kind, width=W, height=H, fps=cfg.fps)
        data = camera_arrays(camera.track(frames, cut_frames=cut_frames, events=res["events"]), W, H)
        settings = dict(shutter=float(cr.uniform(0.06, 0.14)),
                        exposure=float(np.clip(cr.normal(0, 0.12), -0.25, 0.25)),
                        look=str(cr.choice(["None", "AgX - Base Contrast", "AgX - Base Contrast", "AgX - Medium High Contrast"])),
                        jpeg_quality=int(cr.integers(88, 96)))
        return data, settings

    # Own stream: player looks, kits and venue must not change when a motion edit shifts the camera's draws.
    scene = randomize_scene(cfg, g, np.random.default_rng([int(cfg.seed), 994]), clip_dir, env_type)

    gt = {k: np.stack([f[k] for f in frames]).astype(np.float32)
          for k in ("joints", "pos", "vel", "yaw", "ball_pos", "ball_vel", "ball_quat")}
    for k in ("airborne", "foot_contact", "hand_contact", "guarding_pid"):
        gt[k] = np.stack([f[k] for f in frames])
    for k in ("ball_holder", "possession", "held_footwork"):
        gt[k] = np.array([f[k] for f in frames], np.int32)
    for k in ("dead", "cut", "game_clock", "shot_clock", "paused"):
        gt[k] = np.array([f[k] for f in frames])
    gt["pass_target"] = np.array([f["pass_target"] if f["pass_target"] is not None else -1 for f in frames], np.int32)
    gt["contest_targets"] = np.array([[pid if pid is not None else -1 for pid in f["contest_targets"]] for f in frames], np.int32)

    meta = dict(
        seed=cfg.seed, court=court, start=start, camera=cam_kind, fps=cfg.fps, n_frames=n,
        defense="zone" if cfg.defense == "zone" and g.defense_scheme == "zone_23" else g.defense_scheme,
        defense_scheme=g.defense_scheme, width=W, height=H, duration=cfg.duration,
        render=dict(engine=cfg.renderer, samples=cfg.samples or q["samples"],
                    motion_blur=q["motion_blur"] if cfg.motion_blur is None else cfg.motion_blur,
                    max_bounces=q["max_bounces"], view_transform="AgX"),
        people_meta=[dict(pid=p.pid, kind=p.kind, team=p.team, number=p.number, role=p.role, height=p.body.height,
                          build=p.build, hand=p.hand, left_handed=p.left_handed) for p in g.people],
        action_labels=[f["action"] for f in frames], loco_labels=[f["loco"] for f in frames],
        ball_state=[f["ball_state"] for f in frames], events=res["events"],
        save_blend=cfg.save_blend, score=[list(f["score"]) for f in frames], clip_config=asdict(cfg),
    )
    if "selection" in res:
        meta["selection"] = res["selection"]
    if "replay_metadata" in res:
        meta["replay_metadata"] = res["replay_metadata"]
    if "clock" in res:
        meta["clock"] = res["clock"]
        gt["timestamps"] = np.array([f["t"] for f in frames], dtype=float)
    from .broadcast import display_timeline, venue_displays
    meta["display"] = display_timeline(g.c, start, frames, res["events"], cfg.fps)
    if clock_showcase and env_type == "arena":
        scene["hoop"]["shot_clock"] = True
    if env_type != "outdoor":
        venue_displays(scene, meta["display"], os.path.join(clip_dir, "assets"), cfg.seed)
    if clock_showcase:
        meta["render"]["scorebug_shot_clock"] = True
    meta.update(scene)
    remaining = [f["buzzer_remaining"] for f in frames]
    if any(t is not None for t in remaining):
        meta["buzzer_remaining"], gt["buzzer_remaining"] = remaining, np.array(remaining, dtype=float)

    multiview, entries = bool(views and len(views) > 1), []
    cameras, settings = {}, {}
    for kind in [cam_kind, *views[1:]]:
        cdata, settings[kind] = track(kind)
        cameras[kind] = dict(kind=cdata["kind"], cam_K=cdata["K"].astype(np.float64), cam_R=cdata["R"],
                             cam_t=cdata["t"], cam_pos=cdata["pos"], cam_R_blender=cdata["R_blender"],
                             cam_f=cdata["f_mm"].astype(np.float32), cam_sensor=cdata["sensor_w"], cam_shot=cdata["shot_id"])
        if cfg.lens_distortion:
            from .camera import sample_distortion
            cameras[kind]["dist_coeffs"] = sample_distortion(cdata, cfg.seed)
    meta["world_version"] = WORLD_VERSION
    portable = portabilize_scene(meta, clip_dir)
    world = WorldTimeline.prepare(portable, gt, cameras)
    portable["world_input_key"] = world.meta["input_key"]
    world.save(Path(clip_dir) / WORLD_FILE)
    for kind, cdata in cameras.items():
        folder = Path(clip_dir)
        if multiview:
            folder = folder / "views" / kind
            folder.mkdir(parents=True, exist_ok=True)
            rel = f"views/{kind}"
            entry = dict(camera=kind, path=rel, scene=f"{rel}/scene.json", gt=f"{rel}/gt.npz")
            if not cfg.video_only:
                entry.update(calibration=f"{rel}/cameras.json", master=f"{rel}/master.jsonl")
            if cfg.render:
                entry["video"] = f"{rel}/video.mp4"
            entries.append(entry)
        np.savez_compressed(folder / "gt.npz", **world.view(kind))
        scene_out = dict(portable, camera=kind, camera_kind_per_frame=cdata["kind"],
                         render=dict(portable["render"], **settings[kind]))
        with (folder / "scene.json").open("w") as f:
            json.dump(scene_out, f, default=_json_default)
    if multiview:
        (Path(clip_dir) / "multiview.json").write_text(json.dumps(dict(fps=cfg.fps, n_frames=n, world=WORLD_FILE, views=entries), indent=2))
    progress(f"[sim2rim] sim+scene ready in {time.time() - t_start:.1f}s ({n} frames, camera={cam_kind}, env={scene['env']['type']})")
    return clip_dir


def encode_video(clip_dir, fps):
    out = os.path.join(clip_dir, "video.mp4")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(fps), "-start_number", "1",
                    "-i", os.path.join(clip_dir, "frames", "rgb_%04d.jpg"), "-c:v", "libx264", "-preset", "fast",
                    "-crf", "18", "-pix_fmt", "yuv420p", out], check=True)
    return out


def _json_default(o):
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, np.bool_):
        return bool(o)
    raise TypeError(type(o))
