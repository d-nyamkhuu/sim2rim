"""Procedural court, venue and equipment assets for a single clip."""
from __future__ import annotations

import math
import os
from dataclasses import dataclass

import numpy as np
from PIL import Image

from .assets import textures as tx
from .core.geom import kelvin_rgb, srgb_to_linear as srgb2lin
from .core.paths import ASSETS_DIR
from .core.rng import C, I, SeedStreams, U, sample_spec
from .pipeline_people import TEAM_COLORS, TeamKits, dress_people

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


def sample_board_shape(seed: int, env_type: str) -> str:
    """Deterministically pick rectangular vs fan backboard for `(seed, env_type)`."""
    return "fan" if SeedStreams(seed)["board_shape"].random() < {"gym": 0.175, "practice": 0.175, "outdoor": 1 / 3}.get(env_type, 0.0) else "rect"


def pick_hdri(cfg, rng, env_type):
    sub = os.path.join(cfg.hdri_dir or os.path.join(ASSETS_DIR, "hdri"), "outdoor" if env_type == "outdoor" else "indoor")
    if not os.path.isdir(sub):
        return None
    files = sorted(f for f in os.listdir(sub) if f.endswith((".hdr", ".exr")))
    return os.path.abspath(os.path.join(sub, files[int(rng.integers(len(files)))])) if files else None


@dataclass
class CourtFloor:
    """Keep the painted surface editable until the teams and their logos are known."""
    image: Image.Image
    extent: tuple
    style: dict
    material: dict
    court_logo: bool


def make_floor(c, rng, env_type, adir, seed) -> tuple[CourtFloor, np.random.Generator]:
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
    streams = SeedStreams(seed)
    floor_rng, logo_rng = streams["floor"], streams["logos"]
    style.update(floors.pick_floor_style(env_type, style, floor_rng))
    court_logo = bool(logo_rng.random() < (0.85 if env_type != "outdoor" else 0.15))
    img, extent, floor_base = tx.court_texture(
        c, rng, dict(style, logo_text=None, baseline_text=None) if court_logo else style,
        px_per_m=int(rng.choice([80, 100, 120])), return_base=True)
    img, floor_fx = floors.finish_floor(img, c, style, floor_rng, adir, floor_base=floor_base)
    floor_tex = os.path.join(adir, "floor.png")
    floor = dict(texture=floor_tex, extent=list(extent),
                 roughness=float(rng.uniform(0.18, 0.4) if env_type != "outdoor" else rng.uniform(0.6, 0.9)),
                 coat=float(rng.uniform(0.2, 0.7) if env_type != "outdoor" else 0.0))
    floor.update(floor_fx)
    return CourtFloor(img, extent, style, floor, court_logo), logo_rng


def make_ball(seed, env_type, adir):
    br = np.random.default_rng([int(seed), 998])
    bstyle = tx.pick_ball_design(br, outdoor=env_type == "outdoor")
    bt, ball_info = tx.ball_texture(br, bstyle, wear=float(br.uniform(0.0, 0.35 if env_type == "arena" else 0.9)))
    ball_tex = os.path.join(adir, "ball.png")
    bt.save(ball_tex, compress_level=1)
    return dict(texture=ball_tex, style=bstyle, seam_width=ball_info["seam_width"])


def sample_environment(rng, env_type, adir):
    temp_k = float(rng.uniform(3600, 6500))
    env_key = "gym" if env_type in ("gym", "practice") else env_type
    return {"type": env_type, "light_color": kelvin_rgb(temp_k), "light_temp_k": temp_k, **sample_spec(rng, _ENV_SPECS[env_key](adir))}


def brand_venue(seed, c, adir, env, surface: CourtFloor, colors: TeamKits, people, xr, lr):
    """Use one home identity for the court, team uniforms, boards and banners."""
    env_type = env["type"]
    img, extent, style, floor = surface.image, surface.extent, surface.style, surface.material
    t_home, t_away, kits = colors.home, colors.away, colors.uniforms
    team_style = dress_people(seed, xr, people, kits)
    from .assets import kits as kitgfx, logos as lg
    home = 1 if tuple(kits[0]["body"]) == tuple(t_away[0]) else 0
    teams, team_logos = lg.make_teams(lr, [t_away, t_home] if home else [t_home, t_away], home, adir)
    if surface.court_logo:
        floor["branding"] = lg.dress_floor(lr, img, extent, c, style, teams[home], team_logos[home], outdoor=env_type == "outdoor")
        floor["logo"] = teams[home]["logo"]
    if env.get("board_texture"):
        lg.board_strip(lr, identity=teams[home], logo=team_logos[home]).save(env["board_texture"], compress_level=1)
    kitgfx.apply_kits(people, kits, seed, adir, teams=teams, team_styles=team_style)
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
        tx.add_volleyball_lines(img, c, img.size[0] / extent[0], color=vcol, badminton=bool(xr.random() < 0.35))
        floor["extra_lines"] = "volleyball"
    img.save(floor["texture"], compress_level=1)
    return teams


def light_venue(cfg, env, xr, rng):
    env_type = env["type"]
    env.update(crowd_fill=float(xr.uniform(0.55, 0.98) if env_type == "arena" else (xr.uniform(0.05, 0.75) if env_type == "gym" else xr.uniform(0.0, 0.08))),
               light_spread=float(xr.uniform(72, 102) if env_type == "arena" else xr.uniform(95, 130)),
               house_light=float(xr.choice([0.04, 0.08, 0.14, 0.22, 0.35]) if env_type == "arena" else xr.choice([0.15, 0.25, 0.4, 0.6, 0.8])))
    if hdri := pick_hdri(cfg, rng, env_type):
        env.update(hdri=hdri, hdri_strength=float(rng.uniform(0.3, 1.2) if env_type == "outdoor" else rng.uniform(0.05, 0.3)),
                   hdri_rot=float(rng.uniform(0, 2 * math.pi)))


def make_hoop(c, rng, xr, t_home, env_type, adir):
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
    return hoop
