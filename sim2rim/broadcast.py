"""The game state shown on the broadcast, venue scoreboard and shot clock."""
from collections import defaultdict
import math
from pathlib import Path

import numpy as np


def display_timeline(court, start, frames, events, fps):
    length = {"nba": 720, "ncaa": 1200}.get(court.name, 600)
    periods = 2 if court.name == "ncaa" else 4
    period = periods if start == "game_end" else 1
    clock = float(length)
    shot = court.shot_clock
    stopped = start in ("jump_ball", "tipoff", "inbound", "outlet_break", "free_throw", "pregame_warmup", "break")
    by_frame = defaultdict(list)
    for event in events:
        by_frame[event["frame"]].append(event)
    states = []
    for i, fr in enumerate(frames):
        for event in by_frame[i]:
            kind = event["type"]
            if kind in ("whistle", "inbound_setup", "free_throw_setup", "break", "game_end", "period_end"):
                stopped = True
            if kind == "break" and event["attrs"].get("kind") != "timeout":
                clock = 0.0
                if event["attrs"].get("kind") == "halftime":
                    period = 1 if periods == 2 else 2
            if kind == "period_start" and start == "break" and clock == 0:
                period = min(periods, period + 1)
                clock = float(length)
            if kind in ("catch", "tip", "recovery", "rebound", "possession_start"):
                stopped = False
            if kind in ("made", "possession_change", "inbound_setup"):
                shot = court.shot_clock
            if kind == "rim_hit":
                shot = min(shot if shot > 14 else 14, court.shot_clock)
            if kind in ("period_end", "game_end"):
                clock = 0
        remaining = fr.get("buzzer_remaining")
        if remaining is not None:
            if start != "shot_clock_violation":
                clock = remaining
            if start in ("shot_clock_violation", "buzzer_beater"):
                shot = remaining
        # Use the sampled simulation clock, including pauses between camera samples.
        clock = fr.get("game_clock", clock)
        shot = fr.get("shot_clock", shot)
        live = not fr.get("paused", fr["dead"] or stopped)
        seconds = max(0, math.ceil(clock - 1e-8))
        period_text = ("H" if periods == 2 else "Q") + str(period)
        score = list(fr["score"]) if start != "pregame_warmup" else [0, 0]
        states.append(dict(scores=score, period=period_text, clock=f"{seconds // 60}:{seconds % 60:02d}",
                           shot=max(0, math.ceil(shot - 1e-8))))
        if remaining is not None and start in ("shot_clock_violation", "buzzer_beater"):
            readout = f"{math.ceil(remaining * 100) / 100:.2f}"
            states[-1]["shot_text"] = readout
            if start == "buzzer_beater":
                states[-1]["clock"] = readout
        if live:
            clock = max(0, clock - 1 / fps)
            shot = max(0, shot - 1 / fps)
    return states


def display_key(state: dict, *, show_shot: bool = False) -> tuple:
    """Hashable cache key for a scoreboard / scorebug state."""
    return (tuple(state["scores"]), state["period"], state["clock"],
            state.get("shot_text", state.get("shot")) if show_shot else None)


def team_display_colors(cfg: dict) -> list[tuple[int, int, int]]:
    """8-bit sRGB accent colors for teams 0 and 1 (darkened if white/light jersey)."""
    cols = []
    for t in (0, 1):
        c = next((q["jersey_color"] for q in cfg["people"] if q.get("team") == t), (0.2, 0.2, 0.2))
        c = np.clip(np.asarray(c[:3], float) ** (1 / 2.2), 0, 1)
        cols.append(tuple(int(255 * x) for x in (c if c.mean() < 0.8 else c * 0.35)))
    return cols


def venue_displays(scene, timeline, folder, seed):
    """Write one image per distinct readout; frame maps let Blender hold it until the next change."""
    from PIL import Image
    from .assets import textures
    colors = [next(p["kit"]["body"] for p in scene["people"] if p["team"] == t) for t in (0, 1)]
    names = [t["abbr"] for t in scene["teams"]]
    logos = [Image.open(t["logo"]).convert("RGBA") for t in scene["teams"]]
    for section, texture, prefix in (("env", "scoreboard_texture", "score"), ("hoop", "shot_clock_texture", "shot")):
        cfg = scene[section]
        if not cfg.get(texture):
            continue
        cache, indices = {}, []
        for state in timeline:
            key = state.get("shot_text", state["shot"]) if section == "hoop" else display_key(state)
            if key not in cache:
                num = cache[key] = len(cache) + 1
                rng = np.random.default_rng(seed)
                if section == "hoop":
                    img = textures.shot_clock_texture(rng, seconds=key)
                else:
                    img = textures.scoreboard_texture(rng, colors=colors, names=names, logos=logos, state=state)
                img.save(Path(folder) / f"{prefix}_{num:05d}.png", compress_level=1)
            indices.append(cache[key])
        cfg[texture] = str(Path(folder) / f"{prefix}_00001.png")
        cfg["display_frames"] = indices
