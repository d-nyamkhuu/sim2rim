"""Compare off-ball movement in paired directed and autonomous halfcourt replays."""

import argparse
import json
from pathlib import Path

import numpy as np

from sim2rim.sim.replay import Replay, record


def measure(play: Replay) -> dict:
    """Sample four off-ball teammates while the opening offense controls the ball."""
    start = next(e for e in play.events if e["type"] == "possession_start")
    stop = next(
        (
            e["tick"]
            for e in play.events
            if e["tick"] >= start["tick"] and e["type"] in {"shot", "whistle", "turnover", "possession_change"}
        ),
        len(play.frames),
    )
    team = start["team"]
    offense = [p["pid"] for p in play.people if p["team"] == team]
    defense = [p["pid"] for p in play.people if p["team"] == 1 - team]
    frames = [f for f in play.frames[start["tick"] : stop] if not (f["dead"] or f["cut"]) and f["ball_holder"] in offense]
    if not frames:
        raise ValueError("No controlled ticks before the end of the opening possession")
    tracked = np.array([[i for i in offense if i != f["ball_holder"]] for f in frames])
    pos = np.stack([f["pos"] for f in frames])
    vel = np.stack([f["vel"] for f in frames])
    times = np.arange(len(frames))[:, None]
    xy = pos[times, tracked]
    speed = np.linalg.norm(vel[times, tracked], axis=-1)
    gaps = np.linalg.norm(xy[:, :, None] - pos[:, None, defense], axis=-1).min(axis=-1)
    spacing = np.linalg.norm(xy[:, :, None] - pos[:, None, offense], axis=-1)
    spacing[tracked[:, :, None] == np.array(offense)] = np.inf
    return {
        "controlled_ticks": len(frames),
        "speed_mps": float(speed.mean()),
        "moving_fraction": float((speed >= 1).mean()),
        "nearest_teammate_m": float(spacing.min(axis=-1).mean()),
        "nearest_defender_m": float(gaps.mean()),
        "open_fraction": float((gaps >= 2).mean()),
    }


def compare(seeds, duration, cache_dir=None, outcome="make_layup"):
    pairs = []
    for seed in seeds:
        row = {"seed": seed}
        for mode in ("directed", "autonomous"):
            play = record(
                seed=seed,
                duration=duration,
                start="halfcourt",
                autonomous=mode == "autonomous",
                outcomes=[outcome] if mode == "directed" else None,
                cache_dir=cache_dir,
            )
            row[mode] = measure(play)
        pairs.append(row)
    means = {
        mode: {key: float(np.mean([row[mode][key] for row in pairs])) for key in pairs[0][mode]} for mode in ("directed", "autonomous")
    }
    return {"directed_outcome": outcome, "duration": duration, "means": means, "pairs": pairs}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4])
    parser.add_argument("--duration", type=float, default=6.0)
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--outcome", default="make_layup", help="Directed halfcourt outcome")
    args = parser.parse_args()
    print(json.dumps(compare(args.seeds, args.duration, args.cache_dir, args.outcome), indent=2))
