"""Write a self-contained interactive replay that opens directly in a browser."""

import json
from dataclasses import asdict
from importlib.resources import files
from pathlib import Path

from .core.skeleton import BONES, JOINTS
from .sim.diagnostics import contact_issues
from .sim.replay import TICK_HZ, Replay, _json_value

_FIELDS = ("joints", "ball_pos", "ball_vel", "ball_holder", "ball_state", "foot_contact", "action", "cut", "score", "shot_clock")


def write_viewer(replay: Replay, path):
    template = files("sim2rim").joinpath("replay_viewer.html").read_text(encoding="utf-8")
    data = {
        "fps": TICK_HZ,
        "seed": replay.clock["simulation_seed"],
        "start": replay.start,
        "court": asdict(replay.court),
        "people": replay.people,
        "joints": JOINTS,
        "bones": BONES,
        "events": replay.events,
        "issues": contact_issues(replay.frames, replay.court.ball_radius, TICK_HZ),
        "frames": [{key: frame[key] for key in _FIELDS} for frame in replay.frames],
    }
    # Keep the display copy small. All measurements use the full precision archive.
    for frame in data["frames"]:
        for key in ("joints", "ball_pos", "ball_vel"):
            frame[key] = frame[key].astype(float).round(4)
    payload = json.dumps(data, default=_json_value, separators=(",", ":"), allow_nan=False).replace("<", r"\u003c")
    Path(path).write_text(template.replace("__REPLAY_JSON__", payload), encoding="utf-8")
