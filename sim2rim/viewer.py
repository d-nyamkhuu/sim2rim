"""Write a self-contained interactive replay that opens directly in a browser."""

import json
from dataclasses import asdict
from importlib.resources import files
from pathlib import Path

import numpy as np

from .core.skeleton import BONES, JOINTS
from .replay_diagnostics import pose_findings, scorecard_findings
from .sim.action_capture import _encounters, encounter_parts
from .sim.diagnostics import contact_issues
from .sim.replay import TICK_HZ, Replay, _json_value

_FIELDS = (
    "joints",
    "ball_pos",
    "ball_vel",
    "ball_holder",
    "ball_state",
    "foot_contact",
    "action",
    "cut",
    "score",
    "shot_clock",
)


def _track(replay, audit):
    frames = [{key: frame[key] for key in _FIELDS} for frame in replay.frames]
    issues = contact_issues(replay.frames, replay.court.ball_radius, TICK_HZ)
    heights = np.asarray([p["height"] for p in replay.people])
    joints = np.stack([f["joints"] for f in frames]).astype(float)
    worst = None
    for tick, p, q, a, b, _, depth in _encounters(joints, heights):
        frames[tick].setdefault("overlaps", []).extend([(p, a), (q, b)])
        if worst is None or depth > worst[0]:
            worst = (depth, tick, p, q)
    if worst is not None:
        depth, tick, p, q = worst
        issues.append(
            {
                "tick": tick,
                "player": p,
                "other": q,
                "type": "body_overlap",
                "label": f"Body overlap · {depth * 100:.1f} cm",
            }
        )
        issues.sort(key=lambda e: e["tick"])
    # Keep the display copy small. All measurements use the full precision archive.
    for frame in frames:
        for key in ("joints", "ball_pos", "ball_vel"):
            frame[key] = frame[key].astype(float).round(4)
    return {
        "seed": replay.clock["simulation_seed"],
        "start": replay.start,
        "matched": bool(replay.metadata.get("matching", {}).get("selections")),
        "solved": "contacts" in replay.metadata,
        "people": replay.people,
        "events": replay.events,
        "issues": issues,
        "scorecard": scorecard_findings(replay),
        "audit": pose_findings(replay, audit) if audit else None,
        "frames": frames,
    }


def write_viewer(
    replay: Replay, path, baseline: Replay | None = None, *, pose_audit=None, baseline_pose_audit=None
):
    """Compare tracks at the same tick and camera pose. Never stretch a recording to fill missing time."""
    if baseline is None and baseline_pose_audit:
        raise ValueError("A baseline pose audit requires a comparison replay")
    for track in (replay, baseline):
        if track is not None and (track.clock["tick_hz"] != TICK_HZ or not track.frames):
            raise ValueError(f"Expected a nonempty {TICK_HZ} Hz replay")
    if baseline is not None and (
        baseline.court != replay.court or len(baseline.frames) != len(replay.frames)
    ):
        raise ValueError("Comparison replays must use the same court and tick count")
    template = files("sim2rim").joinpath("replay_viewer.html").read_text(encoding="utf-8")
    data = {
        "fps": TICK_HZ,
        "court": asdict(replay.court),
        "joints": JOINTS,
        "bones": BONES,
        "volumes": encounter_parts(),
        **_track(replay, pose_audit),
        "baseline": _track(baseline, baseline_pose_audit) if baseline is not None else None,
    }
    payload = json.dumps(data, default=_json_value, separators=(",", ":"), allow_nan=False).replace(
        "<", r"\u003c"
    )
    Path(path).write_text(template.replace("__REPLAY_JSON__", payload), encoding="utf-8")
