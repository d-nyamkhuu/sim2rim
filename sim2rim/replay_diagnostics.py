"""Reduce the realism tools' results to review points on a replay's native clock."""

import csv
import hashlib
import json
import math
from dataclasses import asdict
from importlib.util import find_spec
from pathlib import Path

import numpy as np

from . import scorecard as sc
from .sim.replay import TICK_HZ, _json_value


def _events(replay):
    return [dict(event, frame=event["tick"]) for event in replay.events]


def audit_inputs(replay):
    """Build audit_clip's native input and bind reports to the exact audited tracks."""
    record = {k: np.stack([f[k] for f in replay.frames]) for k in ("ball_pos", "ball_holder", "joints", "action", "cut")}
    record.update(
        height=np.array([p["height"] for p in replay.people]),
        events=json.dumps(_events(replay), default=_json_value, sort_keys=True),
        fps=TICK_HZ,
    )
    digest = hashlib.sha256(json.dumps(asdict(replay.court), sort_keys=True).encode())
    for value in record.values():
        array = np.asarray(value)
        digest.update(repr((array.shape, array.dtype.str)).encode())
        digest.update(array.tobytes())
    return record, digest.hexdigest()


def pose_findings(replay, directory):
    """Links for each flagged rule's worst frame in audit_report's full summary."""
    root = Path(directory)
    tracks = json.loads((root / "cases.json").read_text(encoding="utf-8"))
    _, identity = audit_inputs(replay)
    if not tracks or any(t.get("replay_id") != identity or t["frames"] != len(replay.frames) for t in tracks):
        raise ValueError("Pose audit does not match this replay. Run audit_clip.py on the same replay.npz")
    issues = []
    with (root / "results" / "extended_summary.csv").open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            if not int(row["flagged"]):
                continue
            tick, player, peak = int(row["frame"]), int(row["player"]), float(row["peak"])
            if not (0 <= tick < len(replay.frames) and 0 <= player < len(replay.people) and math.isfinite(peak)):
                raise ValueError("Invalid pose audit finding")
            if row["action"] != replay.frames[tick]["action"][player]:
                raise ValueError("Pose audit action does not match this replay")
            issues.append(
                {
                    "type": row["rule"],
                    "tick": tick,
                    "player": player,
                    "action": row["action"],
                    "side": row["side"],
                    "model": row["model"],
                    "value": peak,
                    "label": f"{_title(row['rule'])} · {peak:.3g} {row['unit']}",
                    "description": f"{row['description']} (limit {row['limit']} {row['unit']}) · {row['model']}",
                }
            )
    return sorted(issues, key=lambda e: e["tick"])


def _title(key):
    return key.replace("_", " ").capitalize()


def _values(action, metric, body, arms, palm, rom, peaks):
    """Return severity by original tick, actor and optional side, before pooling."""
    if metric in peaks:
        return peaks[metric]
    if metric in sc.BODY:
        return body[..., sc.BODY.index(metric)]
    if metric == "hand_bend":
        return arms[..., sc.ARM.index(metric)]
    if metric.startswith("swivel_"):
        elevation = arms[..., sc.ARM.index("elev")]
        raised = elevation > 0.35
        eligible = raised if metric == "swivel_raised" else (elevation > -0.45) & ~raised
        return np.where(eligible, arms[..., sc.ARM.index("swivel")], np.nan)
    if metric == "gap":
        return palm[..., sc.PALM.index("gap")]
    if metric == "palm_extreme":
        lat = palm[..., sc.PALM.index("lat")]
        return {"under": lat, "top": -lat}.get(sc.GRIP.get(action), np.abs(lat))
    return rom[..., sc.ROM.index(metric.removesuffix("_out"))]


def scorecard_findings(replay):
    """Run the same action gates as the batch scorecard. Keep peak locations and gate statistics distinct."""
    acts = np.stack([f["action"] for f in replay.frames])
    heights = [p["height"] for p in replay.people]
    peaks = {}
    body, arms, palm = sc.frame_metrics(replay.frames, TICK_HZ, heights, _events(replay), replay.court.ball_radius, peaks=peaks)
    row = {"ok": True, "acts": acts, "body": body, "arms": arms, "palm": palm}
    # The optional reference envelope is local to source checkouts and never distributed.
    if (Path(__file__).resolve().parents[1] / "out/_dev/rom/ref_s33.npz").is_file() and find_spec("tools"):
        from tools.realism.scorecard import rom_metrics

        row["rom"], row["rom_runs"] = rom_metrics(replay.frames, acts)
    issues = []
    for action, stats in sc.aggregate([row]).items():
        for gate, statistic in sc.check(action, stats).items():
            metric, _, op, limit, description = sc.GATES[gate]
            values = _values(action, metric, body, arms, palm, row.get("rom"), peaks)
            relevant = acts == action
            if values.ndim == 3:
                relevant = relevant[..., None]
            ranked = np.where(relevant, values, np.nan)
            extreme = np.nanargmax if op == "<=" else np.nanargmin
            tick, player, *side = np.unravel_index(extreme(ranked), ranked.shape)
            if metric == "takeoff":
                tick -= 1  # Stored on the first airborne row, measured at final ground contact.
            issues.append(
                {
                    "type": gate,
                    "tick": int(tick),
                    "player": int(player),
                    "action": str(action),
                    "side": "lr"[side[0]] if side else None,
                    "statistic": statistic,
                    "label": _title(gate),
                    "description": f"{description} · {statistic:g} (target {op} {limit:g})",
                }
            )
    return sorted(issues, key=lambda e: e["tick"])
