"""Compare gather, takeoff, release and landing across finishing moves at 30 fps."""

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import median

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from sim2rim import simulate
from sim2rim.core.skeleton import J
from sim2rim.sim.diagnostics import planted_speed
from sim2rim.sim.events import EventNotFound, event_selector, matching_event
from tools.motion_metrics import contact_skate

KINDS = ("layup", "finger_roll", "floater", "dunk", "dunk_onehand", "euro_step", "reverse_layup")


def measure(result, kind):
    """Keep the release, flight and result of one shot together, even after a putback."""
    events = [e for e in result["events"] if e.get("observed", True)]
    gather = matching_event(events, event_selector(f"shot_start:{kind}"))
    if gather is None:
        raise ValueError("missing gather")
    pid, first = gather["player"], gather["frame"]
    start = events.index(gather) + 1
    attempt = []
    for e in events[start:]:
        if e["type"] in ("shot_start", "possession_change", "camera_cut"):
            break
        if e["player"] == pid:
            attempt.append(e)
    shot = matching_event(attempt, event_selector(f"shot:{kind}"))
    outcome = next((e for e in attempt if e["type"] in ("made", "missed")), None)
    if shot is None or outcome is None or outcome["frame"] < shot["frame"]:
        raise ValueError("incomplete shot")
    frames, fps = result["frames"], result["fps"]
    release = shot["frame"]
    air = np.array([f["airborne"][pid] for f in frames], dtype=bool)
    if not air[release]:
        raise ValueError("no airborne release")
    # A gathering step can have a separate flight phase.
    takeoff = release
    while takeoff > first and air[takeoff - 1]:
        takeoff -= 1
    land = next((i for i in range(release + 1, len(frames)) if not air[i]), None)
    if land is None or any(f["cut"] for f in frames[first + 1 : land + 1]):
        raise ValueError("incomplete flight")
    jt = np.stack([f["joints"][pid] for f in frames[first:land]]).astype(float)
    feet = np.stack([f["foot_contact"][pid] for f in frames[first : takeoff + 1]]).astype(bool)
    n = takeoff - first
    approach = jt[: n + 1, None]
    airborne = air[first : takeoff + 1, None]
    cuts = np.zeros(n + 1, bool)
    skate = planted_speed(approach, feet[:, None], airborne, cuts, fps)
    skate = skate[np.isfinite(skate)]
    legacy = contact_skate(approach, airborne, cuts, fps)
    ankles = jt[:, [J["l_ankle"], J["r_ankle"]]]
    axis = jt[n:, J["head_top"]] - ankles[n:].mean(axis=1)
    tilt = np.degrees(np.arctan2(np.linalg.norm(axis[:, :2], axis=1), axis[:, 2]))
    rim = result["game"].basket_xy(gather["team"])

    def distance(i):
        return float(np.linalg.norm(frames[i]["pos"][pid] - rim))

    return dict(
        made=outcome["type"] == "made",
        travel=sum(e["type"] == "violation" and e["attrs"].get("kind") == "travel" for e in events),
        gather=distance(first),
        takeoff=distance(takeoff),
        release=distance(release),
        pre=n / fps,
        plants=int((~feet[:-1] & feet[1:]).sum()),
        skate=float(np.percentile(skate, 90)) if skate.size else None,
        planted_intervals=len(skate),
        legacy_skate=float(np.percentile(legacy, 90)) if legacy.size else 0.0,
        both_high=int((ankles[:n, :, 2].min(axis=1) > 0.16).sum()),
        tilt_air=float(tilt.max()),
    )


def one(job):
    kind, seed = job
    row = dict(kind=kind, seed=seed)
    try:
        result = simulate(required_event=f"shot_start:{kind}", duration=8, seed=seed, fps=30, max_event_attempts=3)
    except EventNotFound as exc:
        return dict(row, ok=False, err=str(exc))
    try:
        return dict(row, ok=True, **measure(result, kind))
    except ValueError as exc:
        return dict(row, ok=False, err=str(exc))


def summary(rows):
    report = {}
    for kind in sorted({r["kind"] for r in rows}):
        good = [r for r in rows if r["kind"] == kind and r["ok"]]
        entry = report[kind] = {"n": len(good)}
        if good:
            for key in ("made", "travel", "both_high"):
                entry[key] = sum(r[key] for r in good)
            for key in ("gather", "takeoff", "release", "pre", "plants"):
                entry[key] = median(r[key] for r in good)
            speeds = [r["skate"] for r in good if r["skate"] is not None]
            entry["skate_samples"] = len(speeds)
            entry["skate"] = median(speeds) if speeds else None
            entry["tilt_air"] = max(r["tilt_air"] for r in good)
    return report


def gate(current, baseline):
    if not current["n"] or current["n"] != baseline.get("n"):
        return ["missing or different sample count"]
    failures = []
    if current["made"] < baseline["made"] - 1:
        failures.append("made")
    if baseline.get("release") is None or abs(current["release"] - baseline["release"]) > 0.30:
        failures.append("release")
    for key, limit in (("skate", 1.0), ("both_high", 2), ("tilt_air", max(18, baseline["tilt_air"] + 3))):
        if current[key] is None or current[key] > limit:
            failures.append(key)
    return failures


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kinds", default=",".join(KINDS))
    parser.add_argument("--seeds", type=int, default=10)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--json", type=Path)
    parser.add_argument("--gate", help="Comma-separated baseline JSON files")
    parser.add_argument("--legacy-skate", action="store_true", help="Use the original height-based contact estimate for skate")
    args = parser.parse_args(argv)
    kinds = args.kinds.split(",")
    if not set(kinds).issubset(KINDS) or len(set(kinds)) != len(kinds):
        parser.error(f"Choose distinct finishes from {', '.join(KINDS)}")
    if min(args.seeds, args.workers) < 1:
        parser.error("Expected positive seed and worker counts")
    baseline = {}
    if args.gate:
        for path in args.gate.split(","):
            baseline.update(json.loads(Path(path).read_text())["summary"])
    jobs = [(kind, seed) for kind in kinds for seed in range(args.seeds)]
    if args.workers == 1:
        rows = list(map(one, jobs))
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            rows = list(pool.map(one, jobs))
    if args.legacy_skate:
        for row in rows:
            if row["ok"]:
                row["skate"] = row["legacy_skate"]
    report = summary(rows)
    failed = False
    for row in rows:
        if not row["ok"]:
            print(row["kind"], row["seed"], row["err"])
            failed = True
    for kind, stats in report.items():
        print(kind, json.dumps(stats))
        if args.gate:
            errors = gate(stats, baseline.get(kind, {}))
            print(kind, "FAIL " + ", ".join(errors) if errors else "PASS")
            failed |= bool(errors)
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(dict(rows=rows, summary=report, legacy_skate=args.legacy_skate), indent=2, allow_nan=False) + "\n")
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
