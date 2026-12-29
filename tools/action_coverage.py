"""Locate sampled action and movement labels in reproducible public games.

Run from the repository root with python -m tools.action_coverage. Each
witness identifies a zero-based frame and player ID in bridge.simulate(**request).
The sweep exercises selected plays and does not estimate game frequencies.
"""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from sim2rim.bridge import simulate
from sim2rim.engine.rules import EXTRA_FINISHES, OUTCOMES, STARTS
from sim2rim.export.master import ACTION_MAP, AVA_ACTIONS, MOVE_LABELS


def requests(seed):
    fixed = dict(seed=seed, duration=6., fps=30)
    for start in (*STARTS, "outlet"):
        yield dict(fixed, start=start)
    for outcome in (*OUTCOMES, *EXTRA_FINISHES):
        yield dict(fixed, start="halfcourt", outcomes=[outcome])
    for event in ("hesitation", "crossover", "shot:set_shot"):
        yield dict(fixed, required_event=event)


def observe(record):
    """Count actor frames while retaining one sample for every raw label."""
    evidence = {"action": {}, "loco": {}}
    for fi, frame in enumerate(record["frames"]):
        for field, labels in evidence.items():
            for person, name in zip(record["people"], frame[field], strict=True):
                if name not in labels:
                    labels[name] = dict(frame=fi, pid=person["pid"], count=0)
                labels[name]["count"] += 1
    return evidence


def run(request):
    try:
        record = simulate(**request)
        return dict(request=request, seed=record["replay_metadata"]["seed"], **observe(record))
    except Exception as exc:  # noqa: BLE001 - reported per request
        return dict(request=request, error=f"{type(exc).__name__}: {exc}")


def summarize(cases):
    evidence = {"action": {}, "loco": {}, "training": {}}
    for index, case in enumerate(cases):
        if "error" in case:
            continue
        for field in ("action", "loco"):
            for name, sample in case[field].items():
                mapped = ACTION_MAP.get(name) if field == "action" else name
                for category, key in ((field, name), ("training", mapped)):
                    if key is None:
                        continue
                    entries = evidence[category]
                    if key not in entries:
                        entries[key] = dict(case=index, frame=sample["frame"], pid=sample["pid"],
                                            source=name, count=0)
                    entries[key]["count"] += sample["count"]
    expected = dict(action=ACTION_MAP, loco=MOVE_LABELS, training=AVA_ACTIONS)
    missing = {field: sorted(set(labels)-evidence[field].keys()) for field, labels in expected.items()}
    unknown = {field: sorted(evidence[field].keys()-set(labels)) for field, labels in expected.items()}
    return dict(cases=[{k: v for k, v in case.items() if k not in ("action", "loco")} for case in cases],
                evidence=evidence, missing=missing, unknown=unknown)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--out", type=Path, default=Path("out/action-coverage.json"))
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("workers must be positive")
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        report = summarize(list(pool.map(run, requests(args.seed))))
    args.out.parent.mkdir(exist_ok=True, parents=True)
    args.out.write_text(json.dumps(report, indent=2, sort_keys=True)+"\n")
    errors = [case for case in report["cases"] if "error" in case]
    totals = {k: len(v) for k, v in report["evidence"].items()}
    print(json.dumps(dict(out=str(args.out), cases=len(report["cases"]), errors=errors,
                          totals=totals, missing=report["missing"], unknown=report["unknown"])))
    if errors or any(report["missing"].values()) or any(report["unknown"].values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
