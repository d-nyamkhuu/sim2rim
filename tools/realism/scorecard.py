"""Realism scorecard: every sim action scored on joint-level gates (no Blender).

    python tools/realism/scorecard.py                       # default job set -> out/_dev/realism/scorecard.{json,md}
    python tools/realism/scorecard.py --seeds 6 --out out/_dev/realism/new --compare out/_dev/realism/scorecard.json
    python tools/realism/scorecard.py --only euro_step,layup   # only print these actions

Each worker runs one simulation and returns per (frame, player) metric rows; the parent groups them by the
player's action label and checks the gates below. All maths is vectorised over [frames, players].
Gate thresholds come from the euro step pilot (elbow flare caps, wrist limits, flight tilt, skate, ...).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from functools import lru_cache, partial
from multiprocessing import get_context
from pathlib import Path

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

from sim2rim.bridge import START_MODES, simulate
from sim2rim.scorecard import GATES, GRIP, ROM_JOINT_DEG, ROM_POSE_RATIO, aggregate, check, frame_metrics
from sim2rim.sim.events import EventNotFound
from tools.realism import rom_check as rc


@lru_cache(maxsize=1)
def envelope(path):
    return rc.Envelope(path)


def rom_metrics(frames, acts, job, env):
    """[T, P, 2] (worst joint excess deg, worst pose ratio) and the flagged runs (action, kind, value, what, job,
    pid, first, last, worst frame)."""
    jt = np.stack([f["joints"] for f in frames]).astype(np.float64)
    T, P = jt.shape[:2]
    out = np.full((T, P, 2), np.nan)
    runs = []
    fs = rc.frame_scores(env, jt)
    out[..., 0], out[..., 1] = fs["joint"], fs["pose"]
    for pid in range(P):
        for key, lim, what in (("joint", ROM_JOINT_DEG, "joint_what"), ("pose", ROM_POSE_RATIO, "pose_what")):
            v = fs[key][:, pid]
            for a, b in rc._runs(v > lim):
                w = a + int(np.argmax(v[a : b + 1]))
                runs.append(
                    (
                        str(acts[w, pid]) if acts is not None else "",
                        key,
                        round(float(v[w]), 2),
                        str(fs[what][w, pid]),
                        list(job) if job else None,
                        pid,
                        a,
                        b,
                        w,
                    )
                )
    return out, runs


def run_job(job, *, reference=None):
    start, seed, event, dur = job
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    try:
        r = simulate(duration=dur, fps=30, seed=seed, start=start, required_event=event, max_event_attempts=3 if event else 1)
    except EventNotFound:
        return {"job": job, "ok": False}
    except Exception as exc:  # noqa: BLE001 - report each failed job before returning nonzero
        return {"job": job, "ok": False, "err": f"{type(exc).__name__}: {exc}"}
    fr = r["frames"]
    heights = [p["height"] for p in r["people"]]
    body, arms, palm = frame_metrics(fr, r["fps"], heights, r["events"], r["court"].ball_radius)
    acts = np.array([f["action"] for f in fr], dtype=str)
    result = {"job": job, "ok": True, "acts": acts, "body": body, "arms": arms, "palm": palm}
    if reference:
        result["rom"], result["rom_runs"] = rom_metrics(fr, acts, job, envelope(reference))
    return result


def default_jobs(seeds=4, dur=8.0):
    jobs = []
    for s in range(seeds * 4):
        jobs.append(("halfcourt", s, None, dur))
    for st in ("transition", "inbound", "jump_ball", "free_throw"):
        jobs += [(st, s, None, dur) for s in range(seeds)]
    for st in START_MODES[5:]:
        jobs += [(st, s, None, dur) for s in range(max(2, seeds // 2))]
    for ev in (
        "dunk",
        "alley_oop",
        "make_hook",
        "make_floater",
        "make_layup",
        "block",
        "steal_pass",
        "steal_dribble",
        "putback",
        "rebound",
        "pass:bounce",
        "pass:overhead",
        "pass:skip",
        "pump_fake",
        "contest",
        "deflection",
    ):
        jobs += [(None, s, ev, dur) for s in range(max(2, seeds // 2))]
    return jobs


def report(score, only=None, compare=None):
    rows = sorted(score.items(), key=lambda kv: -kv[1]["frames"])
    lines = ["| action | share | fails | " + " | ".join(GATES) + " |", "|" + "---|" * (len(GATES) + 3)]
    for a, v in rows:
        if only and a not in only:
            continue
        f = v["fails"]
        cells = []
        for name, (metric, pct, *_) in GATES.items():
            if metric == "palm_extreme" and GRIP.get(a) in ("under", "top"):
                metric = "palm_top" if GRIP[a] == "under" else "palm_bottom"
            x = f.get(name)
            cur = v.get(metric) if pct is None else (v.get(f"{metric}_pct") or {}).get(str(pct))
            txt = "-" if cur is None else (f"{cur:.2f}" if abs(cur) < 10 else f"{cur:.0f}")
            if compare and a in compare:
                cv = compare[a]
                old = cv.get(metric) if pct is None else (cv.get(f"{metric}_pct") or {}).get(str(pct))
                if old is not None and cur is not None and abs(old - cur) > 1e-6:
                    txt = f"{(f'{old:.2f}' if abs(old) < 10 else f'{old:.0f}')}→{txt}"
            cells.append(f"**{txt}**" if x is not None else txt)
        lines.append(f"| {a} | {v['share'] * 100:.1f}% | {len(f)} | " + " | ".join(cells) + " |")
    worst = [(a, v) for a, v in rows if v.get("rom_worst") and (not only or a in only)]
    if worst:
        lines += [
            "",
            "## Worst range-of-motion flags",
            "",
            (
                "Per action, the worst runs of flagged frames (joint: degrees outside the real range; pose: distance "
                "over the threshold). Re-run a job with `simulate(start=..., seed=..., required_event=...)` and look "
                "at the player and frame given, or `rom_check.py clip` on its render."
            ),
            "",
            "| action | kind | value | what | job | player | frames (worst) |",
            "|---|---|---|---|---|---|---|",
        ]
        for a, v in sorted(worst, key=lambda kv: -(kv[1].get("rom_joint_out") or 0) - (kv[1].get("rom_pose_out") or 0)):
            for _, kind, val, what, job, pid, f0, f1, w in v["rom_worst"]:
                unit = " deg" if kind == "joint" else "x"
                lines.append(f"| {a} | {kind} | {val}{unit} | {what} | {job} | p{pid} | {f0}-{f1} ({w}) |")
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seeds", type=int, default=4)
    ap.add_argument("--dur", type=float, default=8.0)
    ap.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    ap.add_argument("--out", type=Path, default=Path("out/_dev/realism/scorecard"))
    ap.add_argument("--compare", type=Path)
    ap.add_argument("--only", help="Comma-separated action labels for the Markdown table")
    ap.add_argument("--starts", nargs="+", choices=START_MODES, help="Restrict simulation to these openings")
    ap.add_argument("--reference", type=Path, help="Optional range-of-motion envelope")
    a = ap.parse_args(argv)
    if a.seeds < 1 or a.workers < 1 or not np.isfinite(a.dur) or a.dur <= 0:
        ap.error("Expected positive seeds, workers and duration")
    jobs = default_jobs(a.seeds, a.dur) if not a.starts else [(start, seed, None, a.dur) for start in a.starts for seed in range(a.seeds)]
    previous = json.loads(a.compare.read_text())["actions"] if a.compare else None
    t0 = time.time()
    reference = a.reference
    if reference is None and rc.available():
        reference = Path(rc.REF)
    if reference is None:
        print("No range-of-motion envelope found. ROM gates skipped.")
    else:
        envelope(reference)
    run = partial(run_job, reference=reference)
    if a.workers == 1:
        results = list(map(run, jobs))
    else:
        with get_context().Pool(min(len(jobs), a.workers), maxtasksperchild=8) as pool:
            results = pool.map(run, jobs, chunksize=1)
    okn = sum(r["ok"] for r in results)
    errs = [(r["job"], r["err"]) for r in results if "err" in r]
    skipped = [r["job"] for r in results if not r["ok"] and "err" not in r]
    score = aggregate(results)
    for act, v in score.items():
        v["fails"] = check(act, v)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    summary = {
        "jobs": len(jobs),
        "ok": okn,
        "errors": errs,
        "unmatched": skipped,
        "rom": reference is not None,
        "gates": {k: v[4] for k, v in GATES.items()},
        "actions": score,
    }
    Path(f"{a.out}.json").write_text(json.dumps(summary, indent=1, allow_nan=False, default=float))
    md = report(score, set(a.only.split(",")) if a.only else None, previous)
    gate_help = "\n".join(f"- **{k}** {v[4]} ({v[2]} {v[3]})" for k, v in GATES.items())
    summary = f"{okn}/{len(jobs)} simulations in {time.time() - t0:.1f}s. {len(errs)} errors, {len(skipped)} unmatched jobs."
    if reference is None:
        summary += " ROM gates skipped."
    Path(f"{a.out}.md").write_text(f"# Realism scorecard\n\n{summary} Failed gates appear in bold.\n\n{md}\n\n## Gates\n{gate_help}\n")
    print(md)
    print(summary)
    if errs or not okn:
        raise SystemExit(f"See {a.out}.json for incomplete simulations")


if __name__ == "__main__":
    main()
