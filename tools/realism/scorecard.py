"""Realism scorecard: every sim action scored on joint-level gates (no Blender, all cores).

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
from multiprocessing import get_context

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

from sim2rim.scorecard import (  # noqa: E402, F401
    ARM, BODY, EXEMPT, GATES, GRIP, PALM, ROM, ROM_JOINT_DEG, ROM_POSE_RATIO, R_BALL,
    aggregate, check, flight_error, frame_metrics,
)

_ENV = None


def _rom():
    """(rom_check module, Envelope) or (module, None) when the envelope has not been built."""
    global _ENV
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import rom_check
    if _ENV is None:
        _ENV = rom_check.Envelope() if rom_check.available() else False
    return rom_check, (_ENV or None)


def rom_metrics(frames, acts=None, job=None):
    """[T, P, 2] (worst joint excess deg, worst pose ratio) and the flagged runs (action, kind, value, what, job,
    pid, first, last, worst frame); nan / [] without the envelope."""
    rc, env = _rom()
    jt = np.stack([f["joints"] for f in frames]).astype(np.float64)
    T, P = jt.shape[:2]
    out = np.full((T, P, 2), np.nan)
    runs = []
    if env is None:
        return out, runs
    fs = rc.frame_scores(env, jt)
    out[..., 0], out[..., 1] = fs["joint"], fs["pose"]
    for pid in range(P):
        for k, (key, lim, what) in enumerate((("joint", ROM_JOINT_DEG, "joint_what"), ("pose", ROM_POSE_RATIO, "pose_what"))):
            v = fs[key][:, pid]
            for a, b in rc._runs(v > lim):
                w = a + int(np.argmax(v[a:b + 1]))
                runs.append((str(acts[w, pid]) if acts is not None else "", key, round(float(v[w]), 2), str(fs[what][w, pid]),
                             list(job) if job else None, pid, a, b, w))
    return out, runs


def run_job(job):
    start, seed, event, dur = job
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    from sim2rim.sim.runner import simulate
    from sim2rim.sim.events import EventNotFound
    t0 = time.time()
    try:
        r = simulate(duration=dur, fps=30, seed=seed, start=start, required_event=event, max_event_attempts=3 if event else 1)
    except EventNotFound:
        return dict(job=job, ok=False, sec=time.time() - t0)
    except Exception as e:                                                          # keep the batch going
        return dict(job=job, ok=False, err=f"{type(e).__name__}: {e}", sec=time.time() - t0)
    fr = r["frames"]
    body, arms, palm = frame_metrics(fr, 30, [p.body.height for p in r["game"].people], r["events"], r["game"].c.ball_radius)
    acts = np.array([[str(a) for a in f["action"]] for f in fr])
    rom, rom_runs = rom_metrics(fr, acts, job)
    kinds = [p.kind for p in r["game"].people]
    return dict(job=job, ok=True, acts=acts, kinds=kinds, body=body.astype(np.float32), arms=arms.astype(np.float32),
                palm=palm.astype(np.float32), rom=rom.astype(np.float32), rom_runs=rom_runs, sec=time.time() - t0)


def default_jobs(seeds=4, dur=8.0):
    from sim2rim.sim.scenarios import SCENARIO_STARTS
    jobs = []
    for s in range(seeds * 4):
        jobs.append(("halfcourt", s, None, dur))
    for st in ("transition", "inbound", "jump_ball", "free_throw"):
        jobs += [(st, s, None, dur) for s in range(seeds)]
    for st in SCENARIO_STARTS:
        jobs += [(st, s, None, dur) for s in range(max(2, seeds // 2))]
    for ev in ("dunk", "alley_oop", "make_hook", "make_floater", "make_layup", "block", "steal_pass", "steal_dribble",
               "putback", "rebound", "pass:bounce", "pass:overhead", "pass:skip", "pump_fake", "contest", "deflection"):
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
        for name, (metric, pct, *_ ) in GATES.items():
            x = f.get(name)
            cur = v.get(metric) if pct is None else (v.get(f"{metric}_pct") or {}).get(str(pct))
            txt = "-" if cur is None else (f"{cur:.2f}" if abs(cur) < 10 else f"{cur:.0f}")
            if compare and a in compare:
                cv = compare[a]
                old = cv.get(metric) if pct is None else (cv.get(f"{metric}_pct") or {}).get(str(pct))
                if old is not None and cur is not None and abs(old - cur) > 1e-6:
                    txt = f"{(f'{old:.2f}' if abs(old) < 10 else f'{old:.0f}')}→{txt}"
            cells.append(f"**{txt}**" if x is not None else txt)
        lines.append(f"| {a} | {v['share']*100:.1f}% | {len(f)} | " + " | ".join(cells) + " |")
    worst = [(a, v) for a, v in rows if v.get("rom_worst") and (not only or a in only)]
    if worst:
        lines += ["", "## Worst range-of-motion flags", "",
                  "Per action, the worst runs of flagged frames (joint: degrees outside the real range; pose: distance "
                  "over the threshold). Re-run a job with `simulate(start=..., seed=..., required_event=...)` and look "
                  "at the player and frame given, or `rom_check.py clip` on its render.", "",
                  "| action | kind | value | what | job | player | frames (worst) |", "|---|---|---|---|---|---|---|"]
        for a, v in sorted(worst, key=lambda kv: -(kv[1].get("rom_joint_out") or 0) - (kv[1].get("rom_pose_out") or 0)):
            for (_, kind, val, what, job, pid, f0, f1, w) in v["rom_worst"]:
                unit = " deg" if kind == "joint" else "x"
                lines.append(f"| {a} | {kind} | {val}{unit} | {what} | {job} | p{pid} | {f0}-{f1} ({w}) |")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=4)
    ap.add_argument("--dur", type=float, default=8.0)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--out", default=os.path.join(ROOT, "out/_dev/realism/scorecard"))
    ap.add_argument("--compare")
    ap.add_argument("--only")
    a = ap.parse_args()
    jobs = default_jobs(a.seeds, a.dur)
    t0 = time.time()
    if _rom()[1] is None:
        print("rom_check envelope missing (python tools/realism/rom_check.py build ...): rom gates skipped")
    with get_context("fork").Pool(a.workers, maxtasksperchild=8) as pool:
        results = pool.map(run_job, jobs, chunksize=1)
    okn = sum(r["ok"] for r in results)
    errs = [r for r in results if r.get("err")]
    score = aggregate(results)
    for act, v in score.items():
        v["fails"] = check(act, v)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out + ".json", "w") as f:
        json.dump(dict(jobs=len(jobs), ok=okn, errors=[(list(r["job"]), r["err"]) for r in errs], gates={k: v[4] for k, v in GATES.items()},
                       actions=score), f, indent=1, default=float)
    cmp = json.load(open(a.compare))["actions"] if a.compare else None
    md = report(score, set(a.only.split(",")) if a.only else None, cmp)
    gate_help = "\n".join(f"- **{k}**: {v[4]} ({v[2]} {v[3]})" for k, v in GATES.items())
    with open(a.out + ".md", "w") as f:
        f.write(f"# Realism scorecard\n\n{okn}/{len(jobs)} sims, {time.time()-t0:.0f}s. Bold = gate failed.\n\n{md}\n\n## Gates\n{gate_help}\n")
    print(md)
    nfail = sum(bool(v["fails"]) for v in score.values())
    print(f"\n{okn}/{len(jobs)} sims ok, {len(errs)} errors, {len(score)} actions, {nfail} with failed gates, {time.time()-t0:.0f}s -> {a.out}.md")
    for r in errs[:5]:
        print("error", r["job"], r["err"])


if __name__ == "__main__":
    main()
