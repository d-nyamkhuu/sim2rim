"""Headless engine sweep: every start mode x every outcome x seeds, with consistency assertions."""

import os
import sys
import traceback
from collections import Counter, defaultdict
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sim2rim.bridge import OUTCOMES, simulate
from sim2rim.core.skeleton import J
from sim2rim.sim.events import event_selector, matching_event

STARTS = ["halfcourt", "jump_ball", "inbound", "transition", "free_throw"]
PACE = float(os.environ.get("SIM2RIM_PACE", "1.0"))


def run(args):
    start, outcome, seed, dur = args
    try:
        res = simulate(
            duration=dur, fps=30, seed=seed, start=start, outcomes=[outcome], defense="zone" if seed % 4 == 3 else "man", pace=PACE
        )
    except Exception:  # noqa: BLE001 - report each candidate failure without aborting the batch
        return {"args": args, "error": traceback.format_exc()}
    c = res["court"]
    probs = []
    J_ = np.stack([f["joints"] for f in res["frames"]])
    B = np.stack([f["ball_pos"] for f in res["frames"]])
    if not np.isfinite(J_).all() or not np.isfinite(B).all():
        probs.append("nan")
    # shots resolve
    evs = [e for e in res["events"] if e["observed"]]
    open_shot = None
    for e in evs:
        if e["type"] == "shot":
            if open_shot is not None:
                probs.append(f"shot@{open_shot:.2f} unresolved before next shot @{e['t']:.2f}")
            open_shot = e["t"]
        elif e["type"] in ("made", "missed", "block") and open_shot is not None:
            open_shot = None
    # score
    pts = [0, 0]
    for e in evs:
        if e["type"] == "made":
            pts[e["team"]] += e["attrs"].get("points", 0)
    if pts != list(res["frames"][-1]["score"]):
        probs.append(f"score {res['frames'][-1]['score']} vs made {pts}")
    # held ball in hands
    bad = 0
    bad_t = []
    for f in res["frames"]:
        h = f["ball_holder"]
        if h >= 0 and f["ball_state"] == "held":
            jt = f["joints"][h]
            dmin = min(np.linalg.norm(jt[J["l_hand"]] - f["ball_pos"]), np.linalg.norm(jt[J["r_hand"]] - f["ball_pos"]))
            if dmin > 0.30:
                bad += 1
                bad_t.append(round(f["t"], 2))
        if h >= 0 and f["ball_state"] == "dribble" and np.linalg.norm(f["pos"][h] - f["ball_pos"][:2]) > 1.3:
            bad += 1
    if bad > 3:
        probs.append(f"ball away from holder in {bad} frames {bad_t[:6]}")
    # people inside the arena, not overlapping wildly
    P = np.stack([f["pos"] for f in res["frames"]])
    if np.abs(P[..., 0]).max() > c.half_length + 4 or np.abs(P[..., 1]).max() > c.half_width + 4:
        probs.append("person far out of bounds")
    types = Counter(e["type"] for e in evs)
    return {"args": args, "probs": probs, "types": dict(types), "hit": matching_event(evs, event_selector(outcome)) is not None}


if __name__ == "__main__":
    seeds = [int(s) for s in (sys.argv[1].split(",") if len(sys.argv) > 1 else ["0", "1"])]
    dur = float(sys.argv[2]) if len(sys.argv) > 2 else 15.0
    jobs = [(s, o, seed, dur) for s in STARTS for o in OUTCOMES for seed in seeds]
    with Pool(min(os.cpu_count() or 1, 14)) as pool:
        results = pool.map(run, jobs, chunksize=1)
    errs = [r for r in results if "error" in r]
    probs = [r for r in results if r.get("probs")]
    hits = defaultdict(list)
    for r in results:
        if "hit" in r:
            hits[r["args"][1]].append(r["hit"])
    print(f"runs={len(results)} errors={len(errs)} with_problems={len(probs)}")
    for r in errs[:6]:
        print("ERROR", r["args"], r["error"][-900:])
    for r in probs[:25]:
        print("PROB", r["args"], r["probs"])
    print("outcome realisation rate:")
    for o, v in sorted(hits.items()):
        print(f"  {o:18s} {np.mean(v):.2f} ({len(v)})")
    sys.exit(bool(errs or probs or any(not r.get("hit") for r in results)))
