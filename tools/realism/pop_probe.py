"""Count abrupt pelvis-relative joint movements by gait, takeoff or landing and body part."""

import argparse
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import median

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from sim2rim import simulate
from sim2rim.core.skeleton import J, JOINTS


def measure(frames, fps):
    pose = np.stack([f["joints"] for f in frames]).astype(float)
    offsets = pose - pose[:, :, J["pelvis"], None]
    speed = np.linalg.norm(np.diff(offsets, axis=0), axis=-1) * fps
    continuous = np.array([not f["cut"] for f in frames[1:]], dtype=bool)
    rows = []
    for t, pid in np.argwhere((speed.max(axis=-1) > 14) & continuous[:, None]):
        frame = frames[t + 1]
        change = bool(frame["airborne"][pid] != frames[t]["airborne"][pid])
        joint = JOINTS[speed[t, pid].argmax()].removeprefix("l_").removeprefix("r_")
        rows.append((frame["loco"][pid], change, joint, float(np.linalg.norm(frame["vel"][pid, :2]))))
    return rows, int(continuous.sum() * pose.shape[1])


def job(request):
    start, seed = request
    result = simulate(duration=8, fps=30, seed=seed, start=start)
    return measure(result["frames"], result["fps"])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=16)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args(argv)
    if min(args.seeds, args.workers) < 1:
        parser.error("Expected positive seed and worker counts")
    jobs = [(name, seed) for name in ("halfcourt", "transition") for seed in range(args.seeds)]
    jobs.extend((name, seed) for name in ("onehand_dunk", "finger_roll") for seed in range(args.seeds // 2))
    if args.workers == 1:
        batches = list(map(job, jobs))
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            batches = list(pool.map(job, jobs))
    by_joint = defaultdict(list)
    total = count = 0
    for rows, n in batches:
        total += n
        count += len(rows)
        for gait, change, joint, speed in rows:
            by_joint[gait, change, joint].append(speed)
    print(f"pops {count} in {total} player-frames ({count * 10000 / total:.2f} per 10k)")
    for (gait, change, joint), speeds in sorted(by_joint.items(), key=lambda item: -len(item[1])):
        print(f"{len(speeds):5} gait {gait:10} takeoff/landing {str(change):5} joint {joint:8} speed p50 {median(speeds):.1f} m/s")


if __name__ == "__main__":
    main()
