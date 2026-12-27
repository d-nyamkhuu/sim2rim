"""Debug: simulate and render a top-down + side-view animation of the engine output (no Blender)."""

import argparse
import os
import subprocess
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sim2rim.bridge import simulate
from sim2rim.core.skeleton import BONES, J

ap = argparse.ArgumentParser()
ap.add_argument("--dur", type=float, default=20)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--start", default="halfcourt")
ap.add_argument("--outcomes", default="")
ap.add_argument("--out", default="out/topdown.mp4")
ap.add_argument("--fps", type=float, default=30)
ap.add_argument("--video", type=int, default=1)
a = ap.parse_args()
outs = [o for o in a.outcomes.split(",") if o]
res = simulate(duration=a.dur, fps=a.fps, seed=a.seed, start=a.start, outcomes=outs or None)
people, c, frames = res["people"], res["court"], res["frames"]
for e in res["events"]:
    if e["type"] in ("floor_bounce",):
        continue
    print(f"{e['t']:6.2f}s f{e['frame']:4d} {e['type']:18s} team={e['team']} p={e['player']} o={e['other']} {e['attrs']}")
print("score", frames[-1]["score"])
if not a.video:
    sys.exit(0)
os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
temp = tempfile.TemporaryDirectory()
tmp = temp.name
lines = c.line_polylines()
cols = [["tab:blue", "tab:red", "k"][p["team"]] for p in people]
step = 1
for i, fr in enumerate(frames[::step]):
    fig = plt.figure(figsize=(12, 9))
    ax = fig.add_axes([0.03, 0.38, 0.94, 0.6])
    for name, pts, closed, dashed in lines:
        P = np.vstack([pts, pts[:1]]) if closed else pts
        ax.plot(P[:, 0], P[:, 1], "k-", lw=0.6)
    for k, p in enumerate(fr["pos"]):
        ax.plot(p[0], p[1], "o", color=cols[k], ms=9)
        yaw = fr["yaw"][k]
        ax.plot([p[0], p[0] + 0.6 * np.cos(yaw)], [p[1], p[1] + 0.6 * np.sin(yaw)], "-", color=cols[k])
        num = people[k]["number"]
        ax.text(p[0] + 0.3, p[1] + 0.3, f"{num if num is not None and num >= 0 else 'R'} {fr['action'][k][:8]}", fontsize=6)
    bp = fr["ball_pos"]
    ax.plot(bp[0], bp[1], "o", color="orange", ms=6 + bp[2] * 2, mec="k")
    ax.set_xlim(-c.half_length - 2, c.half_length + 2)
    ax.set_ylim(-c.half_width - 2, c.half_width + 2)
    ax.set_aspect("equal")
    evs = [e for e in res["events"] if abs(e["frame"] - i * step) < 45 and e["type"] != "floor_bounce"]
    ax.set_title(
        f"t={fr['t']:.2f} score={fr['score']} ball={fr['ball_state']} holder={fr['ball_holder']} "
        + " | ".join(e["type"] for e in evs if e["frame"] <= i * step)[-120:],
        fontsize=8,
    )
    ax2 = fig.add_axes([0.03, 0.02, 0.94, 0.34])
    for k in range(len(fr["joints"])):
        jt = fr["joints"][k]
        for a_, b_ in BONES:
            p, q = jt[J[a_]], jt[J[b_]]
            ax2.plot([p[0], q[0]], [p[2], q[2]], "-", color=cols[k], lw=0.8)
    ax2.plot(bp[0], bp[2], "o", color="orange", ms=6, mec="k")
    ax2.plot([c.basket_x(-1), c.basket_x(1)], [c.rim_height] * 2, "k+", ms=12)
    ax2.set_xlim(-c.half_length - 2, c.half_length + 2)
    ax2.set_ylim(0, 4.5)
    ax2.set_aspect("equal")
    fig.savefig(f"{tmp}/{i:05d}.png", dpi=70)
    plt.close(fig)
subprocess.run(
    [
        "ffmpeg",
        "-y",
        "-loglevel",
        "error",
        "-framerate",
        str(a.fps / step),
        "-i",
        f"{tmp}/%05d.png",
        "-pix_fmt",
        "yuv420p",
        "-vf",
        "scale=trunc(iw/2)*2:trunc(ih/2)*2",
        a.out,
    ],
    check=True,
)
temp.cleanup()
print("wrote", a.out)
