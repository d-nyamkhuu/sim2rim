"""Engine check of the game-phase scenarios (no rendering): python tools/scenario_check.py [seeds] [duration]"""

import os
import sys
from collections import Counter

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sim2rim.bridge import simulate
from sim2rim.core.skeleton import J

EXPECT = {
    "pregame_warmup": ["warmup", "shot"],
    "tipoff": ["period_start", "jump_ball"],
    "timeout": ["timeout"],
    "break": ["break"],
    "period_end": ["period_end"],
    "game_end": ["game_end", "handshake"],
}


def check(st, seed, dur):
    r = simulate(duration=dur, fps=30, seed=seed, start=st, pace=1.5)
    jt = np.stack([f["joints"] for f in r["frames"]])
    P = jt[:, :, J["pelvis"], :2]
    D = np.linalg.norm(P[:, :, None] - P[:, None], axis=-1)
    D[:, range(P.shape[1]), range(P.shape[1])] = 9
    types = Counter(e["type"] for e in r["events"])
    miss = [e for e in EXPECT[st] if e not in types]
    c = r["court"]
    oob = float(max(np.abs(P[..., 0]).max() - c.half_length, np.abs(P[..., 1]).max() - c.half_width))
    B = np.stack([f["ball_pos"] for f in r["frames"]])
    cut = np.array([f.get("cut", False) for f in r["frames"]])
    step = np.linalg.norm(B[1:] - B[:-1], axis=-1)
    step[cut[1:]] = 0
    jump = float(step.max())  # 30 fps: a 20 m/s pass moves 0.67 m per frame
    ok = np.isfinite(jt).all() and not miss and D.min() > 0.36 and oob < 4.0 and jump < 0.9
    print(
        f"{'ok ' if ok else 'BAD'} {st:15s} seed {seed} minsep {D.min():.2f} beyond-lines {oob:.1f} m ball-step {jump:.2f} m @f{int(step.argmax()) + 1} missing {miss} "
        f"events {dict(types.most_common(7))}"
    )
    return bool(ok)


if __name__ == "__main__":
    seeds = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    dur = float(sys.argv[2]) if len(sys.argv) > 2 else 20.0
    bad = sum(not check(st, seed, dur) for st in EXPECT for seed in range(seeds))
    print("problems:", bad)
    sys.exit(bool(bad))
