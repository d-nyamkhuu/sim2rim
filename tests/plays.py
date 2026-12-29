"""Find the play a test needs, instead of assuming who does what at a seed.

Tuning the engine moves players around, so a fixed seed can stop showing the
situation under test. These helpers name that situation and fail with the
reason, so a missing play is not mistaken for a broken pose.
"""
import numpy as np

from sim2rim.engine.timeline import J


def rebound(replay, lateral=0., margin=45):
    """Return (actor, tick, far arm prefix) of the first rebound caught this far to one side.

    `lateral` is in metres from the pelvis along the shoulder line, and `margin`
    is the number of recorded ticks required before the catch.
    """
    seen = []
    for event in replay.events:
        if event["type"] != "rebound" or event["tick"] < margin:
            continue
        actor, tick = event["actor"], event["tick"]
        pose = replay.joints[tick, actor].astype(float)
        across = pose[J["r_shoulder"]]-pose[J["l_shoulder"]]
        offset = float((replay.ball[tick]-pose[J["pelvis"]]) @ across/np.linalg.norm(across))
        if abs(offset) >= lateral:
            return actor, tick, "r_" if offset < 0 else "l_"
        seen.append(round(offset, 2))
    raise AssertionError(f"Seed {replay.meta['seed']} no longer shows a rebound at least {lateral} m to one side "
                         f"(offsets {seen}). Choose another seed.")
