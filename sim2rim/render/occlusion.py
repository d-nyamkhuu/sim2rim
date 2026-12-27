"""Surface probes for the ray-cast occlusion pass."""
import numpy as np


def surface_indices(count, budget, rng, *, refine=False, frame=0, actor=0):
    """Sample on-screen vertices uniformly, keeping extra probes local to this actor.

    A foreground hit at a joint is evidence of overlap, not a measurement of
    its area. Use it to increase the number of independent surface probes.
    Sampling the remaining vertices without replacement avoids duplicate votes.
    """
    first = rng.choice(count, min(count, budget), replace=False)
    if not refine or len(first) == count:
        return first
    remaining = np.ones(count, dtype=bool)
    remaining[first] = False
    pool = np.flatnonzero(remaining)
    # Extra rays must not perturb sampling for other tracks, frames or views.
    local = np.random.default_rng([frame, actor, 7103])
    extra = local.choice(pool, min(len(pool), 4 * budget), replace=False)
    return np.concatenate((first, extra))
