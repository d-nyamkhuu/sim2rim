"""Deterministic, semantically named child RNG streams derived from a root seed."""
from __future__ import annotations

import hashlib
import numpy as np


def _tag_int(parts: tuple) -> int:
    key = ":".join(str(p) for p in parts).encode("utf-8")
    return int.from_bytes(hashlib.blake2b(key, digest_size=8).digest(), "little")


class SeedStreams:
    """Derive independent, reproducible NumPy RNG streams by semantic name.

    Example::
        rngs = SeedStreams(seed=7)
        floor_rng = rngs["floor"]
        kit_rng = rngs["kit", pid]
    """

    def __init__(self, seed: int):
        self.seed = int(seed)

    def __getitem__(self, key: str | tuple) -> np.random.Generator:
        parts = key if isinstance(key, tuple) else (key,)
        return np.random.default_rng(np.random.SeedSequence([self.seed, _tag_int(parts)]))

    def child(self, *parts) -> np.random.Generator:
        return self[parts]


class U(tuple):
    """Uniform float range `(lo, hi)` for `sample_spec`."""


class I(tuple):
    """Integer range `(lo, hi)` for `sample_spec`."""


class C(tuple):
    """Discrete choice options for `sample_spec`."""


def sample_spec(rng: np.random.Generator, spec: dict) -> dict:
    """Evaluate a declarative sampling dict in exact insertion order (preserving RNG parity)."""
    out = {}
    for k, v in spec.items():
        if isinstance(v, U):
            out[k] = float(rng.uniform(*v))
        elif isinstance(v, I):
            out[k] = int(rng.integers(*v))
        elif isinstance(v, C):
            val = rng.choice(v)
            out[k] = str(val) if isinstance(v[0], str) else float(val)
        elif callable(v):
            out[k] = v(rng)
        else:
            out[k] = v
    return out
