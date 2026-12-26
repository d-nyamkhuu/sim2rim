"""Content fingerprints shared by the simulation and downstream clip stages."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable
from pathlib import Path

import numpy as np


def file_digest(path: Path) -> str:
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _encode(value):
    if isinstance(value, (np.generic, np.ndarray)):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Cannot fingerprint {type(value).__name__}")


def stage_key(stage: str, metadata: dict, *, sources: Iterable[Path] = ()) -> str:
    """Include upstream keys in metadata. Source paths can move between workers."""
    code = sorted((Path(p).name, file_digest(p)) for p in sources)
    payload = json.dumps([stage, metadata, code], sort_keys=True, default=_encode, allow_nan=False)
    return hashlib.sha256(payload.encode()).hexdigest()
