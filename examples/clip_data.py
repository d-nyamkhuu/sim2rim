"""Split checks shared by local bulk clips and materialized Hub subsets."""

from __future__ import annotations

import json
from pathlib import Path


def check_groups(rows: list[dict]) -> None:
    """A seed, world, or synchronized rig must have a single split owner."""
    owners = {}
    for row in rows:
        split = row["split"]
        for key in ("seed", "world_input_key", "multiview_group"):
            value = row.get(key)
            if value is None or value == "":
                continue
            if key == "multiview_group":
                value = str(value).removeprefix(split + "_")
            previous = owners.setdefault((key, str(value)), split)
            if previous != split:
                raise ValueError(f"{key}={value} appears in both {previous} and {split}")


def metadata(clip: Path) -> dict:
    for name in ("scene.json", "labels/clip.json"):
        source = clip / name
        if source.is_file():
            return json.loads(source.read_text())
    raise ValueError(f"No scene.json or labels/clip.json in {clip}")


def clip_dirs(root: Path, split: str) -> list[Path]:
    """Discover all views, checking split membership before sampling any frames."""
    clips = root / "clips"
    manifest = root / "manifest.json"
    rows = json.loads(manifest.read_text()) if manifest.is_file() else []
    selected = []
    for part in sorted(p for p in clips.iterdir() if p.is_dir()):
        for group in sorted(p for p in part.iterdir() if p.is_dir()):
            views = group / "views"
            paths = sorted(p for p in views.iterdir() if p.is_dir()) if views.is_dir() else [group]
            for clip in paths:
                scene = metadata(clip)
                if scene.get("seed") is None and not scene.get("world_input_key"):
                    raise ValueError(f"No seed or world_input_key for split checks in {clip}")
                rows.append(dict(split=part.name, seed=scene.get("seed"), world_input_key=scene.get("world_input_key")))
                if part.name == split:
                    selected.append(clip)
    check_groups(rows)
    return selected


def require_samples(train, val, task: str) -> None:
    for name, items in (("train", train), ("val", val)):
        if not len(items):
            raise ValueError(f"No {task} samples in {name}. Supply separate populated train and val splits.")
