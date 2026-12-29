"""Bulk dataset generation layer: declarative recipes, stratification, resume, and sharded export.

Designed for multi-hour training runs (e.g. 10+ hours / 1M+ frames) across
local multi-GPU workstations and servers without local RAM/inode bottlenecks.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass, field, replace
from fractions import Fraction
from itertools import zip_longest
import hashlib
import json
import math
import os
from pathlib import Path
import shutil

import numpy as np

from ..core.paths import SCENE_FILE
from ..engine.timeline import HZ

from ..backends import get_backend
from ..camera import CAMERA_TYPES
from ..clip import publication_lock, view_dirs
from ..pipeline import PHASES, ClipConfig, ENVIRONMENTS, is_clip_done, is_phase_done
from ..sim.events import event_selector
from ..bridge import DEFENSE_SCHEMES
from .hf import export_hf_dataset
from .publication import staged_dataset

ALL_FORMATS = ("coco", "yolo", "mot", "tracknet", "events", "ava", "court", "crops", "play_by_play")
TASKS: dict[str, tuple[str, ...]] = {
    "detect": ("coco", "yolo"),
    "pose": ("coco", "yolo"),
    "seg": ("coco", "court"),
    "track": ("mot", "tracknet"),
    "ball": ("tracknet",),
    "court": ("coco", "yolo", "court"),
    "events": ("events",),
    "action": ("ava", "events"),
    "reid": ("crops",),
    "video": (),
    "all": ALL_FORMATS,
}
_VALID_ENVS = sorted(set(ENVIRONMENTS))
_VALID_CAMS = tuple(CAMERA_TYPES) + ("director",)
_VALID_COURTS = ("nba", "wnba", "ncaa", "fiba")
_VALID_DEFENSES = DEFENSE_SCHEMES


def resolve_formats(tasks: list[str] | tuple[str, ...] | None = None,
                    formats: list[str] | tuple[str, ...] | None = None) -> tuple[list[str], bool]:
    """Resolve high-level ML `--tasks` and explicit `--formats` into `(formats_list, video_only)`."""
    chosen: set[str] = set()
    video_only_only = False
    if tasks:
        bad = [t for t in tasks if t not in TASKS]
        if bad:
            raise ValueError(f"Unknown task(s) {bad}. Valid: {', '.join(TASKS)}")
        for t in tasks:
            chosen.update(TASKS[t])
        video_only_only = set(tasks) == {"video"} and not formats
    if formats:
        bad = [f for f in formats if f not in ALL_FORMATS]
        if bad:
            raise ValueError(f"Unknown format(s) {bad}. Valid: {', '.join(ALL_FORMATS)}")
        chosen.update(formats)
    if video_only_only:
        return [], True
    if not tasks and not formats:
        return list(ClipConfig().formats), False
    return [f for f in ALL_FORMATS if f in chosen], False


def parse_mix(spec: str | dict | None) -> dict[str, float] | None:
    """Parse `'arena=0.5,gym=0.3,outdoor=0.2'` or a `{key: weight}` dict."""
    if spec is None or spec == "":
        return None
    if isinstance(spec, dict):
        out = {str(k).strip(): float(v) for k, v in spec.items()}
    else:
        out = {}
        for part in str(spec).split(","):
            part = part.strip()
            if not part:
                continue
            if "=" not in part:
                raise ValueError(f"Mix entry {part!r} must be 'key=weight'")
            k, v = part.split("=", 1)
            out[k.strip()] = float(v.strip())
    if not out or any(not math.isfinite(v) or v <= 0 for v in out.values()):
        raise ValueError(f"Mix weights must be positive: {spec!r}")
    return out


def parse_splits(spec: str | dict | None) -> dict[str, tuple[int, int]] | None:
    """Parse explicit split seed ranges: `'train=0:3600,val=100000:450,test=200000:450'`."""
    if spec is None or spec == "":
        return None
    if isinstance(spec, dict):
        out = {str(k).strip(): (int(v[0]), int(v[1])) for k, v in spec.items()}
    else:
        out = {}
        for part in str(spec).split(","):
            part = part.strip()
            if not part:
                continue
            if "=" not in part or ":" not in part:
                raise ValueError(f"Split entry {part!r} must be 'name=seed0:count'")
            name, rng_s = part.split("=", 1)
            s0, cnt = rng_s.split(":", 1)
            out[name.strip()] = (int(s0.strip()), int(cnt.strip()))
    check_split_ranges(out)
    return out


def parse_worker_slice(spec: str | tuple | list | None) -> tuple[int, int] | None:
    """Parse `'k/N'` (0-based worker index out of N total workers) for multi-machine bulk slicing."""
    if spec is None or spec == "":
        return None
    if isinstance(spec, (tuple, list)):
        if len(spec) != 2:
            raise ValueError(f"worker_slice must be (index, total), got {spec!r}")
        k, n = int(spec[0]), int(spec[1])
    else:
        if "/" not in str(spec):
            raise ValueError(f"worker_slice must be 'k/N' (e.g. '0/4'), got {spec!r}")
        ks, ns = str(spec).split("/", 1)
        k, n = int(ks.strip()), int(ns.strip())
    if n < 1 or not (0 <= k < n):
        raise ValueError(f"worker_slice {k}/{n} invalid: require N >= 1 and 0 <= k < N")
    return k, n


def check_split_ranges(splits: dict[str, tuple[int, int]]) -> None:
    """Reject empty splits and overlapping seed ranges (identical clips would leak across splits)."""
    if not splits or any(int(cnt) <= 0 for _, cnt in splits.values()):
        raise ValueError(f"Split counts must be positive: {splits!r}")
    ranges = sorted((int(s0), int(s0) + int(cnt), name) for name, (s0, cnt) in splits.items())
    for (_, a1, na), (b0, _, nb) in zip(ranges, ranges[1:]):
        if a1 > b0:
            raise ValueError(f"Splits {na!r} and {nb!r} overlap in seed range")


def allocate_counts(n: int, weights: dict[str, float], *, allow_remainder: bool = False) -> dict[str, int]:
    """Deterministic largest-remainder apportionment summing to `n` (or `<= n` if `allow_remainder`)."""
    if n <= 0 or not weights:
        return {}
    total_w = sum(weights.values())
    if allow_remainder:
        if total_w > 1.0 + 1e-9:
            raise ValueError(f"Event mix shares must sum to <= 1.0 (got {total_w:.3f})")
        exact = {k: v * n for k, v in weights.items()}
        floors = {k: int(math.floor(x)) for k, x in exact.items()}
        target = min(n, int(round(total_w * n)))
    else:
        exact = {k: (v / total_w) * n for k, v in weights.items()}
        floors = {k: int(math.floor(x)) for k, x in exact.items()}
        target = n
    rem = target - sum(floors.values())
    order = sorted(weights, key=lambda k: (exact[k] - floors[k], k), reverse=True)
    for k in order[:max(0, rem)]:
        floors[k] += 1
    return floors


def _stratified_column(n: int, weights: dict[str, float] | None, *, seed_key: tuple,
                       allow_remainder: bool = False) -> list:
    if not weights:
        return [None] * n
    counts = allocate_counts(n, weights, allow_remainder=allow_remainder)
    col = [k for k, c in counts.items() for _ in range(c)]
    if allow_remainder:
        col.extend([None] * (n - len(col)))
    h = int(hashlib.blake2b(repr(seed_key).encode(), digest_size=8).hexdigest(), 16)
    rng = np.random.default_rng(h)
    idx = rng.permutation(len(col))
    return [col[i] for i in idx]


@dataclass
class BulkSpec:
    """Declarative specification for a bulk synthetic dataset run."""
    out_dir: str
    hours: float | None = None
    n_clips: int | None = None
    seed0: int = 0
    splits: dict[str, tuple[int, int]] | None = None
    split_ratios: dict[str, float] = field(default_factory=lambda: {"train": 0.8, "val": 0.1, "test": 0.1})
    split_seed_stride: int = 1_000_000
    env_mix: dict[str, float] | None = None
    camera_mix: dict[str, float] | None = None
    event_mix: dict[str, float] | None = None
    court_mix: dict[str, float] | None = None
    defense_mix: dict[str, float] | None = None
    tasks: list[str] | None = None
    formats: list[str] | None = None
    base: ClipConfig = field(default_factory=lambda: ClipConfig(overlay=False, prune_intermediates=True))
    shard_size: int = 100
    hf_export: bool = False
    phase: str = "all"
    worker_slice: tuple[int, int] | None = None
    merge: bool = True
    resume: bool = True
    retries: int = 2

    def outputs(self):
        """Use recipe-level selections first, preserving an explicit base-only format list."""
        if not self.tasks and self.formats is None:
            formats, video_only = list(self.base.formats), self.base.video_only
            resolve_formats(formats=formats)
        else:
            formats, video_only = resolve_formats(self.tasks, self.formats)
        return ([], True) if video_only or self.base.video_only else (formats, False)

    def validate(self) -> None:
        if self.phase not in PHASES:
            raise ValueError(f"Unknown phase {self.phase!r}. Valid: {', '.join(PHASES)}")
        if self.worker_slice is not None:
            parse_worker_slice(self.worker_slice)
        cameras = self.base.cameras or []
        if len(set(cameras)) != len(cameras) or any(camera not in _VALID_CAMS for camera in cameras):
            raise ValueError("cameras must contain distinct supported camera names")
        if self.base.camera is not None and self.base.camera not in _VALID_CAMS:
            raise ValueError(f"Unknown camera {self.base.camera!r}")
        if self.outputs()[1] and not self.base.render:
            raise ValueError("Video-only tasks require rendering")
        if not all(math.isfinite(v) and v > 0 for v in (self.base.duration, self.base.fps)):
            raise ValueError("Duration and FPS must be positive and finite")
        for mix in (self.split_ratios, self.env_mix, self.camera_mix, self.event_mix, self.court_mix, self.defense_mix):
            if mix is not None:
                parse_mix(mix)
        for split in self.splits if self.splits is not None else self.split_ratios:
            if not split or split in (".", "..") or "/" in split or "\\" in split:
                raise ValueError(f"Invalid split name {split!r}")
        if not (0.0 <= float(self.base.scenario_share) <= 1.0):
            raise ValueError(f"scenario_share must be in [0, 1] (got {self.base.scenario_share})")
        if not self.base.id_pass and self.tasks and "seg" in self.tasks:
            raise ValueError("--no-id-pass cannot be combined with --tasks seg (segmentation requires the ID pass)")
        if self.env_mix and (bad := [k for k in self.env_mix if k not in _VALID_ENVS]):
            raise ValueError(f"Unknown environment(s) in env_mix: {bad}. Valid: {_VALID_ENVS}")
        if self.camera_mix and (bad := [k for k in self.camera_mix if k not in _VALID_CAMS]):
            raise ValueError(f"Unknown camera(s) in camera_mix: {bad}. Valid: {list(_VALID_CAMS)}")
        if self.court_mix and (bad := [k for k in self.court_mix if k not in _VALID_COURTS]):
            raise ValueError(f"Unknown court(s) in court_mix: {bad}. Valid: {list(_VALID_COURTS)}")
        if self.defense_mix and (bad := [k for k in self.defense_mix if k not in _VALID_DEFENSES]):
            raise ValueError(f"Unknown defense(s) in defense_mix: {bad}. Valid: {list(_VALID_DEFENSES)}")
        if self.event_mix:
            if sum(self.event_mix.values()) > 1.0 + 1e-9:
                raise ValueError(f"event_mix shares must sum to <= 1.0 (got {sum(self.event_mix.values()):.3f})")
            for ev in self.event_mix:
                event_selector(ev)
        if self.splits is None and self.n_clips is None and self.hours is None:
            raise ValueError("BulkSpec requires one of `hours`, `n_clips`, or `splits`")
        if self.shard_size < 1:
            raise ValueError("shard_size must be >= 1")
        if self.splits is not None:
            check_split_ranges(self.splits)
        else:
            if self._total_clips() < 1:
                raise ValueError("Number of clips must be positive")
            counts = allocate_counts(int(self._total_clips()), self.split_ratios)
            if counts and max(counts.values()) > self.split_seed_stride:
                raise ValueError(f"A split needs {max(counts.values())} seeds but split_seed_stride is "
                                 f"{self.split_seed_stride}; splits would overlap. Raise split_seed_stride.")

    def _total_clips(self) -> int:
        if self.n_clips is not None:
            return self.n_clips
        return math.ceil(self.hours * 3600.0 / (self.base.duration * max(1, len(self.base.cameras or ()))))

    def to_dict(self) -> dict:
        d = asdict(self)
        d["out_dir"] = os.fspath(self.out_dir)
        if d["splits"] is not None:
            d["splits"] = {k: list(v) for k, v in d["splits"].items()}
        if d["worker_slice"] is not None:
            d["worker_slice"] = list(d["worker_slice"])
        return d

    @classmethod
    def from_json(cls, path: str | Path, **overrides) -> BulkSpec:
        raw = json.loads(Path(path).read_text())
        if isinstance(raw.get("base"), dict):
            raw["base"] = ClipConfig(**raw["base"])
        if isinstance(raw.get("splits"), dict):
            raw["splits"] = {k: (int(v[0]), int(v[1])) for k, v in raw["splits"].items()}
        if raw.get("worker_slice") is not None:
            raw["worker_slice"] = parse_worker_slice(raw["worker_slice"])
        raw.update({k: v for k, v in overrides.items() if v is not None})
        return cls(**raw)


def plan_bulk(spec: BulkSpec) -> list[dict]:
    """Deterministically materialize every clip job in a `BulkSpec` into manifest rows."""
    spec.validate()
    formats, video_only = spec.outputs()
    base = replace(spec.base, formats=formats, video_only=video_only)

    if spec.splits is not None:
        schedule = [(name, s0, cnt) for name, (s0, cnt) in spec.splits.items()]
    else:
        counts = allocate_counts(int(spec._total_clips()), spec.split_ratios)
        schedule = [(name, spec.seed0 + i * spec.split_seed_stride, cnt)
                    for i, (name, cnt) in enumerate(counts.items()) if cnt > 0]

    rows: list[dict] = []
    for split, s0, cnt in schedule:
        envs = _stratified_column(cnt, spec.env_mix, seed_key=(split, s0, "env"))
        cams = [None] * cnt if base.cameras else _stratified_column(cnt, spec.camera_mix, seed_key=(split, s0, "cam"))
        events = _stratified_column(cnt, spec.event_mix, seed_key=(split, s0, "event"), allow_remainder=True)
        courts = _stratified_column(cnt, spec.court_mix, seed_key=(split, s0, "court"))
        defenses = _stratified_column(cnt, spec.defense_mix, seed_key=(split, s0, "defense"))
        for i in range(cnt):
            seed = s0 + i
            over = {"seed": seed, "split": split}
            if envs[i] is not None:
                over["environment"] = envs[i]
            if cams[i] is not None:
                over["camera"] = cams[i]
            if events[i] is not None:
                over["required_event"] = events[i]
            if courts[i] is not None:
                over["court"] = courts[i]
            if defenses[i] is not None:
                over["defense"] = defenses[i]
            cfg = replace(base, **over)
            rows.append(dict(
                clip_id=f"{split}_{seed:07d}",
                split=split,
                seed=seed,
                rel_dir=f"clips/{split}/clip_{seed:07d}",
                config=asdict(cfg),
            ))
    return rows


def summarize_plan(rows: list[dict]) -> dict:
    """Compute aggregate clip/frame/hour and stratification summaries for a manifest."""
    if not rows:
        return dict(total_clips=0, total_views=0, total_hours=0.0, total_frames=0, splits={})
    splits: dict[str, dict] = {}
    envs, cams, events, courts = Counter(), Counter(), Counter(), Counter()
    total_sec = total_frames = total_views = 0
    for r in rows:
        c = r["config"]
        nv = max(1, len(c.get("cameras") or ()))
        dur, fps = float(c["duration"]), float(c["fps"])
        total_views += nv
        total_sec += dur * nv
        # Game rounds the duration to ticks. Replay.sample includes every
        # frame whose start lies before that endpoint, even at fractional FPS.
        ticks = max(1, round(dur * HZ))
        rate = Fraction(str(fps)).limit_denominator(1_000_000)
        total_frames += math.ceil(ticks * rate / HZ) * nv
        sp = splits.setdefault(r["split"], dict(clips=0, views=0, seed_min=r["seed"], seed_max=r["seed"], _sec=0.0))
        sp["clips"] += 1
        sp["views"] += nv
        sp["seed_min"] = min(sp["seed_min"], r["seed"])
        sp["seed_max"] = max(sp["seed_max"], r["seed"])
        sp["_sec"] += dur * nv
        envs[c.get("environment") or "random"] += 1
        cams[",".join(c["cameras"]) if c.get("cameras") else (c.get("camera") or "random")] += 1
        events[c.get("required_event") or "any"] += 1
        courts[c.get("court") or "random"] += 1
    for sp in splits.values():
        sp["hours"] = round(sp.pop("_sec") / 3600.0, 4)
    return dict(
        total_clips=len(rows),
        total_views=total_views,
        total_hours=round(total_sec / 3600.0, 4),
        total_frames=total_frames,
        formats=rows[0]["config"].get("formats", []),
        video_only=bool(rows[0]["config"].get("video_only", False)),
        splits=splits,
        environments=dict(envs),
        cameras=dict(cams),
        required_events=dict(events),
        courts=dict(courts),
    )


def _write_jsonl_atomic(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    with tmp.open("w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
    os.replace(tmp, path)


def _write_json_atomic(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(obj, indent=2))
    os.replace(tmp, path)


def _merge_coco_shard(out_dir: Path, shard_path: Path, clip_views: list[str], name: str,
                      img_off: int = 0, ann_off: int = 0) -> tuple[bool, int, int]:
    """Merge per-clip COCO files into one shard, offsetting ids by `img_off` / `ann_off`.

    Returns `(written, img_off, ann_off)` advanced past this shard, so ids stay unique across all shards of a split."""
    merged = None
    for cd in clip_views:
        p = Path(cd) / "labels" / "coco" / name
        if not p.is_file():
            continue
        js, rel = json.loads(p.read_text()), os.path.relpath(cd, out_dir)
        merged = merged or dict(info=dict(description="sim2rim bulk shard"), images=[], annotations=[], categories=js["categories"])
        idmap = {im["id"]: im["id"] + img_off for im in js["images"]}
        merged["images"].extend(dict(im, id=idmap[im["id"]], file_name=os.path.join(rel, im["file_name"])) for im in js["images"])
        merged["annotations"].extend(dict(a, id=a["id"] + ann_off, image_id=idmap[a["image_id"]]) for a in js["annotations"])
        img_off += max((im["id"] for im in js["images"]), default=0)
        ann_off += max((a["id"] for a in js["annotations"]), default=0)
        del js
    if merged is None:
        return False, img_off, ann_off
    shard_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = shard_path.with_suffix(shard_path.suffix + ".tmp")
    tmp.write_text(json.dumps(merged))
    os.replace(tmp, shard_path)
    return True, img_off, ann_off


def _yolo_yaml(base_yaml: str | None, entries: dict[str, list[str]]) -> str:
    """Ultralytics data.yaml with `train`/`val`(/`test`) lists. No `path:` key: Ultralytics then resolves entries
    against the YAML's own folder (a relative `path:` would resolve against the working directory)."""
    lines = [ln for ln in (base_yaml or "").splitlines() if not ln.startswith(("path:", "train:", "val:", "test:", "  - "))]
    out = []
    for key in ("train", "val", "test"):
        if entries.get(key):
            out.append(f"{key}:\n" + "".join(f"  - {d}\n" for d in entries[key]))
    return "".join(out) + "\n".join(lines) + "\n"


def _seq_id(folder: str, split: str) -> str:
    p = Path(folder)
    base = f"{p.parent.parent.name}_{p.name}" if p.parent.name == "views" and (p.parent.parent / "multiview.json").is_file() else p.name
    return f"{split}_{base}"


def export_shards(out_dir: str | Path, manifest_rows: list[dict], *, shard_size: int = 100,
                  formats: list[str] | tuple[str, ...] = (), video_only: bool = False) -> dict:
    """Memory-safe sharded dataset export organized by split (`train`/`val`/`test`).

    Bounds RAM to `shard_size` clips at a time (no monolithic multi-GB COCO dict) and
    avoids flat directories with millions of files.
    """
    root = Path(out_dir)
    with staged_dataset(root / "splits") as splits:
        return _write_shards(root, splits, manifest_rows, shard_size, formats, video_only)


def _write_shards(root, splits, manifest_rows, shard_size, formats, video_only):
    by_split: dict[str, list[tuple[str, dict]]] = {}
    for row in manifest_rows:
        cdir = root / row["rel_dir"]
        if not cdir.is_dir():
            continue
        for v in view_dirs(str(cdir)):
            if video_only and not os.path.isfile(os.path.join(v, "video.mp4")):
                continue
            if not video_only and not os.path.isfile(os.path.join(v, "labels", "clip.json")):
                continue
            by_split.setdefault(row["split"], []).append((v, row))

    summary: dict[str, dict] = {}
    fmt_set = set(formats)
    all_yolo: dict[str, dict[str, list[str]]] = {"detect": {}, "pose": {}, "court": {}}
    all_yolo_yaml: dict[str, str | None] = {"detect": None, "pose": None, "court": None}
    for split, items in by_split.items():
        sroot = splits / split
        sroot.mkdir(parents=True, exist_ok=True)
        index_rows = []
        for v, row in items:
            scene_path = Path(v, SCENE_FILE)
            scene = json.loads(scene_path.read_text()) if scene_path.is_file() else {}
            video, master = Path(v, "video.mp4"), Path(v, "labels/master.jsonl")
            index_rows.append(dict(
                clip_id=_seq_id(v, row["split"]),
                split=split,
                seed=row["seed"],
                path=os.path.relpath(v, root),
                video=os.path.relpath(video, root) if video.is_file() else None,
                master=os.path.relpath(master, root) if master.is_file() else None,
                environment=scene.get("env", {}).get("type") or row["config"].get("environment"),
                camera=scene.get("camera") or row["config"].get("camera"),
                required_event=row["config"].get("required_event"),
            ))
        _write_jsonl_atomic(sroot / "clips.jsonl", index_rows)

        n_shards = max(1, math.ceil(len(items) / shard_size))
        coco_shards: dict[str, list[str]] = {"instances_keypoints.json": [], "court_keypoints.json": []}
        yolo_shards: dict[str, list[str]] = {"detect": [], "pose": [], "court": []}
        yolo_yaml: dict[str, str | None] = {"detect": None, "pose": None, "court": None}
        coco_off = {name: (0, 0) for name in coco_shards}

        for si in range(n_shards):
            chunk = items[si * shard_size:(si + 1) * shard_size]
            cdirs = [v for v, _ in chunk]
            if not video_only and "coco" in fmt_set:
                for name in ("instances_keypoints.json", "court_keypoints.json"):
                    sp = sroot / "coco" / f"{name[:-5]}_shard_{si:04d}.json"
                    ok, *coco_off[name] = _merge_coco_shard(root, sp, cdirs, name, *coco_off[name])
                    if ok:
                        coco_shards[name].append(str(Path("splits") / sp.relative_to(splits)))
            if not video_only and "yolo" in fmt_set:
                for sub in ("detect", "pose", "court"):
                    img_dir = sroot / "yolo" / sub / f"shard_{si:04d}" / "images"
                    lbl_dir = sroot / "yolo" / sub / f"shard_{si:04d}" / "labels"
                    wrote_any = False
                    for cd, row in chunk:
                        src = Path(cd) / "labels" / "yolo" / sub
                        if not src.is_dir():
                            continue
                        if yolo_yaml[sub] is None and (src / "data.yaml").is_file():
                            yolo_yaml[sub] = (src / "data.yaml").read_text()
                        cid = _seq_id(cd, row["split"])
                        for f in sorted(os.listdir(src / "labels")):
                            stem = f[:-4]
                            img = Path(cd) / "frames" / f"{stem}.jpg"
                            if img.is_file():
                                img_dir.mkdir(parents=True, exist_ok=True)
                                lbl_dir.mkdir(parents=True, exist_ok=True)
                                dst_img = img_dir / f"{cid}_{stem}.jpg"
                                if not dst_img.exists() and not dst_img.is_symlink():
                                    dst_img.symlink_to(os.path.relpath(img, img_dir))
                                shutil.copy(src / "labels" / f, lbl_dir / f"{cid}_{stem}.txt")
                                wrote_any = True
                    if wrote_any:
                        yolo_shards[sub].append(os.path.relpath(img_dir, sroot / "yolo" / sub))

        if not video_only and "coco" in fmt_set and any(coco_shards.values()):
            (sroot / "coco" / "shards.json").write_text(json.dumps(coco_shards, indent=2))
        if not video_only and "yolo" in fmt_set:
            for sub, dirs in yolo_shards.items():
                if dirs:
                    # Per-split YAML (val mirrors train so Ultralytics accepts it); the cross-split YAML is below.
                    (sroot / "yolo" / sub / "data.yaml").write_text(_yolo_yaml(yolo_yaml[sub], dict(train=dirs, val=dirs)))
                    all_yolo[sub][split] = [os.path.relpath(sroot / "yolo" / sub / d, splits) for d in dirs]
                    all_yolo_yaml[sub] = all_yolo_yaml[sub] or yolo_yaml[sub]
        if not video_only and "mot" in fmt_set:
            mdir, seqs = sroot / "mot" / split, []
            for cd, row in items:
                p = Path(cd)
                orig_cid = f"{p.parent.parent.name}_{p.name}" if p.parent.name == "views" and (p.parent.parent / "multiview.json").is_file() else p.name
                src = p / "labels" / "mot" / orig_cid
                if src.is_dir():
                    mdir.mkdir(parents=True, exist_ok=True)
                    cid = _seq_id(cd, row["split"])
                    dst = mdir / cid
                    if not dst.exists() and not dst.is_symlink():
                        dst.symlink_to(os.path.relpath(src, mdir))
                    seqs.append(cid)
            if seqs:
                sp_txt = sroot / "mot" / "splits_txt" / f"{split}.txt"
                sp_txt.parent.mkdir(parents=True, exist_ok=True)
                sp_txt.write_text("\n".join(seqs) + "\n")

        summary[split] = dict(
            views=len(items),
            shards=n_shards,
            coco_shards={k: len(v) for k, v in coco_shards.items() if v},
            yolo_shards={k: len(v) for k, v in yolo_shards.items() if v},
        )
    # Dataset-level YAML per YOLO task (splits/yolo_<task>.yaml) wiring train/val/test splits together.
    for sub, per_split in all_yolo.items():
        if per_split.get("train"):
            entries = dict(train=per_split["train"], val=per_split.get("val") or per_split["train"],
                           test=per_split.get("test") or [])
            (splits / f"yolo_{sub}.yaml").write_text(_yolo_yaml(all_yolo_yaml[sub], entries))
    return summary


def _worker_plan(rows):
    """Compare ordered work across hosts without machine-local settings."""
    for row in rows:
        config = dict(row["config"])
        for key in ("cache_dir", "blender_cmd", "max_event_attempts", "prune_intermediates",
                    "keep_frames", "overlay", "save_blend"):
            config.pop(key, None)
        yield {**row, "config": config}


def _check_slice_plan(root, rows, manifest_path, spec_path):
    if manifest_path.is_file():
        with manifest_path.open() as stream:
            existing = (json.loads(line) for line in stream)
            if any(a != b for a, b in zip_longest(_worker_plan(existing), _worker_plan(rows))):
                raise ValueError(f"Worker slice differs from {manifest_path}. Use the same recipe or a new output directory.")
    if spec_path.is_file():
        existing = plan_bulk(BulkSpec.from_json(spec_path, out_dir=str(root)))
        if any(a != b for a, b in zip_longest(_worker_plan(existing), _worker_plan(rows))):
            raise ValueError(f"Worker slice differs from {spec_path}. Use the same recipe or a new output directory.")


def run_bulk(spec: BulkSpec, *, backend: str = "local", backend_opts: dict | None = None,
             dry_run: bool = False, shards_only: bool = False, progress=print) -> dict:
    """Plan, execute (with resume + retries), and shard-export a bulk dataset run."""
    root = Path(spec.out_dir)
    root.mkdir(parents=True, exist_ok=True)
    rows = plan_bulk(spec)
    plan_summary = summarize_plan(rows)

    manifest_path = root / "manifest.jsonl"
    spec_path = root / "bulk_spec.json"
    with publication_lock(root):
        if spec.worker_slice is not None:
            _check_slice_plan(root, rows, manifest_path, spec_path)
        if spec.worker_slice is None or not manifest_path.is_file():
            _write_jsonl_atomic(manifest_path, rows)
        if spec.worker_slice is None or not spec_path.is_file():
            # A later finish or merge should process the full recipe.
            persisted = replace(spec, phase="all", worker_slice=None)
            _write_json_atomic(spec_path, persisted.to_dict())

    progress(
        f"[sim2rim/bulk] planned {plan_summary['total_clips']} clips "
        f"({plan_summary['total_views']} views, {plan_summary['total_hours']:.2f}h, "
        f"{plan_summary['total_frames']:,} frames) → {root}"
    )
    for sp, info in plan_summary["splits"].items():
        progress(f"  split={sp:<5s} clips={info['clips']:<5d} hours={info['hours']:<6.2f} seeds=[{info['seed_min']}..{info['seed_max']}]")

    if spec.worker_slice is not None:
        k, n = parse_worker_slice(spec.worker_slice)
        work_rows = [r for i, r in enumerate(rows) if i % n == k]
        progress(f"[sim2rim/bulk] worker-slice {k}/{n}: assigned {len(work_rows)}/{len(rows)} clip(s) (phase={spec.phase})")
    else:
        work_rows = rows

    if dry_run:
        return dict(dry_run=True, manifest=str(manifest_path), summary=plan_summary,
                    planned=len(work_rows), skipped=0, succeeded=0, failed=0, phase=spec.phase)

    skipped, pending, failed = [], [], []
    if not shards_only:
        for row in work_rows:
            cfg = ClipConfig(**row["config"])
            cdir = str(root / row["rel_dir"])
            if spec.resume and is_phase_done(cdir, spec.phase, cfg):
                skipped.append(row)
            else:
                pending.append((row, cfg, cdir))
        if skipped:
            progress(f"[sim2rim/bulk] resume (phase={spec.phase}): skipping {len(skipped)} already-completed clip(s), running {len(pending)}")
        if pending:
            opts = dict(backend_opts or {})
            opts.setdefault("retries", spec.retries)
            runner = backend if hasattr(backend, "run_clips") else get_backend(backend, **opts)
            run_kw = {"phase": spec.phase} if spec.phase != "all" else {}
            by_dir = dict(runner.run_clips([(cfg, cdir) for _, cfg, cdir in pending], progress=progress, **run_kw))
            # A stratified rare-event clip whose candidate search ran dry would silently shrink its event quota:
            # retry those once with a 4x deeper search (a matched clip is identical whatever the attempt budget).
            if spec.phase in ("all", "prepare"):
                starved = [(replace(cfg, max_event_attempts=cfg.max_event_attempts * 4), cdir)
                           for _, cfg, cdir in pending
                           if cfg.required_event and (by_dir.get(cdir) or "").startswith("EventNotFound")]
                if starved:
                    progress(f"[sim2rim/bulk] retrying {len(starved)} rare-event clip(s) with a deeper candidate search")
                    by_dir.update(runner.run_clips(starved, progress=progress, **run_kw))
            fail_path = root / "failures.jsonl"
            for row, cfg, cdir in pending:
                err = by_dir.get(cdir, "Backend did not report a result")
                if err is None and not is_phase_done(cdir, spec.phase, cfg):
                    err = f"Backend returned without completing phase {spec.phase!r}"
                if err is not None:
                    failed.append(dict(clip_id=row["clip_id"], split=row["split"], seed=row["seed"],
                                       phase=spec.phase, dir=cdir, error=err))
            if failed:
                with fail_path.open("a") as f:
                    for item in failed:
                        f.write(json.dumps(item) + "\n")

    failed_ids = {item["clip_id"] for item in failed}
    if shards_only:
        completed_rows = [r for r in work_rows if is_clip_done(str(root / r["rel_dir"]), ClipConfig(**r["config"]))]
    else:
        completed_rows = [r for r in work_rows if r["clip_id"] not in failed_ids]
    shard_summary, hf_summary = {}, {}
    should_export = shards_only or (spec.phase in ("all", "finish") and spec.worker_slice is None)
    if should_export and (spec.merge or spec.hf_export or shards_only):
        done_all = completed_rows if spec.worker_slice is None else [
            r for r in rows if is_clip_done(str(root / r["rel_dir"]), ClipConfig(**r["config"]))]
        if done_all:
            formats, video_only = spec.outputs()
            if spec.merge or shards_only:
                shard_summary = export_shards(
                    root, done_all, shard_size=spec.shard_size,
                    formats=formats, video_only=video_only,
                )
            if spec.hf_export:
                hf_summary = export_hf_dataset(
                    root, done_all, shard_size=spec.shard_size,
                    video_only=video_only, progress=progress,
                )

    stats = dict(
        plan=plan_summary,
        phase=spec.phase,
        planned=len(work_rows),
        skipped=len(skipped),
        succeeded=len(completed_rows),
        failed=len(failed),
        shards=shard_summary,
        hf=hf_summary,
    )
    if spec.worker_slice is None:
        _write_json_atomic(root / "dataset_stats.json", stats)
    progress(f"[sim2rim/bulk] finished (phase={spec.phase}): {len(completed_rows)}/{len(work_rows)} clips ready ({len(failed)} failed)")
    return dict(dry_run=False, manifest=str(manifest_path), **stats)
