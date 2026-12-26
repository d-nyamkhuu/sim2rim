"""Summarize per-body pose_audit archives and retain reproducible examples.

Run with python -m tools.realism.audit_report DIRECTORY [--cuda] [--partial].
DIRECTORY contains ordered models.txt, cases.json and measures/<index>.npz.
Each file stores model (name), keys (ordered rule names) and x (the output of
pose_audit.measure concatenated across tracks along axis zero). The optional
CUDA path checks its classification against independent NumPy counts.
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from .pose_audit import RULES

# Measurements stored in the first slot only.
PAIRED = {"palms_apart", "palms_crossed", "limbs", "swept_limbs"}
WHOLE = {"player_contact", "ball_body", "support_offset", "foot_float"}


def classify(root, partial, cuda):
    tracks = json.loads((root / "cases.json").read_text(encoding="utf-8"))
    models = (root / "models.txt").read_text(encoding="utf-8").splitlines()
    saved = sorted(int(p.stem) for p in (root / "measures").glob("*.npz") if p.stem.isdigit())
    if (
        not saved
        or len(set(models)) != len(models)
        or (not partial and saved != list(range(len(models))))
    ):
        raise ValueError("Missing or duplicate body models")
    lengths = np.array([t["frames"] for t in tracks])
    if any(len(t["labels"]) != t["frames"] or t["frames"] < 1 for t in tracks):
        raise ValueError("Track length does not match frame labels")
    starts = np.cumsum(lengths) - lengths
    nt = len(tracks)
    nf = int(lengths.sum())
    names = list(RULES)
    groups = list(dict.fromkeys(r.group for r in RULES.values()))
    limits = np.array([r.limit for r in RULES.values()], dtype=np.float32)
    n = len(saved)
    nr = len(names)
    counts = np.zeros((n, nt, nr), np.int64)
    # Each frame is counted at most once per group, even for multiple
    # warnings on both sides. Per-rule counts retain the side dimension.
    unions = np.zeros((n, nt, len(groups) + 1), np.int64)
    eligible = np.zeros((nf, 2, nr), np.int64)
    hits = np.zeros_like(eligible)
    peak = np.full(eligible.shape, -np.inf, np.float32)
    which = np.full(eligible.shape, -1, int)
    if cuda:
        import torch

        print(torch.cuda.get_device_name(), torch.__version__, flush=True)
        threshold = torch.tensor(limits, device="cuda")
        spans = torch.tensor(np.repeat(np.arange(nt), lengths), device="cuda")
    for row, i in enumerate(saved):
        with np.load(root / "measures" / f"{i}.npz") as data:
            values = data["x"]
            if (
                str(data["model"]) != models[i]
                or data["keys"].tolist() != names
                or values.shape != eligible.shape
                or np.isinf(values).any()
            ):
                raise ValueError(f"Invalid measurements for model {i}")
        if np.isnan(values[:, :, names.index("elbow_flex")]).any():
            raise ValueError(f"Missing arm samples for model {i}")
        eligible += np.isfinite(values)
        flags = values > limits
        counts[row] = np.add.reduceat(flags.sum(1), starts, axis=0)
        if cuda:
            hit = torch.from_numpy(values).cuda() > threshold
            totals = torch.zeros((nt, nr), dtype=torch.long, device="cuda")
            totals.index_add_(0, spans, hit.sum(1))
            np.testing.assert_array_equal(totals.cpu().numpy(), counts[row])
        hits += flags
        better = flags & (values > peak)
        peak[better] = values[better]
        which[better] = i
        by_frame = flags.any(1)
        for j, group in enumerate(groups):
            cols = [k for k, r in enumerate(RULES.values()) if r.group == group]
            unions[row, :, j] = np.add.reduceat(by_frame[:, cols].any(1), starts)
        unions[row, :, -1] = np.add.reduceat(by_frame.any(1), starts)
    np.testing.assert_array_equal(hits.sum((0, 1)), counts.sum((0, 1)))
    out = root / ("preview" if partial else "results")
    out.mkdir(exist_ok=True)
    groups.append("any")
    # Count unique recordings even when several players are in the same clip.
    cases = list(dict.fromkeys((t["kind"], t["name"]) for t in tracks))

    def coverage(matrix):
        active = matrix.any(0)
        found = {(t["kind"], t["name"]) for t, flag in zip(tracks, active) if flag}
        moves = sum(k == "movement" for k, _ in found)
        return [matrix.sum(), matrix.any(1).sum(), moves, len(found) - moves, active.sum()]

    def example(key, tid, frame, side, model, value):
        t = tracks[tid]
        label = "pair" if key in PAIRED else "body" if key in WHOLE else "lr"[side]
        return [
            tid,
            t["kind"],
            t["name"],
            t["player"],
            t["labels"][frame],
            frame,
            label,
            model,
            models[model],
            round(float(value), 6),
        ]

    fields = [
        "track",
        "kind",
        "case",
        "player",
        "action",
        "frame",
        "side",
        "model_index",
        "model",
        "peak",
    ]
    scope = ["models", "movements", "recordings", "tracks"]
    with (out / "extended_groups.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["group", "player_frames", *scope])
        for j, group in enumerate(groups):
            row = coverage(unions[:, :, j])
            writer.writerow([group, *row])
            print(group, *row, flush=True)
    with (
        (out / "extended_summary.csv").open("w", newline="", encoding="utf-8") as summary,
        (out / "extended_frames.csv").open("w", newline="", encoding="utf-8") as frames,
    ):
        sw, fw = csv.writer(summary), csv.writer(frames)
        sw.writerow(
            ["rule", "group", "limit", "unit", "eligible", "flagged", *scope, *fields, "description"]
        )
        fw.writerow(["rule", "models_flagged", "models_eligible", *fields])
        for j, (key, rule) in enumerate(RULES.items()):
            wh = np.argwhere(hits[:, :, j])
            ordered = wh[np.argsort(-peak[:, :, j][tuple(wh.T)], kind="stable")]
            best = [""] * len(fields)
            for rank, (f, side) in enumerate(ordered):
                tid = np.searchsorted(starts, f, side="right") - 1
                row = example(key, tid, f - starts[tid], side, which[f, side, j], peak[f, side, j])
                fw.writerow([key, hits[f, side, j], eligible[f, side, j], *row])
                if not rank:
                    best = row
            sw.writerow(
                [
                    key,
                    rule.group,
                    rule.limit,
                    rule.unit,
                    eligible[:, :, j].sum(),
                    *coverage(counts[:, :, j]),
                    *best,
                    rule.description,
                ]
            )
    columns = [f"{g}_frames" for g in groups] + names
    with (
        (out / "extended_tracks.csv").open("w", newline="", encoding="utf-8") as summary,
        (out / "extended_model_tracks.csv").open("w", newline="", encoding="utf-8") as detail,
    ):
        sw, dw = csv.writer(summary), csv.writer(detail)
        header = ["track", "kind", "case", "player", "frames"]
        sw.writerow([*header, "models_flagged", *columns])
        dw.writerow(["model_index", "model", *header, *columns])
        for j, t in enumerate(tracks):
            info = [j, t["kind"], t["name"], t["player"], t["frames"]]
            sw.writerow(
                [*info, np.count_nonzero(unions[:, j, -1]), *unions[:, j].sum(0), *counts[:, j].sum(0)]
            )
            for row, i in enumerate(saved):
                dw.writerow([i, models[i], *info, *unions[row, j], *counts[row, j]])
    with (out / "extended_cases.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["kind", "case", "player_frames", "models_flagged", *columns])
        for kind, name in cases:
            ids = [j for j, t in enumerate(tracks) if (t["kind"], t["name"]) == (kind, name)]
            writer.writerow(
                [
                    kind,
                    name,
                    lengths[ids].sum() * n,
                    unions[:, ids, -1].any(1).sum(),
                    *unions[:, ids].sum((0, 1)),
                    *counts[:, ids].sum((0, 1)),
                ]
            )
    print(n, "bodies", len(cases), "cases", nt, "tracks per body", nf * n, "player frames", nr, "rules")
    if cuda:
        print("CUDA counts matched NumPy per body, track and rule")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--partial", action="store_true")
    parser.add_argument("--cuda", action="store_true")
    args = parser.parse_args()
    classify(args.directory, args.partial, args.cuda)
