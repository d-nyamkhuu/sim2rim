"""Train PyTorch action recognition (AVA) or temporal event spotting (SoccerNet Labels-v2) on Sim2Rim.

Supports two modes:
  1. ``--mode ava``:
     Multi-label per-person action classification across all 31 Sim2Rim AVA classes
     (``labels/ava/actions.csv`` + ``action_list.pbtxt``) by cropping normalized person
     bounding boxes from keyframe RGB images and fine-tuning ``resnet18``.

  2. ``--mode events``:
     Temporal event spotting from ``labels/events/Labels-v2.json`` by sampling 8-frame
     spatio-temporal video windows and fine-tuning a 3D CNN (``r3d_18``) over core
     basketball events (``pass``, ``catch``, ``dribble_start``, ``drive``, ``shot_start``,
     ``shot``, ``made``, ``missed``, ``rebound``, ``block``, ``steal``, ``foul``).

Examples:
    uv pip install torch torchvision pillow numpy

    uv run python examples/train_action_spotting.py --data ./sim2rim_subset --mode ava --epochs 5
    uv run python examples/train_action_spotting.py --data ./sim2rim_ball --mode events --epochs 5
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import re

import numpy as np
from PIL import Image

CORE_EVENTS = [
    "pass", "catch", "dribble_start", "drive", "shot_start", "shot",
    "made", "missed", "rebound", "block", "steal", "foul",
]


def parse_ava_action_list(pbtxt_path: Path) -> dict[int, str]:
    """Parse ``labels/ava/action_list.pbtxt`` into ``{label_id: name}``."""
    text = pbtxt_path.read_text()
    items = re.findall(r'name:\s*"([^"]+)"\s*label_id:\s*(\d+)', text)
    return {int(lid): name for name, lid in items}


def discover_ava_samples(data_root: Path, split: str, *, fps: int = 30) -> tuple[list[dict], int]:
    """Group multi-label AVA boxes from ``labels/ava/actions.csv`` by ``(clip, frame, person_id)``."""
    split_dir = data_root / "clips" / split
    if not split_dir.is_dir():
        return [], 31

    samples: list[dict] = []
    num_classes = 31
    for clip_dir in sorted(p for p in split_dir.iterdir() if p.is_dir()):
        csv_path = clip_dir / "labels" / "ava" / "actions.csv"
        pb_path = clip_dir / "labels" / "ava" / "action_list.pbtxt"
        frames_dir = clip_dir / "frames"
        if pb_path.is_file():
            num_classes = max(num_classes, max(parse_ava_action_list(pb_path).keys(), default=31))
        if not csv_path.is_file() or not frames_dir.is_dir():
            continue

        grouped: dict[tuple[int, int], dict] = {}
        with csv_path.open("r", newline="") as f:
            for row in csv.reader(f):
                if len(row) < 8:
                    continue
                t_sec = float(row[1])
                frame_idx = int(round(t_sec * fps))
                img_path = frames_dir / f"rgb_{frame_idx + 1:04d}.jpg"
                if not img_path.is_file():
                    continue
                x1, y1, x2, y2 = map(float, row[2:6])
                action_id = int(row[6])
                person_id = int(row[7])
                key = (frame_idx, person_id)
                entry = grouped.setdefault(key, {
                    "image_path": img_path,
                    "box_norm": (x1, y1, x2, y2),
                    "actions": [],
                })
                entry["actions"].append(action_id - 1)  # 0-based
        samples.extend(grouped.values())
    return samples, num_classes


def discover_event_windows(
    data_root: Path,
    split: str,
    *,
    window_frames: int = 8,
    frame_step: int = 2,
    stride: int = 15,
) -> list[dict]:
    """Slice ``window_frames`` temporal windows aligned with ``labels/events/Labels-v2.json``."""
    split_dir = data_root / "clips" / split
    if not split_dir.is_dir():
        return []

    ev_to_idx = {name: i for i, name in enumerate(CORE_EVENTS)}
    windows: list[dict] = []
    span = (window_frames - 1) * frame_step

    for clip_dir in sorted(p for p in split_dir.iterdir() if p.is_dir()):
        ev_path = clip_dir / "labels" / "events" / "Labels-v2.json"
        frames_dir = clip_dir / "frames"
        if not ev_path.is_file() or not frames_dir.is_dir():
            continue
        data = json.loads(ev_path.read_text())
        events_by_frame: dict[int, list[int]] = defaultdict(list)
        for ann in data.get("annotations", []):
            lbl = ann.get("label")
            if lbl in ev_to_idx:
                events_by_frame[int(ann["frame"])].append(ev_to_idx[lbl])

        avail = sorted(int(p.stem.split("_")[-1]) - 1 for p in frames_dir.glob("rgb_*.jpg"))
        if not avail:
            continue
        avail_set = set(avail)
        max_f = avail[-1]
        for start in range(avail[0], max_f - span + 1, stride):
            f_indices = [start + k * frame_step for k in range(window_frames)]
            if not all(fi in avail_set for fi in f_indices):
                continue
            target = np.zeros(len(CORE_EVENTS), dtype=np.float32)
            for fi in range(start, start + span + 1):
                for cid in events_by_frame.get(fi, ()):
                    target[cid] = 1.0
            windows.append({
                "frame_paths": [frames_dir / f"rgb_{fi + 1:04d}.jpg" for fi in f_indices],
                "target": target,
            })
    return windows


def train_ava(args: argparse.Namespace) -> None:
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, Dataset
    from torchvision.models import ResNet18_Weights, resnet18

    class AVACropDataset(Dataset):
        def __init__(self, samples: list[dict], num_classes: int, size: int = 224) -> None:
            self.samples = samples
            self.num_classes = num_classes
            self.size = size
            self.mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)[:, None, None]
            self.std = np.array([0.229, 0.224, 0.225], dtype=np.float32)[:, None, None]

        def __len__(self) -> int:
            return len(self.samples)

        def __getitem__(self, idx: int):
            item = self.samples[idx]
            img = Image.open(item["image_path"]).convert("RGB")
            w, h = img.size
            x1, y1, x2, y2 = item["box_norm"]
            crop = img.crop((
                max(0, int(x1 * w)),
                max(0, int(y1 * h)),
                min(w, max(int(x1 * w) + 4, int(x2 * w))),
                min(h, max(int(y1 * h) + 4, int(y2 * h))),
            )).resize((self.size, self.size), Image.BILINEAR)
            arr = (np.asarray(crop, dtype=np.float32).transpose(2, 0, 1) / 255.0 - self.mean) / self.std
            y = np.zeros(self.num_classes, dtype=np.float32)
            for aid in item["actions"]:
                if 0 <= aid < self.num_classes:
                    y[aid] = 1.0
            return torch.from_numpy(arr), torch.from_numpy(y)

    train_s, n_cls = discover_ava_samples(args.data, "train")
    val_s, n_cls_v = discover_ava_samples(args.data, "val")
    n_cls = max(n_cls, n_cls_v)
    if not train_s:
        train_s = val_s
    if not train_s:
        raise RuntimeError(f"No AVA action boxes matched extracted frames under {args.data}.")
    if args.max_samples:
        train_s = train_s[: args.max_samples]
        val_s = val_s[: max(16, args.max_samples // 4)]

    tr_loader = DataLoader(AVACropDataset(train_s, n_cls), batch_size=args.batch_size, shuffle=True, num_workers=args.workers)
    va_loader = DataLoader(AVACropDataset(val_s or train_s[:32], n_cls), batch_size=args.batch_size, shuffle=False, num_workers=args.workers)

    device = torch.device("cuda" if torch.cuda.is_available() and args.device != "cpu" else "cpu")
    model = resnet18(weights=ResNet18_Weights.DEFAULT)
    model.fc = nn.Linear(model.fc.in_features, n_cls)
    model.to(device)

    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)

    print(f"[ava] Training ResNet-18 multi-label action classifier on {len(train_s)} crops ({n_cls} classes, {device})")
    for epoch in range(1, args.epochs + 1):
        model.train()
        tr_loss = 0.0
        for x, y in tr_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()
            tr_loss += float(loss.item())

        model.eval()
        tp = fp = fn = 0.0
        with torch.no_grad():
            for x, y in va_loader:
                preds = (torch.sigmoid(model(x.to(device))) > 0.5).float().cpu()
                tp += float((preds * y).sum().item())
                fp += float((preds * (1.0 - y)).sum().item())
                fn += float(((1.0 - preds) * y).sum().item())
        f1 = (2.0 * tp) / max(1.0, 2.0 * tp + fp + fn)
        print(f"  epoch {epoch}/{args.epochs}  loss={tr_loss / max(1, len(tr_loader)):.4f}  val_micro_f1={f1:.4f}")

    out_ckpt = args.out / "ava_resnet18.pt"
    out_ckpt.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), out_ckpt)
    print(f"Saved checkpoint -> {out_ckpt}")


def train_events(args: argparse.Namespace) -> None:
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, Dataset
    from torchvision.models.video import R3D_18_Weights, r3d_18

    class EventWindowDataset(Dataset):
        def __init__(self, windows: list[dict], size: int = 112) -> None:
            self.windows = windows
            self.size = size
            self.mean = np.array([0.43216, 0.394666, 0.37645], dtype=np.float32)[:, None, None, None]
            self.std = np.array([0.22803, 0.22145, 0.216989], dtype=np.float32)[:, None, None, None]

        def __len__(self) -> int:
            return len(self.windows)

        def __getitem__(self, idx: int):
            w = self.windows[idx]
            frames = [
                np.asarray(Image.open(fp).convert("RGB").resize((self.size, self.size), Image.BILINEAR), dtype=np.float32) / 255.0
                for fp in w["frame_paths"]
            ]
            # (T, H, W, C) -> (C, T, H, W)
            clip = np.stack(frames, axis=0).transpose(3, 0, 1, 2)
            clip = (clip - self.mean) / self.std
            return torch.from_numpy(clip), torch.from_numpy(w["target"])

    train_w = discover_event_windows(args.data, "train")
    val_w = discover_event_windows(args.data, "val")
    if not train_w:
        train_w = val_w
    if not train_w:
        raise RuntimeError(f"No temporal event windows found under {args.data}. Decode with `--frame-stride 1` or `2`.")
    if args.max_samples:
        train_w = train_w[: args.max_samples]
        val_w = val_w[: max(8, args.max_samples // 4)]

    tr_loader = DataLoader(EventWindowDataset(train_w), batch_size=args.batch_size, shuffle=True, num_workers=args.workers)
    va_loader = DataLoader(EventWindowDataset(val_w or train_w[:16]), batch_size=args.batch_size, shuffle=False, num_workers=args.workers)

    device = torch.device("cuda" if torch.cuda.is_available() and args.device != "cpu" else "cpu")
    model = r3d_18(weights=R3D_18_Weights.DEFAULT)
    model.fc = nn.Linear(model.fc.in_features, len(CORE_EVENTS))
    model.to(device)

    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    print(f"[events] Training R3D-18 event spotter on {len(train_w)} train / {len(val_w)} val windows ({len(CORE_EVENTS)} events, {device})")
    for epoch in range(1, args.epochs + 1):
        model.train()
        tr_loss = 0.0
        for x, y in tr_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                loss = criterion(model(x), y)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            tr_loss += float(loss.item())

        model.eval()
        va_loss = 0.0
        with torch.no_grad():
            for x, y in va_loader:
                va_loss += float(criterion(model(x.to(device)), y.to(device)).item())
        print(
            f"  epoch {epoch}/{args.epochs}  train_loss={tr_loss / max(1, len(tr_loader)):.4f}  "
            f"val_loss={va_loss / max(1, len(va_loader)):.4f}"
        )

    out_ckpt = args.out / "events_r3d18.pt"
    out_ckpt.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), out_ckpt)
    print(f"Saved checkpoint -> {out_ckpt}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Train AVA action classifier or R3D-18 event spotter on Sim2Rim.")
    ap.add_argument("--data", type=Path, default=Path("./sim2rim_subset"))
    ap.add_argument("--mode", choices=["ava", "events"], default="ava")
    ap.add_argument("--out", type=Path, default=Path("./runs/actions"))
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--max-samples", type=int, default=None)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    if args.mode == "ava":
        train_ava(args)
    else:
        train_events(args)


if __name__ == "__main__":
    main()
