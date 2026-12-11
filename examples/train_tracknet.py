"""Train a TrackNet-style 3-frame temporal ball-tracking heatmap CNN on Sim2Rim.

Reads ``labels/tracknet/Label.csv`` (``Frame,Visibility,X,Y``) and consecutive RGB
frames ``frames/rgb_XXXX.jpg`` (decoded with ``--frame-stride 1``). Stacks 3
consecutive frames ``(t-1, t, t+1)`` into a 9-channel input tensor and trains a
compact U-Net heatmap predictor to localize the basketball at frame ``t``.

Examples:
    uv pip install torch pillow numpy

    uv run python examples/prepare_hf_subset.py --out ./sim2rim_ball --max-clips 4 --frame-stride 1
    uv run python examples/train_tracknet.py --data ./sim2rim_ball --epochs 10
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
from PIL import Image


def discover_tracknet_triplets(data_root: Path, split: str) -> list[dict]:
    """Build ``(f_{t-1}, f_t, f_{t+1})`` frame triplets with TrackNet labels."""
    split_dir = data_root / "clips" / split
    if not split_dir.is_dir():
        return []

    triplets: list[dict] = []
    for clip_dir in sorted(p for p in split_dir.iterdir() if p.is_dir()):
        csv_path = clip_dir / "labels" / "tracknet" / "Label.csv"
        frames_dir = clip_dir / "frames"
        if not csv_path.is_file() or not frames_dir.is_dir():
            continue
        rows: dict[int, tuple[int, float, float]] = {}
        with csv_path.open("r", newline="") as f:
            for row in csv.DictReader(f):
                rows[int(row["Frame"])] = (int(row["Visibility"]), float(row["X"]), float(row["Y"]))

        for frame_idx, (vis, x, y) in sorted(rows.items()):
            f0 = frames_dir / f"rgb_{frame_idx:04d}.jpg"      # frame_idx - 1 (1-based)
            f1 = frames_dir / f"rgb_{frame_idx + 1:04d}.jpg"  # frame_idx     (1-based)
            f2 = frames_dir / f"rgb_{frame_idx + 2:04d}.jpg"  # frame_idx + 1 (1-based)
            if frame_idx >= 1 and f0.is_file() and f1.is_file() and f2.is_file():
                triplets.append({
                    "frames": (f0, f1, f2),
                    "visibility": vis,
                    "x": x,
                    "y": y,
                })
    return triplets


def make_gaussian_heatmap(height: int, width: int, cx: float, cy: float, sigma: float = 3.0) -> np.ndarray:
    """Create a ``[H, W]`` float32 Gaussian target peak centered at ``(cx, cy)``."""
    yy, xx = np.ogrid[:height, :width]
    return np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2.0 * sigma * sigma)).astype(np.float32)


def main() -> None:
    ap = argparse.ArgumentParser(description="Train a TrackNet-style 3-frame ball detector on Sim2Rim.")
    ap.add_argument("--data", type=Path, default=Path("./sim2rim_subset"))
    ap.add_argument("--out", type=Path, default=Path("./runs/tracknet"))
    ap.add_argument("--width", type=int, default=512)
    ap.add_argument("--height", type=int, default=288)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--max-samples", type=int, default=None)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, Dataset

    class ConvBlock(nn.Module):
        def __init__(self, in_ch: int, out_ch: int) -> None:
            super().__init__()
            self.net = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
                nn.BatchNorm2d(out_ch),
                nn.ReLU(inplace=True),
                nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
                nn.BatchNorm2d(out_ch),
                nn.ReLU(inplace=True),
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.net(x)

    class TrackNetLite(nn.Module):
        """Compact 9-channel (3 RGB frames) U-Net for basketball heatmap localization."""

        def __init__(self) -> None:
            super().__init__()
            self.enc1 = ConvBlock(9, 32)
            self.enc2 = ConvBlock(32, 64)
            self.enc3 = ConvBlock(64, 128)
            self.mid = ConvBlock(128, 256)
            self.pool = nn.MaxPool2d(2)
            self.up3 = nn.ConvTranspose2d(256, 128, 2, stride=2)
            self.dec3 = ConvBlock(256, 128)
            self.up2 = nn.ConvTranspose2d(128, 64, 2, stride=2)
            self.dec2 = ConvBlock(128, 64)
            self.up1 = nn.ConvTranspose2d(64, 32, 2, stride=2)
            self.dec1 = ConvBlock(64, 32)
            self.head = nn.Conv2d(32, 1, 1)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            e1 = self.enc1(x)
            e2 = self.enc2(self.pool(e1))
            e3 = self.enc3(self.pool(e2))
            m = self.mid(self.pool(e3))
            d3 = self.dec3(torch.cat([self.up3(m), e3], dim=1))
            d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
            d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
            return self.head(d1)

    class TrackNetDataset(Dataset):
        def __init__(self, triplets: list[dict], width: int, height: int) -> None:
            self.triplets = triplets
            self.w, self.h = width, height

        def __len__(self) -> int:
            return len(self.triplets)

        def __getitem__(self, idx: int):
            item = self.triplets[idx]
            imgs = []
            orig_w, orig_h = 1280, 720
            for fp in item["frames"]:
                im = Image.open(fp).convert("RGB")
                orig_w, orig_h = im.size
                im = im.resize((self.w, self.h), Image.BILINEAR)
                imgs.append(np.asarray(im, dtype=np.float32).transpose(2, 0, 1) / 255.0)
            x_in = np.concatenate(imgs, axis=0)  # (9, H, W)
            if item["visibility"] > 0:
                cx = item["x"] * (self.w / orig_w)
                cy = item["y"] * (self.h / orig_h)
                hm = make_gaussian_heatmap(self.h, self.w, cx, cy, sigma=3.0)
            else:
                cx, cy = -1.0, -1.0
                hm = np.zeros((self.h, self.w), dtype=np.float32)
            return (
                torch.from_numpy(x_in),
                torch.from_numpy(hm[None, ...]),
                torch.tensor([float(item["visibility"]), cx, cy], dtype=torch.float32),
            )

    train_items = discover_tracknet_triplets(args.data, "train")
    val_items = discover_tracknet_triplets(args.data, "val")
    if not train_items:
        train_items = val_items
    if not train_items:
        raise RuntimeError(
            f"No consecutive TrackNet triplets found under {args.data}. "
            "Decode clips with `--frame-stride 1`."
        )
    if args.max_samples:
        train_items = train_items[: args.max_samples]
        val_items = val_items[: max(8, args.max_samples // 4)]

    train_loader = DataLoader(
        TrackNetDataset(train_items, args.width, args.height),
        batch_size=args.batch_size, shuffle=True, num_workers=args.workers,
    )
    val_loader = DataLoader(
        TrackNetDataset(val_items or train_items[:16], args.width, args.height),
        batch_size=args.batch_size, shuffle=False, num_workers=args.workers,
    )

    device = torch.device("cuda" if torch.cuda.is_available() and args.device != "cpu" else "cpu")
    model = TrackNetLite().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    def weighted_bce(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        probs = torch.sigmoid(logits).clamp(1e-6, 1.0 - 1e-6)
        # TrackNet-style focal weighting heavily emphasizes the tiny ball peak over background pixels.
        pos_w = (1.0 - probs) ** 2 * target * 50.0
        neg_w = probs ** 2 * (1.0 - target)
        bce = -(target * torch.log(probs) + (1.0 - target) * torch.log(1.0 - probs))
        return ((pos_w + neg_w) * bce).mean()

    print(f"[tracknet] Training TrackNetLite on {len(train_items)} train / {len(val_items)} val triplets ({device})")
    for epoch in range(1, args.epochs + 1):
        model.train()
        tr_loss = 0.0
        for x, y, _ in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                loss = weighted_bce(model(x), y)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            tr_loss += float(loss.item())

        model.eval()
        errs = []
        with torch.no_grad():
            for x, _, meta in val_loader:
                probs = torch.sigmoid(model(x.to(device)))[:, 0].cpu().numpy()
                for pred_hm, (vis, gx, gy) in zip(probs, meta.numpy()):
                    if vis > 0.5:
                        py, px = np.unravel_index(np.argmax(pred_hm), pred_hm.shape)
                        errs.append(float(np.hypot(px - gx, py - gy)))
        mean_err = float(np.mean(errs)) if errs else float("nan")
        acc_10px = float(np.mean([e <= 10.0 for e in errs])) if errs else 0.0
        print(
            f"  epoch {epoch}/{args.epochs}  loss={tr_loss / max(1, len(train_loader)):.5f}  "
            f"val_mean_err={mean_err:.1f}px  val_acc@10px={acc_10px * 100:.1f}%"
        )

    out_ckpt = args.out / "tracknet_lite.pt"
    out_ckpt.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), out_ckpt)
    print(f"Saved checkpoint -> {out_ckpt}")


if __name__ == "__main__":
    main()
