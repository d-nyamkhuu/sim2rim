"""Train a 2D-to-3D basketball pose lifter directly from Sim2Rim ``master.jsonl`` (no video required).

Reads per-frame 29-joint 2D projections (``keypoints_2d``), visibility flags
(``keypoints_vis``), camera extrinsics (``R, t``), and 3D world joints
(``keypoints_3d``), converts 3D targets into camera coordinates relative to the
pelvis root joint (index 0), and trains a Martinez-style residual MLP evaluated
by **MPJPE (mm)**.

Because this uses only annotation shards, you can prepare data without downloading
any MP4 videos:

    uv run python examples/prepare_hf_subset.py --out ./sim2rim_pose3d --max-clips 20 --skip-frames
    uv run python examples/train_pose3d_lift.py --data ./sim2rim_pose3d --epochs 15
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

NUM_JOINTS = 29
ROOT_IDX = 0  # pelvis


def load_pose_pairs(data_root: Path, split: str, *, max_samples: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Load ``(X_2d_vis [N, 87], Y_3d_cam_rel [N, 29, 3])`` from ``labels/master.jsonl``."""
    split_dir = data_root / "clips" / split
    if not split_dir.is_dir():
        return np.zeros((0, NUM_JOINTS * 3), dtype=np.float32), np.zeros((0, NUM_JOINTS, 3), dtype=np.float32)

    xs: list[np.ndarray] = []
    ys: list[np.ndarray] = []
    for clip_dir in sorted(p for p in split_dir.iterdir() if p.is_dir()):
        master_path = clip_dir / "labels" / "master.jsonl"
        if not master_path.is_file():
            continue
        with master_path.open("r") as f:
            for line in f:
                rec = json.loads(line)
                cam = rec["camera"]
                R = np.asarray(cam["R"], dtype=np.float32).reshape(3, 3)
                t = np.asarray(cam["t"], dtype=np.float32).reshape(3)
                for obj in rec["objects"]:
                    if not obj.get("in_view"):
                        continue
                    vis = np.asarray(obj["keypoints_vis"], dtype=np.float32)
                    if (vis > 0).sum() < 12:
                        continue
                    kp2d = np.asarray(obj["keypoints_2d"], dtype=np.float32).reshape(NUM_JOINTS, 2)
                    kp3d_w = np.asarray(obj["keypoints_3d"], dtype=np.float32).reshape(NUM_JOINTS, 3)

                    # Center & scale 2D pose by pelvis + torso/person span for translation/zoom invariance.
                    root_2d = kp2d[ROOT_IDX]
                    rel_2d = kp2d - root_2d
                    scale = float(np.linalg.norm(rel_2d[vis > 0], axis=-1).mean()) + 1e-4
                    norm_2d = np.where(vis[:, None] > 0, rel_2d / scale, 0.0)
                    feat = np.concatenate([norm_2d, (vis[:, None] / 2.0)], axis=-1).reshape(-1)

                    # Camera-space root-relative 3D joint positions in metres.
                    kp3d_cam = (kp3d_w @ R.T) + t
                    kp3d_rel = kp3d_cam - kp3d_cam[ROOT_IDX]
                    xs.append(feat.astype(np.float32))
                    ys.append(kp3d_rel.astype(np.float32))
                    if max_samples is not None and len(xs) >= max_samples:
                        return np.stack(xs, axis=0), np.stack(ys, axis=0)

    if not xs:
        return np.zeros((0, NUM_JOINTS * 3), dtype=np.float32), np.zeros((0, NUM_JOINTS, 3), dtype=np.float32)
    return np.stack(xs, axis=0), np.stack(ys, axis=0)


def main() -> None:
    ap = argparse.ArgumentParser(description="Train a 2D->3D basketball pose lifter on Sim2Rim master.jsonl.")
    ap.add_argument("--data", type=Path, default=Path("./sim2rim_subset"))
    ap.add_argument("--out", type=Path, default=Path("./runs/pose3d_lift"))
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--hidden", type=int, default=512)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--max-samples", type=int, default=50000)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, TensorDataset

    class ResidualLinearBlock(nn.Module):
        def __init__(self, dim: int, dropout: float = 0.2) -> None:
            super().__init__()
            self.block = nn.Sequential(
                nn.Linear(dim, dim),
                nn.BatchNorm1d(dim),
                nn.ReLU(inplace=True),
                nn.Dropout(dropout),
                nn.Linear(dim, dim),
                nn.BatchNorm1d(dim),
                nn.ReLU(inplace=True),
                nn.Dropout(dropout),
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x + self.block(x)

    class Pose3DLifter(nn.Module):
        def __init__(self, in_dim: int = NUM_JOINTS * 3, hidden: int = 512) -> None:
            super().__init__()
            self.stem = nn.Sequential(nn.Linear(in_dim, hidden), nn.BatchNorm1d(hidden), nn.ReLU(inplace=True))
            self.res1 = ResidualLinearBlock(hidden)
            self.res2 = ResidualLinearBlock(hidden)
            self.head = nn.Linear(hidden, NUM_JOINTS * 3)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            out = self.head(self.res2(self.res1(self.stem(x)))).view(-1, NUM_JOINTS, 3)
            out[:, ROOT_IDX, :] = 0.0
            return out

    x_tr, y_tr = load_pose_pairs(args.data, "train", max_samples=args.max_samples)
    x_va, y_va = load_pose_pairs(args.data, "val", max_samples=max(2000, args.max_samples // 5))
    if len(x_tr) == 0:
        n_split = int(len(x_va) * 0.8)
        x_tr, y_tr, x_va, y_va = x_va[:n_split], y_va[:n_split], x_va[n_split:], y_va[n_split:]
    if len(x_tr) == 0:
        raise RuntimeError(f"No pose samples found under {args.data}/clips/.")

    tr_loader = DataLoader(TensorDataset(torch.from_numpy(x_tr), torch.from_numpy(y_tr)), batch_size=args.batch_size, shuffle=True)
    va_loader = DataLoader(TensorDataset(torch.from_numpy(x_va), torch.from_numpy(y_va)), batch_size=args.batch_size, shuffle=False)

    device = torch.device("cuda" if torch.cuda.is_available() and args.device != "cpu" else "cpu")
    model = Pose3DLifter(hidden=args.hidden).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    print(f"[pose3d] Training 2D->3D pose lifter on {len(x_tr)} train / {len(x_va)} val poses ({device})")
    for epoch in range(1, args.epochs + 1):
        model.train()
        tr_loss = 0.0
        for bx, by in tr_loader:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad(set_to_none=True)
            pred = model(bx)
            loss = torch.linalg.norm(pred - by, dim=-1).mean()  # direct MPJPE loss in metres
            loss.backward()
            optimizer.step()
            tr_loss += float(loss.item())
        scheduler.step()

        model.eval()
        mpjpe_mm = []
        with torch.no_grad():
            for bx, by in va_loader:
                pred = model(bx.to(device))
                err = torch.linalg.norm(pred - by.to(device), dim=-1).mean().item() * 1000.0
                mpjpe_mm.append(err)
        print(
            f"  epoch {epoch}/{args.epochs}  train_mpjpe={tr_loss / max(1, len(tr_loader)) * 1000.0:.1f}mm  "
            f"val_mpjpe={float(np.mean(mpjpe_mm)):.1f}mm"
        )

    out_ckpt = args.out / "pose3d_lifter.pt"
    out_ckpt.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), out_ckpt)
    print(f"Saved checkpoint -> {out_ckpt}")


if __name__ == "__main__":
    main()
