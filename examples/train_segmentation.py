"""Train PyTorch / Torchvision segmentation models on Sim2Rim pixel-exact masks.

Supports two modes using clips unpacked with ``examples/prepare_hf_subset.py --only-with-masks``:

  1. ``--mode instance``:
     Fine-tunes ``maskrcnn_resnet50_fpn_v2`` for 5-class instance segmentation
     (``player``, ``referee``, ``ball``, ``rim``, ``backboard``) using COCO RLE
     masks from ``labels/coco/instances_keypoints.json`` (automatically skipping
     ``iscrowd=1`` sideline bench ignore regions).

  2. ``--mode court_lines``:
     Fine-tunes ``deeplabv3_resnet50`` for binary painted court-line segmentation
     using ``labels/court_lines/lines_XXXX.png`` with BCE + Dice loss and IoU metrics.

Examples:
    uv pip install torch torchvision pycocotools pillow numpy

    uv run python examples/train_segmentation.py --data ./sim2rim_seg --mode instance --epochs 3
    uv run python examples/train_segmentation.py --data ./sim2rim_seg --mode court_lines --epochs 5
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
from PIL import Image


def discover_instance_samples(data_root: Path, split: str) -> list[dict]:
    """Index frames with pixel-exact COCO RLE masks under ``<data_root>/clips/<split>/``."""
    split_dir = data_root / "clips" / split
    if not split_dir.is_dir():
        return []

    samples: list[dict] = []
    for clip_dir in sorted(p for p in split_dir.iterdir() if p.is_dir()):
        coco_path = clip_dir / "labels" / "coco" / "instances_keypoints.json"
        if not coco_path.is_file():
            continue
        coco = json.loads(coco_path.read_text())
        anns_by_img: dict[int, list[dict]] = defaultdict(list)
        for ann in coco.get("annotations", []):
            if ann.get("iscrowd", 0) != 0:
                continue
            seg = ann.get("segmentation")
            if not isinstance(seg, dict) or "counts" not in seg:
                continue
            x, y, w, h = ann["bbox"]
            if w < 2.0 or h < 2.0:
                continue
            anns_by_img[int(ann["image_id"])].append(ann)

        for img_info in coco.get("images", []):
            img_path = clip_dir / img_info["file_name"]
            anns = anns_by_img.get(int(img_info["id"]))
            if img_path.is_file() and anns:
                samples.append({
                    "image_path": img_path,
                    "width": int(img_info["width"]),
                    "height": int(img_info["height"]),
                    "annotations": anns,
                })
    return samples


def discover_court_line_samples(data_root: Path, split: str) -> list[tuple[Path, Path]]:
    """Index ``(rgb_path, court_line_mask_path)`` pairs under ``<data_root>/clips/<split>/``."""
    split_dir = data_root / "clips" / split
    if not split_dir.is_dir():
        return []

    pairs: list[tuple[Path, Path]] = []
    for clip_dir in sorted(p for p in split_dir.iterdir() if p.is_dir()):
        frames_dir = clip_dir / "frames"
        lines_dir = clip_dir / "labels" / "court_lines"
        if not frames_dir.is_dir() or not lines_dir.is_dir():
            continue
        for img_path in sorted(frames_dir.glob("rgb_*.jpg")):
            idx_str = img_path.stem.split("_")[-1]
            mask_path = lines_dir / f"lines_{idx_str}.png"
            if mask_path.is_file():
                pairs.append((img_path, mask_path))
    return pairs


def train_instance(args: argparse.Namespace) -> None:
    from pycocotools import mask as mask_utils
    import torch
    from torch.utils.data import DataLoader, Dataset
    from torchvision.models.detection import MaskRCNN_ResNet50_FPN_V2_Weights, maskrcnn_resnet50_fpn_v2
    from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
    from torchvision.models.detection.mask_rcnn import MaskRCNNPredictor

    class Sim2RimInstanceDataset(Dataset):
        def __init__(self, samples: list[dict]) -> None:
            self.samples = samples

        def __len__(self) -> int:
            return len(self.samples)

        def __getitem__(self, idx: int):
            item = self.samples[idx]
            img = np.asarray(Image.open(item["image_path"]).convert("RGB"), dtype=np.float32) / 255.0
            img_t = torch.from_numpy(img).permute(2, 0, 1)

            h_im, w_im = item["height"], item["width"]
            boxes, labels, masks = [], [], []
            for ann in item["annotations"]:
                x, y, w, h = ann["bbox"]
                rle = ann["segmentation"]
                if isinstance(rle["counts"], list):
                    rle = mask_utils.frPyObjects(rle, h_im, w_im)
                elif isinstance(rle["counts"], str):
                    rle = {"size": rle["size"], "counts": rle["counts"].encode("utf-8")}
                m = mask_utils.decode(rle)
                if m.sum() == 0:
                    continue
                boxes.append([x, y, x + w, y + h])
                labels.append(int(ann["category_id"]))  # 1..5 (0 = background)
                masks.append(m.astype(np.uint8))

            if not boxes:
                target = {
                    "boxes": torch.zeros((0, 4), dtype=torch.float32),
                    "labels": torch.zeros((0,), dtype=torch.int64),
                    "masks": torch.zeros((0, h_im, w_im), dtype=torch.uint8),
                }
            else:
                target = {
                    "boxes": torch.tensor(boxes, dtype=torch.float32),
                    "labels": torch.tensor(labels, dtype=torch.int64),
                    "masks": torch.from_numpy(np.stack(masks, axis=0)),
                }
            return img_t, target

    train_samples = discover_instance_samples(args.data, "train")
    val_samples = discover_instance_samples(args.data, "val")
    if not train_samples:
        train_samples = val_samples
    if not train_samples:
        raise RuntimeError(f"No COCO RLE instance masks found under {args.data}. Run prepare_hf_subset.py --only-with-masks.")

    if args.max_samples:
        train_samples = train_samples[: args.max_samples]
        val_samples = val_samples[: max(1, args.max_samples // 4)]

    loader = DataLoader(
        Sim2RimInstanceDataset(train_samples),
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        collate_fn=lambda batch: tuple(zip(*batch)),
    )

    device = torch.device("cuda" if torch.cuda.is_available() and args.device != "cpu" else "cpu")
    num_classes = 6  # background + 5 Sim2Rim classes (player, referee, ball, rim, backboard)
    model = maskrcnn_resnet50_fpn_v2(weights=MaskRCNN_ResNet50_FPN_V2_Weights.DEFAULT)
    in_feats = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_feats, num_classes)
    in_feats_mask = model.roi_heads.mask_predictor.conv5_mask.in_channels
    model.roi_heads.mask_predictor = MaskRCNNPredictor(in_feats_mask, 256, num_classes)
    model.to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    print(f"[instance] Training Mask R-CNN on {len(train_samples)} frames ({device})")
    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        for images, targets in loader:
            images = [im.to(device) for im in images]
            targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                loss_dict = model(images, targets)
                loss = sum(loss_dict.values())
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            total_loss += float(loss.item())
        print(f"  epoch {epoch}/{args.epochs}  train_loss={total_loss / max(1, len(loader)):.4f}")

    out_ckpt = args.out / "maskrcnn_sim2rim.pt"
    out_ckpt.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), out_ckpt)
    print(f"Saved checkpoint -> {out_ckpt}")


def train_court_lines(args: argparse.Namespace) -> None:
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, Dataset
    from torchvision.models.segmentation import DeepLabV3_ResNet50_Weights, deeplabv3_resnet50

    class CourtLineDataset(Dataset):
        def __init__(self, pairs: list[tuple[Path, Path]], size: tuple[int, int]) -> None:
            self.pairs = pairs
            self.w, self.h = size
            self.mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)[:, None, None]
            self.std = np.array([0.229, 0.224, 0.225], dtype=np.float32)[:, None, None]

        def __len__(self) -> int:
            return len(self.pairs)

        def __getitem__(self, idx: int):
            img_p, mask_p = self.pairs[idx]
            img = Image.open(img_p).convert("RGB").resize((self.w, self.h), Image.BILINEAR)
            mask = Image.open(mask_p).convert("L").resize((self.w, self.h), Image.NEAREST)
            arr = np.asarray(img, dtype=np.float32).transpose(2, 0, 1) / 255.0
            arr = (arr - self.mean) / self.std
            m = (np.asarray(mask, dtype=np.uint8) > 127).astype(np.float32)[None, ...]
            return torch.from_numpy(arr), torch.from_numpy(m)

    train_pairs = discover_court_line_samples(args.data, "train")
    val_pairs = discover_court_line_samples(args.data, "val")
    if not train_pairs:
        train_pairs = val_pairs
    if not train_pairs:
        raise RuntimeError(f"No court_lines PNG masks found under {args.data}. Run prepare_hf_subset.py --only-with-masks.")

    if args.max_samples:
        train_pairs = train_pairs[: args.max_samples]
        val_pairs = val_pairs[: max(2, args.max_samples // 4)]

    size = (640, 360)
    train_loader = DataLoader(
        CourtLineDataset(train_pairs, size), batch_size=args.batch_size, shuffle=True,
        num_workers=args.workers, drop_last=len(train_pairs) >= args.batch_size,
    )
    val_loader = DataLoader(
        CourtLineDataset(val_pairs or train_pairs[:4], size), batch_size=args.batch_size,
        shuffle=False, num_workers=args.workers,
    )

    device = torch.device("cuda" if torch.cuda.is_available() and args.device != "cpu" else "cpu")
    model = deeplabv3_resnet50(weights=DeepLabV3_ResNet50_Weights.DEFAULT)
    model.classifier[4] = nn.Conv2d(256, 1, kernel_size=1)
    if model.aux_classifier is not None:
        model.aux_classifier[4] = nn.Conv2d(256, 1, kernel_size=1)
    model.to(device)

    bce = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([6.0], device=device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    def dice_loss(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        probs = torch.sigmoid(logits)
        inter = (probs * target).sum(dim=(1, 2, 3))
        denom = probs.sum(dim=(1, 2, 3)) + target.sum(dim=(1, 2, 3)) + 1e-6
        return (1.0 - (2.0 * inter + 1e-6) / denom).mean()

    print(f"[court_lines] Training DeepLabV3-ResNet50 on {len(train_pairs)} train / {len(val_pairs)} val frames ({device})")
    for epoch in range(1, args.epochs + 1):
        model.train()
        tr_loss = 0.0
        for imgs, masks in train_loader:
            imgs, masks = imgs.to(device), masks.to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                out = model(imgs)["out"]
                loss = bce(out, masks) + dice_loss(out, masks)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            tr_loss += float(loss.item())

        model.eval()
        inter_tot, union_tot = 0.0, 0.0
        with torch.no_grad():
            for imgs, masks in val_loader:
                imgs, masks = imgs.to(device), masks.to(device)
                preds = (torch.sigmoid(model(imgs)["out"]) > 0.5).float()
                inter_tot += float((preds * masks).sum().item())
                union_tot += float(((preds + masks) > 0).float().sum().item())
        iou = inter_tot / max(1.0, union_tot)
        print(f"  epoch {epoch}/{args.epochs}  train_loss={tr_loss / max(1, len(train_loader)):.4f}  val_iou={iou:.4f}")

    out_ckpt = args.out / "deeplabv3_court_lines.pt"
    out_ckpt.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), out_ckpt)
    print(f"Saved checkpoint -> {out_ckpt}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Train Mask R-CNN or DeepLabV3 on Sim2Rim pixel masks.")
    ap.add_argument("--data", type=Path, default=Path("./sim2rim_subset"))
    ap.add_argument("--mode", choices=["instance", "court_lines"], default="instance")
    ap.add_argument("--out", type=Path, default=Path("./runs/segmentation"))
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--max-samples", type=int, default=None, help="Optional cap on training frames for smoke tests")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    if args.mode == "instance":
        train_instance(args)
    else:
        train_court_lines(args)


if __name__ == "__main__":
    main()
