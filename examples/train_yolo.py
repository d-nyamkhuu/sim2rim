"""Train Ultralytics YOLO11 on Sim2Rim detection, 17-KP human pose, or 33-KP court keypoints.

Reads unpacked clip directories produced by ``examples/prepare_hf_subset.py``
(or generated locally by ``sim2rim bulk``), assembles a unified Ultralytics
directory tree with zero-copy image symlinks and matching ``.txt`` labels,
writes ``data.yaml``, and launches ``YOLO(...).train(...)``.

Supported tasks:
  - ``detect`` : 5 classes (player, referee, ball, rim, backboard)
  - ``pose``   : 17-keypoint COCO human pose (player, referee)
  - ``court``  : 33-keypoint Roboflow basketball court registration (court)

Examples:
    uv pip install ultralytics pyyaml

    # 1. Object detection (players, refs, ball, rim, backboard)
    uv run python examples/train_yolo.py --data ./sim2rim_subset --task detect --epochs 20

    # 2. 17-keypoint player & referee pose
    uv run python examples/train_yolo.py --data ./sim2rim_subset --task pose --epochs 30

    # 3. 33-keypoint basketball court registration
    uv run python examples/train_yolo.py --data ./sim2rim_subset --task court --epochs 30
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import shutil

import yaml

TASK_DEFAULTS: dict[str, dict] = {
    "detect": {
        "weights": "yolo11n.pt",
        "names": {0: "player", 1: "referee", 2: "ball", 3: "rim", 4: "backboard"},
    },
    "pose": {
        "weights": "yolo11n-pose.pt",
        "kpt_shape": [17, 3],
        "flip_idx": [0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15],
        "names": {0: "player", 1: "referee"},
    },
    "court": {
        "weights": "yolo11n-pose.pt",
        "kpt_shape": [33, 3],
        "flip_idx": [
            27, 28, 29, 30, 31, 32, 26, 24, 25, 21, 22, 23, 18, 19, 20, 15, 16, 17,
            12, 13, 14, 9, 10, 11, 7, 8, 6, 0, 1, 2, 3, 4, 5,
        ],
        "names": {0: "court"},
    },
}


def _link_or_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    try:
        os.symlink(src.resolve(), dst)
    except OSError:
        shutil.copy2(src, dst)


def build_yolo_dataset(data_root: Path, task: str, out_dir: Path) -> tuple[Path, dict[str, int]]:
    """Assemble an Ultralytics-ready dataset under ``out_dir`` and return ``(data_yaml, counts)``."""
    if task not in TASK_DEFAULTS:
        raise ValueError(f"Unknown task {task!r}; expected one of {list(TASK_DEFAULTS)}")

    clips_root = data_root / "clips"
    if not clips_root.is_dir():
        raise FileNotFoundError(f"Expected {clips_root}; run examples/prepare_hf_subset.py first.")

    counts: dict[str, int] = {}
    for split in ("train", "val", "test"):
        split_dir = clips_root / split
        if not split_dir.is_dir():
            continue
        img_out = out_dir / "images" / split
        lbl_out = out_dir / "labels" / split
        img_out.mkdir(parents=True, exist_ok=True)
        lbl_out.mkdir(parents=True, exist_ok=True)

        n_pairs = 0
        for clip_dir in sorted(p for p in split_dir.iterdir() if p.is_dir()):
            frames_dir = clip_dir / "frames"
            yolo_lbls = clip_dir / "labels" / "yolo" / task / "labels"
            if not frames_dir.is_dir() or not yolo_lbls.is_dir():
                continue
            for img_path in sorted(frames_dir.glob("rgb_*.jpg")):
                lbl_path = yolo_lbls / f"{img_path.stem}.txt"
                if not lbl_path.is_file():
                    continue
                stem = f"{clip_dir.name}_{img_path.stem}"
                _link_or_copy(img_path, img_out / f"{stem}.jpg")
                shutil.copy2(lbl_path, lbl_out / f"{stem}.txt")
                n_pairs += 1
        if n_pairs > 0:
            counts[split] = n_pairs

    if not counts:
        raise RuntimeError(f"No matched frame/label pairs found for task={task!r} under {clips_root}")

    val_split = "val" if "val" in counts else next(iter(counts))
    train_split = "train" if "train" in counts else val_split
    cfg: dict = {
        "path": str(out_dir.resolve()),
        "train": f"images/{train_split}",
        "val": f"images/{val_split}",
        "names": TASK_DEFAULTS[task]["names"],
    }
    if "test" in counts:
        cfg["test"] = "images/test"
    if "kpt_shape" in TASK_DEFAULTS[task]:
        cfg["kpt_shape"] = TASK_DEFAULTS[task]["kpt_shape"]
        cfg["flip_idx"] = TASK_DEFAULTS[task]["flip_idx"]

    yaml_path = out_dir / "data.yaml"
    yaml_path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    return yaml_path, counts


def main() -> None:
    ap = argparse.ArgumentParser(description="Train Ultralytics YOLO11 on Sim2Rim labels.")
    ap.add_argument("--data", type=Path, default=Path("./sim2rim_subset"), help="Root from prepare_hf_subset.py")
    ap.add_argument("--task", choices=["detect", "pose", "court"], default="detect")
    ap.add_argument("--work-dir", type=Path, default=None, help="Directory for assembled YOLO dataset")
    ap.add_argument("--weights", default=None, help="Pretrained YOLO weights (auto-selected by task if omitted)")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--device", default="0", help="CUDA device ('0', '0,1', or 'cpu')")
    ap.add_argument("--prepare-only", action="store_true", help="Only build YOLO dataset & data.yaml without training")
    args = ap.parse_args()

    work_dir = args.work_dir or (args.data / f"yolo_{args.task}")
    yaml_path, counts = build_yolo_dataset(args.data, args.task, work_dir)
    print(f"Built YOLO {args.task} dataset at {work_dir} ({counts}) -> {yaml_path}")
    if args.prepare_only:
        return

    from ultralytics import YOLO

    weights = args.weights or TASK_DEFAULTS[args.task]["weights"]
    model = YOLO(weights)
    model.train(
        data=str(yaml_path),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        project=str(work_dir / "runs"),
        name=f"sim2rim_{args.task}",
    )


if __name__ == "__main__":
    main()
