# Sim2Rim Training Examples

Runnable, self-contained training scripts demonstrating how to train computer-vision models across all major label modalities exported by `sim2rim` and published in [`nyamkhuu/sim2rim-hoops-10h-720p`](https://huggingface.co/datasets/nyamkhuu/sim2rim-hoops-10h-720p).

Every script works identically on clips unpacked from Hugging Face via `prepare_hf_subset.py` or generated locally with `sim2rim bulk` / `sim2rim generate`.

## Quick Start

### 1. Install dependencies with `uv`

```bash
uv sync --extra hf
uv pip install pyyaml torch torchvision ultralytics
```

### 2. Download & materialize a subset from Hugging Face

```bash
# 4 train + 4 val clips with pixel-exact masks (180 consecutive frames each)
uv run python examples/prepare_hf_subset.py \
  --repo nyamkhuu/sim2rim-hoops-10h-720p \
  --out ./sim2rim_data \
  --splits train val \
  --max-clips 4 \
  --frame-stride 1 \
  --max-frames-per-clip 180 \
  --only-with-masks
```

> **Tip:** For `--skip-frames` tasks (such as `train_pose3d_lift.py`), you can skip MP4 downloads completely and pull only the lightweight `.tar.gz` annotation shards:
> ```bash
> uv run python examples/prepare_hf_subset.py --out ./sim2rim_pose3d --max-clips 20 --skip-frames
> ```

---

## Training Scripts & Verified Smoke-Test Results

All 9 pipelines below were verified end-to-end on an **NVIDIA L4 (24 GB)** GPU using live shards from `nyamkhuu/sim2rim-hoops-10h-720p` (4 Cycles train clips vs. 4 unseen EEVEE val clips, 180 frames/clip):

| Script | Model & Task | Label Source | Example Command | Verified L4 Smoke-Test Metric |
| :--- | :--- | :--- | :--- | :--- |
| [`train_yolo.py`](train_yolo.py) | **YOLO11n** 5-class Detection (`player`, `referee`, `ball`, `rim`, `backboard`) | `labels/yolo/detect/` | `uv run python examples/train_yolo.py --data ./sim2rim_data --task detect --epochs 20` | 3 ep: `mAP50 = 0.682` (`player 0.964`, `referee 0.862`) |
| [`train_yolo.py`](train_yolo.py) | **YOLO11n-pose** 17-KP Human Pose | `labels/yolo/pose/` | `uv run python examples/train_yolo.py --data ./sim2rim_data --task pose --epochs 30` | 3 ep: `Pose mAP50 = 0.686` (`player 0.855`) |
| [`train_yolo.py`](train_yolo.py) | **YOLO11n-pose** 33-KP Court Registration | `labels/yolo/court/` | `uv run python examples/train_yolo.py --data ./sim2rim_data --task court --epochs 30` | 3 ep: `Court Box mAP50 = 0.777` |
| [`train_segmentation.py`](train_segmentation.py) | **Mask R-CNN R50-FPN-v2** Instance Segmentation | `labels/coco/instances_keypoints.json` (RLE) | `uv run python examples/train_segmentation.py --data ./sim2rim_data --mode instance --epochs 10` | 2 ep: `train_loss 1.289 → 0.423` |
| [`train_segmentation.py`](train_segmentation.py) | **DeepLabV3-R50** Court-Line Segmentation | `labels/court_lines/lines_*.png` | `uv run python examples/train_segmentation.py --data ./sim2rim_data --mode court_lines --epochs 15` | 3 ep: `val_iou 0.073 → 0.170` |
| [`train_tracknet.py`](train_tracknet.py) | **TrackNetLite** 3-Frame Ball Heatmap CNN | `labels/tracknet/Label.csv` | `uv run python examples/train_tracknet.py --data ./sim2rim_data --epochs 20` | 4 ep: `loss 0.139 → 0.041`, `err 185 → 118 px` |
| [`train_action_spotting.py`](train_action_spotting.py) | **ResNet-18** 31-Class AVA Person Actions | `labels/ava/actions.csv` | `uv run python examples/train_action_spotting.py --data ./sim2rim_data --mode ava --epochs 15` | 4 ep: `val_micro_f1 0.346 → 0.417` |
| [`train_action_spotting.py`](train_action_spotting.py) | **R3D-18** 3D CNN Temporal Event Spotting | `labels/events/Labels-v2.json` | `uv run python examples/train_action_spotting.py --data ./sim2rim_data --mode events --epochs 15` | 4 ep: `val_loss 0.399 → 0.218` |
| [`train_pose3d_lift.py`](train_pose3d_lift.py) | **Residual MLP** 2D→3D Pose Lifter (29 joints) | `labels/master.jsonl` (no video needed) | `uv run python examples/train_pose3d_lift.py --data ./sim2rim_data --epochs 15` | 15 ep: `val_mpjpe 146.8 → 68.7 mm` |

For complete label format specifications, coordinate conventions, and class IDs, see [`docs/LABELS.md`](../docs/LABELS.md).
