# Training with Sim2Rim recordings

Use the production labels from `python -m sim2rim`. See [production](../docs/PRODUCTION.md) and the [label conventions](../docs/LABELS.md). Run the examples from the source checkout. Choose compatible PyTorch and Torchvision builds for your machine.

```sh
uv sync --extra production --extra hf
uv pip install torch torchvision pyyaml ultralytics
. .venv/bin/activate
```

## Prepare data

For new motion, point `--data` directly at a rendered bulk job with `clips/train` and `clips/val`. Keep RGB frames, request all tasks and enable the ID pass for masks. Each group may contain a single view or a `views/<camera>` rig. For separate `generate` runs, put each complete clip directory under the appropriate split. Use disjoint seeds across train, validation and test.

Alternatively, prepare a fresh subset from a local `hf/` export or a Hub dataset. The older [published dataset](https://huggingface.co/datasets/nyamkhuu/sim2rim-hoops-10h-720p) uses the previous simulator. Replace the local path below with its repository ID to use those clips. Local exports can use Parquet or JSONL. Hub metadata uses Parquet.

```sh
python examples/prepare_hf_subset.py --repo out/bulk/hf --out out/subset \
  --splits train val --max-clips 4 --frame-stride 1 --max-frames-per-clip 180 --only-with-masks
```

The limit counts views per split. `--only-multiview` selects views belonging to a rig. To keep a complete rig, specify all its view IDs with `--clip-ids` and `--max-clips 0`. For annotation-only pose lifting, replace the frame and mask flags with `--skip-frames`. Subsets record seed, camera, FPS, world key when available, and synchronized group in `manifest.json`.

## Run one task

```sh
python examples/train_yolo.py --data out/subset --task detect --epochs 20
python examples/train_yolo.py --data out/subset --task pose --epochs 30
python examples/train_yolo.py --data out/subset --task court --epochs 30
python examples/train_segmentation.py --data out/subset --mode instance --epochs 10
python examples/train_segmentation.py --data out/subset --mode court_lines --epochs 15
python examples/train_tracknet.py --data out/subset --epochs 20
python examples/train_action_spotting.py --data out/subset --mode ava --epochs 15
python examples/train_action_spotting.py --data out/subset --mode events --epochs 15
python examples/train_pose3d_lift.py --data out/subset --epochs 15
```

| Task | Input and interpretation |
| --- | --- |
| YOLO11 detection | Five classes in `labels/yolo/detect`. Add `--device cpu` for CPU training. |
| YOLO11 human pose | Two classes with 17 COCO joints in `labels/yolo/pose`. |
| YOLO11 court | One class with 33 court landmarks in `labels/yolo/court`. |
| Mask R-CNN | Five classes in COCO RLE masks. Glass backboards have boxes without masks, so only opaque ones are trained. Excludes crowd regions. Reports training loss only. |
| DeepLabV3 | Binary visible court lines from `labels/court_lines`. Reports validation IoU. |
| TrackNetLite | Three consecutive frames per center in `labels/tracknet/Label.csv`. Error uses visible balls in resized pixels. |
| ResNet-18 | Multi-label AVA person crops sampled at whole seconds using each clip's FPS. Reports micro F1. |
| R3D-18 | Eight frames spaced two apart, requiring at least 15 decoded source frames. Targets include events between sampled frames. |
| Pose MLP | 29 joints from `labels/master.jsonl`. MPJPE is root-relative in camera coordinates, in mm. Synthetic ground-truth inputs include occluded joint locations. |

For YOLO, `--prepare-only` builds image and label pairs without loading weights. Use a fresh `--work-dir` for each run. For segmentation and action models, `--from-scratch` avoids downloading weights. Start small with `--epochs 1 --max-samples 8` on the PyTorch examples. All scored runs require populated, separate train and validation samples. The scripts reject repeated seeds and world identifiers across splits. Keep neighboring clips, views, slices and re-encodes together even if you change their metadata.

## Plan for real footage

Match target frame rates, lens, cropping, compression, motion blur, person height and ball size distributions. Retain difficult cases such as partial bodies, overlapping hands, referees, camera cuts, fast passes and tiny balls. Check masks and visibility against decoded RGB before scaling up. For pose, measure the effect of detector noise and missing joints. Ground-truth projections give an optimistic input.

Reserve whole real games for validation and separate unseen games for final testing. Keep all views and replay angles together. Use the [local player detector evaluation](../docs/detector-validation.md) to check the workflow and inspect recall by game, size and motion. Synthetic validation cannot establish real-world performance.
