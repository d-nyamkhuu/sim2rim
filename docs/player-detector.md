# Detecting basketball players with a pretrained person detector

[The player detector](../tools/evaluation/player_detector.py) uses a fixed TorchVision COCO model to propose people. A small linear model learns to move players above officials, spectators and other false positives. It can run offline once you have the COCO weights and a fitted player head.

**The original mixed training comparison lost 5.20 AP50 points against real-only training.** A follow-up using arena renders gained 0.57 points on average, with a loss in one of the three games. Changing how duplicate boxes are labeled gave a much larger gain across training conditions. These historical recordings influenced simulator development. They provide a small diagnostic study, with no reliable estimate of performance on new games.

## Run on a new image or video

Install Sim2Rim and matching PyTorch and TorchVision builds for your hardware. The measured run used Python 3.13, PyTorch 2.14.1+cu130, TorchVision 0.29.1+cu130, OpenCV 4.14.0 and NumPy 2.4.6 on an NVIDIA L4. The CLI verifies the SHA-256 of the official [Faster R-CNN ResNet-50 FPN V2 COCO weights](https://download.pytorch.org/models/fasterrcnn_resnet50_fpn_v2_coco-dd69338a.pth). Model files and study recordings are separate from the Git checkout.

```bash
python -m pip install -e '.[production]' torch torchvision
python -m unittest tests.test_player_detector
study=out/transfer6/detector
mkdir -p "$study"
weights="$study/fasterrcnn_resnet50_fpn_v2_coco-dd69338a.pth"
test -f "$weights" || curl -fL "https://download.pytorch.org/models/${weights##*/}" -o "$weights"
```

Use the following paths relative to `$study` for the local study bundle, or [fit your own heads](#train-and-evaluate). The examples use the first fixed seed, 17. The original deployment candidate was set before scoring. All other options below are exploratory. “Synthetic” describes the player head's training data. All options use a network pretrained on real COCO photographs.

| Player head | File |
| --- | --- |
| Original mixed, varied scenes | `results/17/all-mixed-varied.npy` |
| One-to-one, varied synthetic only | `unique/17/all-synthetic-varied.npy` |
| One-to-one, real only | `unique/17/all-real.npy` or the identical `unique_matched/17/all-real.npy` |
| One-to-one, arena synthetic only | `unique_matched/17/all-synthetic-varied.npy` |
| One-to-one, real and arena | `unique_matched/17/all-mixed-varied.npy` |

```bash
python -m tools.evaluation.player_detector --weights "$weights" --out out/game.jsonl predict \
  --head "$study/unique_matched/17/all-mixed-varied.npy" --video game.mp4 --min-score 0
python -m tools.evaluation.player_detector --weights "$weights" --out out/frame.jsonl predict \
  --head "$study/unique_matched/17/all-synthetic-varied.npy" --image frame.jpg --min-score 0
```

Use a regular local media file and a fresh output path. Add `--device cpu` before `predict` for CPU inference. Each line gives a zero-based decoded frame, width, height and detections as `[logit, [left, top, right, bottom]]` in decoded pixels. A still image has frame index 0. Frames are resized to 640×360 for inference, stretching other aspect ratios. For comparison with study annotations multiply horizontal coordinates by 640/width and vertical ones by 360/height. The adjacent `.meta.json` records dimensions used for inference, model and source hashes, threshold, and decoded versus expected frame counts. Investigate a mismatch. When evaluating, check every labeled frame is present even if the expected length was unknown.

Omit `--min-score` to retain up to 100 ranked candidates for AP, including negative logits. **Do not use the number of exported boxes as a player count.** Zero is the study operating point. The logits are uncalibrated because the training batches oversample positives and high-confidence negatives. In a 320×180 synthetic video smoke check the original mixed model sometimes returned large or duplicate boxes even at zero. Select a threshold on disjoint labeled development footage for your application.

## Train and evaluate

Use the [real video manifest and annotation format](detector-validation.md#local-player-detector-evaluation) with one game ID shared by all excerpts of a game. `--real` accepts the verified videos or a private frame cache made with `tools.evaluation.transfer --extract-frames`. For the single-scene control use the [48-frame seed 1 gym handoff](detector-validation.md#paired-pilot-on-historical-games). Prepare the eight-scene [varied and arena datasets](transfer-scenes.md) separately. Exclude real test plays and replays from synthetic examples. Use fresh output directories.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
train_players() {
    local run=$1 scenes=$2
    shift 2
    python -m tools.evaluation.player_detector --weights "$weights" --out "out/new-study/$run" train \
      --real out/real/videos --sources out/real/sources.json --labels out/real/players.csv \
      --single out/gym --varied "$scenes" "$@"
}
train_players results out/varied
train_players staged out/varied --staged
train_players first out/varied --staged --first-only
train_players matched out/broadcast --staged
train_players unique out/varied --one-to-one
train_players unique_matched out/broadcast --one-to-one
```

The second input always occupies the `varied` slot, including the arena-only reruns. Each run produces a `run.json` and a directory per seed with the report, fitted weights, `detections.jsonl` and the pre-cap `uncapped.jsonl`. Each report maps game folds to checkpoint files and training frames. Use fold predictions to score historical games. The separate `all-*.npy` deployment fits use every eligible training recording for heads that include real data. Scoring them on the same games would leak training data.

## What changed during training

The extractor runs one frame at a time in evaluation mode. It decodes the person branch (class 1), retains COCO person probability above 0.0001 and applies IoU 0.50 non-maximum suppression before learning. Scores start at COCO person log-odds relative to every other class combined. The player head adds a learned linear correction. It cannot move boxes or recover proposals lost during suppression.

The 1,798 coefficients weight a 1,024-dimensional L2-normalized region embedding scaled by 3, three 256-dimensional stride-8 feature strips each L2-normalized and scaled by 2, and six scalar inputs. The strips cover upper body, lower body and nearby floor. Scalars encode normalized center coordinates, clipped log aspect ratio, log relative height, person logit divided by five and a constant. No feature normalization is learned from the test games.

The default target credits every proposal with IoU ≥ 0.50 to any player. The exploratory `--one-to-one` rule uses the same greedy matching as evaluation on each training image, in descending **frozen COCO** score order before the cap. A proposal gets the best qualifying unclaimed player, or becomes a negative. This can penalize a well-localized later proposal. Evaluation always reorders by the final model's scores. Switching labels also changes the sample pools.

Each fit starts from zero correction and takes 300 binary logistic SGD updates with learning rate 0.05, momentum 0.9 and L2 coefficient 0.001. Each batch samples 16 positives uniformly and 48 negatives proportional to 0.02 plus COCO person probability, with replacement. Mixing halves the real draws to eight positives and 24 negatives per step, filling the rest from synthetic data. The three seeds vary sampling. They do not create additional games.

## Historical results

All tables show percentages averaged over seeds 17, 23 and 41. The [historical AP50 protocol](detector-validation.md#reading-the-results) scores every held game once per seed, across 24 frames with 187 approximate visible-player boxes from one reviewer. Pooled AP50 ranks detections from all folds together, capped at 100 per image. Fold-specific score shifts can change that ranking. Game mean averages AP50 across the three separate game rankings. Precision and recall use logit ≥ 0.

| Original comparison | Pooled AP50 | Game mean | doncic | james | jokic | Precision | Recall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| COCO without updates | 66.84 | 67.05 | 72.84 | 56.37 | 71.94 | 15.20 | 86.63 |
| Synthetic, single | 59.01 | 60.31 | 63.54 | 48.60 | 68.80 | 70.37 | 46.17 |
| Synthetic, varied | 67.07 | 68.70 | 69.39 | 63.59 | 73.12 | 75.25 | 57.75 |
| Real | 74.47 | 76.08 | 75.54 | 75.05 | 77.64 | 41.06 | 83.42 |
| Mixed, single | 73.33 | 74.55 | 75.70 | 70.62 | 77.34 | 50.25 | 80.39 |
| Mixed, varied | 69.27 | 71.46 | 71.59 | 69.90 | 72.88 | 56.45 | 74.33 |

The original mixed-varied run lost to real-only at every seed. The historical HOG mixed score was 3.95%. COCO already scored 66.84% without player training. The switch to a pretrained detector accounts for most of the gap. The primary run took 18.9 seconds on the L4 host including 15.7 seconds for setup and extraction, excluding rendering and weight download.

### Exploratory comparisons

These follow-ups were designed after viewing the initial historical results. The arena rerun changed lighting, venue, plays, resolution, sampling quality and blur together. It kept the varied arm's 80-frame budget. Its mixed gain over real-only changed sign across games and seeds. With one-to-one training the arena synthetic head gained 14.37 points over COCO and trailed the same-rule real head by 2.86 points. Mixed arena was close to real-only.

| Training and target rule | Pooled AP50 | Game mean | doncic | james | jokic | Precision | Recall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Synthetic arena, default | 72.82 | 74.90 | 75.93 | 69.21 | 79.57 | 73.88 | 67.38 |
| Mixed arena, default | 75.04 | 76.62 | 77.72 | 72.97 | 79.16 | 53.40 | 79.50 |
| Synthetic single, one-to-one | 66.80 | 67.85 | 69.79 | 55.60 | 78.15 | 82.58 | 47.95 |
| Synthetic varied, one-to-one | 77.36 | 78.41 | 80.94 | 70.69 | 83.61 | 90.01 | 52.94 |
| Synthetic arena, one-to-one | 81.22 | 82.62 | 86.86 | 76.50 | 84.49 | 89.38 | 59.89 |
| Real, one-to-one | 84.08 | 85.61 | 89.70 | 83.73 | 83.39 | 78.78 | 79.86 |
| Mixed single, one-to-one | 82.11 | 82.84 | 87.76 | 77.61 | 83.16 | 77.65 | 77.72 |
| Mixed varied, one-to-one | 81.16 | 82.70 | 86.27 | 79.19 | 82.65 | 85.84 | 73.98 |
| Mixed arena, one-to-one | 83.95 | 85.15 | 88.87 | 81.69 | 84.89 | 80.82 | 77.36 |

Count a duplicate when a positive-score detection fails greedy matching but overlaps an already claimed player at IoU ≥ 0.50. Across the 24 frames, mean duplicates fell from 5.67 to 0 for varied synthetic, 19 to 5.67 for real-only and 18.33 to 1.67 for mixed varied. These operating-point counts reflect both ranking and threshold shifts.

The staged study uses 300 initial steps followed by 300 real-only steps, carrying weights and resetting momentum. All second stages share the same draws per fold and seed. The matched control trains on real data twice. The limited annotation study uses only the earliest annotation per training recording (two training images per fold), keeping all held frames. Entries below are pooled AP50 / game mean.

| Initial data | Full, 300 steps | Full, then real | Limited, 300 steps | Limited, then real |
| --- | ---: | ---: | ---: | ---: |
| Real | 74.47 / 76.08 | 75.41 / 76.95 | 78.52 / 78.59 | 78.64 / 78.81 |
| Synthetic single | 59.01 / 60.31 | 73.25 / 75.30 | 59.01 / 60.31 | 73.38 / 74.37 |
| Synthetic varied | 67.07 / 68.70 | 71.38 / 73.22 | 67.07 / 68.70 | 72.80 / 73.69 |
| Synthetic arena | 72.82 / 74.90 | 72.55 / 74.20 | — | — |
| Mixed single | 73.33 / 74.55 | — | 71.39 / 72.36 | — |
| Mixed varied | 69.27 / 71.46 | — | 69.49 / 70.10 | — |

None of the synthetic first stages beat the corresponding two-stage real control. The unexpectedly high first-frame real scores show sensitivity to which frames are labeled. Several explanations for the mixed results remain possible, including differences in crowd and official appearance, annotation boundaries, and the reduced number of real examples per update. Establishing a general synthetic benefit requires new held-out games and independently reviewed labels.

## Separate one-game check

A fourth game supplied eight frames with 61 players. Two annotation passes agreed on the player count. Five pairs of boxes were reviewed before accessing detection scores. All model weights were frozen before this check. No frame from this game entered detector fitting, calibration or selection. Unlike the historical folds, the real and mixed heads here used all 24 historical training frames. Mean AP50 across seeds was as follows.

| Training | Default targets | One-to-one targets |
| --- | ---: | ---: |
| COCO without updates | 69.95 | 69.95 |
| Real | 80.57 | 85.42 |
| Synthetic varied | 77.54 | 86.66 |
| Mixed varied | 78.50 | 86.83 |
| Synthetic arena | 81.10 | 86.15 |
| Mixed arena | 81.43 | 87.75 |

The original mixed-varied comparison lost 2.07 points to real-only. Exploratory one-to-one arena mixing gained 2.32 points using unrounded means. The fourth game had also served as a simulator visual reference. Eight related frames from one game cannot establish generalization or identify a winning training recipe.
