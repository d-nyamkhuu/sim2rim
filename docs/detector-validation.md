# Evaluating transfer to real basketball footage

**No real-footage result is established for the current Rim engine.** A detector finding players in renders tests one direction of the domain gap. To measure transfer, train with synthetic examples and score on independently annotated real games. Keep test games out of simulator tuning, play selection, augmentation design, threshold selection and model fitting.

## Local player detector evaluation

[The reference CPU evaluator](../tools/evaluation/transfer.py) fits three linear detectors from scratch using the same HOG features. It compares synthetic-only, real-only and mixed training. For each fold it holds out one entire game and uses all remaining games for real training. The program runs locally. It never fetches or uploads video.

1. Use footage you have permission to analyze. Name each excerpt `<recording>.mp4`. Supply a JSON object keyed by recording, following the [source manifest](../tools/evaluation/nba_sources.json). Each entry requires the SHA-256 of that exact file and its frame rate. Give all angles, replays and excerpts of one game the **same** `game_id`. Omitted IDs default to the recording name. Use at least two independent games, each with trainable players.
2. Follow the [CSV schema](../tools/evaluation/nba_players.csv). The `game` column identifies the **recording**. Use zero-based decoded frame numbers and visible player boxes in left, top, right, bottom order after resizing to 640×360. Separate boxes with pipes. Label partially visible players. Leave the box field empty on background-only frames. Exclude officials, spectators, graphics and benches. Record camera framing and play phase. Check overlays against adjacent frames and have a second reviewer adjudicate difficult boxes.
3. Provide complete rendered training clips with `scene.json`, `labels/master.jsonl` and referenced RGB files. A bulk or materialized subset root automatically selects `clips/train`. For Hub data decode every frame with `--frame-stride 1` and no cap. Exclude synthetic reenactments of held-out plays. Prefer one view per simulated possession when estimating usable gameplay hours. The ledger counts view-seconds.
4. Freeze the protocol using separate development games. The evaluation uses a fixed zero decision margin. Repeatedly selecting a model from test-fold scores contaminates the estimate.

```sh
python -m pip install -e '.[production]'
python -m unittest tests.test_transfer
OPENBLAS_NUM_THREADS=1 python tools/evaluation/transfer.py \
  --real out/real/videos --sources out/real/sources.json --labels out/real/players.csv \
  --synthetic out/bulk --out out/transfer --seed 17
```

Use a fresh output directory. The evaluator checks file hashes, duplicate recordings and exact repeated grayscale images at the evaluation resolution. Those checks cannot recognize all re-encodes, edited footage or mislabeled game IDs. Manually verify the grouping.

### Equal training budgets

Add `--budget-positives 256` to match the number of training windows and optimization steps across the three conditions. Pick an even count before evaluation. Each fold needs at least that many player windows and four times as many background windows from each training domain. The evaluator samples without replacement from each domain's augmented pool. The mixed detector takes half of each single-domain sample, keeping the same class balance. All fits start at zero and use 300 full-batch accelerated gradient updates on the same squared-hinge objective. The default run uses all available windows and L-BFGS to convergence for historical comparisons.

The report distinguishes the available window counts from `budget_per_fit`. This budget controls optimizer work. It does not equalize rendering cost, feature extraction time, unique player identities or the number of independent games. Compare paired AP50 differences by held-out game and report their range for a small pilot.

### Reading the results

Review `report.json` for the recording groups, training membership, held frame indices, input hashes and metrics. Each condition writes per-fold weights and a prediction per evaluated frame in `detections.jsonl`. `results.<condition>.group` aggregates all recordings of the same game. Inspect individual games as well as pooled AP50 because margins may differ by fold. The evaluator also reports precision and recall, false positives, missed players, camera and motion breakdowns, and recall by visible height at 720p and apparent speed. The latter uses optical flow and includes camera movement. Missing GPU timing logs produce an unknown cost.

Each real player box gets eight jittered crops, each synthetic box one. The evaluator samples background windows and horizontal flips. Mixed training assigns equal loss weight to the two domains. A 32×64 window scans the full image at eight scales. Suppression uses IoU 0.35, retaining up to 100 predictions. A ranked prediction must overlap an unmatched player at IoU ≥ 0.50. AP50 integrates interpolated precision across ranked detections. Precision and recall use margin ≥ 0.

This baseline measures player boxes only. For the [other training examples](../examples/README.md), reserve real annotations appropriate to each task. Examples include visible-joint OKS, court reprojection error, ball recall at a fixed false-positive rate, and event AP at a stated timing tolerance. Estimate uncertainty across independent games. Do not treat nearby frames as independent observations.

## Choosing rendering and sampling settings

Start from the deployment distribution. For broadcast footage try `broadcast_main` at 720p or higher and match the native frame rate. Include wider views at 1080p when small players and balls matter. Check height bins below 80, 80–149, 150–249 and ≥250 pixels at a common 720p scale. Audit motion blur, zoom, compression and contrast in each bin. Sample missed shots, partial occlusions, bench distractors, referees and tight crops. Preserve held-out courts and venues. Measure ball visibility during dribbles and fast flight separately. Inspect near/far and left/right ordering for court landmarks and differences in knee and ankle conventions for pose.

Keep the default sports shutter and post-processing as a starting point. Select changes on development games only. Match ball appearance, uniforms, venue mix, camera motion and distortion to the intended setting. Report results separately for mismatched conditions such as outdoor courts or handheld phones.

## Historical evidence from Sim2Rim 33bf4ce

The previous simulator's pretrained pose, court and ball checks covered three broadcast excerpts and assorted legacy renders. The old study found sensitivity to blur, player height, court paint, ball design and framing. Its three-game HOG pilot used 24 sparsely annotated frames, 187 single-reviewer player boxes and five archived simulator clips. Those games had informed earlier simulator development. Only detector fitting held out games.

| Historical training source | AP50 | Precision | Recall | False positives |
| --- | ---: | ---: | ---: | ---: |
| Synthetic | 5.71% | 3.63% | 45.99% | 2282 |
| Real | 4.00% | 3.73% | 47.59% | 2294 |
| Mixed | 5.34% | 4.16% | 52.41% | 2260 |

Precision was very low and rankings varied by game. This pilot cannot establish a general transfer improvement. The historical CSV and hashes are included for reproducibility. The original authorized video excerpts and archived training renders are separate, and the annotations will not align with a different edit. The default paths assume that exact legacy archive. Use explicit input paths for new experiments.
