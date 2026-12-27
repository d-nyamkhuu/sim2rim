# Evaluating transfer to real basketball footage

**Transfer to unseen games remains unverified.** The [paired HOG pilot](#paired-pilot-on-historical-games) and the [neural player detector](player-detector.md) used broadcasts that informed simulator development. A detector finding players in renders tests one direction of the domain gap. To measure transfer, train with synthetic examples and score on independently annotated real games. Keep test games out of simulator tuning, play selection, augmentation design, threshold selection and model fitting.

## Local player detector evaluation

[The reference CPU evaluator](../tools/evaluation/transfer.py) fits three linear detectors from scratch using the same HOG features. It compares synthetic-only, real-only and mixed training. For each fold it holds out one entire game and uses all remaining games for real training. The program runs locally. It never fetches or uploads video.

1. Use footage you have permission to analyze. Name each excerpt `<recording>.mp4`. Supply a JSON object keyed by recording, following the [source manifest](../tools/evaluation/nba_sources.json). Each entry requires the SHA-256 of that exact file and its frame rate. Give all angles, replays and excerpts of one game the **same** `game_id`. Omitted IDs default to the recording name. Use at least two independent games, each with trainable players.
2. Follow the [CSV schema](../tools/evaluation/nba_players.csv). The `game` column identifies the **recording**. Use zero-based decoded frame numbers and visible player boxes in left, top, right, bottom order after resizing to 640×360. Separate boxes with pipes. Label partially visible players. Leave the box field empty on background-only frames. Exclude officials, spectators, graphics and benches. Record camera framing and play phase. Check overlays against adjacent frames and have a second reviewer adjudicate difficult boxes.
3. Provide complete rendered training clips with `scene.json`, `labels/master.jsonl` and referenced RGB files. A bulk or materialized subset root automatically selects `clips/train`. For Hub data decode every frame with `--frame-stride 1` and no cap. Exclude synthetic reenactments of held-out plays. Prefer one view per simulated possession when estimating usable gameplay hours. The ledger counts view-seconds.
4. Freeze the protocol using separate development games. Report HOG precision and recall at a fixed zero decision margin. Repeatedly selecting a model from test-fold scores contaminates the estimate.

```sh
python -m pip install -e '.[production]'
python -m unittest tests.test_transfer
OPENBLAS_NUM_THREADS=1 python tools/evaluation/transfer.py \
  --real out/real/videos --sources out/real/sources.json --labels out/real/players.csv \
  --synthetic out/bulk --out out/transfer --seed 17
```

Use a fresh output directory. The evaluator checks file hashes, duplicate recordings and exact repeated grayscale images at the evaluation resolution. Those checks cannot recognize all re-encodes, edited footage or mislabeled game IDs. Manually verify the grouping.

### Equal training budgets

Add `--budget-positives 256` to match the number of training windows and optimization steps across the three conditions. Pick an even count before evaluation. Each domain in a fold needs at least that many player windows and four times as many backgrounds. For mining, reserve 32 backgrounds per player window. The evaluator samples without replacement from each domain's augmented pool. The mixed detector takes half of each single-domain sample, keeping the same class balance. Budgeted fits start at zero and use 300 full-batch accelerated gradient updates on the same squared-hinge objective. The default run uses all available windows and L-BFGS to convergence for historical comparisons.

The report distinguishes the available window counts from `budget_per_fit`. This budget controls optimizer work. It does not equalize rendering cost, feature extraction time, unique player identities or the number of independent games. Compare paired AP50 differences by held-out game and report their range for a small pilot.

### Repeating the HOG comparisons

The commands below use the bundled historical CSV and manifest. For other games, pass your own `--labels` and `--sources` in both commands. For each training set, substitute its directory for `out/bulk` and use a fresh output root. The optional extraction verifies the input videos and writes only annotated color and grayscale PNGs, frame hashes and optical-flow estimates. Keep that folder private. Use a trusted cache and preserve its `frames.json` digest separately. The evaluator checks cached files against this manifest. To skip caching, use the original video directory as `--real` in the loop.

```sh
python tools/evaluation/transfer.py --real out/real/videos --extract-frames out/real/frames
for mode in crop pyramid mined; do
  OPENBLAS_NUM_THREADS=1 python tools/evaluation/transfer.py \
    --real out/real/frames --synthetic out/bulk --training "$mode" \
    --seed 17 --budget-positives 256 --log-scans --out "out/hog/$mode"
done
```

`pyramid` extracts features in place on the detector's full-frame grid. Per player it selects up to eight real or one synthetic window at IoU ≥ 0.50. Each background window has IoU below 0.20 with every annotated player. `mined` starts with the same windows. After 150 updates it scores 8,192 training negatives, keeps the hardest 512 active negatives and fills the other 512 slots with the highest-scoring unused negatives. It continues from those weights for 150 more updates with momentum reset. Mixed training divides the candidate pool and replacement count equally between domains, ranking negatives separately within each. Mining adds candidate scoring work and exposes more distinct negatives while keeping optimizer work fixed. `--log-scans` records counts and the surviving detections before the 100-box cap in `scan.jsonl`.

### Reading the results

Review `report.json` for the recording groups, training membership, held frame indices, input hashes and metrics. Each condition writes per-fold weights and a prediction per evaluated frame in `detections.jsonl`. `results.<condition>.group` aggregates all recordings of the same game. Inspect individual games as well as pooled AP50 because margins may differ by fold. The evaluator also reports precision and recall, false positives, missed players, camera and motion breakdowns, and recall by visible height at 720p and apparent speed. The latter uses optical flow and includes camera movement. Missing GPU timing logs produce an unknown cost.

In the default crop mode each trainable real player box gets eight jittered crops, each trainable synthetic box one. The evaluator samples background windows and horizontal flips. Mixed training assigns equal loss weight to the two domains. A 32×64 window scans the full image at eight scales. The evaluator discards margins ≤ −1, takes the highest 1,500 candidates and applies nonmaximum suppression at IoU 0.35. It retains up to 100 predictions per frame. A ranked prediction must overlap an unmatched player at IoU ≥ 0.50. AP50 integrates interpolated precision across ranked detections. Precision and recall use margin ≥ 0.

This baseline measures player boxes only. For the [other training examples](../examples/README.md), reserve real annotations appropriate to each task. Examples include visible-joint OKS, court reprojection error, ball recall at a fixed false-positive rate, and event AP at a stated timing tolerance. Estimate uncertainty across independent games. Do not treat nearby frames as independent observations.

## Choosing rendering and sampling settings

Start from the deployment distribution. For broadcast footage try `broadcast_main` at 720p or higher and match the native frame rate. Include wider views at 1080p when small players and balls matter. Check height bins below 80, 80–149, 150–249 and ≥250 pixels at a common 720p scale. Audit motion blur, zoom, compression and contrast in each bin. Sample missed shots, partial occlusions, bench distractors, referees and tight crops. Preserve held-out courts and venues. Measure ball visibility during dribbles and fast flight separately. Inspect near/far and left/right ordering for court landmarks and differences in knee and ankle conventions for pose.

Keep the default sports shutter and post-processing as a starting point. Select changes on development games only. Match ball appearance, uniforms, venue mix, camera motion and distortion to the intended setting. Report results separately for mismatched conditions such as outdoor courts or handheld phones.

## Paired pilot on historical games

**The three historical broadcasts were held out for detector fitting only.** These games informed simulator development. The [annotations](../tools/evaluation/nba_players.csv) contain 187 approximate visible-player boxes on 24 frames from one reviewer. Each fold held out all eight frames of one recording (`doncic`, `james` or `jokic`), one game per recording. Real training used the other two games. Each training condition scored every frame once using the detector that held out its game.

For each engine we rendered one new NBA gym handoff with seed 1, `dho`, man defense, `broadcast_main`, pace 1.0 and the fixed clock. The two-second clips each provided 48 usable frames at 24 FPS. Both used Cycles preview at 320×180, one sample, no motion blur or lens distortion, an ID pass and 13 cached MPFB bodies. The versions select different bodies and trajectories. This comparison covers one training clip per engine.

The [evaluator](../tools/evaluation/transfer.py) at `72956fd` ran with `--budget-positives 256 --seed 17`. Random background windows had IoU below 0.20 with every labeled player in their source frame. Each fit used 256 player and 1,024 background windows for 300 full-batch updates. Mixed fits used 128 players and 512 backgrounds from each domain. The real-only weights were byte-identical across corresponding folds. The complete three-condition evaluations took 32.7 s for the reference input and 35.1 s for Rim on the CPU of an L4 host, excluding rendering.

| Training data | Pooled AP50 | Precision | Recall | False positives |
| --- | ---: | ---: | ---: | ---: |
| Real only | 3.03% | 3.25% | 41.71% | 2,322 |
| Synthetic, `33bf4ce` | 2.68% | 2.33% | 29.95% | 2,344 |
| Synthetic, `796fa81` | 3.01% | 2.80% | 35.29% | 2,295 |
| Mixed, `33bf4ce` | 3.72% | 3.08% | 39.57% | 2,326 |
| Mixed, `796fa81` | 3.95% | 3.53% | 44.92% | 2,297 |

All metrics include a limit of 100 detections per frame. At margin ≥ 0 the real-only and both reference conditions reached that limit in all 24 frames. Rim reached it in 22 frames for synthetic training and 23 for mixed training. The false-positive counts are therefore capped.

The direction changed by game. Rim minus reference AP50 ranged from −2.19 to +4.43 percentage points for synthetic training and −1.16 to +1.49 points for mixed training. Rim mixed minus real-only ranged from −0.82 to +3.29 points. These are observed ranges across three games. Correlated frames, very low precision and prior exposure to the broadcasts preclude a conclusion about generalization. In a separate reference run with two missing MPFB variants, 11 actors used MPFB and two used NumPy bodies. That run scored 1.72% synthetic and 3.59% mixed AP50.

### Why so many false positives?

Replaying the two gym comparisons reproduced the original prediction files byte for byte. In the Rim mixed run, 186 of 187 players had a candidate window at IoU ≥ 0.50. That count fell to 147 after score filtering and the top 1,500 cutoff, 105 after suppression and 87 after the 100-box cap. Greedy one-to-one matching recovered 84 players.

Only 14 of the 120 highest-ranked boxes (five per frame) matched a player. Review showed partial bodies, officials, spectators and court graphics among the errors. The two smallest window heights, 40 and 50 pixels, accounted for 2,001 false positives and seven matches. These scales also have the most scan positions. Real-only training produced similar mistakes.

### Effect of training windows and backgrounds

The following pooled AP50 results use the same games and optimizer budget. Pyramid training also changes positive selection and flips entire frames, so the crop comparison cannot isolate the effect of borders. Real-only scores were 3.03% for crop, 2.60% for pyramid and 4.09% for mined. Each gym run used its original 48 frames. The varied set sampled ten frames from each of eight Rim clips at 640×360 across gym, arena, outdoor and practice venues. The exploratory arena set used ten frames each from eight 960×540 clips. Venue, camera, resolution, blur and simulated plays changed together. See the [synthetic scene recipes](transfer-scenes.md).

| Synthetic input | Training | Synthetic-only AP50 | Mixed AP50 |
| --- | --- | ---: | ---: |
| Rim gym | crop | 3.01% | 3.95% |
| Rim gym | pyramid | 3.26% | 4.43% |
| Rim gym | mined | 4.25% | 4.16% |
| Reference gym | crop | 2.68% | 3.72% |
| Reference gym | pyramid | 2.25% | 3.53% |
| Reference gym | mined | 2.63% | 3.15% |
| Varied | crop | 3.56% | 2.07% |
| Varied | pyramid | 3.95% | 3.47% |
| Varied | mined | 4.06% | 6.16% |
| Arena | crop | 3.14% | 2.29% |
| Arena | pyramid | 6.49% | 3.76% |
| Arena | mined | 4.38% | 4.67% |

On the varied set the mined mixed detector scored 5.66%, 5.43% and 11.96% AP50 by game (`doncic`, `james`, `jokic`). It still produced 2,209 false positives at zero margin, reaching the cap on 20 frames. Mining reduced mixed AP50 on the reference gym clip. On arena images, synthetic-only pyramid training scored 4.86%, 6.75% and 10.61% AP50 by game, with 2,314 false positives overall. Mining reduced synthetic-only pooled AP50 there from 6.49% to 4.38%. These experiments reused the same three previously studied games. No training method consistently won across inputs.

### Synthetic training checks

All nine [training modes](../examples/README.md) completed one epoch from scratch on the L4. Training used the Rim handoff above. Validation used a different 48-frame FIBA arena finger roll, seed 13. The modes exercised the loaders, optimization, checkpoints and scoring on two short clips.

| Mode | Training and validation samples | Validation result |
| --- | --- | --- |
| YOLO11n detection, human pose and court landmarks | 48 and 48 images per mode, zero rejected | All three had zero mAP50 |
| Mask R-CNN | 4 and 4 frames | The example reports training loss. A separate CPU check of the checkpoint found no detections at confidence 0.50, missing all 52 validation masks. |
| DeepLabV3 court lines | 8 and 2 frames | IoU 0.0513 |
| TrackNetLite | 46 and 46 triplets | Mean error 196.0 px at 512×288, zero within 10 px |
| AVA crops | 26 and 25 crops | Micro F1 0.3871 |
| Event windows | 3 and 3 windows | Binary cross-entropy 0.6035 |
| Pose lifting | 559 and 575 poses | Root-relative MPJPE 398.8 mm |

## Historical evidence from Sim2Rim 33bf4ce

The previous simulator's pretrained pose, court and ball checks covered three broadcast excerpts and assorted legacy renders. The old study found sensitivity to blur, player height, court paint, ball design and framing. Its three-game HOG pilot used 24 sparsely annotated frames, 187 single-reviewer player boxes and five archived simulator clips. Those games had informed earlier simulator development. Only detector fitting held out games.

| Historical training source | AP50 | Precision | Recall | False positives |
| --- | ---: | ---: | ---: | ---: |
| Synthetic | 5.71% | 3.63% | 45.99% | 2282 |
| Real | 4.00% | 3.73% | 47.59% | 2294 |
| Mixed | 5.34% | 4.16% | 52.41% | 2260 |

Precision was very low and rankings varied by game. This pilot cannot establish a general transfer improvement. The historical CSV and hashes are included for reproducibility. The original authorized video excerpts and archived training renders are separate, and the annotations will not align with a different edit. The default paths assume that exact legacy archive. Use explicit input paths for new experiments.
