# Sim2Rim compatibility

Use **`sim2rim`** for existing production recipes, calibrated views and training labels. The motion engine lives in `sim2rim.engine` and uses [native recording and label formats](native-labels.md).

Releases up to 0.3.1 shipped the engine as a separate `rim` package. Replace `import rim` with `import sim2rim.engine`, `python -m rim.game` with `python -m sim2rim.engine.game`, and `rim inspect` with `sim2rim inspect`. The distribution is now named `sim2rim`, so uninstall `rim` before installing it. Releases after 0.4.0 keep native rendering and labels in `sim2rim.native`. Replace `sim2rim.engine.render`, `world`, `export`, `camera`, `raster`, `skin`, `images` and `court` with the same names there. Saved recordings and labels keep their `rim.replay/1` and `rim.labels/1` format names and still load. The first run after upgrading repeats cached simulations.

The audit compared Sim2Rim `33bf4ce` with the rewrite at `796fa81`. Targeted reruns covered fixes through `5d21817`, including camera order (`b139642`), worker caching (`6500b45`) and jump-ball labels. **Verified** means the listed workflow passed on the stated inputs. **Partial** identifies missing test coverage. See [production setup](PRODUCTION.md) for the checkout, wheel and Blender worker.

## Migrating an existing job

| Area | What to expect |
| --- | --- |
| Commands and configuration | The rewrite retains 11 subcommands, their options and choices, and 17 [public Python exports](../sim2rim/__init__.py). `ClipConfig` and `BulkSpec` retain the original 38 and 22 fields in order. `ClipConfig` adds `split` at the end, which bulk jobs set for ActivityNet subsets. See `sim2rim list`. |
| Timing | Simulation runs at 120 Hz even with `fixed_clock=False`. The CLI still accepts `--fixed-clock`. Output FPS controls sampling. CLI and `ClipConfig` pace now default to 1.0. Pass `--pace 1.5` for the old setting. |
| Opening selection | `sim2rim.simulate()` opens in halfcourt. An explicit `start=None` or omitted CLI start requests seeded selection. Ordered or weighted outcomes restrict random openings to five core starts. Autonomous play or a required event can select the opening. |
| Python inspection | `result["game"]` is a [snapshot](../sim2rim/sim/game.py) at the last visible sample. Code that stepped the old simulator needs adaptation. Analyze `frames`, `people`, `events` and `replay_metadata` directly. |
| Player IDs and uniforms | Read `team` from metadata. The reference grouped IDs 0–4 and 5–9. New teams use even and odd player IDs. Saved clips retain their IDs. [Seeded jersey numbers](../sim2rim/engine/team.py) now span 0–99, previously 0–55. Update fixed-size classifiers accordingly. |
| Officials | Identify officials by `category="referee"` in master labels. Their `role` changed from `REF` to `lead`, `trail` or `center`. Earlier rewrite clips can contain a null jersey number. New labels use [the original −1 value](../tests/test_official_labels.py). |
| Passes | In `sim2rim`, use `action:jump_ball_toss`, `action:dead_ball_transfer` and `action:dead_ball_receipt` for [administrative exchanges](../tests/test_dead_ball_transfers.py). Inbounds to teammates still count as passes. |
| Saved work | Reopen [saved motion](FIXED_REPLAY.md) to preserve trajectories. Regenerating a seed can change movement, timing and cameras. Use a fresh output root. Sampling includes the last partial frame and excludes later events from visible selections. Use `Replay.sample(fps, legacy_timing=True)` for v1 rounding and selection. |
| Labels | Older archives can lack `hand_contact`, `game_clock`, `shot_clock` and `paused`. Defaults and bulk `all` include `play_by_play`. Master `game.camera_cut` includes shot changes. Use `gt.npz` fields `cut` and `cam_shot` to distinguish them from simulation cuts. See [label conventions](LABELS.md). |

For worker handoffs, copy files as the receiving user or match user IDs. Both versions can write `world.npz` with owner-only access. To keep the Blender scene, set `--save-blend` from preparation onward.

For a single clip, run `simulate` or `generate`, then `verify` on a view or rig root. Use `replay`, `slice`, `relabel` and `overlay` for saved work. Use `dataset` for a flat batch and `bulk` for split-aware jobs. `prebake-humans --no-mpfb` built 160 reduced-detail bodies and reused all 160 on repeat.

## Gameplay and replays

| Capability | Status | Evidence |
| --- | --- | --- |
| Starts and outcomes | Verified | At seed 1, 24 FPS and six seconds, all 38 [openings](RULES.md) ran and all 23 halfcourt outcomes matched visible events. Of 40 combined requests and plans, three [free-throw sequences](../tests/test_free_throw_queue.py) exceeded their original windows of eight or ten seconds. All three finishes appeared in 14-second clips. |
| Required events | Verified | All 71 names matched the selected tick and frame (seed 1, eight seconds, 24 FPS). Only a steal needed a retry. Three short requests [exhausted attempts](../tests/test_bridge.py) as expected, including a shot past the last sample. |
| Team play and officiating | Verified | All five original defense names (`zone` selects 2–3), switch and trap worked. Twelve autonomous clips produced 39 passes and 14 shots. [Strategy](../tests/test_strategy.py) and [officiating](../tests/test_officiating.py) tests cover assignments, clocks, screens, charges and goaltending. |
| Replays and pose stages | Verified | After `eee63ee`, [legacy sampling](../tests/test_replay_sampling.py) reproduced v1 frames and events at 24, 29.97, 48 and 120 FPS. [Matching and contact refinement](MOTION_CATALOG.md) changed a layup’s pose while preserving ball motion, possession, contact flags, score and event ticks. Cached poses matched the original run. |

Repeating all 132 requests at `5d21817` preserved every event selection. All 259 observed passes were between teammates.

Across 2,048 seeds, maximum differences in sampling shares were 1.27 percentage points for openings, 1.46 for defenses, 0.93 for weighted outcomes and zero for courts. Realized play frequencies also depend on feasibility, duration and retries.

## Scenes, cameras and labels

| Capability | Status | Evidence |
| --- | --- | --- |
| Venue and league selection | Verified | Both engines prepared all 16 pairings of arena, gym, practice and outdoor venues with NBA, WNBA, NCAA and FIBA courts. Fixtures included rectangular and fan backboards. |
| Synchronized views | Verified | In both engines a 12-second WNBA inbound (outdoor, seed 13, 6 FPS, preview) shared poses and ball tracks across 13 presets and the [director](../tests/test_camera.py). Reversing the rig or using the director alone preserved per-view master records. After [the camera fix](../tests/test_production.py), two default-quality Cycles views retained per-camera shutter and JPEG settings in either order. Ball blur labels matched after relabeling. |
| Calibration | Verified | Both engines passed pairwise triangulation across `broadcast_main`, `tactical_wide` and `baseline_low` for 108 camera-pair frames per lens mode. Errors stayed below 1 mm for pinhole and 2 mm after radial undistortion. The rewrite reprojected 313,118 in-frame synthetic points per rig order with subpixel error. |
| Rendered labels | Verified | Four 320×180 Cycles clips with MPFB bodies covered an NBA gym handoff, FIBA arena finger roll, outdoor WNBA spin and NCAA practice charge. At `5d21817`, rebuilding all nine formats from saved passes and from master labels [matched all 3,411 COCO masks](../sim2rim/export/verify.py) across 192 frames each way. Each of 52,487 visible landmarks had a matching instance pixel in a 5×5 neighborhood. |
| Rendering modes | Partial | Cycles passed CPU preview and all four presets on L4 OptiX. Tests included MPFB and reduced-detail bodies, labels with and without ID passes, and video only. Software EEVEE on Mesa llvmpipe passed preview with 30 exact masks and draft video only. [Explicit GPU requests](../tests/check_blender_passes.py) correctly rejected software EEVEE. |
| Clip editing | Verified | A reference world archive preserved all 27 ground-truth arrays. Both world and GT-only clips passed [slicing](../tests/test_clip_slice.py) and export. Slicing frames 2–24 at 6 FPS yielded 23 samples and 460 ticks, moving a cut from tick 154 to 114. Relabeling a rendered three-frame crop and redrawing its overlay passed verification with 101 exact masks. |

EEVEE default and high loaded their native settings. Both reduced tests (160×90, one sample) reached the 309-second cutoff without a final RGB frame. Hardware EEVEE was unavailable.

A separate probe used a copy of `5d21817` modified to limit Cycles device discovery to CUDA. The L4 rendered three preview frames with 45 exact masks. The unmodified renderer selected OptiX. HIP, oneAPI and Metal remain untested.

## Datasets, deployment and review

| Capability | Status | Evidence |
| --- | --- | --- |
| Dataset jobs | Verified | Both engines produced three clips, six views and 36 samples, then skipped all jobs on repeat. The rewrite resumed a four-clip batch after interruption. Two [worker slices](../tests/test_bulk.py) yielded disjoint splits with grouped views, Parquet indexes and annotation archives. A [flat dataset](../tests/test_dataset_jobs.py) preserved four rendered views on resume. |
| Worker deployment | Verified | Separate [preparation, CPU build, GPU render and finish](../tests/test_worker_phases.py) processes produced 45 exact masks on the L4. At `5d21817`, an offline non-root [Docker](PRODUCTION.md#docker) worker rendered a CPU frame and separately finished a frame from the L4 host with 13 exact masks. |
| Training and evaluation | Verified | One epoch exercised all nine [training examples](../examples/README.md). All three YOLO modes scored zero mAP50. An [equal-budget player detector](detector-validation.md#paired-pilot-on-historical-games) scored 3.95% AP50 with mixed Rim and real training. The three historical games were held out only for detector fitting. Transfer to unseen games remains unverified. |
| Review tools | Verified | [Visual QA](VISUAL_QA.md) found 37 gallery scenarios and produced sheets, portraits and overhead video. [Motion tools](../tools/realism/README.md) through `5cc4015` covered seven finishes, 16 grouped tracks, bone exports, synthetic FBX and 38 posed-body rules. [Footage review](FOOTAGE.md) checked 14 synthetic frames. Use [saved baselines](../tools/realism/README.md#prepare-and-render-a-shot-comparison) for comparisons. The retired `QA_NOPASS` switch is rejected. |

Changing cameras, distortion and sample count reused the same joint tracks. Switching from NBA to FIBA regenerated the simulation. Adding formats reused RGB and video. [Cache tests](../tests/test_job_cache.py) cover changed worker assets, external environment maps and missing requested `scene.blend` files.

## Comparison limits

Each engine rendered the same two-second NBA practice recipe on the same L4, one at a time (seed 1, halfcourt, `broadcast_main`, 12 FPS, Cycles OptiX preview, 640×360, 8 samples, RGB and ID). Each engine used 13 cached MPFB bodies. Body selection and attack direction differed.

| Engine | Generation through export | Sampled peak GPU memory | Exact masks in separate verification |
| --- | ---: | ---: | ---: |
| Sim2Rim `33bf4ce` | 66.81 s | 1,948 MiB | 341/341 |
| Rewrite `25c94e1` | 59.91 s | 1,946 MiB | 327/327 |

One pair cannot establish production cost or rejection rates.

A recovery drill isolated a damaged archive and resumed the reference from its own checkpoints. All 31 compared files were unchanged. The audit excluded multi-GPU deployment, live rollout and rollback, blinded preference testing, historical source-library conversions and private motion-template controls. No datasets or container images were published.

## Repeat the request checks

In a source checkout with production dependencies, check referee labels, pass selection and per-camera consistency.

```sh
python -m unittest tests.test_official_labels tests.test_dead_ball_transfers \
  tests.test_production.ProductionTest.test_camera_order_preserves_standalone_settings_and_blur
```

To repeat the opening, outcome and visible event checks, run this sweep.

```python
from sim2rim import simulate
from sim2rim.bridge import START_MODES, OUTCOMES
from sim2rim.sim.events import EVENT_LABELS, event_selector, matching_event

options = dict(seed=1, duration=6, fps=24)
for start in START_MODES:
    assert len(simulate(start=start, **options)["frames"]) == 144, start
for outcome in OUTCOMES:
    play = simulate(start="halfcourt", outcomes=[outcome], **options)
    seen = (event for event in play["events"] if event["observed"])
    assert matching_event(seen, event_selector(outcome)), outcome
for name in EVENT_LABELS:
    play = simulate(seed=1, duration=8, fps=24, required_event=name, max_event_attempts=2)
    seen = (event for event in play["events"] if event["observed"])
    event = matching_event(seen, event_selector(name))
    assert event and all(event[k] == play["selection"][k] for k in ("frame", "tick")), name
```

Start with an empty output directory and run this command twice. The second run should skip all three jobs. Without PyArrow, the local Hugging Face export uses JSONL tables.

```sh
python -m sim2rim bulk --out out/parity --no-render --no-mpfb --duration .25 --fps 24 \
  --workers 2 --splits train=5:2,val=101:1 --shard-size 2 --hf-export \
  --cameras broadcast_main,baseline_low --tasks all --env-mix arena=.5,outdoor=.5
```
