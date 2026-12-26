# Sim2Rim compatibility

Use **`sim2rim`** to work with existing production recipes, calibrated views and training labels. The Python distribution is now named `rim` and installs both commands. [Production setup](PRODUCTION.md) covers the locked source checkout, wheel and Blender worker. The separate `rim` command uses [native recording and label formats](native-labels.md).

This guide compares the production interface with Sim2Rim `33bf4ce`. **Verified** describes the specific checks in each row. **Partial** identifies a migration limit or an untested part of a workflow. These checks measure behavior and label consistency. Real-footage accuracy for the new engine remains unmeasured.

## Migrating an existing job

| Area | What to expect |
| --- | --- |
| Commands and configuration | All 11 subcommands and their option names remain available. All 17 [public Python exports](../sim2rim/__init__.py) resolve. `ClipConfig` and `BulkSpec` retain their field names and order. Use `sim2rim list` for starts, events, cameras, formats and task presets. |
| Timing | Simulation always runs at 120 Hz. `--fixed-clock` is accepted for existing scripts. Even `fixed_clock=False` uses the same integration clock. Output FPS controls sampling. CLI and `ClipConfig` pace now default to 1.0. Pass `--pace 1.5` to request the previous pace setting. |
| Opening selection | Direct `sim2rim.simulate()` opens in halfcourt. Passing `start=None` explicitly requests seeded selection, as does omitting the CLI start. Ordered or weighted random openings draw from the five core starts unless autonomous play or a required event selects the opening. Use explicit starts to pin dataset composition. |
| Python inspection | `result["game"]` is an [inspection snapshot](../sim2rim/sim/game.py) at the last visible sample. It supports roster and court queries. Use `frames`, `people`, `events` and `replay_metadata` for analysis. Code that constructed or stepped the old internal simulator needs adaptation. |
| Saved work | Reopen a saved replay to preserve motion. The same seed can yield different movement, timing and camera choices under this engine. Use a fresh output root for regeneration. Completion fingerprints distinguish Rim jobs from older jobs. |
| Labels | The default format set and bulk `all` include `play_by_play`. The master `game.camera_cut` flag includes camera shot changes. Use `gt.npz` fields `cut` and `cam_shot` to distinguish simulation cuts from camera changes. The ID pass also checks visible joints against the final instance image. [Label conventions](LABELS.md) explain occlusion, clock and coordinate fields. |

For a single production clip, use `simulate` for geometry or `generate` for rendered labels. The `prebake-humans` command prepares reusable bodies. Use `replay` to inspect motion, `slice` to extract a window, `relabel` to regenerate labels and `overlay` to redraw the video. Run `verify` on a single view or a rig root. Use `dataset` for a flat batch or `bulk` for split-aware jobs.

## Gameplay and replays

| Capability | Status | Evidence |
| --- | --- | --- |
| Starts and outcomes | Verified | At seed 1, 24 FPS and six seconds, each of the 38 [openings](RULES.md) ran and every one of the 23 individual halfcourt outcomes matched a recorded event. This covers individual requests. Clip duration, physical feasibility and the opening constrain combinations. See [sets](../tests/test_staging.py), [finishes](../tests/test_signature.py) and [free throws](../tests/test_free_throw_queue.py). |
| Required events | Verified | An eight-second, 24 FPS sweep at seed 1 matched all 71 listed event names within two attempts each. Separate checks covered a transition dunk, a pick-and-roll lob, a halfcourt steal on retry, skip and bounce passes, and both rebound types. The [bridge tests](../tests/test_bridge.py) also check rejection of events beyond the last visible sample. |
| Team play and officiating | Verified | [Strategy](../tests/test_strategy.py), [roster and timing](../tests/test_game_options.py) and [rulings](../tests/test_officiating.py) cover defensive assignments, handedness, attack direction, clock calls, goaltending contact, moving screens, charges and recovery. The `zone` alias selects 2–3. Switch and trap are additional choices. Undirected halfcourt play already uses live decisions. The [rule guide](RULES.md) details the limits of scripted whistles and game phases. |
| Replays and pose stages | Verified | A procedural v1 archive from the reference reopened in the current viewer and resampled from 150 ticks to 30 frames at 24 FPS. A new six-second horns-split layup also recorded with [synthetic matching and contact refinement](MOTION_CATALOG.md), cached its stages and reopened alongside its saved baseline. See [replay sampling](../tests/test_replay_sampling.py) and [viewer checks](../tests/test_replay_viewer.py). |

## Scenes, cameras and labels

| Capability | Status | Evidence |
| --- | --- | --- |
| Venue and league selection | Verified | CPU preparation exercised all 16 pairings of arena, gym, practice and outdoor venues with NBA, WNBA, NCAA and FIBA courts, including rectangular and fan backboards. [Production checks](../tests/test_production.py) cover generated textures, team identifiers, poses, clocks and exports. |
| Synchronized views | Verified | An outdoor WNBA inbound at 6 FPS for 12 seconds passed label verification across all 13 camera presets plus the director. All views shared identical joint, ball and contact arrays. A separate 24 FPS director clip changed angles at frame 31 on a recorded cut. See [camera code](../sim2rim/camera.py) and [world timeline](../sim2rim/world.py). |
| Calibration | Verified | The reference pairwise triangulation check passed for `broadcast_main`, `tactical_wide` and `baseline_low`. With simulated projections, reconstructed visible joints and ball centers stayed within 1 mm of the 3D samples for pinhole views and 2 mm after radial undistortion. These bounds apply to synthetic coordinates. They do not estimate error from an image detector. |
| Rendered labels | Verified | Four short Cycles clips covered an outdoor WNBA spin, FIBA arena finish, NBA gym handoff and NCAA practice whistle. The [verifier](../sim2rim/export/verify.py) checked 188 frames and matched all 2,591 tested COCO masks to instance pixels. The handoff included the passing interaction during the approach and at transfer. See [visibility checks](../tests/test_surface_occlusion.py) and [export tests](../tests/test_verify_jobs.py). |
| Rendering modes | Partial | Production retains Cycles, EEVEE, preview through high presets, MPFB and reduced-detail bodies, video-only and optional ID passes. The rendered checks above used existing Cycles outputs from several development revisions. They do not cover every device, engine or quality setting. [Blender smoke checks](../tests/smoke_render.py) exercise scene loading and rendered passes. |
| Clip editing | Verified | Slicing frames 2–24 inclusive at 6 FPS produced 23 samples and 460 native ticks. [Window tests](../tests/test_clip_slice.py) check rebased event ticks, selections, gathers, RGB and ID names, scorebug fields and overlay failures. The [replay guide](FIXED_REPLAY.md) explains which files to keep for relabeling. |

## Datasets, deployment and review

| Capability | Status | Evidence |
| --- | --- | --- |
| Dataset jobs | Verified | Two local CPU workers produced three clips, six synchronized views and separate train and validation annotation shards. Repeating the recipe skipped all three jobs. [Dataset tests](../tests/test_dataset_jobs.py), [bulk tests](../tests/test_bulk.py) and [cache tests](../tests/test_job_cache.py) cover flat merge order, split ranges, resume, retries and incomplete outputs. |
| Worker deployment | Partial | [Phase tests](../tests/test_worker_phases.py) exercise portable preparation, CPU build, render, finish and shard assembly with simulated worker passes. [Production setup](PRODUCTION.md) covers Docker and GPU selection. This audit did not rebuild the container, exercise every GPU backend or publish data. |
| Training and evaluation | Partial | [Training examples](../examples/README.md) cover YOLO detection, pose and court landmarks, instance and line segmentation, ball tracking, actions, events and 3D lifting. [Subset](../tests/test_training_subset.py) and [loader tests](../tests/test_training_examples.py) check label consumption. [Transfer tests](../tests/test_transfer.py) check recording groups and game holdouts. Use [held-out games](detector-validation.md) to measure generalization. |
| Review tools | Partial | [Visual QA](VISUAL_QA.md) covers scenario search, contact sheets, overhead video, asset inspection and portraits. [Motion review](../tools/realism/README.md) covers scorecards, range checks, posed bodies and bone exports. [Local footage review](FOOTAGE.md) accepts source timings, tracks and homographies. Historical studies, their source recordings and private motion-library experiments are outside the supported workflow. |

## Repeat the request checks

Run this in a source checkout with the production dependencies. The event sweep uses the production selector and checks that the selected event reached a visible sample.

```python
from sim2rim import simulate
from sim2rim.bridge import START_MODES, OUTCOMES
from sim2rim.sim.events import EVENT_LABELS, event_selector, matching_event

options = dict(seed=1, duration=6, fps=24)
for start in START_MODES:
    assert len(simulate(start=start, **options)["frames"]) == 144, start
for outcome in OUTCOMES:
    play = simulate(start="halfcourt", outcomes=[outcome], **options)
    assert matching_event(play["events"], event_selector(outcome)), outcome
for name in EVENT_LABELS:
    play = simulate(seed=1, duration=8, fps=24, required_event=name, max_event_attempts=2)
    seen = (event for event in play["events"] if event["observed"])
    event = matching_event(seen, event_selector(name))
    assert event and event["frame"] == play["selection"]["frame"], name
```

Run the following command twice in a fresh directory to check local worker execution and resume. Without PyArrow, the local Hugging Face export uses JSONL tables.

```sh
python -m sim2rim bulk --out out/parity --no-render --no-mpfb --duration .25 --fps 24 \
  --workers 2 --splits train=5:2,val=101:1 --shard-size 2 --hf-export \
  --cameras broadcast_main,baseline_low --tasks all --env-mix arena=.5,outdoor=.5
```
