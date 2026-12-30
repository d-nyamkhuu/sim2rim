# Sim2Rim

Sim2Rim simulates five-on-five basketball, records the play at 120 Hz and generates synchronized video and training labels. The **`sim2rim`** command runs the whole workflow. The motion engine in [`sim2rim/engine/`](sim2rim/engine) plays the game. The rest of the package renders and labels it.

A single recording drives every view. You can inspect a possession before rendering, sample it at different frame rates, or compare an action from several angles with consistent player IDs and ball positions.

## Analyze footage in Baseline

Open [Baseline on GitHub Pages](https://d-nyamkhuu.github.io/sim2rim/) in a WebGPU-capable
browser. Choose a local video, local image, or browser tab. The browser reads and
analyzes the source locally. The hosted viewer uses Sim2Rim-Omni models with built-in
ball tracking. See the [DINOv3 license](https://d-nyamkhuu.github.io/sim2rim/models/DINOv3-LICENSE.md)
for the model terms.

Start the local viewer with `python -m tools.court_kp.viewer.serve` and open
[localhost:8765](http://localhost:8765/) in a WebGPU-capable browser. Use `--models-dir`
to point to an existing WebGPU model directory if it differs from
`out/court_kp_edge/web_models`.

## Inspect a shot without Blender

From a source checkout, install the locked production dependencies with uv. Python 3.11 or newer is supported. The checkout selects 3.13. These shell examples use a POSIX environment.

```sh
uv sync --locked --no-dev
. .venv/bin/activate
sim2rim list
sim2rim replay --start stepback_three --seed 1 --duration 4 --require-event shot --out out/first/replay
```

Open **`out/first/replay/index.html`** in a browser. Drag to orbit, press Space to play and use the arrow keys to step through the 480 ticks. Select an event to jump to it. Keep `replay.npz` to reopen the same motion after upgrades. The [replay guide](docs/FIXED_REPLAY.md) covers comparisons, pose audits and loading older recordings.

### Choose the play

- `--start` selects one of 38 openings, including live halfcourt play, pick and roll (`pnr`), tipoff, timeout, signature moves and officiating scenarios.
- `--outcomes` requests a sequence of finishes across possessions. `--weights` adjusts the distribution. Short clips can end before a planned finish.
- `--require-event` checks the recorded result before rendering. Use a named outcome such as `steal_pass` or an event such as `pass:bounce`. If no candidate qualifies within `--max-event-attempts`, the command fails. Check [compatible starts and outcomes](docs/RULES.md) before combining requests.
- `--autonomous` allows live decisions when no directed play takes priority. [Synthetic motion matching](docs/MOTION_CATALOG.md) and `--solve-contacts` optionally refine poses before sampling. `--cache-dir` reuses recording stages across jobs. The simulation always runs at 120 Hz.

## Export two views on CPU

```sh
sim2rim simulate --seed 1 --start halfcourt --court nba --env outdoor \
  --cameras broadcast_main,baseline_low --duration 0.25 --fps 24 --out out/first/rig
sim2rim verify out/first/rig/views/broadcast_main
```

This writes six samples per camera. The rig directory contains `world.npz` and `multiview.json`. Under `views/<camera>/`, inspect `scene.json` for the sampled scene, `gt.npz` for numeric arrays and `labels/master.jsonl` for one record per frame. A single camera writes these files directly in the clip directory.

Choose an arena, gym, practice facility or outdoor court and an NBA, WNBA, NCAA or FIBA preset. The 14 camera options include broadcast angles, tactical wide, baseline views, handheld, tripod, skycam and a director. Try `broadcast_main,broadcast_opposite,corner_high` for triangulation. Use `--lens-distortion` to include radial distortion in the imagery and calibration.

| Data | Outputs |
| --- | --- |
| Motion and geometry | Player and referee tracks, 29-joint poses, contacts, ball trajectory, camera matrices, court landmarks and floor homographies |
| Detection and tracking | COCO boxes and 17-joint poses, YOLO detection, pose and 33-point court labels, MOT and TrackNet |
| Time and language | Game and shot clocks, events, action segments, AVA actions, play-by-play and tactical questions |
| Rendered images | RGB frames, video, overlays, mesh visibility, player crops, instance masks, COCO RLE and visible court lines |

CPU simulation uses geometric projections. The renderer supplies pixel evidence. Keep the ID pass for segmentation. See [label formats and coordinate conventions](docs/LABELS.md) before combining tasks. Frame 0 corresponds to `rgb_0001.jpg`, and MOT uses one-based frame numbers.

## Render a short clip

Follow [production setup](docs/PRODUCTION.md) for Blender 5.3, its Python dependencies, FFmpeg, MakeHuman data and the optional MPFB extension. The same guide covers Docker, wheel installation and GPU workers. For the reduced-detail example below, the data-only setup is sufficient. The ID pass requires a working graphics context.

```sh
sim2rim generate --out out/first/render --seed 1 --start halfcourt --court nba \
  --env gym --camera broadcast_main --fps 24 --duration 0.125 \
  --quality preview --samples 2 --no-mpfb
sim2rim verify out/first/render
```

This three-frame clip checks the pipeline. Inspect `video.mp4` and `overlay.mp4`. For motion review, increase the duration. For production bodies, install MPFB and omit `--no-mpfb`. Team graphics, kits, floors, lighting and ball appearance vary by seed.

| Production preset | Resolution | Samples |
| --- | ---: | ---: |
| `preview` | 640 × 360 | 8 |
| `draft` (CLI default) | 960 × 540 | 12 |
| `default` | 1280 × 720 | 20 |
| `high` | 1920 × 1080 | 48 |

Use `--video-only` for camera tests. Cycles is the default renderer. `--renderer eevee` uses EEVEE. Use `--save-blend` to keep the scene. Use `slice` to extract an inclusive frame range from a prepared view. Keep RGB frames for `overlay`, and retain scene assets and ID frames to rebuild pixel labels with `relabel`.

## Plan a dataset

Use `sim2rim dataset` for a small batch with merged labels. For train, validation and test partitions, use `bulk`. This dry run writes `bulk_spec.json` and `manifest.jsonl` for six clips and twelve views.

```sh
sim2rim bulk --out out/first/bulk --splits train=1:4,val=101:1,test=201:1 \
  --duration 4 --fps 24 --tasks all --env-mix arena=0.5,gym=0.25,outdoor=0.25 \
  --cameras broadcast_main,corner_high --hf-export --dry-run
```

Each split gives the first seed and clip count. Keep all views and slices of a possession together. Review the manifest before removing `--dry-run` to render. The Hugging Face export writes a local `hf/` directory with metadata, video and annotation shards. Add the `hf` extra for Parquet. Bulk jobs prune intermediate files by default. Pass `--keep-intermediates` for later relabeling. See [worker phases and resuming generation](docs/PRODUCTION.md#batches-and-workers).

## Python API

```python
import sim2rim as sim

play = sim.simulate(seed=1, start="stepback_three", duration=4, fps=24,
                    required_event="shot")
print(play["clock"], play["selection"])

config = sim.ClipConfig(seed=1, start="halfcourt", duration=0.25, fps=24,
                        render=False, mpfb=False)
clip = sim.Clip(sim.generate_clip(config, "out/first/python"))
print(clip.load_gt()["joints"].shape)
print(clip.verify(redraw=False).ok)
```

The first call returns sampled frames, people, events and timing metadata. The second writes a clip with six frames, 13 people and 29 joints per person. For a rig, iterate `clip.views` and load the shared recording with `clip.load_world()`. The [public API](sim2rim/__init__.py) also includes `generate_dataset`, `BulkSpec`, `plan_bulk`, `run_bulk` and shard exporters.

Moving from an earlier Sim2Rim release? The [compatibility guide](docs/PARITY.md) lists what changed in commands, seeds, player IDs and labels.

See the [production code map](docs/PRODUCTION.md#production-code-map) for how a recording becomes sampled frames, rig animation and labels.

### Native recordings

For direct access to the smaller NumPy simulation interface, use `sim2rim.engine.game` and `sim2rim inspect`. These commands use the native replay schema. The [native label exporter](docs/native-labels.md) and [native Blender renderer](docs/render.md) have their own file layouts and presets. Use the production commands above for the training examples.

```sh
python -m sim2rim.engine.game --scenario live --seed 1 --duration 2 --out out/first/native.npz
sim2rim inspect out/first/native.npz > out/first/native.json
```

## Validation and limits

- [CPU tests](.github/workflows/ci.yml) cover simulation, sampling, replay, exports and training data. Run `python -m unittest tests.test_training_subset tests.test_training_examples tests.test_transfer` to check the training workflows offline. Tests for optional packages skip when those packages are absent.
- [Visual checks](docs/VISUAL_QA.md) cover the scenario gallery, motion diagnostics, render smoke tests and label overlays. Geometric checks can miss mesh intersections, foot sliding and implausible transitions. Officiating scenarios approximate selected interactions and omit parts of league rulebooks.
- [Training examples](examples/README.md) cover detection, pose, court registration, segmentation, tracking, actions, events and 3D lifting. Match the target cameras, player scale and motion blur before generating a large corpus.
- [Real-footage evaluation](docs/detector-validation.md) holds out entire games. The [paired pilot](docs/detector-validation.md#paired-pilot-on-historical-games) used three games that informed simulator development. Transfer to unseen games remains unverified.

The code is [MIT licensed](LICENSE). See [asset sources and licenses](docs/ASSETS.md) before sharing renders, assets or worker images.
