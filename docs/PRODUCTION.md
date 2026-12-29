# Production rendering

The `sim2rim` entry point uses the [engine](../sim2rim/engine)’s 120 Hz simulation, with a shared world timeline for all cameras.
Use it for textured MakeHuman bodies, animated rig bones, detailed venues, calibrated projections
and the [full training exports](LABELS.md). The lightweight [engine renderer](render.md) remains available separately.

## Setup

### Source checkout

Use Python 3.11 or newer. The checkout selects Python 3.13 by default with uv. For a
locked production install and a six-frame test without Blender, run the following.

```sh
uv sync --locked --no-dev
.venv/bin/sim2rim list
.venv/bin/python -m sim2rim simulate --out out/check --duration 0.25 --fps 24 --seed 1 --env outdoor
.venv/bin/sim2rim verify out/check
```

Use `uv sync --locked` to include the test and visualization tools or
`uv sync --locked --extra hf` to add Parquet and Hugging Face support. With an existing
virtual environment, `python -m pip install -e '.[production]'` installs the production
dependencies from their declared version ranges. A plain `python -m pip install -e .`
or `uv sync --locked --no-default-groups` installs only NumPy and Sim2Rim for native
simulation. Activate the environment before running the remaining examples.

### Render dependencies

Install Blender 5.3 and FFmpeg separately for local rendering. Set `SIM2RIM_BLENDER` to
the Blender executable if it is outside `PATH`. Set `BLENDER_PY` to Blender's own Python
executable, for example `/opt/blender/5.3/python/bin/python3.13` on Linux. Retain
Blender's bundled NumPy version when installing renderer dependencies.

```sh
numpy_version=$("$BLENDER_PY" -c 'import numpy; print(numpy.__version__)')
uv pip install --python "$BLENDER_PY" "numpy==$numpy_version" 'scipy>=1.11' 'trimesh>=4.0'
tools/mpfb/setup.sh
```

The [asset manifest](ASSETS.md) describes the downloads and licenses. Setup requires
Bash, curl, unzip and either sha256sum or shasum. Bodies bake on first use.
To build the full reusable body library ahead of time, run
`python -m sim2rim prebake-humans`. A worker that cannot bake substitutes the nearest
cached weight for a missing body and prints a warning, so complete the library first if
every machine must give a seed the same players. On a worker with
cached bodies, keep the matching skin, shoe, hair and facial target data under the
same asset root. For reduced detail, use `tools/mpfb/setup.sh --data-only` and render
with `--no-mpfb`.

### Install on another worker

Run `uv build` in the checkout, then copy the wheel under `dist/` to the worker.
In a fresh environment, run `python -m pip install './sim2rim-0.4.0-py3-none-any.whl[production]'`
from the directory containing it. This installs the `sim2rim` command, the viewer, fonts,
60 crowd meshes, nine environment maps and the asset setup script. The scripts in
`tools/` run from a checkout. To render, set
`SIM2RIM_ASSETS_DIR` to a writable copy of the complete shared assets tree before
starting the worker. Alternatively, initialize a new directory from the installed
wheel and download the body data directly on that machine.

```sh
export SIM2RIM_ASSETS_DIR="$HOME/sim2rim-assets"
pkg=$(python -c 'from pathlib import Path; import sim2rim; print(Path(sim2rim.__file__).parent)')
bash "$pkg/_setup/setup.sh"
```

The local Blender and FFmpeg requirements still apply. For an installation check,
`bash tests/check_wheel.sh` builds the source archive and wheel, installs the wheel in an
isolated environment and runs the command line outside the source tree.

### Docker

Each release publishes `ghcr.io/d-nyamkhuu/sim2rim-blender` under its version, such as
`0.4.0`, plus `0.4` and `latest`. To release, set `__version__` in `sim2rim/__init__.py`,
then push a matching `v0.4.0` tag. Pushes to `main` run the tests but publish no image.

You can also build the Linux x86-64 worker image locally from the checkout. It includes Blender
5.3.0, FFmpeg, MPFB 2.0.18, MakeHuman data, the shared assets and the Python package.
The build downloads and verifies the Blender and body archives. The installed worker
can run offline.

```sh
docker build -f docker/Dockerfile -t sim2rim-blender .
mkdir -p out
docker run --rm --network none -u "$(id -u):$(id -g)" -e HOME=/tmp \
  -v "$PWD/out:/work/out" sim2rim-blender \
  sim2rim simulate --out /work/out/container --seed 1 --duration 0.25 --fps 24
docker run --rm --network none -u "$(id -u):$(id -g)" -e HOME=/tmp \
  -v "$PWD/out:/work/out" sim2rim-blender sim2rim verify /work/out/container
```

Use `sim2rim generate` for rendered clips. Add `--gpus all -e SIM2RIM_DEVICE=gpu`
before the image name on an NVIDIA worker. Mount the same writable directory at
`/opt/sim2rim/assets/humans` across runs to retain the body cache. See
[asset licenses](ASSETS.md) before redistributing the image.

## Fast checks

The first command runs without Blender or downloaded assets. Its boxes and projections use simulation
geometry. RGB-dependent crops, rendered visibility, instance masks and court-line masks require rendering.

```sh
python -m sim2rim simulate --out out/multiview --seed 1 --start halfcourt --court nba \
  --env outdoor --cameras broadcast_main,baseline_low --duration 0.1 --fps 30 --lens-distortion
python -m sim2rim generate --out out/arena --seed 1 --start halfcourt --court nba \
  --env arena --camera broadcast_main --duration 0.1 --fps 30 --quality preview --samples 4
python -m sim2rim verify out/arena
```

Use `arena`, `gym`, `practice` or `outdoor` for the environment and `nba`, `wnba`, `ncaa` or
`fiba` for the court. Omitting them enables seeded sampling. The default renderer is Cycles.
Set `SIM2RIM_DEVICE=gpu` on a GPU worker. Blender 5.3 needs NVIDIA driver 580 or newer for
Cycles, and an older driver stops the job instead of rendering on the CPU. EEVEE and the
Workbench instance-ID pass need a working graphics context. Keep the ID pass enabled for segmentation. A three-frame test checks
integration only. Evaluate detector transfer on reserved real footage separately.

For a broadcast clip, a director clip and a three-clip dataset with a contact
sheet, run `tools/samples.sh` from a checkout with the rendering dependencies.
It uses `.venv/bin/python` and writes to a fresh `out/samples` directory. Set
`PY` to select another Python executable or `SAMPLES_OUT` to keep another run.

## Batches and workers

```sh
python -m sim2rim bulk --out out/plan --n 12 --duration 4 --tasks all \
  --env-mix arena=0.4,gym=0.2,practice=0.2,outdoor=0.2 --dry-run
```

Reuse a manifest recipe and seed ranges across workers. Partition jobs with `--worker-slice k/N`
using zero-based worker indices. Use `--no-merge` while workers are writing, then run the same plan
with `--shards-only` after all slices finish. Local parallel workers accept `--workers` and `--gpus`.
The optional `hf` extra enables Parquet for local `--hf-export` datasets.

The `generate` and `bulk` commands accept `--phase prepare`, optional `--phase cpu-build`,
`--phase render` and `--phase finish`. Repeat the same clip settings at every phase.
Keep the prepared directory intact, including `world.npz`, per-view metadata and clip textures.
For another render host, supply the same shared assets under `SIM2RIM_ASSETS_DIR` on that host.
The render stage writes RGB, instance IDs, ray-cast visibility and evaluated world poses.
Finish performs broadcast post-processing, exports and video encoding. `--cache-dir` shares
seeded simulation recordings across frame rates and cameras.

These environment variables tune long runs.

| Variable | Effect |
| --- | --- |
| `SIM2RIM_CACHE_DIR` | Recording cache used when `--cache-dir` is omitted. |
| `SIM2RIM_BLENDER_TIMEOUT` | Seconds before a Blender job counts as hung and is stopped. The default is 600 plus 120 per frame and view. Use 0 for no limit. |
| `SIM2RIM_BLENDER_DAEMON` | Keeps one Blender process open across jobs. Multi-clip jobs enable it. Set 0 to start Blender afresh for each stage, or 1 to enable it for single clips. |

## Production code map

The [public Python API](../sim2rim/__init__.py) loads modules on demand so Blender
can read world and camera data without importing the host's image tools.

### From ticks to frames

In [`sim2rim/bridge.py`](../sim2rim/bridge.py), `simulate` selects a 120 Hz recording
and `sample` adapts an existing recording without modifying it. Optional
[pose passes](../sim2rim/sim/motion.py) run at 120 Hz before conversion to video FPS.
Four modules in `sim2rim/sim/` handle the conversion.

- `replay_events.py` translates and links events in tick order. An event after the
  last sample can remain in the log with `observed=False`. It cannot satisfy a
  required event.
- `replay_frames.py` advances the clock, score, possession, guarding assignments
  and footwork through intervening ticks. Jumping straight to output frames can
  miss a switch or a planted foot.
- `replay_kinematics.py` measures velocity, gait and dribble phase.
  `replay_actions.py` refines action labels using events and tactical context.
  Preserve [sample timing](FIXED_REPLAY.md#sample-a-recorded-timeline-in-python)
  at cuts and fractional frame rates.

### From a play to a clip

[`sim2rim/pipeline.py`](../sim2rim/pipeline.py) coordinates `generate_clip` and the
worker phases. `pipeline_config.py` defines `ClipConfig` and its content fingerprint.
`pipeline_scene.py` builds the court and venue. `pipeline_people.py` selects bodies
and clothing. Preserve the seeded draw order and separate camera streams so
reordering views leaves the scene and individual camera settings unchanged.

`prepare_clip` writes one [world timeline](../sim2rim/world.py) with all camera tracks.
`pipeline_blender.py` manages Blender processes. A complete Blender
[label pass](../sim2rim/render/passes.py) adds evaluated landmarks and bone
transforms to the world. Keep the original `joints` for subsequent builds and
preserve actor order across views.

### From joints to animation

[`sim2rim/render/rig_pose.py`](../sim2rim/render/rig_pose.py) orders the pose
passes and writes animation. Each actor has a bone solution and finger curves
that later passes update in place. Keep the numerical helpers importable without
`bpy` so [pose audits](FIXED_REPLAY.md#pose-audits) can reuse them.

- `rig_retarget` fits the skeleton and adjusts the feet. `rig_hands` aims the
  palms using possession and event cues.
- `rig_kinematics` limits joint angles and `rig_motion` smooths turns between cuts.
- `rig_fingers` computes finger curves and skin deformation. `rig_grip` fits
  the hand to the ball. `rig_reach`, `rig_contact` and `rig_clearance` adjust
  both arms and resolve collisions.

### Cache checks

`pipeline_markers.py` checks whether a phase can resume. [`clip_cache.py`](../sim2rim/clip_cache.py)
hashes stage inputs and output files. When moving code, check the recording sources
in `bridge._record` and the file patterns in `clip_cache.clip_keys`. A source change
can invalidate cached work even with identical clip settings. Run the affected
[CPU tests](../.github/workflows/ci.yml) and use the [visual checks](VISUAL_QA.md)
for pose or rendering changes.
