# Production rendering

The `sim2rim` entry point uses Rim’s 120 Hz simulation, with a shared world timeline for all cameras.
Use it for textured MakeHuman bodies, animated rig bones, detailed venues, calibrated projections
and the [full training exports](LABELS.md). The lightweight Rim renderer remains available separately.

## Setup

Run these commands from a source checkout with Python 3.11 or newer. Install Blender 5.3
and FFmpeg separately for rendered clips. Point `SIM2RIM_BLENDER` at the Blender executable
if it is outside `PATH`. Blender’s own Python environment needs NumPy, SciPy and trimesh.
Set `BLENDER_PY` to its Python executable before running the second command.

```sh
python -m pip install -e '.[production]'
uv pip install --python "$BLENDER_PY" 'scipy>=1.11' 'trimesh>=4.0'
tools/mpfb/setup.sh
python -m sim2rim list
```

The [asset manifest](ASSETS.md) describes the downloads and licenses. Bodies bake on first use.
To build the full reusable body library ahead of time, run `python -m sim2rim prebake-humans`.
On a worker with cached bodies, keep the corresponding skin, shoe, hair and facial target data
available under the same asset root. For reduced detail, run setup with `--data-only` and render
with `--no-mpfb`.

## Fast checks

The first command runs without Blender or downloaded assets. Its boxes and projections use simulation
geometry. RGB-dependent crops, rendered visibility, instance masks and court-line masks require rendering.

```sh
python -m sim2rim simulate --out out/check --seed 1 --start halfcourt --court nba \
  --env outdoor --cameras broadcast_main,baseline_low --duration 0.1 --fps 30 --lens-distortion
python -m sim2rim generate --out out/arena --seed 1 --start halfcourt --court nba \
  --env arena --camera broadcast_main --duration 0.1 --fps 30 --quality preview --samples 4
python -m sim2rim verify out/arena
```

Use `arena`, `gym`, `practice` or `outdoor` for the environment and `nba`, `wnba`, `ncaa` or
`fiba` for the court. Omitting them enables seeded sampling. The default renderer is Cycles.
Set `SIM2RIM_DEVICE=gpu` on a GPU worker. EEVEE and the Workbench instance-ID pass need a
working graphics context. Keep the ID pass enabled for segmentation. A three-frame test checks
integration only. Evaluate detector transfer on reserved real footage separately.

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
