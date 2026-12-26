<div align="center">

# Sim2Rim

**Synthetic Basketball Video Simulator, Procedural 3D Renderer & Multi-Task Ground-Truth Generator**

[![License: MIT](https://img.shields.io/badge/license-MIT-blue)](LICENSE)
[![Python 3.13+](https://img.shields.io/badge/python-3.13%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![Blender 5.3](https://img.shields.io/badge/Blender-5.3%20Cycles%20%7C%20EEVEE-EA7600?logo=blender&logoColor=white)](docker/Dockerfile)
[![Engine](https://img.shields.io/badge/engine-pure%20NumPy-013243?logo=numpy&logoColor=white)](sim2rim/sim/game.py)
[![Formats](https://img.shields.io/badge/exports-COCO%20%7C%20YOLO%20%7C%20MOT%20%7C%20TrackNet%20%7C%20AVA%20%7C%20SoccerNet-6366F1)](docs/LABELS.md)

[Video Showcase](#video-showcase) · [Replay Quickstart](#replay-a-contested-layup) · [Key Features](#overview--key-capabilities) · [Architecture](#system-architecture) · [Annotations & Formats](#ground-truth-annotations--export-formats) · [Domain Randomization](#domain-randomization--procedural-worlds) · [Installation](#installation--setup) · [How-To Guide](#how-to-use-cli--python-api) · [Scenarios & Plays](#scenarios-plays--outcomes) · [Performance & Benchmarks](#rendering-performance--benchmarks) · [Testing & Docs](#testing-tools--documentation)

</div>

---

![sim2rim showcase across Arena, Outdoor, Gymnasium, and Multi-Task Ground Truth](docs/media/hero_banner.jpg)

`sim2rim` is an end-to-end synthetic data pipeline for **basketball computer vision and sports video analytics**. A deterministic, pure-NumPy basketball engine simulates full 5-on-5 possessions, game phases, ball physics, officiating, and 29-joint human biomechanics in seconds; headless **Blender 5.3** renders photorealistic footage using **Cycles** or **EEVEE** across procedurally generated arenas, gyms, and outdoor courts; and a canonical exporter produces pixel-accurate labels for **detection, multi-object tracking, 2D/3D pose estimation, instance & court-line segmentation, camera calibration, jersey OCR / Re-ID, ball tracking, event spotting, and spatio-temporal action recognition**.

> [!NOTE]
> **Project Background:** This repository is part of a hobby project testing the 3D modeling and simulation capabilities of frontier AI models (**GPT-6.2 Astra**, **Claude Opus 5.5**, and **Gemini 4 Neon**). In general, these models are surprisingly strong at building static scenes and recreating objects, but struggle significantly with motion dynamics—especially animating natural human basketball movements, collision physics, and judging what looks natural versus awkward. To push realism further, real game footage was used as an offline reference for the models to study and recreate movements, though spatio-temporal understanding remains a major challenge. Suggestions and improvements are very welcome—feel free to open an issue or PR!

---

## Video Showcase

Click any preview below to open the corresponding **`1280×720` @ `24 fps` H.264 MP4** clip:

| [Alley-Oop Dunk (`alley_oop.mp4`)](docs/media/videos/alley_oop.mp4) | [Outdoor Two-Hand Dunk (`dunk.mp4`)](docs/media/videos/dunk.mp4) | [Offensive Putback (`putback.mp4`)](docs/media/videos/putback.mp4) |
| :---: | :---: | :---: |
| [![Alley-Oop Dunk](docs/media/gifs/alley_oop.gif)](docs/media/videos/alley_oop.mp4) | [![Outdoor Dunk](docs/media/gifs/dunk.gif)](docs/media/videos/dunk.mp4) | [![Offensive Putback](docs/media/gifs/putback.gif)](docs/media/videos/putback.mp4) |
| **Pro Arena** · High lob pass into an airborne dunk finish with 5–10k 3D spectators & LED ribbons. | **Outdoor Park** · Rim finish on procedural asphalt with anchored chain-link perimeter curb & HDRI sky. | **Gymnasium** · Missed jumper, offensive rebound, and immediate second-chance layup. |

| [Step-Back Three (`stepback_three.mp4`)](docs/media/videos/stepback_three.mp4) | [Offensive Charge (`tov_charge.mp4`)](docs/media/videos/tov_charge.mp4) | [Final Buzzer & Handshakes (`game_end.mp4`)](docs/media/videos/game_end.mp4) |
| :---: | :---: | :---: |
| [![Step-Back Three](docs/media/gifs/stepback_three.gif)](docs/media/videos/stepback_three.mp4) | [![Offensive Charge](docs/media/gifs/tov_charge.gif)](docs/media/videos/tov_charge.mp4) | [![Game End Handshakes](docs/media/gifs/game_end.gif)](docs/media/videos/game_end.mp4) |
| **NBA Reference Move** · Live crossover, 1.3 m step-back retreat behind the arc, and 3-point make. | **Officiating** · Driving contact, defender `charge_fall` slide, whistle, and `ref_charge` signal. | **Game Phase** · Final horn (`Q4 0:00`), celebration, and sorted midcourt postgame handshake line. |

> **Full 37-Clip Scenario Gallery**: Generate and verify all 37 reference clips (14 game starts/phases + 23 possession outcomes) with `python tools/build_scenario_gallery.py all` (outputs to `out/scenario_gallery/`).

---

## Overview & Key Capabilities

* **One Simulation, Every Sports-Vision Label**: Export synchronized annotations for object detection (`player`, `referee`, `ball`, `rim`, `backboard`), multi-object tracking (**MOTChallenge / SportsMOT**), **29-joint 3D & 2D pose** (with COCO-17 & Halpe-26 index maps), **pixel-exact instance masks**, **33-point Roboflow & 57-point extended court keypoints**, **floor homography & lens distortion**, **visible court-line masks**, **TrackNet** ball visibility/blur, **SoccerNet `Labels-v2`** event spotting, **ActivityNet / AVA** action recognition, **Re-ID / jersey-number crops**, and **play-by-play tactical QA**.
* **Fast, Deterministic Pure-NumPy Engine**: Simulates 8 seconds of 30 fps 5-on-5 basketball (10 players + 3 officials at physics sub-steps) in **~6 seconds on CPU**—supporting pre-render event filtering (`--require-event`) so GPU time is never wasted on clips that miss a requested play.
* **Grounded Physics & Motion-Capture Biomechanics**: Ballistic `1.0g` shot solver with backspin, rim-torus and tempered-glass collisions, deformable 12-loop diamond net kinematics, `1.0g` palm-to-floor dribbling, analytical hand/finger surface wrapping (~1 mm clearance), foot-plant tracking, and CMU motion-capture locomotion + basketball action retargeting.
* **Dual Render Engines (`Cycles` & `EEVEE`)**: Render physically path-traced **Cycles** footage (with OptiX GPU OpenImageDenoise) or high-throughput **EEVEE** footage (with custom blended tempered-glass backboards and Vulkan GPU acceleration at up to **6.8–8.3 fps**).
* **Synchronized Multi-Camera Capture**: Render the exact same simulation simultaneously from multiple calibrated rigs (`--cameras broadcast_main,tactical_wide,baseline_low`) with shared 3D world coordinates and track IDs.
* **100% Procedural, Copyright-Clean Assets**: Fictional team names, 11 vector logo families, home/away jersey kits, sponsor LED boards, scorebugs, hardwood/parquet/synthetic/asphalt courts, CC0 MakeHuman skinned bodies, and CC0 Poly Haven HDRIs.
* **Local Multi-GPU & Bulk Dataset Scaling**: Built-in multi-GPU worker scheduling (`--gpus auto --workers N`), decoupled CPU→GPU→CPU execution phases (`--phase prepare|cpu-build|render|finish` with compressed `scene.blend` handoff and `--worker-slice k/N`), and stratified bulk generation (`sim2rim bulk`) with automatic resume, intermediate pruning, sharded COCO / YOLO / MOT exports, and **Hugging Face Hub Hybrid** (`--hf-export`) packaging.

---

## System Architecture

`sim2rim` is strictly decoupled into four stages so simulation, look-development, rendering, and label export can run independently or scale across heterogeneous CPU/GPU workers:

![sim2rim system architecture](docs/media/architecture.svg)

### Codebase & Module Map

| Path | Responsibility |
| :--- | :--- |
| [`sim2rim/__init__.py`](sim2rim/__init__.py), [`cli.py`](sim2rim/cli.py), [`clip.py`](sim2rim/clip.py) | Lazy public Python API (`Clip`, `ClipConfig`, `BulkSpec`, `simulate`, `generate_clip`, `generate_dataset`, `plan_bulk`, `run_bulk`, `export_shards`, `verify_clip`, `relabel_clip`, `slice_clip`) and CLI (`generate`, `dataset`, `bulk`, `simulate`, `overlay`, `verify`, `relabel`, `slice`, `list`). |
| [`sim2rim/pipeline.py`](sim2rim/pipeline.py) | `ClipConfig`, scene randomization orchestration, atomic staging, Blender invocation, and video encoding. |
| [`sim2rim/core/`](sim2rim/core/) | Blender-safe pure-NumPy primitives: 3D math/rotations/color (`geom.py`), `SeedStreams` (`rng.py`), portable paths (`paths.py`), rulebook courts & Roboflow-33 landmarks (`court.py`), 29-joint skeleton (`skeleton.py`), and ball relief (`ball_surface.py`). |
| [`sim2rim/sim/`](sim2rim/sim/) | Pure-NumPy basketball simulation: `runner.py` (`simulate` + `--require-event`), `game.py`, `tactics.py`, `steering.py`, `plays.py`, `scenarios.py`, `physics.py`, `motion.py`, `mocap.py`, `action_capture.py`, and `events.py`. |
| [`sim2rim/camera.py`](sim2rim/camera.py) & [`broadcast.py`](sim2rim/broadcast.py) | 13 virtual camera operators (including NBA slash/wing and reverse-angle broadcast rigs) with critically damped `Spring` pan/zoom/dolly, radial lens distortion, OpenCV extrinsics, floor homography, and game/shot-clock display timelines. |
| [`sim2rim/assets/`](sim2rim/assets/) | Procedural 2D/3D assets: fictional naming (`naming.py`), shared typography/warps (`gfx.py`), court canvas (`court_canvas.py`), surfaces (`floors.py`), 11 vector logo families (`logos.py`), club kits (`kits.py`), ball/venue textures (`textures.py`), and MakeHuman body baker (`humans.py`). |
| [`sim2rim/render/`](sim2rim/render/) | Headless Blender 5.3 renderer: `bl_dsl.py` (`ShaderGraph`, vectorized meshes, keyframes), `context.py` (`RenderContext`), `blender_main.py`, `passes.py` (RGB/ID/BVH labels/auto-exposure), `arena.py`, `hoop_mesh.py`, `faces.py`, pure-NumPy `garment_geom.py` & `rig_pose.py`, `garments.py`, and `human_rig.py`. |
| [`sim2rim/export/`](sim2rim/export/) | Canonical `master.jsonl` & `InstanceMaskStore` (`master.py`), format writers (`formats.py`), play-by-play narration/QA (`narration.py`), broadcast post-processing & scorebug (`post.py`), `overlay.mp4` renderer (`viz.py`), dataset merger (`dataset.py`), stratified bulk planner & sharded exporter (`bulk.py`), Hugging Face Hub Hybrid exporter (`hf.py`), and `verify_clip` (`verify.py`). |
| [`sim2rim/backends/`](sim2rim/backends/) | Pluggable `RenderBackend` protocol (`base.py`) and local / multi-GPU workstation execution backend (`local.py`). |

---

## Ground-Truth Annotations & Export Formats

![Ground-Truth Annotation Modalities](docs/media/annotations_quad.jpg)

Every labeled clip writes a canonical per-frame [`labels/master.jsonl`](docs/LABELS.md) stream—combining exact 3D engine state (`gt.npz`), Blender Workbench flat-color instance masks (`frames_id/`), and BVH surface ray casts (`render_labels.json`)—and derives ready-to-train exports for every standard sports-vision benchmark:

| Computer Vision Task | Export Path | Format / Schema Details |
| :--- | :--- | :--- |
| **Object Detection & Instance Segmentation** | `labels/coco/instances_keypoints.json`<br/>`labels/yolo/detect/` | COCO JSON (tight visible boxes + RLE masks) & Ultralytics YOLO `.txt` + `data.yaml` across 5 classes: `player`, `referee`, `ball`, `rim`, `backboard`. |
| **2D & 3D Human Pose Estimation** | `labels/coco/instances_keypoints.json`<br/>`labels/yolo/pose/` · `labels/master.jsonl` | All **29 canonical 3D & 2D joints** (plus COCO-17 & Halpe-26 subsets) with ray-cast visibility (`0` out-of-frame, `1` occluded, `2` visible) and deformed facial landmarks. |
| **Multi-Object Tracking (MOT)** | `labels/mot/<clip_id>/gt/gt.txt`<br/>`labels/mot/<clip_id>/gt/gt_ball.txt` | **MOTChallenge / SportsMOT** sequences with persistent `track_id`s, team/role metadata, and `camera_cut` shot boundaries. |
| **Court Keypoints & Camera Calibration** | `labels/coco/court_keypoints.json`<br/>`labels/yolo/court/` · `labels/camera/cameras.json` | **33 Roboflow court landmarks** + **57 extended 3D landmarks** (rims & backboard corners), per-frame `K, R, t`, radial `dist_coeffs`, and `H_floor_to_image` homography. |
| **Pixel Masks (Instances & Court Lines)** | `labels/masks/inst_*.png`<br/>`labels/court_lines/lines_*.png` | `uint8` instance masks (`track_id+1`, ball `200`, rims `210/211`, boards `212/213`, floor `250`) and binary visible painted court-line masks (`255`). |
| **High-Speed Ball Tracking** | `labels/tracknet/Label.csv`<br/>`labels/tracknet/ball_extended.csv` | **TrackNetV3** `(Frame, Visibility, X, Y)` plus 3D position, pixel radius, visible fraction, `tracknet_vc` difficulty (`0–3`), and exposure motion-blur streak length. |
| **Event Spotting & Action Recognition** | `labels/events/Labels-v2.json`<br/>`labels/events/action_segments_activitynet.json`<br/>`labels/ava/actions.csv` | **SoccerNet-v2** timestamps with tactical/biomechanical attributes (`release_speed_mps`, `entry_angle_deg`, `hand_ball_distance`), **ActivityNet** temporal segments, and **AVA** person-action boxes (1 Hz AVA v2.2 `actions.csv` + 5 Hz `actions_5hz.csv`). |
| **Player Re-ID, Jersey OCR & Tactical QA** | `labels/crops/*.jpg` + `crops.jsonl`<br/>`labels/play_by_play.json` | Tightly cropped player patches with `jersey_number`, `jersey_side`, readability flag (`jersey_visible`), matchup edges (`guarding`, `screening`, `contesting`, `passing`), and grounded Q&A pairs. |

### Synchronized Multi-Camera Views

Pass `--cameras broadcast_main,tactical_wide,baseline_low` to simulate a play once and render synchronized views under `views/<camera>/` (indexed by `multiview.json`), sharing identical `timestamps`, 3D world coordinates, and `track_ids` across every angle:

![Synchronized Multi-Camera Views](docs/media/multiview_triptych.jpg)

### Clip Output Directory Layout

```text
clip_000/
├── video.mp4                                # Final H.264 RGB clip (with camera chain & optional scorebug)
├── overlay.mp4                              # Visual QA video with boxes, IDs, 17-pt skeletons, court KPs & events
├── scene.json                               # Full sampled scene config, render settings, display timeline & events
├── world.npz                                # Shared actor poses, ball, events and calibrated camera tracks
├── gt.npz                                   # Raw 3D NumPy arrays (joints, pos, vel, ball_pos, cam_K/R/t, cut)
├── frames/rgb_0001.jpg ...                  # Post-processed RGB frames (1-based filenames ↔ 0-based frame indices)
├── frames_id/id_0001.png ...                # Flat-color Workbench instance-ID pass
└── labels/
    ├── clip.json                            # Court geometry, 29-joint & 33-KP definitions, roster, and events
    ├── master.jsonl                         # Canonical per-frame ground truth (all exports derive from this file)
    ├── camera/cameras.json                  # Per-frame K, R, t, dist_coeffs, focal length & floor homography
    ├── masks/inst_0001.png ...              # Pixel-exact uint8 instance segmentation masks
    ├── court_lines/lines_0001.png ...       # Visible painted court-line segmentation masks
    ├── coco/{instances_keypoints,court_keypoints}.json
    ├── yolo/{detect,pose,court}/            # Ultralytics labels + data.yaml (images/ symlinked to frames/)
    ├── mot/<clip_id>/                       # MOTChallenge / SportsMOT gt.txt, gt_ball.txt & seqinfo.ini
    ├── tracknet/{Label,ball_extended}.csv   # TrackNet ball coordinates, occlusion & blur streak metrics
    ├── events/{Labels-v2,action_segments_activitynet}.json
    ├── ava/{actions.csv,actions_5hz.csv,action_list.pbtxt}  # AVA atomic actions (1 Hz standard + 5 Hz)
    ├── crops/*.jpg + crops.jsonl            # Player Re-ID & jersey-number recognition crops
    └── play_by_play.json                    # Event-grounded play-by-play narration & tactical VQA
```

> Full per-field schema documentation, coordinate conventions (`+x` right basket, `+y` far sideline, `+z` up in metres; OpenCV camera frame), and occlusion rules are detailed in **[docs/LABELS.md](docs/LABELS.md)**.

---

## Domain Randomization & Procedural Worlds

![Venue Diversity: Pro Arena, Gym, and Outdoor Court](docs/media/environments_triptych.jpg)

Every seed samples a coherent, self-consistent basketball world without external copyrighted textures or trademarks:

* **Venues (`--env`)**:
  * `arena`: Two-tier bowl with 5,000–10,000 3D spectators, perimeter LED ad boards and ribbon fascia, center-hung jumbotron, team-colored benches, coaches, scorer's table, and stanchion shot clocks.
  * `gym` & `practice`: Wooden bleachers, padded walls, ceiling joists, doors/clerestory windows, championship banners, wall scoreboards, optional multi-sport court markings, and ceiling-suspended or wall-mounted hoops.
  * `outdoor`: Asphalt, concrete, acrylic, or modular sport-tile courts surrounded by curbed chain-link fencing, park benches, bystanders, grass, sun lighting, and CC0 Poly Haven skies.
* **Rulebook Courts (`--court`)**: Exact `nba`, `wnba`, `ncaa`, and `fiba` dimensions, key widths, 3-point radii, restricted arcs, and shot-clock durations (`24 s` / `30 s`).
* **Fictional Branding, Surfaces & Kits**: 9 wood tones across staggered strip maple, wide plank, parquet, and herringbone patterns with realistic wear/roughness maps; 2 fictional clubs per clip generated from 11 vector emblem families; high-contrast home/away kits across 6 jersey styles, 4 shorts styles, front/back numbers `0–55`, sneakers, socks, and per-player sleeves/tights/headbands.

![Procedural Court Surfaces and Fictional Team Branding](docs/media/randomization_grid.jpg)

* **Skinned Human Bodies & Motion Capture**: Cached MakeHuman CC0 meshes spanning male/female, ethnicity, height, muscle, and weight distributions (`WNBA` automatically selects female rosters), fitted with 9 CC0 hairstyles, eyebrows, eyelashes, blinking eyelids, gaze-tracking eyes, and subsurface-scattered skin textures.
* **13 Camera Rigs + Broadcast Director (`--camera`)**: `broadcast_main`, `broadcast_left`, `broadcast_right`, `broadcast_opposite`, `broadcast_high`, `tactical_wide`, `baseline_low`, `baseline_high`, `corner_high`, `courtside_handheld`, `skycam`, `bleacher_phone`, `tripod_static`, or `director` (automated multi-camera cuts; `broadcast_opposite` is excluded from live `director` cuts to obey the 180° broadcast axis rule).
* **Render Engines (`--renderer`)**: Choose path-traced `cycles` for maximum global illumination fidelity or `eevee` for rapid 720p/1080p generation with custom blended tempered-glass backboards:

![EEVEE Vulkan vs Cycles OptiX Comparison](docs/media/eevee_vs_cycles.jpg)

---

## Installation & Setup

### Option 1: All-in-One Docker Container *(Recommended — zero extra setup)*

The prebuilt `linux/amd64` Docker image bundles **Blender 5.3.0** (Python 3.13), `ffmpeg`, `sim2rim` + all Python dependencies, **MPFB 2.0.18**, all CC0 MakeHuman skin/hair/shoe packs, 3D crowd meshes, Poly Haven HDRIs, and CMU mocap libraries in one self-contained container:

```bash
# Render on NVIDIA GPU (add `--gpus all -e SIM2RIM_DEVICE=gpu`; omit both for CPU)
docker run --rm --gpus all -e SIM2RIM_DEVICE=gpu \
  -v "$PWD/out:/work/out" \
  ghcr.io/d-nyamkhuu/sim2rim-blender:5.3.0 \
  sim2rim generate --out /work/out/clip1 --seed 1 --duration 8 --quality draft

# Or build the image locally from the repository root
docker build -f docker/Dockerfile -t sim2rim .
```

The `5.3.0` tag moves only with releases; `latest` and `sha-<commit>` track `main`. The container runs as root, so files it writes into a mounted folder are root-owned; `docker run -u "$(id -u):$(id -g)" -e HOME=/tmp ...` writes them as your user instead.

### Option 2: Google Colab GPU (L4 recommended)

`bash tools/colab/setup.sh` turns a Colab GPU VM into a sim2rim renderer (Blender 5.3, MPFB, MakeHuman packs, and the NVIDIA EGL/Vulkan registration EEVEE needs there). On an L4, `sim2rim bulk ... --gpus 0 --workers 3` renders about 2× more clips per hour than one clip at a time. See **[docs/COLAB.md](docs/COLAB.md)** for measured timings and speed tips.

### Option 3: Local Installation (Linux / macOS / WSL2)

* **[`uv`](https://docs.astral.sh/uv/)** (manages Python 3.13+ automatically via `.python-version` & `uv.lock`) and `ffmpeg` on `PATH`.
* **Blender 5.3** installed locally (optional if you only run engine-only `sim2rim simulate`). On Apple Silicon macOS, install native Blender 5.3 and point `SIM2RIM_BLENDER=/Applications/Blender.app/Contents/MacOS/Blender` for native Metal GPU rendering.

```bash
# 1. Clone the repository (run from checkout, or set SIM2RIM_ASSETS_DIR=/path/to/assets)
git clone https://github.com/d-nyamkhuu/sim2rim.git
cd sim2rim

# 2. Sync the locked virtual environment (includes dev/verification deps; add `--extra hf` for Parquet/Hub export)
uv sync

# 3. Fetch CC0 MakeHuman skin/hair/shoe packs (~700 MB, once) and install the MPFB 2.0.18 Blender extension
tools/mpfb/setup.sh
# Use `tools/mpfb/setup.sh --data-only` if Blender is not installed locally (e.g. for `--no-mpfb`).
```

> [!TIP]
> **Engine-only simulation requires zero extra setup:** `uv run sim2rim simulate --out out/sim1` runs immediately after `uv sync --no-dev` without Blender or `tools/mpfb/setup.sh`. The 3D spectator library (`assets/crowd/`), HDRIs (`assets/hdri/`), and CMU mocap curves (`assets/mocap/`) are already bundled in this repository. Both `uv run sim2rim <cmd>` and `uv run python -m sim2rim <cmd>` invoke the same CLI.

---

## How to Use (CLI & Python API)

### Replay a contested layup

After `uv sync --no-dev`, run these commands from the repository root. The first builds the [synthetic motion catalog](docs/MOTION_CATALOG.md) and can be skipped if you already have v3. The offline 3D viewer works without Blender.

```bash
uv run python -m tools.motion_catalog
uv run sim2rim replay --out out/replays/solved \
  --start horns_split --seed 1 --duration 6 --outcomes make_layup \
  --require-event made:layup --max-event-attempts 1 \
  --motion-catalog datasets/synthetic_motion_v3 --solve-contacts \
  --cache-dir out/replay-cache
```

Open `out/replays/solved/index.html` to compare the procedural baseline with [matched motion](docs/MOTION_MATCHING.md) and [solved contacts](docs/CONTACTS.md). Scrub to tick **484** to inspect the shooting hand, then step through release at tick **498**. Both panels share the same ball trajectory and events. The checks use skeletal landmarks. The [replay guide](docs/FIXED_REPLAY.md) shows how to attach a Blender mesh audit and sample `replay.npz` at different frame rates.

To let players choose when to pass, drive or shoot, try `uv run sim2rim replay --autonomous --seed 4 --duration 8 --out out/replays/autonomous`. [Autonomous play](docs/AUTONOMOUS.md) is experimental. Explicit outcomes, weights or required events select directed play.

Use `--fixed-clock` with `simulate`, `generate`, `dataset` or `bulk` to run at 120 Hz independently of output FPS. Matching, solving, autonomy and `--cache-dir` each enable this clock. Existing commands keep their original timing by default.

### 1. Generate a Single Annotated Clip
Simulate, render in Blender, post-process, export all label formats (`COCO`, `YOLO`, `MOT`, `TrackNet`, `Events`, `AVA`, `Masks`, `Crops`), and draw `overlay.mp4`:

```bash
python -m sim2rim generate \
  --out out/clip1 \
  --seed 1 \
  --duration 8 \
  --quality draft \
  --outcomes make_three,block
```

### 2. Fast Native-720p Video-Only Preview (EEVEE)
Skip the instance-ID and ray-cast label passes when iterating on camera angles, motion, or visual look-dev:

```bash
python -m sim2rim generate \
  --out out/fast_layup \
  --start transition \
  --outcomes make_layup \
  --renderer eevee \
  --width 1280 --height 720 --samples 4 --motion-blur 0 \
  --video-only
```

### 3. Require a Specific Event Before Rendering
`--require-event` runs fast pure-NumPy candidate simulations first and only launches Blender once a clip contains the requested outcome, event, or `event:kind`:

```bash
# Guarantee a completed pass interception at realistic NBA game pace
python -m sim2rim generate \
  --out out/interception \
  --start halfcourt --duration 10 --pace 1.0 \
  --require-event steal_pass \
  --max-event-attempts 8

# Guarantee a bounce-pass entry or a step-back three
python -m sim2rim generate --out out/bounce --start inbound --require-event pass:bounce
python -m sim2rim generate --out out/stepback --start stepback_three --require-event stepback
```

### 4. Generate a Small Multi-Clip Dataset
Renders `N` randomized clips and merges `coco/`, `yolo/` (`detect`, `pose`, `court`), and `mot/` at the dataset root (pass `--resume` to skip completed clips, or `--gpus auto` on a multi-GPU machine):

```bash
# Local rendering (add --gpus 0,1,2,3 --workers 4 on a multi-GPU server)
python -m sim2rim dataset --out datasets/run1 --n 20 --duration 6 --quality preview
```

### 5. Bulk Multi-Hour Training Dataset Generation (`bulk`)
For large training runs (e.g., **10+ hours / ~1M frames**), use `sim2rim bulk` for deterministic stratification (venues, cameras, rare events, courts, defenses), explicit `train`/`val`/`test` seed ranges, task-based label selection, automatic resume & retries, intermediate pruning, sharded COCO / YOLO / MOT exports, and **Hugging Face Hub Hybrid (`--hf-export`)** packaging:

```bash
# 10-hour stratified dataset across all detected local GPUs (ready for Hugging Face Hub)
python -m sim2rim bulk \
  --out datasets/hoops_10h \
  --hours 10 --duration 30 --fps 24 --pace 1.0 --scenario-share 0.05 \
  --renderer eevee --quality draft \
  --tasks detect,pose,track,events \
  --env-mix arena=0.75,gym=0.20,outdoor=0.05 \
  --camera-mix broadcast_main=0.45,broadcast_left=0.15,broadcast_right=0.15,broadcast_opposite=0.05,baseline_low=0.10,corner_high=0.10 \
  --event-mix block=0.08,tov_charge=0.05,dunk=0.10,steal_pass=0.06 \
  --split-ratios train=0.8,val=0.1,test=0.1 \
  --gpus auto --shard-size 100 --hf-export --drop-frames

# 10-hour dataset with 3 synchronized multi-view cameras & explicit disjoint seed ranges
python -m sim2rim bulk \
  --out datasets/hoops_10h_multiview \
  --duration 30 --fps 24 --pace 1.0 --scenario-share 0.05 \
  --renderer eevee --quality draft \
  --cameras broadcast_main,broadcast_opposite,corner_high \
  --splits train=0:320,val=100000:40,test=200000:40 \
  --env-mix arena=0.6,gym=0.25,outdoor=0.15 \
  --event-mix block=0.08,tov_charge=0.05,dunk=0.10 \
  --tasks detect,pose,action --formats crops \
  --gpus 0,1,2,3 --workers 4 \
  --shard-size 100 --hf-export --drop-frames

# Dry-run first to inspect manifest.jsonl and exact split/mix counts without rendering
python -m sim2rim bulk --out datasets/hoops_10h --hours 10 --duration 30 --env-mix arena=0.5,gym=0.3,outdoor=0.2 --dry-run

# Or drive from a version-controlled JSON recipe (re-run safely anytime—resume is ON by default).
# Flags typed next to --spec override the recipe; everything else comes from the recipe.
python -m sim2rim bulk --out datasets/hoops_10h --spec recipe.json --gpus auto
```

#### Decoupled CPU → GPU → CPU Pipeline (Lowest Cloud Cost)
Because simulation, Blender rig/hand-pose construction, BVH ray-cast labels, post-processing, `ffmpeg`, and label export are CPU-bound, you can run them on cheap Spot CPU VMs (or locally) and reserve GPU VMs (`g2-standard-4` L4, etc.) strictly for pixel rendering via portable paths and compressed `scene.blend` handoff:

```bash
# 0. (Once on CPU) Pre-bake all MakeHuman variants into assets/humans/ so GPU workers never run MPFB
python -m sim2rim prebake-humans

# 1. (CPU machine) Simulate + track cameras + write portable scene.json, gt.npz & textures
python -m sim2rim bulk --out datasets/hoops_10h --spec recipe.json --phase prepare --workers 16

# 2. (CPU machine with Blender) Build compressed scene.blend + compute BVH render_labels.json once
python -m sim2rim bulk --out datasets/hoops_10h --spec recipe.json --phase cpu-build --workers 8

# 3. (GPU VM(s) — sync datasets/hoops_10h + assets/, fan out with --worker-slice k/N)
#    Loads scene.blend directly (~1-2s) and renders only RGB (+ optional ID pass; pass --no-id-pass to skip pixel masks)
#    On a 24 GB L4 GPU, use --workers 4 for EEVEE (~4.1 fps @ 720p) or --workers 5 for Cycles (~3.0 fps @ 720p)
python -m sim2rim bulk --out datasets/hoops_10h --spec recipe.json --phase render --gpus 0 --workers 4 --worker-slice 0/4

# 4. (CPU machine) Post-process frames, encode H.264 video.mp4, export labels, prune scene.blend, and pack Hugging Face Hybrid output
python -m sim2rim bulk --out datasets/hoops_10h --spec recipe.json --phase finish --workers 16 --hf-export --drop-frames
```

> See **[docs/DATASET_10H_PLAN.md](docs/DATASET_10H_PLAN.md)** for a full 10-hour 720p @ 30 fps Spot CPU + GCS + Colab L4 production runbook and cost breakdown.

> [!NOTE]
> **Resume is phase- and config-aware**: each clip writes atomic markers (`_PREPARED.json`, `_CPU_READY.json`, `_RENDERED.json`, `_DONE.json`) storing a fingerprint of every setting that changes pixels or labels. Re-running a phase skips completed clips and retries failed ones. A hung Blender job is killed after `SIM2RIM_BLENDER_TIMEOUT` seconds (default: 10 min + 2 min per frame per view; `0` disables) and retried.
>
> **Extending a published dataset without overlap**: every clip (including `--require-event` retries) is deterministically seeded from its integer `seed`, and `clip_id` embeds both `split` and `seed` (`{split}_clip_{seed:07d}`). To generate additional non-overlapping videos, check used seeds in `hf/data/{split}.parquet` (or your dataset card) and pass a disjoint `--splits` range (e.g. `--splits train=1000000:600,val=2000000:75,test=3000000:75`), then publish as a separate HF config or re-run `export_hf_dataset()` over the combined manifests.

> [!TIP]
> **Bulk Task Presets (`--tasks`) & Hugging Face Hybrid (`--hf-export`)**: `detect` (`coco,yolo`), `pose` (`coco,yolo`), `seg` (`coco,court`), `track` (`mot,tracknet`), `ball` (`tracknet`), `court` (`coco,yolo,court`), `events` (`events`), `action` (`ava,events`), `reid` (`crops`), `video` (`video_only`), `all`. Passing `--no-id-pass` skips the Workbench ID pass and pixel masks (~30% less GPU time) while retaining full 2D/3D pose with ray-cast visibility, amodal/clipped boxes, tracking, ball, court keypoints, events, and AVA. `--hf-export` writes a Hub-ready directory under `<out>/hf/` (`README.md` Dataset Card, `data/{split}.parquet` when `sim2rim[hf]` / `pyarrow` is installed, sharded `videos/{split}/shard_XXXX/*.mp4`, `annotations/{split}/shard_XXXX.tar.gz`, and optional separate `masks/{split}/shard_XXXX.tar`).

### 6. Synchronized Multi-Camera Capture & NBA Broadcast Camera Recommendations
Simulate once and render multiple calibrated viewpoints simultaneously—sharing one Blender scene build across all views:

```bash
# Overlapping NBA broadcast wing + main rig (high overlap, full far-sideline crowd)
python -m sim2rim generate \
  --out out/nba_overlap \
  --start halfcourt --fps 24 --duration 8 \
  --cameras broadcast_left,broadcast_main,broadcast_right

# Surround 3-camera ring for 3D MOT / multi-view detection / 3D pose triangulation
python -m sim2rim generate \
  --out out/surround_ring \
  --start pnr --fps 24 --duration 8 \
  --cameras broadcast_main,broadcast_opposite,corner_high
```

| Downstream Goal | Recommended Camera Setup | Why |
| :--- | :--- | :--- |
| **NBA TV Broadcast Generalization & Same-Side Re-ID** | `--cameras broadcast_left,broadcast_main,broadcast_right` *(or broadcast-heavy `--camera-mix` with `--env-mix arena=0.75,gym=0.20,outdoor=0.05 --court nba --pace 1.0`)* | Mirrors real NBA Camera 1 (midcourt) + Camera 5 ("slash"/wing cams ~30–45° off center); gives ~80–90% overlap, same-side appearance consistency, and full far-sideline crowd/benches. |
| **3D MOT, Multi-View Detection (MVDet/BEV), 3D Pose & Occlusion Resolution** | `--cameras broadcast_main,broadcast_opposite,corner_high` *(3 cams)* or `broadcast_left,broadcast_right,broadcast_opposite,baseline_high` *(4 cams)* | Combines ~90° orthogonal pairs (optimal isotropic 3D triangulation and occlusion clearing, as in Hawk-Eye / APIDIS / Wildtrack) with an opposite-sideline reverse view that eliminates front/back blind spots and hardens cross-view Re-ID. |
| **Why not `broadcast_main` + `broadcast_opposite` *alone* for 3D tracking?** | Add an oblique/baseline 3rd view (`corner_high` or `baseline_high`) | Directly opposing 180° cameras have nearly collinear sightlines along the sideline-to-sideline (`y`) axis, weakening `y`-depth triangulation and allowing players stacked along `y` to occlude each other in both views. Live `director` cuts also exclude `broadcast_opposite` to obey the 180° TV broadcast axis rule. |

### 7. Engine-Only Simulation (No Blender, ~6 Seconds)
Export 3D trajectories (`gt.npz`), `scene.json`, and event timelines without rendering pixels:

```bash
python -m sim2rim simulate --out out/sim_only --duration 30 --seed 42
```

### 8. Inspect Available Options & Redraw QA Overlays

```bash
python -m sim2rim list                  # Print all outcomes, events, starts, cameras, tasks, formats & presets
python -m sim2rim overlay out/clip1     # Re-render overlay.mp4 from existing frames/ + labels/master.jsonl
```

### Python API

```python
import json
import numpy as np
from sim2rim import ClipConfig, generate_clip, simulate

# 1. Pure-NumPy simulation (returns Game instance, per-frame snapshots, and events in seconds)
sim = simulate(
    duration=8.0,
    fps=24.0,
    seed=7,
    court="nba",
    start="pnr",
    outcomes=["alley_oop"],
    defense="man",
    environment="arena",
)
print("Events:", [(e["frame"], e["type"], e.get("attrs", {}).get("kind")) for e in sim["events"]])

# 2. Full rendered clip + multi-task training labels
cfg = ClipConfig(
    seed=7,
    duration=6.0,
    fps=24.0,
    court="nba",
    start="halfcourt",
    outcomes=["dunk", "steal_pass"],
    camera="broadcast_main",
    environment="arena",
    renderer="cycles",
    quality="default",      # 1280x720 @ 20 spp
)
clip_dir = generate_clip(cfg, "out/python_clip")

# 3. Read exported 3D ground truth and canonical 2D/3D frame records
gt = np.load(f"{clip_dir}/gt.npz")          # joints: (T, 13, 29, 3), ball_pos: (T, 3), cam_K: (T, 3, 3)
with open(f"{clip_dir}/labels/master.jsonl") as f:
    first_frame = json.loads(next(f))
```

### Key CLI Options & Quality Presets

| Flag | Values / Default | Description |
| :--- | :--- | :--- |
| `--quality` | `preview` (`640×360`, 8 spp)<br/>`draft` (`960×540`, 12 spp, *default*)<br/>`default` (`1280×720`, 20 spp)<br/>`high` (`1920×1080`, 48 spp) | Base resolution, sample count, bounce depth, and motion-blur defaults (override individually with `--width`, `--height`, `--samples`, `--motion-blur`). |
| `--renderer` | `cycles` (*default*) \| `eevee` | Path-traced Cycles or rasterized/ray-assisted EEVEE. Both support full label exports. |
| `--court` | `nba` \| `wnba` \| `ncaa` \| `fiba` | Rulebook court geometry & shot clock (random if omitted). |
| `--env` | `arena` \| `gym` \| `practice` \| `outdoor` | Surrounding 3D venue architecture, lighting, and crowd density. |
| `--defense` | `man` \| `zone_23` (`zone`) \| `zone_32` \| `press` | Defensive alignment, PnR coverage (`drop`/`switch`/`hedge`), or full-court pressure. |
| `--camera` / `--cameras` | `broadcast_main`, `broadcast_left`, `broadcast_right`, `broadcast_opposite`, `tactical_wide`, `baseline_low`, `corner_high`, …, `director` | Single camera rig, automated `director` cuts, or comma-separated multi-view list. |
| `--pace` / `--scenario-share` | `1.5` / `0.2` (*defaults*) | Event density (`1.0` ≈ real NBA pace) and share of random-start clips routed to game-phase scenarios (`0.0`–`0.05` recommended for 30s live-play clips). |
| `--formats` | `coco,yolo,mot,tracknet,events,ava,court,crops,play_by_play` | Subset of annotation exporters to write into `labels/`. |
| `--tasks` | `detect,pose,seg,track,ball,court,events,action,reid,video,all` | *(bulk)* High-level ML task presets that resolve automatically to required `--formats`. |
| `--env-mix` / `--camera-mix` / `--event-mix` | `key=weight,...` | *(bulk)* Deterministic stratified quotas for venues, cameras, guaranteed rare events, courts (`--court-mix`), and defenses (`--defense-mix`). |
| `--splits` / `--split-ratios` | `train=0:3600,val=100000:450,...` \| `train=0.8,val=0.1,test=0.1` | *(bulk)* Explicit disjoint `seed0:count` split ranges or automatic ratio-based disjoint seed blocks. |
| `--shard-size` / `--hf-export` | `int` (*default* `100`) / flag | *(bulk)* Clips per COCO/YOLO/HF shard and Hugging Face Hub Hybrid export (`<out>/hf/`: Parquet/JSONL index, sharded MP4s, tarred annotation & optional mask shards). |
| `--phase` / `--worker-slice` | `all\|prepare\|cpu-build\|render\|finish` / `k/N` | Decoupled CPU/GPU execution stage and multi-machine deterministic slice assignment (`i % N == k`). |
| `--no-id-pass` | flag | Skip Blender Workbench ID pass and pixel masks (~30% lower GPU cost; retains ray-cast pose, boxes, tracks, ball, court KPs, events, and AVA). |
| `--prune-intermediates` / `--drop-frames` | flags | Delete `frames_id/`, `assets/`, `scene.blend`, logs (default ON in `bulk`) and optionally `frames/rgb_*.jpg` after `video.mp4` + labels are written. |
| `--video-only` | flag | Render RGB + MP4 + `gt.npz` + `scene.json` only (skips ID pass, ray casts, and `labels/`). |
| `--lens-distortion` | flag | Apply seeded radial lens distortion (`k1, k2`) to RGB and masks with exported `dist_coeffs`. |
| `--gpus` / `--workers` | `auto` \| `0,1,2,3`, `int` | Distribute batch/bulk clips across local multi-GPU worker processes (defaults to GPU count or `1`). |

---

## Scenarios, Plays & Outcomes

![12-Scenario Montage](docs/media/scenario_montage.jpg)

### All 38 `--start` Modes

| Category | `--start` Names | What It Stages |
| :--- | :--- | :--- |
| **Core Basketball Starts** | `halfcourt`, `jump_ball`, `inbound`, `transition`, `free_throw` | Standard set offense, center-circle toss, sideline/baseline throw-in, fast break, or free-throw routine. |
| **Game Phases (`scenarios.py`)** | `pregame_warmup`, `tipoff`, `timeout`, `break`, `period_end`, `game_end` | Shootaround drills, walk-on + opening tip, whistle to sideline huddles, halftime benches, `0:00` buzzer with red backboard LED, and postgame midcourt handshakes. |
| **Tactical Sets** | `pnr`, `dho`, `pindown`, `horns_split`, `post_iso`, `drive_kick`, `zone_offense`, `fullcourt_press` | Structured half-court & backcourt plays with screens, dribble handoffs, post double-teams, skip passes, and press breaks. |
| **Signature Motion Showcases** | `onehand_dunk`, `finger_roll`, `reverse_layup`, `euro_step`, `pump_fake_drive`, `spin_move`, `behind_back_drive` | Isolated guard/wing breakdowns and rim finishes with footwork and ball-protection mechanics. |
| **NBA Footage Recreations** | `stepback_three`, `running_bank`, `outlet_break` | Frame-studied recreations of NBA broadcast plays (see **[docs/nba-references.md](docs/nba-references.md)**). |
| **Officiating & Violations** | `buzzer_beater`, `toe_on_line`, `shot_clock_violation`, `goaltending`, `moving_screen`, `double_dribble`, `three_seconds`, `backcourt_violation`, `tov_charge` | Edge-case officiating scenarios with synchronized shot-clock/game-clock buzzers, rim swats, illegal screens, and referee hand signals. |

### All 23 Possession `--outcomes`

Force an exact sequence of outcomes with `--outcomes dunk,steal_pass,and_one` or adjust sampling probabilities with `--weights '{"alley_oop": 0.4}'`:

* **Perimeter & Mid-Range**: `make_jumper`, `miss_jumper`, `make_three`, `miss_three`
* **Rim, Paint & Post**: `make_layup`, `miss_layup`, `make_floater`, `miss_floater`, `make_hook`, `dunk`, `alley_oop`, `putback`
* **Defense & Stops**: `block`, `steal_pass` (interception), `steal_dribble` (live on-ball strip), `deflection`
* **Turnovers & Violations**: `tov_bad_pass_oob`, `tov_travel` (tracked pivot + step count), `tov_charge`, `tov_step_out`
* **Fouls & Bonus**: `foul_shooting`, `foul_reach`, `and_one` (made basket through contact + awarded free throw)

---

## Training Models with Sim2Rim Labels

Runnable, L4-verified training scripts for [`nyamkhuu/sim2rim-hoops-10h-720p`](https://huggingface.co/datasets/nyamkhuu/sim2rim-hoops-10h-720p) (or locally generated clips) live in [`examples/`](examples/README.md):

```bash
# 1. Sync environment + training deps and materialize a subset (frames + annotations + pixel masks)
uv sync --extra hf && uv pip install pyyaml torch torchvision ultralytics
uv run python examples/prepare_hf_subset.py \
  --repo nyamkhuu/sim2rim-hoops-10h-720p \
  --out ./sim2rim_data --splits train val --max-clips 4 --frame-stride 1 --only-with-masks

# 2. Train Ultralytics YOLO11 (detect / 17-KP pose / 33-KP court)
uv run python examples/train_yolo.py --data ./sim2rim_data --task detect --epochs 20
uv run python examples/train_yolo.py --data ./sim2rim_data --task pose   --epochs 30
uv run python examples/train_yolo.py --data ./sim2rim_data --task court  --epochs 30

# 3. Train PyTorch Mask R-CNN (instance masks) & DeepLabV3 (court lines)
uv run python examples/train_segmentation.py --data ./sim2rim_data --mode instance    --epochs 10
uv run python examples/train_segmentation.py --data ./sim2rim_data --mode court_lines --epochs 15

# 4. Train TrackNetLite 3-frame ball detector, AVA / R3D-18 action spotting, and 2D->3D pose lifter
uv run python examples/train_tracknet.py        --data ./sim2rim_data --epochs 20
uv run python examples/train_action_spotting.py --data ./sim2rim_data --mode ava    --epochs 15
uv run python examples/train_action_spotting.py --data ./sim2rim_data --mode events --epochs 15
uv run python examples/train_pose3d_lift.py     --data ./sim2rim_data --epochs 15
```

See [`examples/README.md`](examples/README.md) for full details and verified smoke-test metrics on NVIDIA L4.

---

## Rendering Performance & Benchmarks

**Measured single-GPU throughput on NVIDIA A10G (`1280×720`, 13 skinned humans, moving broadcast camera):**

| Renderer | Samples | Motion Blur | Seconds / Frame | Throughput (fps) |
| :--- | ---: | :---: | ---: | ---: |
| **EEVEE** (Vulkan GPU) | 1 | off | `0.120 s` | **8.33 fps** |
| **EEVEE** (Vulkan GPU) | 2 | off | `0.146 s` | **6.85 fps** |
| **EEVEE** (Vulkan GPU) | 8 | on | `0.334 s` | **2.99 fps** |
| **Cycles** (OptiX GPU + OIDN) | 12 | on | `1.398 s` | **0.72 fps** |
| **Cycles** (OptiX GPU + OIDN) | 20 | on | `1.622 s` | **0.62 fps** |

> **Hardware tip:** For Cycles path tracing, prefer GPUs with hardware ray-tracing (RT) cores (e.g., RTX / L4 / A10 / L40S)—datacenter GPUs without RT cores (`A100` / `H100`) render Blender Cycles ~8× slower. End-to-end 720p timings after the photorealism, Geometry-Nodes crowd, and render-optimization passes (`1.10 s/frame` Cycles OptiX / `0.14 s/frame` EEVEE Vulkan on A10G) are recorded in [`docs/full_clip_benchmark.json`](docs/full_clip_benchmark.json).

---

## Testing, Tools & Documentation

### Verification & Developer Utilities

```bash
# Run the full test suite (physics, biomechanics, tactics, officiating, geometry, export & pipeline)
uv run python -m unittest discover -s tests -p "test_*.py" -v

# End-to-end 1-frame Blender smoke test + label/COCO/YOLO/MOT/TrackNet verifier
uv run python tests/smoke_render.py out/smoke
uv run sim2rim verify out/smoke
```

| Tool | Purpose |
| :--- | :--- |
| [`tests/`](tests/) | Automated `unittest` suites covering shot arcs, `1.0g` dribbles, hand-ball contact, foot skating, tactics, officiating, crowd/garment geometry, and dataset exports. |
| [`tools/build_scenario_gallery.py`](tools/build_scenario_gallery.py) | Deterministic candidate search, local Blender render, verification, and README builder for all 37 scenario clips. |
| [`tools/verify_labels.py`](tools/verify_labels.py) | Thin CLI wrapper around `sim2rim.export.verify.verify_clip` (also `python -m sim2rim verify`). |
| [`tools/lookdev.py`](tools/lookdev.py) | Rapid still-frame or full-clip visual look-development contact sheets across pinned scenes. |
| [`tools/topdown.py`](tools/topdown.py) & [`tools/sweep.py`](tools/sweep.py) | Blender-free 2D top-down/side debug animation and exhaustive `starts × outcomes` engine consistency sweep. |
| [`tools/pose_gallery.py`](tools/pose_gallery.py) & [`tools/portrait.py`](tools/portrait.py) | Renders action contact sheets and close-up kit/face inspection portraits on skinned MakeHuman rigs. |

### Documentation Index

* **[docs/LABELS.md](docs/LABELS.md)** — Complete specification of `master.jsonl`, coordinate frames, occlusion/visibility definitions, and all downstream export schemas.
* **[World timeline](docs/WORLD_TIMELINE.md)** — How `world.npz` shares poses and track IDs across cameras, which labels depend on the view and how to reuse cached stages.
* **[Detector validation](docs/detector-validation.md)** — Pretrained pose, court and ball benchmarks. The [player detection pilot](docs/detector-validation.md#7-transfer-to-held-out-broadcasts) compares synthetic, real and mixed training on 24 frames from three broadcasts. Low precision and the small sample limit conclusions about transfer.
* **[docs/nba-references.md](docs/nba-references.md)** — Frame-by-frame biomechanical comparison against NBA broadcast footage (`stepback_three`, `running_bank`, `outlet_break`).
* **[docs/COLAB.md](docs/COLAB.md)** — Rendering on Google Colab GPUs: setup script, EEVEE driver fix, workers per GPU, and where render time goes.
* **[docs/ASSETS.md](docs/ASSETS.md)** — Provenance and full licensing table for every third-party tool, HDRI, MakeHuman pack, and CMU motion-capture clip.
* **[docs/research.md](docs/research.md)** — Survey of basketball video analytics tasks and standard dataset formats behind `sim2rim`'s design.
* **[Fixed-clock replay](docs/FIXED_REPLAY.md)** — Record a possession at 120 Hz and inspect its movements and contacts in an offline 3D viewer.
* **[Full-body motion catalog](docs/MOTION_CATALOG.md)** — Standalone 120 Hz movement library, video references, coverage and rebuild instructions.

### Design Notes & Current Limitations

* **Unlabelled Background Crowd**: Spectators, bench players, and coaches are unlabelled background meshes (`0` in instance masks; sideline bench/staff bounding boxes are provided in `master.jsonl: ignore_regions[]` so detectors trained on real data will not be penalized on them).
* **Pace Compression**: Default `--pace 1.5` increases event frequency for short training clips (~1.2 decisive events per 8 s vs. ~0.5 at `--pace 1.0`). Use `--pace 1.0` when training temporal event-density priors.
* **Train / Val Splitting**: `sim2rim dataset` merges all clips into one flat split (split at the **clip level** to avoid frame leakage). For multi-hour training sets, prefer `sim2rim bulk`, which automatically assigns disjoint clip-level `train`/`val`/`test` seed ranges (`--splits` / `--split-ratios`) and writes sharded per-split exports.
* **Simplified Micro-Contact**: While shots, passes, blocks, strips, dribbles, and catches enforce hand-surface proximity and dead-ball loose balls repel from player torsos, full soft-body cloth dynamics and individual hair-strand physics are not simulated.

### License & Third-Party Acknowledgements

* **Source Code — [MIT License](LICENSE)**: All `sim2rim` source code in this repository is licensed under the MIT License (Copyright © 2026 Nyamkhuu Demberelsuren).
* **Runtime & Docker Container Components (GPL-3.0)**: Rendering uses **Blender 5.3** (**GPL-3.0-or-later**) and optional body baking uses **MPFB 2.0.18** (**GPL-3.0-or-later** extension code; **CC0** base mesh/rig/targets). Neither is committed to this Git repository; both are downloaded by `tools/mpfb/setup.sh` or bundled into the prebuilt Docker image (`ghcr.io/d-nyamkhuu/sim2rim-blender:5.3.0`, OCI license `MIT AND GPL-3.0-or-later AND CC0-1.0`). Anyone redistributing that container image must honor the GPL-3.0 terms for the bundled Blender and MPFB components.
* **Human Assets & HDRIs (CC0-1.0)**: MakeHuman base meshes, macro targets, hair, skin, and shoe packs come from **MakeHuman Community** (**CC0**); environment lighting panoramas come from **Poly Haven** (**CC0**). All courts, team names, logos, jerseys, and sponsor boards are procedurally generated and fictional.
* **Motion Capture (CMU Graphics Lab)**: The locomotion and basketball arm-action curves in `assets/mocap/` were obtained from [mocap.cs.cmu.edu](http://mocap.cs.cmu.edu). The database was created with funding from **NSF EIA-0196217**. Per CMU terms, the data is free for all uses including commercial products, but may not be resold directly as standalone motion-capture data. See **[docs/ASSETS.md](docs/ASSETS.md)** for full asset-by-asset provenance.
