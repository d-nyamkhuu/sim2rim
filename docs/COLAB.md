# Rendering on Google Colab

sim2rim renders well on a Colab GPU VM (no Docker needed). All numbers below were measured on a Colab **L4**
(23 GB, 12 vCPU, 52 GB RAM, driver 580.82, Blender 5.3.0).

## 1. Pick the GPU

| GPU | Use it for |
| :--- | :--- |
| **L4** (recommended) | Best value: RT cores for Cycles OptiX, fast EEVEE via Vulkan, 12 vCPUs for the CPU-side work. |
| T4 | Works; slower and only 15 GB, so fewer concurrent clips. |
| A100 / H100 | Avoid for rendering: no RT cores, Cycles is ~8× slower than on RT-core GPUs. |

## 2. Set up the VM (once per session)

```bash
git clone https://github.com/d-nyamkhuu/sim2rim.git /content/repo && cd /content/repo
bash tools/colab/setup.sh        # Blender 5.3, deps in Blender's Python, MPFB, MakeHuman CC0 packs, NVIDIA EGL/Vulkan
```

The last line it prints should read `SIM2RIM_COLAB_OK 0.2.0 NVIDIA L4 VULKAN`.

**Why the script registers NVIDIA EGL/Vulkan:** Colab ships the NVIDIA GL/EGL libraries in `/usr/lib64-nvidia`
but does not register them, so Blender's EEVEE silently falls back to the `llvmpipe` software renderer and
sim2rim stops with `EEVEE needs a hardware graphics context on this worker; found llvmpipe`. Cycles (CUDA/OptiX)
works either way. If you set the VM up by hand, add the two ICD files exactly as `tools/colab/setup.sh` does.

## 3. Make it fast

| Tip | Effect (measured on the L4) |
| :--- | :--- |
| **Use optimal L4 concurrency**: `--workers 3` (all-in-one) or `--workers 4` EEVEE / `--workers 5` Cycles (`--phase render`) | All-in-one (`--phase all`): 1 worker leaves the GPU mostly idle (17 % util); **3 workers** doubles throughput (55 → 113 clips/h) before the 12 vCPUs saturate. In decoupled `--phase render` mode (`.blend` prebuilt on CPU), **`--workers 4`** saturates EEVEE 720p at **91 % GPU / 8.2 GB VRAM** (`3.60 fps` arena, `~4.1 fps` venue mix; motion blur adds only ~2 % at 4 workers), and **`--workers 5`** pushes Cycles 720p OptiX + GPU OIDN to **79 % GPU / 10.9 GB VRAM** (`2.67 fps` arena, `~3.0 fps` venue mix). |
| **Offload CPU stages with `--phase`** | Run `--phase prepare` and `--phase cpu-build` (compressed `scene.blend` + `BVHTree` labels) on a cheap CPU machine or locally, then run `--phase render` on the GPU VM (~1–1.5 s `.blend` load, zero CPU post-processing/export on GPU) and `--phase finish --hf-export` on CPU. Add `--no-id-pass` when pixel masks aren't needed to cut GPU time by another ~15–30 %. See [docs/DATASET_10H_PLAN.md](DATASET_10H_PLAN.md) for a full 10-hour 720p Spot CPU + GCS + Colab L4 runbook. |
| **EEVEE vs Cycles on L4 (720p)** | With 4-key-light EEVEE shadows and `--workers 4–5`, steady-state 720p throughput on 1× L4 is **~4.1 fps** (EEVEE `draft`, 12 spp), **~3.1 fps** (EEVEE `default`, 20 spp + RT), and **~3.0 fps** (Cycles `draft`, 12 spp OptiX + GPU OIDN `FAST`). Keep `denoising_prefilter="FAST"` on Cycles (disabling it introduces specular floor fireflies). |
| **Bring your own MakeHuman packs** | `files.makehumancommunity.org` sometimes serves at ~20 KB/s (an hour for the packs). Upload `assets/mh_packs/*.zip` from a previous session or Google Drive first; `setup.sh` verifies their sha256 and skips the download. |
| **Keep `assets/humans/` between sessions** | Each body variant is baked once with MPFB (tens of seconds) and cached there; copy the folder to Drive at the end and back at the start. |
| **Keep the session busy** | A VM with no Colab activity can be reclaimed mid-run; write outputs to Drive or copy them back as you go. |

## 4. Where the time goes (one clip)

600-frame 1080p EEVEE clip, one worker:

| Stage | Time | Device |
| :--- | :--- | :--- |
| Simulation + scene randomisation (host Python) | ~10 s | CPU |
| Blender scene build (bodies, hand poses, garments, crowd) | ~68 s (was ~110 s before the hand-pose skinning speedup); shorter clips build faster because hand poses are solved per frame. | CPU |
| ID pass (Workbench, flat instance colours) | ~0.25 s / frame | mostly CPU (per-frame rig evaluation) |
| RGB pass (EEVEE) | ~0.5 s / frame | GPU + CPU |
| Label ray casts (`SIM2RIM_SPLIT_LABELS`, parallel CPU process) | ~0.3 s / frame, overlaps the RGB/ID passes | CPU |
| Label export (COCO, YOLO, MOT, masks, …) | ~27 s, peak RAM 0.77 GB | CPU |

Because most of a clip is CPU-bound Blender work, concurrency (tip 1) is the lever that raises GPU utilisation.
