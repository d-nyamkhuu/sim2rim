# Sim2Rim 10-Hour 720p @ 30 fps Dataset Production Plan

End-to-end production plan for generating a **10.0-hour, 1280×720 @ 30 fps** synthetic basketball CV dataset (**930 unique 30s plays → 1,200 MP4 clips → 1,080,000 frames**) using:

- **CPU-only GCP Spot VM** (`c3-standard-32` / `n2d-standard-32` in `us-central1`) for `prepare`, `cpu-build`, `finish`, and `--hf-export`
- **GCS Standard Bucket** (`us-central1`) for clip-tarred cross-machine handoff
- **Google Colab L4 GPU(s)** strictly for `--phase render` (sliced across sessions with `--worker-slice k/N`, **`--workers 4` for EEVEE / `--workers 5` for Cycles**)
- **Hugging Face Hub** (`hf/` Hybrid Parquet + sharded MP4 + `.tar.gz` annotations + optional `.tar` masks) for publication

### Built-In Optimizations Used by This Plan *(Measured on Colab L4 + Blender 5.3)*

- **GPU (EEVEE):** `build_lights()` caps shadow-casting overhead area lights in `arena`/`gym` to **4 symmetric key lights** (1.50× faster, identical lighting energy); `setup_render()` sets `shadow_step_count=2`, `shadow_resolution_scale=0.35/0.5`, `shadow_pool_size="256"`, `gi_diffuse_bounces=1`, `volumetric_samples=16`, and for `default` raytracing uses `resolution_scale="4"`, `trace_max_roughness=0.25`, `use_backface_hit=False` (**2.00× faster** glossy reflections). Running **`--workers 4`** saturates the L4 at **91% GPU / 8.2 GB VRAM** (`3.60 fps` arena, `~4.1 fps` venue mix; motion blur adds only ~2% at 4 workers!).
- **GPU (Cycles):** OptiX + GPU OIDN (`FAST` prefilter, `adaptive_threshold=0.04`) with `use_light_tree=False` in arenas, scaled to **`--workers 5`** on L4 (**79% GPU / 10.9 GB VRAM**, **`2.67 fps` arena**, `~3.0 fps` venue mix).
- **CPU (`cpu-build`):** Hand-local single-pass skinning in `rig_pose._clear_ball` + direct quaternion SLERP in `_steady_rotation` (**1.37× faster** `build_people`: `78s → 57s` per 900f clip), plus AABB-culled per-object `BVHTree` raycasting (`_SceneRayBVH`) and single-pass multiview `label_pass_views` (**1.13×** single-view / **1.98×** 4-camera multiview `label_pass` with 100.00% `kp_vis` match vs `scene.ray_cast`).

---

## 1. Dataset Recipe Mixture (4 Disjoint Sub-Recipes)

All recipes share: `--duration 30 --fps 30 --width 1280 --height 720 --pace 1.0 --scenario-share 0.0 --drop-frames --hf-export --shard-size 100`.

| Recipe | Share | Unique 30s Plays | Views / Play | Total MP4s (Hours) | Renderer & Quality | ID Pass / Masks | L4 Workers | Splits (`train / val / test` plays) | Seed Ranges (`train / val / test`) |
| :--- | :---: | ---: | :---: | ---: | :--- | :---: | :---: | :---: | :--- |
| **A. `sv_eevee_draft`** *(main backbone)* | 50% | 600 | 1 | **600 (5.0 h)** | EEVEE `draft` (12 spp) | `--no-id-pass` | `4` | `480 / 60 / 60` | `10000` / `110000` / `210000` |
| **B. `mv_eevee_draft`** *(4-cam sync)* | 30% | 90 | 4 | **360 (3.0 h)** | EEVEE `draft` (12 spp) | `--no-id-pass` | `4` | `72 / 9 / 9` | `20000` / `120000` / `220000` |
| **C. `sv_eevee_glossy`** *(reflections + seg)* | 10% | 120 | 1 | **120 (1.0 h)** | EEVEE `default` (20 spp + RT) | **ON** (`seg` masks) | `4` | `96 / 12 / 12` | `30000` / `130000` / `230000` |
| **D. `sv_cycles_photo`** *(photorealistic + seg)* | 10% | 120 | 1 | **120 (1.0 h)** | Cycles `draft` (12 spp OptiX) | **ON** (`seg` masks) | `5` | `84 / 18 / 18` | `40000` / `140000` / `240000` |
| **Total** | **100%** | **930** *(7.75h unique)* | — | **1,200 (10.0 h)** | 90% EEVEE / 10% Cycles | 20% exact masks | `4–5` | **948 / 126 / 126 views** (79 / 10.5 / 10.5%) | Disjoint |

### Stratification Settings

- **Why 30 fps @ 1280×720:** Matches native YouTube/NBA broadcast framerate (29.97/30p; 60p videos subsample cleanly 2:1) while preserving crisp jersey numbers, basketball visibility, and court markings for MOT, TrackNet, pose, and court-keypoint models.
- **Why `--quality draft --width 1280 --height 720` for A & B:** Keeps true native 720p pixels at 12 EEVEE samples without EEVEE screen-space raytracing overhead, while Recipe C adds glossy raytraced hardwood reflections + pixel-exact segmentation masks and Recipe D adds photorealistic OptiX path-traced lighting/glass/shadows.
- **Camera distributions:**
  - **A (`sv_eevee_draft`):** `broadcast_main=0.45,broadcast_left=0.18,broadcast_right=0.18,broadcast_opposite=0.12,broadcast_high=0.07`
  - **B (`mv_eevee_draft`):** `--cameras broadcast_left,broadcast_main,broadcast_right,broadcast_opposite` (synchronized 4-camera multiview)
  - **C (`sv_eevee_glossy`):** `broadcast_main=0.50,broadcast_left=0.20,broadcast_right=0.20,broadcast_opposite=0.10`
  - **D (`sv_cycles_photo`):** `broadcast_main=0.50,broadcast_left=0.15,broadcast_right=0.15,broadcast_opposite=0.10,baseline_low=0.05,courtside_handheld=0.05`
- **Venue mix (`--env-mix`):**
  - **A, B, D:** `arena=0.60,gym=0.25,outdoor=0.15`
  - **C:** `arena=0.75,gym=0.25` (indoor glossy hardwood where raytraced reflections matter most)
- **Courts & Events:**
  - `--court-mix nba=0.70,ncaa=0.15,fiba=0.15`
  - `--event-mix dunk=0.08,block=0.08,steal=0.08,make_three=0.12` (36% rare-event boosted, 64% natural game flow)
- **Tasks:**
  - **A, B:** `--tasks detect,pose,track,court,events,action`
  - **C, D:** `--tasks detect,pose,seg,track,court,events,action`

---

## 2. Data Sizes & GCS Bucket Layout

Always tar each clip directory (`clip_XXXXXXX.tar`) before uploading/downloading to GCS so ~1M raw frame files become 930 objects (< $0.01 in GCS Class A/B API fees instead of ~$8–$9).

```text
gs://<BUCKET>/hoops_10h_720p/
├── assets.tar                             # Shared assets/ referenced by portable scene.json (~0.2–0.5 GB)
├── cpu_ready/<recipe>/
│   ├── bulk_spec.json
│   ├── manifest.jsonl
│   └── clips/<split>/clip_XXXXXXX.tar     # scene.blend (~85 MB @ 900f) + gt.npz + scene.json + render_labels.json
└── rendered/<recipe>/
    └── clips/<split>/clip_XXXXXXX.tar     # frames/ (+ frames_id/ for C) + _RENDERED.json + gt.npz + scene.json (scene.blend pruned!)
```

| Stage | Contents | Volume | Peak Retention |
| :--- | :--- | ---: | :--- |
| **`cpu_ready/`** | 930 compressed `scene.blend` (~85 MB ea @ 900f) + `gt.npz` + `render_labels.json` | **~85 GB** | Delete per clip once rendered |
| **`rendered/`** | `frames/rgb_*.jpg` (~80–120 KB/f @ 720p) + Recipes C & D `frames_id/` (~5.0 GB) | **~103 GB total** *(~15–20 GB peak if rolled in batches)* | Delete after Step 3 `finish` |
| **Final `hf/`** | 1,200 720p MP4s (~24 GB) + `annotations/*.tar.gz` (~28 GB) + Recipes C & D `masks/*.tar` (~5.0 GB) + Parquet | **~57.5 GB** | Uploaded to Hugging Face Hub |

---

## 3. Execution Order & Runbook

### Step 0 — Canary Gate (~5 min, < $0.10)

Before starting the full 930-clip CPU build, verify 1 short clip from **Recipe B** (4-cam multiview) and 1 from **Recipe D** (Cycles `draft` 720p) end-to-end across `prepare → cpu-build → render → finish` and run `sim2rim verify`:

```bash
sim2rim generate --out /content/canary_cycles_photo --seed 99902 \
  --duration 3 --fps 30 --width 1280 --height 720 --pace 1.0 --scenario-share 0.0 \
  --renderer cycles --quality draft --no-id-pass --env arena --camera broadcast_main --no-overlay
sim2rim verify /content/canary_cycles_photo
```

---

### Step 1 — CPU `prepare` + `cpu-build` on GCP Spot VM (~5.5–6.5h wall-clock)

Provision **1× `c3-standard-32` Spot VM** (`32 vCPU, 128 GB RAM, 300 GB pd-balanced`, `us-central1`, CPU-only — no GPU required).

```bash
export BUCKET=gs://<YOUR-BUCKET>/hoops_10h_720p
export WORK=/mnt/work
mkdir -p "$WORK"

# 1. One-time pre-bake of quantized MakeHuman body variants on CPU (~5 min)
sim2rim prebake-humans

# 2. Recipe A: sv_eevee_draft (600 plays = 5.0h)
sim2rim bulk --out "$WORK/sv_eevee_draft" \
  --splits train=10000:480,val=110000:60,test=210000:60 \
  --duration 30 --fps 30 --width 1280 --height 720 --pace 1.0 --scenario-share 0.0 \
  --renderer eevee --quality draft --no-id-pass \
  --camera-mix broadcast_main=0.45,broadcast_left=0.18,broadcast_right=0.18,broadcast_opposite=0.12,broadcast_high=0.07 \
  --env-mix arena=0.60,gym=0.25,outdoor=0.15 --court-mix nba=0.70,ncaa=0.15,fiba=0.15 \
  --event-mix dunk=0.08,block=0.08,steal=0.08,make_three=0.12 \
  --tasks detect,pose,track,court,events,action --hf-export --drop-frames --shard-size 100 \
  --phase prepare --workers 24
sim2rim bulk --out "$WORK/sv_eevee_draft" --spec "$WORK/sv_eevee_draft/bulk_spec.json" \
  --phase cpu-build --workers 16

# 3. Recipe B: mv_eevee_draft (90 plays x 4 cameras = 360 views = 3.0h)
sim2rim bulk --out "$WORK/mv_eevee_draft" \
  --splits train=20000:72,val=120000:9,test=220000:9 \
  --duration 30 --fps 30 --width 1280 --height 720 --pace 1.0 --scenario-share 0.0 \
  --renderer eevee --quality draft --no-id-pass \
  --cameras broadcast_left,broadcast_main,broadcast_right,broadcast_opposite \
  --env-mix arena=0.60,gym=0.25,outdoor=0.15 --court-mix nba=0.70,ncaa=0.15,fiba=0.15 \
  --event-mix dunk=0.08,block=0.08,steal=0.08,make_three=0.12 \
  --tasks detect,pose,track,court,events,action --hf-export --drop-frames --shard-size 100 \
  --phase prepare --workers 24
sim2rim bulk --out "$WORK/mv_eevee_draft" --spec "$WORK/mv_eevee_draft/bulk_spec.json" \
  --phase cpu-build --workers 16

# 4. Recipe C: sv_eevee_glossy (120 plays = 1.0h, raytraced reflections + ID masks)
sim2rim bulk --out "$WORK/sv_eevee_glossy" \
  --splits train=30000:96,val=130000:12,test=230000:12 \
  --duration 30 --fps 30 --width 1280 --height 720 --pace 1.0 --scenario-share 0.0 \
  --renderer eevee --quality default \
  --camera-mix broadcast_main=0.50,broadcast_left=0.20,broadcast_right=0.20,broadcast_opposite=0.10 \
  --env-mix arena=0.75,gym=0.25 --court-mix nba=0.70,ncaa=0.15,fiba=0.15 \
  --event-mix dunk=0.08,block=0.08,steal=0.08,make_three=0.12 \
  --tasks detect,pose,seg,track,court,events,action --hf-export --drop-frames --shard-size 100 \
  --phase prepare --workers 24
sim2rim bulk --out "$WORK/sv_eevee_glossy" --spec "$WORK/sv_eevee_glossy/bulk_spec.json" \
  --phase cpu-build --workers 16

# 5. Recipe D: sv_cycles_photo (120 plays = 1.0h, OptiX path-traced + ID masks)
sim2rim bulk --out "$WORK/sv_cycles_photo" \
  --splits train=40000:84,val=140000:18,test=240000:18 \
  --duration 30 --fps 30 --width 1280 --height 720 --pace 1.0 --scenario-share 0.0 \
  --renderer cycles --quality draft \
  --camera-mix broadcast_main=0.50,broadcast_left=0.15,broadcast_right=0.15,broadcast_opposite=0.10,baseline_low=0.05,courtside_handheld=0.05 \
  --env-mix arena=0.60,gym=0.25,outdoor=0.15 --court-mix nba=0.70,ncaa=0.15,fiba=0.15 \
  --event-mix dunk=0.08,block=0.08,steal=0.08,make_three=0.12 \
  --tasks detect,pose,seg,track,court,events,action --hf-export --drop-frames --shard-size 100 \
  --phase prepare --workers 24
sim2rim bulk --out "$WORK/sv_cycles_photo" --spec "$WORK/sv_cycles_photo/bulk_spec.json" \
  --phase cpu-build --workers 16
```

Tar each completed clip and push to GCS (same-region `us-central1` transfer = `$0.00/GB`):

```bash
tar cf - assets | gcloud storage cp - "$BUCKET/assets.tar"
for rec in mv_eevee_draft sv_eevee_glossy sv_cycles_photo sv_eevee_draft; do
  gcloud storage cp "$WORK/$rec/bulk_spec.json" "$WORK/$rec/manifest.jsonl" "$BUCKET/cpu_ready/$rec/"
  for cdir in "$WORK/$rec"/clips/*/*; do
    rel="${cdir#$WORK/$rec/}"
    tar cf - -C "$WORK/$rec" "$rel" | gcloud storage cp - "$BUCKET/cpu_ready/$rec/$rel.tar"
  done
done
```

**Stop / delete the Spot VM** immediately after upload completes.

---

### Step 2 — GPU `render` on Colab L4 (~19–21h on 4× L4, or ~39–42h on 2× L4)

Recommended GPU render order: **B (`mv_eevee_draft`) → C (`sv_eevee_glossy`) → D (`sv_cycles_photo`) → A (`sv_eevee_draft`)** so multiview, segmentation, and Cycles subsets finish first and can be validated/used early.

On each Colab L4 session `k` out of `N` (e.g. `SLICE=0/4` .. `3/4`):

1. Pull `bulk_spec.json`, `manifest.jsonl`, and `assets.tar` once per session.
2. Process clips in **rolling batches of 20–30 clips** belonging to `SLICE` (skips any clip already present in `$BUCKET/rendered/$REC/`):
   - Pull batch of clip tars from `$BUCKET/cpu_ready/$REC/` and extract into `/content/work/$REC/`.
   - Run GPU render with optimal measured L4 concurrency (**`--workers 4` for EEVEE**, **`--workers 5` for Cycles**):
     ```bash
     # EEVEE recipes (A, B, C): --workers 4 (91% L4 GPU util, ~8.2 GB VRAM)
     sim2rim bulk --out "/content/work/$REC" --spec "/content/work/$REC/bulk_spec.json" \
       --phase render --gpus 0 --workers 4 --worker-slice "$SLICE"

     # Cycles recipe (D): --workers 5 (79% L4 GPU util, ~10.9 GB VRAM)
     sim2rim bulk --out "/content/work/sv_cycles_photo" --spec "/content/work/sv_cycles_photo/bulk_spec.json" \
       --phase render --gpus 0 --workers 5 --worker-slice "$SLICE"
     ```
   - Remove `scene.blend` from each rendered clip locally, tar each clip, and push to `$BUCKET/rendered/$REC/$rel.tar`.
   - Delete the local batch before pulling the next batch (keeps Colab local disk < 30 GB).
3. **Stop all Colab L4 sessions** as soon as rendering completes (`colab sessions` = 0).

---

### Step 3 — CPU `finish`, QA Verification & HF Export on GCP Spot VM (~1–1.5h wall-clock)

Start **1× `c3-standard-32` Spot VM** (`us-central1`, 300 GB `pd-balanced`):

```bash
export BUCKET=gs://<YOUR-BUCKET>/hoops_10h_720p
export WORK=/mnt/work
mkdir -p "$WORK"

for rec in mv_eevee_draft sv_eevee_glossy sv_cycles_photo sv_eevee_draft; do
  mkdir -p "$WORK/$rec"
  gcloud storage cp "$BUCKET/cpu_ready/$rec/bulk_spec.json" "$BUCKET/cpu_ready/$rec/manifest.jsonl" "$WORK/$rec/"
  gcloud storage cp -r "$BUCKET/rendered/$rec/clips" "$WORK/$rec/tars/"
  find "$WORK/$rec/tars" -name '*.tar' -print0 | xargs -0 -P 16 -I{} tar xf {} -C "$WORK/$rec"
  rm -rf "$WORK/$rec/tars"

  sim2rim bulk --out "$WORK/$rec" --spec "$WORK/$rec/bulk_spec.json" \
    --phase finish --workers 24 --hf-export --drop-frames
done

# Stratified QA check (verify 5 clips per recipe across arena/gym/outdoor)
for rec in mv_eevee_draft sv_eevee_glossy sv_cycles_photo sv_eevee_draft; do
  for v in $(find "$WORK/$rec/clips" -name "video.mp4" | head -n 5); do
    sim2rim verify --no-redraw "$(dirname "$v")"
  done
done
```

*(Optional)* Combine all 4 `hf/` outputs into one unified Hugging Face dataset repository (either 4 named configs in `README.md`, or one unified `export_hf_dataset()` call over the concatenated `manifest.jsonl` rows — seed ranges are disjoint so `clip_id`s never collide).

---

### Step 4 — Publish to Hugging Face Hub & Tear Down (~30 min)

Publish `$WORK/hf` to your Hugging Face dataset repository (e.g. via `huggingface_hub`'s `HfApi.upload_folder` or the Hub web interface; use Standard Network Tier on GCP VMs for `$0.085/GB` egress, or `$0` egress from Colab), then smoke-test loading from the Hub:

```bash
python3 -c 'from datasets import load_dataset; ds = load_dataset("<your-org>/sim2rim-hoops-10h-720p", split="train"); print(len(ds), ds[0])'
```

Teardown checklist:
1. Delete the GCP Spot CPU VM + scratch persistent disk.
2. Confirm `colab sessions` reports 0 active sessions.
3. Delete temporary `cpu_ready/` and `rendered/` folders in GCS (keeping only optional archival backup).

---

## 4. Measured Time & Cost Estimate *(Post-Optimization)*

| Line Item | Resource & Measured Throughput | Time / Volume | Est. Cost |
| :--- | :--- | :--- | ---: |
| **Step 1 + 3: Spot GCP CPU VM** | `c3-standard-32` Spot (`us-central1`, ~$0.65/hr) + 300 GB PD | ~7.0–8.0 VM hrs | **~$5–$6** |
| **Step 2: Colab L4 — Recipe A** (`sv_eevee_draft`, 540k f) | `--workers 4` (~244 ms/f avg = `4.1 fps`) | ~37–39 L4 hrs (~190 CU) | **~$19–$20** |
| **Step 2: Colab L4 — Recipe B** (`mv_eevee_draft`, 324k f) | `--workers 4` (~240 ms/f avg = `4.2 fps`) | ~21–23 L4 hrs (~110 CU) | **~$11–$12** |
| **Step 2: Colab L4 — Recipe C** (`sv_eevee_glossy` + ID, 108k f) | `--workers 4` (~320 ms/f avg = `3.1 fps`) | ~9–11 L4 hrs (~50 CU) | **~$5–$6** |
| **Step 2: Colab L4 — Recipe D** (`sv_cycles_photo` + ID, 108k f) | `--workers 5` (~385 ms/f avg = `2.6 fps`) | ~11.5–12.5 L4 hrs (~60 CU) | **~$6–$7** |
| **GCS Bucket Storage + Colab Transfer** | `us-central1` Standard (~150 GB peak, clip-tarred) | 1–2 weeks + ~85 GB transfer | **~$1–$4** |
| **Hugging Face Hub Upload** | GCP Standard Tier egress (~55 GB @ $0.085/GB) | ~20–30 min | **~$4.70** *(or $0 from Colab)* |
| **Grand Total (All-In)** | **~77–84 L4 hrs (~400 CU) + ~7.5h Spot CPU** | **~1.2 days wall-clock (4× L4)** | **~$50–$58** |

### Wall-Clock Schedule Summary
- **4× Colab L4 in parallel:** ~6h Spot CPU build + ~19–21h GPU render + ~1.5h Spot CPU finish/upload ≈ **~27–29 hours total (~1.2 days)**.
- **2× Colab L4 in parallel:** ~6h Spot CPU build + ~39–42h GPU render + ~1.5h Spot CPU finish/upload ≈ **~47–50 hours total (~2 days)**.

### Alternative: 100% Photorealistic Cycles 720p Option
Because Cycles `draft` 720p (12 spp OptiX + GPU OIDN `FAST`) runs at **~`330 ms/f` (`3.0 fps`) at `--workers 5` on L4**, rendering **all 10 hours in Cycles** now takes only **~99 L4 hours (~500 CU ≈ ~$50 GPU, ~$58–$65 all-in)** — only ~$10 more than the EEVEE/Cycles hybrid!

---

## 5. Extending the Dataset Without Overlap (Seed Partitioning)

Every clip in `sim2rim` is deterministically derived from its integer `seed` via `np.random.SeedSequence([seed, tag])` (`sim2rim/core/rng.py`), and `--require-event` retries hash `[seed, attempt, 3917]` (`sim2rim/sim/runner.py`) so adjacent seeds never collide. Generating additional non-overlapping videos therefore only requires **disjoint integer seed ranges**:

- **Reserved v1 seed blocks (this 10-hour plan):**
  - `train`: `10,000–49,999`
  - `val`: `110,000–149,999`
  - `test`: `210,000–249,999`
  - Exact seeds are also recorded in the `seed` column of `hf/data/{split}.parquet` (`used_seeds = set(ds["seed"])`).
- **Coordinated v2+ expansion:** Start at a new million-stride block via `--splits`:
  ```bash
  sim2rim bulk --out /mnt/work/hoops_v2 \
    --splits train=1000000:600,val=2000000:75,test=3000000:75 \
    --duration 30 --fps 30 --width 1280 --height 720 ...
  ```
- **Uncoordinated / third-party extensions:** Pick a unique namespace offset (e.g. `base = int(hashlib.blake2b(b"my-org-v1", digest_size=3).hexdigest(), 16) * 1000`, using `base` for `train`, `base + 100_000_000` for `val`, and `base + 200_000_000` for `test`).
- **Merging on Hugging Face Hub:** Disjoint seeds automatically yield unique `clip_id`s (`{split}_clip_{seed:07d}`) and MP4 filenames. Keep `val`/`test` seed blocks strictly separate from `train`, and either publish each expansion as its own HF config (`v1`, `v2`) or re-run `export_hf_dataset()` over the combined manifests so shard indices (`shard_0000`, `shard_0001`, …) stay unique.

