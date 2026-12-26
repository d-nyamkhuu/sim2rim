# Pretrained Detector Validation (Pose, Court Keypoints, and Ball)

Evaluation date: 2026-11-29. Hardware: Google Colab NVIDIA L4 (23 GB VRAM).

This report documents an end-to-end check of whether off-the-shelf pretrained basketball computer-vision models work on `sim2rim` renders across environments (`arena`, `gym`, `outdoor`), cameras, render engines (`cycles`, `eevee`), and resolutions (`540p`, `720p`, `1080p`), compared against three real NBA broadcast clips (`doncic`, `james`, `jokic`), followed by controlled root-cause ablations and simulator improvements.

---

## 1. Models Evaluated

| Task | Model / Checkpoint | Native Input | Schema / Classes | Real NBA Baseline (45 frames) |
| --- | --- | --- | --- | --- |
| **Player & Referee Pose** | `yolo26x-pose.pt` *(cross-checked with `yolo11x-pose.pt`)* | `imgsz=1280` & `640` | COCO-17 person keypoints | `94.2%–98.8%` recall at `bh ≥ 80 px`; native `bh_med = 175 px` (`24.2%` of 720p height), `box_conf = 0.757` |
| **Court Keypoints** | `AnzeZ/basketball-court-yolo11m-pose` (`best.pt`) | `imgsz=640` | Roboflow `basketball-court-detection-2` (33 landmarks) | `53.3%` frames det, `6.0` kps/frame (`≥ 0.5`), `0.988` conf |
| **Court Keypoints (2nd)** | `MTerryJack/Element-PitchCalib-Basketball-Court` (`weights.onnx`) | `imgsz=640` | Roboflow `basketball-court-detection-2` (33 landmarks) | `91.1%` frames det, `4.0` kps/frame (`≥ 0.5`), `0.870` conf |
| **Ball Detection** | `ortizeg/basketball-rf-detr-m-640` (`rfdetr_m_640.onnx`) | `640×640` RGB | Roboflow `basketball-player-detection-3` (`1=ball`, `2=ball-in-basket`, `0.937 mAP@50`) | `40.0%` frames det, `0.463` med conf, `0.42` boxes/frame |
| **Ball Detection (2nd)** | `ortizeg/basketball-yolox-m-800` (`yolox_m_basketball_800.onnx`) | `800×800` BGR letterbox | Roboflow `basketball-player-detection-3` (`0=ball`, `1=ball-in-basket`, `0.934 mAP@50`) | `31.1%` frames det, `0.756` med conf, `0.33` boxes/frame |
| **Ball Detection (COCO ref)** | `yolo26x.pt` (`classes=[32]` `sports ball`) | `imgsz=1280` | COCO `sports ball` | `11.1%` frames det, `0.396` med conf |

> **Screened-out checkpoint note:** `Lumos-88/YOLO11-fine-tuned-for-basketball-detection` reported high raw recall (`95.6%` on NBA) only because it fired `15–54` false positives per frame on spectator heads and scorebug graphics (verified visually). It was excluded from the benchmark in favor of the low-FP Roboflow `RF-DETR-M-640` and `YOLOX-M-800` detectors (`0.00–0.45 FP/frame`).

---

## 2. Baseline Results (Before Simulator Fixes)

Evaluated across 18 existing simulator clips spanning `showcase_v4` (`960×540`, Cycles 8 spp), `showcase_v3` close-ups (`960×540`), `lookdev/final_v4` multi-env (`1280×720`, Cycles 20 spp, exact BVH COCO GT), `cycles_vs_eevee` (`1920×1080`, 48 spp Cycles / 16 spp EEVEE), and `phase18_officiating` multi-view (`1280×720`, EEVEE 4 spp).

### 2.1 Pose Detection (`yolo26x-pose.pt`)

| Clip | Env | Camera | Res | `bh_med` | `softness` | Recall `@1280` | Recall `@640` | OKS (vis med) | mAP@[50:95] | L/R Swap | Box Conf |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `v4_01_alley_oop_pnr` | arena | `broadcast_main` | `960×540` | 145 | 1.00 | 85.9% | 68.8% | 0.851 | 62.8 | 1.79% | 0.848 |
| `v4_02_behind_back_finger_roll` | outdoor | `broadcast_main` | `960×540` | 130 | 1.00 | 90.6% | 58.8% | 0.897 | 63.0 | 1.73% | 0.827 |
| `v4_03_putback_rebound` | gym | `broadcast_main` | `960×540` | 135 | 1.00 | 83.3% | 57.9% | 0.888 | 57.6 | 0.42% | 0.812 |
| `v4_04_steal_strip_pickup` | arena | `broadcast_main` | `960×540` | 114 | 1.00 | **75.1%** | **49.7%** | 0.875 | 53.3 | 1.86% | 0.744 |
| `v4_05_charge_foul_ref` | gym | `broadcast_main` | `960×540` | 115 | 1.00 | **73.9%** | **44.0%** | 0.886 | 65.8 | 0.39% | 0.710 |
| `v3_02_courtside_handheld` | outdoor | `courtside_handheld` | `960×540` | 171 | 1.00 | 95.5% | 90.4% | 0.896 | 41.7 | 1.66% | 0.872 |
| `v3_04_baseline_low` | arena | `baseline_low` | `960×540` | 209 | 1.00 | 89.2% | 87.6% | 0.878 | 47.8 | 1.06% | 0.849 |
| `env_arena_broadcast` | arena | `broadcast_main` | `1280×720` | 98 | **0.70** | **45.3%** | **20.2%** | 0.893 | 35.7 | 3.00% | 0.773 |
| `env_arena_baseline_high` | arena | `baseline_high` | `1280×720` | 170 | 1.00 | 98.9% | 79.4% | 0.902 | 71.8 | 1.46% | 0.839 |
| `env_gym_director` | gym | `director` | `1280×720` | 172 | 1.00 | 98.0% | 78.3% | 0.832 | 51.0 | 2.18% | 0.822 |
| `env_outdoor_tripod` | outdoor | `tripod_static` | `1280×720` | 84 | **0.55** | **5.7%** | **0.0%** | 0.924 | 7.6 | 0.92% | 0.460 |
| `hd_arena_dunk_cycles` | arena | `broadcast_main` | `1920×1080` | 335 | 0.85 | 98.0% | 97.0% | 0.903 | 67.2 | 0.20% | 0.857 |
| `hd_arena_dunk_eevee` | arena | `broadcast_main` | `1920×1080` | 335 | 0.85 | 98.1% | 97.2% | 0.905 | 67.7 | 0.10% | 0.856 |
| `hd_gym_charge_cycles` | gym | `broadcast_main` | `1920×1080` | 258 | 0.85 | 99.5% | 89.9% | 0.915 | 71.0 | 0.00% | 0.849 |
| `hd_gym_charge_eevee` | gym | `broadcast_main` | `1920×1080` | 258 | 0.85 | 99.5% | 90.3% | 0.916 | 71.1 | 0.00% | 0.848 |
| `mv_broadcast_main` | arena | `broadcast_main` | `1280×720` | 102 | 0.85 | 95.9% | 63.1% | 0.875 | 69.7 | 0.00% | 0.799 |
| `mv_baseline_low` | arena | `baseline_low` | `1280×720` | 163 | **0.70** | 98.3% | **43.6%** | 0.864 | 49.6 | 0.00% | 0.711 |
| `mv_tactical_wide` | arena | `tactical_wide` | `1280×720` | 37 | 0.85 | **0.0%** | **0.0%** | — | 0.0 | — | — |

Key baseline pose patterns:
- **Height dependence (`@1280`):** `<80 px`: `5.1%` (`n=3,538`), `80–150 px`: `66.2%` (`n=10,451`), `150–250 px`: `93.9%` (`n=8,581`), `≥250 px`: `97.9%` (`n=3,923`).
- **Players vs referees:** Players `74.2%` (`56.7%` `@640`) vs referees `60.4%` (`35.5%` `@640`) because referees frequently stand on far dark sidelines/baselines.
- **Cycles vs EEVEE at 1080p:** Identical (`98.0%` vs `98.1%`; `99.5%` vs `99.5%`; OKS `0.903–0.916`).
- **Per-joint accuracy (`exact_coco` GT, `@1280`):** Face, arms, and hips have `1.5–4.4 px` median error and `95%–100%` PCK@0.10. Knees (`-2.42% / -2.40% bh`) and ankles (`-2.71% / -2.68% bh`) show a consistent ~4–5 cm vertical offset where `yolo26x-pose` predicts at patella center / shoe collar (`~0.06 H`) while MakeHuman/simulator skeleton joints sit at talus/tibial center (`ANKLE_H_FRAC = 0.039`, `knee_h = 0.285 H`).

### 2.2 Court Keypoints (`AnzeZ@640` & `PitchCalib@640`)

Evaluated on 20 evenly spaced frames per clip (360 simulator frames) against exact projected `court.roboflow33()` landmarks. Note that Roboflow's `y=0` is the far sideline while `sim2rim`'s `y=-W` is the near sideline (`near ↔ far` index flip verified mathematically: `64.5 px` vs `237.7 px`).

| Clip | Env | Res | `paint` | `AnzeZ` Det | `AnzeZ` kps≥0.5 | `AnzeZ` Err@720 | Homog (m) | `PitchCalib` Det | `PitchCalib` kps≥0.5 | `PitchCalib` Err@720 |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `env_arena_broadcast` | arena | `1280×720` | None | 60.0% | 8.0 | 30.1 px | **0.71 m** | **100.0%** | **9.0** | **16.0 px** |
| `mv_tactical_wide` | arena | `1280×720` | None | 100.0% | 6.0 | 85.8 px | 3.97 m | **100.0%** | **7.0** | **18.5 px** |
| `env_gym_director` | gym | `1280×720` | None | 100.0% | 7.0 | 65.3 px | 2.01 m | 95.0% | 5.0 | 38.5 px |
| `v4_01_alley_oop_pnr` | arena | `960×540` | painted | 100.0% | 12.5 | 120.2 px | 3.11 m | 100.0% | 6.0 | 45.8 px |
| `env_arena_baseline_high` | arena | `1280×720` | painted | 0.0% | 0.0 | — | — | 75.0% | 2.5 | 60.0 px |
| `mv_broadcast_main` | arena | `1280×720` | None | 55.0% | 6.0 | 314.3 px* | 6.90 m | 100.0% | 0.0 | 77.7 px |
| `v4_03/04/05`, `hd_gym` | gym/arena | `540p/1080p` | None | 45–100% | 0–6.0 | 322–897 px* | — | 90–100% | 2–3.0 | 517–1184 px* |
| `v4_02`, `v3_02`, `outdoor_tripod` | outdoor | `540p/720p` | painted | 65–100% | 4–6.0 | 336–484 px | — | 5–100% | 0–2.0 | OOD |

*\*Large errors on unpainted-key / tight-zoom indoor shots reflect both 180° left↔right court symmetry confusion and missing painted-key visual anchors (`paint=None` occurred on 30% of indoor arenas and 12 of the 18 baseline clips).*

### 2.3 Ball Detection (`RF-DETR-M-640` & `YOLOX-M-800`)

| Clip | Env | Res | Ball Style | `RF-DETR` All | `RF-DETR` Clear | `RF-DETR` Err@720 | `RF-DETR` FP/fr | `YOLOX` All | `YOLOX` Clear | `YOLOX` FP/fr |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `mv_broadcast_main` | arena | `1280×720` | `deep_orange` | **40.0%** | **46.2%** | 1.2 px | 0.00 | 10.0% | 15.4% | 0.00 |
| `env_gym_director` | gym | `1280×720` | `classic` | 33.3% | **50.0%** | 1.3 px | 0.00 | 33.3% | **50.0%** | 0.00 |
| `mv_tactical_wide` | arena | `1280×720` | `deep_orange` | 25.0% | 33.3% | 0.8 px | 0.00 | **40.0%** | **53.3%** | 0.00 |
| `env_arena_broadcast` | arena | `1280×720` | `classic` | 25.0% | 28.6% | 1.4 px | 0.45 | 15.0% | 21.4% | 0.10 |
| `hd_arena_dunk_eevee` | arena | `1920×1080` | `deep_orange` | 30.0% | 25.0% | 3.3 px | 0.45 | 10.0% | 6.2% | 0.15 |
| `hd_arena_dunk_cycles` | arena | `1920×1080` | `deep_orange` | 15.0% | 6.2% | 2.3 px | 0.30 | 5.0% | 0.0% | 0.10 |
| `hd_gym_charge_cycles/eevee` | gym | `1920×1080` | `deep_orange` | 20–25% | 11.1% | 2.6–3.4 px | 0.05–0.10 | 0.0% | 0.0% | 0.00 |
| `v4_01_alley_oop_pnr` | arena | `960×540` | `classic` | 21.1% | 14.3% | 2.9 px | 0.00 | 10.5% | 7.1% | 0.05 |
| `v4_03_putback_rebound` | gym | `960×540` | `orange_black` | 25.0% | 44.4% | 1.2 px | 0.10 | 0.0% | 0.0% | 0.00 |
| `v4_04_steal_strip_pickup` | arena | `960×540` | `orange_black` | 20.0% | 17.6% | 1.9 px | 0.05 | 10.0% | 5.9% | 0.05 |
| `v4_02_behind_back_finger_roll` | outdoor | `960×540` | **`green_rubber`** | **15.0%** | 11.8% | 0.5 px | 0.10 | **0.0%** | 0.0% | 0.00 |
| `v3_02_courtside_handheld` | outdoor | `960×540` | **`green_rubber`** | **0.0%** | 0.0% | — | 0.05 | 10.0% | 11.8% | 0.00 |
| `v4_05_charge_foul_ref` | gym | `960×540` | **`orange_black`** | **0.0%** | 0.0% | — | 0.20 | **0.0%** | 0.0% | 0.00 |
| `env_arena_baseline_high` | arena | `1280×720` | **`tricolor`** | **0.0%** | 0.0% | — | 0.05 | **0.0%** | 0.0% | 0.05 |
| `env_outdoor_tripod` | outdoor | `1280×720` | **`tricolor`** | **0.0%** | 0.0% | — | 0.00 | **0.0%** | 0.0% | 0.00 |

- **By state (`RF-DETR`):** `flight` `26.6%`, `dead` `22.6%`, `held` `18.9%`, `dribble` `11.0%`.
- **By ball design:** Every clip with `tricolor`, `green_rubber`, or `white_grey` novelty balls dropped to `0%–15%`, while standard orange balls (`classic` / `deep_orange`) matched real NBA (`33%–53%` clear recall, `0.00 FP/frame`, `1.2 px` error). Notice `hd_arena_dunk_eevee` (`25.0%` clear) outperformed `hd_arena_dunk_cycles` (`6.2%` clear) by 4× on identical frames because Cycles applied slow `shutter = 0.41` motion blur to the fast-moving ball.

---

## 3. Causal Root-Cause Ablations

Before modifying simulator code, controlled single-frame ablations isolated each failure factor:

1. **Resolution + samples (`v4_04_arena`, `v4_05_gym`):** Moving `v4_04_arena` from `960×540 / 8 spp` to `1280×720 / 20 spp` with identical lighting jumped `yolo26x-pose @1280` recall from **`81.2% → 100.0%`** (referees `50.0% → 100.0%`, `rec50: 68.8% → 94.4%`, `conf: 0.771 → 0.841`).
2. **True-canvas scale & 78 px feathered paste test:** On the identical full `1280×720` outdoor court backdrop, `78 px` player patches from `REAL_NBA` (`100.0%`, `med=0.579`) and `HD_1080p_SIM` (`100.0%`, `med=0.689`) were detected cleanly, while native `78 px` wide-shot Cycles players scored `0%–16.7%` because their pixel sharpness was **5.5×–9× lower** (`Laplacian var 277–447` vs `2467`) due to `shutter = 0.41`, `filter_width = 1.5 px`, `OIDN FAST`, `f/2.8` DoF, and flat overcast HDRI lighting.
3. **Sharp Cycles + directional outdoor sun test (zero camera zoom):** Changing only rendering sharpness (`shutter = 0.08`, `filter_width = 0.8`, `ACCURATE` OIDN, deep DoF, directional outdoor sun key) on the two single worst frames jumped:
   - `env_outdoor_tripod` frame 135 (`bh_med = 76 px`): **`9.1% → 72.7%`** (`1/11 → 8/11` at `720p`; **`100.0%` at `1080p`**).
   - `env_arena_broadcast` frame 225 (`bh_med = 73 px`): **`9.1% → 54.5%`** (`1/11 → 6/11` at `720p`; **`100.0%` at `1080p`**).
4. **Post-processing `softness` blur test:** Even `softness = 0.85` (`BILINEAR → BICUBIC`) reduced full-frame Laplacian variance by **72%** (`332.3 → 93.6`) and dropped `after_outdoor_samefov` from `46.5%` to `14.0%`, while `softness = 0.90` reduced `@640` pose recall by `14–15` points on unseen `s201` / `s203`.

---

## 4. Simulator Changes Applied

| File | Changes |
| --- | --- |
| `sim2rim/export/post.py` | Replaced blurry `BILINEAR→BICUBIC` softness with band-limited `LANCZOS→LANCZOS` resampling and seed-randomized `softness` continuously across `[0.88, 1.0]` for broadcast (40% sharp `1.0`) and `[0.80, 1.0]` for handheld/non-broadcast (20% sharp `1.0`), matching real NBA stream Laplacian variance (`455–1285`) while eliminating destructive `0.55–0.70` blur; moderated `bloom` (`0.05–0.18` @ `0.84–0.94`), `halation` (`0.03–0.10`), `contrast` (`0.03–0.14`), `sharpen` (`0.15–0.48`), `noise`, and `ca`. |
| `sim2rim/render/blender_main.py` | Crisp Cycles pixel filter (`filter_width = 0.85`), `ACCURATE` OIDN prefilter on `default`/`high`, tighter adaptive sampling (`0.025`/`0.04`, `min_samples = 8`), sports shutter default (`0.10`), broadcast-equivalent deep DoF (`f/8–f/16`) on elevated/wide cameras (preserving `f/2.8–f/8` for close-ups), lifted arena `house_light` (`0.08`), and angled directional `SUN` key (`25°–48°`) paired with outdoor HDRIs. |
| `sim2rim/pipeline.py` | Realistic sports shutter (`0.06–0.14`), bounded `exposure` (`clip(N(0, 0.12), ±0.25)`), balanced AgX looks (dropped `AgX - Punchy`), higher JPEG quality (`88–95`), lifted arena `fill` (`1200–3500`) / `world_color` / `wall_color` floors, and higher indoor arena key paint (`95%`) & apron (`80%`) probabilities. |
| `sim2rim/render/passes.py` | Balanced `auto_exposure` targets (`arena: 0.43`, `gym/practice: 0.41`, `outdoor: 0.43`) to prevent dark-arena shadow crushing and gym white-jersey clipping. |
| `sim2rim/camera.py` | Tightened `broadcast_main` elevation (`6.0–10.5 m`), `zoom_pad` (`1.10–1.32`), and added a soft broadcast focal-length floor (`~24 m` horizontal span) so players remain at TV broadcast scale (`bh_med ≈ 150–200 px` at 720p); updated `tripod_static` half-court share (`75%` half / `25%` full, seed-randomized) and distance. |
| `sim2rim/assets/textures.py` | Rebalanced `BALL_DESIGNS` weights so standard orange/leather basketballs (`classic`, `deep_orange`, `tan_leather`, `worn`, `two_tone`) dominate indoors and outdoors while preserving all design keys. |

---

## 5. End-to-End Before vs After Verification

Re-rendered 4 frames per clip through the updated pipeline (`prepare_clip` → `blender_main.py` → `postprocess_frames`, full cached MPFB `v5x_*` bodies) and evaluated all 3 models on Colab L4.

| Clip | Res | `bh_med` | Pose `@1280` (Before → After) | Pose `@640` (Before → After) | Ref `@1280` | Pose OKS | Box Conf | Court (`Anz` / `Pit` kps, err) | Ball (`RF-DETR` / `YOLOX`, style) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| `arena_broadcast` (seed 41) | `1280×720` | `98 → 187` | `45.3%` → **`100.0%`** | `20.2%` → **`78.9%`** | **`100.0%`** | 0.949 | 0.89 | `9.0` / `4.5` (`55 px`) | **`50%` / `50%`** (`classic`) |
| `v4_04_arena` (`draft`) | `960×540` | `114 → 141` | `75.1%` → **`100.0%`** | `49.7%` → **`88.5%`** | **`100.0%`** | 0.953 | 0.85 | `6.0` / `0.0` | `25%` / `0%` (`orange_black`) |
| `v4_04_arena` (`default`) | `1280×720` | `114 → 188` | `75.1%` → **`100.0%`** | `49.7%` → **`100.0%`** | **`100.0%`** | 0.953 | 0.88 | `6.0` / `1.5` | **`75%`** / `0%` (`orange_black`) |
| `v4_05_gym` (`draft`) | `960×540` | `115 → 154` | `73.9%` → **`100.0%`** | `44.0%` → **`89.7%`** | **`100.0%`** | 0.950 | 0.84 | `6.0` / `3.0` | `25%` / `25%` (`orange_black`) |
| `v4_05_gym` (`default`) | `1280×720` | `115 → 206` | `73.9%` → **`100.0%`** | `44.0%` → **`100.0%`** | **`100.0%`** | 0.961 | 0.87 | `6.0` / `2.5` | `25%` / `25%` (`orange_black`) |
| `outdoor_samefov` *(old full-court FOV control)* | `1280×720` | 82 | `4.7%` → **`46.5%`** *(10×)* | `0.0%` → `2.3%` | `50.0%` | 0.891 | 0.58 | `6.0` / `2.0` *(OOD)* | `0%` / `0%` (`tricolor`) |
| `unseen_arena_s201` *(fresh seed)* | `1280×720` | 151 | **`100.0%`** | **`78.8%`** | **`100.0%`** | 0.958 | 0.89 | **`8.0` / `9.0`** (`40 px`) | **`75%` / `50%`** (`classic`) |
| `unseen_outdoor_s202` *(fresh seed)* | `1280×720` | 221 | **`100.0%`** | **`100.0%`** | **`100.0%`** | 0.958 | 0.90 | `6.0` / `4.0` *(OOD)* | **`50%` / `50%`** (`worn`) |
| `unseen_gym_s203` *(fresh seed)* | `1280×720` | 165 | **`100.0%`** | **`71.4%`** | **`100.0%`** | 0.941 | 0.88 | `6.0` / `3.5` (`39 px`) | `0%` / `0%` (`two_tone`) |

### Unit Test Verification
- Full suite: `.venv/bin/python -m unittest discover -s tests` → **151/151 passed** (`OK` in `446.9s`), with no relaxed thresholds, seeds, or tolerances.

---

## 6. Known Boundaries (Expected Model Limits)

- **Extreme wide-angle / full-court shots at 720p:** `tactical_wide` (`bh ≈ 37 px`) and full-court `tripod_static` (`bh ≈ 80 px`) fall below the single-frame `imgsz=1280` detection floor unless rendered at `1080p` (`R2_1080p` reached `100%` at `imgsz=1920`).
- **Outdoor court keypoints:** Both `AnzeZ` and `PitchCalib` were trained solely on indoor NBA hardwood courts (`basketball-court-detection-2`) and do not generalize to outdoor asphalt courts with chain-link fences.
- **Knee/ankle vertical convention (`-2.5% bh`):** Kept as-is (`ANKLE_H_FRAC = 0.039`, `knee_h = 0.285 H`) since pose OKS is already `0.94–0.96` and altering `Body` ratios would shift ground-contact physics.

## 7. Transfer to held-out broadcasts

This follow-up trains **player box detectors from scratch**. The three games in the [reference study](nba-references.md) provided 24 real frames and 187 approximate visible-player boxes. I marked the boxes from the video and checked overlays against nearby frames, including partially visible players. Referees, benches, spectators and graphics count as background. These single-reviewer annotations have no independent adjudication. The partial automated pose tracks from that study were excluded.

Each fold reserves all eight annotated frames of one game for testing. Real-only and mixed training use the other two games. Synthetic-only training uses the same five simulator clips throughout. Every condition sees the same test images, once per image across folds. The simulator samples predate the rewrite and exclude recreations of the test plays. The games informed earlier simulator development, so the holdout applies to detector fitting.

### Training and scoring

[The CPU study](../tools/evaluation/transfer.py) uses the same HOG features and linear squared-hinge SVM in all conditions. Each real box gets eight jittered crops, each synthetic box one. Training also uses random horizontal flips and four background crops per positive. Mixed training gives each source half the loss weight. Images are evaluated at 640×360. A 32×64 window scans eight scales across the entire image, with no access to the test boxes. Nonmaximum suppression at IoU 0.35 keeps up to 100 detections per frame.

A detection must overlap an unmatched player box at IoU ≥ 0.50. AP50 uses the area under the interpolated precision–recall curve, pooling ranked detections across held-out games. Score scales can vary by fold. Precision and recall below use SVM margin ≥ 0. The [machine-readable results](transfer_benchmark.json) include separate scores for each held-out game and source hashes.

| Training | AP50 | Precision | Recall | True positives | False positives | Missed players |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Synthetic | 5.71% | 3.63% | 45.99% | 86 | 2282 | 101 |
| Real | 4.00% | 3.73% | 47.59% | 89 | 2294 | 98 |
| Mixed | 5.34% | 4.16% | 52.41% | 98 | 2260 | 89 |

**Recall by slice** uses the same threshold. Height refers to the visible box scaled to 720p. Framing and play phase were visually labeled per frame. Apparent speed measures optical flow in box heights per second and includes camera movement. The code tracks nine central points into the next decoded frame and takes the median displacement of at least five consistent tracks.

| Slice | Players | Synthetic | Real | Mixed |
| --- | ---: | ---: | ---: | ---: |
| Height (px) <80 | 1 | 0.0% | 0.0% | 0.0% |
| Height (px) 80–149 | 79 | 35.4% | 31.6% | 45.6% |
| Height (px) 150–249 | 105 | 54.3% | 59.0% | 57.1% |
| Height (px) ≥250 | 2 | 50.0% | 100.0% | 100.0% |
| Framing wide | 140 | 47.9% | 48.6% | 55.0% |
| Framing tight | 47 | 40.4% | 44.7% | 44.7% |
| Phase halfcourt | 40 | 57.5% | 40.0% | 55.0% |
| Phase shot | 48 | 29.2% | 37.5% | 39.6% |
| Phase reset | 24 | 41.7% | 41.7% | 41.7% |
| Phase transition | 75 | 52.0% | 60.0% | 62.7% |
| Apparent speed <1 | 123 | 46.3% | 49.6% | 52.0% |
| Apparent speed 1–2 | 47 | 44.7% | 44.7% | 55.3% |
| Apparent speed ≥2 | 16 | 50.0% | 43.8% | 50.0% |
| Apparent speed unknown | 1 | 0.0% | 0.0% | 0.0% |

### Interpretation and priorities

Mixed training recovered nine more players than real-only training. It also yielded 2,260 false positives across 24 frames. All three detectors lack adequate precision for use, and the AP50 ranking varies by game. This pilot cannot establish a general transfer gain or evaluate pose, court or ball accuracy. Only three broadcasts contributed data, with correlated frames, extremely sparse height extremes, and no independent validation games for threshold selection.

Of the mixed model's false positives, 1,613 had less than 0.10 IoU with every annotated player. Reviewing the 48 highest-scoring errors revealed partial bodies, officials and curved court lines. Start with more independent games and sample hard negatives from these regions in training games only. Reserve separate validation games for threshold selection.

For rendering, compare blur and contrast at 80–149 px, where mixed recall trails the 150–249 px group. Include tight views, where mixed recall was ten points lower than in wide views. For motion, compare identical shot and contest sequences with both pose paths. Shot recall was low in every condition. The fastest group contains just 16 boxes and gives little reason to change running speed. Camera framing, game, occlusion and play phase vary together here, so these comparisons remain hypotheses.

### Compute and reproduction

The five archived single-view clips contributed 750 usable frames at 30 fps, with 7,180 training boxes. Usable frames decode at the expected dimensions and contain a player at least 10×32 px on the study canvas. Explicit zero-pixel annotations are excluded. The archived RGB logs show 856.1 seconds across single-GPU A10, A10G and L40S jobs, including scene setup. Dividing by 25 usable seconds gives **34.244 RGB GPU hours per usable hour**. This excludes CPU preparation, label generation and postprocessing. Training used the CPU and incurred zero additional GPU hours. The isolated real frames represent 0.667 seconds at their native frame rates.

Run from the repository root with the original local videos in `out/_dev/nba_reference/sources/` and the archived clips in `out/samples/`. Restore the authorized reference excerpts from the local study archive as `doncic.mp4`, `james.mp4` and `jokic.mp4`. The [source manifest](../tools/evaluation/nba_sources.json) identifies each broadcast and the exact excerpt hash. For a separately licensed copy with a different edit or encoding, verify frame alignment and update annotations and hashes in a separate manifest. The script runs locally without downloading or uploading video. Neither footage nor rendered training data is distributed here.

```bash
SIM2RIM_MOCAP=0 OPENBLAS_NUM_THREADS=1 .venv/bin/python tools/evaluation/transfer.py
.venv/bin/python -m unittest tests.test_transfer
```

The run writes fitted weights, `detections.jsonl` and `report.json` under `out/transfer/`. The tests work without private recordings. To repeat on additional games, supply `--real`, `--sources` and `--labels` following the [source manifest](../tools/evaluation/nba_sources.json) and [player annotations](../tools/evaluation/nba_players.csv). Use one video per independent game named `<game>.mp4`, zero-based decoded frame indices, and pipe-separated visible boxes in left, top, right, bottom order on a 640×360 canvas. Keep all excerpts and replay angles of one game together. The study checks video hashes, distinct recordings and duplicate labeled images. For `--synthetic`, provide single-view clip directories with `scene.json`, `labels/master.jsonl` and referenced RGB images. Missing or unsupported render timing logs yield an unknown cost.
