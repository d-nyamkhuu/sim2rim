# Reproducing the player transfer scenes

Each arm supplies 80 labeled training images from eight independent simulated starts. The varied arm mixes venues and eras of Rim development. The exploratory broadcast arm uses eight new seeds and changes venue, camera mix, resolution, samples and blur together. Its plan was fixed after the initial varied experiment, before generating the arena images. The comparison cannot isolate any one change or demonstrate transfer to unseen games. See [detector validation](detector-validation.md).

## Render the source clips

Use a clean production checkout with the [Blender and MPFB setup](PRODUCTION.md#render-dependencies), cached bodies for both leagues, and Workbench display support for the ID pass. The fresh runs used greenfield revision `eafccbf`, Python 3.13, Blender 5.3.1, Cycles on an NVIDIA L4 and 13 MPFB actors per clip. Run these Bash commands in the project root, retaining the same absolute source directory across revisions.

```bash
set -eu
export SIM2RIM_DEVICE=gpu SIM2RIM_THREADS=2 SIM2RIM_SPLIT_LABELS=0
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1
src="$PWD/out/transfer-sources"
mkdir -p "$src"
render_scene() {
    local name=$1
    shift
    python -m sim2rim generate --out "$src/$name" --fixed-clock --renderer cycles --pace 1 "$@"
    python -m sim2rim verify "$src/$name"
}
```

For exact varied inputs, place the four archived full clips under the names below. Each needs its original `scene.json`, complete `labels/master.jsonl` and corresponding RGB frames. Those local renders are not distributed. The following are rebuild recipes for the original configurations. Run each in its indicated source revision, with that revision's assets. Rebuilding on current code can change poses, framing, events, lighting and labels. Driver or asset changes can also change pixels. Use the final fingerprints to distinguish a reconstruction from the recorded inputs.

```bash
archive=(--camera broadcast_main --width 640 --height 360 --samples 4)
# 588d7b9, 72 frames
python -m tools.motion_catalog --out synthetic_motion_v3
render_scene rim_01 "${archive[@]}" --quality preview --court wnba --env outdoor --seed 1 \
  --duration 4.75 --fps 15 --require-event crossover --motion-catalog synthetic_motion_v3 --solve-contacts
# 7159a05, 41 frames
render_scene rim_03 "${archive[@]}" --quality draft --court nba --env practice --seed 3 \
  --duration 3.4 --fps 12 --start drive_kick
# c15b679, 42 frames
render_scene rim_06 "${archive[@]}" --quality preview --court ncaa --env gym --seed 6 \
  --duration 4.2 --fps 10 --require-event camera_cut --max-event-attempts 2
# 92801f9, 130 frames
render_scene rim_15 "${archive[@]}" --quality draft --court nba --env gym --seed 15 \
  --duration 5.4 --fps 24 --start tov_charge
```

The other four varied clips and all eight arena clips use two seconds sampled at 5 fps from the native 120 Hz clock. Each contributes all ten frames, including occlusions. Camera tracking, exposure, uniforms, lighting and JPEG compression use the seeded production defaults.

```bash
fresh=(--duration 2 --fps 5 --no-overlay --formats coco,yolo,mot,tracknet,events,court)
varied=("${fresh[@]}" --quality preview --samples 5)
render_scene rim_71 "${varied[@]}" --court nba  --env arena --camera broadcast_main  --seed 71 --start transition
render_scene rim_72 "${varied[@]}" --court nba  --env gym   --camera broadcast_left  --seed 72 --start halfcourt
render_scene rim_73 "${varied[@]}" --court ncaa --env gym   --camera broadcast_right --seed 73 --start jump_ball
render_scene rim_74 "${varied[@]}" --court nba  --env arena --camera broadcast_main  --seed 74 --start post_iso

arena=("${fresh[@]}" --court nba --env arena --quality draft --width 960 --height 540 --samples 12 --motion-blur 1)
render_scene arena_81 "${arena[@]}" --seed 81 --camera broadcast_main     --start halfcourt --outcomes miss_jumper
render_scene arena_82 "${arena[@]}" --seed 82 --camera broadcast_right    --start post_iso
render_scene arena_83 "${arena[@]}" --seed 83 --camera broadcast_main     --start transition
render_scene arena_84 "${arena[@]}" --seed 84 --camera broadcast_left     --start pnr
render_scene arena_85 "${arena[@]}" --seed 85 --camera broadcast_main     --start drive_kick
render_scene arena_86 "${arena[@]}" --seed 86 --camera broadcast_opposite --start pindown
render_scene arena_87 "${arena[@]}" --seed 87 --camera broadcast_main     --start dho
render_scene arena_88 "${arena[@]}" --seed 88 --camera broadcast_main     --start halfcourt --outcomes make_three
```

## Assemble and verify the training inputs

Return to a checkout containing [the sampler](../tools/evaluation/transfer_scenes.py) and use fresh output directories.

```bash
python -m tools.evaluation.transfer_scenes varied "$src" out/varied
python -m tools.evaluation.transfer_scenes broadcast "$src" out/broadcast
```

The sampler takes source rows `round((n - 1) * j / 9)` for `j = 0…9`. It retains each JPEG and its original image path, adds `source_frame` and `source_n_frames`, and gives the training reader consecutive rows 0–9. Use these directories only for image detection. For motion, elapsed time, camera and full labels, consult the original render at the stored source index. The four archived RGB stage costs are unknown in the subsets. Use the new directories directly as separate synthetic inputs, keeping them outside any held-out split.

Each command checks all 80 samples with the transfer loader and writes `manifest.json` with the source indices and per-clip ledger. The printed SHA-256 covers the ordered clip names, RGB hashes and reindexed label hashes. Compare it with the recorded values below before claiming identical training data.

| Arm | Input resolution | Data SHA-256 |
| --- | --- | --- |
| varied | 640×360 | `0031ce24d29933856405a59ee5b91dcbf394423cf2d734c3a9088ff1df7089b0` |
| broadcast | 960×540 | `814391a80602d813c0bb10f28a1b8a94fef9e23de2460892c98928dd8d22773a` |
