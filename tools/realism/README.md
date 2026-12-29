# Motion review

Use the production dependencies and run these commands at the checkout root. All reports are derived from the recorded poses. The thresholds are review aids and do not establish real-world motion accuracy.

## Batch action scorecard

```sh
python -m tools.realism.scorecard --workers 4 --out out/base
python -m tools.realism.scorecard --compare out/base.json --only layup,euro_step --out out/new
python -m tools.realism.scorecard --starts halfcourt euro_step --seeds 2 --dur 4 --workers 1 --out out/quick
```

The default batch samples openings and targeted events at 30 fps. The same gate definitions drive the [offline replay inspector](../../docs/FIXED_REPLAY.md), which examines 120 Hz samples. Short runs can miss requested events. Inspect the JSON fields `unmatched` and `errors`. The Markdown table bolds gate failures and shows changes from the previous report. Filtering with `--only` retains all actions in JSON. With explicit starts each opening runs once per seed, starting at zero.

## Optional range of motion

Build an envelope from local NPZ files containing one canonical `joints` array per file, shaped (frames, 29, 3). Use a separate output folder. To keep variants in the same held-out fold supply `--groups groups.csv` with columns `clip,variant_group`, using file stems as clip IDs. The reference requires two populated folds and variation across limbs. A synthetic library is useful to test the workflow. Its coverage describes that library only.

```sh
python -m tools.realism.rom_check build out/tracks --out out/reference.npz
python -m tools.realism.rom_check clip out/game --pids 0,2 --frames 10-30 --reference out/reference.npz
python -m tools.realism.rom_check sims --reference out/reference.npz --workers 4 --json out/flags.json
python -m tools.realism.scorecard --reference out/reference.npz --out out/scored
```

Without an explicit path, the tools look for `out/_dev/rom/ref_s33.npz`. The scorecard skips both ROM gates when this file is absent. No reference data ships with the tools. The pose check uses the 99.9th percentile of held-out nearest-neighbor distances. Angle checks use directions with at least 150 reference samples. Joint flags start at more than 5 degrees beyond the reference range. The scorecard reports the most extreme runs with player and frame indices. A prepared clip can also include a local `bodies.npz` archive for forearm twist checks.

For tracking a single player or defender in source footage see [Frame review](../../docs/FOOTAGE.md).

## Replay probes

```sh
python -m tools.realism.off_ball --seeds 1 2 --duration 6 --outcome make_layup
python -m tools.motion_catalog --out out/motion_v3
python -m tools.realism.review_layup --model assets/humans/MODEL.npz --out out/layup-review
```

The off-ball probe compares a requested halfcourt outcome with live decisions at the same seed. It measures the four teammates during controlled ticks before the opening possession ends. Moving means at least 1 m/s. Open means the nearest defender is at least 2 m away.

The layup probe needs a baked human model and Blender with the production dependencies. Set `SIM2RIM_BLENDER` to the executable or use a Python environment with `bpy`. The probe builds the original and refined tracks, checks ball samples, event timing and participants, runs the pose audit for both shooter tracks and embeds their findings in `index.html`. Joint-derived shot metrics can change with refinement.

## Sample rendered geometry

Use a prepared production clip or camera view with its scene, ground truth, shared world and referenced body assets available. These commands build the animated rigs through the production renderer in background Blender. No image pass or GPU is required. In a Python environment with `bpy`, run each script directly with the same arguments after `--`.

```sh
blender -b --factory-startup --python-exit-code 1 -P tools/realism/export_bodies.py -- out/game out/game/bodies.npz 0 1 2 --pids 0 2
blender -b --factory-startup --python-exit-code 1 -P tools/realism/export_bones.py -- out/game out/game/bones.npz 0 1 2 --pids 0 2
python tests/check_rig_exports.py out/game
```

Use new output paths and increasing zero-based frame numbers. Omit `--pids` for everyone. The tools pose the entire clip before sampling the selected frames. Limit the sample for long clips because the body exporter keeps evaluated geometry in memory. The paired smoke test uses `SIM2RIM_BLENDER` or `blender` and checks two frames of players 0 and 2.

`bodies.npz` includes rest vertices, trunk weights, dominant bones, world-space vertices, normals and bone endpoints, plus armature-space bone matrices. It covers the body mesh, excluding separate clothing, hair and shoe objects. The ROM clip command reads this file beside `gt.npz` for forearm twist checks. `bones.npz` includes bone names, parents, lengths, rest transforms and sampled armature-space transforms with scale.

### Joint alignment and pitch

```sh
python -m tools.realism.bone_audit out/game/bones.npz --out out/joints.npz
python -m tools.realism.pelvis_tilt . out/game out/game/bodies.npz
```

The bone audit compares the observed child head with the point carried by its anatomical parent. Rows ending in `@` skip one segment. Each result array contains player, frame, local gap x/y/z and total gap in cm, stretch ratio, twist and bend in degrees. Use `--out` with a new NPZ path for named numeric arrays. The original default `bones_audit.npy` stores a Python dictionary for compatibility.

The pitch report fits the rest mesh to each sampled body region. Positive pitch tips forward. A region with fewer than 20 sufficiently weighted vertices returns NaN.

### Surface contact

```sh
python -m tools.realism.ball_mesh_check out/game out/game/bodies.npz --min-cm 0.5
python -m tools.realism.mesh_collisions out/game out/game/bodies.npz --min-cm 1 --json out/contacts.json
```

The ball check groups arm vertices by dominant bone and uses the court's rendered ball radius in metres. Override it with `--radius` to inspect a different size. In Python, `tools.realism.ball_mesh_check.hand_steps(path, pid, "r")` returns ending frame numbers and hand rotation changes in degrees relative to the forearm. Changes span consecutive exported samples, which may be more than one video frame apart.

The broader collision check tests sampled vertices against the ball and the convex hulls of trunk, head, upper arm, forearm, thigh and calf regions. It skips adjacent parts of the same body and hulls with fewer than 21 vertices or insufficient volume. It subtracts 4 mm from hull depths to allow for surface approximation. Confirm flags visually. Add `--frames-only` for a list of affected sample numbers. Each JSON row contains frame, player ID, source bone, target bone or ball, target player ID (-1 for ball) and depth in metres. Use a new JSON path. The ROM command reports twist only at exported samples and breaks flagged runs across unsampled intervals.

## Finishing moves

```sh
python -m tools.realism.finish_probe --seeds 2 --json out/finishes.json
python -m tools.realism.finish_probe --kinds layup,euro_step --seeds 2 --gate out/finishes.json
```

Each requested seed runs a 30 fps shot search with up to three attempts.
The report gives median distances from the shooter to the hoop at gather,
takeoff and release in metres, median time to takeoff in seconds, foot
plants and the median of each approach's 90th percentile foot speed in m/s.
It counts made shots, travel violations across each clip and approach frames
with both ankles above 16 cm. Flight tilt is the largest angle from vertical
between the ankle midpoint and the top of the head.

Compare equal sample counts. A drop of more than one make, a release shift
over 30 cm, skate above 1 m/s, more than two high frames or tilt above
both 18 degrees and the baseline plus 3 degrees fails the comparison.
Missing shots, incomplete flights and failed comparisons return a nonzero
exit status. Use `--workers` to run multiple simulations in parallel.
The skate and high-frame limits are absolute. Even identical runs can fail
those limits. Skate uses the slower toe or heel of each foot with contact
labels at both samples, taking the faster planted foot in double support.
The JSON reports the number of planted intervals. Shots without any
planted interval have a null speed and are excluded from the median.
The gate fails if all shots for a move lack measured speeds. Use `--legacy-skate` to reproduce the previous estimate
from foot height, which can count an unplanted foot during short approaches.

## Elbows and palm placement

```sh
python -I tools/realism/arm_probe.py . out/arms.npz shot_start:layup:0 euro_step:2
```

Pass the repository root, an NPZ output path and one or more
`event:seed` requests. Use `none:0` to review an unconstrained halfcourt run.
Each job runs once for seven seconds at 30 fps. The console shows the first
25 elbow turns over 30 degrees per job using the scorecard's cut, movement
and elbow flexion checks. Each `arm_ACTION` row gives elbow flexion, signed
swivel from down toward the outside and a raised-arm indicator. Swivel is
undefined for nearly straight elbows and vertical shoulder-to-wrist axes.
Each `palm_ACTION` row describes a holder's palm within 30 cm of the ball
centre. Columns give latitude, azimuth from behind the ball toward the
outside, signed surface gap in cm and a right-hand indicator. Angles are
in degrees.

## Sudden joint movement

```sh
python -m tools.realism.pop_probe --seeds 2
```

Each seed runs a halfcourt and transition clip at 30 fps. Half as many
seeds also run one-handed dunks and finger rolls. For each actor on
each continuous frame interval, the probe counts the fastest joint if
its pelvis-relative speed exceeds 14 m/s. Rows show gait, whether the
actor took off or landed, body part and median horizontal actor speed.

## Posed player audit

Use a short production clip and a baked body. The audit reconstructs a
rig for one player and checks 38 screens including hand contact, fitted
uniform overlap, balance and planted feet. It uses standard garment fits
and shell shoes. Review candidate intersections on the actual rendered
geometry before treating a flag as a collision.

```sh
blender -b --factory-startup --python-exit-code 1 -P tools/realism/audit_clip.py -- \
  out/game/gt.npz assets/humans/MODEL.npz --player 0 --output out/audit --cache out/pose-cache
python -m tools.realism.audit_report out/audit
```

Use a new output directory. Check `results/extended_summary.csv` for limits
and eligible samples and `results/extended_frames.csv` for affected frames.
Intervals use the ending frame, indexed from zero. The optional cache
reuses posed geometry and recomputes neighbour contact. Use a native
`replay.npz` to audit at tick resolution. For prepared production samples
keep `scene.json` beside `gt.npz`. The report command regenerates the tables
from the saved measurements. Add `--cuda` with PyTorch to compare counts.

With the production dependencies and `bpy` installed, run the audit from
Python or check fresh and cached results together.

```sh
python tools/realism/audit_clip.py out/game/gt.npz assets/humans/MODEL.npz --player 0 --output out/audit2
python tests/check_posed_audit.py out/game assets/humans/MODEL.npz
```

## Group local reference tracks

Use a directory of canonical 29-joint NPZ tracks sampled at one cadence.
Grouping helps keep copies and mirror variants together when building
the held-out ROM reference.

```sh
python -I tools/realism/clip_similarity.py . out/tracks out/similarity.json
python -I tools/realism/group_clips.py out/similarity.json out/groups.csv
python -m tools.realism.rom_check build out/tracks --groups out/groups.csv --out out/grouped.npz
```

Similarity compares 15 landmarks after removing horizontal translation,
heading and floor height. It counts matches within two frames of a common
time offset. The JSON records coverage at 1.5 cm and 5 cm RMS distance
per landmark, with and without mirroring. The CSV uses the broadest
grouping, connecting tracks that share at least half the shorter clip.
Repeated poses, especially near-stationary tracks, can cause false matches.
Inspect the groups before relying on the split.

## Inspect foot contacts in a local track

```sh
python -I tools/realism/footsteps.py . out/tracks/*.npz
```

Include `fps` alongside each `joints` array. The report estimates contacts
when the lower of heel and toe stays within 3.5 cm of the clip floor and
the foot midpoint moves below 0.9 m/s for at least two samples. Times
are inclusive seconds. Distances in metres use the initial pelvis as
origin and the initial hip line as the left axis.

## Inspect local FBX files

Open each directory in a separate background Blender process. These tools
reset the scene before loading each file. They never modify the input files.

```sh
blender -b --factory-startup --python-exit-code 1 -P tools/realism/probe_fbx.py -- out/fbx
blender -b --factory-startup --python-exit-code 1 -P tools/realism/loco_probe.py -- out/fbx
```

The first command reports objects, geometry, rig names, animation channels
and the first armature's active root motion between `PROBE_JSON_BEGIN` and
`PROBE_JSON_END`. The second prints `LOCO_JSON` for animated `Bip001`
armatures with pelvis, head and bilateral thigh, calf, foot, forearm and
hand bones. Distances use Blender units. Speed uses net displacement,
while path includes all horizontal travel. Loop error measures the mean
endpoint distance of nine landmarks after removing pelvis translation
and heading change. Inspect each file's `ok` value for import and rig errors.
With `bpy` installed, `python tests/check_fbx_review.py` creates a temporary
synthetic rig and checks both workflows.

## Prepare and render a shot comparison

```sh
QA_START=euro_step QA_DUR=3.6 python tools/realism/qa_prepare.py . out/move 1 broadcast_main,baseline_low 640 360
bash tools/realism/qa_render.sh . out/logs 1 12 out/move/views/broadcast_main out/move/views/baseline_low
```

Use a fresh directory for each configuration. Preparation uses the preview
preset with MPFB at 30 fps. It reports projected shooter height and the
number of frames containing the entire skeleton from 12 frames before the
first observed shot gather through 47 frames after. A directed
`shot_start` request uses the selected gather instead. A single camera writes
directly to the given directory. An explicit `--reference` ROM envelope or
the default envelope adds `rom_flags.json` in each view.

The default opening is `euro_step`. For directed selection use, for example,
`QA_START= QA_EVENT=shot_start:hook_shot QA_OUTCOMES=make_hook`. The old
`QA_NOPASS=1` switch disabled two internal elbow and wrist passes absent
from this solver. The tool rejects that switch. Compare saved baseline
and refined tracks with the replay viewer.

The Bash helper accepts a repository root, log directory, inclusive
one-based frame range and prepared clip or view directories. Relative
paths start at the calling directory. It starts
each Blender process after the previous view saves its first frame or
exits, uses `SIM2RIM_BLENDER` when set and reports failed renders via its
exit status. It writes raw RGB frames into each view. Use a separate
preparation for review so those frames stay separate from training data.
