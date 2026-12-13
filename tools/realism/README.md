# Realism toolkit

Internal development and verification scripts for auditing motion realism across all moves. All sim-level tools
(`scorecard.py`, `finish_probe.py`, `arm_probe.py`, `loco_probe.py`, `pop_probe.py`) run on CPU without Blender
or external data. Scripts that compare against Studio33 reference clips (`adopt_*`, `arms3d.py`, `hands3d_*`,
`movefigs.py`, `rom_check.py build`, `biped_to_joints.py`, `s33_dump_bones.py`) require a locally provided
Studio33 `.unitypackage` outside git (`out/` and `*.unitypackage` are gitignored).

## Posed player audit

Run the 38 additional screens on a player from a recording with the exported body of your choice.
From the repository root, set `BODY` to a human NPZ and `CLIP` to the recording's ground truth NPZ.
Use a fresh output directory.

```sh
blender -b --factory-startup --python-exit-code 1 -P tools/realism/audit_clip.py -- \
  "$CLIP" "$BODY" --player 0 --output out/pose-review
```

The default court is NBA. Use `--court fiba` for FIBA geometry. For a single isolated action
with placeholder coordinates when the player releases the ball, add `--isolated`.
The audit reconstructs the player's rig, runs the arm and hand solver, poses a standard uniform and
seats the shoes. It leaves simulation inputs and animations unchanged.

For repeated reviews, add `--cache out/pose-cache` and give each report its own
`--output` directory. A cache hit reuses the player's measurements and seated
body geometry. The audit always recomputes contact against the current neighbours
in recordings. Changing the measured pose, ball, timing, body file, court or solver
invalidates the entry. Omit `--cache` to force a fresh solve. The cache is disposable.

For a large update, check a small set of varied bodies and known difficult clips
first. Review the worst estimated contacts on the rendered meshes separately from
the original motion checks. After these pass, reuse unchanged tracks and verify a
sample against fresh solves before combining the full report. A change to just the
report thresholds needs only the saved raw measurements.

* Start with `results/extended_summary.csv` for rule descriptions, limits, units and worst examples.
  `extended_frames.csv` identifies affected frames and sides. Indices are zero-based. An interval
  belongs to its ending frame. A strict exceedance triggers a flag. Ineligible samples are NaN.
* The ten groups cover elbow and wrist mechanics, fingers, palms away from contact, body collisions,
  transitions, shoulders, balance, planted feet and between-frame contact. Group totals count a
  player frame once, including when both hands or several rules flag it.
* The uniform check tests hand polygons against fitted shells without cosmetic cloth folds.
  Body contact uses sphere chains and recorded neighbour skeletons. Balance uses a mass estimate
  during quiet stance. Sweeps approximate relative motion between samples, using seven subdivisions
  for hand versus rim. Confirm candidates on evaluated meshes and interpolated poses in Blender.
* To regenerate reports from the saved measurements run
  `python -m tools.realism.audit_report out/pose-review`. Add `--cuda` with PyTorch installed
  to compare GPU and CPU counts per body, track and rule. See `audit_report.py` for the archive format.

## The loop

1. **Score every move**: `python tools/realism/scorecard.py [--compare old.json]` (~95 s, 124 sims, ~50 actions).
   Writes `out/_dev/realism/scorecard.{md,json}`, with failed gates in bold. Gates: elbow flips, elbow flare (raised /
   chest height), hand-vs-forearm bend, trunk lean back, head bend, flight tilt, planted-foot skate, floor penetration,
   joint pops, bone stretch, knee hyperextension, palm on ball (grip-aware), palm gap, and collisions (>2 cm overlap):
   arm in its own trunk, ball in a player's trunk / legs, upper arm / forearm / wrist in the ball, arm or leg in
   another player's trunk / head. Body shapes are fitted to the rendered (MPFB) meshes with `export_bodies.py`:
   `TORSO_PROFILE`, `THIGH_PROFILE`, `CALF_PROFILE`, `HEAD_R` in `sim2rim/sim/action_capture.py`. The passes that fix
   them run in `runner.simulate` after the elbow pass: `steer_dribble` (dribbled ball around the dribbler's legs,
   horizontal offset linear between the bounce tops and floor bounces so flights stay ballistic), `clear_torso` (held
   ball, hands, elbow turn, whole-arm swing out of the own trunk), `clear_contacts` (hands / arms out of other
   players, own head and thighs, the ball; knee turn for legs), then a torso-aware `steady_elbows`. In the render,
   `rig_pose._clear_ball` turns each hand (with its final finger pose) out of the ball, its own thighs and trunk.
2. **Find the layer**: compute the same metric on Studio33 (`arms3d.py`, `hands3d_*`), on the sim (`gt.npz`) and on the
   render rig (`export_bones.py` / `export_bodies.py` in Blender, then `bone_audit.py`, `pelvis_tilt.py`). The layer
   where the numbers part is the one to fix.
3. **Finish kinematics probe**: `finish_probe.py [--kinds ...] [--gate baseline.json]` measures gather/takeoff/release
   distances, makes, planted-foot skate, both-feet-high frames, and flight tilt across all finishing moves.
4. **Look at it**: `qa_prepare.py` (QA_START, QA_NOPASS, QA_DUR), then `euro_camera.py` (matched camera), then
   `qa_render.sh` (staggered Blender renders using `$SIM2RIM_BLENDER` or `blender`), then `euro_video.py` (side by side, `CROP=upper` for arms).
   Player looks have their own random stream, so before/after clips of the same seed match.

## 2D comparison figures (any move)

`movefigs.py` draws the three figure types for Studio33 vs one or more sim runs (e.g. current vs new code), all
time-aligned at the gather, the Studio33 clip played at the template's retime, each body in its own drive frame,
left-handed finishes mirrored so "right" = finishing arm:

    python tools/realism/movefigs.py capture --kind layup --seeds 4,5 --templates 0 --out out/_dev/movefigs/layup/cur
    python tools/realism/movefigs.py figs --move layup --s33 1557_LayupCA --sim "Current=out/_dev/movefigs/layup/cur_s4.npz" \
        --sim "New=out/_dev/movefigs/layup/new_s4.npz" --out out/_dev/movefigs/layup --legs --at 0.15,0.45

Writes `<tag>_arms.png` (joint-angle time series, `--legs` adds knee / trunk / pelvis / tilt / hip tilt),
`<tag>_snap3d.png` (3D skeleton + hands + ball snapshots, `--snap`) and `<tag>_skel_<t>.png` (side + rim view,
`--at`; `--frames` writes a frame sequence). Joint mode (default) needs no Blender and is within a few degrees of the
render rig for elbows; for wrist side bend and fingers add bone dumps (`--s33-bones`, `Label=<clip>@<export_bones.npz>`),
which reproduce the euro pilot's `arms3d.py` / `hands3d_prep.py` numbers exactly. The elbow panel is the scorecard's
flare (out-angle); `--swivel` shows the pilot's swivel, which is undefined for a vertical arm.

## Other scripts

- Euro step pilot: `euro_probe.py`, `euro_topdown.py`, `euro_skeletons.py`, `toe_drift.py`, `euro_feet_diag.py`.
- Probes: `arm_probe.py` (palm on ball, elbow swivel per action), `loco_probe.py`.
- Clip library: `group_clips.py`, `clip_similarity.py`, `footsteps.py`, `fit_action_keys.py`, `inject_clip.py`.
- Blender: `export_bones.py`, `export_bodies.py` (posed meshes, dominant bones, bone positions / rotations, normals),
  `s33_dump_bones.py`, `probe_fbx.py`, `biped_to_joints.py`.
- Render-level collisions (from an `export_bodies.py` dump): `mesh_collisions.py` (every body part vs the convex hull
  of every other part, own and other players', and the ball), `ball_mesh_check.py` (ball depth per arm part;
  `hand_steps` = per-frame hand rotation vs the forearm, to catch a fix that trades overlap for flicker).
- Studio33 vs sim, every action with clips: `adopt_survey.py` (wrists in the body frame, trunk twist / lean over the
  action phase, medoid clip vs the mean of the scorecard jobs' instances; ranks the gaps) and `adopt_plot.py` (one
  action, Studio33 vs one or more survey runs). Timing differences inflate the shot-family numbers: read the plots.
- Impossible / injury-prone poses: `rom_check.py`. `build` makes an envelope from the Studio33 clips (output in
  `out/_dev/rom`, gitignored). It holds the arm, leg, trunk and neck poses plus joint limits that depend on where the
  limb points: upper-arm rotation and elbow bend for each upper-arm direction, hip rotation and knee for each thigh
  direction, spine twist for each bend, neck turn for each tilt. `clip <dir> --pids --frames` lists flagged runs in
  one rendered clip. `sims` runs the scorecard jobs and prints the share of each action's frames flagged per joint,
  plus the worst cases. A "joint" flag is an angle more than 5 deg outside the reference range for that limb
  direction. Limits built from half the clips flag 0.1-0.3 % of the other half's frames per check. A "pose" flag is a whole
  limb pose farther from every reference pose than 99.9 % of held-out reference frames are. Studio33 keeps the head
  nearly forward, so the neck is never flagged inside a clinical box (turn 70, nod 45, tilt 30 deg). A flag means real
  motion never does it, not that it is anatomically impossible.
- Forearm twist exists only in the rendered rig. When a clip directory has an `export_bodies.py` dump
  (`bodies.npz`), `rom_check.py clip` also flags a forearm turned more than 90 deg from thumb-up. That is measured
  as the knuckle line against the elbow's hinge plane, and real forearms turn about 80-85 deg each way. This limit
  is clinical, not taken from Studio33, and the scorecard cannot run it because the rig solve needs Blender.
- It runs automatically in two places once the envelope is built:
  - The scorecard's `rom_joint` and `rom_pose` gates. Held-out real frames trip any check 1.7 % and 0.55 % of
    the time, and the caps are about twice that (3.5 %, 1 %). The scorecard also prints a "Worst range-of-motion flags" table: action, job,
    player and frames to look at.
  - `qa_prepare.py`, which writes `rom_flags.json` next to each prepared clip and prints the shooter's flags.

  Without the envelope both skip with a note.

The euro-pilot scripts take their paths as arguments; some print tables tuned to the euro step.
