# Sim2Rim rewrite plan

This is a design proposal. Keep the existing pipeline working and develop the new simulation and motion systems alongside it. The first milestone is a convincing contested layup viewed as moving skeletons, with a repeatable ball trajectory and contacts.

## Where to resume

The first [fixed-clock replay experiment](FIXED_REPLAY.md) is available alongside the legacy engine. The seed-1 contested layup has a reproducible baseline at 120 Hz and an offline viewer with event and contact checks. The first contact target is the 4.8 cm hand overlap at tick 484.

Next, use the [v3 motion catalog](MOTION_CATALOG.md) to match the layup approach, plant, takeoff and release. Compare it against the same possession with the existing procedural path. Add synchronized comparison, collision volumes and full pose-audit links to the viewer. Preserve the current engine as the baseline for motion quality, generation time and labels.

## Implementation order

1. **Separate simulation time from output FPS.** Prototype a fixed 120 Hz clock. Keep event times in ticks and sample continuous transforms at video times. Preserve discrete transitions and cuts. Record seeds, selected attempts and the play timeline so one possession can be rendered at different rates.
2. **Make replay easy to inspect.** Build a Blender-independent 3D viewer with scrubbing, seed replay, side-by-side comparisons, trajectories, skeletons, contact markers and collision volumes. Connect the [scorecard](../tools/realism/scorecard.py) and [pose audit](../tools/realism/pose_audit.py) so a click jumps to the worst frame.
3. **Prototype motion selection.** Index whole-body clips by action, handedness, root path, foot plants, hand contacts and release timing. Start with a contested layup. Match locomotion, use authored transitions into the finish, and warp space and timing to meet the target. Compare against the current procedural baseline before expanding coverage.
4. **Solve contacts together.** Use full-body inverse kinematics over short time windows. Preserve planted feet, ball support and release, joint limits, clearance and smooth recovery. Keep free-flight physics authoritative. Measure hand gaps, foot sliding, body intersections and joint discontinuities before and after the solve.
5. **Publish one versioned world timeline.** Store the court, stable actor identities, appearance, final bone transforms, anatomical landmarks, contacts, ball state, events and camera tracks. Derive all views from the same final 3D pose. Compute visibility, masks and lens effects per view. Test reprojection on single and synchronized cameras.
6. **Evaluate transfer to real footage.** Extend the [detector study](detector-validation.md) with synthetic-only, real-only and mixed training on a common held-out real test set. Track accuracy by player size, camera and motion, plus GPU hours per usable hour. Use these results to prioritize rendering and motion changes.
7. **Add autonomous behavior alongside directed plays.** Preserve requested-event generation. Experiment with player decisions based on spacing, defender pressure, shot quality, tendencies, clock and teammates. Evaluate off-ball movement first.

## Regression cases to preserve

- With `simulate(duration=4, seed=1, start="stepback_three", fps=...)` at revision `ba5f239`, the shot event occurred at 2.9306 s for 24 fps and 2.4500 s for 30 and 60 fps. The 24 fps run just missed the gather window in [Game.gather](../sim2rim/sim/game.py). Replay should give identical event ticks, outcomes and ball trajectories at common times across output rates.
- [The exporter](../sim2rim/export/master.py) currently applies rendered joint overrides only to single-view records. Compare world coordinates and projected landmarks for an identical camera rendered alone and as part of a synchronized rig.

## Architecture and tools

Keep Python, NumPy, Blender, EEVEE, Cycles and the initial MakeHuman assets. Reuse procedural venues, existing physics, scenario coverage, exporters and regression tests. Consider Three.js for replay, PyTorch for motion experiments and native code only for measured bottlenecks.

Separate basketball rules, strategy and scenarios from physics, motion selection, constraints and retargeting. Let cameras, renderers, annotations, datasets and evaluation consume the world timeline. Give each stage its own cache key based on relevant configuration, upstream inputs, code and asset versions. Changing a jersey should reuse the simulation. Changing an export format should reuse the render.
