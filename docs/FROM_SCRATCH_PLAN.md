# Sim2Rim from scratch

## Would the movement look more natural?

Possibly, especially when a player has to slow down, plant, gather and release under pressure. **Fund a small comparison first.** A rewrite earns its cost for motion quality only if viewers consistently prefer it to the best affordable improvement in today's system.

At `33bf4ce`, [game movement](../sim2rim/sim/game.py#L1098) sets travel and facing before animation. [Matching](../sim2rim/sim/matching.py#L247) fits poses to the recorded pelvis and heading. The [contact solver](../sim2rim/sim/constraints.py#L227) can shift the skeletal pelvis and redistribute reach across limbs. The game path, plant schedule, ball trajectory and event times stay fixed. If a receiver arrives half a step late, even excellent arm corrections can leave the catch looking weightless. Test whether starting to brake earlier, shortening a stride or moving the catch a few ticks yields a more convincing transfer of weight.

There is already meaningful progress. In the [six-second layup audit](MOTION_MATCHING.md#matched-and-solved-comparison), matching plus contact solving reduced flagged ticks from 103 to 58 of 720. Median palm gap increased from 2.21 to 3.03 cm and peak eligible forearm twist from 85.95° to 91.72°. Both stayed within their respective limits of 4 cm on the palm scorecard and 95° in the rig audit. This was one shooter on one rig. [Contact measurements](CONTACTS.md) also show why a stationary heel can hide a sliding toe. Neither score measures how natural a possession looks.

The [v3 catalog](MOTION_CATALOG.md) has 88 authored movements and 88 reflections on one 1.94 m body. Mirroring adds little variation in rhythm. A new engine could still repeat the same stiff transitions. Better source performances, retargeting or a less compressed pace might deliver most of the benefit.

## Boundary of the rebuild

Start in an empty project. Write all product software, authoring tools, tests, packaging and operational scripts anew. Treat the current release as a black box for requirements, fixtures and benchmarks. Keep experiments on that release isolated. Never import its modules, copy its source or require its services, builders or caches to run the replacement. Write versioned readers and writers at the public boundaries. Keep legacy formats out of the internal model.

External dependencies such as Python, NumPy, Blender and FFmpeg remain options. Keep established interchange standards. Inventory [asset provenance](ASSETS.md), checksums and permitted uses before admitting MakeHuman data, lighting, crowd meshes or the frozen synthetic catalog as **data**. Exclude CMU material throughout. Budget for independent authoring and validation tools. Assume no new motion capture. Defer learned motion until a separate test with adequate, diverse training data justifies it.

## First decision

Allow an estimated 12–18 person-weeks for the comparison. Start with the one-play test below. Stop early if the independent prototype cannot generate a valid catch and release within budget.

**First week.** Freeze the release, dependency versions, motion files, machine and evaluation protocol. Record the [seed 1 contested layup](FIXED_REPLAY.md) at 120 Hz. Extract a short window from before the return pass through landing, including the passer, cutter and defender. Mark catch at tick 438 and release at 498. Export initial states, action requests, ball history, poses and rig dimensions to neutral files. Confirm that a new test viewer reproduces the reference contacts and event order. Use this case for debugging only.

Build the smallest independent prototype that can simulate those interactions, a stepback against a closeout and an outlet pass into a running catch. Limit it to the local participants, nearby obstacles, simple court geometry and a common preview rig. Skip production rendering, the full rulebook and dataset jobs until the decision.

| Arm | Work to compare |
| --- | --- |
| A · Current | Use fixed replay, v3 matching and contact solving, retaining procedural coverage elsewhere. Record which actions actually matched. |
| B · Focused improvement | In a disposable current-engine branch, add an early reach check that adjusts approach speed and the last step before the existing pose pass. Keep the same motion data. |
| C · Independent core | Implement the planning loop below for the three cases. Record the alternative steps and contact times considered, rejection reasons and committed motion. |

Separately give an animator a few days to improve one gather and recovery in the catalog. Play that revision through A with unchanged code. If promising, repeat the comparison with the improved material available equally to all arms. This isolates the value of content.

Run two experiments at equal clip duration, hardware, attempt limits and per-clip time budget. Freeze those limits after timing A on development cases. Match the number of active participants for timing comparisons. If the current engine must run a full team, defer the throughput decision until C can do the same.

1. **Locked replay.** Supply identical recorded paths, facing, foot contacts, ball states and event ticks. Disable early path changes in B and C. Verify these inputs survive exactly. Compare pose continuity and retargeting alone.
2. **Free timing.** Predeclare inputs, starting tick, intent, event windows and requested result. A lacks a public API for arbitrary starting states, so run A first. Give B and C only the declared requests and shared physical state available at that tick, before any future-dependent pose cleanup. Withhold A's later paths, decisions, event times and outcomes. Each arm controls its approach, steps and release within the same bounds. Score all attempts, including missed requests, retries and timeouts. Compare C with its locked version to locate any benefit.

Reserve 48 independent seed families, one test possession each, eight per scenario at each pace. Set pace to 1.0 and 1.5 through the simulation API to vary event density. Keep playback at normal speed. Separately balance slower and faster approaches using predefined initial speed bands in metres per second. Verify actual speed distributions. Vary handedness, build and pressure. Group repeats and mirrors with their family and keep all test families separate from development. Freeze tuning before opening the holdout.

Render all arms with identical skins, lighting, camera tracks, framing, frame rate and playback speed. Hide system names and randomize left/right order. Have at least five independent reviewers per pair choose the more natural movement or a tie at normal speed. Show a broadcast view and a closer side view. Collect reasons about balance, anticipation, hand support and reactions before inspecting slow motion.

### Proposed decision rules

- In free timing, require C to score at least 65% against **each** of A and B with ties worth half. Average votes within each possession and bootstrap by seed family. Require the lower 95% confidence bound above 50% for each comparison and no scenario below 50%. Count a failed clip as a loss against a valid clip. Report paired failures separately.
- Require zero impossible ownership transitions, uncaused flight changes or replay divergence. Measure per-plant grounded slide distance, supporting palm gap, mesh penetration depth, joint velocity jumps and rig flags per actor-second. Inspect the worst cases. Require each 95th percentile to stay within 10% of the better baseline, allowing only predeclared measurement tolerance near zero.
- Require at least the better baseline's requested-event success rate and at most twice A's CPU time per accepted second, including rejected attempts. Publish runtime tails, failure causes, pacing and scenario breakdowns. Check that improvement survives on skinned bodies.

These are proposed investment criteria. A tie favors B or the content edit. If uncertainty is wide, reserve a fresh sample before drawing conclusions. If only locked poses improve, investigate the rig and transitions first. Stop the production rebuild on motion grounds if the advantage disappears.

## How a possession would work

1. **Calibrate before planning.** Set court, rim, board, ball, gravity and collision dimensions. Measure each rig's rest axes, limb lengths, joint limits, soles, palm surfaces and finger reach. Verify planted, grip and overhead reference poses against deformed meshes. Shoe size changes physical inputs. Jersey color uses a separate cosmetic random stream.
2. **Request an action.** Strategy proposes a route corridor, facing, speed range, target and time windows for steps, gather, release and recovery. Directed plays express required outcomes as search conditions. Autonomous players weigh the clock, spacing, lanes, fatigue and pressure. Teammates coordinate screens, cuts and passing lanes. Defenders react after a delay, anticipate plausible routes and recover from wrong guesses.
3. **Find feasible movement.** Over a rolling horizon of roughly half a second, extend through the next critical contact. Rank movement sequences by current pose and velocity, support foot, desired travel, handedness and style. Vary cadence, gaze, braking and preparation by actor. Penalize repeated sequences. Preserve velocity and angular continuity across blends, including entry and recovery.
4. **Solve together.** Try discrete step and contact schedules. For each, alternate ball simulation with whole-body inverse kinematics over the window. Adjust root trajectory, facing, foot placement and contact timing together. Check support and center-of-mass motion, takeoff impulse, airborne gravity, joint reach, shoe roll, hand support and swept clearance between players. Reject infeasible candidates before ranking smoothness and intent fit.
5. **Commit only the near future.** Advance a few ticks and replan from the realized state. A held ball follows a feasible grip. On release, physics owns position, spin, gravity and impacts until a valid touch. Track possession separately from contact through dribbles, tips and loose balls. Resolve simultaneous touches deterministically. Derive scores and whistles from realized events. If a catch fails, try an earlier plant or another pass before commitment. After commitment allow a miss or loose ball. Bound attempts and report unsatisfied requests. Never move the ball retroactively.
6. **Record once.** Use integer 120 Hz ticks, stable IDs, independent seeded streams and deterministic tie breaks. Save inputs, versions, decisions, attempts and committed states. Sample continuous motion at output times. Preserve discrete transitions and cuts. Require identical event ticks and common-time states at 24, 30 and 60 fps on the pinned build.

## Delivery after the experiment

Assume three to four contributors spanning animation, physics and gameplay, graphics, and data infrastructure, with basketball review at milestones. The stages below add 88–150 person-weeks, for a provisional total of **100–168 person-weeks including the experiment**. Re-estimate after each milestone.

| Stage and lead | Dependency and deliverable | Exit check |
| --- | --- | --- |
| 1 · Motion and physics, 18–30 | After a win, harden the prototype, asset calibration, motion authoring, collision, ball dynamics, replay and inspection tools. | Repeat the benchmark across body extremes, interrupted actions and long sequences. Audit foot, grip and flight failures. |
| 2 · Gameplay, 22–36 | After stage 1, build full teams, playbooks, autonomous tactics, rules, officials, clock, event search and restarts. | Sweep supported scenarios and adversarial contacts. Review ten-player spacing, reaction delays, repetition, outcomes and failure rates. |
| 3 · Graphics, 20–34 | Once stage 1 fixes the recording contract, work alongside gameplay on rig evaluation, procedural venues and kits, crowds, lights, cameras, effects and rendering. | Review synchronized skinned clips across venues. Compare close views with the motion benchmark and verify camera calibration. |
| 4 · Data and operations, 20–34 | After evaluated poses and events stabilize, build labels, exporters, public interfaces, worker scheduling, cache, verification, examples and distribution. | Independent consumers load fixtures and regenerated outputs. Interrupt and resume a distributed run without duplicates. |
| 5 · Integration and QA, 8–16 | After all four stages, shadow existing recipes, run transfer tests and rehearse migration. | Pass the compatibility checks below and demonstrate rollback. |

## Compatibility and release

Use a versioned recording of simulation ticks and a [shared sampled world](WORLD_TIMELINE.md) for every camera. Evaluate the skinned rig once per frame for final landmarks and transforms. Preserve the original simulation pose separately. Each view computes distortion, occlusion, visibility, masks and overlay effects. Generate all exports from validated [master records](LABELS.md).

| Surface at the reference revision | Evidence required before switching |
| --- | --- |
| 38 starts, 23 outcomes, four courts, five defenses | Exercise each supported option and valid combinations, required events, autonomous play, cut boundaries and exhausted retries. Compare distributions across seeds. |
| Four environments, 13 camera presets plus director | Test single and synchronized rigs, camera reordering, video-only and labeled jobs. Require common 3D tracks, subpixel reprojection on calibrated fixtures and nonempty masks where expected. |
| 11 CLI commands and 17 Python exports | Run existing consumer workflows against new adapters. Read legacy GT-only clips and world archives. Exercise slicing, relabeling, verification and portable Blender scene handoffs. |
| Nine format flags and dataset delivery | Validate detection, pose, tracking, court, ball, events, actions, masks, crops and optional play-by-play against consumers. Check Hugging Face hybrid shards, split isolation and grouped views. |
| Local and distributed production | Test prepare, CPU build, GPU render and finish independently. Version cache keys by inputs, assets and implementation. Resume atomically. Reuse simulation for cosmetic changes and rendered frames for extra formats. Invalidate movement for geometry changes. |

Run old and new jobs into separate stores. Compare GPU hours per usable hour, peak memory, rejection rates and label integrity on the same hardware. Require production cost within 20% of current and repeat the blinded review on complete five-on-five possessions. Compare real-only, synthetic-only and mixed training on held-out real broadcasts with equal training budgets. Report uncertainty separately from motion preference.

Keep production on the current release until parity passes. Canary one isolated dataset shard, then a full recipe. Pin each dataset to one engine version. Preserve prior manifests, artifacts and executable images. On regression, stop routing new work, quarantine affected shards and resume the prior release from its own checkpoints. Guarantee replay within a pinned version. Expect new trajectories from the same seed across versions.
