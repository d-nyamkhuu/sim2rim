# Record and inspect a possession

The opt-in replay path runs the existing game, procedural animation, ball physics and pose cleanup at **120 ticks per second**. Each output rate samples the same solved timeline. A browser can inspect a recorded possession offline without Blender or a local server. The procedural baseline bypasses both external motion libraries. Matching, contact solving and autonomous decisions are opt-in. The existing generation path keeps its defaults.

## Reproduce the contested layup

From the repository root, run this command with the project environment active.

```bash
python -m sim2rim replay --out out/replays/layup \
  --start horns_split --seed 1 --duration 6 --outcomes make_layup \
  --require-event made:layup --max-event-attempts 1
```

Open `out/replays/layup/index.html`. The page embeds all 720 ticks and opens on the shot. Use **Space** to play or pause, **← / →** to step one tick and the slider to scrub. Drag to orbit and scroll to zoom. Choose **Court** for context or **Follow ball** to track the play. Select a row in **Events** or **Checks** to jump to that tick. The green markers indicate planted feet.

| Tick | Time | What to inspect |
| ---: | ---: | --- |
| 438 | 3.650 s | The cutter catches the return pass and gathers. |
| 476 | 3.967 s | The defender's hand comes within about 31 cm of the ball centre. |
| 484 | 4.033 s | The nearest hand landmark overlaps the ball by about 4.8 cm. |
| 498 | 4.150 s | The shooter releases. The ball enters free flight. |
| 558 and 573 | 4.650 and 4.775 s | Two rim contacts change the ball trajectory. |
| 575 | 4.792 s | The basket registers. |

The contact checks report extrema across the clip. For a held ball the calculation compares the closest wrist, palm or midpoint with the ball surface. A positive gap means separation. Overlap estimates penetration. Foot slide uses the realism scorecard's lower horizontal speed of heel and toe for each continuously planted foot, excluding cuts and airborne frames. These checks measure skeletal landmarks. For mesh measurements, attach a pose audit as described below.

## Compare matched and solved motion

Build the [synthetic v3 catalog](MOTION_CATALOG.md) with `python -m tools.motion_catalog` if it is missing. Run the same possession with both optional pose stages enabled.

```bash
python -m sim2rim replay --out out/replays/solved \
  --start horns_split --seed 1 --duration 6 --outcomes make_layup \
  --require-event made:layup --max-event-attempts 1 \
  --motion-catalog datasets/synthetic_motion_v3 --solve-contacts \
  --cache-dir out/replay-cache
```

The [matching workflow](MOTION_MATCHING.md) saves the original ticks in `baseline.npz`, applies matching followed by [contact solving](CONTACTS.md), and writes the resulting ticks to `replay.npz`. Both stages leave the ball trajectory and game events intact. Each stage also works on its own. The viewer opens both tracks together. To compare saved recordings of equal length on the same court, run the following command.

```bash
python -m sim2rim replay --out out/replays/comparison \
  --load out/replays/solved/replay.npz --compare out/replays/solved/baseline.npz
```

Select the **Replay** or **Baseline** label to change which track supplies the timeline, frame details and camera target. Both panels share one tick, orbit, zoom and camera centre. Narrow screens stack the panels. Turn on **Volumes** to see the solver’s height-scaled collision spheres. Pink marks the deepest intersecting pair for each pair of actors. Selecting **Body overlap** turns the overlay on automatically.

**Scorecard** uses the [batch scorecard](../tools/realism/scorecard.py) gates on each action in the selected recording at 120 Hz. A row shows the pooled statistic and jumps to the most severe contributing tick, actor and side where applicable. A tied maximum uses the earliest tick. The optional range-of-motion gates require the local reference envelope. The palm-gap gate pools nearby palms, while **Checks** uses the closest hand landmark. A tight match on the latter can still leave a poor supporting-hand grip.

### Rebuild the comparison with pose audits

With the v3 catalog, exported human assets and Blender available, run this command from the repository root. The script uses the active environment’s `bpy` if available, or the Blender executable specified by `SIM2RIM_BLENDER` or on your path.

```bash
python -m tools.realism.review_layup
```

Open `out/replays/layup-comparison/index.html`. The script verifies unchanged events and ball tracks, then runs all 38 pose rules on player 0 in each recording with the same body model. Use `--model assets/humans/MODEL.npz` to select a different exported body. The HTML embeds the worst tick for each flagged rule in **Pose audit**. It displays the recorded skeleton, so use the adjacent `replay-audit/results` and `baseline-audit/results` directories for full measurements.

For other recordings, pass each `replay.npz` as the first argument to [audit_clip.py](../tools/realism/audit_clip.py). Supply the corresponding output directories to `sim2rim replay` with `--pose-audit DIR` and `--baseline-pose-audit DIR`. The viewer rejects reports from different audited inputs, including a different pose with the same seed and tick count.

`Replay.metadata["matching"]` records selected clips and the comparison with procedural motion. `Replay.metadata["contacts"]` compares measurements immediately before and after solving. With both stages enabled, the solver’s input is the matched pose. Diagnostics use tick indices even when `Replay.sample(fps)` converts public events to output frames.

Use `--autonomous` to experiment with player decisions. The default opening in this mode is halfcourt. Explicit outcomes, outcome weights and requested events take priority and use directed play. Active decision diagnostics are available under `Replay.metadata["strategy"]`.

## Reuse the recording

The command also writes `replay.npz`. Rebuild the viewer with an updated template without simulating again.

```bash
python -m sim2rim replay --load out/replays/layup/replay.npz --out out/replays/layup
```

For numerical analysis, load the archive and sample it at any positive video rate that yields at least one frame.

```python
from sim2rim.sim.replay import Replay, record

play = Replay.load("out/replays/layup/replay.npz")
for fps in (24, 29.97, 30, 60):
    result = play.sample(fps)
    shot = next(e for e in result["events"] if e["type"] == "shot")
    print(fps, shot["tick"], shot["t"], shot["frame"])

stepback = record(duration=4, seed=1, start="stepback_three")
stepback.save("out/replays/stepback.npz")
```

The archive stores the version, clock, court geometry, actors, selected attempt, events, game state labels and dense arrays. Loading requires no pickle or active game object. The optional metadata field preserves compatibility with older version 1 recordings. A cached timeline carries the roster and defense scheme needed to prepare a scene without reconstructing a live game. The HTML rounds display positions to 0.1 mm. Use the archive for measurements.

## Use the clock in the existing pipeline

```bash
python -m sim2rim simulate --fixed-clock --out out/stepback24 \
  --start stepback_three --seed 1 --duration 4 --fps 24 --pace 1 \
  --court nba --defense man --env outdoor --no-overlay --formats events
```

The same flag works with `generate`, `dataset` and `bulk`. Python callers can use `simulate(..., fixed_clock=True)` or `ClipConfig(fixed_clock=True)`. Fixed mode adds `clock` to `scene.json` and timestamps to `gt.npz`. A fixed-clock run has a separate cache fingerprint. The pipeline copies replay diagnostics to `scene.json` under `replay_metadata`.

The flags `--motion-catalog PATH`, `--solve-contacts`, `--autonomous` and `--cache-dir PATH` each imply the fixed clock. The Python arguments are `motion_catalog`, `solve_contacts`, `autonomous` and `cache_dir`. Use the same cache directory for repeated runs, or set `SIM2RIM_CACHE_DIR` for fixed-clock jobs. The first run computes all 120 ticks per second. The cache stores independent recordings for simulation, matching and solving. Output FPS, camera and jersey changes can reuse all three. Changing the catalog contents invalidates matching and solving. Stage keys include simulation parameters, relevant source code and upstream inputs. A cache hit returns the saved roster instead of a live `game` in the sampled result.

## Timing contract

- Tick zero represents the first visible simulation step after warmup. Each tick stores the resulting world state and events raised during that step. The archive uses zero-based ticks, including selection and gather indices.
- Video frame `i` samples `i / fps` seconds. Frame counts use the project's existing nearest-integer rounding. The final state is held until the clip ends if necessary.
- Joint and ball positions and velocities interpolate linearly. Headings and ball orientations take the short arc. Labels and possession reflect the most recent tick. A cut blocks interpolation and appears once on the first available sample at or after the cut. Cuts after the final video sample remain in the recording and do not flag an earlier frame.
- Output events retain their exact `tick` and `t`. The derived `frame` is the first sample at or after the event, clamped to the final frame for events past the last sample. Several events can share a video frame.
- Camera tracking, visibility, rendering and downstream labels remain separate from this simulation clock.

Run the focused tests with `python -m unittest tests.test_fixed_replay tests.test_replay_sampling tests.test_fixed_pipeline tests.test_replay_stages tests.test_replay_viewer`. The seed-1 stepback regression checks the whole trajectory at times shared by 24, 30 and 60 FPS, event indices at 29.97 FPS and archive round trips.
