# Record and inspect a possession

The opt-in replay path runs the existing game, procedural animation, ball physics and pose cleanup at **120 ticks per second**. Each output rate samples the same solved timeline. A browser can inspect a recorded possession offline without Blender or a local server. This path bypasses both external motion libraries. The existing generation path keeps its defaults.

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

The contact checks report extrema across the clip. For a held ball the calculation compares the closest wrist, palm or midpoint with the ball surface. A positive gap means separation. Overlap estimates penetration. Foot slide uses the realism scorecard's lower horizontal speed of heel and toe for each continuously planted foot, excluding cuts and airborne frames. These are skeletal diagnostics. A mesh audit and the short-window contact solver are still pending.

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

The archive stores the version, clock, court geometry, actors, selected attempt, events, game state labels and dense arrays. Loading requires no pickle or active game object. A restored timeline supports analysis and visualization. The renderer still creates a live game from the requested options. The HTML rounds display positions to 0.1 mm. Use the archive for measurements.

## Use the clock in the existing pipeline

```bash
python -m sim2rim simulate --fixed-clock --out out/stepback24 \
  --start stepback_three --seed 1 --duration 4 --fps 24 --pace 1 \
  --court nba --defense man --env outdoor --no-overlay --formats events
```

The same flag works with `generate`, `dataset` and `bulk`. Python callers can use `simulate(..., fixed_clock=True)` or `ClipConfig(fixed_clock=True)`. Fixed mode adds `clock` to `scene.json` and timestamps to `gt.npz`. A fixed-clock run has a separate cache fingerprint. Generating at low output FPS still incurs all 120 simulation steps per second. For repeated analysis, sample one recording in memory.

## Timing contract

- Tick zero represents the first visible simulation step after warmup. Each tick stores the resulting world state and events raised during that step. The archive uses zero-based ticks, including selection and gather indices.
- Video frame `i` samples `i / fps` seconds. Frame counts use the project's existing nearest-integer rounding. The final state is held until the clip ends if necessary.
- Joint and ball positions and velocities interpolate linearly. Headings and ball orientations take the short arc. Labels and possession reflect the most recent tick. A cut blocks interpolation and appears once on the first available sample at or after the cut. Cuts after the final video sample remain in the recording and do not flag an earlier frame.
- Output events retain their exact `tick` and `t`. The derived `frame` is the first sample at or after the event, clamped to the final frame for events past the last sample. Several events can share a video frame.
- Camera tracking, visibility, rendering and downstream labels remain separate from this simulation clock.

Run the focused tests with `python -m unittest tests.test_fixed_replay tests.test_replay_sampling tests.test_fixed_pipeline`. The seed-1 stepback regression checks the whole trajectory at times shared by 24, 30 and 60 FPS, event indices at 29.97 FPS and archive round trips.
