# Inspect a possession at 120 Hz

Install the production extra with `python -m pip install -e '.[production]'`. To record a reproducible play, run

```sh
python -m sim2rim replay --start stepback_three --seed 1 --duration 4 \
    --require-event shot --out out/shot
```

Open `out/shot/index.html` directly in a browser. The file includes the court, actor tracks and timeline and works offline. The inspector opens at the first shot when one exists. Drag to orbit, scroll to zoom, press Space to play and use the arrow keys to step by one tick. Click an event to seek. **Checks** shows hand gaps, overlaps and foot slide. **Volumes** displays the collision spheres and highlights overlaps. **Scorecard** links failed action checks to the corresponding peak poses. These are geometric review aids, and mesh contact may differ. Per-frame checks such as foot slip measure the change between consecutive samples. Their results at 120 Hz can differ from checks on exported video frames at a lower FPS.

## Reopen saved motion

```sh
python -m sim2rim replay --load out/shot/replay.npz --out out/reopened
```

The command accepts Sim2Rim v1 archives, including recordings saved before the engine rewrite, and native full-court game archives from `sim2rim.engine`. Loading leaves the input unchanged and writes only the viewer. It rejects simulation flags. Use a saved file to recover the original movement exactly. Generating from a seed uses the current engine. A required event can select a later candidate seed, recorded in the clock and shown by the viewer.

## Inspect two selected tracks

```sh
python -m sim2rim replay --start stepback_three --seed 1 --duration 4 \
    --solve-contacts --cache-dir out/cache --out out/refined
python -m sim2rim replay --load out/refined/replay.npz \
    --compare out/refined/baseline.npz --out out/pair
```

Optional `--motion-catalog PATH` and `--solve-contacts` passes also save the original `baseline.npz`. The two views share a tick and a camera. Click either track label to select its timeline, seed and frame details. Both tracks must use the same court and tick count. With an explicit `--compare` file, a new recording saves that comparison as `baseline.npz` instead. Recording again without a comparison removes an unchanged baseline created here by the CLI. A hidden checksum file identifies that archive.

## Pose audits

To measure a player on a fitted mesh, use Blender with the production dependencies available to its Python interpreter and a baked human archive. From the source checkout, replace `MODEL` with the model's filename stem and use a new output directory.

```sh
blender -b --factory-startup --python-exit-code 1 -P tools/realism/audit_clip.py \
    -- out/shot/replay.npz assets/humans/MODEL.npz --player 0 --output out/shot-audit
python -m sim2rim replay --load out/shot/replay.npz --pose-audit out/shot-audit \
    --out out/audited
```

Select **Pose audit** to jump to each flagged rule's worst tick. With a second track, pass its own report using `--baseline-pose-audit DIR`. The inspector checks the recording identity, player, tick and action to reject stale reports.

## Sample a recorded timeline in Python

```python
from sim2rim.sim.replay import Replay, record

play = record(start="stepback_three", duration=4, seed=1)
play.save("out/example/replay.npz")
saved = Replay.load("out/example/replay.npz")
video = saved.sample(29.97)
print(saved.clock, video["events"][0])
```

All new recordings use the same 120 Hz simulation and pose stages as the production bridge. By default, both native and v1 archives sample every frame time strictly before the end of the stored ticks, including the last partial frame. The output count is the ceiling of `ticks × fps / 120`. A selected event that falls after the last sample stays in the event log without a visible selection. Continuous poses interpolate between ticks except across a cut. Each event keeps its native tick and time, and its output frame is the first sample at or after the event, clamped to the last frame for trailing events. The archive stores full precision. Only the viewer rounds display coordinates.

## Trim a prepared clip

The `slice` command takes a prepared clip directory containing `scene.json` and `gt.npz`. For a synchronized rig, select a view such as `out/game/views/broadcast_main`. Use a separate output directory.

```sh
python -m sim2rim slice out/game --start-frame 2 --end-frame 24 --out out/window
```

Both endpoints are inclusive, starting at frame zero. At 6 fps this keeps 23 frames and 460 native ticks. An event at source tick 42 becomes tick 2. At fractional frame rates the first native tick may follow the first frame by `clock.tick_offset_s` seconds. The event time is `tick / tick_hz + tick_offset_s`.

The new scene and world retain the game and shot clock readings. A hold already in progress begins at frame zero, with the pivot and accumulated steps intact. Original frame and tick offsets, selection and full-recording diagnostics are under `replay_metadata.origin`. Events after the last visible sample remain on the native clock with `observed=false`. An event selection requires a visible sample.

A prepared slice can be relabeled with `python -m sim2rim relabel out/window` using Blender. For a rendered view the slice also copies each complete RGB or ID image sequence and renumbers scoreboard annotations. A Python camera hook discards these image passes because the original pixels may no longer line up with the camera. Relabeling can regenerate an overlay from a complete RGB sequence. A missing sequence still permits geometry-only labels.

To reproduce the frame timing of a pre-rewrite v1 export, use `saved.sample(25, legacy_timing=True)`. This rounds `duration × fps` to the nearest integer and keeps the old selection frame even when the event lands beyond the final sample. For a 0.25 second recording at 25 fps this returns six frames. The default returns seven.
