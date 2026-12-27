# Visual checks

Run from the repository with the production dependencies. The overhead and
side-view video also uses Matplotlib. Encoding and gallery validation use
FFmpeg and ffprobe. For Blender checks, install shared assets and configure
the executable as described in [production setup](PRODUCTION.md).

## Inspect joint motion in Blender Workbench

Run these commands in a separate Python process with the production dependencies,
`bpy`, a display and FFmpeg with libx264. On a headless Linux worker prefix each
command with `xvfb-run -a`. Workbench draws the sampled joints and ball with simple
geometry and needs no character, clothing or texture files.

```sh
python -m tools.preview_motion out/shot.mp4 --seed 13 --outcome make_jumper --frames 60
python -m tools.preview_motion out/drive.mp4 --start behind_back_drive --view oblique --frames 60
python -m tools.preview_motion out/wide.mp4 --clip out/prepared --view wide --actors 0 1 4 --first 6 --frames 48
```

Direct simulation defaults to a six-second NBA halfcourt play in an arena at
24 fps with seed 1. To inspect exact production samples, pass the directory
containing `scene.json` and `gt.npz` to `--clip`. That mode preserves the clip's
frame rate. Frame indices start at zero. The default view tracks actor 0 in
teal with actor 1 in slate if present. List actor IDs in the desired order to
change the tracked player. The wide sideline view locks the camera to show
court movement and the shot arc. Use the production renderer for finger
contacts, cloth motion and final geometry checks.

## Inspect motion without Blender

```sh
python tools/topdown.py --start halfcourt --outcomes make_three --dur 6 --out out/three.mp4
python tools/sweep.py 0,1 15
python tools/scenario_check.py 1 6
python tools/motion_metrics.py 1 1.5
python tools/motion_metrics.py --showcases 1
python tools/motion_metrics.py --tactics 1
python tools/motion_metrics.py --officiating 1
```

The sweep checks five opening modes against 23 possession outcomes per seed.
Free throws play first and leave the requested outcome queued for the next
possession. A short clip can end before that action. The report distinguishes
observed results from geometry errors and simulation failures. Any miss or
error returns a nonzero exit code. The tactical
wall metric uses the minimum gym wall distances before the renderer places
the camera. The [synthetic catalog](MOTION_CATALOG.md) has its own preview.

Two reports cover the whole repertoire.

```sh
python -m tools.action_coverage --out out/action-coverage.json
python -m tools.motion_inventory out/native.json
```

The coverage report gives a clip request, frame and player for each action and
movement label. The inventory measures 120 Hz poses by start, outcome and
action. Add `--motion-catalog PATH --solve-contacts` to measure the optional
pose stages.

The [motion review tools](../tools/realism/README.md) score actions across
openings, compare off-ball spacing and check poses against local joint tracks.
The [footage guide](FOOTAGE.md) explains how to align two rendered clips with
a local video and inspect shooter, defender and off-ball motion frame by frame.

## Review the scenario gallery

```sh
python tools/build_scenario_gallery.py search
python tools/build_scenario_gallery.py all --clips inbound
```

Search runs on CPU. It selects event sequences, checks camera framing and
writes candidate settings to `out/_dev/scenario_gallery_v3/manifest.json`.
The second command renders, checks the video stream and writes a local
index under `out/scenario_gallery/`. Omit `--clips inbound` to render all
37 examples. Use `--force` to refresh existing results after engine changes.
The individual `render` and `publish` stages can also run separately.
Publishing rechecks all local videos against the manifest and writes only
to the local directory.

## Check production rendering

```sh
python tests/smoke_render.py out/smoke
python tools/lookdev.py first --set main --only outdoor --frames 1 --duration 0.1 --samples 1 --w 320 --h 180
python tools/contact_sheet.py out/smoke out/rendered.jpg
python tools/asset_sheet_kits.py
python tools/asset_sheet_floors.py
python tools/asset_sheet_logos.py
```

The smoke check renders one frame, opens the saved scene in Blender, and
checks the RGB, object IDs, instance masks, decoded video length, exposure
and visibility labels. Look development uses one-based frame numbers.

## Inspect skinned actors

```sh
python tools/pose_gallery.py prep out/smoke out/poses 0
GALLERY_ONLY=layup blender -b --factory-startup -P tools/pose_gallery.py -- render out/poses
GALLERY_ONLY=layup python tools/pose_gallery.py sheet out/poses
blender -b --factory-startup -P tools/portrait.py -- out/smoke 1 out/portraits 0 --mode kit
blender -b --factory-startup -P tools/debug_human.py -- out/smoke 0 1 out/person.png
blender -b --factory-startup -P tools/arm_stretch.py -- out/smoke
```

Omit `GALLERY_ONLY` from both commands to see all 89 base motions in
front and side views. Change the portrait mode to `face` for face and
whole-body images. The body inspector reports bone alignment and eye
positions and writes one image per view angle, here `out/person_0.png`,
`out/person_90.png` and `out/person_180.png`. The stretch check compares
animated bones with rest lengths.

Use the [Blender geometry exporters](../tools/realism/README.md#sample-rendered-geometry)
to inspect individual frames for arm and ball contact, body overlap, forearm
twist and differences between simulated lean and rendered pitch.
