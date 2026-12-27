# Blender rendering

Run the renderer from a separate Python process. It starts an empty Blender scene and resets the current Blender session. The simulation and annotation commands can run without Blender. The tested renderer uses Python 3.13, NumPy, `bpy==5.3.1`, and an FFmpeg executable with libx264 on PATH. Image distortion also uses Pillow. Use an interpreter with a matching Blender wheel for the host platform.

## Render a recording

```sh
python -m sim2rim.engine.render play.npz clip.mp4 --device gpu --preset hd --fps 24 --venue arena --view broadcast
python -m sim2rim.engine.render play.npz frame.png --start 31 --preset final --view side --venue outdoor
```

The input is a `rim.replay/1` archive. PNG renders one selected frame. MP4 renders silent H.264 video in BT.709 with a temporary PNG sequence on the destination filesystem. The output replaces the requested path once complete. Forward stderr and check the process exit code. The default device is CPU. GPU mode searches for an available Cycles backend and fails if none is detected. The NVIDIA L4 configuration uses OptiX for tracing and GPU Open Image Denoise.

| Preset | Width | Height | Cycles samples |
| --- | ---: | ---: | ---: |
| quick | 640 | 360 | 3 |
| preview | 960 | 540 | 6 |
| hd | 1280 | 720 | 12 |
| final | 1920 | 1080 | 32 |

The defaults are `--preset preview --view side --venue arena --fps 24`. The other venues are `practice`, `outdoor` and `showcase`. The rendering venue controls presentation. The recording fixes physical dimensions before rendering. For example, create a WNBA game with the smaller ball and a fan-shaped board in a practice gym.

```sh
python -m sim2rim.engine.game --scenario live --court wnba --board-shape fan --environment practice --out practice.npz
python -m sim2rim.engine.render practice.npz still.png --venue practice --view side
```

The native and production paths share the league presets in [CourtSpec](../sim2rim/core/court.py). WNBA ball radius is 0.1155 m. The three other presets use 0.1194 m. All four use a 3.048 m rim height, including the production FIBA preset. The front face sits 0.375 m behind the FIBA rim centre and 0.381 m behind the other rims. Both board shapes have a 0.05 m thickness. Native hardware masks include opaque frame, padding and support but omit clear glass and net cord.

The simulation uses the `environment` setting to locate the ball containment walls. In `gym` and `practice`, they sit 2.25 m beyond the baselines and 1.60 m beyond the sidelines. The other presets use a 4 m apron. These limits are collision boundaries. Venue scenery is decorative.

`--start N` is a zero-based frame index at the requested output rate. `--frames N` limits the length of a video or Blender scene. The renderer plans the full camera track before selecting the interval. For lens distortion, supply `--distortion K1 K2 P1 P2 K3` in the same order as the label exporter. The default is an undistorted pinhole camera.

## Prepare a standalone animated scene

```sh
python -m sim2rim.engine.render play.npz play.blend --view side --venue practice --preset hd --fps 24
blender -b play.blend -o //frames/frame_#### -a
```

The compressed scene includes the camera, lighting, geometry, keyed ball rotation, and absolute player shape keys for every sampled frame. The first output frame is Blender frame 1. A stock Blender installation can open the scene without the Python package or the input replay. The file grows with the number of players and frames. Large clips can be prepared in sections with `--start` and `--frames`. Lens distortion is applied after rendering and is available only in the PNG and MP4 paths.

## Pipeline integration

The runner can register `sim2rim.engine.render.configure_parser(subparser)` and invoke `args.run(args)` in a dedicated process. A scheduler can also launch `[sys.executable, "-m", "sim2rim.engine.render", ...]` directly. Importing the renderer module to inspect presets does not load Blender.

```python
from sim2rim.engine.render import PRESETS, VENUES
from sim2rim.engine.camera import VIEWS
from sim2rim.engine.world import annotate

width, height, samples = PRESETS["hd"]
labels = annotate(replay, views=("broadcast",), fps=24, width=width, height=height)
```

Use identical frame rate, view, image dimensions and lens coefficients for rendering and annotation. Select the same output interval from the labels when slicing a clip. The Blender renderer uses the calibrated 36 mm horizontal sensor and world transform from `sim2rim.engine.camera.camera_track`. Player shape keys and facial landmarks are evaluated by `sim2rim.engine.skin.skin`. Both viewers integrate the same world-space spin at 120 Hz. The model estimates launch spin from the event and speed, reduces it over time, and applies angular impulses at fractional contacts with the floor, rim, board or wall. A catch arrests free spin. The net dampens rotation, and a camera cut resets orientation. The model keeps gravity-only parabolic motion between impacts. It omits aerodynamic drag and Magnus lift, and spin does not feed back into the rebound trajectory.
