# Shared world timeline

Every prepared clip has one `world.npz` at the clip root, including synchronized rigs. The [fixed replay](FIXED_REPLAY.md) stores simulation ticks. The world archive stores the samples at the requested video rate, their cameras and the actor appearance selected for rendering. It uses NumPy arrays and JSON and loads without pickle or Blender.

```bash
SIM2RIM_MOCAP=0 python -m sim2rim simulate --out out/world-demo \
  --fixed-clock --cache-dir out/world-cache --duration .1 --fps 30 \
  --seed 1 --court nba --start inbound --env outdoor \
  --cameras broadcast_main,tactical_wide --lens-distortion --formats events
```

```python
from sim2rim import Clip
from sim2rim.camera import project

clip = Clip("out/world-demo")
world = clip.load_world()  # also available from any clip.views[i]
print(world.meta["pose_source"], world.meta["events"])
view = world.view("tactical_wide", rendered=True)
i = 0
uv, depth = project(view["cam_K"][i], view["cam_R"][i], view["cam_t"][i],
                    view["joints"][i, 0], view["dist_coeffs"][i])
```

## Version 1

Coordinates use metres, the floor at z = 0, the court centre at the origin and +x toward the right basket. Frames are zero-based. `T` is the output frame count and `N` includes referees.

| Field | Meaning |
| --- | --- |
| `metadata` | JSON with version, court dimensions, seed, clock and selection when available, people and appearance, teams, labels, events, camera names and shot kinds. Asset paths use the same portable tokens as the scene. |
| `timestamps`, `track_ids` | Seconds for each of T frames and N stable actor IDs in array order. |
| `joints`, `landmarks` | T × N × 29 × 3 input pose and final anatomical points. Both use the joint names in metadata. |
| `bone_transforms` | T × N × 21 × 3 × 4 affine matrices. For each pair in `meta["bones"]`, the local origin maps to the head and local (0, 1, 0) to the tail. The transverse axes use a deterministic roll convention. |
| `rig_transforms` | After a full Blender labels pass, T × total bone count × 3 × 4 evaluated world matrices including scale. Concatenate the bone lists in `meta["rigs"]` in actor order. |
| `foot_contact`, `hand_ball_gap` | Left and right simulation plant flags and signed distances in metres from the nearest wrist, palm or midpoint to the ball surface. A negative gap estimates skeletal penetration. Mesh contacts require a separate audit. |
| `ball_pos`, `ball_vel`, `ball_quat`, `ball_holder` | Shared ball trajectory, orientation and possession. Ball states and timed interactions are in the JSON metadata. |
| `<camera>/cam_K`, `cam_R`, `cam_t`, `dist_coeffs` | OpenCV projection arrays under each camera prefix. Distortion coefficients are present when enabled. Other camera arrays retain the names from `gt.npz`. |

Preparation writes `pose_source="simulation"`. A complete labels pass evaluates skinned facial landmarks, rig corrections and bone transforms once per frame and atomically publishes `pose_source="rendered"`. Video-only jobs retain the simulation pose. Partial frame passes carry sparse overrides in their label records. They leave the complete world archive unchanged.

Each view computes ray visibility, projected boxes, lens warping, instance masks and scorebug occlusion separately. The same named camera gets the same track alone or at any position in a rig. Lighting and venue geometry can depend on the complete rig, so RGB identity across different rigs is not guaranteed.

Per-view `scene.json` and `gt.npz` remain available for existing consumers. `gt.npz` contains the input pose so a repeated rig build does not apply corrections twice. For new clips edit the timeline or use `Clip.slice(..., camera_hook=...)` to make a new prepared view. Editing only a per-view GT copy cannot change the shared world. The close-camera tool updates both files. Legacy GT-only clips still work. Hugging Face annotation shards store one world archive per multiview group in each shard that needs it.

## Reuse

- Set `--cache-dir` to reuse the fixed-clock simulation across scene builds. Rerandomizing the jersey or changing cameras leaves matching simulation inputs reusable. The scene and renderer still run for a new appearance.
- On the same output path, change only `--formats` to add formats from saved master records. The pipeline retains existing exports. A subset needs no extra work. In decoupled runs the extra writes happen in `finish`. This also works after pruning the raw passes. Crop export needs original RGB frames. Masked COCO and court lines need the decoded instance PNGs. Missing required inputs raise an error.
- Completion markers include upstream replay keys where available and keys for sampled world inputs, cameras, render, master labels and formats. They cover relevant source files, portable scene assets and configuration. A marker from an older clip without these keys follows the legacy resume checks.

## Regression tests

Run `python -m unittest tests.test_world` for the archive, projection, slicing, legacy override, shard and cache tests. For the optional end-to-end test, use a Python environment with the project dependencies, importable Blender Python (`bpy`), MakeHuman base data and a working graphics backend for Workbench ID rendering. The test uses Cycles on CPU and requires no MPFB extension.

```bash
SIM2RIM_MOCAP=0 SIM2RIM_DEVICE=cpu SIM2RIM_TEST_BLENDER=1 \
  python -m unittest tests.test_world.WorldTests.test_blender_shared_pose_and_masks
```

The fixture uses seed 1, an outdoor NBA inbound, three fixed-clock samples at 30 FPS and 320 × 180 distorted views. It compares `tactical_wide` alone and second after `broadcast_main`. It checks evaluated rig transforms, final 3D landmarks, reprojection of people and ball, full master records and decoded masks. A nonempty foreground check prevents a broken ID renderer from passing by returning identical blank masks.
