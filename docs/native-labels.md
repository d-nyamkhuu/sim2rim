# Native training labels

Generate frames from a committed recording and write each view to its own directory.

```python
import json
from pathlib import Path
from sim2rim.engine.timeline import Replay
from sim2rim.engine.world import annotate, validate
from sim2rim.engine.export import export

replay = Replay.load("play.npz")
masters = annotate(replay, ("broadcast", "side"), fps=24, width=640, height=360,
                   masks=True, distortion=(-0.1, 0.01, 0., 0., 0.))
for view, master in masters.items():
    validate(master)
    folder = Path("dataset") / view
    paths = export(master, folder, ("coco", "mot", "court", "events", "masks"))
    (folder / "master.json").write_text(json.dumps(master, allow_nan=False))
```

Use the same replay, view, frame rate, resolution and distortion coefficients for rendering and annotation. Pass `video="side.mp4"` to `export` to include RGB frames under `images/`. Add `"crops"` to the format list for per-actor and ball images under `crops/`. This requires FFmpeg and ffprobe. Use constant-rate clips covering the entire replay. The decoder checks resolution, average frame rate, frame count and timestamps. Keep the same shot and crop settings throughout.

## Master records

`annotate` returns a dictionary keyed by camera name. Each value is a JSON-ready `rim.labels/1` record. Names come from `sim2rim.engine.camera.VIEWS`. A single name also works. The director changes shots every three seconds and at replay cuts. Views share one evaluation of the skinned geometry per time step.

- The header gives `view`, `width`, `height`, `fps`, `ticks`, `masks`, replay `meta`, `actors`, ordered `joints`, world-space `court` landmarks and `events`. Events preserve the original 120 Hz tick and the first sample on or after that tick, capped at the final frame.
- Each item in `frames` has a zero-based `frame`, `time` in seconds, `camera`, `players` including officials, `ball` and projected `court`. Coordinates are metres from court centre with +Z up. East is +X and north is +Y.
- The camera uses `X_camera = R @ X_world + t` with right, down and forward axes. Divide by depth, apply Brown–Conrady distortion in `(k1,k2,p1,p2,k3)` order, then apply `K`. Pixel centres begin at (0.5, 0.5). The default lens has zero distortion.
- Each actor has its roster `id`, evaluated `xyz`, original sampled `simulation_xyz`, left/right `feet` and `hands` flags and a list of 2D `keypoints`. Ball `xyz` is one point. Its `keypoints` list has one element and `owner` is -1 for a free ball.
- Image landmarks are `[u, v, visibility]`. A 0 means outside the frame or behind the camera, 1 means occluded and 2 means visible. Depth tests allow for interior joints beneath the skin. The software rasterizer uses the player meshes, opaque basket hardware and a sphere of the court's ball radius (11.94 cm, or 11.55 cm for WNBA). Visibility estimates exclude crowd, venue graphics and net strands. They can differ at subpixel silhouettes, seams and through transparent surfaces.
- `bbox` gives integer left, top, width and height of the visible pixels. Empty regions have four zeroes. Optional `mask` uses uncompressed COCO runs with `size=[height,width]` and column-major `counts` starting with background. `validate` checks projections, event timing, identity, dimensions and run consistency.

## Exports

`export(master, destination, formats=("coco",), *, video=None)` validates the input and returns the generated paths. Use a fresh destination per view. Existing output files or subdirectories with the same name cause a conflict error. In label-only jobs, image references assume one-based filenames like `images/000001.png`.

| Format | Output |
| --- | --- |
| `coco` | `coco.json` with person and basketball boxes, 17-point person poses, track IDs and optional segmentations. Use `person_keypoints.json` for person-only keypoint evaluation |
| `yolo` | Normalized class and centre boxes under `labels/` |
| `pose` | Normalized 17-point person poses under `pose/labels/` in COCO order |
| `mot` | `gt/gt.txt` and `seqinfo.ini` with one-based frame, person ID and image coordinates |
| `tracknet` | `tracknet.csv` with integer zero-based frame and pixel indices, visibility 1 for visible centres and 0 otherwise. Corresponding images use `tracknet/0.png` etc. |
| `court` | `court.json` with shared world coordinates, frame calibration and projected landmarks |
| `events` | `events.json` preserving the sampled event records |
| `actions` | `actions.json` with half-open possession, foot plant and hand contact intervals split at camera cuts recorded in the replay |
| `play_by_play` | `play_by_play.txt` with elapsed game-event times and actor roles |
| `masks` | `masks.json` keyed by frame and actor, requires `masks=True` |
| `crops` | Visible RGB regions grouped by track and numbered by frame, requires matching video |

YOLO `data.yaml` files refer to the same single clip for training and validation. Replace those entries with disjoint match sets before evaluating models. COCO, YOLO and MOT omit empty boxes. Detection class 0 denotes people, including officials, and class 1 denotes the ball in YOLO. COCO adds one to those class IDs. MOT uses person class 1 throughout. COCO and MOT tracks add one to the master actor ID.

Court measurements follow [NBA Rule 1](https://official.nba.com/rule-no-1-court-dimensions-equipment/), [WNBA Rule 1](https://cdn.wnba.com/sites/4/2025/04/2025-WNBA-Official-Rule-Book.pdf), the [NCAA court diagram](https://ncaaorg.s3.amazonaws.com/championships/sports/basketball/rules/men/PRXBB_CourtDiagram.pdf) and [FIBA Article 2](https://assets.fiba.basketball/image/upload/documents-corporate-fiba-official-rules-2024-v10a.pdf).
