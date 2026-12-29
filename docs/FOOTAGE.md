# Review local footage frame by frame

Install the production dependencies and FFmpeg with ffprobe and libx264. Use local footage you have permission to analyze. The tools only read the inputs. Review folders contain excerpts, annotations and a relative link back to the source. Keep these folders private where appropriate.

Create a study JSON file beside your clips. Each render directory must contain a production `scene.json`, `gt.npz` and the original `frames/rgb_0001.jpg` sequence. Use zero-based frame numbers and track indices throughout the JSON. The source uses its unrotated native pixel coordinates.

```json
{
  "plays": [{
    "key": "jumper",
    "title": "Wing jumper",
    "source": "source.mp4",
    "rate": "30000/1001",
    "release": 75,
    "previous": {"path": "before"},
    "updated": {"path": "after"},
    "first": 65,
    "last": 85,
    "knots": [[65, 674, 313], [85, 650, 338]],
    "span": 330,
    "cues": [[65, "Gather"], [75, "Release"]]
  }]
}
```

```sh
python -m tools.review_nba_frames study.json --out out/shooter
```

The first visible shot sets each render's anchor and player. To align any other event, including a clip without a shot, use e.g. `"updated": {"path":"after","frame":34,"player":0}` and set `release` to the corresponding source frame. The updated render must match the source cadence. The optional `rate` defaults to the updated frame rate. The optional inclusive source window defaults to the full aligned updated clip. The previous render uses the nearest frame by elapsed time. Outside its range the tile and measurements are absent.

Optional `knots` give the source close-up center as frame, x, y triples. The tool interpolates between knots. Set `span` to the height in pixels, otherwise it uses 45% of the image height. Add an optional `angles` CSV path with columns `source_frame,broadcast_deg` to compare observations with projected torso tilt from vertical. The render measure uses the midpoints of the hips and shoulders.

## Defender and off-ball review

For this command add `"defender": 1, "off_ball": 2, "tracks": "tracks.json", "court": "court.json"` to the play. Both renders must cover the entire track window at source cadence. The track rows set the window and crop centers instead of `first`, `last` and `knots`.

```sh
python -m tools.review_offball_frames study.json --out out/offball
```

Use one row per contiguous source frame, with its presentation timestamp in seconds. Actors are ordered defender first and off-ball player second. A single row looks like

```json
[{"frame":75,"t":2.5025,"actors":[{"guide":[610,326]},{"guide":[319,304],"hidden":true}]}]
```

Each actor can include `span` and `joints` (17 COCO triples of x, y, confidence). Supply a 3×3 homography from each tracked frame to the first view in the same order. An example for a single tracked frame is

```json
{"to_first_frame":[[[1,0,0],[0,1,0],[0,0,1]]]}
```

Registered ankle coordinates in pixels are blank for missing joints, confidence below 0.8 or `hidden` actors. Both simulations report distance to shooter, speed, velocity toward shooter and horizontal travel of the least-moving grounded heel or toe per foot. Ground contact requires both samples within 4 mm of the landmark's first-percentile floor height. Cuts, first frames and airborne intervals are excluded.

## Outputs

Open the new folder's `index.html` directly. Choose a play, jump to the anchor, step with the arrows or use Space to play at full, half or quarter speed. Each play has a `frames.csv` table of source times, aligned frames and measurements. The silent MP4 combines all plays at normal speed for the shooter and half speed for off-ball review. Use the JPEG viewer for exact source steps.
