# Solve recorded contacts

Pass `--solve-contacts` to a [fixed-clock replay](FIXED_REPLAY.md). The solve runs after optional motion matching and before video sampling. It edits only the 29-joint poses. The game root tracks, foot and possession labels, event ticks and every ball position, velocity and orientation remain as recorded.

For a comparison with the procedural layup, run this command from the repository root.

```bash
python -m sim2rim replay --out out/replays/layup-contacts \
  --start horns_split --seed 1 --duration 6 --outcomes make_layup \
  --require-event made:layup --max-event-attempts 1 --solve-contacts
```

The replay archive holds the measurements. A matching run uses its matched poses for the “before” column.

```python
from sim2rim.sim.replay import Replay

play = Replay.load("out/replays/layup-contacts/replay.npz")
print(play.metadata["contacts"])
```

## How the constraints interact

The solver takes five alternating passes over each continuous shot. Neighboring samples share corrections through short Gaussian filters and cubic transitions. The transitions extend about 90 ms into a swing or out of a hold. Cuts end all windows.

- A plant locks the quieter heel or toe in the horizontal plane. This allows a pivot while the heel lifts. A bounded relaxation removes sharp changes at swing entry and exit. Shoe pitch changes preserve the rigid foot triangle.
- A hand supporting a held ball targets the ball surface. A close second hand can support it too. At release and during flight, a penetrating pad can move outward. No hand is pulled toward a flying ball. Corrections fade into the surrounding movement.
- Whole-body collision spheres identify nearby actors and measure overlap. A free shoe can move aside. Otherwise the actors shift their weight with a smaller share assigned to the carrier. The ball also has clearance against head, torso and leg spheres.
- Unreachable hand and foot targets share the same pelvis correction. Planted legs have priority. Two-bone IK reconstructs arms and legs from the actor's measured height and original bend planes, with elbow and knee flexion capped at 150 degrees. The wrist follows the existing 85-degree bend limit. Each pass uses the wrist actually reached in the preceding pass.

## Reading the measurements

These values come from the six-second procedural run above. Maxima include all actors and all 720 ticks. A nonzero maximum records its tick under the metric name with `_tick` appended.

| Metric | Before | After |
| --- | ---: | ---: |
| `hand_gap_m`, maximum distance from a held ball to the nearest pad beyond its radius | 0.0180 | < 0.000001 |
| `hand_overlap_m`, maximum depth of that pad inside the ball | 0.0482 | < 0.000001 |
| `foot_slide_mps`, legacy maximum of the smaller heel and toe speeds | 0.290 | 0 |
| `grounded_slide_mps`, maximum horizontal speed of the lower heel or toe | 0.474 | 0.191 |
| `body_intersections`, actor pairs with overlapping spheres, summed across ticks | 2 | 0 |
| `body_overlap_m`, maximum penetration between actors | 0.0168 | 0 |
| `ball_body_overlap_m`, maximum penetration into head, trunk or leg spheres | 0 | 0 |
| `joint_jump_mps`, largest change between successive joint velocity vectors | 25.61 | 14.87 |

Both slide metrics require a continuous plant across two ticks and exclude cuts and airborne poses. The legacy score can read zero when a raised heel stays still while the toe slides. The grounded score chooses the lower landmark at the current tick and compares its horizontal position with that same landmark one tick earlier. It can include a heel landing as the shoe rolls. The peak's actor and landmark appear in `grounded_slide_player` and `grounded_slide_part`.

At tick 405, actor 5's right heel is about 9.1 cm above the floor. The right toe is 1.5 cm high and sliding at about 0.19 m/s. In the matched and solved layup this slide spans two ticks and totals 2.6 mm. Summing the lower landmark's horizontal travel over each uninterrupted plant gives a maximum of 13.7 mm on the left foot at ticks 405–438, down from 118.4 mm on the procedural baseline. The left toe alone moves 11.4 mm during ticks 425–438.

The hand pads are the wrist, palm and their midpoint. The ball and body checks use skeletal proxies. Cloth, fingers, mesh intersections and contacts between ticks need separate inspection. The largest remaining velocity change occurs on a foot at tick 636. Inconsistent anchors or targets beyond anatomical reach can leave residual errors. The solver limits plant and pelvis offsets to 12 cm and wrist corrections to 16 cm.

Run `python -m unittest tests.test_constraints` for the layup regression and small contact, recovery and cut tests.
