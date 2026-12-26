# Synthetic basketball motion v2

See the [v3 motion catalog](MOTION_CATALOG.md) for all registered actions, locomotion labels and additional variants.

This is a standalone library for prototyping motion selection, replay, contact checks and retargeting. The second version uses video observations to guide original poses and timing. The builder uses the Sim2Rim skeleton, inverse kinematics, interpolated targets and analytic ball flight. It reads no motion libraries or video files. No CMU data, source frames or player tracks are included.

The library includes **10 base motions plus their left/right reflections**, sampled at **120 Hz** for one 1.94 m skeleton. There are 3,260 samples including the mirrors. Keep each mirrored pair together if splitting the data. The mirrors share timing and motion with their originals.

| Group | Base clips |
| --- | --- |
| Passing and receiving | `chest_pass`, `bounce_pass`, `catch` |
| Shooting and finishing | `pump_fake`, `set_shot`, `jump_shot`, `layup` |
| Ball handling | `pound_dribble`, `crossover` |
| Defense | `defensive_slide` |

## How the references influenced v2

The following observations come from visual review of three local YouTube excerpts. Times are approximate. The numbers in the last column describe generated motions for the generic skeleton. They are design choices, since a broadcast camera alone cannot establish precise 3D distances.

| Footage and review window | Visible cue | Applied motion |
| --- | --- | --- |
| [Dallas at Minnesota](https://www.youtube.com/watch?v=Um7BqBdelcc&t=5s), 5.4–8.4 s | The ball handler shifts onto a wide base, gathers, lifts the ball before leaving the floor and leans back through the finish. The defender recovers with one hand raised. | Two outside steps on the crossover, a 0.20 m retreat in the jump, staggered landing and a late contest on the defensive slide. Release follows takeoff by 13 ticks (108 ms), down from 24 ticks (200 ms). |
| [Toronto at Cleveland](https://www.youtube.com/watch?v=Rfsj8zHNfls&t=6s), 6.4–7.9 s | The runner keeps moving down the lane while lifting the ball and separating the hands. | The unopposed layup carries 1.26 m forward in the air. The guide hand comes off 23 ticks before release. The ball rises to 3.36 m, up from 3.02 m in v1. |
| [Denver at San Antonio](https://www.youtube.com/watch?v=7q6G6RG9IZY&t=2s), 2.7–4.2 s | The receiver takes the pass high in stride and lowers it through a braking step before shooting. | The standalone catch goes from 1.83 m to 1.11 m over 38 ticks. The catch ends in a ready stance. |

For actions that were less clear in the footage, the published coaching descriptions and transcripts supplied additional cues. Howcast's [chest pass](https://www.youtube.com/watch?v=-M0P7yObb1c) and [bounce pass](https://www.youtube.com/watch?v=5iolK1sWXl4) informed the lead step and arm extension. [Pump fake basics](https://www.youtube.com/watch?v=PwB3a0LLHNw) informed the shared setup with the set shot. [Pound dribble mechanics](https://www.youtube.com/watch?v=iM5LN3566r0) informed the protective arm and wrist motion. [Defensive footwork](https://www.youtube.com/watch?v=myd2ozcpiwg) informed the quick recovery of the trailing foot.

### Review the results

The package includes `comparison.mp4` with v1 on the left and v2 on the right, and `preview.mp4` with two angles of v2. Both show the ten base movements at half speed. Green markers show contact. Compare the catch at about 9.4 s in the comparison and the lead step on the chest pass around 12.2 s.

The regression tests cover limb lengths, wrist bend, foot plants, left/right reflection, hand contacts, catch height, release timing, landing, shot height and acceleration during flight. Their thresholds are checks on these authored clips. They do not measure human likeness.

## Rebuild and inspect

Run from the project root with the project environment active.

```bash
python -m tools.build_synthetic_motion --out datasets/synthetic_motion_v2
python -m unittest discover -s tests -p 'test_synthetic_motion.py' -v
```

The builder regenerates the index and numerical data only. Generated datasets are ignored by Git.

```python
from pathlib import Path
import json
import numpy as np

folder = Path("datasets/synthetic_motion_v2")
index = json.loads((folder / "manifest.json").read_text())
entry = next(c for c in index["clips"] if c["file"] == "layup.npz")
with np.load(folder / entry["file"], allow_pickle=False) as clip:
    release = entry["events"]["release"]
    print(clip["time_s"][release], clip["hand_contact"][release])
    print(clip["joints"][release], clip["ball_pos"][release])
```

## Conventions

Each clip has a local world frame in metres. Positive X points forward, positive Y points to the actor's left and positive Z points up. The floor is at Z = 0. The pelvis trajectory is the `pelvis` row of `joints`. Reflection negates Y and swaps anatomical left and right.

| NPZ field | Meaning |
| --- | --- |
| `joints`, `joint_names` | [T, 29, 3] positions in Sim2Rim joint order and their names |
| `time_s`, `fps` | [T] timestamps starting at zero and scalar sample rate |
| `foot_contact`, `hand_contact` | [T, 2] boolean plant and ball-contact flags, left then right |
| `ball_pos`, `ball_radius` | [T, 3] centre positions and scalar radius, absent for the defensive slide |
| `action`, `source`, `mirrored` | Base action, synthetic provenance and reflection flag |

The manifest records zero-based frame indices. Release, guide-off, dribble push and takeoff mark the final contact sample. Catch, receive and landing mark the first contact sample. Bounce marks the floor impact. The pump fake records the high point of the fake relative to the body.

## Limits

These are designed movements for a single actor. They contain no measured biomechanics, joint rotations, finger animation, defenders or hoop interactions. The layup is unopposed. Contact checks use skeletal landmarks and the ball surface. Mesh intersections, motion realism and transfer to real footage still need separate evaluation. The simulator does not automatically load these clips.
