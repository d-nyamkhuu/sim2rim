# Synthetic basketball motion v3

The library contains **89 base movements and 89 left/right reflections**. Each clip follows one 1.94 m actor at 120 Hz. The 178 files contain 29,022 pose samples. The library covers all 60 actions in `sim2rim.export.master.ACTION_MAP` and all eight locomotion labels in `sim2rim.export.master.MOVE_LABELS`. It also includes 17 variations and four additional crowd poses. The crowd renderer's fifth pose, `stand`, appears under Footwork.

The original 176-clip v3 catalog still works with `--motion-catalog`. Rebuild in a new directory for the `ref_timeout` gesture and its reflection. The preview times below use the expanded catalog.

## Preview and coverage

Open `preview.mp4` to see each base movement at half speed from two angles. Use the chapter menu to select a movement, or look up its start in `preview_index.json`. Green feet mark a plant. A green hand marks contact with the ball. The blue limbs are the actor's left side.

| Start | Group | Base clips in playback order |
| --- | --- | --- |
| 00:00.0 | Footwork (13) | `stand`, `walk`, `jog`, `run`, `sprint`, `backpedal`, `shuffle`, `airborne`, `cut`, `backdoor_cut`, `roll`, `stepback`, `pivot` |
| 00:34.3 | Handling (11) | `hold`, `triple_threat`, `dribble`, `pound_dribble`, `dribble_protect`, `hesitation`, `crossover`, `behind_back`, `spin_move`, `drive`, `pump_fake_drive` |
| 01:04.0 | Shooting (9) | `pump_fake`, `set_shot`, `free_throw`, `jump_shot`, `classic`, `quick_one_motion`, `high_two_motion`, `set_push`, `fadeaway` |
| 01:31.7 | Finishing (12) | `layup`, `euro_step`, `reverse_layup`, `finger_roll`, `floater`, `hook_shot`, `dunk`, `dunk_onehand`, `alley_oop_dunk`, `alley_oop_layup`, `tip_in`, `putback` |
| 02:11.3 | Passing (11) | `pass_chest`, `pass_bounce`, `pass_onehand`, `pass_overhead`, `pass_skip`, `inbound_pass`, `pass_handoff`, `catch`, `running_catch`, `pickup`, `rebound` |
| 02:37.9 | Defense (11) | `defense`, `deny`, `box_out`, `closeout`, `contest`, `block`, `rim_swat`, `steal_reach`, `deflect`, `jump_ball`, `charge_fall` |
| 03:09.6 | Off ball (10) | `idle`, `ready`, `screen`, `post_up`, `call_for_ball`, `hands_on_knees`, `handshake`, `clap`, `celebrate`, `fist_pump` |
| 03:33.9 | Officials (8) | `ref_whistle`, `ref_point`, `ref_count`, `ref_timeout`, `ref_three`, `ref_foul`, `ref_charge`, `ref_travel` |
| 03:53.4 | Spectators (4) | `sit`, `sit_fwd`, `sit_arms`, `stand_clap` |

The library represents individual actions within plays. For example, a pick and roll uses `screen`, `roll`, a pass and a catch. The clips do not coordinate multiple actors or model every transition, violation or game outcome. A handoff shows the passer's side. A handshake shows one participant. The spectator poses include small reactions.

## Match poses in a recording

Install the production extras. Build the catalog once and keep its manifest beside the clips.

```sh
python -m tools.motion_catalog --out out/motion_v3
python -m tools.preview_motion_catalog out/motion_v3
python -m sim2rim simulate --out out/finish --seed 1 --start finger_roll --duration 3 \
    --fixed-clock --motion-catalog out/motion_v3 --solve-contacts --cache-dir out/cache
python -m sim2rim replay --out out/inspect --seed 1 --start finger_roll --duration 3 \
    --motion-catalog out/motion_v3 --solve-contacts --cache-dir out/cache
```

All games use a 120 Hz clock. Existing invocations may specify `--fixed-clock`.
The two optional stages also run at 120 Hz before sampling any view.
`--motion-catalog` accepts a directory or its manifest. Matching aligns
approaches, catches, shots and contests to native game ticks. Other actions
use their native poses. `--solve-contacts` independently projects limb
targets, stance and collision corrections. Each cut starts a fresh solve.
Ball motion, contact flags, ownership and event timing stay fixed. The
production bridge measures shot statistics again on the resulting poses.

Inspect `scene.json` under `replay_metadata.matching` for selected clips,
source and destination tick anchors, content digest and baseline comparisons.
`replay_metadata.contacts` records residuals before and after projection.
Conflicting contacts can leave residuals. These checks use landmarks and
collision spheres. They cannot guarantee clearance between rendered meshes.

Generation reads no external motion files. The smaller v2 library is
available separately with `python -m tools.build_synthetic_motion --out out/motion_v2`.

## Read a clip

Each entry in `manifest.json` links a file to a group and zero-based event indices. The `basis` field records the original v2 recipe name for the ten retained clips. In particular, the v2 retreating jumper is now `fadeaway`, the moving catch is `running_catch` and the defensive slide is `shuffle`. The remaining entries use `v3`.

```python
import json
from pathlib import Path

import numpy as np

root = Path("out/motion_v3")
catalog = json.loads((root / "manifest.json").read_text())
entry = next(c for c in catalog["clips"] if c["file"] == "euro_step.npz")
with np.load(root / entry["file"], allow_pickle=False) as clip:
    tick = entry["events"]["release"]
    print(clip["time_s"][tick], clip["ball_pos"][tick], clip["hand_contact"][tick])
```

Each clip starts in a local coordinate frame with X forward, Y left, Z up and floor height zero. Positions are in metres. Reflection negates Y and swaps anatomical sides. Keep both members of each pair in the same training or evaluation split.

| NPZ fields | Contents |
| --- | --- |
| `joints`, `joint_names` | Positions of shape (T, 29, 3) in Sim2Rim order and the joint names. Use the pelvis for root motion. |
| `time_s`, `fps` | T timestamps starting at zero and scalar sample rate |
| `foot_contact`, `hand_contact` | Boolean arrays of shape (T, 2) for foot plants and hand contact with the ball, left then right |
| `ball_pos`, `ball_radius` | Centre positions of shape (T, 3) and radius when a ball is present |
| `rim_center` | Rim centre for dunk clips |
| `action`, `source`, `mirrored` | Movement name, synthetic provenance and reflection flag |

Release, guide-off, dribble push and takeoff mark the last sample in contact. Catch, receive and landing mark the first sample in contact. Bounce marks a floor impact. A single-tick touch, such as a deflection, uses `contact`.

## Verify the catalog

The optional preview needs OpenCV and FFmpeg with libx264. Run the numerical
checks independently with the command below.

```sh
python -m unittest tests.test_synthetic_motion tests.test_motion_catalog tests.test_motion_matching tests.test_constraints -v
```
