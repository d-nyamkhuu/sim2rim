# Synthetic basketball motion v3

The library contains **88 base movements and 88 left/right reflections**. Each clip follows one 1.94 m actor at 120 Hz. The 176 files contain 28,732 pose samples. The library covers all 59 actions in `sim2rim.sim.motion.A` and all eight locomotion labels in `sim2rim.export.master.MOVE_LABELS`. It also includes 17 variations and four additional crowd poses. The crowd renderer's fifth pose, `stand`, appears under Footwork.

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
| 03:33.9 | Officials (7) | `ref_whistle`, `ref_point`, `ref_count`, `ref_three`, `ref_foul`, `ref_charge`, `ref_travel` |
| 03:50.9 | Spectators (4) | `sit`, `sit_fwd`, `sit_arms`, `stand_clap` |

The library represents individual actions within plays. For example, a pick and roll uses `screen`, `roll`, a pass and a catch. The clips do not coordinate multiple actors or model every transition, violation or game outcome. A handoff shows the passer's side. A handshake shows one participant. The spectator poses include small reactions.

## Reference notes

I reviewed portions of three YouTube game excerpts for posture, timing and weight transfer. The times below are approximate. These observations complement the [v2 review windows](MOTION_DATASET.md).

| Game excerpt | Observed movement | How the catalog uses it |
| --- | --- | --- |
| [Denver at San Antonio](https://www.youtube.com/watch?v=7q6G6RG9IZY), 0.15–2.65 s | The baseline passer steps and extends the arms while the receiver and defender accelerate. | The inbound clip coordinates extension and release. Running and receiving are available separately. |
| [Dallas at Minnesota](https://www.youtube.com/watch?v=Um7BqBdelcc&t=1s), 1–5.25 s | A screen creates space while the ball handler stays low and the defender takes a wide stance. | The screen uses a broad base. The protected dribble lowers the hips and keeps the free arm out. |
| [Toronto at Cleveland](https://www.youtube.com/watch?v=Rfsj8zHNfls&t=3s), 3–6.3 s | Transition runners take longer strides and an official trails the play. | Separate gait clips vary stride and cadence. Officials can use the same locomotion vocabulary. |

For additional moves I used published YouTube coaching descriptions and transcripts. The [Euro step](https://www.youtube.com/watch?v=Pcdlw_eCsks) and [reverse layup](https://www.youtube.com/watch?v=jeA61SPLpv4) informed the lateral change of direction and reach across the body. [Behind-the-back dribbling](https://www.youtube.com/watch?v=T49ZW9cyuWs) and [spin technique](https://www.youtube.com/watch?v=hrdxZwQvlWI) informed ball placement and the shielding arm. Other cues include a high [outlet pass](https://www.youtube.com/watch?v=09fCpY0Im90), a wide [box out](https://www.youtube.com/watch?v=7o7eVCKkstA), a shielded [hook shot](https://www.youtube.com/watch?v=tioiW5Ng67s) and [approach steps for a dunk](https://www.youtube.com/watch?v=AFf92QjTDhs).

Video review covered selected movements. All 3D trajectories and timings are authored for the generic skeleton. The remaining actions, including referee gestures and spectator reactions, use the repository's vocabulary and procedural poses. No CMU recordings, source video, audio or extracted player tracks are used by the builder or included in the package.

## Read a clip

Each entry in `manifest.json` links a file to a group and zero-based event indices. The `basis` field records the original v2 recipe name for the ten retained clips. In particular, the v2 retreating jumper is now `fadeaway`, the moving catch is `running_catch` and the defensive slide is `shuffle`. The remaining entries use `v3`.

```python
import json
from pathlib import Path

import numpy as np

root = Path("datasets/synthetic_motion_v3")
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

## Rebuild and verify

From the repository root with the project environment active, run the commands below. The preview needs OpenCV and FFmpeg with libx264. The numerical builder runs independently of the preview.

```bash
python -m tools.motion_catalog
python -m tools.preview_motion_catalog
python -m unittest tests.test_synthetic_motion tests.test_motion_catalog -v
```

The builders write to `datasets/synthetic_motion_v3/`, which Git ignores. The simulator's runtime remains unchanged. Tests compare the catalog with both the animation and export registries and check joint lengths, foot plants, mirroring, wrist bend, hand and ball alignment, airborne acceleration and dunk clearance at the rim centre. These checks use skeletal landmarks. They cannot establish human likeness, finger grip, mesh clearance or rim and net collision behavior.
