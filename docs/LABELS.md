# sim2rim label reference

A single-view clip with all training outputs has this layout.

```
clip_xxx/
  video.mp4                 rendered clip (H.264)
  overlay.mp4               the same clip with all labels drawn (QA)
  frames/rgb_0001.jpg …     rendered frames (1-based names; frame index f ↔ rgb_{f+1:04d})
  frames_id/id_0001.png …   instance-ID render (flat colours, see id_colors in render_labels.json)
  world.npz                 shared simulation tracks, calibrated views and evaluated rig transforms
  gt.npz                    engine ground truth (3D joints, ball, cameras) — see below
  scene.json                every sampled scene / render parameter + engine metadata + events
  render_labels.json        render-side raw labels (mesh-tight boxes, occlusion, keypoint visibility)
  labels/
    clip.json               clip metadata: court spec, keypoint names + 3D coords, people, events, scene
    master.jsonl            one JSON record per frame (the canonical label; all formats derive from it)
    camera/cameras.json     per-frame K, R, t, position, focal length, floor homography
    masks/inst_0001.png     instance mask (uint8): person = track_id+1, ball 200, rims 210/211,
                            backboards 212/213 (opaque boards only), floor 250, 0 = everything else
    court_lines/lines_*.png court-line mask (255 = painted line visible on the floor)
    coco/instances_keypoints.json   COCO det + COCO-17 keypoints + RLE masks (+ extra attributes)
    coco/court_keypoints.json       COCO keypoints, single `court` instance, 33 Roboflow landmarks
    yolo/{detect,pose,court}/       Ultralytics YOLO txt + data.yaml (images/ holds per-frame symlinks to frames/)
    mot/<clip_id>/                  MOTChallenge / SportsMOT sequence (gt/gt.txt, gt/gt_ball.txt, seqinfo.ini, img1/)
    tracknet/Label.csv              TrackNet ball labels (Frame,Visibility,X,Y) + ball_extended.csv
    play_by_play.json         event-grounded narration and tactical questions with evidence frames
    events/Labels-v2.json           SoccerNet-style event spotting labels
    events/action_segments_activitynet.json   ActivityNet-style per-player action segments (`subset` follows the bulk split; single clips are `training`)
    ava/actions.csv + action_list.pbtxt       AVA v2.2 person actions (1 Hz keyframes, integer-second timestamps)
    ava/actions_5hz.csv                       the same boxes at 5 Hz keyframes (fractional-second timestamps)
    crops/*.jpg + crops.jsonl       player crops for re-ID / jersey-number recognition
```

## Conventions

* **World frame**: origin at centre court on the floor, +x toward the right basket, +y toward the far
  sideline (away from the main broadcast camera), +z up, metres.
* **Camera** uses OpenCV axes and square pixels. With `X_cam = R @ X_world + t`, let
  `(x,y) = X_cam[:2] / X_cam[2]`. Both camera exports include `dist_coeffs = [k1,k2,0,0,0]`.
  The default pinhole camera uses five zeros. Enable a seeded radial lens (pincushion on telephoto
  broadcast rigs, barrel on wide rigs, scaled per frame across zooms) with
  `ClipConfig(lens_distortion=True)` or `--lens-distortion`. For `r2 = x*x + y*y`, project
  `K @ [x*s,y*s,1]` with `s = 1 + k1*r2 + k2*r2*r2`. Pixel centres lie at half-integers.
  `H_floor_to_image` always maps the floor to **undistorted** pixels. Apply the radial model
  afterward for final image coordinates. The output RGB uses bilinear inverse sampling and
  exported categorical masks use nearest-neighbour sampling. Raw `frames_id/` stays in pinhole space.
* **Boxes** in `master.jsonl` are `[x0, y0, x1, y1]` in pixels. `bbox_amodal` = projection of the full
  mesh (may extend outside the image); `bbox` = amodal clipped to the image; `bbox_visible` = tight box
  of the visible pixels in the instance mask. COCO uses `bbox_visible` (xywh); MOT uses `bbox` (1-based);
  YOLO uses `bbox_visible` (normalized centre format). Rims (and backboards, when opaque) follow the same rule:
  COCO/YOLO use their `bbox_visible` and skip them in frames where they have no visible pixels. Glass backboards
  are transparent in the ID pass, so they carry no `visible_pixels` or COCO mask and keep their clipped amodal `bbox`.
* **MOT classes**: players are class 1 (pedestrian); referees are class 2, a MOT17/TrackEval *distractor* class,
  so evaluating with TrackEval neither requires nor penalises referee tracks (SportsMOT annotates players only).
  To evaluate referee tracking too, rewrite column 8 from 2 to 1.
* **Frames**: 0-based indices everywhere except file names (`rgb_0001.jpg` is frame 0) and MOT
  (`frame` column is 1-based as in MOTChallenge).
* **Labels are taken at the shutter centre** (motion blur is centred on the frame time).

The entries in `scene.json`'s `display` array use the same frame index as the ground truth. Each
entry records team scores in team-ID order, the period label, the game clock and shot-clock seconds.
For fan boards the extended top landmarks lie on the curved shoulders and the lower pair marks the
ends of the flat bottom edge.

## master.jsonl (per frame)

| field | meaning |
|---|---|
| `frame`, `time`, `image` | frame index, seconds, relative image path |
| `camera` | `K`(9), `R`(9), `t`(3), `position`, `f_mm`, `sensor_w_mm`, `H_floor_to_image`(9), `shot_id` (increments at camera cuts), `kind` (rig type) |
| `game` | `possession_team`, `ball_holder` (track id or −1), `ball_state` (held/dribble/flight/loose/dead), `dead_ball`, `camera_cut`, `score`, `game_clock`, `shot_clock`, `paused` |
| `events[]` | Events at this frame, with the fields of `clip.json: events`. |
| `objects[]` | one entry per person (players + referees), always present (check `in_view`) |
| `interactions[]` | Directed player edges with `kind`, `src`, `dst` (track IDs). Guarding runs defender → assignment, screening runs screener → beneficiary, passing runs passer → target (including handoffs), contesting runs defender → shooter, and double_teaming runs helper → trapped player. |
| `scorebug` | When shown, the final-image rectangle and OCR fields described below. |
| `ignore_regions[]` | Visible sideline people with a `category` and clipped pixel `bbox`. |
| `ball` | ball record (always present) |
| `hoops[]` | rims / backboards in view |
| `court_kp_roboflow33` | `xy` (66) + `vis` (33) in Roboflow `basketball-court-detection-2` order |
| `court_kp_extended` | `xy` + `vis` for the 57 extended landmarks (incl. 3D rim centres and backboard corners) |

**Person object**: `track_id` (stable for the clip), `category` (player/referee), `team` (0/1, −1 ref),
`jersey_number`, `role` (PG…C or official position), `height_m`, `build`, `hand`, `left_handed`, `court_xy`, `velocity_xy`, `yaw`, `airborne`,
`in_view`, `bbox`, `bbox_amodal`, `bbox_visible`, `visible_pixels`, `truncation` (fraction of mesh
vertices outside the image), `occlusion` (fraction of on-screen surface samples hidden by *other*
objects, from ray casts; self-occlusion excluded), `depth_m`, `keypoints_3d` / `keypoints_2d` /
`keypoints_vis` for all 29 canonical joints (`clip.json: skeleton_joints`; COCO-17 and Halpe-26 index
lists in `coco17_index`, `halpe26_index`), `jersey_side` (front/back/side), `jersey_visible` (number
readable: torso facing the camera, ≥3 torso keypoints visible, torso ≥18 px, occlusion < 0.5),
`movement` (stand/walk/jog/run/sprint/backpedal/shuffle/airborne), `action` (see taxonomy) and
`action_raw` (engine animation name), `has_ball`.

**Roster.** `build` scales the width of the rest torso before the kit and accessories are fitted.
`hand` and `left_handed` record the athlete’s preferred hand. Use `hand_contact` for
the hands actually touching the ball. Seeded jersey numbers are unique within each team.

**Assignment and footwork.** `guarding_pid` is the current offensive matchup, or null.
`foot_contact` and `hand_contact` contain left and right shoe support and hand-to-ball contact booleans, respectively. While the ball is held,
`gather_frame` is the first held frame (zero for a gather before clip start). The first grounded
shoe establishes `pivot_foot` (`l` or `r`, left provisionally on a simultaneous plant, then the planted foot when the other lifts). Each subsequent
swing-to-plant transition increments `steps_since_gather` once. The tracker observes physics ticks
so a plant between exported frames still counts. Dribbling, release and loss of ownership reset
the fields to `null, null, 0`. For older archives the exporter uses recorded video-rate contacts
when available. Without contacts the pivot is unknown and the count stays zero.

**Surface occlusion.** The label pass casts rays to up to 40 randomly sampled on-screen mesh
vertices per person. When another object hides a joint and at least one joint remains visible,
the pass samples up to 160 more vertices without replacement. The raw `n_samples` in
`render_labels.json` counts the usable rays after removing self-occlusion. The same estimate
applies with or without ID masks. Vertex density affects this fraction, so use `visible_pixels`
for an exact count of visible mask pixels.

Keypoint visibility follows COCO: 0 = outside the image, 1 = inside but occluded (by another object or
self-occluded), 2 = visible. With an ID pass, a visible landmark must also have a pixel
of its own actor within two pixels on each axis of its projected position. This check uses
the final distorted mask after score graphic occlusion. The 3D and 2D coordinates stay unchanged.

Keypoint placement: in a rendered clip, keypoints (2D and `keypoints_3d`) follow the body as drawn. The pelvis,
neck, head centre and hips are the engine's skeleton joints. Shoulders, elbows, spine, chest, knees, ankles, heels,
toes and hands are taken from the pose fitted to the MakeHuman rig, as are wrists where grip or collision
fitting moved them. The rig has its own proportions, so the shoulders sit ≈6 cm inside / below the engine's.
The raw engine joints stay in `gt.npz`. Clips without a render label the engine joints directly. The **face points
(nose, eyes, ears) and head_top are measured on the rendered, deformed mesh** (fixed vertex sets: front of the
eyeballs, nose tip, outermost head vertices at ear height, crown), so they sit on the visible features; their
visibility uses a 4 cm self-occlusion tolerance (a far-side ear/eye is marked 1). Joints are anatomical joint
centres (inside the body), matching how COCO annotators place shoulder/hip/knee points closely but not exactly.

**Ball**: `xyz` (m), `velocity`, `uv` (projected centre), `radius_px`, `depth_m`, `in_frame`,
`visible_fraction` (visible ID-mask pixels / projected disc area), `visibility` (TrackNetV3 binary; 1 only
when the ball centre is inside the image, since TrackNet labels the centre),
`tracknet_vc` (0 out of frame, 1 clearly visible, 2 hard: <50 % visible or blur streak > 2.5 radii or
radius < 2 px, 3 occluded < 10 % visible), `blur_px` (streak length during the exposure), `state`, `holder`.

## Detection classes

`player`, `referee`, `ball`, `rim`, `backboard` (YOLO ids 0–4; COCO ids 1–5).

## Court keypoints

`court_keypoints.json` / YOLO `court` use the 33-point Roboflow order (`clip.json:
court_kp_roboflow33_names`, coordinates in `court_kp_roboflow33_xyz`), computed from rulebook geometry
of the clip's court (NBA/WNBA/NCAA/FIBA), line centre-line intersections. Indices 6/26 are the floor
points below the basket centres. Roboflow's y=0 sideline is mapped to our near sideline (−y); flip
`flip_idx` is in `data.yaml`. Visibility: 2 = floor visible at that pixel, 1 = covered (by a person, the ball,
a hoop, unlabelled scenery such as benches, or the scorebug), 0 = outside the image. Raised extended landmarks
(rim centres, backboard corners) are 1 only when a person, the ball or the scorebug covers them.

## Events (`Labels-v2.json`, also `clip.json: events`)

When a clip was generated with `--require-event`, both `scene.json` and `labels/clip.json` contain
a `selection` object. Its `frame` is the zero-based index of the first matching simulation event,
and `type` is the recorded event type. It also contains `required_event`, `initial_seed`,
`simulation_seed`, and the number of simulation `attempts`. RGB filenames use one-based numbering.

`annotations[]`: `gameTime` ("1 - mm:ss"), `label`, `position` (ms from clip start), `frame`, `team`
(home/away/not applicable), `visibility` (visible / not shown — actor out of view or event not observed),
`observed` (false when the event falls after the last sample), `player`, `other`
(second actor: receiver, charged or illegally screened defender, …), `xy` (court position), `attributes` (shot kind,
points, miss type, pass kind, foul kind, …). Shooting and reach-in fouls name the fouled player in
`attributes.victim` and leave `other` null. Where a label uses a general `kind`, `native_kind` keeps the
simulator's own name, such as `three` for a `jump_shot`. A block includes `hand_ball_distance` in metres from
the closest palm to the centre of the ball at contact.

Labels: jump_ball, tip, possession_start, possession_change, inbound(_setup), dribble_start/end,
crossover, pass, catch, screen, roll, cut, drive, fast_break, shot_start (gather), shot (release),
made, missed, block, rebound (offensive/defensive), assist, steal (interception/strip), turnover
(bad_pass, steal_pass, lost_ball, travel, stepped_out_of_bounds, offensive_foul, shot_clock, backcourt, double_dribble,
three_seconds), deflection, recovery, foul (shooting, reach_in, offensive_charge, illegal_screen), and_one,
violation (travel, bad_pass, stepped_out_of_bounds, shot_clock, backcourt, double_dribble, three_seconds,
goaltending), whistle, out_of_bounds, referee_signal, free_throw_setup, free_throw (made flag once the attempt resolves), putback_attempt, rim_hit, backboard_hit,
floor_bounce (only in clip.json), camera_cut. Moves and team actions are stepback, pump_fake, behind_back,
hesitation, spin_move, contest, switch, handoff, double_team and backdoor_cut. Officiating showcases add
buzzer_beater and toe_on_line. Additional native labels include action, award,
buzzer, gather, land, move, net, post_up, practice_basket, restart and takeoff.

Every steal also records a turnover by the player who lost the ball: `steal_pass` for an interception and
`lost_ball` for a strip.

Game-phase labels from `sim2rim.engine.rules` include warmup, period_start, timeout, timeout_end, break, period_end,
game_end, handshake. While a phase is active every event carries `attributes.phase` (pregame / timeout / break /
period_end / game_end). Warm-up attempts are ordinary `shot` events with `phase: "pregame"`, so filter on `phase`
for game statistics. Their makes are `practice_basket` events, which carry no points and leave the score at 0–0.

**Tactical and shot attributes.** A `possession_start` event carries `play_type`,
`defense_scheme` (man, switch, trap, zone_23, zone_32 or press), and `pnr_coverage`, which names how the
screener's defender plays a pick-and-roll. Man defense picks one per seed: `drop` stays between the roller and the
rim, `hedge` steps out beside the dribbler and then chases the roller, and `switch` trades the two assignments.
The switch and trap schemes always give `switch` and `trap`. It is null for zones, the press, and possessions
without that screen.
A `shot` event records the release `kind`, `points`, and, where applicable, `distance`, `miss_type` and `fadeaway`. Use `made` or `missed` for the outcome.
Release measurements include `release_speed_mps`, `shooter_speed_mps`, signed `backspin_rpm`,
`apex_m`, and `entry_angle_deg` (nullable for an interrupted arc).
`closest_defender_dist_m` measures horizontal player separation and `contest_hand_to_ball_m`
measures that defender’s closest hand/wrist to the ball. Positive `foot_to_3pt_line_m`
indicates both shoes cleared the line on the shooter's last floor pose.

**Sideline people.** The renderer records world-space box corners for bench players and coaches.
`ignore_regions` projects visible, animated boxes, clips them to the image, and omits boxes
overlapping an active person or the scorebug. COCO exports each region in the player category
with `iscrowd=1`, rectangular RLE and zero keypoints. Other spectators remain background.
YOLO text has no crowd flag. A YOLO training pipeline can read the regions from the master.

**Scorebug and OCR.** The postprocessor composites the graphic after the lens warp.
`frames/.post.json` stores `scorebug_rect`, frame-indexed `scorebug_fields`, and any per-frame
rectangle overrides in `scorebug_rects`. Each master `scorebug.fields` entry gives `name`, the
displayed `text` and its tight glyph `bbox` in half-open pixel coordinates. Both layouts show
home/away abbreviations and scores, period and game clock. When
`scene.render.scorebug_shot_clock` is enabled, `shot_clock` follows the display timeline.
Instance and court-line masks are zero inside `scorebug.rect`. Visible boxes, pixel counts and
ball visibility use the masked raster. Covered visible body and court landmarks have visibility 1.
Amodal boxes retain their geometric extent. Legacy post markers supply a rectangle without OCR.

**Play-by-play.** The `events` and `play_by_play` format selections both write
`labels/play_by_play.json`. Chronological `narration` rows contain the frame, clip time in seconds,
event and sentence. Each `qa_pairs` entry contains a question, answer, category and a list of
zero-based `evidence_frames`. Categories are `tactics`, `defense`, `action`, `shot_analytics`,
`identity` and `officiating`. The shot-pressure description calls a release contested when the
nearest defender is within 1.83 m. A bank description uses recorded backboard contact.

**Extra floor lines.** `floor.extra_lines` in scene.json marks gym floors with volleyball / badminton lines;
court keypoints and line masks describe the basketball court only.

## Per-person action taxonomy (AVA / ActivityNet)

Movement: stand, walk, jog, run, sprint, backpedal, shuffle (defensive slide), airborne.
Actions: dribble, hold_ball, shoot, free_throw, layup, dunk, pass, catch, pick_up_ball, rebound, block,
contest_shot, steal_attempt, deflect, defend, screen, box_out, post_up, call_for_ball, celebrate,
rest, jump_ball, referee_signal.

A replay `action` event with `kind="box_out"` identifies the inside defender as
`actor` and the opposing cutter as `target`. The defender can hold inside position
without body contact. `inside_ticks` counts supported ticks facing away from the
cutter on the basket side. A `paired` value of true means both players took
part in the gesture. For a sustained brace, `contact_start_tick` and
`contact_end_tick` bound the longest qualifying interval, inclusive, at 120 Hz.
`contact_model="rib_capsules"` estimates pressure from the chest and spine
landmarks. It requires at least 24 consecutive ticks with both players supported,
horizontal pelvis separation below 50 cm and estimated rib surfaces within 2.5 cm.
These fields describe the skeleton before skinning. Ball contact remains separate.

## gt.npz

`joints [T,N,29,3]`, `pos [T,N,2]`, `vel`, `yaw`, `airborne`, `ball_pos [T,3]`, `ball_vel`,
`ball_quat [T,4]` (w,x,y,z), `ball_holder [T]`, `possession [T]`, `dead [T]`, `cut [T]`,
`cam_K [T,3,3]`, `cam_R`, `cam_t`, `cam_pos`, `cam_R_blender` (Blender camera rotation), `cam_f` (mm),
`cam_sensor` (mm), `cam_shot`. Optional `dist_coeffs [T,5]` stores the lens model.
`game_clock [T]`, `shot_clock [T]`, `paused [T]`,
`foot_contact [T,N,2]`, `hand_contact [T,N,2]`, `guarding_pid [T,N]`, `contest_targets [T,N]`, `pass_target [T]` and
`held_footwork [T,3]` preserve contact, assignment, contest targets and the current holder’s
gather frame, pivot index and plant count. Integer arrays use −1 for absent indices. N = 10 players plus three referees. Team 0 has IDs 0, 2, 4, 6, 8 and team 1 has IDs 1, 3, 5, 7, 9. Referee IDs are 10–12.

## Synchronized views and officiating events

For clips with multiple cameras, `multiview.json` indexes each view’s scene, ground truth,
calibration, master labels and rendered video with paths relative to the clip root. Join views
on the zero-based frame index and track ID. In each `gt.npz`, `timestamps[T]` uses seconds
from frame zero and `track_ids[N]` identifies the people along the second axis of `joints`.
The ball has track ID 100. Each view projects the same simulation joints, including facial
keypoints. For triangulation, undistort observed pixels with `sim2rim.camera.undistort_pixels`
and use the frame’s projection matrix `K @ [R | t]`. World coordinates use metres.

Explicit clock showcase requests default to an arena with a mounted shot clock and export `buzzer_remaining` in seconds. Zero lights both backboards.
A `buzzer_beater` event records the positive release margin and the preceding `made` event
records the points. A shot-clock turnover emits `violation:shot_clock`. A goaltending
violation records the subframe contact position, descending vertical velocity and hand-to-ball
distance. Its `made` event has `awarded=true`. The `toe_on_line` event includes the
signed shoe clearance from the outside of the arc at the shooter’s last floor contact.

Moving screens emit `foul:illegal_screen` and `turnover:offensive_foul`. The other calls
use `violation:double_dribble`, `violation:three_seconds` and `violation:backcourt`.
The charge defender’s `action_raw` is `charge_fall` and the AVA action is `defend`.

## Not exported yet (deferred)

Depth maps, optical flow, semantic part segmentation, SoccerNet-GSR JSON, DeepSportradar calib files,
a blur-free duplicate frame. All can be derived later from `gt.npz` + `scene.json` (re-render).
