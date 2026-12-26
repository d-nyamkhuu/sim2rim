# Match shots against the v3 catalog

Build the [synthetic catalog](MOTION_CATALOG.md) with `python -m tools.motion_catalog`. A fresh [fixed replay](FIXED_REPLAY.md) can retain the starting procedural motion for comparison.

```python
from sim2rim.sim.replay import record

play = record(
    duration=6, seed=1, start="horns_split", outcomes=["make_layup"],
    required_event="made:layup", max_event_attempts=1,
    motion_catalog="datasets/synthetic_motion_v3", keep_baseline=True,
)
print(play.metadata["matching"]["selections"])
print(play.metadata["matching"]["comparison"])
assert play.baseline.events == play.events
```

The matcher reads all 176 clips, including reflections. It groups them by action and scores stride phase, playback rate and reflection against the player's local travel and contact schedule. A cutter can move from a sprint to a shuffle, then blend a catch into a layup. A defender can blend a closeout into a contest. The release hand comes from the final held pose when it is unambiguous, otherwise from the actor's handedness. Jump-shot variations compete on path, contact and timing fit.

For each selected clip, `first` and `last` are inclusive replay ticks. Each entry under `anchors` is a pair of replay and catalog ticks. A piecewise-linear time map aligns the plant, last grounded tick, guide-hand departure, release and landing where available. The actor's recorded pelvis and heading carry the local poses through the court. Inverse kinematics retargets limbs to the actor's measured bone lengths. Planted ankles, heels and toes retain their original world locations. Contacting hands keep the authored contact point relative to the game ball. The wrist turns toward a tangent to bring the palm closer to the surface. Each hand can peel away independently. In the follow-through, the elbow relaxes while the shoulders retain the actor’s drop and width in the moving chest frame. The matcher only writes joints. It leaves events, actor paths, footwork labels and all ball states intact.

The prototype targets layup variants, dunks, floaters, hooks, jumpers, set shots, free throws and contests. It leaves unrelated actions and windups without a release procedural. A cut bounds the available motion. The catalog hash covers the manifest and every referenced clip. The matching report describes the result **before** the optional contact solve.

## Seed 1 checks at 120 Hz

| Check | Procedural | Matched |
| --- | ---: | ---: |
| Contested layup, worst held-ball hand error across 61 matched held ticks | 4.82 cm | < 0.01 cm |
| Same replay, worst error across all 324 held ticks | 4.82 cm | 1.80 cm |
| Peak planted-foot speed in matched windows | 0.290 m/s | 0.290 m/s |
| Largest joint displacement in one tick in matched windows | 14.27 cm | 13.79 cm |
| Four-second stepback three, worst held-ball hand error | 5.13 cm | 1.01 cm |
| Stepback three, largest joint displacement in one tick in matched windows | 12.72 cm | 12.78 cm |

The layup aligns the left plant at tick 424 with source tick 40, takeoff at 476 with 70, release at 498 with 94 and landing at 557 with 130. The comparison covers both shooter and defender. Hand error is the absolute difference between the ball radius and the nearest wrist, palm or midpoint distance to its centre on held ticks. `comparison.whole_play` includes unmatched actions. These measurements assess skeletons and cannot establish finger contact, mesh clearance or visual realism.

Run `python -m unittest tests.test_motion_matching -v` to rebuild a temporary catalog and check the contested finish, reflection, cuts, interrupted windups, cache invalidation, body proportions and unchanged game state.

## Matched and solved comparison

Rebuild the [audited replay](FIXED_REPLAY.md#rebuild-the-comparison-with-pose-audits) with `python -m tools.realism.review_layup`. The following comparison includes contact solving. Both sides use player 0, the same 720 ticks and the same exported MakeHuman rig, `v2_m_african_mu60_w60_h100`.

| Measure | Procedural | Matched and solved |
| --- | ---: | ---: |
| Median palm gap during the layup, scorecard limit 4 cm | 2.21 cm | 3.03 cm |
| Peak shoulder hike, audit limit 55 mm | 61.42 mm | 51.96 mm |
| Peak eligible forearm twist, audit limit 95° | 85.95° | 91.72° |
| Ticks flagged for shoulder hike | 33 | 0 |
| Ticks flagged by any of the 38 rig checks | 103 | 58 |

The scorecard measures palm position 45% of the way from wrist to hand and pools nearby palms using a nominal 12 cm ball radius. Both the median palm gap and peak forearm twist increased relative to procedural motion but stayed within their limits. The final replay passed the scorecard gates. The rig audit still flagged elbow reversals, elbow speed, abrupt wrist motion at transitions and sideways wrist deviation. Its results describe this actor and body model only. The [contact diagnostics](CONTACTS.md) separately measure the nearest hand landmark and include all actors.
