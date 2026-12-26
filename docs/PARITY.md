# Production compatibility checkpoint

This audit compares Sim2Rim `33bf4ce` with the first production bridge in Rim `f75132c` through `745e5df`. It describes those revisions. Later changes require a fresh run. **Verified** means the named behavior ran locally. **Partial** identifies limits or untested paths. **Missing** means the feature had no equivalent in that checkpoint. None of the tests establish real-footage accuracy.

Use `python -m sim2rim` for the production CLI, scene files, calibrated camera rigs and legacy training formats. The package distribution is now `rim`. Install the [production extra](PRODUCTION.md) for the full path. The separate `rim` command has its own [native formats](native-labels.md). The two command lines and recording schemas are distinct.

## Gameplay and recording

| Reference feature | Status | Evidence and migration |
| --- | --- | --- |
| Five core starts, six phases, eight tactical sets, ten signature plays, nine officiating starts | Verified for execution | Each of the 38 names ran at seed 1 for six seconds at 24 FPS through `sim2rim.simulate`. [Opening tests](../tests/test_staging.py), [signature plays](../tests/test_signature.py) and [rulings](../tests/test_whistles.py) check selected interactions. |
| All 23 forced outcomes | Verified from halfcourt | Each individual request produced a matching production event at the same seed, duration and rate. [Bridge tests](../tests/test_bridge.py) check measurement and rejection. [Request tests](../tests/test_rules.py) check deterministic retries. |
| Combined starts, weights, tempo and phase quotas | Partial | The reference's `pnr` with `alley_oop` fails. [Combination limits](RULES.md) apply. Weights normalize only the listed outcomes. Pace defaults to 1 and also accepts 1.5. Random scenario selection includes calls. |
| Five-on-five decisions and defense | Partial | [Live reads](../tests/test_game.py) are the halfcourt default. `--autonomous` can select that opening. Man, zone 2–3 (`zone`), zone 3–2 and press remain available. Switch and trap are explicit choices. [Strategy tests](../tests/test_strategy.py) cover decisions. Unspecified defense falls back to man. Jersey numbers, builds and dominant hand have less variation. |
| Events, tactics and body language | Partial | The sweep produced no handshakes, timeout endings, assists, rolls, backdoor cuts, double teams, crossovers, hesitations, fast breaks, recovery, setup, referee-signal or camera-cut events. Listing a selector does not demonstrate it can occur. The post isolation lacks the double team and skip pass. Several contact actions occupy only one sampled frame. |
| Fixed clock, caching, contact and replay | Partial | [Timeline](../tests/test_timeline.py) and [cache](../tests/test_bridge.py) tests cover native 120 Hz recordings and resampling. Output FPS no longer sets the physics clock. The old `--fixed-clock` spelling, optional catalog matching and contact refinement, and `replay` viewer with load, comparison and pose audit were missing at this checkpoint. Native replay files do not establish legacy NPZ compatibility. |
| Ball flight and court rules | Partial | [Physics](../tests/test_physics.py) and [officials](../tests/test_official.py) cover bounces, shots, lines and contact. The simulation uses a 0.12 m ball radius even where the renderer uses 0.1155 m for WNBA. The rectangular collision model does not follow fan-shaped boards. |

## Production and training data

| Reference feature | Status | Evidence and migration |
| --- | --- | --- |
| Arena, gym, practice and outdoor venues, NBA, WNBA, NCAA and FIBA | Verified for preparation | [Production tests](../tests/test_production.py) pair each venue with a court, create procedural textures and check view metadata. This samples four of 16 pairings. |
| Broadcast main, left, right, opposite and high, tactical wide, baseline low and high, corner high, courtside handheld, skycam, bleacher phone, static tripod and director | Verified for synchronization | One WNBA outdoor inbound clip at 6 FPS for six seconds shared identical ball and joint arrays across all 14 views with lens distortion. The director selected broadcast right. That sample did not exercise a cut. |
| 3D and image labels | Verified for simulation | [Shared world and projections](../tests/test_production.py) preserve 13 tracks, 29 joints, contact states, clocks and camera data. `verify_clip` passed on the 36-frame main view with COCO, YOLO detect, pose and court, MOT, TrackNet, events and AVA. The test covered zero pixel masks. |
| Analytics and language | Partial | [Label specification](LABELS.md) covers interactions, shot metrics and play-by-play. The bridge emits held, dribble and flight states, lacks separate loose and dead states, and equates stopped clocks with dead balls. Coverage, fadeaway and miss details and free-throw results are incomplete. Warmup baskets do not increase the score. |
| Blender and postprocessing | Partial | [Production workflow](PRODUCTION.md) retains MPFB and fallback bodies, indoor and outdoor lighting, crowds, team kits, Cycles, EEVEE, preview through high presets, lens warp, video-only and optional ID pass. Rendered masks, ray visibility, crops, OCR, overlays, relabeling and GPU throughput were outside the CPU audit. |
| Python and CLI | Partial | All 17 root exports resolve. `list`, `simulate`, `generate`, `dataset`, `bulk`, `verify`, `overlay`, `relabel`, `slice` and `prebake-humans` are registered. Use keyword arguments for `simulate`. Positional order changed and warmup, custom teams, referee count and progress were missing. Access roster data through `people` instead of a live game object. |
| Prepared clip slicing | Partial | [Clip API](../sim2rim/clip.py) retained exactly the expected joint samples for inclusive frames 2–24. Event seconds and frames shifted, but tick indices, clock length and gather references retained source coordinates. |
| Bulk jobs and local distribution | Verified for CPU labels | The recipe below completed three clips and six views across two workers. A second run skipped all three. Train and validation annotation tarballs and JSONL tables were written. |
| Other operations | Partial | [Worker phases](PRODUCTION.md) cover preparation, CPU build, render, finish, worker slicing and shard merging. Multi-GPU execution, flat dataset merging, remote workers, Parquet and rendered video shards were untested. |
| Training and developer tooling | Missing | The reference's six subset and training examples, transfer evaluation, Blender smoke checks, scenario gallery, look development, top-down inspection, sweep, pose gallery, portraits, Docker build, lockfile and CI workflows were absent at this checkpoint. |

## Repeat the CPU checks

Use an empty output directory for the first bulk run. Repeat the same bulk command to check resume.

```sh
python -m unittest tests.test_production tests.test_bridge tests.test_staging tests.test_whistles tests.test_signature
python -m sim2rim bulk --out out/parity --no-render --no-mpfb --duration .25 --fps 24 \
  --workers 2 --splits train=5:2,val=101:1 --shard-size 2 --hf-export \
  --cameras broadcast_main,baseline_low --tasks all --env-mix arena=.5,outdoor=.5
```

The following sweep checks individual requests. It does not test every possible combination.

```python
from sim2rim import simulate
from sim2rim.bridge import START_MODES, OUTCOMES
from sim2rim.sim.events import event_selector, matching_event

options = dict(seed=1, duration=6, fps=24)
for start in START_MODES:
    assert len(simulate(start=start, **options)["frames"]) == 144
for outcome in OUTCOMES:
    result = simulate(start="halfcourt", outcomes=[outcome], **options)
    assert matching_event(result["events"], event_selector(outcome)), outcome
```
