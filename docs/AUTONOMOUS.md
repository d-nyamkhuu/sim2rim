# Autonomous possessions

Run the [fixed-clock replay](FIXED_REPLAY.md) with live offensive decisions.

```bash
python -m sim2rim replay --autonomous --seed 4 --duration 8 \
  --out out/replays/autonomous
```

Open `out/replays/autonomous/index.html` and scrub from tick zero to watch the four off-ball players. The initial handler chooses to pass at tick 85, releases the ball at 159 and the receiver catches it at 193. Watch how the floor changes as the receiver drives at ticks 236, 423 and 609. The player chooses to shoot at tick 726 and releases the layup at tick 790. The defense rebounds the miss at tick 916.

The default opening is halfcourt. A named showcase or set keeps its authored opening and can hand off to the policy when unscripted play resumes. Explicit outcomes, outcome weights and requested events select directed generation for the entire recording. The existing directed mode remains the default.

## Reading the decisions

```python
from sim2rim.sim.replay import Replay

play = Replay.load("out/replays/autonomous/replay.npz")
report = play.metadata["strategy"]
for decision in report["decisions"]:
    print(decision["tick"], decision["player"], decision["action"], decision["scores"])
```

The same report appears in `scene.json` under `replay_metadata.strategy` when using `simulate --autonomous`. All ticks use the original 120 Hz timeline across output rates. Compare output rates by sampling one recording. Rerunning with a different duration can change the pose and dribble cleanup near the end of the shorter clip.

- `off_ball` records changes of destination. Closely guarded teammates get first choice of available spots. Each player considers spacing, defenders, passing lanes, travel distance and perimeter preference. A short cut gets extra weight under tight coverage. The reported `travel_m` measures distance to the assigned spot when chosen. The comparison below uses observed movement.
- `tendencies` stores individual preferences for perimeter shots, drives and passes. A separate seeded random stream varies them around role-specific values while keeping the initial roster and layout reproducible.
- `decisions` records the handler's shot clock, closest defender, distance to basket, estimated make probability, best receiver, passing lane clearance, drive target and action scores. Short clocks favor a shot. When a player chooses to shoot, the policy samples an aim for the existing trajectory planner. The simulator resolves flight, scoring and rebounds.

These are experimental heuristics. The preferences and probabilities have not been calibrated against real tracking data. The policy uses the existing defense and game rules. Its current offensive choices cover passes, drives, layups, floaters and jump shots. Use directed plays for specific foul, turnover and set-play coverage.

## Off-ball comparison

```bash
python -m tools.realism.off_ball --seeds 1 2 3 4 --duration 6 \
  --cache-dir out/replays/autonomous-cache
```

The JSON includes per-seed measurements and equally weighted means. Each pair uses the same halfcourt start, seed, NBA court and man defense. The tool measures the four teammates of the ball handler on live, controlled ticks of the first possession. It skips cuts and pass flight, stopping at the first shot release, whistle, turnover, change of possession or clip end.

| Mean across four seeds | Directed | Autonomous |
| --- | ---: | ---: |
| Share moving at least 1 m/s | 44.8% | 51.9% |
| Speed | 1.55 m/s | 1.36 m/s |
| Nearest teammate, including handler | 4.42 m | 5.68 m |
| Nearest defender | 2.21 m | 2.31 m |
| Share with nearest defender at least 2 m away | 53.4% | 63.9% |
| Controlled ticks per clip | 705.5 | 482.25 |

In this sample, off-ball players moved more often at lower average speed and had more space. Passing frequency and shot timing also changed, leaving fewer controlled ticks in autonomous play. The comparison describes whole possessions and cannot isolate how much of the difference came from the off-ball policy alone.

Run `python -m unittest tests.test_autonomous tests.test_replay_stages` for policy, reproducibility, event precedence and replay integration tests.
