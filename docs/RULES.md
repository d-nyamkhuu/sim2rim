# Basketball scenarios and rulings

`rim.rules.simulate` returns a `rim.timeline.Replay`. The recording contains ten players and three officials. Even player IDs attack the positive X basket, odd player IDs attack the negative X basket. The owner is a player or official ID, or −1 during free flight. An interrupted dribble can change owners directly. A tip can have a hand contact while the owner is −1.

Run this example from the project root with NumPy installed.

```python
from rim.rules import simulate

play = simulate("horns_split", seed=1, duration=6, court="nba",
                outcomes="make_layup", require_event="made:layup",
                max_event_attempts=1)
print(play.meta["score"], play.meta["event_attempts"])
play.save("out/horns.npz")
```

## Directing a clip

`STARTS` and `OUTCOMES` in `rim.rules` list the 38 starts and 23 possession requests. Use `start="random"` for seeded selection. Its `scenario_share` gives the probability of choosing from the phase and officiating groups. A directed outcome or weights with a random start selects halfcourt. The native preview openings `layup`, `stepback`, `outlet` and `live` are also accepted without outcomes. Supported paces are 1 and 1.5. They change selected action timings and leave gravity and the 120 Hz recording clock unchanged.

| Start | Supported first possession |
| --- | --- |
| `halfcourt` | All outcomes or the live decision loop |
| `jump_ball`, `tipoff`, `inbound`, `transition` and the eight tactical sets | The opening alone or a made or missed jumper, three or layup |
| `free_throw` | One made free throw and an inbound |
| `pregame_warmup`, `break`, `timeout`, `period_end`, `game_end` | The phase itself |
| `onehand_dunk` | Dunk |
| `stepback_three` | Made or missed three |
| `pump_fake_drive` | Made or missed floater |
| Other signature moves | Made or missed layup |
| Nine officiating starts | Their own ruling |

An incompatible explicit request raises `ValueError`. An ordered sequence such as `outcomes="dunk,steal_pass,and_one"` applies on successive **changes of team possession**. A same-team rebound keeps the possession index. Weighted draws and ordered sequences are mutually exclusive. A weights mapping uses only the listed outcomes, normalized by their total. Choose compatible weights for the opening. Once the list runs out, the game continues with live reads. Undirected halfcourt play already uses live reads. Passing `autonomous=True` records that preference. It does not override a directed opening.

The duration always wins over the length of a script. A clip may end during a pass, between release and score, or before a later possession. Check `replay.events` for actual results. Use `require_event` to require an outcome, event name, or `type:kind` such as `pass:bounce`. The aliases `made` and `missed` match score and miss events. Comma-separated predicates require all names somewhere in the clip. They do not constrain multiplicity or order. A bare outcome predicate can also direct the halfcourt opening when no weights or sequence are supplied.

The first candidate uses the requested seed. Further candidates use independent deterministic streams keyed by seed and attempt. `meta["requested_seed"]` identifies the request and `meta["seed"]` identifies the accepted draw. `meta["event_attempts"]` lists each candidate seed with rejection reasons where applicable. A failed search raises `EventSearchError` with the same history in `.attempts`. The limit bounds candidate simulations, including feasible clips missing a required predicate. Configuration errors propagate immediately.

## Scope of the rulings

- The four courts supply geometry and clock settings. Shot valuation uses the last supporting toe and heel landmarks near a three-point stripe. The scorer can skip the shoe solve when the stripe is farther than leg and shoe reach. The ball solver decides makes and misses. A goaltending award credits the shooter on the descending swat without requiring a net crossing.
- Whistles use evidence within scripted interactions. A charge or moving screen uses a horizontal body-distance threshold and approach speed. A charge also requires a stationary defender over the approach window. A reach foul uses a closing body challenge. These are geometric approximations. There is no continuous referee perception, arm-contact force model, league-specific restricted-area adjudication, or automatic detection of every possible violation during autonomous play.
- Travel uses the third newly planted step in a held gather. It does not cover every pivot exception. Backcourt uses last grounded toes and the ball while the handler retains control. The three-second example uses the stationary off-ball player's centre in the lane under frontcourt control. Shot, exit and defender exceptions are outside that example.
- A stopped clock can coexist with motion while players recover the ball. A bad pass going out is called at the first out-of-bounds floor bounce. A recorded cut bridges dead time before the ensuing throw-in. Other scripted turnovers generally use a sideline restart. The game does not model all league-specific restart locations, substitutions, team foul accumulation, bonus thresholds or disqualifications.
- The shooting-foul script awards two attempts after a missed two or one after a make. The free-throw script targets makes. The opening tip goes to a designated jumper and guard. Warmup practices use one ball. Bench and postgame phases place players on routes toward huddles or midcourt. The staging code does not model a full substitution bench, detailed handshake gestures, referee sign language or a multi-period tournament.
- The coverage tests exercise individual starts, outcomes, selected combinations, crop boundaries and possession changes. Passing an event or ownership check does not certify contact realism, spectator preference or all possible seed and configuration combinations.

Run the focused tests with `python -m unittest tests.test_rules tests.test_official tests.test_staging tests.test_whistles tests.test_game tests.test_diagnostics tests.test_signature`.
