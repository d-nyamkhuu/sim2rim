# Basketball scenarios and rulings

`sim2rim.engine.rules.simulate` returns a `sim2rim.engine.timeline.Replay`. The recording contains ten players and three officials. By default even player IDs attack the positive X basket and odd player IDs attack the negative X basket. Setting `attack_sign=-1` rotates the live action by 180 degrees. Bench seats stay on the positive Y sideline. Both rows use the jersey colors assigned at the start of the clip, including during breaks and changes of possession. The owner is a player or official ID, or −1 during free flight. An interrupted dribble can change owners directly. A tip can have a hand contact while the owner is −1.

Run this example from the project root with NumPy installed.

```python
from sim2rim.engine.rules import simulate

play = simulate("horns_split", seed=1, duration=6, court="nba",
                outcomes="make_layup", require_event="made:layup",
                max_event_attempts=1)
print(play.meta["score"], play.meta["event_attempts"])
play.save("out/horns.npz")
```

## Directing a clip

`STARTS` and `OUTCOMES` in `sim2rim.engine.rules` list the 38 starts and 23 weighted possession outcomes. To direct a missed hook or lob layup, pass `miss_hook` or `alley_oop_layup` in `outcomes`. Those extra finishes are outside the weighted distribution.

Use `start="random"` for seeded selection. Its `scenario_share` gives the probability of choosing one of the six game phases. Other draws use the five core openings, with halfcourt twice as likely as each other opening. With ordered outcomes or weights, the random opening comes from the five core starts and skips phase draws. With `autonomous=True`, a random opening defaults to halfcourt. A required event can select a specific start first. The native preview openings `layup`, `stepback`, `outlet` and `live` are also accepted without outcomes.

Positive finite pace values change action timings while leaving gravity and the 120 Hz recording clock unchanged. The game bounds timing adjustments to 0.6–1.8. Omitting defense in the native interface chooses man (55%), zone 2–3 (20%), zone 3–2 (12%) or press (13%). A prescribed switch or zone set can change this choice.

| Start | Supported first possession |
| --- | --- |
| `halfcourt` | All outcomes or the live decision loop |
| `jump_ball`, `tipoff`, `inbound`, `transition` and the eight tactical sets | All 23 outcomes, applied after the opening action |
| `free_throw` | One made free throw and an inbound by default, or request `missed:free_throw` for a rebound. A planned field goal or turnover waits for the next possession. |
| `pregame_warmup`, `break`, `timeout`, `period_end`, `game_end` | The phase itself |
| `onehand_dunk` | Dunk |
| `stepback_three` | Made or missed three |
| `pump_fake_drive` | Made or missed floater |
| Other signature moves | Made or missed layup |
| Nine officiating starts | Their own ruling |

An incompatible explicit request raises `ValueError`. An ordered sequence such as `outcomes="dunk,steal_pass,and_one"` applies on successive **changes of team possession**. A same-team rebound keeps the possession index. Explicit outcomes take priority over weighted draws. A weights mapping overrides just the named entries of `DEFAULT_WEIGHTS`, then the simulator normalizes the entire distribution. Set a weight to zero to remove that finish. Once the list runs out, any supplied weights guide later possessions. Otherwise the game continues with live reads. Undirected halfcourt play already uses live reads. Passing `autonomous=True` records that preference. It does not override a directed opening.

The duration always wins over the length of a script. A clip may end during a pass, between release and score, or before a later possession. Check `replay.events` for actual results. Use `require_event` to require an outcome, event name, or `type:kind` such as `pass:bounce`. The aliases `made` and `missed` match score and miss events. Comma-separated predicates require all names somewhere in the clip. They do not constrain multiplicity or order. A bare outcome predicate can also direct a compatible opening when no weights or sequence are supplied. With an unspecified start, `handshake`, `timeout_end`, `pass:skip`, `referee_signal:ref_foul` and other specific requests can direct the relevant opening or move.

The first candidate uses the requested seed. Further candidates use independent deterministic streams keyed by seed and attempt. `meta["requested_seed"]` identifies the request and `meta["seed"]` identifies the accepted draw. `meta["event_attempts"]` lists each candidate seed with rejection reasons where applicable. A failed search raises `EventSearchError` with the same history in `.attempts`. The limit bounds candidate simulations, including feasible clips missing a required predicate. Configuration errors propagate immediately.

## Scope of the rulings

- The four courts supply geometry and clock settings. Shot valuation uses the last supporting toe and heel landmarks near a three-point stripe. The scorer can skip the shoe solve when the stripe is farther than leg and shoe reach. The ball solver decides makes and misses. A goaltending award credits the shooter on the descending swat without requiring a net crossing.
- Whistles use evidence within scripted interactions. A charge or moving screen uses a horizontal body-distance threshold and approach speed. A charge also requires a stationary defender over the approach window. A reach foul uses a closing body challenge. These are geometric approximations. There is no continuous referee perception, arm-contact force model, league-specific restricted-area adjudication, or automatic detection of every possible violation during autonomous play.
- Travel uses the third newly planted step in a held gather. It does not cover every pivot exception. Backcourt requires the last grounded heels and toes and the ball to cross the far edge of the painted division line. A grounded shoe returning to the stripe under continuous control triggers the call. The three-second example uses the stationary off-ball player's centre in the lane under frontcourt control. Shot, exit and defender exceptions are outside that example.
- A stopped clock can coexist with motion while players recover the ball. A bad pass going out is called at the first out-of-bounds floor bounce. A recorded cut bridges dead time before the ensuing throw-in. Other scripted turnovers generally use a sideline restart. The game does not model all league-specific restart locations, substitutions, team foul accumulation, bonus thresholds or disqualifications.
- The shooting-foul script awards two attempts after a missed two or one after a make. Foul-award free throws target makes. The opening tip goes to a designated jumper and guard. Warmup practices use one ball. A timeout begins during a live dribble and includes an official collecting the ball, a sideline huddle, the return and an inbound. A break stages the huddle and return. These sequences compress dead time. Tipoff includes a walk from the benches. Postgame pairs approach midcourt and meet palms. Referee gestures include pointing, a raised arm, a two-hand timeout gesture, a rolling travel signal, an inbound count and both arms raised for a made three. The native `n_refs` option limits which officials may signal. The production sampler also removes officials beyond that count. The skeleton supports palm positions but lacks finger articulation. The staging code does not model a full substitution bench or a multi-period tournament.
- The coverage tests exercise individual starts, outcomes, selected combinations, crop boundaries and possession changes. Passing an event or ownership check does not certify contact realism, spectator preference or all possible seed and configuration combinations.

## Inspecting the production labels

The production sampler retains the 120 Hz event tick even if contact falls between output frames. Sample with `sim2rim.simulate(seed=15, duration=5.4, fps=24, start="tov_charge")` to see the charge and recovery.

| Ruling | Evidence |
| --- | --- |
| `buzzer_beater` | The shot carries `buzzer_remaining` and `released_before_buzzer`. The ruling gives the shooter, points and `margin_s`. |
| `shot_clock_violation` | The player's held ball remains in view at the horn. The violation records `released_before_buzzer=False`. |
| `toe_on_line` | Both the call and the shot carry `foot_to_3pt_line_m`, signed from the outside edge of the stripe. |
| `goaltending` | The violation identifies the shooter in `other`. The attributes give contact coordinates, the incoming vertical speed and the distance from the nearest defending palm. A single awarded basket credits the shooter. |
| `tov_charge` | A set defender recoils and recovers during `action:charge_fall`. The restart waits for recovery. |
| `moving_screen` | The screener moves during the interval from the screen event to contact. This and the charge yield `turnover:offensive_foul`. |
| `break`, `timeout` | The `action:hands_on_knees` interval covers a player leaning forward, bracing and straightening up again. |

Run the focused tests with `python -m unittest tests.test_rules tests.test_moves tests.test_official tests.test_officiating tests.test_staging tests.test_whistles tests.test_game tests.test_diagnostics tests.test_signature`.
