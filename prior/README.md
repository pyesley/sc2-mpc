# SC2 Build-Order Soft Prior

Behavioral-cloning-style soft prior over build-actions, learned non-
parametrically from pro replays. Used by the macro policy as one
input to a Eureka-tunable scoring function (combine with LP feasibility
+ heuristic to pick the next build action).

## Why this exists

AlphaStar's supervised learning step trained the policy to follow
`z`, a build-order statistic extracted from a replay (first 20
buildings + cumulative stats). Pseudo-rewards = edit distance to the
sampled build order. This module is the non-parametric equivalent:
for each binned game-state signature, store the empirical distribution
over what high-skill players did next. No NN training; just a
lookup table.

The prior is most reliable for opening play (first ~5-7 minutes).
Past that the state space explodes and per-cell sample density
degrades; treat the prior as one of several signals, not the truth.

## Pipeline

```
replays/*.SC2Replay
    │
    ▼  prior.parser.parse_replay  (stream sc2reader events,
    │                               record state at each UnitInitEvent)
    │
events.parquet                   (one row per build/train decision)
    │
    ▼  prior.aggregator           (group by StateKey, count actions,
    │                              normalize to probabilities)
    │
prior_table.pkl                  (dict[StateKey, dict[Action, prob]])
    │
    ▼  prior.query.PriorTable.query
    │
dict[Action, prob]               (consumed by macro scoring)
```

## State key (`prior.schema.StateKey`)

Hashable tuple of:
- `my_race`, `opp_race`     — `T` / `P` / `Z`
- `time_b`                  — 5-second bins through 7:00, then 30-second
- `supply_b`                — coarse: `[0,12,16,22,30,40,55,70,90,120,200]`
- `structures`              — `frozenset[(type_name, count)]`

Picked for: discriminating enough to capture distinct build paths
(stalker-rush vs CC-first vs gas-skip), coarse enough that 100s of
replays produce non-empty cells.

## Action set

Two kinds:
- `("build", structure_name)` — e.g., `Barracks`, `Refinery`
- `("train", unit_name)` — e.g., `Marine`, `Marauder`, `SCV`

All three races' types are listed in `schema.py` (extending support to
all races even though our bot is Terran).

## Query relaxation

Real game states often don't appear verbatim in the replay data, so
the query API falls back through:

1. Exact match on full `StateKey`.
2. Time-bin neighbors (±N bins, same structures + supply).
3. Time + supply offset.
4. Drop the rarest structures one by one.
5. **Structure-exact across all time bins** — pick the closest time_b.
   (This is the most useful fallback when the bot is "behind" pros.)
6. Race-pair + time only (drop structures entirely).

`info["relax_level"]` reports which level matched.

## Usage

### Build the prior from scratch

```bash
# 1. Get replays (see /home/pyesley/sc2-mpc/replays_pro/download_replays.py).
#    Bump TARGET_COUNT / MAX_PAGES in that script for more.

# 2. Parse replays → events parquet
PYTHONPATH=/home/pyesley/sc2-mpc python -m prior.batch_parser \
    /home/pyesley/sc2-mpc/replays_pro/ \
    --out prior/events.parquet --workers 8

# 3. Aggregate → soft-prior table
PYTHONPATH=/home/pyesley/sc2-mpc python -m prior.aggregator \
    prior/events.parquet \
    --out prior/prior_table.pkl --min-samples 1
```

### Query the prior

```python
from prior.query import PriorTable
pt = PriorTable.load("prior/prior_table.pkl")

dist, info = pt.query(
    my_race="T", opp_race="P",
    time_sec=60.0, supply_used=14,
    structures_count={"CommandCenter": 1, "SupplyDepot": 1},
)
# dist = {Action(kind="build", target="Barracks"): 1.0, ...}
# info["matched"], info["relax_level"], info["key"]
```

## Current coverage (100 pro replays, 2026-05-03)

| Race-pair | Replays | Events | Cells (≥1 sample) | Cells (≥3 samples) |
|---|---|---|---|---|
| P vs T | 33 | 3,629 | 1,570 | 336 |
| T vs P | 33 | 1,177 | 1,033 | 19 |
| P vs Z | 16 | 1,668 | 804 | 175 |
| T vs Z | 29 | 1,215 | 1,093 | 19 |
| Z vs T | 29 | 576 | 484 | 16 |
| P vs P | 10 | 1,459 | 755 | 137 |
| Z vs P | 16 | 341 | 281 | 8 |
| T vs T | 4 | 175 | 170 | 1 |
| Z vs Z | 7 | 143 | 102 | 8 |

**Coverage is thin** — 100 replays gives sensible signals on common
opening states (75% of test queries match) but gaps in mid-game
states (multiple structures, varied tech paths). Recommended:
**bump `TARGET_COUNT` in `replays_pro/download_replays.py` to 500-1000
and re-run** — this multiplies events ~10× without changing the
schema or pipeline.

## Tested queries (verbatim from a smoke run)

```
T vs P, t=20s,  CC only         → 100% build:Barracks    (relax=3)
T vs P, t=60s,  CC+Depot         → 100% build:Barracks    (relax=4)
T vs Z, t=50s,  CC+Depot         → 100% build:Barracks    (relax=2)
T vs P, t=90s,  CC+Depot+Rax     → 100% build:Refinery    (relax=50)
T vs P, t=120s, CC+Depot+Rax+Ref → 100% build:Barracks    (relax=50, "second Rax")
T vs T, t=45s,  CC only          → 100% build:Barracks    (relax=1)
```

These match standard Terran openers (Reaper FE, marine-marauder, mech).

## Integration sketch (next step — Eureka loop)

The macro policy's job is to pick a NEXT build action given the current
state. The Eureka loop will tune a scoring function that combines:

```python
score(action, state) = (
    + W_PRIOR    * log P_prior(action | state)        # this module
    + W_LP       * lp_feasibility(action, state)      # economy_lp.py
    + W_TEMPO    * tempo_bonus(action, state)
    + W_HEURISTIC * heuristic_score(action, state)    # macro_policy.py rules
)
```

Eureka iterates the weights and any new components Claude proposes.
Reward signal: win rate against Computer(Hard).

The prior contributes the "what would experienced players do here"
signal; LP enforces "what's affordable in 30 sec"; heuristic handles
reactive overrides (scout sees Mutas → tech anti-air).

## Limitations / known issues

1. **Sparsity at min_samples ≥ 3**: 100 replays only populates ~720 cells
   with ≥3 samples. With ~500 replays this would be ~5,000 cells.
2. **Race-pair imbalance**: only 4 T vs T games in the current sample.
   Re-run downloader, or seek out TvT-specific packs.
3. **"WarpGate" appears as a build event** for Protoss because sc2reader
   reports the gateway-to-warpgate morph as a UnitInitEvent. Filter
   if it confuses downstream consumers.
4. **No real upgrade tracking** — only structures and units. Adding
   upgrades (stim, conc shells, blink) would enrich the action space.
5. **Coarse rolling-state signature**: structure counts are cumulative.
   A "what was built in the last 60 sec" signature would be more
   actionable for late-game queries.

## Files

```
prior/
├── __init__.py
├── README.md             — this doc
├── schema.py             — StateKey, Action, time/supply binning, action set
├── parser.py             — single-replay → list of (state, action) rows
├── batch_parser.py       — directory of replays → events parquet
├── aggregator.py         — events parquet → prior_table.pkl
├── query.py              — runtime API + relaxation strategy
└── (events.parquet, prior_table.pkl)  — generated artifacts
```
