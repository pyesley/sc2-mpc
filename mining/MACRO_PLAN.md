# Macro Game Module — Design + Implementation Plan

Status: in progress (started this session). Rebuild from this doc if a session crashes.

## Goal

Replace the four hand-tuned `BuildOrder` classes in `mining/build_orders.py`
with a *strategic, scout-aware* macro layer that:

1. Picks the right army composition based on what the enemy is doing.
2. Schedules production/expansion decisions optimally given current
   resource state (via cvxpy MILP, not hand-coded supply triggers).
3. Hands the resulting army off to our existing SMPC cost variants
   (registry already in `SMPC_REGISTRY.py`) for combat micro.

Target: beat Computer(VeryHard) consistently. Stretch: beat ladder
bronze / silver opponents.

## Three layers

```
┌───────────────────────────────────────┐
│  STRATEGIC LAYER                      │   per-phase, every ~5-10s
│  MacroPolicy = build-phase tree       │
│  Picks: "current target composition"  │
└──────────────┬────────────────────────┘
               │
┌──────────────┴────────────────────────┐
│  TACTICAL ECONOMY LAYER               │   every ~3s (cvxpy)
│  EconomyLP                            │
│  Solves: given target comp + current  │
│  resources, what to build/train next? │
└──────────────┬────────────────────────┘
               │
┌──────────────┴────────────────────────┐
│  EXECUTION LAYER                      │   every step
│  MacroBot                             │
│  Issues SC2 actions (train, build,    │
│  expand) based on LP recommendations  │
└───────────────────────────────────────┘
```

Plus a sidecar:

```
┌───────────────────────────────────────┐
│  SCOUTING TRACKER                     │   every step
│  ScoutingTracker                      │
│  Maintains P(enemy_strategy | obs)    │
│  Feeds the strategic layer's          │
│  transition triggers                  │
└───────────────────────────────────────┘
```

## Layer 1: MacroPolicy (decision tree)

File: `mining/macro_policy.py`

Phases (each maps to a target composition + next-tier prereqs):

| Phase | Target composition | Triggers IN | Triggers OUT |
|---|---|---|---|
| `start` | 14 SCV, supply depot | game_start | rax built |
| `bio_core` | bio + medivacs, 1 base | rax up | scout fires below |
| `marauder_focus` | heavy marauder vs zealot/stalker | scouted ≥ 2 zealots/stalkers | game_time > 5min OR neutral |
| `anti_air` | marines + vikings | scouted starport/spire/voidray | enemy ground-only |
| `mech_transition` | tanks + marines | scouted mass roach/zergling | composition reached |
| `expand_safely` | bio + 2nd CC | game_time > 4min AND no all-in scouted | 2nd base saturated |
| `late_game_bio` | full bio + medivacs + vikings + ghosts | supply > 100 | n/a |

Phase = `dataclass` with:
- `name: str`
- `target_composition: Dict[UnitTypeId, float]` — target ratios
- `required_structures: Set[UnitTypeId]` — must-build prereqs
- `attack_supply: int` — when to push out
- `transitions: List[(condition_fn, next_phase_name)]`

`MacroPolicy.step(bot, scouting_state)` returns the current phase. Walks
transitions every step; phase changes are sticky for ≥10 game-seconds
to prevent thrashing.

## Layer 2: EconomyLP (cvxpy MILP)

File: `mining/economy_lp.py`

Solves every ~3 game seconds. Decision variables:

- `n_unit[t]: int` for each unit type — how many to TRAIN in next horizon
- `d_struct[t]: bool` for each structure type — whether to BUILD one

Constraints:
- Mineral budget: `Σ n_unit[t] · m_cost + Σ d_struct[t] · m_cost ≤ minerals + mineral_rate · H`
- Gas budget: same with gas
- Supply: `Σ n_unit[t] · supply_cost ≤ supply_left + Σ d_struct[supply_depot] · 8`
- Production capacity: `n_marine ≤ (n_rax + d_rax) · (H / marine_train_time)`
  Same for marauder (tech-lab rax), medivac/viking/banshee (starport)
- Prereqs: `d_starport ≤ 1[factory_count + d_factory ≥ 1]` (linearizable as
  big-M constraint)

Objective: maximize composition-fit score
- `Σ target_weight[unit] · n_unit[t] - λ · |n_unit[t] - target_count|²`
- (linearized as `target_count ≤ existing + n_unit + slack`, minimize slack)

Solver: `HIGHS` (MILP). Horizon: 30 game-seconds. Re-solve every ~3 sec.

Returns:
- `next_units: List[(UnitTypeId, count)]` — what to train this step
- `next_structures: List[UnitTypeId]` — what to start this step

## Layer 3: ScoutingTracker

File: `mining/scouting.py`

Maintains a probability distribution over enemy strategies. Strategies
are pre-defined buckets with prior + likelihood given observations:

| Strategy | Indicator units/structures (early game) |
|---|---|
| `zerg_zergling_rush` | early zerglings, no roach warren |
| `zerg_roach_push` | roach warren, ≥3 roaches by 4min |
| `zerg_mutalisk` | spire, ≥2 hatcheries, no roach warren |
| `protoss_zealot_rush` | gateway no cybercore, ≥3 zealots by 3:30 |
| `protoss_stalker` | cybercore + 2 gateways, stalkers seen |
| `protoss_voidray` | stargate, fleet beacon |
| `terran_bio` | 2+ rax, no factory |
| `terran_mech` | factory before rax tech, tanks |
| `terran_air` | starport with tech lab, banshee |
| `unknown` | default |

Update rule: each new observation increments the likelihood-weighted
prior of compatible strategies, normalizes. ScoutingTracker exposes:
- `top_hypothesis() -> str` — most likely enemy strategy
- `confidence() -> float` — prob of top hypothesis
- `has_air_threat() -> bool` — bool aggregate over air-strategy probs

This drives the MacroPolicy transitions.

## Layer 4: MacroBot

File: `mining/macro_bot.py`

Replaces `MiningBot` for full-macro play. Wires:
- ScoutingTracker (from observed enemy units each step)
- MacroPolicy (current phase, target comp)
- EconomyLP (production schedule)
- Existing engagement_logger + SMPC dispatch (for combat)
- Existing `harass_units` dispatch (for banshees if available)

## Training / Iteration Plan

1. **Bootstrap**: write all 4 modules with reasonable defaults from
   Claude's domain knowledge.
2. **Baseline measurement**: run 12-24 games vs each of {VeryEasy, Easy,
   Medium, Hard, Harder, VeryHard} with macro bot. Compare to existing
   heuristic builds.
3. **Iteration loop** (Eureka-style):
   - Identify failure modes (review logs of LOSS games)
   - Propose 2-3 macro-policy variants (different transition triggers,
     different target compositions per phase)
   - Run 30 games each per variant
   - Pick winner, repeat
4. **Stretch**: add NN macro layer trained on heuristic-bot replays.

## Reuse vs new code

Reused unchanged:
- `mining/build_orders.py` — the 5 build orders become *fallback templates*
  that MacroPolicy can dispatch to via phase.target_composition
- `mining/SMPC_REGISTRY.py` — the macro bot uses this for combat, same
  as the heuristic bot does
- `mining/engagement_logger.py` — unchanged
- `mining/mission_classifier.py` — unchanged

New files (this plan):
- `mining/MACRO_PLAN.md` — this doc
- `mining/macro_policy.py` — phase tree
- `mining/economy_lp.py` — cvxpy MILP
- `mining/scouting.py` — hypothesis tracker
- `mining/macro_bot.py` — bot wrapper
- `mining/run_macro_selfplay.py` — variant-iteration harness

## Open questions / risks

- **MILP solve time**: cvxpy MILP with HIGHS is fast for small problems,
  but per-step solve at 22fps would be too slow. Solution: re-solve
  every ~3 game seconds, cache the plan, execute incrementally.
- **Phase thrashing**: scouting noise could cause phase flapping. Mitigation:
  10-sec sticky lock after a transition.
- **Build-phase × SMPC mismatch**: macro phase aiming for `bio_marauder` but
  SMPC_REGISTRY only has `cost_bio_v_stalker` for the resulting fights.
  This is fine — cost variants generalize across compositions; the
  registry just falls through to a-move when no match.
- **Compute budget**: each game ~1-3 min wall clock. 30 games × 8 variants
  per Eureka iteration = 4-12 min wall. Fast enough for 5-10 iterations
  per session.

## Done criteria for v1

- Macro bot beats Computer(VeryEasy) reliably (≥80% over N=20)
- Macro bot beats Computer(Easy) more often than the best existing
  heuristic (which is mass_marine at 100% vs Easy in early batch)
- The bot demonstrably *changes phase* in response to scouted enemy
  composition (verified by log inspection)
- cvxpy LP solves in <100ms per call on observed game states
