# Session Resume — Pick-Up Point for Next Session

Last updated 2026-05-09 — added per-game PDF report generator
(`mining/game_report.py`). Each game now writes 3 sister artifacts:
`<gid>.SC2Replay`, `<gid>.jsonl`, `<gid>.pdf`. The PDF has a 2x2
timeseries grid (army value / collection rate / tech spending /
workers active — blue=bot, red=enemy), Score Summary + Units tables,
and a Performance bar chart (avg unspent / supply-capped time /
workers created / APM). Bot APM is sourced from `state.score.current_apm`
recorded in JSONL snapshots; enemy APM stays 0 because bot replays
don't bind game events to players. See `mining/game_report.py`.

Earlier today (single ~6-hour push):

---

## TL;DR — start here

**State of the bot, in one paragraph:**

Built and validated the symbolic-replay-log → Claude-analysis → bot-fix
loop end-to-end this session. First fix landed cleanly (regroup gate,
+40pp at Medium). Hard difficulty was harder: tried 11 different fix
bundles at N=10–22 each and the best Hard config landed at **41%**
(macro_hard22b — regroup gate + rush gate fix only). Every layered
"improvement" since regressed because the bot's Hard-game window
(~400-500 game-sec) penalizes infrastructure tax (Armory, Factory
TechLab, Starport TechLab, 2nd EngBay) — these shrink the army during
the time window the AI uses to kill us. Conclusion: at the current
micro-AI level, **41% Hard is a micro ceiling, not a macro ceiling.**

**To resume tomorrow:**

1. Decide: tighten plans (1-2 Tank/Lib counts) OR pivot to micro
   improvements OR watch a 22f LOSS replay first.
2. The full RaceBuildPlan + LP-extension code stays in place but is
   disabled via env vars until someone validates the leaner plan.
3. The 41% baseline (macro_hard22b config) is what every future change
   must beat — set `W_ARMORY_DISABLE=1 W_RACE_PLAN_DISABLE=1 W_BUNKER_COUNT=0`
   to reproduce.

---

## Win-rate ledger from today's session

```
when           run               wr     diff       what was added
─────────────  ────────────────  ─────  ─────────  ────────────────────────────────────────────
baseline_run    Medium 50%        5W/4L/1T          (no fixes)
fix_run         Medium 90%        9W/1L            + regroup gate (+40pp from baseline)  ← LANDED
hard_run        Hard 10%          1W/9L            regroup only
hard_run2       Hard 20%          2W/8L            + value-gate
hard_run3       Hard 0%           0W/10L           + bunker (no garrison) — REGRESSION
macro_hard      Hard 50%         5W/5L            + depot cap + force-expand + EngBay+L1 + workers
macro_hard2     Hard 30%          3W/7L            + Armory + L2/L3 upgrades
macro_hard22    Hard 36%         8W/14L            N=22 baseline + extended event logs
macro_hard22b   Hard 41%         9W/13L            + corrected rush gate (drop bad signals)  ← BEST
macro_hard22c   Hard 23%         5W/17L            + race-target_composition (regression)
macro_hard22d   Hard 23%         5W/17L            race-WEIGHTS (soft) instead of targets
macro_hard22e   Hard 23%         5W/16L/1T         + full RaceBuildPlan module
macro_hard22f   Hard 18%         4W/18L            + extended LP w/ SiegeTank + Liberator
```

**Key statistic:** macro_hard22b at 41% with 9 wins is the Hard-difficulty
ceiling we've reached. macro_hard22b → 22f all use `lp_decision.build_structures`
filter when rush gate fires.

---

## What landed end-to-end (the LOOP works)

### The symbolic event log → Claude-analysis → bot-fix → measure cycle:

1. **Tier 1** (Claude reads sparse JSONL):
   Read 4 LOSS event logs at ~50KB each.
   Hypothesis: "after main army dies, bot trickle-feeds 1-3 marines."
2. **Tier 2** (Claude writes verification code):
   20-line script counting `us ≤ 3 MARINE` engagements.
   Result: 77.7% in losses vs 1.8% in wins.
3. **Tier 3** (Claude locates + writes fix):
   `mining/macro_bot.py:213-215` — `attack_launched` was one-shot.
   Added regroup gate.
4. **Validation**: 50% → 90% at Medium (+40pp).

This is the proof of concept the user asked for. Symbolic logs of 4 games,
no replay watching, no image reasoning — Claude formed a structural
hypothesis about a temporal pattern in a real-time strategy game and
verified it with code. The mechanism was actually in the bot.

---

## What's deployed and ON by default (the 41% config)

In `mining/macro_bot.py`:
- **Regroup gate** (`W_REGROUP_FRACTION=0.4`): when `attack_launched=True` and
  army drops below 40% of `phase.attack_unit_count`, reset to regrouping.
  Idle units rally to `start_location` instead of trickle-feeding.
- **Rush gate** (`_rush_signals()`): only `close_enemy` (within 35u of
  start_location) and `midfield_enemy` (≥3 combat units within 60u).
  Earlier signals (no_enemy_natural, early_combat_seen) fired in 22/22
  games and were removed.
- **LP CC-filter**: when rush gate fires, drop `COMMANDCENTER` from
  `lp_decision.build_structures` so we don't expand into a rush.
- **Depot cap**: LP weight 25 if `supply_left<4`, else 1 if `<8`, else 0
  (was unconditionally 2 for `<8` → 13-depot bloat).
- **Force-expand at t≥200s**: `_build_expansion()` builds CC at the
  natural if `n_cc==1` and not under rush threat. Cooldown 25s prevents
  the runaway-build bug.
- **EngBay@180s + L1 weapons/armor research** via plan priority list
  (works even when full RaceBuildPlan disabled).
- **Worker rebalance**: `_rebalance_workers()` transfers SCVs from
  over-saturated to under-saturated CCs.
- **Idle-marine home defense**: when not attacking, attack any enemy
  unit (incl. workers/scouts) within 30u of any townhall.
- **Save replay + symbolic JSONL** for every game.

In `mining/game_log.py`:
- One JSONL file per game at `mining/event_logs/<game_id>.jsonl`.
- Events: meta / snapshot (10s-throttled) / lp_solve (deduped) / l3 /
  scout_dispatch / scout_outcome / engagement_start / engagement_end /
  build / expand / enemy_expand / rush_detected / plan_change / outcome.
- Snapshot includes: supply, workers, army, minerals, gas, structs,
  phase, scout_summary, **per_cc** (worker count per townhall),
  **enemy_obs** (race, top units, nat/third taken times, closest enemy
  distance), **rush_signals** (which signals fired).

In `mining/run_macro_game.py`:
- `save_replay_as=mining/replays/<game_id>_macro_<diff>.SC2Replay`
  always-on.

---

## What's deployed and OFF by default (didn't land at Hard)

Set these env vars to re-enable:

| Env var | Default | What it gates |
|---------|---------|---------------|
| `W_ARMORY_DISABLE` | 1 (OFF) | Armory + L2/L3 upgrades — short-game-tax-negative |
| `W_RACE_PLAN_DISABLE` | 0 (ON) | RaceBuildPlan picker — but plans regressed |
| `W_RACE_WEIGHTS_DISABLE` | 0 (ON) | Soft race weights — mild regression |
| `W_BUNKER_COUNT` | 0 (OFF) | Bunker construction (no garrison logic) |
| `W_DEFENSE_DISABLE` | 0 (ON) | Static defense umbrella |

**Code in place but inactive at Hard:**
- `mining/race_build_plans.py` (~280 LOC) — 9 plans (TvP/T/Z standard +
  reactive Stargate/Robotics/Spire/Lurker/Mech variants). Plans use
  target counts in the 16-18 marine + 8-12 marauder range. **Targets
  too aggressive for the bot's Hard-game production window.**
- LP extension for SiegeTank + Liberator + Factory addons: shipped in
  `mining/economy_lp.py` and wired into `mining/macro_bot.py`
  (`_state_snapshot`, `_train_from_plan`, `_build_addon`). Tank trains
  at Factory+TechLab; Liberator at any Starport. **Not net-positive
  even when activated** — production capacity bottleneck.

---

## By-race breakdown — the structural problem

```
                macro_hard22 (36%)   macro_hard22b (41%)
TvP wr           0% (0/2)            33% (2/4)         ← bio struggles vs Stalker/Colossus/Disruptor
TvT wr          14% (1/6)            17% (1/5)         ← persistent worst matchup; mech mirror weak
TvZ wr          54% (7/6)            60% (6/4)         ← bio is genuinely good vs Z
```

**TvT is the most consistent weak point.** Bio mirror is structurally
unfavorable; pros switch to mech for TvT. The LP extension *should*
have helped here (Tank+Liberator) but plans were over-ambitious.

---

## Hand-watched replay observations (user, hard_run2/g003)

8 of 12 observations recoverable from symbolic logs alone:
1. Too many supply depots (13!) — visible in `build` events
2. No 2nd CC ever — visible (no `expand` event)
3. No EngBay built — visible by absence
4. Worker scouts repeatedly killed — visible in `scout_outcome`
5. No reapers in mid-game — visible by absence
6. 5 Starports but no harass — visible
7. 1-base whole game — visible in final structs

Only these 4 needed new log fields:
- "Home not walled off" — placement coordinates
- "Starport off home platform" — placement coordinates
- "19 workers on home, 16 useful" — per-CC worker count (now logged)
- "Enemy expanded, we didn't" — enemy_expand event (now logged)

---

## Open questions for tomorrow (decision points)

The user interrupted before answering this; pick up here:

**Q: Where to go from here?**
1. **Tighten plans — 1-2 Tank/Liberator each, run 22 more** — target
   counts like Tank=1, Liberator=1 (not 4-6) to minimize infra cost.
2. **Roll back to 22b config + pivot to micro** — disable Tank/Liberator
   targets, pivot to micro improvements: tank siege/unsiege, marine
   spread, focus-fire, medivac heal-and-retreat. Higher ceiling on
   micro than on comp at this stage.
3. **Watch a 22f LOSS replay first** — pick a TvP loss (g002, g004,
   g017). Drives next iteration from observation.
4. **Re-run 22f to check sample-size noise** — 18% could be noise on a
   true 30%.

User's strategic prompt was: "Build a more elaborate, researched race
aware build plan." We did that (plans + LP extension). Result:
regression. **The strategic problem is real but the LP-only change
isn't enough.** Possible fundamental work: extend bot micro AI
(positioning, tank siege, retreat) — that's where the ceiling is.

---

## Useful commands (verified working at session end)

### Reproduce best Hard config (41%):
```bash
cd /home/pyesley/sc2-mpc
L3_USE_TECH_RUSH_RAMP=1 W_TECH_RAMP_START=180 W_TECH_RAMP_FULL=300 \
W_ARMORY_DISABLE=1 W_RACE_PLAN_DISABLE=1 W_BUNKER_COUNT=0 \
DIFFS=Hard RACES=Random MAX_PARALLEL=22 SC2PATH=/home/pyesley/StarCraftII \
nohup python3 -u -m mining.run_macro_selfplay 22 > /tmp/baseline.log 2>&1 &
```

### Single game with full logging:
```bash
SC2PATH=/home/pyesley/StarCraftII OPPONENT_DIFF=Hard GAME_ID=g_$(date +%s) \
python3 -m mining.run_macro_game
# Saves: mining/replays/<gid>_macro_Hard.SC2Replay
#        mining/event_logs/<gid>.jsonl
#        mining/logs/engagements_macro_Hard_<gid>.jsonl
```

### Inspect event log:
```bash
python3 -c "
import json
events = [json.loads(l) for l in open('mining/event_logs/g000.jsonl')]
for e in events:
    if e['kind'] in ('outcome','engagement_start','engagement_end','plan_change'):
        print(e)
"
```

### Trickle analysis (verify the regroup pattern still holds):
```bash
python3 -c "
import json, glob, re
def army_size(s):
    n=0
    for p in s.split(','):
        m = re.match(r'\s*(\d+)\s+\w+', p)
        if m: n += int(m.group(1))
    return n
for path in sorted(glob.glob('mining/event_logs/g0??.jsonl')):
    events = [json.loads(l) for l in open(path)]
    out = next((e['outcome'] for e in events if e['kind']=='outcome'), '?')
    starts = [e for e in events if e['kind']=='engagement_start']
    n_total = len(starts)
    n_trick = sum(1 for e in starts if army_size(e['us']) <= 3)
    pct = 100*n_trick/n_total if n_total else 0
    print(f'{path}: {out} engs={n_total} trickle%={pct:.1f}')
"
```

---

## Files changed this session (high-volume)

```
A  mining/game_log.py                    — symbolic event logger (~280 LOC)
A  mining/race_build_plans.py            — 9 plans + picker (~280 LOC)
M  mining/macro_bot.py                    — most fixes; ~600 LOC added
                                            (regroup, rush, value-gate, bunker,
                                             expand, EngBay+upgrades, idle defense,
                                             worker rebalance, plan dispatch,
                                             Tank/Liberator wiring, all event-log hooks)
M  mining/economy_lp.py                  — LP extended for Tank+Liberator+Factory addons
M  mining/run_macro_game.py              — save_replay_as
M  mining/scout_actions/library.py       — seed frequency 1.0 → 0.0 (much earlier)
M  SESSION_RESUME.md                     — this file
```

**Nothing has been committed to git.** All changes are working-tree only.
13 separate runs of artifacts in `mining/event_logs/<run_name>/` and
`mining/replays/<run_name>/`. Disk usage from this session: ~5MB
(modest).

---

## Highlights / gotchas to read before iterating

1. **Don't bundle changes.** macro_hard22c→f all bundled multiple
   changes and couldn't isolate impact. Future: ONE change per N=22
   run, measured against 22b (41%) baseline.
2. **N=10 std is ~15pp.** A "20pp improvement" at N=10 may be noise.
   N=22 std is ~10pp (still loose). Need N=60 for robust comparison.
3. **Variance floor at N=22:** ~+8.5pp at α=0.10. Below that, can't
   reject null.
4. **The bot's eureka harness still exists** at `eureka/cli`. Active
   baseline there is `20260507_2200_tech_rush_smooth_ramp` at 61.7% wr
   vs Medium. This session worked outside that harness because we
   were testing major architectural changes, not knob tweaks. Future:
   could move winning fixes back into eureka proposals.
5. **Python stdout buffering** still fooled me once today (selfplay
   parent appeared dead but was just buffered). Use `python -u`.
6. **Build runaway bug fixed** — `_build_expansion` had no cooldown
   and called `self.build()` 854 times in one game. Cooldown=25s now.
7. **LP CC-filter** is critical — `_build_expansion` has the rush
   gate but the LP path bypasses it. Both must be gated.
8. **The regroup fix is load-bearing.** Don't disable
   `W_REGROUP_FRACTION` — it's the foundation everything else builds on.

---

## What I would do first thing tomorrow

In order:

```bash
# 1. Verify clean state (no orphan SC2 processes)
pgrep -af 'SC2_x64\|run_macro' && echo "ORPHANS — check/kill" || echo "clean"

# 2. Read this resume doc, then the memory file
less /home/pyesley/.claude/projects/-home-pyesley/memory/sc2-mpc-eureka.md

# 3. Decide direction (the four options at the bottom of the
#    "Open questions for tomorrow" section above).

# 4. If choosing "tighten plans" — modify race_build_plans.py to
#    drop Tank/Liberator targets to 1-2 each. Re-enable race plans:
#    unset W_RACE_PLAN_DISABLE  in env. Run 22 Hard, compare to 22b.

# 5. If choosing "pivot to micro" — start with marine-spread
#    behavior (currently units clump on attack-move). Look at
#    SC2 micro patterns for marine kiting.

# 6. If choosing "watch a replay" — cp the replay to your Mac:
#    scp pyesley@<box>:/home/pyesley/sc2-mpc/mining/replays/macro_hard22f/g002_macro_Hard.SC2Replay .
#    Open in SC2 Replays menu.
```
