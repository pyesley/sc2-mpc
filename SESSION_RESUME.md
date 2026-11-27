# Session Resume — Pick-Up Point for Next Session

Last updated **2026-05-09 late evening** — geometry / 3-layer architecture
session. Built MapAnalyzer integration, Strategic/Tactical/Execution
layer split, replay-debugging PNGs, and "wall the natural" intent. Hit
a regression hunt that's still open. The PNG diagnostic is genuinely
useful and should be the cornerstone of debugging from here.

---

## TL;DR — start here

**State of the bot, in one paragraph:**

The v3 baseline (41% wr, 9W/13L vs Hard, N=22, run = `micro_hard22_smpc_v3`)
is still the high-water mark. Today's session built the architectural
foundation for geography-aware play (MapAnalyzer + Geometry layer +
Strategic-intent scaffold + per-game replay PNGs) and several concrete
intents (better bunker placement, wall the natural, find_placement-driven
structure placement). **All of those changes regress wr to 0–9% even when
behavior knobs are disabled** — pointing at something in `find_placement`
for production buildings, or in MapData lazy construction, or in
`StrategyLayer.step`. The diagnostic infrastructure (PNG dumps, terrain
caching, JSONL→PNG re-renderer) is solid and validated.

**To resume tomorrow:**

1. Confirm the regression source. Add `W_FIND_PLACEMENT_DISABLE=1` env
   guard to `_build_structure` in `mining/macro_bot.py` (the
   `if self.geometry is not None: target = await
   self.geometry.structure_placement(...)` block) and re-run the
   ablation. Expected runtime: one N=22 batch (~25–50 min wall).
2. While it runs, eyeball v3 baseline WIN vs LOSS PNGs in
   `mining/maps/v3_baseline/` to find spatial patterns that
   differentiate them. Possible 5th leverage point.
3. Once regression source is identified, design a fix that lands
   geometry-aware bunker placement + the wall the natural intent
   without regressing macro production.

---

## What's in the code (committed shape, end of session)

### New modules
- **`mining/geometry.py`** — Tactical/Geometric layer. Class `Geometry` wraps
  python-sc2 + MapAnalyzer primitives:
  - `bunker_placement()` → choke-aware position via `map_chokes`
  - `natural_wall_slots()` → MDRamp `corner_walloff` + `middle_walloff_depot`
    for canonical Terran wall slots, anchored on `expansion_locations` with
    home-side guard (`d_us > 0.85*d_en` rejects forward expansions)
  - `structure_placement(s, anchor, max_distance, addon)` → `find_placement`
  - `safe_path_waypoint(from_pt, target, step=12)` → A* with influence
    around visible enemy combat units
  - `edge_of_vision_toward(target, from_pt)` → clamps target to vision boundary
  - `has_vision`, `is_walkable`, `main_ramp_*` helpers
  - Lazy `map_data` property (one-shot per game, cached). Disable with
    `W_MAP_ANALYZER_DISABLE=1`.
- **`mining/strategic_intent.py`** — Strategic layer scaffold. `StrategyLayer.step()`
  emits `Intent` objects (`place_bunker`, `wall_natural`, `wall_main_ramp`,
  `attack_path`, `deny_high_ground_vision`, `secure_third`). Currently mostly
  observational — the seam exists; future intents plug in here.
- **`mining/replay_map_dump.py`** — Per-game PNG renderer for live runs.
  Reads `bot._geom_log` (bunker tile, wall slots, attack waypoints) and
  renders matplotlib overlay on terrain + pathing background. Also caches
  terrain to `mining/maps/_terrain_cache/<map_name>.npz` on first call.
- **`mining/render_jsonl_map.py`** — Post-hoc JSONL renderer. Doesn't need a
  live bot. Renders battle positions colored by predicted verdict, with
  terrain background pulled from the cache. CLI:
  `python -m mining.render_jsonl_map RUN_NAME [output_dir]`.
- **`map_analyzer/`** + **`extension/ma_ext.c`** + **`mapanalyzerext.cpython-312-...so`**
  — Vendored MapAnalyzer source, C extension rebuilt for Python 3.12 + numpy 2.x.
  Patched 18 deprecated `obj->data`/`obj->dimensions`/`obj->strides` accesses
  to the modern `PyArray_*` macros.

### Wired into `mining/macro_bot.py`
- `Geometry` instance lazily constructed on first `on_step`
- `StrategyLayer.step()` called after `policy.step()`
- `_build_static_defense` uses `geometry.bunker_placement()` (W_BUNKER_COUNT default 1)
- `_build_natural_wall` calls `geometry.natural_wall_slots()` and places depots
  via `bot.build` (W_WALL_NATURAL_DISABLE=1 to disable)
- `_build_structure` routes through `geometry.structure_placement` with
  `addon_place=True` for production buildings — **no env guard yet, add tomorrow**
- `_garrison_bunkers` loads idle marines into ready bunkers via `unit.smart`
  (W_GARRISON_DISABLE=1 to disable)
- Attack target rewriting: opt-in `W_VISION_GATE_ENABLE=1` /
  `W_ASTAR_ENABLE=1`. **Currently OFF by default — they regressed the bot.**
- `on_end` calls `replay_map_dump.dump_for_macro_bot` to write
  `mining/maps/<run_name>/<game_id>.png`

### Other surviving changes
- `mining/macro_policy.py` — `expand_safely` phase has a third transition:
  `(_time_above(7*60), "late_bio")` so the phase machine doesn't deadlock
  when supply is *decreasing* (worker harass case from g007/g014 in v3).
  3 LOC. Believed harmless.

---

## Win-rate ledger from this session

```
when             run                              wr            what was tested
─────────────    ──────────────────────────────  ───────────   ────────────────────────────────────────────────────
[v3 baseline]    micro_hard22_smpc_v3            41% (9W/13L)  the high-water mark (this session's goal to beat)
earlier today    micro_hard22_smpc_v4            14% (3W/19L)  rally-to-ramp regression — REVERTED
earlier today    micro_hard22_smpc_v5_abc         9% (2W/20L)  SCV-pull + bunker-garrison + phase-fallback — REGRESSED
geom_v1          micro_hard22_geom_v1             0% (0W/22L)  numpy 1.x downgrade broke cvxpy — INVALID DATA
geom_v2          micro_hard22_geom_v2             0% (0W/22L)  full geometry stack, vision-edge + A* enabled
geom_v3          micro_hard22_geom_v3             0% (0W/22L)  vision-edge ON, A* OFF — vision-edge clamps target to ~5-15 tiles ahead (PNG SHOWED THIS)
geom_v4          micro_hard22_geom_v4             0% (0W/22L)  vision-edge OFF (default), wall + bunker + garrison ON
geom_v5_baseline micro_hard22_geom_v5_baseline   4.5% (1W/21L) ALL geometry behavior OFF; only find_placement + Geometry construction remain
geom_v6_no_findplace [NOT RUN — bedtime]         ?             W_FIND_PLACEMENT_DISABLE=1, suspected fix
```

**Conclusion:** the regression is in `find_placement` for production
buildings, OR in MapData lazy construction, OR in `StrategyLayer.step`.
Tomorrow's first task is to confirm which.

---

## The PNG diagnostic — keep using this

**Live runs:** every game writes `mining/maps/<RUN_NAME>/<gid>.png` in
`on_end`. Shows bunker tile, wall slots, attack waypoint trail (sampled
every 30 game-sec), region centers (R0/R1/...), map chokes (purple
diamonds), and terrain (gray cliffs, walkable in white).

**Already-played JSONLs:** render via `python -m mining.render_jsonl_map
<RUN_NAME> [output_dir]`. Less rich (no decision overlay) but shows
battle positions colored by predicted verdict (green=ENGAGE_GOOD,
yellow=MARGINAL, red=RETREAT-pred). Already rendered for v3 baseline at
`mining/maps/v3_baseline/`.

**The PNG paid off twice this session:**
1. Showed wall slots placed at the *enemy* main when the bot's natural
   anchor logic was buggy (smoke_geom_v3b).
2. Showed the army centroid stalled at edge-of-vision creeping forward
   in 4-tile chunks instead of committing to the enemy main
   (`micro_hard22_geom_v3/g000.png`). This was the smoking gun for the
   `edge_of_vision_toward` regression.

When tomorrow's investigation hits anything spatial, render PNGs first.

---

## Concrete things wired but NOT helping yet

These are wired up correctly. Each individually may be valuable but the
current bundling regresses the bot. Probably need one-at-a-time validation.

| Behavior | Knob to enable | Expected benefit |
|---|---|---|
| Bunker at choke (vs blind toward-enemy) | `W_BUNKER_COUNT=1` (default 1) | Defends real harass corridor |
| Wall the natural (depots + middle rax) | (default on; `W_WALL_NATURAL_DISABLE=1` to off) | Closes worker-harass corridor |
| Bunker garrison (load 4 marines) | (default on; `W_GARRISON_DISABLE=1` to off) | Bunker actually fires |
| `find_placement` for production | (always on currently; **needs disable env var**) | No more off-platform Starports |
| A* with influence around enemies | `W_ASTAR_ENABLE=1` | Routes around stalker fire arcs |
| Vision-edge clamp | `W_VISION_GATE_ENABLE=1` | Stops at fog boundary instead of marching blind |
| Phase fallback `expand_safely → late_bio @ t>7min` | (always on, 3 LOC, believed harmless) | Unstucks the phase machine in g007/g014 worker-spiral case |

---

## Tomorrow's plan, in order

1. **Add `W_FIND_PLACEMENT_DISABLE` env guard** in
   `mining/macro_bot.py::_build_structure` around the
   `await self.geometry.structure_placement(...)` block. Code shape:
   ```python
   target = None
   if (self.geometry is not None and os.environ.get(
           "W_FIND_PLACEMENT_DISABLE", "0") != "1"):
       target = await self.geometry.structure_placement(
           s, anchor=anchor, max_distance=20, addon=addon_needed)
   if target is None:
       target = anchor
   ```
2. **Run** `RUN_NAME=micro_hard22_geom_v6_no_findplace
   W_BUNKER_COUNT=0 W_WALL_NATURAL_DISABLE=1 W_GARRISON_DISABLE=1
   W_FIND_PLACEMENT_DISABLE=1 python -m mining.run_macro_selfplay 22`.
   Outcomes:
   - **wr ≈ 41%** → `find_placement` is the bug. Investigate why
     (returning None too often? bad positions? blocking addons?).
   - **wr still ~5%** → `find_placement` is benign; the regression
     is in MapData construction or `StrategyLayer.step`. Add a
     `W_GEOMETRY_DISABLE=1` that skips the lazy Geometry construction
     entirely; rerun.
3. **Visually compare v3 WIN vs LOSS PNGs** in `mining/maps/v3_baseline/`.
   The wins (g000, g005, g011, g013, g015, g018, g019, g020, g021) all
   had ~33 ENGAGE_GOOD battles spread spatially. The losses had ~15 with
   more RETREAT predictions. Look at where the losses' battles cluster
   — defensive vs offensive — and whether terrain features (cliffs,
   chokes) align with the loss pattern.
4. **Once regression is fixed**, layer features back ONE AT A TIME and
   measure each:
   - `find_placement` only (if it's the bug, fixed version)
   - + bunker at choke
   - + wall the natural
   - + garrison
   - Each step measured at N=22 vs 41% baseline. **Don't bundle.**

---

## Key files (paths absolute from `/home/pyesley/sc2-mpc/`)

| Concern | File |
|---|---|
| Live PNG renderer | `mining/replay_map_dump.py` |
| JSONL→PNG renderer | `mining/render_jsonl_map.py` |
| Tactical geometry | `mining/geometry.py` |
| Strategic intents | `mining/strategic_intent.py` |
| MapAnalyzer source | `map_analyzer/`, `extension/ma_ext.c` |
| Built C extension | `mapanalyzerext.cpython-312-x86_64-linux-gnu.so` and `map_analyzer/cext/mapanalyzerext.so` (same file, copied) |
| Bot main loop | `mining/macro_bot.py` (lazy Geometry init in `on_step`, attack-rewrite block ~line 350, `_build_structure` ~line 1359) |
| Phase machine | `mining/macro_policy.py` (the new 7-min fallback is in `expand_safely` transitions) |
| Live PNG dumps from this session | `mining/maps/micro_hard22_geom_v{2,3,4}/`, `mining/maps/micro_hard22_geom_v5_baseline/` |
| v3 baseline PNGs (post-hoc) | `mining/maps/v3_baseline/` |
| Terrain cache | `mining/maps/_terrain_cache/Simple64.npz` |

---

## Big-picture takeaways

1. **Architecture is sound.** Strategic / Tactical / Execution split, with
   MapAnalyzer feeding the Tactical layer, is the right shape. Plug-in
   intents work. The seam holds even when individual intents misbehave.
2. **PNG diagnostics are a force multiplier.** Both bugs surfaced this
   session (wall slots at enemy base, army stalled at vision edge) were
   essentially impossible to see from JSONL alone but were obvious once
   the spatial picture was on screen.
3. **The 41% Hard ceiling is robust.** Every "improvement" in this and
   the previous session has either regressed or stayed flat. The path
   above 41% probably requires unit-level micro that's currently absent —
   "if you take damage from an invisible source, retreat" — not just
   better target rewriting.
4. **MapAnalyzer is now in the project for good.** Vendored, rebuilt,
   imports clean alongside numpy 2.x and burnysc2 7.x. Future sessions
   can use it for region-aware retreat, A* attack pathing (once the
   target-rewrite design is fixed), Overlord-spot vision denial, etc.
