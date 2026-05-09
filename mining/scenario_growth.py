"""Fair-budget scenario generator.

Both sides get the same N-mineral budget. Each side independently
spends its budget on random units from a race-specific pool until the
budget can't afford the cheapest remaining unit. Result: scenarios
that are mathematically winnable (parity in resources), with diverse
compositions, at any scale we want.

Usage:
    python3 -m mining.scenario_growth \\
        --budgets 2000,3000,5000,8000,10000 \\
        --per-cell 3 \\
        --out mining/scenarios_growth.json

  --per-cell : scenarios per (budget × matchup) bucket. With 5 budgets
               × 3 matchups (TvT, TvP, TvZ) × 3-per-cell = 45 scenarios.

Pool selection:
  Us = always Terran (matches the bot's race).
  Them = Terran / Protoss / Zerg uniformly.

Pool curation:
  - Only spawn-friendly forms (e.g. SIEGETANKSIEGED, LURKERMPBURROWED).
  - Excludes one-shot / utility units that confuse outcomes
    (WidowMine, Mothership, etc.).
  - Excludes flying transports (WarpPrism, Overlord transport).
"""

from __future__ import annotations

import argparse
import json
import os
import random
from collections import Counter
from typing import Dict, List, Tuple


# (Unit type name as it spawns, mineral+vespene cost)
UNIT_POOL_TERRAN: List[Tuple[str, int]] = [
    ("MARINE", 50),
    ("MARAUDER", 125),
    ("REAPER", 75),
    ("HELLION", 100),
    ("CYCLONE", 200),
    ("SIEGETANKSIEGED", 275),
    ("THOR", 500),
    ("MEDIVAC", 100),
    ("LIBERATOR", 225),
    ("BANSHEE", 250),
    ("VIKINGFIGHTER", 225),
    ("GHOST", 200),
    ("BATTLECRUISER", 700),
]

UNIT_POOL_ZERG: List[Tuple[str, int]] = [
    ("ZERGLING", 25),    # actual cost is 50/2; round per-unit
    ("ROACH", 100),
    ("RAVAGER", 150),
    ("HYDRALISK", 150),
    ("LURKERMPBURROWED", 200),
    ("ULTRALISK", 575),
    ("MUTALISK", 200),
    ("CORRUPTOR", 250),
    ("BROODLORD", 575),
    ("QUEEN", 150),
    ("BANELING", 50),
    ("INFESTOR", 250),
]

UNIT_POOL_PROTOSS: List[Tuple[str, int]] = [
    ("ZEALOT", 100),
    ("STALKER", 175),
    ("ADEPT", 150),
    ("SENTRY", 150),
    ("IMMORTAL", 275),
    ("COLOSSUS", 500),
    ("DISRUPTOR", 250),
    ("HIGHTEMPLAR", 200),
    ("DARKTEMPLAR", 200),
    ("PHOENIX", 250),
    ("VOIDRAY", 400),
    ("TEMPEST", 600),
    ("ARCHON", 250),
]

POOLS = {
    "T": UNIT_POOL_TERRAN,
    "Z": UNIT_POOL_ZERG,
    "P": UNIT_POOL_PROTOSS,
}


def grow_comp(pool: List[Tuple[str, int]], budget: int,
               rng: random.Random) -> Dict[str, int]:
    """Spend `budget` on units from pool, picking randomly among
    affordable units each round. Stop when can't afford the cheapest.
    Returns {unit_name: count}.
    """
    comp: Counter = Counter()
    min_cost = min(c for _, c in pool)
    spent = 0
    while budget - spent >= min_cost:
        affordable = [(n, c) for n, c in pool if c <= (budget - spent)]
        if not affordable:
            break
        name, cost = rng.choice(affordable)
        comp[name] += 1
        spent += cost
    return dict(comp)


def _build_scenarios(budgets: List[int], per_cell: int,
                       seed: int = 7) -> List[Dict]:
    """Build the full ladder. For each budget, generate `per_cell`
    scenarios for each opponent race (T, Z, P)."""
    rng = random.Random(seed)
    scenarios = []
    sid = 0
    for budget in budgets:
        for opp_race in ["T", "Z", "P"]:
            for k in range(per_cell):
                us = grow_comp(POOLS["T"], budget, rng)
                them = grow_comp(POOLS[opp_race], budget, rng)
                # Skip degenerate comps (e.g. all medivacs / no fighters)
                if _is_degenerate_us(us) or _is_degenerate_them(them):
                    # try once more
                    us = grow_comp(POOLS["T"], budget, rng)
                    them = grow_comp(POOLS[opp_race], budget, rng)
                sid += 1
                scenarios.append({
                    "id": f"grow_{budget:05d}_Tv{opp_race}_{k:02d}",
                    "category": f"G_grow_{budget}_Tv{opp_race}",
                    "us_comp": us,
                    "them_comp": them,
                    "expected_action": "ATTACK",
                    "expected_outcome": "DRAW",
                    "notes": (f"Random fair fight at budget={budget}. "
                              f"us_total_units={sum(us.values())}  "
                              f"them_total_units={sum(them.values())}. "
                              f"TvT/TvP/TvZ stress tests algorithm "
                              f"adaptability across comp diversity."),
                    "budget": budget,
                    "opp_race": opp_race,
                    "seed_k": k,
                })
    return scenarios


def _is_degenerate_us(comp: Dict[str, int]) -> bool:
    """All-Medivac / all-Raven comp can't fight."""
    fighters = sum(n for k, n in comp.items()
                    if k not in ("MEDIVAC", "RAVEN"))
    return fighters == 0


def _is_degenerate_them(comp: Dict[str, int]) -> bool:
    """All-passive comp."""
    return sum(comp.values()) == 0


def _main():
    ap = argparse.ArgumentParser(description="Generate fair-budget growth scenarios")
    ap.add_argument("--budgets", default="2000,3000,5000,8000,10000",
                     help="comma-separated mineral budgets to test")
    ap.add_argument("--per-cell", type=int, default=3,
                     help="scenarios per (budget × matchup) cell")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", default="mining/scenarios_growth.json")
    args = ap.parse_args()

    budgets = [int(x) for x in args.budgets.split(",")]
    scenarios = _build_scenarios(budgets, args.per_cell, args.seed)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as fh:
        json.dump(scenarios, fh, indent=2)

    # Summary
    by_budget: Dict[int, int] = {}
    by_matchup: Dict[str, int] = {}
    avg_units = []
    for s in scenarios:
        by_budget[s["budget"]] = by_budget.get(s["budget"], 0) + 1
        m = f"Tv{s['opp_race']}"
        by_matchup[m] = by_matchup.get(m, 0) + 1
        avg_units.append(sum(s["us_comp"].values()))
    print(f"# Generated {len(scenarios)} scenarios → {args.out}")
    print(f"# Per-budget: {dict(sorted(by_budget.items()))}")
    print(f"# Per-matchup: {by_matchup}")
    print(f"# Avg us-side units: {sum(avg_units) / len(avg_units):.1f}")
    print()
    # Show 3 sample scenarios
    print("# Sample scenarios:")
    for s in scenarios[:1] + scenarios[len(scenarios)//2:len(scenarios)//2+1] + scenarios[-1:]:
        print(f"\n  {s['id']} (budget={s['budget']}, opp={s['opp_race']})")
        print(f"    us:   {s['us_comp']}  ({sum(s['us_comp'].values())} units)")
        print(f"    them: {s['them_comp']}  ({sum(s['them_comp'].values())} units)")


if __name__ == "__main__":
    _main()
