"""Fair-budget scenario generator.

Both sides get the same N-mineral budget. Each side independently
spends its budget on units sampled from race-specific pools until the
budget can't afford the cheapest remaining unit. Result: scenarios
that are mathematically winnable (parity in resources), with diverse
compositions, at any scale we want.

Two sampling modes:
  - Uniform (default): each unit type equally likely (random comps;
    tests algorithm robustness).
  - Pro-distribution: unit types weighted by frequency in 25k pro
    replays (--pro mining/scenarios_pro.json). Realistic comps; tests
    against army shapes pros actually field. Unit types that don't
    appear in pro engagements get zero weight.

Usage:
    # Pro-distribution (realistic comps)
    python3 -m mining.scenario_growth \\
        --pro mining/scenarios_pro.json \\
        --budgets 2000,3000,5000,8000,10000 \\
        --per-cell 3 \\
        --out mining/scenarios_growth_pro.json

    # Uniform (random — original behavior)
    python3 -m mining.scenario_growth \\
        --budgets 2000,3000,5000,8000,10000 \\
        --per-cell 3 \\
        --out mining/scenarios_growth.json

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
from typing import Dict, List, Optional, Tuple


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


# Map pro-replay unit-name strings → our spawnable canonical form.
# Pro replays often log mode-forms separately (SiegeTank vs
# SiegeTankSieged); we collapse to the spawnable one.
_PRO_NAME_REMAP = {
    "SiegeTank": "SIEGETANKSIEGED",
    "LiberatorAG": "LIBERATOR",
    "WidowMineBurrowed": None,        # drop — not in our pool
    "WidowMine": None,
    "MothershipCore": None,
    "AdeptPhaseShift": None,
    "BroodlingEscort": None,
    "WarpPrism": None,
    "WarpPrismPhasing": None,
    "OrbitalCommandFlying": None,
    "Locust": None,
    "LocustMP": None,
    "LocustMPFlying": None,
    "Interceptor": None,
    "Overlord": None,
    "OverlordTransport": None,
    "Overseer": None,
    "Observer": None,
    "Changeling": None,
    "ChangelingMarine": None,
    "ChangelingZergling": None,
    "InfestorBurrowed": "INFESTOR",
    "LurkerMP": "LURKERMPBURROWED",
    "Lurker": "LURKERMPBURROWED",
    "SpineCrawlerUprooted": None,
    "SporeCrawlerUprooted": None,
    "CreepTumor": None,
    "CreepTumorBurrowed": None,
    "CreepTumorQueen": None,
}


def load_pro_distribution(pro_path: str) -> Dict[str, Dict[str, float]]:
    """Read pro engagement records, return per-race weights for each
    pool unit type, keyed by canonical (UPPER) name.

    Pro records use Capitalized unit names (e.g. 'Marine', 'SiegeTank'),
    while our pools use UPPER names. Remap to canonical and aggregate.
    Units not in our pool get zero weight (skipped).

    Returns: {race: {UNIT_NAME_UPPER: weight}}.
    """
    import json as _json
    recs = _json.load(open(pro_path))

    pool_by_race = {race: {n: c for n, c in pool}
                     for race, pool in POOLS.items()}

    raw: Dict[str, Counter] = {"T": Counter(), "P": Counter(), "Z": Counter()}
    for r in recs:
        # us is always Terran
        for ut, n in r.get("us_comp", {}).items():
            raw["T"][ut] += n
        opp = r.get("opp_race")
        if opp in raw:
            for ut, n in r.get("them_comp", {}).items():
                raw[opp][ut] += n

    # Remap to canonical names, drop ones not in our pool, aggregate
    out: Dict[str, Dict[str, float]] = {}
    for race, counts in raw.items():
        race_weights: Dict[str, float] = {}
        for raw_name, count in counts.items():
            if raw_name in _PRO_NAME_REMAP:
                canon = _PRO_NAME_REMAP[raw_name]
                if canon is None:
                    continue   # skip
            else:
                canon = raw_name.upper()
            if canon not in pool_by_race[race]:
                continue   # not in our spawnable pool
            race_weights[canon] = race_weights.get(canon, 0.0) + count
        # Normalize so weights sum to 1
        total = sum(race_weights.values()) or 1.0
        out[race] = {k: v / total for k, v in race_weights.items()}
    return out


def grow_comp(pool: List[Tuple[str, int]], budget: int,
               rng: random.Random,
               weights: Optional[Dict[str, float]] = None) -> Dict[str, int]:
    """Spend `budget` on units from pool. Stop when can't afford
    cheapest. Returns {unit_name: count}.

    weights: if provided, sample affordable units weighted by these
    per-name probabilities. If a name has no weight (or zero),
    it's skipped. If no weighted unit is affordable, fall back to
    uniform random over affordable.
    """
    comp: Counter = Counter()
    min_cost = min(c for _, c in pool)
    spent = 0
    while budget - spent >= min_cost:
        affordable = [(n, c) for n, c in pool if c <= (budget - spent)]
        if not affordable:
            break
        if weights:
            # Weighted choice over affordable
            ws = [weights.get(n, 0.0) for n, _ in affordable]
            if sum(ws) > 0:
                name, cost = rng.choices(affordable, weights=ws, k=1)[0]
            else:
                # No weighted affordable units → fall back to uniform
                name, cost = rng.choice(affordable)
        else:
            name, cost = rng.choice(affordable)
        comp[name] += 1
        spent += cost
    return dict(comp)


def _build_scenarios(budgets: List[int], per_cell: int,
                       seed: int = 7,
                       pro_weights: Optional[Dict[str, Dict[str, float]]] = None,
                       prefix: str = "grow") -> List[Dict]:
    """Build the full ladder. For each budget, generate `per_cell`
    scenarios for each opponent race (T, Z, P).

    pro_weights, when provided, gives per-race {unit_name: probability}
    weights so unit-type sampling matches pro-replay distributions.
    """
    rng = random.Random(seed)
    scenarios = []
    sid = 0
    sampled_from = "pro" if pro_weights else "uniform"
    for budget in budgets:
        for opp_race in ["T", "Z", "P"]:
            for k in range(per_cell):
                us_w = pro_weights["T"] if pro_weights else None
                them_w = pro_weights[opp_race] if pro_weights else None
                us = grow_comp(POOLS["T"], budget, rng, weights=us_w)
                them = grow_comp(POOLS[opp_race], budget, rng,
                                  weights=them_w)
                # Skip degenerate comps (e.g. all medivacs / no fighters)
                if _is_degenerate_us(us) or _is_degenerate_them(them):
                    us = grow_comp(POOLS["T"], budget, rng, weights=us_w)
                    them = grow_comp(POOLS[opp_race], budget, rng,
                                      weights=them_w)
                sid += 1
                scenarios.append({
                    "id": f"{prefix}_{budget:05d}_Tv{opp_race}_{k:02d}",
                    "category": f"G_{prefix}_{budget}_Tv{opp_race}",
                    "us_comp": us,
                    "them_comp": them,
                    "expected_action": "ATTACK",
                    "expected_outcome": "DRAW",
                    "notes": (f"Fair fight at budget={budget}, "
                              f"sampled_from={sampled_from}. "
                              f"us_total_units={sum(us.values())}  "
                              f"them_total_units={sum(them.values())}."),
                    "budget": budget,
                    "opp_race": opp_race,
                    "seed_k": k,
                    "sampled_from": sampled_from,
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
    ap.add_argument("--pro", default=None,
                     help="path to pro-engagement JSON (e.g. "
                          "mining/scenarios_pro.json). When given, sample "
                          "unit types weighted by pro frequency instead "
                          "of uniformly.")
    ap.add_argument("--prefix", default="grow",
                     help="scenario id prefix (e.g. 'growpro' for "
                          "pro-distribution variants)")
    args = ap.parse_args()

    budgets = [int(x) for x in args.budgets.split(",")]
    pro_weights = None
    if args.pro:
        print(f"# Loading pro distribution from {args.pro}")
        pro_weights = load_pro_distribution(args.pro)
        for race, w in pro_weights.items():
            top = sorted(w.items(), key=lambda kv: -kv[1])[:5]
            preview = ", ".join(f"{k}={p*100:.0f}%" for k, p in top)
            print(f"  {race}: top5  {preview}")
    scenarios = _build_scenarios(budgets, args.per_cell, args.seed,
                                    pro_weights=pro_weights,
                                    prefix=args.prefix)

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
