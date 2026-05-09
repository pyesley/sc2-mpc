"""Sample N representative scenarios from the extracted pro corpus
and convert to scenario_ladder format for the SMPC test suite.

Picks scenarios with:
  - Varied source replays (≤ 3 per replay)
  - Varied unit-type signatures (≥ 4 distinct sigs per matchup)
  - Sizes spread across the (us+them) distribution

Filters out non-spawnable / morph-form unit types (LiberatorAG,
WidowMineBurrowed, etc.) — replaces with their spawnable parent.

Usage:
    python3 -m mining.scenario_sampler \\
        --pro mining/scenarios_pro.json \\
        --n-per-matchup 10 \\
        --out mining/scenarios_pro_sampled.json
"""

from __future__ import annotations

import argparse
import json
import os
import random
from collections import Counter, defaultdict
from typing import Any, Dict, List


# Map non-spawnable / morph forms back to their canonical spawnable form
_UNIT_REMAP = {
    "LiberatorAG": "Liberator",
    "WidowMineBurrowed": "WidowMine",
    "OrbitalCommandFlying": None,    # drop — non-combat
    "BarracksFlying": None,
    "FactoryFlying": None,
    "StarportFlying": None,
    "CommandCenterFlying": None,
    "WarpPrismPhasing": None,
    "MothershipCore": None,
    "SiegeTank": None,                # mode-form: drop, prefer SiegeTankSieged
    "LurkerMP": "LurkerMPBurrowed",   # canonical attacking form
    # Drop morphing eggs / cocoons
    "BanelingCocoon": None,
    "OverlordCocoon": None,
    "TransportOverlordCocoon": None,
    "Cocoon": None,
    "Egg": None,
    "Larva": None,
    "Broodling": None,                # spawned from Brood Lord, not pre-spawnable
    "Interceptor": None,              # spawned from Carrier
    "ChangelingZergling": None,
    "ChangelingMarine": None,
    "Changeling": None,
    "Locust": None,
    "LocustMP": None,
    "LocustMPFlying": None,
    "Spinecrawleruprooted": "SpineCrawler",
    "Sporecrawleruprooted": "SporeCrawler",
}


def _clean_comp(comp: Dict[str, int]) -> Dict[str, int]:
    out: Dict[str, int] = {}
    for k, n in comp.items():
        if k in _UNIT_REMAP:
            replacement = _UNIT_REMAP[k]
            if replacement is None:
                continue
            out[replacement] = out.get(replacement, 0) + n
        else:
            out[k] = out.get(k, 0) + n
    return out


def _sig(comp: Dict[str, int]) -> tuple:
    """Composition signature — sorted tuple of unit type names."""
    return tuple(sorted(comp.keys()))


def sample(records: List[Dict], n_per_matchup: int = 10,
            max_per_replay: int = 3, seed: int = 42) -> List[Dict]:
    """Sample n_per_matchup scenarios from each (us_race, opp_race)
    matchup. Spread across replays and comp signatures."""
    rng = random.Random(seed)
    by_matchup: Dict[str, List[Dict]] = defaultdict(list)
    for r in records:
        mu = f"{r['us_race']}v{r['opp_race']}"
        by_matchup[mu].append(r)
    out: List[Dict] = []
    for mu, recs in sorted(by_matchup.items()):
        rng.shuffle(recs)
        per_replay: Counter = Counter()
        sigs_seen: Counter = Counter()
        picked = []
        # First pass: prefer variety — at most 3/replay AND at least
        # 4 distinct comp signatures.
        for r in recs:
            replay = r.get("source_replay", "?")
            if per_replay[replay] >= max_per_replay:
                continue
            cleaned_us = _clean_comp(r["us_comp"])
            cleaned_them = _clean_comp(r["them_comp"])
            if (sum(cleaned_us.values()) < 15
                    or sum(cleaned_them.values()) < 15):
                continue   # filter dropped too many units
            sig = (_sig(cleaned_us), _sig(cleaned_them))
            sigs_seen[sig] += 1
            # If we already have 2 of this sig and ≥ 4 distinct sigs picked, skip
            if (sigs_seen[sig] > 2
                    and len({s for s, n in sigs_seen.items()
                              if n > 0 and s != sig}) >= 4):
                continue
            picked.append((r, cleaned_us, cleaned_them))
            per_replay[replay] += 1
            if len(picked) >= n_per_matchup:
                break
        for i, (r, us, them) in enumerate(picked):
            out.append({
                "id": f"pro_{mu}_{i:02d}",
                "category": f"P_pro_{mu}",
                "us_comp": {k.upper(): n for k, n in us.items()},
                "them_comp": {k.upper(): n for k, n in them.items()},
                # We don't know what a "correct" decision was — pros
                # usually attack when committed to a big battle. Use
                # ATTACK as a soft expectation.
                "expected_action": "ATTACK",
                "expected_outcome": "DRAW",
                "notes": (f"Pro {mu} engagement from {r['source_replay']} "
                          f"frame {r['frame_start']}: "
                          f"us={sum(us.values())} vs them={sum(them.values())}"),
                "source": {
                    "replay": r["source_replay"],
                    "frame": r["frame_start"],
                    "n_deaths_window": r.get("n_deaths_window", 0),
                },
            })
    return out


def _main():
    ap = argparse.ArgumentParser(description="Sample pro scenarios for SMPC test")
    ap.add_argument("--pro", default="mining/scenarios_pro.json")
    ap.add_argument("--n-per-matchup", type=int, default=10)
    ap.add_argument("--max-per-replay", type=int, default=3)
    ap.add_argument("--out", default="mining/scenarios_pro_sampled.json")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    with open(args.pro) as fh:
        records = json.load(fh)
    print(f"# Loaded {len(records)} pro engagements")

    sampled = sample(records, n_per_matchup=args.n_per_matchup,
                       max_per_replay=args.max_per_replay, seed=args.seed)
    print(f"# Sampled {len(sampled)}")
    with open(args.out, "w") as fh:
        json.dump(sampled, fh, indent=2)
    print(f"# Wrote {args.out}")

    # Quick summary
    by_mu: Counter = Counter()
    sizes_by_mu: Dict[str, List[int]] = defaultdict(list)
    for s in sampled:
        mu = s["category"].replace("P_pro_", "")
        by_mu[mu] += 1
        sizes_by_mu[mu].append(sum(s["us_comp"].values())
                                  + sum(s["them_comp"].values()))
    print(f"# Per-matchup breakdown:")
    for mu, n in sorted(by_mu.items()):
        sizes = sizes_by_mu[mu]
        avg = sum(sizes) / len(sizes) if sizes else 0
        print(f"  {mu}: n={n}  median_total={sorted(sizes)[len(sizes)//2]}  "
              f"avg_total={avg:.1f}  range={min(sizes)}-{max(sizes)}")


if __name__ == "__main__":
    _main()
