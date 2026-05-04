"""
Runtime query API for the soft prior.

  prior = PriorTable.load("prior_table.pkl")
  dist  = prior.query(my_race="T", opp_race="P", time_sec=120,
                       supply_used=18, structures_count={"CommandCenter": 1,
                                                         "SupplyDepot": 1,
                                                         "Barracks": 1})
  # dist = {Action(kind="train", target="Marine"): 0.42, ...}

If the exact state-key isn't in the table (sparse cell), the query
falls back to relaxing the structure signature progressively until a
populated cell is found. Returns an empty dict when no match exists at
any relaxation level (the macro policy should then skip the prior and
rely on LP/heuristic only).
"""

from __future__ import annotations

import pickle
from dataclasses import dataclass
from typing import Dict, FrozenSet, Iterator, Optional, Tuple

from .schema import Action, StateKey, supply_bin, time_bin


@dataclass
class PriorTable:
    table: Dict[StateKey, Dict[Action, float]]
    meta: Dict

    @classmethod
    def load(cls, path: str) -> "PriorTable":
        with open(path, "rb") as f:
            data = pickle.load(f)
        return cls(table=data["table"], meta=data["meta"])

    def __len__(self) -> int:
        return len(self.table)

    def query(self, my_race: str, opp_race: str, time_sec: float,
              supply_used: int, structures_count: dict,
              max_time_offset: int = 3,
              max_supply_offset: int = 1,
              ) -> Tuple[Dict[Action, float], dict]:
        """Look up the prior. Returns (distribution, info).

        Relaxation order (cheapest → coarsest):
          0. exact match on (race, race, time_b, supply_b, structures)
          T. expand time_b by ±1, ±2, ..., ±max_time_offset
             (with the same structures + supply)
          S. additionally allow supply_b ±max_supply_offset
          R. drop the rarest structure entries one at a time
          A. final fallback: ignore structures (race-pair + time only)

        info dict reports the relaxation level reached and the matched
        StateKey. relax_level layout:
          0          exact
          1..max_t   time-bin offset
          10..       structure-drop level
          99         all structures dropped
          -1         no match anywhere
        """
        sk_exact = StateKey(
            my_race=my_race,
            opp_race=opp_race,
            time_b=time_bin(time_sec),
            supply_b=supply_bin(int(supply_used)),
            structures=frozenset(structures_count.items()),
        )
        if sk_exact in self.table:
            return dict(self.table[sk_exact]), {
                "relax_level": 0, "matched": True, "key": sk_exact}

        # T. Time-bin neighbor expansion (preserve structures + supply)
        for off in range(1, max_time_offset + 1):
            for sign in (-1, +1):
                tb = sk_exact.time_b + sign * off
                if tb < 0:
                    continue
                sk = StateKey(my_race=my_race, opp_race=opp_race,
                               time_b=tb, supply_b=sk_exact.supply_b,
                               structures=sk_exact.structures)
                if sk in self.table:
                    return dict(self.table[sk]), {
                        "relax_level": off, "matched": True, "key": sk}

        # S. Allow supply-bin offset together with time
        for off_t in range(0, max_time_offset + 1):
            for off_s in range(1, max_supply_offset + 1):
                for sgn_t in ((-1, +1) if off_t else (0,)):
                    for sgn_s in (-1, +1):
                        tb = sk_exact.time_b + sgn_t * off_t
                        sb = sk_exact.supply_b + sgn_s * off_s
                        if tb < 0 or sb < 0:
                            continue
                        sk = StateKey(my_race=my_race, opp_race=opp_race,
                                       time_b=tb, supply_b=sb,
                                       structures=sk_exact.structures)
                        if sk in self.table:
                            return dict(self.table[sk]), {
                                "relax_level": max_time_offset + off_t + off_s,
                                "matched": True, "key": sk}

        # R. Drop rarest structures one by one (with a wider time window)
        struct_items = sorted(structures_count.items(),
                               key=lambda kv: (kv[1], kv[0]))   # rarest first
        for k in range(1, len(struct_items) + 1):
            keep = struct_items[k:]
            for off_t in range(0, max_time_offset + 1):
                for sgn_t in ((-1, +1) if off_t else (0,)):
                    tb = sk_exact.time_b + sgn_t * off_t
                    if tb < 0:
                        continue
                    sk = StateKey(my_race=my_race, opp_race=opp_race,
                                   time_b=tb, supply_b=sk_exact.supply_b,
                                   structures=frozenset(keep))
                    if sk in self.table:
                        return dict(self.table[sk]), {
                            "relax_level": 10 + k, "matched": True, "key": sk}

        # A. Structure-exact match across all time bins. The query state
        # might simply not exist at the queried time (pros are typically
        # AHEAD of where the bot's macro is), so we widen the time
        # search and take the cell with the closest time_b.
        target_struct = frozenset(structures_count.items())
        best = None
        for sk in self.table:
            if (sk.my_race == my_race and sk.opp_race == opp_race
                    and sk.structures == target_struct):
                d = abs(sk.time_b - sk_exact.time_b)
                if best is None or d < best[0]:
                    best = (d, sk)
        if best is not None:
            return dict(self.table[best[1]]), {
                "relax_level": 50, "matched": True, "key": best[1]}

        # B. Last-ditch: race-pair + time only (drop structures + supply)
        for off_t in range(0, max_time_offset + 1):
            for sgn_t in ((-1, +1) if off_t else (0,)):
                tb = sk_exact.time_b + sgn_t * off_t
                if tb < 0:
                    continue
                sk = StateKey(my_race=my_race, opp_race=opp_race,
                               time_b=tb, supply_b=sk_exact.supply_b,
                               structures=frozenset())
                if sk in self.table:
                    return dict(self.table[sk]), {
                        "relax_level": 99, "matched": True, "key": sk}

        return {}, {"relax_level": -1, "matched": False, "key": None}

    def candidates(self, my_race: str, opp_race: str, time_sec: float,
                   supply_used: int, structures_count: dict,
                   top_k: int = 10) -> list:
        """Return [(action, prob), ...] sorted by prob desc, truncated."""
        dist, _info = self.query(my_race, opp_race, time_sec, supply_used,
                                   structures_count)
        items = sorted(dist.items(), key=lambda kv: -kv[1])
        return items[:top_k]


# Convenience top-level functions
_default_table: Optional[PriorTable] = None


def set_default(path: str) -> None:
    global _default_table
    _default_table = PriorTable.load(path)


def query(*args, **kwargs):
    if _default_table is None:
        raise RuntimeError("No default prior loaded. Call prior.query.set_default('...pkl') first.")
    return _default_table.query(*args, **kwargs)
