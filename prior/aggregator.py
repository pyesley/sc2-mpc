"""
Aggregator: events parquet → soft-prior lookup table.

Groups (state-key, action) pairs and converts counts to probability
distributions. Filters undersampled cells (default: state must have
≥ MIN_SAMPLES events to be in the table).

Output: a pickle of a dict[StateKey, dict[Action, float]] plus a
metadata dict describing source counts.

Usage:
    python -m prior.aggregator events.parquet --out prior_table.pkl
"""

from __future__ import annotations

import argparse
import ast
import os
import pickle
import time
from collections import Counter, defaultdict
from typing import Dict, Iterator, Tuple

import pandas as pd

from .schema import (Action, StateKey, supply_bin, time_bin)


MIN_SAMPLES = 5     # state cells with fewer than this are dropped
ONLY_WINNER_ACTIONS = False  # set True to learn only from games' winners


def _parse_structures_str(s: str) -> frozenset:
    """events parquet stores `repr(sorted(dict.items()))` — invert it."""
    try:
        return frozenset(tuple(t) for t in ast.literal_eval(s))
    except Exception:
        return frozenset()


def aggregate(events_parquet: str,
              only_winner: bool = ONLY_WINNER_ACTIONS,
              min_samples: int = MIN_SAMPLES) -> Tuple[Dict, Dict]:
    """Returns (table, meta). table maps StateKey → dict[Action, prob].

    Probabilities sum to 1.0 per state. Actions never observed in a
    state get probability 0 (absent from the dict)."""
    df = pd.read_parquet(events_parquet)
    print(f"[aggregator] loaded {len(df)} rows from {events_parquet}")

    if only_winner:
        # winner_player is recorded as pid (1 or 2). player_idx is 1/2.
        df = df[df["winner_player"] == df["player_idx"]].copy()
        print(f"[aggregator] winner-only filter → {len(df)} rows")

    # Build StateKey + Action per row
    counts: Dict[StateKey, Counter] = defaultdict(Counter)
    state_totals: Counter = Counter()

    t0 = time.time()
    n_rows = 0
    for row in df.itertuples(index=False):
        structures = _parse_structures_str(row.structures_str)
        sk = StateKey(
            my_race=row.my_race,
            opp_race=row.opp_race,
            time_b=time_bin(row.time_sec),
            supply_b=supply_bin(int(row.supply_used)),
            structures=structures,
        )
        ak = Action(kind=row.action_kind, target=row.action_target)
        counts[sk][ak] += 1
        state_totals[sk] += 1
        n_rows += 1
    print(f"[aggregator] grouped {n_rows} rows into {len(counts)} state cells "
          f"in {time.time() - t0:.1f}s")

    # Normalize and filter
    table: Dict[StateKey, Dict[Action, float]] = {}
    n_dropped = 0
    for sk, action_counts in counts.items():
        total = state_totals[sk]
        if total < min_samples:
            n_dropped += 1
            continue
        table[sk] = {a: c / total for a, c in action_counts.items()}

    meta = {
        "events_path": events_parquet,
        "n_rows": n_rows,
        "n_state_cells_total": len(counts),
        "n_state_cells_kept": len(table),
        "n_state_cells_dropped": n_dropped,
        "min_samples": min_samples,
        "only_winner": only_winner,
    }
    print(f"[aggregator] kept {len(table)} cells (≥{min_samples} samples), "
          f"dropped {n_dropped}")
    return table, meta


def save(table: Dict, meta: Dict, out_path: str) -> None:
    with open(out_path, "wb") as f:
        pickle.dump({"table": table, "meta": meta}, f, protocol=4)
    size_kb = os.path.getsize(out_path) / 1024
    print(f"[aggregator] wrote {out_path} ({size_kb:.1f} KB)")


def load(path: str) -> Tuple[Dict, Dict]:
    with open(path, "rb") as f:
        data = pickle.load(f)
    return data["table"], data["meta"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("events_parquet")
    ap.add_argument("--out", default="prior_table.pkl")
    ap.add_argument("--min-samples", type=int, default=MIN_SAMPLES)
    ap.add_argument("--only-winner", action="store_true")
    args = ap.parse_args()

    table, meta = aggregate(args.events_parquet,
                              only_winner=args.only_winner,
                              min_samples=args.min_samples)
    save(table, meta, args.out)


if __name__ == "__main__":
    main()
