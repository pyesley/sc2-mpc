"""Per-race-pair coverage report from an events parquet.

Reports, for each (my_race, opp_race) pair:
  - distinct replays observed from that perspective
  - total events
  - distinct StateKey cells with >=1, >=3, >=5 samples

Usage:
    python -m prior.coverage_report prior/events_5k.parquet
"""

from __future__ import annotations

import argparse
import ast
from collections import Counter, defaultdict

import pandas as pd

from .schema import StateKey, supply_bin, time_bin


def _structures_to_frozenset(s: str) -> frozenset:
    try:
        return frozenset(tuple(t) for t in ast.literal_eval(s))
    except Exception:
        return frozenset()


def coverage(parquet_path: str) -> pd.DataFrame:
    df = pd.read_parquet(parquet_path)
    print(f"[coverage] loaded {len(df):,} events from {parquet_path}")

    pair_replays: dict = defaultdict(set)
    pair_events: Counter = Counter()
    pair_cell_counts: dict = defaultdict(Counter)

    for row in df.itertuples(index=False):
        pair = (row.my_race, row.opp_race)
        pair_replays[pair].add(row.replay_id)
        pair_events[pair] += 1
        sk = StateKey(
            my_race=row.my_race,
            opp_race=row.opp_race,
            time_b=time_bin(row.time_sec),
            supply_b=supply_bin(int(row.supply_used)),
            structures=_structures_to_frozenset(row.structures_str),
        )
        pair_cell_counts[pair][sk] += 1

    rows = []
    for pair, cell_counts in pair_cell_counts.items():
        n_cells_1 = len(cell_counts)
        n_cells_3 = sum(1 for c in cell_counts.values() if c >= 3)
        n_cells_5 = sum(1 for c in cell_counts.values() if c >= 5)
        rows.append({
            "my": pair[0],
            "opp": pair[1],
            "replays": len(pair_replays[pair]),
            "events": pair_events[pair],
            "cells_ge1": n_cells_1,
            "cells_ge3": n_cells_3,
            "cells_ge5": n_cells_5,
        })

    out = pd.DataFrame(rows).sort_values(["my", "opp"]).reset_index(drop=True)

    # Summary totals
    totals = pd.DataFrame([{
        "my": "ALL",
        "opp": "ALL",
        "replays": df["replay_id"].nunique(),
        "events": len(df),
        "cells_ge1": out["cells_ge1"].sum(),
        "cells_ge3": out["cells_ge3"].sum(),
        "cells_ge5": out["cells_ge5"].sum(),
    }])
    return pd.concat([out, totals], ignore_index=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("parquet", help="path to events parquet")
    args = ap.parse_args()
    table = coverage(args.parquet)
    print()
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
