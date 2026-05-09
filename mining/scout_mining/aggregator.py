"""Aggregate scout-event parquet → empirical frequency table.

Output: dict[(my_race, opp_race, t_bin), Counter[spec_name]] with
absolute counts AND P(spec | cell) normalized.
"""

from __future__ import annotations

import argparse
import os
import pickle
from collections import Counter
from typing import Dict, Tuple


CellKey = Tuple[str, str, str]   # (my_race, opp_race, t_bin)


def aggregate_parquet(parquet_path: str,
                       min_samples: int = 20) -> Dict[CellKey, Dict]:
    """Returns dict[cell] = {
        'counts': dict[spec_name, int],
        'freq':   dict[spec_name, float],
        'n':      total events in cell,
    }
    Cells with fewer than `min_samples` events are dropped.
    """
    import pandas as pd

    df = pd.read_parquet(parquet_path)
    cells: Dict[CellKey, Counter] = {}
    for row in df.itertuples(index=False):
        cell = (row.my_race, row.opp_race, row.t_bin)
        if cell not in cells:
            cells[cell] = Counter()
        cells[cell][row.spec_name] += 1

    out: Dict[CellKey, Dict] = {}
    for cell, counter in cells.items():
        n = sum(counter.values())
        if n < min_samples:
            continue
        out[cell] = {
            "counts": dict(counter),
            "freq": {k: v / n for k, v in counter.items()},
            "n": n,
        }
    return out


def aggregate(parquet_path: str, out_pickle: str,
               min_samples: int = 20) -> Dict[CellKey, Dict]:
    table = aggregate_parquet(parquet_path, min_samples=min_samples)
    with open(out_pickle, "wb") as f:
        pickle.dump(table, f)
    print(f"[aggregator] wrote {len(table)} cells to {out_pickle}")
    return table


def print_summary(table: Dict[CellKey, Dict]) -> None:
    for cell in sorted(table.keys()):
        rec = table[cell]
        print(f"\n  {cell}  (n={rec['n']})")
        for spec, freq in sorted(rec["freq"].items(),
                                   key=lambda kv: -kv[1]):
            cnt = rec["counts"][spec]
            print(f"    {spec:35s} {freq*100:5.1f}%  ({cnt})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("parquet")
    ap.add_argument("--out", default="scout_freq_table.pkl")
    ap.add_argument("--min-samples", type=int, default=20)
    ap.add_argument("--print", action="store_true")
    args = ap.parse_args()
    table = aggregate(args.parquet, args.out, min_samples=args.min_samples)
    if args.print:
        print_summary(table)


if __name__ == "__main__":
    main()
