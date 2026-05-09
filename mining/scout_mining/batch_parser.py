"""Batch scout-order parser: directory of .SC2Replay → scout_events parquet.

Multi-process; mirrors prior/batch_parser.py shape.

Usage:
    python -m mining.scout_mining.batch_parser /path/to/replays/ \
            --out scout_events.parquet --workers 22
"""

from __future__ import annotations

import argparse
import dataclasses
import glob
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import List, Tuple

from .scout_parser import ScoutEvent, parse_replay


def _worker(path: str) -> Tuple[str, List[dict]]:
    """Returns (path, list of dict rows). Empty list on failure."""
    rows = parse_replay(path)
    return path, [dataclasses.asdict(r) for r in rows]


def parse_directory(replay_dir: str, out_path: str,
                     n_workers: int = 22,
                     pattern: str = "*.SC2Replay",
                     max_replays: int = 0) -> dict:
    import pandas as pd

    paths = sorted(glob.glob(os.path.join(replay_dir, "**", pattern),
                              recursive=True))
    if max_replays > 0:
        paths = paths[:max_replays]
    print(f"[scout_batch] {len(paths)} replays under {replay_dir}")

    n_ok, n_fail, total_rows = 0, 0, 0
    all_rows: List[dict] = []
    t0 = time.time()

    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        futures = [pool.submit(_worker, p) for p in paths]
        for i, fut in enumerate(as_completed(futures)):
            path, rows = fut.result()
            if rows:
                n_ok += 1
                total_rows += len(rows)
                all_rows.extend(rows)
            else:
                n_fail += 1
            if (i + 1) % 200 == 0 or (i + 1) == len(paths):
                wall = time.time() - t0
                rate = (i + 1) / max(wall, 1e-6)
                eta_sec = (len(paths) - (i + 1)) / max(rate, 1e-6)
                print(f"  [{i+1}/{len(paths)}]  ok={n_ok} fail={n_fail} "
                      f"rows={total_rows} ({rate:.1f} replays/s, "
                      f"ETA {eta_sec/60:.1f}min)")

    if not all_rows:
        print("[scout_batch] no rows produced.")
        return {"replays_ok": n_ok, "replays_fail": n_fail, "rows": 0}

    df = pd.DataFrame(all_rows)
    df.to_parquet(out_path, index=False)
    print(f"[scout_batch] wrote {len(df)} rows to {out_path} "
          f"({os.path.getsize(out_path) / 1024:.1f} KB)")
    return {"replays_ok": n_ok, "replays_fail": n_fail,
            "rows": len(df), "out_path": out_path}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("replay_dir")
    ap.add_argument("--out", default="scout_events.parquet")
    ap.add_argument("--workers", type=int,
                    default=max(1, (os.cpu_count() or 4) - 2))
    ap.add_argument("--max-replays", type=int, default=0)
    args = ap.parse_args()
    parse_directory(args.replay_dir, args.out, n_workers=args.workers,
                     max_replays=args.max_replays)


if __name__ == "__main__":
    main()
