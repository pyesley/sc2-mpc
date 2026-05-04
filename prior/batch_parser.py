"""
Batch replay parser: directory of .SC2Replay → events parquet.

Multi-process across replays (each replay is independent). Skips
replays that fail to parse and reports the count.

Usage:
    python -m prior.batch_parser /path/to/replays/  --out events.parquet

Or programmatically:
    from prior.batch_parser import parse_directory
    parse_directory("/path/to/replays/", "events.parquet", n_workers=8)
"""

from __future__ import annotations

import argparse
import glob
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import List, Tuple

from .parser import parse_replay


def _worker(path: str) -> Tuple[str, List[dict]]:
    """Returns (path, list_of_rows). Empty list on parse failure."""
    return path, parse_replay(path)


def parse_directory(replay_dir: str, out_path: str,
                     n_workers: int = 8,
                     pattern: str = "*.SC2Replay",
                     max_replays: int = 0) -> dict:
    """Parse every replay under replay_dir matching pattern; write
    aggregated events to a single parquet file.

    Returns a stats dict with counts.
    """
    import pandas as pd

    paths = sorted(glob.glob(os.path.join(replay_dir, "**", pattern),
                              recursive=True))
    if max_replays > 0:
        paths = paths[:max_replays]
    print(f"[batch_parser] {len(paths)} replays under {replay_dir}")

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
            if (i + 1) % 50 == 0 or (i + 1) == len(paths):
                wall = time.time() - t0
                rate = (i + 1) / max(wall, 1e-6)
                print(f"  [{i+1}/{len(paths)}]  ok={n_ok} fail={n_fail} "
                      f"rows={total_rows} ({rate:.1f} replays/s)")

    if not all_rows:
        print("[batch_parser] no rows produced — nothing to write.")
        return {"replays_ok": n_ok, "replays_fail": n_fail, "rows": 0}

    df = pd.DataFrame(all_rows)
    df.to_parquet(out_path, index=False)
    print(f"[batch_parser] wrote {len(df)} rows to {out_path} "
          f"({os.path.getsize(out_path) / 1024:.1f} KB)")
    return {"replays_ok": n_ok, "replays_fail": n_fail, "rows": len(df),
            "out_path": out_path}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("replay_dir", help="directory containing .SC2Replay files")
    ap.add_argument("--out", default="events.parquet",
                    help="output parquet path")
    ap.add_argument("--workers", type=int,
                    default=max(1, os.cpu_count() - 2))
    ap.add_argument("--max-replays", type=int, default=0,
                    help="cap (0 = no cap)")
    args = ap.parse_args()
    parse_directory(args.replay_dir, args.out, n_workers=args.workers,
                     max_replays=args.max_replays)


if __name__ == "__main__":
    main()
