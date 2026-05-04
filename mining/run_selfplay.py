"""
Parallel self-play harness for scenario mining.

Launches N games as separate subprocesses, varying (build_order,
opponent_race, difficulty) combinatorially. Each subprocess runs
`python -m mining.run_one_game` with config in env vars. Stdout is
parsed for game results and flagged-scenario dumps.

Usage:
    python -m mining.run_selfplay [n_games]

Env vars:
    BUILDS         comma list, default = all 4 build orders
    DIFFS          comma list, default = VeryEasy,Easy,Medium,Hard
    RACES          comma list, default = Random
    MAP_NAME       default = Simple64
    MAX_PARALLEL   default = 8
    RUN_TIMEOUT    seconds per game, default = 1200 (20 min)
    LOG_DIR        default = mining/logs
    EXTRACTED_DIR  default = mining/extracted

Output: aggregated WIN/LOSS counts per (build, diff), full list of
flagged scenarios written to stdout, per-game lines for transparency.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from itertools import product
from typing import List, Tuple

from .build_orders import BUILD_ORDERS


SC2PATH_DEFAULT = "/home/pyesley/StarCraftII"


def run_one(game_id: int, build: str, diff: str, race: str, map_name: str,
            sc2path: str, log_dir: str, extracted_dir: str, timeout: int) -> dict:
    env = os.environ.copy()
    env["SC2PATH"] = sc2path
    env["BUILD_ORDER"] = build
    env["OPPONENT_DIFF"] = diff
    env["OPPONENT_RACE"] = race
    env["MAP_NAME"] = map_name
    env["LOG_DIR"] = log_dir
    env["EXTRACTED_DIR"] = extracted_dir
    env["GAME_ID"] = f"g{game_id:03d}"
    # Single-thread numpy/BLAS so parallel games don't thrash each other.
    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS",
              "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS",
              "VECLIB_MAXIMUM_THREADS"):
        env[k] = "1"

    t0 = time.time()
    try:
        proc = subprocess.run(
            [sys.executable, "-m", "mining.run_one_game"],
            env=env,
            cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        out = proc.stdout + "\n" + proc.stderr
        rc = proc.returncode
    except subprocess.TimeoutExpired as e:
        out = (e.stdout or "") + "\n" + (e.stderr or "") + "\n[TIMEOUT]"
        rc = -1
    wall = time.time() - t0

    result = "ERROR"
    m = re.search(r"GAME RESULT:\s+(\w+)", out)
    if m:
        result = m.group(1)

    n_engagements = len(re.findall(r"^ENGAGEMENT:", out, re.MULTILINE))
    flagged_paths = re.findall(r"^FLAGGED_SCENARIO:\s+(\S+)\s*$", out, re.MULTILINE)
    flagged_paths = [p for p in flagged_paths if not p.startswith("ERROR")]

    return {
        "id": game_id,
        "build": build,
        "diff": diff,
        "race": race,
        "result": result,
        "n_engagements": n_engagements,
        "flagged_paths": flagged_paths,
        "wall_time": wall,
        "returncode": rc,
        "stdout_tail": "\n".join(out.splitlines()[-20:]),
    }


def aggregate(results: List[dict]) -> None:
    n = len(results)
    print()
    print("=" * 78)
    print(f"SELF-PLAY SUMMARY ({n} games)")
    print("=" * 78)

    # Outcomes per (build, diff)
    by_pair = defaultdict(lambda: defaultdict(int))
    for r in results:
        key = (r["build"], r["diff"])
        by_pair[key][r["result"]] += 1
        by_pair[key]["TOTAL"] += 1

    print()
    print(f"{'build':<24} {'diff':<10} {'WIN':>4} {'LOSS':>5} {'TIE':>4} {'ERR':>4}  win%")
    print("-" * 70)
    for (build, diff), counts in sorted(by_pair.items()):
        total = counts["TOTAL"]
        wp = (100.0 * counts.get("WIN", 0) / total) if total else 0.0
        print(f"{build:<24} {diff:<10} "
              f"{counts.get('WIN', 0):>4} {counts.get('LOSS', 0):>5} "
              f"{counts.get('TIE', 0):>4} {counts.get('ERROR', 0):>4}  "
              f"{wp:5.1f}%")

    # Engagements
    total_eng = sum(r["n_engagements"] for r in results)
    print(f"\nTotal engagements logged: {total_eng}")
    print(f"Mean per game: {total_eng / max(1, n):.1f}")

    # Flagged scenarios
    all_flagged = []
    for r in results:
        all_flagged.extend(r["flagged_paths"])
    print(f"\nFlagged scenarios (should-have-won-but-lost): {len(all_flagged)}")
    for p in all_flagged:
        print(f"  {p}")

    # Per-game line
    print("\nPer-game:")
    for r in sorted(results, key=lambda x: x["id"]):
        print(f"  game {r['id']:3d} | {r['build']:<22} vs {r['race']:<8} "
              f"({r['diff']:<10}) | {r['result']:<6} | "
              f"eng={r['n_engagements']:2d} flagged={len(r['flagged_paths'])} "
              f"wall={r['wall_time']:5.1f}s")


def main():
    n_games = int(sys.argv[1]) if len(sys.argv) > 1 else 8

    builds = os.environ.get("BUILDS", ",".join(BUILD_ORDERS.keys())).split(",")
    diffs = os.environ.get("DIFFS", "VeryEasy,Easy,Medium,Hard").split(",")
    races = os.environ.get("RACES", "Random").split(",")
    map_name = os.environ.get("MAP_NAME", "Simple64")
    max_parallel = int(os.environ.get("MAX_PARALLEL", "8"))
    timeout = int(os.environ.get("RUN_TIMEOUT", "1200"))
    sc2path = os.environ.get("SC2PATH", SC2PATH_DEFAULT)
    log_dir = os.environ.get("LOG_DIR", "mining/logs")
    extracted_dir = os.environ.get("EXTRACTED_DIR", "mining/extracted")

    builds = [b.strip() for b in builds if b.strip()]
    diffs = [d.strip() for d in diffs if d.strip()]
    races = [r.strip() for r in races if r.strip()]

    # Round-robin assignment so we cover the (build × diff × race)
    # cross-product as evenly as n_games allows.
    combos = list(product(builds, diffs, races))
    configs = []
    for i in range(n_games):
        b, d, r = combos[i % len(combos)]
        configs.append((i, b, d, r))

    print(f"Launching {n_games} games, {max_parallel} parallel, "
          f"map={map_name}, timeout={timeout}s")
    print(f"  builds={builds}")
    print(f"  diffs={diffs}")
    print(f"  races={races}")
    t0 = time.time()

    results: List[dict] = []
    with ProcessPoolExecutor(max_workers=max_parallel) as ex:
        futures = {
            ex.submit(run_one, i, b, d, r, map_name, sc2path,
                      log_dir, extracted_dir, timeout): i
            for (i, b, d, r) in configs
        }
        for fut in as_completed(futures):
            i = futures[fut]
            try:
                res = fut.result()
            except Exception as e:
                res = {
                    "id": i, "build": "?", "diff": "?", "race": "?",
                    "result": "ERROR", "n_engagements": 0,
                    "flagged_paths": [],
                    "wall_time": time.time() - t0,
                    "returncode": -1,
                    "stdout_tail": f"exception: {e}",
                }
            results.append(res)
            print(f"  [game {res['id']:3d}] {res['build']:<22} "
                  f"({res['diff']:<10}) {res['result']:<6} "
                  f"eng={res['n_engagements']:2d} "
                  f"flagged={len(res['flagged_paths'])} "
                  f"wall={res['wall_time']:5.1f}s")

    print(f"\nTotal wall time: {time.time() - t0:.1f}s")
    aggregate(results)


if __name__ == "__main__":
    main()
