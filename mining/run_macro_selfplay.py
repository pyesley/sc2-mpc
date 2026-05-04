"""
Parallel harness for MacroBot. Mirrors run_selfplay.py but for the
macro bot — no BUILDS env var, since the macro bot picks its own
phases dynamically.

Usage:
    python -m mining.run_macro_selfplay [n_games]

Env vars:
    DIFFS         comma list, default = VeryEasy,Easy,Medium,Hard
    RACES         comma list, default = Random
    MAP_NAME      default = Simple64
    MAX_PARALLEL  default = 8
    RUN_TIMEOUT   sec per game, default = 1200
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
from typing import List


SC2PATH_DEFAULT = "/home/pyesley/StarCraftII"


def run_one(game_id: int, diff: str, race: str, map_name: str,
            sc2path: str, log_dir: str, extracted_dir: str,
            timeout: int) -> dict:
    env = os.environ.copy()
    env["SC2PATH"] = sc2path
    env["OPPONENT_DIFF"] = diff
    env["OPPONENT_RACE"] = race
    env["MAP_NAME"] = map_name
    env["LOG_DIR"] = log_dir
    env["EXTRACTED_DIR"] = extracted_dir
    env["GAME_ID"] = f"g{game_id:03d}"
    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS",
              "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS",
              "VECLIB_MAXIMUM_THREADS"):
        env[k] = "1"

    t0 = time.time()
    try:
        proc = subprocess.run(
            [sys.executable, "-m", "mining.run_macro_game"],
            env=env,
            cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        out = proc.stdout + "\n" + proc.stderr
    except subprocess.TimeoutExpired as e:
        out = (e.stdout or "") + "\n" + (e.stderr or "") + "\n[TIMEOUT]"
    wall = time.time() - t0

    result = "ERROR"
    m = re.search(r"GAME RESULT:\s+(\w+)", out)
    if m:
        result = m.group(1)
    n_engagements = len(re.findall(r"^ENGAGEMENT:", out, re.MULTILINE))
    flagged = re.findall(r"^FLAGGED_SCENARIO:\s+(\S+)\s*$", out, re.MULTILINE)
    flagged = [p for p in flagged if not p.startswith("ERROR")]
    phase_transitions = re.findall(r"\[MACRO\] phase → (\w+)", out)
    return {
        "id": game_id,
        "diff": diff,
        "race": race,
        "result": result,
        "n_engagements": n_engagements,
        "flagged_paths": flagged,
        "phase_transitions": phase_transitions,
        "wall_time": wall,
        "stdout_tail": "\n".join(out.splitlines()[-25:]),
    }


def aggregate(results: List[dict]) -> None:
    n = len(results)
    print()
    print("=" * 78)
    print(f"MACRO SELF-PLAY SUMMARY ({n} games)")
    print("=" * 78)

    by_diff = defaultdict(lambda: defaultdict(int))
    for r in results:
        by_diff[r["diff"]][r["result"]] += 1
        by_diff[r["diff"]]["TOTAL"] += 1

    print(f"\n{'diff':<10} {'WIN':>4} {'LOSS':>5} {'TIE':>4} {'ERR':>4}  win%")
    print("-" * 38)
    for diff, counts in sorted(by_diff.items()):
        total = counts["TOTAL"]
        wp = (100.0 * counts.get("WIN", 0) / total) if total else 0.0
        print(f"{diff:<10} {counts.get('WIN', 0):>4} "
              f"{counts.get('LOSS', 0):>5} "
              f"{counts.get('TIE', 0):>4} "
              f"{counts.get('ERROR', 0):>4}  {wp:5.1f}%")

    total_eng = sum(r["n_engagements"] for r in results)
    print(f"\nTotal engagements: {total_eng}")

    all_flagged = sum((r["flagged_paths"] for r in results), [])
    print(f"Flagged scenarios: {len(all_flagged)}")

    # Phase coverage
    phase_counter = defaultdict(int)
    for r in results:
        for p in r["phase_transitions"]:
            phase_counter[p] += 1
    print("\nPhase transitions across all games (occurrences):")
    for p, c in sorted(phase_counter.items(), key=lambda kv: -kv[1]):
        print(f"  {p:<18s} {c}")

    print("\nPer-game:")
    for r in sorted(results, key=lambda x: x["id"]):
        ph = "→".join(r["phase_transitions"][:4]) or "—"
        print(f"  game {r['id']:3d} | {r['diff']:<10} vs {r['race']:<8} | "
              f"{r['result']:<6} | eng={r['n_engagements']:2d} "
              f"flagged={len(r['flagged_paths'])} "
              f"wall={r['wall_time']:5.1f}s | phases: {ph}")


def main():
    n_games = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    diffs = os.environ.get("DIFFS", "VeryEasy,Easy,Medium,Hard").split(",")
    races = os.environ.get("RACES", "Random").split(",")
    map_name = os.environ.get("MAP_NAME", "Simple64")
    max_parallel = int(os.environ.get("MAX_PARALLEL", "8"))
    timeout = int(os.environ.get("RUN_TIMEOUT", "1200"))
    sc2path = os.environ.get("SC2PATH", SC2PATH_DEFAULT)
    log_dir = os.environ.get("LOG_DIR", "mining/logs")
    extracted_dir = os.environ.get("EXTRACTED_DIR", "mining/extracted")

    diffs = [d.strip() for d in diffs if d.strip()]
    races = [r.strip() for r in races if r.strip()]
    combos = list(product(diffs, races))
    configs = [(i, *combos[i % len(combos)]) for i in range(n_games)]

    print(f"Launching {n_games} macro games, {max_parallel} parallel, "
          f"map={map_name}, timeout={timeout}s")
    print(f"  diffs={diffs}")
    print(f"  races={races}")
    t0 = time.time()

    results: List[dict] = []
    with ProcessPoolExecutor(max_workers=max_parallel) as ex:
        futures = {
            ex.submit(run_one, i, d, r, map_name, sc2path,
                      log_dir, extracted_dir, timeout): i
            for (i, d, r) in configs
        }
        for fut in as_completed(futures):
            i = futures[fut]
            try:
                res = fut.result()
            except Exception as e:
                res = {
                    "id": i, "diff": "?", "race": "?",
                    "result": "ERROR", "n_engagements": 0,
                    "flagged_paths": [], "phase_transitions": [],
                    "wall_time": time.time() - t0,
                    "stdout_tail": f"exception: {e}",
                }
            results.append(res)
            print(f"  [g{res['id']:3d}] {res['diff']:<10} {res['result']:<6} "
                  f"eng={res['n_engagements']:2d} "
                  f"flagged={len(res['flagged_paths'])} "
                  f"wall={res['wall_time']:5.1f}s")

    print(f"\nTotal wall: {time.time() - t0:.1f}s")
    aggregate(results)


if __name__ == "__main__":
    main()
