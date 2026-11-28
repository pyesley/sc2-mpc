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
    MAX_PARALLEL  default = 22
    RUN_TIMEOUT   hard kill, sec per game, default = 420 (bot leaves by itself at W_WALL_LIMIT_S=300)
    MAPS          comma list of maps, cycled
    AI_BUILDS     comma list of built-in AI builds, cycled
                  (RandomBuild|Rush|Timing|Power|Macro|Air)
Game i gets difficulty/race i % n, map (i // n) % maps, build
(i // (n * maps)) % builds, so every combination appears equally often.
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
            timeout: int, ai_build: str = "") -> dict:
    env = os.environ.copy()
    if ai_build:
        env["AI_BUILD"] = ai_build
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
    layer12 = ""
    m12 = re.search(r"^\[LAYER12\] (.+)$", out, re.MULTILINE)
    if m12:
        layer12 = m12.group(1)
    # Layer 3 milestones — capture (milestone_s -> top_class) and final.
    # Format: "[LAYER3] t=120 top=standard_macro conf=0.47 belief=..."
    layer3_milestones: dict = {}
    for mm in re.finditer(
            r"^\[LAYER3\] t=(\d+) top=(\S+) conf=(\S+) belief=(\S+)\s*$",
            out, re.MULTILINE):
        layer3_milestones[int(mm.group(1))] = {
            "top": mm.group(2),
            "conf": mm.group(3),
            "belief": mm.group(4),
        }
    layer3_final = {}
    mf = re.search(
        r"^\[LAYER3_FINAL\] t=(\d+) top=(\S+) conf=(\S+) belief=(\S+)\s*$",
        out, re.MULTILINE)
    if mf:
        layer3_final = {
            "t": int(mf.group(1)),
            "top": mf.group(2),
            "conf": mf.group(3),
            "belief": mf.group(4),
        }
    has_traceback = bool(re.search(r"^Traceback", out, re.MULTILINE))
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
        "layer12": layer12,
        "layer3_milestones": layer3_milestones,
        "layer3_final": layer3_final,
        "has_traceback": has_traceback,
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
    # Layer 1+2 telemetry aggregation
    n_with_layer12 = sum(1 for r in results if r.get("layer12"))
    n_traceback = sum(1 for r in results if r.get("has_traceback"))
    race_counts = defaultdict(int)
    race_inferred_times = []
    nat_times = []
    third_times = []
    gas_times = []
    n_prod_list = []
    scout_outcomes = defaultdict(int)
    for r in results:
        l12 = r.get("layer12") or ""
        # Parse "race=Z race_t=42 nat_t=180 third_t=-1 gas_t=120 n_prod=4 scout_done=worker_scout:scouted@65 scout_pending=1"
        m = re.search(r"race=(\S+)", l12)
        if m:
            race_counts[m.group(1)] += 1
        for tag, lst in (("race_t", race_inferred_times),
                          ("nat_t", nat_times),
                          ("third_t", third_times),
                          ("gas_t", gas_times)):
            mm = re.search(rf"{tag}=([-\d.]+)", l12)
            if mm:
                v = float(mm.group(1))
                if v >= 0:
                    lst.append(v)
        mp = re.search(r"n_prod=(\d+)", l12)
        if mp:
            n_prod_list.append(int(mp.group(1)))
        ms = re.search(r"scout_done=(\S+)", l12)
        if ms and ms.group(1) != "—":
            for chunk in ms.group(1).split(","):
                # "worker_scout:scouted@65"
                bits = chunk.split(":")
                if len(bits) >= 2:
                    outcome = bits[1].split("@")[0]
                    scout_outcomes[f"{bits[0]}:{outcome}"] += 1

    print(f"\n=== Layer 1+2 telemetry ({n_with_layer12}/{n} games reported, "
          f"{n_traceback} tracebacks) ===")
    if race_counts:
        rc_str = " ".join(f"{r}={c}" for r, c in sorted(race_counts.items()))
        print(f"  race inferred: {rc_str}")
    if race_inferred_times:
        race_inferred_times.sort()
        med = race_inferred_times[len(race_inferred_times) // 2]
        print(f"  race_t (n={len(race_inferred_times)}): "
              f"median={med:.0f}s  min={race_inferred_times[0]:.0f}s  "
              f"max={race_inferred_times[-1]:.0f}s")
    if nat_times:
        nat_times.sort()
        med = nat_times[len(nat_times) // 2]
        print(f"  nat_taken (n={len(nat_times)}/{n}): "
              f"median={med:.0f}s  min={nat_times[0]:.0f}s  "
              f"max={nat_times[-1]:.0f}s")
    if gas_times:
        gas_times.sort()
        med = gas_times[len(gas_times) // 2]
        print(f"  gas_first (n={len(gas_times)}/{n}): median={med:.0f}s")
    if n_prod_list:
        n_prod_list.sort()
        print(f"  n_prod_seen median={n_prod_list[len(n_prod_list)//2]}  "
              f"max={max(n_prod_list)}")
    if scout_outcomes:
        print(f"  scout outcomes:")
        for k, c in sorted(scout_outcomes.items(), key=lambda kv: -kv[1]):
            print(f"    {k}: {c}")

    # Layer 3 classifier aggregation — class distribution per milestone
    milestones = sorted({ms for r in results
                          for ms in (r.get("layer3_milestones") or {}).keys()})
    if milestones:
        classes = ["early_rush", "tech_rush", "economic_greedy",
                   "harass", "standard_macro", "unknown", "—"]
        print(f"\n=== Layer 3 classifier per-milestone top-class distribution "
              f"(N={n} games) ===")
        header = f"  {'t(s)':>5}  " + "  ".join(f"{c:>15}" for c in classes) \
                  + f"  {'mean_conf':>9}"
        print(header)
        print("  " + "-" * (len(header) - 2))
        for ms in milestones:
            row = {c: 0 for c in classes}
            confs = []
            for r in results:
                d = (r.get("layer3_milestones") or {}).get(ms)
                if d is None:
                    continue
                row[d["top"]] = row.get(d["top"], 0) + 1
                try:
                    confs.append(float(d["conf"]))
                except ValueError:
                    pass
            mean_conf = (sum(confs) / len(confs)) if confs else 0.0
            cells = "  ".join(f"{row.get(c, 0):>15}" for c in classes)
            print(f"  {ms:>5}  {cells}  {mean_conf:>9.2f}")
        # Final classification across games
        finals = [r.get("layer3_final") or {} for r in results]
        final_top = defaultdict(int)
        final_confs = []
        for f in finals:
            top = f.get("top")
            if top:
                final_top[top] += 1
            try:
                if f.get("conf"):
                    final_confs.append(float(f["conf"]))
            except ValueError:
                pass
        if final_top:
            mean_c = (sum(final_confs) / len(final_confs)) if final_confs else 0.0
            print(f"\n  [LAYER3_FINAL] across {sum(final_top.values())} games "
                  f"(mean_conf={mean_c:.2f}):")
            for c, k in sorted(final_top.items(), key=lambda kv: -kv[1]):
                print(f"    {c:<18s} {k}")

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
    # MAPS=AcidPlantLE,CatalystLE alternates maps game by game so one
    # batch is a fixed map mix (results differ a lot by map).
    map_list = [m.strip() for m in os.environ.get("MAPS", "").split(",")
                if m.strip()] or [map_name]
    max_parallel = int(os.environ.get("MAX_PARALLEL", "22"))
    timeout = int(os.environ.get("RUN_TIMEOUT", "420"))
    sc2path = os.environ.get("SC2PATH", SC2PATH_DEFAULT)
    log_dir = os.environ.get("LOG_DIR", "mining/logs")
    extracted_dir = os.environ.get("EXTRACTED_DIR", "mining/extracted")

    diffs = [d.strip() for d in diffs if d.strip()]
    races = [r.strip() for r in races if r.strip()]
    combos = list(product(diffs, races))
    configs = [(i, *combos[i % len(combos)]) for i in range(n_games)]
    builds = [b.strip() for b in os.environ.get("AI_BUILDS", "").split(",")
              if b.strip()] or [""]
    nc, nm = len(combos), len(map_list)

    print(f"Launching {n_games} macro games, {max_parallel} parallel, "
          f"maps={map_list}, timeout={timeout}s")
    print(f"  diffs={diffs}")
    print(f"  races={races}")
    t0 = time.time()

    results: List[dict] = []
    with ProcessPoolExecutor(max_workers=max_parallel) as ex:
        futures = {
            ex.submit(run_one, i, d, r, map_list[(i // nc) % nm], sc2path,
                      log_dir, extracted_dir, timeout,
                      builds[(i // (nc * nm)) % len(builds)]): i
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
