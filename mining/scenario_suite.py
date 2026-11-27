"""Run a ladder of scenarios through the bot's micro pipeline and
score against expected outcomes.

Loads JSON list of scenarios (e.g. scenario_ladder.json), runs each one
via `python -m mining.scenario_micro` as a subprocess, parses the
outcome from stdout, scores correctness, writes a markdown summary.

Usage:
    # Run the curated ladder with H-SMPC
    W_USE_SMPC=1 python3 -m mining.scenario_suite \\
        --ladder mining/scenario_ladder.json \\
        --run smpc_baseline

    # Compare to baseline (no SMPC, current micro)
    python3 -m mining.scenario_suite \\
        --ladder mining/scenario_ladder.json \\
        --run nosmpc_baseline

The runner writes:
    mining/event_logs/synth_<run>/<scenario_id>.jsonl     (per scenario)
    mining/battles/synth_<run>/<scenario_id>_battles.pdf  (per scenario)
    mining/scenario_results_<run>.json                     (aggregated raw)
    mining/scenario_results_<run>.md                       (human-readable)
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from collections import Counter
from typing import Any, Dict, List, Optional, Tuple


def _comp_to_arg(comp: Dict[str, int]) -> str:
    """{"MARINE": 15, "MARAUDER": 4} → "15:MARINE,4:MARAUDER"."""
    return ",".join(f"{n}:{name}" for name, n in comp.items())


def _run_scenario(scenario: Dict, run_name: str,
                    sc2path: str = "/home/pyesley/StarCraftII",
                    timeout: float = 60.0,
                    extra_env: Optional[Dict[str, str]] = None
                    ) -> Dict[str, Any]:
    """Run one scenario. Returns dict with outcome, stdout, action, etc."""
    sid = scenario["id"]
    us = _comp_to_arg(scenario["us_comp"])
    them = _comp_to_arg(scenario["them_comp"])
    env = os.environ.copy()
    env["SC2PATH"] = sc2path
    # Always enable SMPC debug output so we can parse the chosen action.
    if env.get("W_USE_SMPC", "0") == "1":
        env["W_SMPC_DEBUG"] = "1"
    if extra_env:
        env.update(extra_env)
    map_name = os.environ.get("SCENARIO_MAP", "Flat32")
    cmd = [
        sys.executable, "-m", "mining.scenario_micro",
        "--us", us, "--them", them,
        "--run", run_name, "--id", sid,
        "--map", map_name,
        "--time-limit", "30",
    ]
    t0 = time.time()
    try:
        proc = subprocess.run(
            cmd, env=env, capture_output=True, text=True,
            timeout=timeout,
        )
        out = proc.stdout + "\n" + proc.stderr
    except subprocess.TimeoutExpired as e:
        out = (e.stdout or "") + "\n[SUBPROCESS TIMEOUT]"
    wall = time.time() - t0

    # Parse outcome
    m = re.search(r"OUTCOME=(\w+)", out)
    outcome = m.group(1) if m else "UNKNOWN"
    m = re.search(r"duration=([\d.]+)s", out)
    duration = float(m.group(1)) if m else 0.0
    m = re.search(r"us_alive=(\d+) them_alive=(\d+)", out)
    us_alive = int(m.group(1)) if m else 0
    them_alive = int(m.group(2)) if m else 0

    # Parse the most recent SMPC action if present
    action_chosen = "UNKNOWN"
    # Look for the dispatcher's "SMPC_<ACTION>" phase, set whenever SMPC fires
    smpc_phases = re.findall(r"phase=SMPC_(\w+)", out)
    if smpc_phases:
        action_chosen = smpc_phases[-1]
    if action_chosen == "UNKNOWN":
        # Fall back to the explicit [SMPC] action= debug line
        actions = re.findall(r"\[SMPC\].*?action=(\w+)", out, re.DOTALL)
        if actions:
            action_chosen = actions[-1]
    # If still nothing, the bot ran via the legacy phase machine
    if action_chosen == "UNKNOWN":
        phases = re.findall(r"phase=(\w+)", out)
        if phases:
            action_chosen = f"phase_{phases[-1]}"

    return {
        "id": sid,
        "category": scenario.get("category", ""),
        "us_comp": scenario["us_comp"],
        "them_comp": scenario["them_comp"],
        "expected_action": scenario.get("expected_action", "?"),
        "expected_outcome": scenario.get("expected_outcome", "?"),
        "notes": scenario.get("notes", ""),
        "outcome": outcome,
        "us_alive": us_alive,
        "them_alive": them_alive,
        "duration_s": duration,
        "action_chosen": action_chosen,
        "wall_s": round(wall, 1),
    }


def _outcome_matches(expected: str, got: str, us_alive: int,
                       them_alive: int) -> bool:
    """Score whether the actual outcome is consistent with expected."""
    if expected == "WIN":
        return got == "WIN"
    if expected == "DRAW":
        # Either side surviving with low losses is OK; we want roughly even
        return got != "LOSS"
    if expected == "RETREAT_SAFE":
        return us_alive > 0 and them_alive > 0
    if expected == "LOSS_OR_RETREAT":
        return got == "LOSS" or (us_alive > 0 and got == "TIMEOUT")
    return got == expected


def _action_matches(expected: str, got: str) -> bool:
    """Did SMPC pick the expected action (or close to it)?"""
    if expected == got:
        return True
    # Acceptable approximations
    if expected == "ATTACK" and got in ("HOLD",):
        return True   # both are "engage" in spirit
    if expected == "RETREAT" and got == "KITE":
        return True   # both are "don't fight directly"
    if got.startswith("phase_"):
        return False   # phase machine output, not SMPC
    return False


def _verdict_from_survivors(us_alive: int, them_alive: int) -> str:
    """Stricter verdict than the suite's TIMEOUT-counts-as-DRAW matcher."""
    r = us_alive / max(them_alive, 1)
    if r > 1.5: return "WIN"
    if r > 0.7: return "DRAW"
    return "LOSS"


def _write_narrative_summary(results: List[Dict], run_name: str) -> None:
    """Write a top-level _summary.md that lists every scenario, its
    verdict, the LOSS narratives' file paths, and any deviation flags
    that fired. Designed for Claude (or human reviewer) to skim and
    pick which battles to read in detail.
    """
    out_dir = os.path.join("mining", "narratives", run_name)
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "_summary.md")

    # Bucket by survivor-ratio verdict
    from collections import Counter
    buckets: Dict[str, List[Dict]] = {"WIN": [], "DRAW": [], "LOSS": []}
    for r in results:
        v = _verdict_from_survivors(r.get("us_alive", 0),
                                       r.get("them_alive", 0))
        buckets[v].append(r)

    n = len(results)
    score = len(buckets["WIN"]) + 0.5 * len(buckets["DRAW"])

    lines: List[str] = []
    lines.append(f"# Scenario suite — `{run_name}` narrative summary")
    lines.append("")
    lines.append(f"**Score:** {score:.1f}/{n}  "
                  f"(WIN={len(buckets['WIN'])}  "
                  f"DRAW={len(buckets['DRAW'])}  "
                  f"LOSS={len(buckets['LOSS'])})")
    lines.append("")
    lines.append("Per-scenario narratives are written to "
                  f"`mining/narratives/{run_name}/<scenario_id>.md`. "
                  "Skim the LOSS section below to pick battles for "
                  "deep review.")
    lines.append("")

    for v in ("LOSS", "DRAW", "WIN"):
        if not buckets[v]:
            continue
        lines.append(f"## {v} ({len(buckets[v])})")
        lines.append("")
        lines.append("| scenario | us / them | ratio | action | file |")
        lines.append("|---|---|---|---|---|")
        # Sort losses by worst-ratio-first
        rs = sorted(buckets[v],
                      key=(lambda r: r["us_alive"] / max(r["them_alive"], 1))
                      if v == "LOSS" else
                      (lambda r: -r["us_alive"] / max(r["them_alive"], 1)))
        for r in rs:
            ratio = r["us_alive"] / max(r["them_alive"], 1)
            sid = r["id"]
            lines.append(f"| `{sid}` | {r['us_alive']}v{r['them_alive']} "
                          f"| {ratio:.2f} | {r['action_chosen']} "
                          f"| [{sid}.md]({sid}.md) |")
        lines.append("")

    try:
        with open(out_path, "w") as fh:
            fh.write("\n".join(lines))
        print(f"# Wrote {out_path}")
    except Exception as e:
        print(f"[narrative-summary] write failed: {e}")


def _write_narrative_for(scenario: Dict, run_name: str) -> Optional[str]:
    """After a scenario finishes, compile its 4-stream narrative and
    write to mining/narratives/<run_name>/<scenario_id>.md. Returns
    the path written, or None on failure.

    Lets future Claude instances read the strategic-level account of
    a battle without regenerating from raw JSONL.
    """
    sid = scenario["id"]
    # Find the JSONL — synth_<run>/<sid>.jsonl is the convention from
    # scenario_micro
    jsonl = os.path.join("mining", "event_logs",
                          f"synth_{run_name}", f"{sid}.jsonl")
    if not os.path.exists(jsonl):
        return None
    try:
        from .battle_narrative import (compile_game_narrative,
                                          render_markdown)
        narratives = compile_game_narrative(jsonl)
        if not narratives:
            return None
        out_dir = os.path.join("mining", "narratives", run_name)
        os.makedirs(out_dir, exist_ok=True)
        out_path = os.path.join(out_dir, f"{sid}.md")
        with open(out_path, "w") as fh:
            fh.write(render_markdown(narratives))
        return out_path
    except Exception as e:
        print(f"[narrative] failed for {sid}: {e}")
        return None


def _print_result(r: Dict, idx: int, n_total: int, t0: float) -> None:
    """Pretty-print one scenario's outcome to stdout."""
    outcome_ok = _outcome_matches(r["expected_outcome"], r["outcome"],
                                      r["us_alive"], r["them_alive"])
    action_ok = _action_matches(r["expected_action"], r["action_chosen"])
    oc_s = "✓" if outcome_ok else "✗"
    ac_s = "✓" if action_ok else "✗"
    elapsed = time.time() - t0
    print(f"[{idx+1:3d}/{n_total}] {r['id']:40s}  "
          f"→ {r['outcome']:9s} ({r['us_alive']}v{r['them_alive']}, "
          f"{r['duration_s']:.1f}s)  "
          f"action={r['action_chosen']:10s}  "
          f"oc:{oc_s} ac:{ac_s}  wall={r['wall_s']}s  "
          f"(t={elapsed:.0f}s)")


def render_markdown(results: List[Dict], run_name: str) -> str:
    out = []
    out.append(f"# Scenario Suite Results — `{run_name}`")
    out.append("")
    n = len(results)
    n_outcome_correct = sum(
        1 for r in results
        if _outcome_matches(r["expected_outcome"], r["outcome"],
                              r["us_alive"], r["them_alive"]))
    n_action_correct = sum(
        1 for r in results
        if _action_matches(r["expected_action"], r["action_chosen"]))
    out.append(f"- **Total scenarios:** {n}")
    out.append(f"- **Outcome match:** {n_outcome_correct}/{n} "
               f"({100*n_outcome_correct/n if n else 0:.0f}%)")
    out.append(f"- **Action match:** {n_action_correct}/{n} "
               f"({100*n_action_correct/n if n else 0:.0f}%)")
    out.append("")

    # By category
    by_cat: Dict[str, List[Dict]] = {}
    for r in results:
        by_cat.setdefault(r["category"], []).append(r)
    out.append("## By category")
    out.append("")
    out.append("| category | n | outcome ✓ | action ✓ |")
    out.append("|---|---|---|---|")
    for cat in sorted(by_cat):
        rs = by_cat[cat]
        n_oc = sum(1 for r in rs
                    if _outcome_matches(r["expected_outcome"], r["outcome"],
                                          r["us_alive"], r["them_alive"]))
        n_ac = sum(1 for r in rs
                    if _action_matches(r["expected_action"],
                                          r["action_chosen"]))
        out.append(f"| {cat} | {len(rs)} | {n_oc}/{len(rs)} | {n_ac}/{len(rs)} |")
    out.append("")

    # Per-scenario detail
    out.append("## Per-scenario")
    out.append("")
    out.append("| id | us | them | expected_act | got_act | "
               "expected_outcome | got_outcome | survivors | dur |")
    out.append("|---|---|---|---|---|---|---|---|---|")
    for r in results:
        us_s = ",".join(f"{n}{k[:3]}" for k, n in r["us_comp"].items())[:30]
        them_s = ",".join(f"{n}{k[:3]}" for k, n in r["them_comp"].items())[:30]
        oc_ok = "✓" if _outcome_matches(r["expected_outcome"], r["outcome"],
                                              r["us_alive"], r["them_alive"]) else "✗"
        ac_ok = "✓" if _action_matches(r["expected_action"],
                                                r["action_chosen"]) else "✗"
        out.append(
            f"| {r['id']} | {us_s} | {them_s} | "
            f"{r['expected_action']} | {r['action_chosen']} {ac_ok} | "
            f"{r['expected_outcome']} | {r['outcome']} {oc_ok} | "
            f"{r['us_alive']}v{r['them_alive']} | {r['duration_s']:.1f}s |")
    return "\n".join(out)


def _main():
    ap = argparse.ArgumentParser(description="Run scenario ladder + score")
    ap.add_argument("--ladder", default="mining/scenario_ladder.json")
    ap.add_argument("--run", required=True,
                     help="run-name suffix for artifact dirs")
    ap.add_argument("--max", type=int, default=None,
                     help="limit to first N scenarios (for quick tests)")
    ap.add_argument("--filter-category", default=None,
                     help='only run scenarios with this category prefix')
    ap.add_argument("--out-md", default=None,
                     help='output markdown path (default: '
                          'mining/scenario_results_<run>.md)')
    ap.add_argument("--out-json", default=None)
    ap.add_argument("--timeout", type=float, default=90.0)
    args = ap.parse_args()

    with open(args.ladder) as fh:
        scenarios = json.load(fh)
    if args.max:
        scenarios = scenarios[:args.max]
    if args.filter_category:
        scenarios = [s for s in scenarios
                      if s.get("category", "").startswith(args.filter_category)]

    print(f"# Running {len(scenarios)} scenarios under run={args.run}")
    print(f"# W_USE_SMPC={'1 (SMPC ON)' if os.environ.get('W_USE_SMPC')=='1' else '0 (legacy dispatcher)'}")
    max_parallel = int(os.environ.get("MAX_PARALLEL", "8"))
    print(f"# MAX_PARALLEL={max_parallel}")
    results = []
    t0 = time.time()
    if max_parallel <= 1:
        # Sequential path (original behavior, keep for debugging)
        for i, s in enumerate(scenarios):
            print(f"[{i+1}/{len(scenarios)}] {s['id']:40s} "
                  f"us={_comp_to_arg(s['us_comp'])[:24]} vs {_comp_to_arg(s['them_comp'])[:24]}")
            r = _run_scenario(s, args.run, timeout=args.timeout)
            _print_result(r, i, len(scenarios), t0)
            _write_narrative_for(s, args.run)
            results.append(r)
    else:
        # Parallel path — ProcessPoolExecutor with MAX_PARALLEL workers.
        # Each worker spawns its own SC2_x64 process via scenario_micro.
        # 30 scenarios at MAX_PARALLEL=8 ≈ 30s wall instead of 200s.
        from concurrent.futures import ProcessPoolExecutor, as_completed
        with ProcessPoolExecutor(max_workers=max_parallel) as ex:
            futures = {
                ex.submit(_run_scenario, s, args.run,
                            timeout=args.timeout): (i, s)
                for i, s in enumerate(scenarios)
            }
            done = 0
            for fut in as_completed(futures):
                i, s = futures[fut]
                done += 1
                try:
                    r = fut.result()
                except Exception as e:
                    print(f"[scenario_suite] EXCEPTION on {s['id']}: "
                          f"{type(e).__name__}: {e}")
                    r = {
                        "id": s["id"], "category": s.get("category", ""),
                        "us_comp": s["us_comp"], "them_comp": s["them_comp"],
                        "expected_action": s.get("expected_action", "?"),
                        "expected_outcome": s.get("expected_outcome", "?"),
                        "notes": s.get("notes", ""),
                        "outcome": "ERROR", "us_alive": 0, "them_alive": 0,
                        "duration_s": 0.0, "action_chosen": "ERROR",
                        "wall_s": 0.0,
                    }
                results.append(r)
                _print_result(r, done - 1, len(scenarios), t0)
                _write_narrative_for(s, args.run)
    print(f"# Total wall: {time.time()-t0:.1f}s")

    out_json = args.out_json or f"mining/scenario_results_{args.run}.json"
    with open(out_json, "w") as fh:
        json.dump(results, fh, indent=2)
    print(f"# Wrote {out_json}")

    out_md = args.out_md or f"mining/scenario_results_{args.run}.md"
    with open(out_md, "w") as fh:
        fh.write(render_markdown(results, args.run))
    print(f"# Wrote {out_md}")

    # Write a narrative-suite summary that points Claude at the LOSS
    # narratives, with their action choices and key flags inline.
    _write_narrative_summary(results, args.run)
    print()

    # Quick summary
    n = len(results)
    n_oc = sum(1 for r in results
                if _outcome_matches(r["expected_outcome"], r["outcome"],
                                       r["us_alive"], r["them_alive"]))
    n_ac = sum(1 for r in results
                if _action_matches(r["expected_action"],
                                       r["action_chosen"]))
    print(f"=== SUMMARY {args.run} ===")
    print(f"  outcome match: {n_oc}/{n} ({100*n_oc/n if n else 0:.0f}%)")
    print(f"  action  match: {n_ac}/{n} ({100*n_ac/n if n else 0:.0f}%)")


if __name__ == "__main__":
    _main()
