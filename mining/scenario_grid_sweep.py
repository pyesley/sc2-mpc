"""Cost-weight grid sweep for the H-SMPC controller.

Runs the same scenario suite under multiple SMPC cost-weight settings,
scores each by true-WIN count + 0.5×DRAW (using survivor-ratio-based
verdicts, not the more lenient TIMEOUT=DRAW match).

Usage:
    SCENARIO_MAP=Flat96 MAX_PARALLEL=22 python3 -m mining.scenario_grid_sweep \\
        --ladder mining/scenarios_pro_sampled.json \\
        --variants default,low_hp_drag,high_kill_bonus,retreat_friendly,kite_aggressive

Each variant sets a different combination of W_SMPC_W_* env vars.
Scores are aggregated into mining/grid_sweep_results.md.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from typing import Any, Dict, List, Tuple


# Variant catalog — name → dict of env overrides
VARIANTS: Dict[str, Dict[str, str]] = {
    "default": {},
    "low_hp_drag": {"W_SMPC_W_HP_DRAG": "20"},
    "high_kill_bonus": {"W_SMPC_W_KILL_BONUS": "1000"},
    "retreat_friendly": {"W_SMPC_W_RETREAT_BIAS": "30"},
    "kite_aggressive": {"W_SMPC_W_KITE_BIAS": "10"},
    "kite_punished": {"W_SMPC_W_KITE_BIAS": "200"},
    "attack_aggressive": {"W_SMPC_W_ATTACK_BIAS": "-100"},
    # Combined variant tuned by intuition: lower HP-drag, bigger kill
    # bonus, retreat is a real option, kite is acceptable.
    "balanced_v1": {
        "W_SMPC_W_HP_DRAG": "30",
        "W_SMPC_W_KILL_BONUS": "800",
        "W_SMPC_W_RETREAT_BIAS": "50",
        "W_SMPC_W_KITE_BIAS": "20",
    },
}


def _verdict_from_survivors(us_alive: int, them_alive: int) -> str:
    """Score one scenario by survivor ratio. Stricter than the suite's
    DRAW-includes-TIMEOUT matcher."""
    if us_alive > them_alive * 1.5:
        return "WIN"
    if us_alive > them_alive * 0.7:
        return "DRAW"
    return "LOSS"


def _aggregate(results: List[Dict]) -> Dict[str, Any]:
    """Compute aggregate verdict counts + score for one variant's run."""
    n = len(results)
    counts = {"WIN": 0, "DRAW": 0, "LOSS": 0}
    by_mu: Dict[str, Dict[str, int]] = {}
    actions: Dict[str, int] = {}
    for r in results:
        v = _verdict_from_survivors(r.get("us_alive", 0),
                                       r.get("them_alive", 0))
        counts[v] += 1
        mu = r.get("category", "unknown").replace("P_pro_", "")
        by_mu.setdefault(mu, {"WIN": 0, "DRAW": 0, "LOSS": 0})
        by_mu[mu][v] += 1
        ac = r.get("action_chosen", "?")
        actions[ac] = actions.get(ac, 0) + 1
    score = counts["WIN"] + 0.5 * counts["DRAW"]
    return {
        "n": n,
        "score": score,
        "counts": counts,
        "by_mu": by_mu,
        "actions": actions,
    }


def _run_variant(variant_name: str, env_overrides: Dict[str, str],
                   ladder_path: str, max_parallel: int,
                   sc2path: str, timeout_per_scenario: int = 60
                   ) -> Tuple[List[Dict], float]:
    """Run the suite once under the variant's env overrides. Returns
    (results, wall_seconds)."""
    env = os.environ.copy()
    env["SC2PATH"] = sc2path
    env["W_USE_SMPC"] = "1"
    env["MAX_PARALLEL"] = str(max_parallel)
    # Apply variant overrides last so they win
    for k, v in env_overrides.items():
        env[k] = v
    run_name = f"sweep_{variant_name}"
    cmd = [
        sys.executable, "-m", "mining.scenario_suite",
        "--ladder", ladder_path,
        "--run", run_name,
        "--timeout", str(timeout_per_scenario),
    ]
    t0 = time.time()
    try:
        proc = subprocess.run(cmd, env=env, capture_output=True, text=True,
                                timeout=1200)
    except subprocess.TimeoutExpired:
        return [], time.time() - t0
    wall = time.time() - t0
    # Read the JSON result file
    json_path = f"mining/scenario_results_{run_name}.json"
    if not os.path.exists(json_path):
        print(f"[sweep] variant={variant_name}: no result file. stderr:")
        print(proc.stderr[-1000:] if proc.stderr else "")
        return [], wall
    try:
        with open(json_path) as fh:
            results = json.load(fh)
    except Exception as e:
        print(f"[sweep] failed to read {json_path}: {e}")
        return [], wall
    return results, wall


def render_markdown(rows: List[Dict[str, Any]]) -> str:
    """rows = [{name, env, n, score, counts, by_mu, actions, wall}]"""
    out = ["# Grid sweep results", ""]
    out.append("Each variant ran the full ladder under different "
               "W_SMPC_W_* env values. Score = #WIN + 0.5×#DRAW "
               "(survivor-ratio metric, stricter than TIMEOUT=DRAW).")
    out.append("")
    rows_sorted = sorted(rows, key=lambda r: -r["score"])
    out.append("| variant | score | WIN | DRAW | LOSS | wall (s) | env |")
    out.append("|---|---|---|---|---|---|---|")
    for r in rows_sorted:
        env_str = ", ".join(f"{k}={v}" for k, v in r["env"].items())
        c = r["counts"]
        out.append(f"| {r['name']} | {r['score']:.1f} | "
                   f"{c['WIN']} | {c['DRAW']} | {c['LOSS']} | "
                   f"{r['wall']:.0f} | {env_str or '(defaults)'} |")
    out.append("")
    out.append("## By matchup (best variant per row)")
    out.append("")
    best = rows_sorted[0]
    out.append(f"### {best['name']} — score={best['score']:.1f}")
    for mu, c in sorted(best.get("by_mu", {}).items()):
        out.append(f"- **{mu}**: WIN={c['WIN']} DRAW={c['DRAW']} LOSS={c['LOSS']}")
    out.append("")
    out.append("### Action distribution per variant")
    out.append("")
    out.append("| variant | ATTACK | KITE | HOLD | RETREAT | other |")
    out.append("|---|---|---|---|---|---|")
    for r in rows_sorted:
        a = r["actions"]
        attack = a.get("ATTACK", 0)
        kite = a.get("KITE", 0)
        hold = a.get("HOLD", 0)
        retreat = a.get("RETREAT", 0)
        other = sum(v for k, v in a.items()
                     if k not in ("ATTACK", "KITE", "HOLD", "RETREAT"))
        out.append(f"| {r['name']} | {attack} | {kite} | {hold} | {retreat} | {other} |")
    return "\n".join(out)


def _main():
    ap = argparse.ArgumentParser(description="Grid-sweep SMPC cost weights")
    ap.add_argument("--ladder", default="mining/scenarios_pro_sampled.json")
    ap.add_argument("--variants", default=",".join(VARIANTS.keys()),
                     help="comma-separated variant names")
    ap.add_argument("--out", default="mining/grid_sweep_results.md")
    ap.add_argument("--out-json", default="mining/grid_sweep_results.json")
    args = ap.parse_args()

    max_parallel = int(os.environ.get("MAX_PARALLEL", "8"))
    sc2path = os.environ.get("SC2PATH", "/home/pyesley/StarCraftII")

    variant_names = [v.strip() for v in args.variants.split(",") if v.strip()]
    rows: List[Dict[str, Any]] = []
    for vn in variant_names:
        if vn not in VARIANTS:
            print(f"[sweep] WARN: unknown variant {vn}; skipping")
            continue
        env = VARIANTS[vn]
        print(f"[sweep] === variant: {vn}  env={env} ===")
        results, wall = _run_variant(vn, env, args.ladder,
                                        max_parallel, sc2path)
        agg = _aggregate(results)
        agg.update({"name": vn, "env": env, "wall": wall,
                      "results": results})
        rows.append(agg)
        c = agg["counts"]
        print(f"[sweep] {vn}: score={agg['score']:.1f}  "
              f"WIN={c['WIN']} DRAW={c['DRAW']} LOSS={c['LOSS']}  "
              f"wall={wall:.0f}s  ({len(results)} scenarios)")

    # Strip per-scenario results from output JSON (too verbose)
    json_rows = [{k: v for k, v in r.items() if k != "results"}
                  for r in rows]
    with open(args.out_json, "w") as fh:
        json.dump(json_rows, fh, indent=2)
    with open(args.out, "w") as fh:
        fh.write(render_markdown(rows))
    print(f"# Wrote {args.out}")
    print(f"# Wrote {args.out_json}")


if __name__ == "__main__":
    _main()
