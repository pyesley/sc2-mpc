"""compare_runs — side-by-side metric table across two batches.

Lets Claude read two run directories (e.g. baseline vs experiment) and
pinpoint regressed metrics in seconds.

Usage:
    python3 -m mining.compare_runs <run_a> <run_b>
    python3 -m mining.compare_runs mining/event_logs/macro_hard22b mining/event_logs/micro_hard22_evalonly
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import statistics
import sys
from collections import Counter, defaultdict
from typing import Any, Dict, List, Tuple


def _read_jsonl(path: str) -> List[Dict[str, Any]]:
    rows = []
    try:
        with open(path) as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    rows.append(json.loads(line))
                except Exception:
                    pass
    except Exception:
        pass
    return rows


def _collect_run(run_dir: str) -> Dict[str, Any]:
    """Aggregate per-game and per-battle metrics across all jsonl files in run_dir."""
    files = sorted(glob.glob(os.path.join(run_dir, "g*.jsonl")))
    out = {
        "run_dir": run_dir,
        "n_games": 0,
        "outcomes": Counter(),
        "battles": [],
        "battle_calibration": Counter(),       # (pred,actual) → count
        "battle_value_lost_us": [],
        "battle_value_lost_them": [],
        "unit_motion_pcts": [],
        "unit_attack_pcts": [],
        "unit_idle_pcts": [],
        "unit_zero_dmg": 0,
        "unit_total": 0,
        "primitive_share": Counter(),
        "game_durations_s": [],
        "ATTACKs_per_game": [],
        "battles_per_game": [],
    }
    for fp in files:
        out["n_games"] += 1
        rows = _read_jsonl(fp)
        outcome = next((r["outcome"] for r in rows if r.get("kind")=="outcome"), "?")
        dur = next((r["t"] for r in rows if r.get("kind")=="outcome"), 0)
        out["outcomes"][outcome] += 1
        out["game_durations_s"].append(dur)
        starts = [r for r in rows if r.get("kind") == "battle_start"]
        ends = {r["battle_id"]: r for r in rows if r.get("kind") == "battle_end"}
        out["battles_per_game"].append(len(starts))
        for s in starts:
            e = ends.get(s["battle_id"], {})
            out["battle_calibration"][(s["pred_verdict"], e.get("verdict","?"))] += 1
            out["battle_value_lost_us"].append(e.get("us_lost", 0))
            out["battle_value_lost_them"].append(e.get("them_lost", 0))
            for u in (e.get("units") or {}).values():
                out["unit_total"] += 1
                out["unit_motion_pcts"].append(u.get("motion_pct", 0))
                out["unit_attack_pcts"].append(u.get("attack_pct", 0))
                out["unit_idle_pcts"].append(u.get("idle_pct", 0))
                if u.get("dmg_dealt", 0) == 0:
                    out["unit_zero_dmg"] += 1
                for src, n in (u.get("src") or {}).items():
                    out["primitive_share"][src] += n
    return out


def _avg(xs):
    return round(sum(xs) / len(xs), 1) if xs else 0


def _wr(outcomes: Counter) -> float:
    n = sum(outcomes.values())
    if n == 0:
        return 0.0
    return outcomes.get("WIN", 0) / n


def _calib_buckets(d: Counter) -> Dict[str, Dict[str, int]]:
    """Re-bucket {(pred,actual):n} into {pred: {actual: n}}."""
    out: Dict[str, Counter] = defaultdict(Counter)
    for (pred, actual), n in d.items():
        out[pred][actual] += n
    return {k: dict(v) for k, v in out.items()}


def _format_row(label: str, va, vb, units: str = "") -> str:
    return f"| {label} | {va}{units} | {vb}{units} |"


def render(run_a: str, run_b: str) -> str:
    a = _collect_run(run_a)
    b = _collect_run(run_b)
    if a["n_games"] == 0 or b["n_games"] == 0:
        return f"# compare_runs\n\nA: {a['n_games']} games  B: {b['n_games']} games — need both >0"
    out: List[str] = []
    out.append(f"# Compare runs")
    out.append("")
    out.append(f"- **A:** `{run_a}` ({a['n_games']} games)")
    out.append(f"- **B:** `{run_b}` ({b['n_games']} games)")
    out.append("")
    out.append("## Game-level")
    out.append("")
    out.append("| Metric | A | B |")
    out.append("|---|---|---|")
    out.append(_format_row("WIN rate",
                            f"{_wr(a['outcomes'])*100:.1f}%",
                            f"{_wr(b['outcomes'])*100:.1f}%"))
    out.append(_format_row("Outcomes",
                            dict(a["outcomes"]), dict(b["outcomes"])))
    out.append(_format_row("Avg game duration",
                            _avg(a["game_durations_s"]),
                            _avg(b["game_durations_s"]), "s"))
    out.append(_format_row("Avg battles per game",
                            _avg(a["battles_per_game"]),
                            _avg(b["battles_per_game"])))
    out.append("")

    out.append("## Battle calibration")
    out.append("")
    a_cal = _calib_buckets(a["battle_calibration"])
    b_cal = _calib_buckets(b["battle_calibration"])
    preds = sorted(set(a_cal) | set(b_cal))
    out.append("| pred | A actuals | B actuals |")
    out.append("|---|---|---|")
    for p in preds:
        out.append(f"| {p} | {a_cal.get(p, {})} | {b_cal.get(p, {})} |")
    out.append("")

    out.append("## Per-unit utilization (averages over all battles)")
    out.append("")
    out.append("| Metric | A | B | Δ (B−A) |")
    out.append("|---|---|---|---|")
    def diff(a_, b_):
        try:
            return f"{(b_ - a_):+.1f}"
        except Exception:
            return ""
    a_motion = _avg(a["unit_motion_pcts"]); b_motion = _avg(b["unit_motion_pcts"])
    a_attack = _avg(a["unit_attack_pcts"]); b_attack = _avg(b["unit_attack_pcts"])
    a_idle = _avg(a["unit_idle_pcts"]);     b_idle = _avg(b["unit_idle_pcts"])
    out.append(f"| motion% | {a_motion}% | {b_motion}% | {diff(a_motion, b_motion)} |")
    out.append(f"| attack% | {a_attack}% | {b_attack}% | {diff(a_attack, b_attack)} |")
    out.append(f"| idle%   | {a_idle}% | {b_idle}% | {diff(a_idle, b_idle)} |")
    a_zero = (100 * a["unit_zero_dmg"] / a["unit_total"]) if a["unit_total"] else 0
    b_zero = (100 * b["unit_zero_dmg"] / b["unit_total"]) if b["unit_total"] else 0
    out.append(f"| % units with 0 dmg dealt | {a_zero:.1f}% | {b_zero:.1f}% | {diff(a_zero, b_zero)} |")
    out.append("")

    out.append("## Primitive command share")
    out.append("")
    keys = sorted(set(a["primitive_share"]) | set(b["primitive_share"]))
    out.append("| primitive | A | B |")
    out.append("|---|---|---|")
    for k in keys:
        out.append(f"| {k} | {a['primitive_share'].get(k, 0)} | {b['primitive_share'].get(k, 0)} |")
    out.append("")

    out.append("## Battle outcome value (medians)")
    out.append("")
    def med(xs): return round(statistics.median(xs), 1) if xs else 0
    out.append(_format_row("median us_lost per battle",
                            med(a["battle_value_lost_us"]),
                            med(b["battle_value_lost_us"])))
    out.append(_format_row("median them_lost per battle",
                            med(a["battle_value_lost_them"]),
                            med(b["battle_value_lost_them"])))
    return "\n".join(out)


def _main():
    ap = argparse.ArgumentParser(description="Side-by-side run comparison")
    ap.add_argument("run_a", help="path to run A's event_logs dir or jsonl file")
    ap.add_argument("run_b", help="path to run B's event_logs dir or jsonl file")
    args = ap.parse_args()
    print(render(args.run_a, args.run_b))


if __name__ == "__main__":
    _main()
