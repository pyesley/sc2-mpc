"""postmortem — auto-summary of all calibration mismatches in one
or more games, with common-factor analysis.

The intent: Claude reads the postmortem markdown after a batch and
identifies the dominant failure mode in seconds, rather than reading
22 game logs by hand.

Usage:
    python3 -m mining.postmortem <jsonl_or_run_dir>
    python3 -m mining.postmortem mining/event_logs/micro_hard22_evalonly
    python3 -m mining.postmortem mining/event_logs/g000.jsonl

Filters:
  --filter LOSS_predicted_WIN   battles we were predicted to win but lost
  --filter WIN_predicted_LOSS   battles we were predicted to lose but won
  --filter all                  all battles (default = mismatches only)
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from collections import Counter, defaultdict
from typing import Any, Dict, List, Optional, Tuple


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


def _resolve_jsonls(target: str) -> List[Tuple[str, str]]:
    """Return list of (game_id, jsonl_path)."""
    if os.path.isfile(target):
        gid = os.path.splitext(os.path.basename(target))[0]
        return [(gid, target)]
    if os.path.isdir(target):
        out = []
        for fp in sorted(glob.glob(os.path.join(target, "g*.jsonl"))):
            gid = os.path.splitext(os.path.basename(fp))[0]
            out.append((gid, fp))
        return out
    raise FileNotFoundError(target)


def _is_mismatch(pred: str, actual: str, kind: str) -> bool:
    """kind ∈ {'all', 'LOSS_predicted_WIN', 'WIN_predicted_LOSS'}"""
    pred_win = pred in ("ENGAGE_GOOD", "MARGINAL")
    actual_win = actual in ("WIN", "PYRRHIC_WIN")
    if kind == "all":
        return True
    if kind == "LOSS_predicted_WIN":
        return pred_win and not actual_win
    if kind == "WIN_predicted_LOSS":
        return (not pred_win) and actual_win
    return False


def _battle_summary(start: Dict, end: Dict) -> Dict:
    return {
        "id": start["battle_id"],
        "t": start["t"],
        "us_comp": start.get("us") or {},
        "them_comp": start.get("them") or {},
        "us_hp": start.get("us_hp", 0),
        "them_hp": start.get("them_hp", 0),
        "pred_verdict": start["pred_verdict"],
        "pred_win_p": start["pred_win_p"],
        "us_armor": start.get("us_armor", "?"),
        "them_armor": start.get("them_armor", "?"),
        "verdict": end.get("verdict", "?") if end else "?",
        "us_lost": end.get("us_lost", 0) if end else 0,
        "them_lost": end.get("them_lost", 0) if end else 0,
        "calib_err": end.get("calib_err", 0) if end else 0,
        "units": end.get("units", {}) if end else {},
        "dur": end.get("dur", 0) if end else 0,
    }


def _aggregate(target: str, kind: str = "LOSS_predicted_WIN") -> Dict[str, Any]:
    """Aggregate mismatched battles across all games under `target`."""
    games = _resolve_jsonls(target)
    if not games:
        return {"games": 0, "battles": []}
    matches: List[Tuple[str, Dict]] = []
    total_battles = 0
    n_games = 0
    game_outcomes = Counter()
    for gid, fp in games:
        rows = _read_jsonl(fp)
        starts = {r["battle_id"]: r for r in rows if r.get("kind")=="battle_start"}
        ends = {r["battle_id"]: r for r in rows if r.get("kind")=="battle_end"}
        outcome = next((r["outcome"] for r in rows if r.get("kind")=="outcome"), "?")
        n_games += 1
        game_outcomes[outcome] += 1
        for bid in sorted(starts):
            total_battles += 1
            s = starts[bid]; e = ends.get(bid, {})
            if _is_mismatch(s["pred_verdict"], e.get("verdict", "?"), kind):
                matches.append((gid, _battle_summary(s, e)))
    return {
        "games": n_games,
        "battles": matches,
        "total_battles": total_battles,
        "game_outcomes": dict(game_outcomes),
        "filter": kind,
    }


def _common_factor_analysis(matches: List[Tuple[str, Dict]]) -> Dict[str, Any]:
    """Find common patterns across the mismatched battles."""
    if not matches:
        return {}
    # Aggregate per-unit stats — what are units doing in losing fights?
    motion_pcts: List[float] = []
    attack_pcts: List[float] = []
    idle_pcts: List[float] = []
    src_global: Counter = Counter()
    dmg_zero_units = 0
    total_units = 0
    them_dom_armors: Counter = Counter()
    us_dom_armors: Counter = Counter()
    sample_us_comps: Counter = Counter()
    sample_them_comps: Counter = Counter()
    for _gid, b in matches:
        them_dom_armors[b["them_armor"]] += 1
        us_dom_armors[b["us_armor"]] += 1
        # Unit-comp signatures (just unit-type sets)
        sample_us_comps[",".join(sorted(b["us_comp"].keys()))[:40]] += 1
        sample_them_comps[",".join(sorted(b["them_comp"].keys()))[:40]] += 1
        for u in (b.get("units") or {}).values():
            total_units += 1
            motion_pcts.append(u.get("motion_pct", 0))
            attack_pcts.append(u.get("attack_pct", 0))
            idle_pcts.append(u.get("idle_pct", 0))
            for src, n in (u.get("src") or {}).items():
                src_global[src] += n
            if u.get("dmg_dealt", 0) == 0:
                dmg_zero_units += 1
    avg = lambda xs: round(sum(xs) / len(xs), 1) if xs else 0
    return {
        "n_battles": len(matches),
        "avg_motion_pct": avg(motion_pcts),
        "avg_attack_pct": avg(attack_pcts),
        "avg_idle_pct": avg(idle_pcts),
        "fraction_units_zero_dmg": (round(100 * dmg_zero_units / total_units, 1)
                                     if total_units else 0),
        "primitive_command_share": dict(src_global.most_common()),
        "us_dom_armors": dict(us_dom_armors),
        "them_dom_armors": dict(them_dom_armors),
        "us_comp_sigs": dict(sample_us_comps.most_common(5)),
        "them_comp_sigs": dict(sample_them_comps.most_common(5)),
    }


def render_markdown(target: str, kind: str = "LOSS_predicted_WIN",
                     show_per_battle: int = 8) -> str:
    """Compose the postmortem markdown report."""
    agg = _aggregate(target, kind)
    out: List[str] = []
    out.append(f"# Postmortem — {target}")
    out.append("")
    out.append(f"**Filter:** `{kind}`  ·  **Games:** {agg['games']}  "
               f"·  **Battles total:** {agg.get('total_battles', 0)}  "
               f"·  **Matched battles:** {len(agg['battles'])}")
    out.append("")
    out.append(f"**Game outcomes:** {agg.get('game_outcomes', {})}")
    out.append("")

    # Common-factor analysis
    cfa = _common_factor_analysis(agg["battles"])
    if cfa:
        out.append("## Common factors")
        out.append("")
        out.append(f"- **Avg per-unit motion%:** {cfa['avg_motion_pct']:.1f} "
                   f"(higher = units running around instead of fighting)")
        out.append(f"- **Avg per-unit attack%:** {cfa['avg_attack_pct']:.1f}")
        out.append(f"- **Avg per-unit idle%:** {cfa['avg_idle_pct']:.1f}")
        out.append(f"- **Units that dealt 0 dmg:** {cfa['fraction_units_zero_dmg']:.1f}%")
        out.append(f"- **Primitive command share:** {cfa['primitive_command_share']}")
        out.append(f"- **Our dominant armor:** {cfa['us_dom_armors']}")
        out.append(f"- **Enemy dominant armor:** {cfa['them_dom_armors']}")
        out.append(f"- **Common us comps:** {cfa['us_comp_sigs']}")
        out.append(f"- **Common them comps:** {cfa['them_comp_sigs']}")
        out.append("")

    # Per-battle detail (first N)
    out.append(f"## Per-battle detail (first {show_per_battle})")
    out.append("")
    for gid, b in agg["battles"][:show_per_battle]:
        us_s = ",".join(f"{n}{k[:3]}" for k, n in b["us_comp"].items())
        them_s = ",".join(f"{n}{k[:3]}" for k, n in b["them_comp"].items())
        out.append(f"### {gid}/{b['id']} — t={b['t']:.0f}s — "
                   f"pred={b['pred_verdict']}({b['pred_win_p']:.2f}) → "
                   f"actual={b['verdict']}")
        out.append("")
        out.append(f"  - us = `{us_s}`  vs  them = `{them_s}`  "
                   f"(armor: {b['us_armor']} vs {b['them_armor']})")
        out.append(f"  - duration={b['dur']:.1f}s  "
                   f"value lost: us={b['us_lost']} / them={b['them_lost']}  "
                   f"calib_err={b['calib_err']:+.2f}")
        # Per-unit table for THIS battle (top by motion%)
        units = b.get("units") or {}
        if units:
            ranked = sorted(units.items(),
                             key=lambda kv: -kv[1].get("motion_pct", 0))[:5]
            out.append("")
            out.append("  | tag | type | alive_s | motion% | atk% | idle% | cmds | src | dmg |")
            out.append("  |---|---|---|---|---|---|---|---|---|")
            for tag, u in ranked:
                src_s = ",".join(f"{k}:{v}" for k, v in (u.get('src') or {}).items())
                out.append(f"  | {tag} | {u.get('type','?')} | "
                           f"{u.get('alive_s', 0):.1f} | "
                           f"{u.get('motion_pct', 0):.0f} | "
                           f"{u.get('attack_pct', 0):.0f} | "
                           f"{u.get('idle_pct', 0):.0f} | "
                           f"{u.get('n_cmds', 0)} | {src_s or '—'} | "
                           f"{u.get('dmg_dealt', 0):.0f} |")
            out.append("")
    return "\n".join(out)


def _main():
    ap = argparse.ArgumentParser(description="Postmortem for mismatched battles")
    ap.add_argument("target", help="JSONL file or run-name directory")
    ap.add_argument("--filter", default="LOSS_predicted_WIN",
                     choices=["all", "LOSS_predicted_WIN", "WIN_predicted_LOSS"])
    ap.add_argument("--show", type=int, default=8,
                     help="number of per-battle blocks to show")
    args = ap.parse_args()
    print(render_markdown(args.target, args.filter, args.show))


if __name__ == "__main__":
    _main()
