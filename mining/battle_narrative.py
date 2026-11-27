"""Battle-narrative compiler.

Distills a battle's raw JSONL stream into a four-layer language Claude
can reason about at the strategic level instead of the event level.

The four streams:

  1. narrative  — story-form timeline of significant events
                  ("t=12.5 ENGAGE: 30M+10MM vs 12 Stalker; EMP fired on 3 HTs")
  2. decisions  — what the algorithm chose and why
                  ("t=12.0 SMPC picked ATTACK; J=-420 vs KITE +50, RETREAT +200")
  3. deviation  — predicted outcomes vs actual + likely causes
                  ("predicted us_lost=800, actual=1200; cause: Adept Phase Shift not modeled")
  4. context    — pre-engagement strategic situation
                  ("us=75 supply on home ground; ability budget 2/3 EMP")

Usage:
    python3 -m mining.battle_narrative \\
        mining/event_logs/synth_smpc_growpro/growpro_05000_TvT_00.jsonl

Produces stdout markdown with all 4 streams. Use --json to emit
structured JSON instead.

This is the language Claude needs to identify weaknesses in the
algorithm — not raw HP deltas, but strategic concepts like "we
under-committed at favorable timing" or "EMP value is under-counted
in the rollout."
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter, defaultdict
from typing import Any, Dict, List, Optional, Tuple


def _read_jsonl(path: str) -> List[Dict[str, Any]]:
    rows = []
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except Exception:
                pass
    return rows


def _comp_str(comp: Dict[str, int]) -> str:
    """{'MARINE': 30, 'MARAUDER': 10} → '30M+10MM'."""
    abbrev = {
        "MARINE": "M", "MARAUDER": "MM", "MEDIVAC": "MD",
        "GHOST": "G", "REAPER": "R", "HELLION": "H", "HELLIONTANK": "HB",
        "SIEGETANK": "ST", "SIEGETANKSIEGED": "TS", "THOR": "TH",
        "BANSHEE": "B", "VIKINGFIGHTER": "V", "VIKINGASSAULT": "Va",
        "LIBERATOR": "Lb", "LIBERATORAG": "LAG", "RAVEN": "Rv",
        "BATTLECRUISER": "BC", "WIDOWMINE": "WM", "WIDOWMINEBURROWED": "WMB",
        "CYCLONE": "Cy",
        "ZEALOT": "Z", "STALKER": "Sk", "ADEPT": "A", "SENTRY": "Se",
        "IMMORTAL": "I", "COLOSSUS": "Co", "DISRUPTOR": "Ds",
        "HIGHTEMPLAR": "HT", "DARKTEMPLAR": "DT", "ARCHON": "Ar",
        "PHOENIX": "Ph", "VOIDRAY": "VR", "ORACLE": "Or", "TEMPEST": "Te",
        "CARRIER": "Ca", "MOTHERSHIP": "Mo",
        "ZERGLING": "Zl", "BANELING": "Bn", "ROACH": "Rc",
        "RAVAGER": "Rg", "HYDRALISK": "Hy", "LURKER": "Lk",
        "LURKERMPBURROWED": "LkB", "ULTRALISK": "U", "MUTALISK": "Mu",
        "CORRUPTOR": "Cr", "BROODLORD": "BL", "QUEEN": "Q",
        "INFESTOR": "In", "INFESTORBURROWED": "InB", "VIPER": "Vp",
    }
    parts = []
    for k, n in sorted(comp.items(), key=lambda kv: -kv[1]):
        if n <= 0:
            continue
        a = abbrev.get(k.upper(), k[:3])
        parts.append(f"{n}{a}")
    return "+".join(parts) if parts else "—"


def _events_for_battle(rows: List[Dict[str, Any]],
                        battle_id: str) -> Dict[str, Any]:
    """Slice all events relevant to one battle."""
    out: Dict[str, Any] = {
        "start": None, "end": None,
        "ticks": [], "unit_states": [], "damage": [],
        "snapshots_around": [],
    }
    for r in rows:
        if r.get("battle_id") != battle_id:
            continue
        kind = r.get("kind")
        if kind == "battle_start":
            out["start"] = r
        elif kind == "battle_end":
            out["end"] = r
        elif kind == "battle_tick":
            out["ticks"].append(r)
        elif kind == "unit_state":
            out["unit_states"].append(r)
        elif kind == "damage_event":
            out["damage"].append(r)
    # Get game-wide snapshots that bracket this battle for strategic context
    if out["start"]:
        t0 = out["start"]["t"]
        t1 = out["end"]["t"] if out["end"] else t0 + 30
        out["snapshots_around"] = [
            r for r in rows
            if r.get("kind") == "snapshot"
            and (t0 - 20 <= r["t"] <= t1 + 5)
        ]
    return out


# ── Stream 1: narrative ──────────────────────────────────────

def _build_narrative(ev: Dict[str, Any]) -> List[str]:
    """Story-form timeline of significant moments."""
    out: List[str] = []
    s = ev.get("start")
    e = ev.get("end")
    ticks = ev.get("ticks", [])
    unit_states = ev.get("unit_states", [])
    if s is None:
        return ["(no battle_start event found)"]

    # Opening
    us_str = _comp_str(s.get("us", {}))
    them_str = _comp_str(s.get("them", {}))
    out.append(
        f"t={s['t']:.1f}  ENGAGE_START  us=[{us_str}]  vs  them=[{them_str}]  "
        f"hp:{s.get('us_hp', 0)}/{s.get('them_hp', 0)}  "
        f"predicted={s.get('pred_verdict')}({s.get('pred_win_p', 0):.2f})")

    # Detect significant moments from ticks
    prev_us_hp = s.get("us_hp", 0)
    prev_them_hp = s.get("them_hp", 0)
    last_phase = None
    primitive_burst_emitted = set()
    for tk in ticks:
        cur_us = tk.get("us_hp", 0)
        cur_them = tk.get("them_hp", 0)
        dmg_to_us = tk.get("dmg_to_us", 0)
        dmg_to_them = tk.get("dmg_to_them", 0)
        phase = tk.get("phase")
        prim = tk.get("prim", {}) or {}
        events_here: List[str] = []
        # Phase change
        if phase != last_phase and last_phase is not None:
            events_here.append(f"phase {last_phase} → {phase}")
        last_phase = phase
        # Heavy damage tick
        if dmg_to_us >= 200:
            events_here.append(f"took HEAVY damage ({dmg_to_us})")
        if dmg_to_them >= 200:
            events_here.append(f"dealt HEAVY damage ({dmg_to_them})")
        # Primitive bursts (first time we see significant primitive activity)
        for prim_name, count in prim.items():
            if count >= 3 and prim_name not in primitive_burst_emitted:
                events_here.append(f"{prim_name} fired on {count} units")
                primitive_burst_emitted.add(prim_name)
        # HP cross-over: us > them transitions
        if prev_us_hp <= prev_them_hp and cur_us > cur_them:
            events_here.append("HP lead: us takes the advantage")
        elif prev_us_hp > prev_them_hp and cur_us <= cur_them:
            events_here.append("HP lead: them takes the advantage")
        if events_here:
            out.append(
                f"t={tk['t']:.1f}  ({tk.get('t_rel', 0):.1f}s in)  "
                f"hp:{cur_us}/{cur_them}  "
                + "  ".join(events_here))
        prev_us_hp = cur_us
        prev_them_hp = cur_them

    # Closing
    if e:
        verdict = e.get("verdict", "?")
        us_killed = _comp_str(e.get("us_killed", {}))
        them_killed = _comp_str(e.get("them_killed", {}))
        out.append(
            f"t={e['t']:.1f}  ENGAGE_END  verdict={verdict}  "
            f"dur={e.get('dur', 0):.1f}s  "
            f"we_lost=[{us_killed}]  they_lost=[{them_killed}]  "
            f"value: us-{e.get('us_lost', 0)} / them-{e.get('them_lost', 0)}")
    return out


# ── Stream 2: decision trace ─────────────────────────────────

def _build_decision_trace(ev: Dict[str, Any]) -> List[str]:
    """SMPC choices + primitive activations, with rationale where
    available."""
    out: List[str] = []
    s = ev.get("start")
    if s is None:
        return ["(no battle_start)"]

    out.append(
        f"t={s['t']:.1f}  battle opens  "
        f"eval_predicted={s['pred_verdict']}  "
        f"ratio={s.get('pred_ratio', 0):.2f}  "
        f"win_p={s.get('pred_win_p', 0):.2f}  "
        f"loss_frac={s.get('pred_loss_frac', 0):.2f}  "
        f"us_armor={s.get('us_armor', '?')}  "
        f"them_armor={s.get('them_armor', '?')}")

    # Per-tick: phase + primitive activations
    prev_phase = None
    for tk in ev.get("ticks", []):
        phase = tk.get("phase", "?")
        prim = tk.get("prim", {}) or {}
        if phase != prev_phase or prim:
            prim_str = "  ".join(f"{k}={v}" for k, v in prim.items() if v)
            out.append(
                f"t={tk['t']:.1f}  phase={phase}  "
                + (f"prim=[{prim_str}]" if prim_str else ""))
            prev_phase = phase

    # Per-unit primitive sources from unit_states (first appearance)
    src_first_seen: Dict[str, float] = {}
    for us_ev in ev.get("unit_states", []):
        for tup in us_ev.get("us", []):
            if len(tup) > 7:
                src = tup[7]
                if src not in src_first_seen and src != "fallback":
                    src_first_seen[src] = us_ev.get("t", 0)
    if src_first_seen:
        out.append(
            f"primitive_first_use:  "
            + "  ".join(f"{k}@t={v:.1f}"
                          for k, v in sorted(src_first_seen.items(),
                                                key=lambda kv: kv[1])))
    return out


# ── Stream 3: deviation analysis ─────────────────────────────

def _build_deviation(ev: Dict[str, Any]) -> Dict[str, Any]:
    """Predicted (Lanchester) vs actual, with likely-cause flags."""
    s = ev.get("start")
    e = ev.get("end")
    if s is None or e is None:
        return {"note": "incomplete battle (missing start or end)"}

    pred_loss_frac = s.get("pred_loss_frac", 0)
    us_hp_init = s.get("us_hp", 0)
    them_hp_init = s.get("them_hp", 0)
    predicted_us_lost = pred_loss_frac * us_hp_init * 0.6   # rough
    actual_us_lost = e.get("us_lost", 0)
    actual_them_killed = e.get("them_lost", 0)
    pred_win_p = s.get("pred_win_p", 0)
    actual_win = 1.0 if e.get("verdict") in ("WIN", "PYRRHIC_WIN") else 0.0
    calib_err = pred_win_p - actual_win

    deviation: Dict[str, Any] = {
        "predicted_win_p": round(pred_win_p, 2),
        "actual_outcome": e.get("verdict"),
        "calibration_error": round(calib_err, 2),
        "predicted_loss_frac": round(pred_loss_frac, 2),
        "actual_us_lost": int(actual_us_lost),
        "actual_them_killed": int(actual_them_killed),
        "duration_s": round(e.get("dur", 0), 1),
    }

    # Heuristic cause flags — Claude can read these as hypotheses
    flags = []
    if calib_err > 0.5:
        flags.append("LARGE_OVERESTIMATE: model expected us to win but we "
                      "lost. Likely missing model: enemy has unmodeled "
                      "ability (Storm/Force-Field/Blink) or unit synergy.")
    if calib_err < -0.5:
        flags.append("LARGE_UNDERESTIMATE: model said retreat but we won. "
                      "Likely: our execution out-performed Lanchester "
                      "prediction.")
    them_comp = s.get("them", {})
    if "HighTemplar" in them_comp and them_comp.get("HighTemplar", 0) >= 3:
        flags.append("HT_HEAVY: 3+ High Templars — Storm risk if not "
                      "EMPed early. Check decision_trace for ghost_emp_cast "
                      "timing.")
    if "Colossus" in them_comp and them_comp.get("Colossus", 0) >= 2:
        flags.append("COLOSSUS_HEAVY: 2+ Colossi — line splash vs marines. "
                      "Check if marine_split fired or Vikings prioritized.")
    if "Disruptor" in them_comp and them_comp.get("Disruptor", 0) >= 1:
        flags.append("DISRUPTOR_PRESENT: Nova hit could 1-shot 5+ marines. "
                      "Check spread state at engagement-start.")
    if "Baneling" in them_comp and them_comp.get("Baneling", 0) >= 4:
        flags.append("BANELING_HEAVY: 4+ banelings — clumped marines die "
                      "instantly. marine_split critical.")
    # Mass-comp pattern
    us_total = sum(s.get("us", {}).values())
    them_total = sum(s.get("them", {}).values())
    if us_total >= them_total * 1.3 and pred_win_p < 0.6:
        flags.append(f"COUNTERINTUITIVE: us has {us_total/them_total:.1f}x "
                      "more units but win_p < 60%. Likely composition "
                      "counter (e.g. light-bio vs Lurker/Colossus).")
    if actual_us_lost < 100 and us_hp_init > 1000:
        flags.append("LIGHT_TRADE_FOR_US: lost <100 value of "
                      f"{int(us_hp_init * 0.6)} initial. Excellent fight.")
    if actual_them_killed > actual_us_lost * 2:
        flags.append("FAVORABLE_TRADE: we killed 2×+ more value than "
                      "we lost.")
    if e.get("verdict") == "LOSS" and pred_win_p > 0.7:
        flags.append("MISCALIBRATION_LOSS: predicted win, actual loss. "
                      "Examine which units died first — was DPS misallocated?")

    deviation["flags"] = flags
    return deviation


# ── Stream 4: strategic context ──────────────────────────────

def _build_context(ev: Dict[str, Any], jsonl_path: str) -> Dict[str, Any]:
    """Pre-engagement situational read. For synthetic scenarios this
    is mostly comp + budget; for real games, includes tech tier,
    economy, position."""
    s = ev.get("start") or {}
    snaps = ev.get("snapshots_around", [])
    pre_snap = next((r for r in snaps if r["t"] <= s.get("t", 0)), None)
    post_snap = next((r for r in snaps if r["t"] > s.get("t", 0)), None)
    out: Dict[str, Any] = {
        "us_comp": s.get("us"),
        "them_comp": s.get("them"),
        "us_total_units": sum(s.get("us", {}).values()),
        "them_total_units": sum(s.get("them", {}).values()),
        "us_total_hp": s.get("us_hp"),
        "them_total_hp": s.get("them_hp"),
        "engagement_t": s.get("t"),
        "predicted_verdict": s.get("pred_verdict"),
        "predicted_ratio": s.get("pred_ratio"),
        "us_dom_armor": s.get("us_armor"),
        "them_dom_armor": s.get("them_armor"),
        "location": s.get("xy"),
    }
    if pre_snap:
        out["pre_engagement_state"] = {
            "supply": pre_snap.get("supply"),
            "workers": pre_snap.get("workers"),
            "army": pre_snap.get("army"),
            "minerals": pre_snap.get("min"),
            "gas": pre_snap.get("gas"),
            "phase": pre_snap.get("phase"),
        }
    return out


# ── Public API ───────────────────────────────────────────────

def compile_battle_narrative(jsonl_path: str,
                              battle_id: str) -> Dict[str, Any]:
    """Compile the 4-stream narrative for one battle."""
    rows = _read_jsonl(jsonl_path)
    ev = _events_for_battle(rows, battle_id)
    return {
        "battle_id": battle_id,
        "scenario": os.path.splitext(os.path.basename(jsonl_path))[0],
        "narrative": _build_narrative(ev),
        "decisions": _build_decision_trace(ev),
        "deviation": _build_deviation(ev),
        "context": _build_context(ev, jsonl_path),
    }


def compile_game_narrative(jsonl_path: str) -> List[Dict[str, Any]]:
    """Compile narratives for ALL battles in one game/scenario."""
    rows = _read_jsonl(jsonl_path)
    bids = sorted({r["battle_id"] for r in rows
                   if r.get("kind") == "battle_start"})
    return [compile_battle_narrative(jsonl_path, bid) for bid in bids]


def render_markdown(narratives: List[Dict[str, Any]]) -> str:
    """Render narratives as markdown. Each battle gets its own section."""
    out: List[str] = []
    for n in narratives:
        out.append(f"# {n['scenario']} / {n['battle_id']}")
        out.append("")
        out.append("## Strategic context")
        out.append("```")
        out.append(json.dumps(n["context"], indent=2, default=str))
        out.append("```")
        out.append("")
        out.append("## Narrative")
        for line in n["narrative"]:
            out.append(f"- {line}")
        out.append("")
        out.append("## Decision trace")
        for line in n["decisions"]:
            out.append(f"- {line}")
        out.append("")
        out.append("## Deviation analysis")
        d = n["deviation"]
        out.append(f"- predicted_win_p: **{d.get('predicted_win_p')}** → "
                   f"actual: **{d.get('actual_outcome')}** "
                   f"(calibration_error={d.get('calibration_error')})")
        out.append(f"- predicted_loss_frac: {d.get('predicted_loss_frac')}")
        out.append(f"- actual_us_lost: {d.get('actual_us_lost')}, "
                   f"actual_them_killed: {d.get('actual_them_killed')}")
        out.append(f"- duration: {d.get('duration_s')}s")
        for flag in d.get("flags", []):
            out.append(f"- ⚠ {flag}")
        out.append("")
        out.append("---")
        out.append("")
    return "\n".join(out)


def _main():
    ap = argparse.ArgumentParser(description="Compile battle narrative")
    ap.add_argument("jsonl", help="path to scenario .jsonl event log")
    ap.add_argument("--battle", default=None,
                     help="specific battle_id (default: all battles)")
    ap.add_argument("--json", action="store_true",
                     help="emit JSON instead of markdown")
    args = ap.parse_args()
    if args.battle:
        result = [compile_battle_narrative(args.jsonl, args.battle)]
    else:
        result = compile_game_narrative(args.jsonl)
    if args.json:
        print(json.dumps(result, indent=2, default=str))
    else:
        print(render_markdown(result))


if __name__ == "__main__":
    _main()
