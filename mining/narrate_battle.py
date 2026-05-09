"""narrate_battle — text-form replay of a single battle.

Reads a game's JSONL + battle-snapshots sidecar, picks one battle by id,
and prints a tick-by-tick narrative Claude can read at full fidelity.

Each line shows: a unit's command, its weapon cooldown, who shot it,
what damage it dealt this tick. The goal is "5 marines lost to 1 marine"
becomes "Marine[42] HP=45→0 over 4.0s, issued 8 commands (5 stutter,
3 fallback), 0 damage dealt; killed by Marine[em_18] at t=294.5s."

Usage:
    python3 -m mining.narrate_battle <jsonl_path> <battle_id>
    python3 -m mining.narrate_battle <jsonl_path>             # all battles
"""

from __future__ import annotations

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


def _load_snapshots(path: str) -> Dict[str, List[Dict]]:
    out: Dict[str, List[Dict]] = defaultdict(list)
    if not os.path.exists(path):
        return out
    try:
        rows = json.load(open(path))
    except Exception:
        return out
    for r in rows:
        out[r["battle_id"]].append(r)
    for bid in out:
        out[bid].sort(key=lambda s: s["t_rel"])
    return out


def _events_for_battle(rows: List[Dict[str, Any]], battle_id: str) -> Dict[str, List[Dict]]:
    out = {"start": None, "ticks": [], "end": None,
           "unit_states": [], "damage": []}
    for r in rows:
        if r.get("battle_id") != battle_id:
            continue
        kind = r.get("kind")
        if kind == "battle_start":
            out["start"] = r
        elif kind == "battle_tick":
            out["ticks"].append(r)
        elif kind == "battle_end":
            out["end"] = r
        elif kind == "unit_state":
            out["unit_states"].append(r)
        elif kind == "damage_event":
            out["damage"].append(r)
    return out


def _compose_str(comp: Dict) -> str:
    return ",".join(f"{n}{k[:3]}" for k, n in (comp or {}).items())


def narrate(jsonl_path: str, battle_id: str,
             snapshots_path: Optional[str] = None) -> str:
    """Return a single-string narrative of the battle."""
    rows = _read_jsonl(jsonl_path)
    snaps_by_bid = _load_snapshots(snapshots_path) if snapshots_path else {}
    ev = _events_for_battle(rows, battle_id)
    if not ev["start"]:
        return f"battle {battle_id} not found in {jsonl_path}"

    s = ev["start"]; e = ev["end"] or {}
    out: List[str] = []
    out.append(f"=== BATTLE {battle_id} ===")
    out.append(f"  t_start={s['t']:.1f}s  duration={e.get('dur', '?')}s  "
               f"verdict={e.get('verdict','?')}")
    out.append(f"  predicted={s['pred_verdict']} "
               f"(p={s['pred_win_p']:.2f} loss%={s['pred_loss_frac']*100:.0f}) "
               f"calib_err={e.get('calib_err', 0):+.2f}")
    out.append(f"  start  us=[{_compose_str(s.get('us'))}] "
               f"vs them=[{_compose_str(s.get('them'))}]")
    out.append(f"  end    killed_us={s.get('us_killed', e.get('us_killed', {}))} "
               f"killed_them={e.get('them_killed', {})}")
    out.append(f"  value lost: us={e.get('us_lost', 0)} them={e.get('them_lost', 0)}")
    out.append("")

    # Per-unit utilization summary (the punchline)
    units = e.get("units", {}) or {}
    if units:
        out.append("Per-unit utilization (alive | motion% | atk% | idle% | cmds | dmg):")
        for tag_str, u in sorted(units.items(),
                                   key=lambda kv: -kv[1].get("alive_s", 0)):
            src_s = ",".join(f"{k}:{v}" for k, v in (u.get("src") or {}).items())
            out.append(f"  [{tag_str}] {u.get('type','?'):10s} "
                       f"alive={u.get('alive_s', 0):4.1f}s  "
                       f"motion={u.get('motion_pct', 0):3.0f}%  "
                       f"atk={u.get('attack_pct', 0):3.0f}%  "
                       f"idle={u.get('idle_pct', 0):3.0f}%  "
                       f"cmds={u.get('n_cmds', 0):3d} ({src_s or '—'})  "
                       f"dmg={u.get('dmg_dealt', 0):4.0f}")
        out.append("")

    # Tick-by-tick damage flow
    out.append("Tick-by-tick (HP totals, dmg flow, primitives that fired):")
    for tk in ev["ticks"]:
        prim = ",".join(f"{k}={v}" for k, v in (tk.get("prim") or {}).items())
        out.append(f"  t_rel={tk['t_rel']:5.1f}s  "
                   f"us_hp={tk.get('us_hp', 0):4d} them_hp={tk.get('them_hp', 0):4d}  "
                   f"dmg→us={tk.get('dmg_to_us', 0):3d} dmg→them={tk.get('dmg_to_them', 0):3d}  "
                   f"phase={tk.get('phase', '?'):8s}  prim=[{prim or '—'}]")
    out.append("")

    # Damage-event timeline (first 30)
    if ev["damage"]:
        out.append(f"Damage events (first 30 of {len(ev['damage'])}):")
        for d in ev["damage"][:30]:
            out.append(f"  t={d['t']:.1f}s  Unit[{d['atk']}] → Unit[{d['tgt']}]  "
                       f"dmg={d['dmg']:.0f}")
        out.append("")

    # Per-unit detailed traces (from unit_state events) — first 5 deaths
    if ev["unit_states"]:
        out.append("Per-unit traces for units that DIED (first 5):")
        # Find tags that disappear from us between first and last unit_state
        first_us = {tup[0] for tup in ev["unit_states"][0].get("us", [])}
        last_us = {tup[0] for tup in ev["unit_states"][-1].get("us", [])}
        died = list(first_us - last_us)[:5]
        for dtag in died:
            out.append(f"  Unit[{dtag}] trace:")
            for us_ev in ev["unit_states"]:
                for tup in us_ev.get("us", []):
                    if tup[0] != dtag:
                        continue
                    tag, name, x, y, hp, sh, cd, src = tup
                    out.append(f"    t={us_ev['t']:.1f}s  pos=({x:.1f},{y:.1f})  "
                               f"hp={hp:.0f}+{sh:.0f}sh  cd={cd:.1f}  cmd_src={src}")
            out.append("")

    return "\n".join(out)


def _main():
    if len(sys.argv) < 2:
        print("usage: narrate_battle.py <jsonl> [battle_id]", file=sys.stderr)
        sys.exit(2)
    jsonl = sys.argv[1]
    bid = sys.argv[2] if len(sys.argv) > 2 else None
    # Best-effort find sidecar
    gid = os.path.splitext(os.path.basename(jsonl))[0]
    snap = os.path.join(os.path.dirname(jsonl),
                          f"{gid}_battle_snapshots.json")
    snap = snap if os.path.exists(snap) else None

    rows = _read_jsonl(jsonl)
    bids = sorted({r["battle_id"] for r in rows if r.get("kind") == "battle_start"})
    if bid is None:
        for b in bids:
            print(narrate(jsonl, b, snap))
            print()
    else:
        print(narrate(jsonl, bid, snap))


if __name__ == "__main__":
    _main()
