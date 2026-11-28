"""gamerec — layered game records and a statistics toolbox.

What a game looked like, at three depths, built from the bot's JSONL
log (what the bot saw and decided) joined to the replay (what happened):

    L1  records/<RUN>/games/gNNN.json        one compact record per game
    L2  records/<RUN>/fights/gNNN_<fid>.json one record per fight, with
                                             per-unit tracks and micro
                                             measures
    L3  records/<RUN>/{games,fights,fragments,builds,units,attacks,
                     events}.csv
                                             batch tables for statistics

    python -m mining.gamerec build RUN [RUN ...]     # write all of it
    python -m mining.gamerec show  RUN gNNN          # read this first
    python -m mining.gamerec fight RUN gNNN bNNN     # one fight in detail
    python -m mining.gamerec stats RUN [RUN ...]     # the statistics
    python -m mining.gamerec audit RUN [RUN ...]     # what the log holds
    python -m mining.gamerec schema                  # the record layout

`stats` takes --section outcome|features|fights|loss|calib|attacks|events
to print one part. Nothing here touches the bot or starts a game.
"""

from __future__ import annotations

import csv
import json
import os
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor

from . import gamerec_build as B
from . import gamerec_data as D

TABLES = ("games", "fights", "fragments", "builds", "units", "attacks",
          "events")


# ── build ───────────────────────────────────────────────────────────────

def _write_csv(path: str, rows: list) -> None:
    cols = []
    seen = set()
    for r in rows:
        for k in r:
            if k not in seen:
                seen.add(k)
                cols.append(k)
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if v is None else v) for k, v in r.items()})


def cmd_build(runs: list, workers: int = 0) -> None:
    jobs = [(run, gid) for run in runs for gid in B.game_ids(run)]
    if not jobs:
        print("no game logs found for", runs)
        return
    t0 = time.time()
    workers = workers or min(len(jobs), max(1, (os.cpu_count() or 4) - 2))
    with ProcessPoolExecutor(max_workers=workers) as ex:
        results = list(ex.map(B.build_game_safe, jobs, chunksize=1))
    by_run = defaultdict(list)
    for r in results:
        by_run[r["run"]].append(r)
    for run in runs:
        res = by_run.get(run, [])
        ok = [r for r in res if "error" not in r]
        for r in res:
            if "error" in r:
                print(f"  {run}/{r['gid']}: FAILED {r['error']}")
        base = os.path.join(B.REC_ROOT, run)
        os.makedirs(base, exist_ok=True)
        _write_csv(os.path.join(base, "games.csv"), [r["game_row"] for r in ok])
        _write_csv(os.path.join(base, "fights.csv"),
                   [x for r in ok for x in r["fight_rows"]])
        _write_csv(os.path.join(base, "fragments.csv"),
                   [x for r in ok for x in r["frag_rows"]])
        _write_csv(os.path.join(base, "builds.csv"),
                   [x for r in ok for x in r["build_rows"]])
        _write_csv(os.path.join(base, "units.csv"),
                   [x for r in ok for x in r["unit_rows"]])
        _write_csv(os.path.join(base, "attacks.csv"),
                   [x for r in ok for x in r["attack_rows"]])
        _write_csv(os.path.join(base, "events.csv"),
                   [x for r in ok for x in r["event_rows"]])
        with open(os.path.join(base, "audit.json"), "w") as fh:
            json.dump({r["gid"]: r["audit"] for r in ok}, fh)
        n_f = sum(len(r["fight_rows"]) for r in ok)
        kb = sum(r["audit"]["game_bytes"] + r["audit"]["fight_bytes"]
                 for r in ok) / 1024
        print(f"{run}: {len(ok)} games, {n_f} fights -> "
              f"{os.path.relpath(base)} ({kb:.0f} KB of records)")
    print(f"built in {time.time() - t0:.1f} s with {workers} processes")


# ── load ────────────────────────────────────────────────────────────────

def load_game(run: str, gid: str) -> dict:
    p = os.path.join(B.REC_ROOT, run, "games", f"{gid}.json")
    if not os.path.exists(p):
        sys.exit(f"no record {p}; run: python -m mining.gamerec build {run}")
    return json.load(open(p))


def load_fight(run: str, gid: str, fid: str) -> dict:
    """fid may be a fight id or the id of any log battle inside one."""
    base = os.path.join(B.REC_ROOT, run, "fights")
    p = os.path.join(base, f"{gid}_{fid}.json")
    if os.path.exists(p):
        return json.load(open(p))
    game = load_game(run, gid)
    for row in game["fights"]:
        f = json.load(open(os.path.join(base, f"{gid}_{row['fid']}.json")))
        if fid in f["fragments"]:
            return f
    sys.exit(f"{run}/{gid} has no fight {fid}; fights: "
             + " ".join(r["fid"] for r in game["fights"]))


def load_table(runs: list, name: str) -> list:
    """Rows of one L3 table across runs, numbers parsed."""
    rows = []
    for run in runs:
        p = os.path.join(B.REC_ROOT, run, f"{name}.csv")
        if not os.path.exists(p):
            sys.exit(f"no table {p}; run: python -m mining.gamerec build {run}")
        with open(p, newline="") as fh:
            for r in csv.DictReader(fh):
                rows.append({k: _num(v) for k, v in r.items()})
    return rows


def _num(v):
    if v == "" or v is None:
        return None
    try:
        f = float(v)
    except ValueError:
        return v
    return int(f) if f.is_integer() and "." not in v and "e" not in v.lower() else f


# ── show: the digest of one game ────────────────────────────────────────

def _pct(x):
    return "  - " if x is None else f"{100 * x:3.0f}%"


def _n(x, w=5):
    return " " * (w - 1) + "-" if x is None else f"{x:{w}.0f}"


def _f(x, nd=2):
    return "-" if x is None else f"{x:.{nd}f}"


def fight_lines(f: dict) -> list:
    """Two or three lines for one fight (index row)."""
    head = (f"{f['fid']} {D.mmss(f['t0'])} +{f['dur']:.0f}s {f['kind']} at "
            f"{f['where']} (axis {_f(f['axis'])}): {f['n_us']} us "
            f"[{f['us_comp']}] vs {f['n_them']} them [{f['them_comp']}]")
    res = (f"    {f['label'].upper()}: lost {f['us_lost_value']} "
           f"({f['us_dead']} army"
           + (f", {f['us_lost_workers']} workers" if f["us_lost_workers"] else "")
           + (f", {f['us_lost_structs']} structures" if f["us_lost_structs"] else "")
           + f") / killed {f['them_lost_value']} ({f['them_dead']} army"
           + (f", {f['them_lost_workers']} workers" if f["them_lost_workers"] else "")
           + (f", {f['them_lost_structs']} structures" if f["them_lost_structs"] else "")
           + f"); strength ratio {_f(f['ratio'])}"
           + (f", launch belief {_f(f['launch_ratio'])}"
              if f.get("launch_ratio") is not None else "")
           + (", WIPED" if f["wiped"] else ""))
    out = [head, res]
    if f.get("us_ws"):
        out.append(
            f"    micro: firing {_pct(f['fire_share']).strip()} of unit-seconds "
            f"(at their army {_pct(f['fire_in_share']).strip()}), in range but "
            f"not firing {_pct(f['hold_share']).strip()}, walking in "
            f"{_pct(f['approach_share']).strip()}, standing "
            f"{_pct(f['idle_share']).strip()}; never fired "
            f"{_pct(f['never_fired_share']).strip()} of units")
        out.append(
            f"           in range us {_pct(f['inrange_us']).strip()} / them "
            f"{_pct(f['inrange_them']).strip()}; first shot +"
            f"{_f(f['t_first_shot'], 1)}s (they hit first by "
            f"{_f(f['shot_lag'], 1)}s); engaged in 10 s "
            f"{_pct(f.get('arrive10_share')).strip()}; roster "
            f"{_pct(f['commit_share']).strip()} of army; uphill "
            f"{_pct(f['uphill_share']).strip()}; deaths tracked "
            f"{f['us_dead_tracked']}/{f['us_dead']}"
            + ("; CLIFF CHARGE" if f.get("cliff_charge") else "")
            + ("; pullout" if f.get("cliff_pullout") else "")
            + ("; recalled" if f.get("recalled") else ""))
    elif not f["logged"]:
        out.append("    (no battle record in the log: replay deaths only)")
    return out


def cmd_show(run: str, gid: str, max_fights: int = 14) -> None:
    g = load_game(run, gid)
    m, r, p = g["meta"], g["result"], g["path"]
    L = []
    L.append(f"=== {run} {gid}: {r['outcome']} vs {m['difficulty']} "
             f"{m['enemy_race']} on {m['map']}, {D.mmss(r['duration'])} "
             f"game time ({m['wall_s_est']} s wall) ===")
    L.append(f"ended by: {r['reason']}   cause: {r['cause']}")
    for e in (r["evidence"] if isinstance(r["evidence"], list) else [r["evidence"]]):
        L.append(f"  - {e}")
    if r.get("t_army_behind") is not None:
        L.append(f"  - our army value stayed under 60% of theirs from "
                 f"{D.mmss(r['t_army_behind'])} to the end")

    L.append("")
    L.append("STRATEGY PATH")
    for t, to, why in p["strategy"]:
        L.append(f"  {D.mmss(t)} strategy -> {to}  ({why})")
    L.append("  plan: " + ", ".join(f"{D.mmss(t)} {n}" for t, n in p["plan"])
             + " | phases: " + ", ".join(f"{D.mmss(t)} {n}" for t, n in p["phase"]))
    L.append("  opponent read: " + ", ".join(
        f"{D.mmss(t)} {n} ({c:.2f})" for t, n, c in p["opponent_class"][:6])
        + f" | scouts: {p['scouts']}")
    if p.get("defense"):
        L.append("  defence: " + ", ".join(
            f"{D.mmss(t)} {w}{'=' + str(lv) if lv else ''}"
            for t, w, lv in p["defense"][:8]))

    if g["build"]:
        L.append("")
        L.append("BUILD ORDER (replay; structure start times)")
        for side, label in (("us", "us  "), ("them", "them")):
            b = g["build"][side]
            items = [f"{D.mmss(t)} {D.short(n, 12)}" for t, n, _, _ in b["order"][:16]]
            L.append(f"  {label}: " + "  ".join(items[:8]))
            if len(items) > 8:
                L.append("        " + "  ".join(items[8:]))
            keys = sorted(b["first"].items(), key=lambda kv: kv[1])
            L.append("        first of each: " + ", ".join(
                f"{D.short(k, 14)} {D.mmss(t)}" for k, t in keys[:12]))
            ups = [(t, n) for t, n in b["upgrades"]][:6]
            if ups:
                L.append("        upgrades: " + ", ".join(
                    f"{n} {D.mmss(t)}" for t, n in ups))
        L.append("  army alive (replay):")
        for mk in sorted(g["build"]["us"]["army_at"], key=int):
            L.append(f"    {D.mmss(int(mk))} us [{D.comp_str(g['build']['us']['army_at'][mk], 5)}]"
                     f"  them [{D.comp_str(g['build']['them']['army_at'].get(mk, {}), 5)}]")

    if g["econ"]:
        L.append("")
        L.append("ECONOMY us / them (replay, every 2 min)")
        L.append("   time  workers    income     army value  bases  supply   "
                 "bank        lost so far")
        cols = g["econ_cols"]
        rows = [dict(zip(cols, x)) for x in g["econ"]]
        pick = [x for x in rows if x["t"] % 120 == 0 and x["t"] > 0]
        if rows and rows[-1] not in pick:
            pick.append(rows[-1])
        for x in pick:
            L.append(f"  {D.mmss(x['t']):>5}  {x['workers_us']:3d}/{x['workers_them']:<3d}  "
                     f"{x['income_us']:5d}/{x['income_them']:<5d} "
                     f"{x['army_us']:6d}/{x['army_them']:<6d} "
                     f"{x['bases_us']}/{x['bases_them']}    "
                     f"{x['supply_us']:3d}/{x['supply_them']:<3d} "
                     f"{x['bank_us']:5d}/{x['bank_them']:<5d} "
                     f"{x['lost_us']:6d}/{x['lost_them']:<6d}")
        sc = g.get("score")
        if sc:
            L.append(f"  supply-blocked {sc['us']['time_supply_capped_s']:.0f} s, "
                     f"average unspent {sc['us']['avg_unspent_resources']:.0f} "
                     f"(them {sc['them']['avg_unspent_resources']:.0f})")

    L.append("")
    L.append("ATTACKS (belief = the bot's strength ratio at launch; true = "
             "same formula with the enemy's real army)")
    if not g["attacks"]:
        L.append("  none launched")
    for a in g["attacks"]:
        L.append(f"  {D.mmss(a['t0'])} launch with {a['army']} units under "
                 f"{a['strategy']}: belief {_f(a['ratio_believed'])}, true "
                 f"{_f(a['ratio_true'])} (army value {a['army_value_us']} vs "
                 f"{a['army_value_them']}); ended {D.mmss(a['t1'])} by "
                 f"{a['ended_by']}; fights {' '.join(a['fights']) or '-'}; "
                 f"lost {a['us_lost']} / killed {a['them_lost']}")

    fs = g["fights"]
    major = [f for f in fs if f["label"] != "minor"]
    minor = [f for f in fs if f["label"] == "minor"]
    L.append("")
    L.append(f"FIGHTS: {len(major)} that destroyed >= {B.MINOR_VALUE} resources, "
             f"{len(minor)} minor contacts")
    shown = major
    if len(major) > max_fights:
        keep = set(x["fid"] for x in sorted(
            major, key=lambda f: -(f["us_lost_value"] + f["them_lost_value"]))[:max_fights])
        shown = [f for f in major if f["fid"] in keep]
        L.append(f"  (showing the {max_fights} largest)")
    for f in shown:
        L.extend("  " + s for s in fight_lines(f))
    if minor:
        L.append("  minor: " + ", ".join(
            f"{f['fid']}@{D.mmss(f['t0'])} {f['where'][:9]} -{f['us_lost_value']}/+{f['them_lost_value']}"
            for f in minor[:12]) + (" ..." if len(minor) > 12 else ""))
    o = g["outside_fights"]
    if o["us_n"] or o["them_n"]:
        L.append(f"  outside any fight: we lost {o['us_n']} units "
                 f"({o['us_value']}), they lost {o['them_n']} ({o['them_value']})")

    L.append("")
    L.append("WHY IT ENDED THIS WAY")
    tot_u = sum(f["us_lost_value"] for f in fs)
    tot_t = sum(f["them_lost_value"] for f in fs)
    L.append(f"  value destroyed in fights: we lost {tot_u}, they lost {tot_t}"
             f" (by kind: " + ", ".join(
                 f"{k} -{sum(f['us_lost_value'] for f in fs if f['kind'] == k)}"
                 f"/+{sum(f['them_lost_value'] for f in fs if f['kind'] == k)}"
                 for k in ("attack", "defence", "skirmish")) + ")")
    wf = r.get("worst_fight")
    if wf:
        L.append(f"  costliest fight: {wf['fid']} at {D.mmss(wf['t0'])} "
                 f"({wf['kind']}, {wf['where']}), net {wf['net']:+d} resources")
    if r.get("army_us") is not None:
        L.append(f"  final state: army value {r['army_us']} vs {r['army_them']}, "
                 f"workers {r['workers_us']} vs {r['workers_them']}, income "
                 f"{r['income_us']} vs {r['income_them']}, bases "
                 f"{r['bases_us']} vs {r['bases_them']}, our structures "
                 f"standing {r['structs_left']}")
    flags = [k for k, v in g["diagnose"].items() if v]
    L.append("  diagnose.py flags: " + (", ".join(flags) or "none"))
    L.append(f"  detail: python -m mining.gamerec fight {run} {gid} <fid>")
    print("\n".join(L))


# ── fight: one fight in detail ──────────────────────────────────────────

def cmd_fight(run: str, gid: str, fid: str, units: bool = True) -> None:
    f = load_fight(run, gid, fid)
    c, fo, p, r, m, cv = (f["context"], f["forces"], f["prediction"],
                          f["result"], f["micro"], f["coverage"])
    L = []
    L.append(f"=== {run} {gid} fight {f['fid']}: {D.mmss(f['t0'])} to "
             f"{D.mmss(f['t1'])} ({f['dur']:.0f} s), log battles "
             f"{' '.join(f['fragments']) or '(none)'} ===")
    L.append(f"context: {c['kind']} at {c['where']} xy={c['xy']} axis "
             f"{_f(c['axis'])} (0 = our main, 1 = theirs); came to the fight: "
             f"{c['aggressor']}; strategy {c['strategy']}, phase {c['phase']}")
    tr = c["terrain"]
    L.append(f"terrain: our ground height {_f(tr['us_h'], 1)}; enemy mostly on "
             f"higher ground in {_pct(tr['uphill_share']).strip()} of ticks; "
             f"{_pct(tr['unseen_dmg_share']).strip()} of damage taken while "
             f"nobody of ours was firing; most enemies seen at once {tr['vis_peak']}")
    for d in c["decisions"]:
        L.append(f"decision at +{d['t']}s: {d['what']} {d.get('mode') or ''} "
                 f"(army {d.get('army')})")
    L.append(f"forces us  : {fo['n_us']} units, {fo['us_value']} resources "
             f"[{D.comp_str(fo['us'], 8)}]; whole army then: "
             f"{fo['army_count_bot']} units, value {fo['army_value_us']}")
    L.append(f"forces them: {fo['n_them']} units, {fo['them_value']} resources "
             f"[{D.comp_str(fo['them'], 8)}]; whole army then: value "
             f"{fo['army_value_them']}")
    lf = p["log_first"] or {}
    L.append(f"prediction: fight-level strength ratio {_f(p['fight_ratio'])} "
             f"(win p {_f(p['fight_win_p'])}); log's first roster ratio "
             f"{_f(lf.get('ratio'))} -> {lf.get('verdict')}; launch belief "
             f"{_f(p['launch_ratio'])}")
    L.append(f"result: {r['label'].upper()} (ln of value killed / lost = {r['score']}); "
             f"we lost {r['us_lost_value']} [{D.comp_str(r['us_lost'], 8)}], "
             f"they lost {r['them_lost_value']} [{D.comp_str(r['them_lost'], 8)}]"
             + ("; our force was WIPED" if r["wiped"] else ""))
    L.append(f"        army units dead {r['us_dead']}/{fo['n_us']} vs "
             f"{r['them_dead']}/{fo['n_them']}; the log's own verdicts "
             f"{Counter(r['log_verdicts']).most_common()} claimed "
             f"{r['log_claim_them_dead']} enemy kills, {r['log_claim_us_dead']} losses")
    L.append(f"coverage: {cv['rows']} unit_state rows over {cv['fragments']} log "
             f"battles covering {_pct(cv['time_share']).strip()} of the fight; "
             f"of the army units that died, tracked: ours "
             f"{cv['us_dead_tracked']}/{cv['us_dead']}, theirs "
             f"{cv['them_dead_tracked']}/{cv['them_dead']}; replay combat-position "
             f"samples tracked: ours {cv['replay_pos_us_tracked']}/{cv['replay_pos_us']}, "
             f"theirs {cv['replay_pos_them_tracked']}/{cv['replay_pos_them']}")

    if not cv["logged"]:
        L.append("")
        L.append("The log has no battle record for this fight (its one battle "
                 "tracker was busy elsewhere, or no\nenemy combat unit opened "
                 "an engagement), so there are no unit tracks or micro "
                 "measures; deaths are\nfrom the replay.")
        L.append("  our deaths by killer: " + D.comp_str(m["killed_by"], 6)
                 + " | their deaths by killer: " + D.comp_str(m["kills_by"], 6))
        print("\n".join(L))
        return
    L.append("")
    L.append("MICRO MEASURES (our weapon units, tracked rows only)")
    L.append(f"  unit-seconds {m['us_ws']}: firing at tracked army "
             f"{_pct(m['fire_in_share']).strip()}, firing at something else "
             f"{_pct(m['fire_out_share']).strip()}, in range but not firing "
             f"{_pct(m['hold_share']).strip()}, walking in "
             f"{_pct(m['approach_share']).strip()}, moving away "
             f"{_pct(m['retreat_share']).strip()}, standing out of range "
             f"{_pct(m['idle_share']).strip()}")
    L.append(f"  first shot +{_f(m['t_first_shot'], 1)}s, first damage dealt "
             f"+{_f(m['t_first_dealt'], 1)}s, first damage taken "
             f"+{_f(m['t_first_taken'], 1)}s (shot lag {_f(m['shot_lag'], 1)}s; "
             f"positive = they hit first)")
    L.append(f"  formation: in weapon range per contact tick us "
             f"{_pct(m['inrange_us']).strip()} vs them "
             f"{_pct(m['inrange_them']).strip()}; peak share engaged "
             f"{_pct(m['engaged_peak']).strip()}; mean spread {_f(m['spread_us'], 1)}")
    L.append(f"  trickle: arrival spread (p90-p10) {_f(m['arrival_spread_s'], 1)}s; "
             f"engaged within 10 s of first contact "
             f"{_pct(m['arrive10_share']).strip()}; joined >10 s late "
             f"{_pct(m['late_join_share']).strip()}; never "
             f"fired {_pct(m['never_fired_share']).strip()}; largest tracked "
             f"roster {m.get('peak_us')} = {_pct(m['commit_share']).strip()} of "
             f"our army alive then")
    L.append(f"  focus: damage concentration per tick (HHI) {_f(m['focus_hhi'])} "
             f"over {_f(m['targets_per_tick'], 1)} targets/tick; "
             f"{_pct(m['dmg_conv']).strip()} of damage went into units that died")
    L.append(f"  output: dealt {m['dmg_dealt']} / took {m['dmg_taken']} hit points; "
             f"dealt vs table DPS of everyone present {_f(m['dps_eff'])}, of "
             f"those in range {_f(m['dps_eff_inrange'])}; "
             f"{_pct(m['nofire_taken_share']).strip()} of damage taken by units "
             f"not firing")
    L.append("  targets (share of our damage / share of enemy hit points): "
             + ", ".join(f"{D.short(k)} {100 * v:.0f}%/{100 * m['target_hp_share'].get(k, 0):.0f}%"
                         for k, v in m["target_share"].items()))
    L.append("  our deaths by killer: " + D.comp_str(m["killed_by"], 6)
             + " | their deaths by killer: " + D.comp_str(m["kills_by"], 6))
    if m.get("retreat_t") is not None:
        L.append(f"  retreat: half of our units moving away at +{m['retreat_t']}s "
                 f"with {_pct(m.get('alive_frac_at_retreat')).strip()} of the "
                 f"tracked force alive; {m.get('deaths_after_retreat')} deaths after")
    else:
        L.append("  retreat: never (no tick with half of our units moving away)")
    L.append("  command source: " + ", ".join(
        f"{k} {100 * v:.0f}%" for k, v in m["src_share"].items()))

    cols = f["tick_cols"]
    rows = [dict(zip(cols, x)) for x in f["ticks"]]
    if rows:
        L.append("")
        step = max(1.5, f["dur"] / 40.0)
        L.append(f"TIME TABLE (bins of {step:.1f} s; tracked rosters; dead = "
                 f"replay deaths of army units incl. untracked)")
        L.append("   +t   us them  us_hp them_hp dealt taken  fire inrng  "
                 "them_inrng  dead_us dead_them  seen(high)  phase")
        bins = defaultdict(list)
        for x in rows:
            bins[int(x["t_rel"] // step)].append(x)
        for b in sorted(bins):
            xs = bins[b]
            z = xs[-1]
            L.append(
                f"  {z['t_rel']:5.1f} {z['n_us']:3d} {z['n_them']:4d} "
                f"{z['us_hp']:6d} {z['them_hp']:7d} "
                f"{sum(x['dealt'] for x in xs):5d} {sum(x['taken'] for x in xs):5d} "
                f"{z['n_fire']:3d}/{z['n_w']:<3d} {z['n_inr']:3d}/{z['n_w']:<3d} "
                f"{z['th_inr']:5d}/{z['th_w']:<4d} "
                f"{sum(x['dead_us'] for x in xs):6d} {sum(x['dead_them'] for x in xs):8d}   "
                f"{_n(z['vis'], 3)}({_n(z['vis_high'], 2).strip()})  "
                f"{(z['phase'] or '')[:16]}")
    if units:
        L.append("")
        L.append("OUR UNITS BY TYPE (tracked): n, dead, mean seconds firing / in "
                 "range idle / walking in / away / standing, damage dealt "
                 "(nearest-attacker guess) and taken")
        agg = defaultdict(lambda: Counter())
        for u in f["units_us"]:
            d = dict(zip(f["us_cols"], u))
            a = agg[D.norm(d["type"])]
            a["n"] += 1
            a["dead"] += d["died"] is not None
            if d["tracked"]:
                a["tr"] += 1
                for k in ("fire_s", "hold_s", "approach_s", "retreat_s",
                          "idle_s", "dealt", "taken"):
                    a[k] += d[k] or 0
        for k, a in sorted(agg.items(), key=lambda kv: -kv[1]["n"]):
            n = max(a["tr"], 1)
            L.append(f"  {D.short(k):6s} n={a['n']:3d} dead={a['dead']:3d}  "
                     f"fire {a['fire_s'] / n:5.1f}  hold {a['hold_s'] / n:4.1f}  "
                     f"in {a['approach_s'] / n:4.1f}  away {a['retreat_s'] / n:4.1f}  "
                     f"stand {a['idle_s'] / n:4.1f}  dealt {a['dealt'] / n:6.0f}  "
                     f"taken {a['taken'] / n:5.0f}")
        L.append("ENEMY UNITS BY TYPE: n known, dead, tracked, damage taken")
        agg = defaultdict(lambda: Counter())
        for u in f["units_them"]:
            d = dict(zip(f["them_cols"], u))
            a = agg[D.norm(d["type"])]
            a["n"] += 1
            a["dead"] += d["died"] is not None
            a["tr"] += d["tracked"]
            a["taken"] += d["taken"] or 0
        for k, a in sorted(agg.items(), key=lambda kv: -kv[1]["n"]):
            L.append(f"  {D.short(k):6s} n={a['n']:3d} dead={a['dead']:3d} "
                     f"tracked={a['tr']:3d} taken {a['taken']:6.0f}")
    L.append("")
    L.append(f"per-unit tracks (x, y, hp, weapon cooldown, command source per "
             f"row): records/{run}/fights/{gid}_{f['fid']}.json -> 'tracks'")
    print("\n".join(L))


# ── audit ───────────────────────────────────────────────────────────────

def cmd_audit(runs: list) -> None:
    for run in runs:
        p = os.path.join(B.REC_ROOT, run, "audit.json")
        if not os.path.exists(p):
            sys.exit(f"no {p}; run: python -m mining.gamerec build {run}")
        au = json.load(open(p))
        n = len(au)
        rows, byt = Counter(), Counter()
        for a in au.values():
            rows.update(a["log"]["rows"])
            byt.update(a["log"]["bytes"])
        tot = sum(byt.values())
        print(f"== {run}: {n} games, log {tot / n / 1024:.0f} KB/game; records "
              f"{sum(a['game_bytes'] for a in au.values()) / n / 1024:.1f} KB/game (L1) "
              f"+ {sum(a['fight_bytes'] for a in au.values()) / n / 1024:.0f} KB/game (L2)")
        gaps = defaultdict(list)
        for a in au.values():
            for k, v in a["log"].get("median_gap", {}).items():
                gaps[k].append(v)
        print(f"   {'row kind':18s} {'rows/game':>9s} {'KB/game':>8s} {'share':>6s} "
              f"{'median gap s':>13s}")
        for k, b in sorted(byt.items(), key=lambda kv: -kv[1]):
            gp = sorted(gaps.get(k, []))
            print(f"   {k:18s} {rows[k] / n:9.1f} {b / n / 1024:8.1f} "
                  f"{100 * b / tot:5.1f}% "
                  + (f"{gp[len(gp) // 2]:13.1f}" if gp else f"{'':>13s}"))
        uu = sum(a["log"]["unit_rows_us"] for a in au.values())
        ut_ = sum(a["log"]["unit_rows_them"] for a in au.values())
        print(f"   unit_state content: {uu} rows of our units, {ut_} rows of "
              f"enemy units ({100 * ut_ / max(uu + ut_, 1):.0f}% enemy)")
        fights = load_table([run], "fights")
        frs = load_table([run], "fragments")
        major = [f for f in fights if f["label"] != "minor"]
        print(f"   log battle records {len(frs)} ({len(frs) / n:.1f}/game) -> "
              f"{len(fights)} fights ({len(major)} major, "
              f"{sum(1 for f in fights if not f['logged'])} with no log record)")
        lg = [f for f in major if f["logged"]]
        ts = sorted(f["time_share"] or 0 for f in lg)
        vl = sum(f["us_lost_value"] for f in fights)
        vl_logged = sum(f["us_lost_value"] for f in fights if f["logged"])
        print(f"   major fights with unit_state rows: {len(lg)} of {len(major)}; "
              f"with damage_event rows: "
              f"{sum(1 for f in lg if f['n_damage_events'])}; the log battles "
              f"span a median {100 * ts[len(ts) // 2]:.0f}% of a fight's "
              f"duration; {100 * vl_logged / max(vl, 1):.0f}% of the value we "
              f"lost fell in fights that have a log record")
        pu, put = sum(f["pos_us"] for f in fights), sum(f["pos_us_tracked"] for f in fights)
        pt, ptt = sum(f["pos_them"] for f in fights), sum(f["pos_them_tracked"] for f in fights)
        print(f"   units the replay places in combat during fights (position "
              f"samples every 10.7 s): ours {pu}, of which in the roster "
              f"{100 * put / max(pu, 1):.0f}%; theirs {pt}, in the roster "
              f"{100 * ptt / max(pt, 1):.0f}%")
        ud = sum(f["us_dead"] for f in fights)
        ut = sum(f["us_dead_tracked"] for f in fights)
        td = sum(f["them_dead"] for f in fights)
        tt = sum(f["them_dead_tracked"] for f in fights)
        da = sum(a["deaths_us"] for a in au.values())
        dt = sum(a["deaths_them"] for a in au.values())
        print(f"   army deaths (replay): ours {da}, in fights {ud}, in a "
              f"unit_state roster {ut} ({100 * ut / max(da, 1):.0f}%); theirs {dt}, "
              f"in fights {td}, in a roster {tt} ({100 * tt / max(dt, 1):.0f}%)")
        cl = [x for x in frs if x["verdict_log"] is not None
              and x["last_verdict_true"] is not None]
        W = ("WIN", "PYRRHIC_WIN")
        cw = sum(1 for x in cl if x["verdict_log"] in W)
        tw = sum(1 for x in cl if x["last_verdict_true"] in W)
        ck = sum(x["claim_them_dead"] for x in cl)
        tk = sum(x["last_them_dead"] for x in cl)
        multi = sum(1 for x in frs if (x["rosters"] or 0) > 1)
        print(f"   closed log battles {len(cl)}: log verdict WIN in {cw} "
              f"({100 * cw / max(len(cl), 1):.0f}%), same roster by replay deaths "
              f"WIN in {tw} ({100 * tw / max(len(cl), 1):.0f}%); enemy kills "
              f"claimed {ck}, confirmed by replay {tk} "
              f"({100 * tk / max(ck, 1):.0f}%)")
        print(f"   log battles spanning more than one roster: {multi} of "
              f"{len(frs)} (their verdict is for a different roster than "
              f"their prediction)")


SCHEMA_TEXT = """
LAYERED GAME RECORDS (schema 1)  -  mining/records/<RUN>/

L1  games/gNNN.json   one per game, ~15 KB; `gamerec show` prints it in 50-90 lines
  meta      map, enemy_race, difficulty, env, home, enemy_home, wall_s_est, replay
  result    outcome, win, duration,
            reason   victory | eliminated | time_limit | left_game
            cause    won | killed_early | overrun_at_home | lost_attack_then_left |
                     lost_defence_then_left | outgrown_then_left |
                     left_while_not_behind | unfinished_at_time_limit
            evidence [sentences with the numbers behind the label]
            end state of both sides (army value, workers, income, bank, bases,
            our structures left), t_army_behind, worst_fight {fid, t0, where, net}
  path      strategy [[t, to, why]], plan [[t, plan]], phase [[t, name]],
            opponent_class [[t, top, conf]], enemy_expand, scouts, defense, knobs
  build     us / them (replay): order [[t, structure, x, y]] (start times),
            first {structure or BASEn: t}, upgrades [[t, name]],
            army_at {"240": {type: n}, ...} (alive at 4/6/8/10/12/15 min),
            workers_at, units_made
  econ      rows every 60 s, columns econ_cols: workers, income, army value,
            bases, bank, supply, resources lost so far - us and them (replay)
  attacks   [{t0, t1, ended_by, army, ratio_believed, ratio_true,
              army_value_us/them, strategy, fights [fid], us_lost, them_lost}]
  fights    index: one flat row per fight (same columns as fights.csv)
  outside_fights, score (score screen), diagnose (the 19 diagnose.py flags)

L2  fights/gNNN_<fid>.json   one per fight; median ~10 KB, largest ~500 KB
  fid       id of its first log battle (b007), or xNN if the log has none
  t0, t1, dur, fragments [log battle ids merged into this fight]
  context   where (home_main|home_natural|home_exp|midfield|enemy_*), axis
            (0 = our main .. 1 = theirs), xy, kind (attack|defence|skirmish),
            aggressor, attack_index, strategy, phase,
            terrain {us_h, uphill_share, unseen_dmg_share, vis_peak},
            decisions [{t, what, mode, army}]  (cliff_guard, attack_recall)
  forces    us / them {type: n} (everything committed: every tracked unit, plus
            untracked units that died there, plus the most enemies seen at once),
            values, the whole army of both sides at that moment
  prediction fight_ratio / fight_win_p (micro_eval on the committed forces),
            log_first (the log's own first-roster prediction), launch_ratio
  result    label (won|even|lost|minor), score = ln((killed+100)/(lost+100)),
            us_lost / them_lost {type: n}, values split army/workers/structures,
            loss fractions, trade_share, wiped, the log's own verdicts and claims
  micro     see gamerec_micro.py: unit-second shares (fire_in, fire_out, hold,
            approach, retreat, idle), t_first_shot / dealt / taken, shot_lag,
            inrange_us / inrange_them, engaged_peak, arrival_spread_s,
            arrive10_share, never_fired_share, late_join_share, commit_share,
            focus_hhi, targets_per_tick, dmg_conv, dps_eff, dps_eff_inrange,
            nofire_taken_share, target_share vs target_hp_share, killed_by,
            kills_by, retreat_t, src_share, uphill_share, unseen_dmg_share
  coverage  how much of the fight the log's unit tracking saw
  ticks     one row per unit_state row (~1.6 s), columns tick_cols
  units_us / units_them   one row per unit, columns us_cols / them_cols
            (seconds in each state, damage, time and killer of death)
  tracks    t [row times], frag [log battle per row],
            us   {tag: {type, k [row index], x, y, hp, cd, src}}
            them {tag: {type, k, x, y, hp, sh}}

L3  CSV tables, one row per ...
  games.csv      game: result, cause, economy at 4/6/8/10 min for both sides,
                 timings, attack and fight totals, pooled micro (m_*), flags (h_*)
  fights.csv     fight: context, forces, prediction, result, micro, coverage
  fragments.csv  log battle: its prediction and verdict vs replay deaths
  attacks.csv    launched attack: believed vs true ratio, result
  events.csv     logged decision: army deaths 10 s before, 10 / 30 s after
  builds.csv     structure start or upgrade, both sides
  units.csv      unit in a major fight: states, damage, death, killer
"""


# ── main ────────────────────────────────────────────────────────────────

def main(argv=None) -> None:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] in ("-h", "--help"):
        print(__doc__)
        return
    cmd, args = argv[0], argv[1:]
    opts = {}
    pos = []
    i = 0
    while i < len(args):
        if args[i].startswith("--"):
            key = args[i][2:]
            if i + 1 < len(args) and not args[i + 1].startswith("--"):
                opts[key] = args[i + 1]
                i += 2
            else:
                opts[key] = True
                i += 1
        else:
            pos.append(args[i])
            i += 1
    if cmd == "build":
        cmd_build(pos, int(opts.get("workers", 0)))
    elif cmd == "show":
        cmd_show(pos[0], pos[1], int(opts.get("max-fights", 14)))
    elif cmd == "fight":
        cmd_fight(pos[0], pos[1], pos[2], units="no-units" not in opts)
    elif cmd == "audit":
        cmd_audit(pos)
    elif cmd == "schema":
        print(SCHEMA_TEXT)
    elif cmd == "stats":
        from . import gamerec_stats
        gamerec_stats.run(pos, opts)
    else:
        sys.exit(f"unknown command {cmd!r}\n{__doc__}")


if __name__ == "__main__":
    main()
