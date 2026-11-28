"""gamerec_micro — micro measures of one fight from its unit_state rows.

Input is the list of log battle records ("fragments") that make up one
fight, each with its `unit_state` rows (every ~1.6 s):

    us   = [tag, type, x, y, hp, shield, weapon_cooldown, command_source]
    them = [tag, type, x, y, hp, shield]

Every one of our weapon units is classified at every row:

    fire_in    weapon on cooldown, a tracked enemy in range
    fire_out   weapon on cooldown, no tracked enemy in range
               (shooting a structure, a worker, or an untracked unit)
    hold       weapon ready, a tracked enemy in range   <- wasted time
    approach   weapon ready, out of range, closing
    retreat    weapon ready, out of range, moving away
    idle       weapon ready, out of range, standing
    notarget   no tracked enemy it can hit is alive (not counted in shares)

Damage is read from hit-point drops between rows; a unit that vanishes
between rows counts as killed only if the replay confirms its death
(otherwise it merely left vision or the roster).
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from typing import Dict, List, Optional

from . import gamerec_data as D

RANGE_SLACK = 1.0     # unit radii + rounding, added to weapon range
MOVE_EPS = 0.5        # game units per 1.5 s that count as "moved"
MAX_DT = 3.0
SRC_CODE = {"smpc_attack": "a", "smpc_hold": "h", "smpc_kite": "k",
            "smpc_retreat": "r", "fallback": "f"}
CLASSES = ("fire_in", "fire_out", "hold", "approach", "retreat", "idle",
           "notarget")


def _pct(v, q):
    if not v:
        return None
    v = sorted(v)
    i = (len(v) - 1) * q
    lo, hi = int(math.floor(i)), int(math.ceil(i))
    return v[lo] + (v[hi] - v[lo]) * (i - lo)


def _confirmed_dead(rep_units, tag, t_lo, t_hi) -> Optional[bool]:
    """True/False from the replay, None when there is no replay."""
    if rep_units is None:
        return None
    u = rep_units.get(tag - D.TAG_OFFSET)
    if u is None or u["died"] is None:
        return False
    return t_lo - 1.0 <= u["died"] <= t_hi + 2.5


def analyse(frags: List[dict], rep_units: Optional[dict], t0: float) -> dict:
    """Return dict(micro, units_us, units_them, rows, tracks)."""
    U: Dict[int, dict] = {}
    E: Dict[int, dict] = {}
    rows_out: List[dict] = []
    tr_t: List[float] = []
    tr_frag: List[str] = []
    tr_us: Dict[int, dict] = {}
    tr_them: Dict[int, dict] = {}
    S = Counter()                  # seconds per class + misc sums
    src_cnt = Counter()
    dmg_by_ttype = Counter()
    hhi_num = hhi_den = 0.0
    n_tgt_ticks = n_tgt_sum = 0
    first_shot = first_dealt = first_taken = None
    retreat_t = None
    inr_us_num = inr_us_den = inr_th_num = inr_th_den = 0.0
    engaged_peak = 0.0
    peak_us = (0, t0)
    k_row = -1

    for f in frags:
        prev = None
        for row in f["states"]:
            k_row += 1
            t = row["t"]
            tr_t.append(t)
            tr_frag.append(f["id"])
            us = {u[0]: u for u in row["us"]}
            th = {e[0]: e for e in row["them"]}
            dt = min(max(t - prev["t"], 0.0), MAX_DT) if prev else 0.0
            them_pts = [(e[2], e[3], e[1]) for e in th.values()]

            # ── tracks and per-unit bookkeeping
            for tag, u in us.items():
                rec = U.get(tag)
                if rec is None:
                    rec = U[tag] = dict(
                        type=u[1], t_first=t, hp_first=u[4] + u[5],
                        taken=0.0, dealt=0.0, arrive=None, fired=False,
                        src=Counter(), **{c: 0.0 for c in CLASSES})
                    tr_us[tag] = dict(type=u[1], k=[], x=[], y=[], hp=[],
                                      cd=[], src=[])
                rec["t_last"], rec["hp_last"], rec["type"] = t, u[4] + u[5], u[1]
                tu = tr_us[tag]
                tu["k"].append(k_row)
                tu["x"].append(u[2])
                tu["y"].append(u[3])
                tu["hp"].append(int(u[4] + u[5]))
                tu["cd"].append(u[6])
                tu["src"].append(SRC_CODE.get(u[7], "?"))
                rec["src"][u[7]] += 1
                src_cnt[u[7]] += 1
            for tag, e in th.items():
                rec = E.get(tag)
                if rec is None:
                    rec = E[tag] = dict(type=e[1], t_first=t,
                                        hp_first=e[4] + e[5], taken=0.0,
                                        dealt=0.0)
                    tr_them[tag] = dict(type=e[1], k=[], x=[], y=[], hp=[],
                                        sh=[])
                rec["t_last"], rec["hp_last"], rec["type"] = t, e[4] + e[5], e[1]
                te = tr_them[tag]
                te["k"].append(k_row)
                te["x"].append(e[2])
                te["y"].append(e[3])
                te["hp"].append(int(e[4]))
                te["sh"].append(int(e[5]))

            # ── our units: range, class, potential damage
            n_w = n_fire = n_inr = 0
            cls_n = Counter()
            pot_all = pot_fire = 0.0
            dnear_now = {}
            for tag, u in us.items():
                typ, x, y, cd = u[1], u[2], u[3], u[6]
                dmin, etype = float("inf"), None
                for ex, ey, et in them_pts:
                    if D.dps(typ, et) <= 0:
                        continue
                    d = math.hypot(ex - x, ey - y)
                    if d < dmin:
                        dmin, etype = d, et
                dnear_now[tag] = dmin
                weapon = cd >= 0
                if not weapon:
                    if prev and tag in prev["us"]:
                        S["support"] += dt
                    continue
                inr = dmin <= D.weapon_range(typ) + RANGE_SLACK
                rec = U[tag]
                if cd > 0:
                    rec["fired"] = True
                    if first_shot is None:
                        first_shot = t
                if (cd > 0 or inr) and rec["arrive"] is None:
                    rec["arrive"] = t
                if cd > 0:
                    cls = "fire_in" if inr else "fire_out"
                elif etype is None:
                    cls = "notarget"
                elif inr:
                    cls = "hold"
                else:
                    cls = "idle"
                    p = prev["us"].get(tag) if prev else None
                    if p is not None:
                        moved = math.hypot(x - p[2], y - p[3])
                        if moved > MOVE_EPS * max(dt, 0.5) / 1.5:
                            d_prev = prev["dnear"].get(tag, float("inf"))
                            cls = "retreat" if dmin > d_prev + 0.1 else "approach"
                if etype is not None:
                    n_w += 1
                    n_fire += cd > 0
                    n_inr += (inr or cd > 0)
                cls_n[cls] += 1
                if prev and tag in prev["us"]:
                    rec[cls] += dt
                    S[cls] += dt
                    if etype is not None:
                        pot = D.dps(typ, etype) * dt
                        pot_all += pot
                        if cd > 0 or inr:
                            pot_fire += pot

            # ── enemy units in their own range of one of ours
            th_w = th_inr = 0
            us_pts = [(u[2], u[3], u[1]) for u in us.values()]
            for e in th.values():
                et = e[1]
                hit = [p for p in us_pts if D.dps(et, p[2]) > 0]
                if not hit:
                    continue
                th_w += 1
                rng = D.weapon_range(et) + RANGE_SLACK
                if any(math.hypot(px - e[2], py - e[3]) <= rng
                       for px, py, _ in hit):
                    th_inr += 1

            # ── damage both ways since the previous row
            dealt = taken = 0.0
            taken_nofire = 0.0
            kills = losses = 0
            if prev:
                drops = []
                for tag, pe in prev["them"].items():
                    hp_prev = pe[4] + pe[5]
                    ce = th.get(tag)
                    if ce is not None:
                        drop = max(0.0, hp_prev - (ce[4] + ce[5]))
                    else:
                        dead = _confirmed_dead(rep_units, tag, prev["t"], t)
                        drop = hp_prev if dead else 0.0
                        if dead:
                            kills += 1
                            E[tag]["hp_last"] = 0
                    if drop > 0:
                        drops.append(drop)
                        E[tag]["taken"] += drop
                        dmg_by_ttype[D.norm(pe[1])] += drop
                dealt = sum(drops)
                if dealt > 0:
                    hhi_num += sum(d * d for d in drops) / dealt
                    hhi_den += dealt
                    n_tgt_ticks += 1
                    n_tgt_sum += len(drops)
                    if first_dealt is None:
                        first_dealt = t
                for tag, pu in prev["us"].items():
                    hp_prev = pu[4] + pu[5]
                    cu = us.get(tag)
                    if cu is not None:
                        drop = max(0.0, hp_prev - (cu[4] + cu[5]))
                    else:
                        dead = _confirmed_dead(rep_units, tag, prev["t"], t)
                        drop = hp_prev if dead else 0.0
                        if dead:
                            losses += 1
                            U[tag]["hp_last"] = 0
                    if drop > 0:
                        U[tag]["taken"] += drop
                        taken += drop
                        if pu[6] == 0 and (cu is None or cu[6] == 0):
                            taken_nofire += drop
                if taken > 0 and first_taken is None:
                    first_taken = t
            S["dealt"] += dealt
            S["taken"] += taken
            S["taken_nofire"] += taken_nofire
            S["pot_all"] += pot_all
            S["pot_fire"] += pot_fire

            contact = (n_inr > 0 or th_inr > 0 or dealt > 0 or taken > 0)
            if contact and n_w:
                inr_us_num += n_inr
                inr_us_den += n_w
                engaged_peak = max(engaged_peak, n_inr / n_w)
            if contact and th_w:
                inr_th_num += th_inr
                inr_th_den += th_w
            if len(us) > peak_us[0]:
                peak_us = (len(us), t)
            n_all_w = sum(cls_n.values())
            if (retreat_t is None and n_all_w >= 3
                    and cls_n["retreat"] >= 0.5 * n_all_w):
                retreat_t = t

            rows_out.append(dict(
                t=t, frag=f["id"], n_us=len(us), n_them=len(th),
                us_hp=int(sum(u[4] + u[5] for u in us.values())),
                them_hp=int(sum(e[4] + e[5] for e in th.values())),
                dealt=int(dealt), taken=int(taken), kills=kills,
                losses=losses, n_w=n_w, n_fire=n_fire, n_inr=n_inr,
                th_w=th_w, th_inr=th_inr,
                cls={c: cls_n[c] for c in CLASSES if cls_n[c]}))
            prev = dict(t=t, us=us, them=th, dnear=dnear_now)

        # heuristic "who shot whom" rows from the log (nearest attacker)
        for ev in f["dmg"]:
            a = ev["atk"]
            if a in U:
                U[a]["dealt"] += ev["dmg"]
            elif a in E:
                E[a]["dealt"] += ev["dmg"]

    # ── fight-level summary
    ws = sum(S[c] for c in CLASSES if c != "notarget")
    sh = (lambda c: round(S[c] / ws, 3) if ws > 0 else None)
    weapon_units = [r for r in U.values()
                    if sum(r[c] for c in CLASSES) > 0 or r["fired"]]
    arrive = [r["arrive"] - t0 for r in weapon_units if r["arrive"] is not None]
    arrive10 = (sum(1 for a in arrive if a - min(arrive) <= 10.0)
                / len(weapon_units)) if arrive else None
    t_first_seen = min((r["t_first"] for r in U.values()), default=t0)
    late = [r for r in U.values() if r["t_first"] - t_first_seen > 10.0]
    dealt_tot, taken_tot = S["dealt"], S["taken"]
    hp_pool = Counter()
    for r in E.values():
        hp_pool[D.norm(r["type"])] += r["hp_first"]
    hp_tot = sum(hp_pool.values())
    micro = dict(
        rows=len(rows_out),
        us_ws=round(ws, 1), notarget_s=round(S["notarget"], 1),
        fire_share=(round((S["fire_in"] + S["fire_out"]) / ws, 3)
                    if ws > 0 else None),
        fire_in_share=sh("fire_in"), fire_out_share=sh("fire_out"),
        hold_share=sh("hold"), approach_share=sh("approach"),
        retreat_share=sh("retreat"), idle_share=sh("idle"),
        t_first_shot=None if first_shot is None else round(first_shot - t0, 1),
        t_first_dealt=None if first_dealt is None else round(first_dealt - t0, 1),
        t_first_taken=None if first_taken is None else round(first_taken - t0, 1),
        shot_lag=(round(first_shot - first_taken, 1)
                  if first_shot is not None and first_taken is not None
                  else None),
        inrange_us=(round(inr_us_num / inr_us_den, 3) if inr_us_den else None),
        inrange_them=(round(inr_th_num / inr_th_den, 3) if inr_th_den else None),
        engaged_peak=round(engaged_peak, 3),
        arrival_spread_s=(round(_pct(arrive, 0.9) - _pct(arrive, 0.1), 1)
                          if len(arrive) >= 4 else None),
        arrive10_share=None if arrive10 is None else round(arrive10, 3),
        never_fired_share=(round(sum(1 for r in weapon_units if not r["fired"])
                                 / len(weapon_units), 3)
                           if weapon_units else None),
        late_join_share=(round(len(late) / len(U), 3) if U else None),
        focus_hhi=(round(hhi_num / hhi_den, 3) if hhi_den > 0 else None),
        targets_per_tick=(round(n_tgt_sum / n_tgt_ticks, 2)
                          if n_tgt_ticks else None),
        dmg_dealt=int(dealt_tot), dmg_taken=int(taken_tot),
        dps_eff=(round(dealt_tot / S["pot_all"], 3)
                 if S["pot_all"] > 0 else None),
        dps_eff_inrange=(round(dealt_tot / S["pot_fire"], 3)
                         if S["pot_fire"] > 0 else None),
        nofire_taken_share=(round(S["taken_nofire"] / taken_tot, 3)
                            if taken_tot > 0 else None),
        target_share={k: round(v / dealt_tot, 3)
                      for k, v in dmg_by_ttype.most_common(6)}
        if dealt_tot > 0 else {},
        target_hp_share={k: round(v / hp_tot, 3)
                         for k, v in hp_pool.most_common(6)}
        if hp_tot > 0 else {},
        retreat_t=None if retreat_t is None else round(retreat_t - t0, 1),
        secs={c: round(S[c], 1) for c in CLASSES},
        pot_all=int(S["pot_all"]), pot_fire=int(S["pot_fire"]),
        src_share={k: round(v / max(sum(src_cnt.values()), 1), 3)
                   for k, v in src_cnt.most_common()},
    )
    return dict(micro=micro, U=U, E=E, rows=rows_out,
                tracks=dict(t=tr_t, frag=tr_frag, us=tr_us, them=tr_them),
                retreat_abs=retreat_t, peak_us=peak_us)
