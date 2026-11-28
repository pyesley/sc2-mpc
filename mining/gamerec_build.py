"""gamerec_build — one game's JSONL log + replay -> layered records.

    L1  game record     records/<RUN>/games/gNNN.json
    L2  fight records   records/<RUN>/fights/gNNN_<fid>.json
    L3  table rows      returned to the caller (games / fights / builds /
                        fragments / units CSV files)

Two sources are joined: the bot log (what the bot saw and decided) and
the replay (what happened: every unit of both sides with birth, death,
position and killer). A bot unit tag is the replay unit id + 2**32.

A FIGHT is a cluster, in time and space, of the log's battle records
("fragments": fixed rosters, closed as soon as one roster is gone) and
of the replay's combat deaths. Its id is the id of its first fragment
(`b007`), or `xNN` when the log has no battle record for it at all.
"""

from __future__ import annotations

import glob
import json
import math
import os
from collections import Counter, defaultdict
from typing import Dict, List, Optional

from . import diagnose as DG
from . import gamerec_data as D
from . import gamerec_micro as M
from . import gamerec_replay as R
from . import micro_eval

ROOT = os.path.dirname(os.path.abspath(__file__))
LOG_ROOT = DG.LOG_ROOT
REPLAY_ROOT = os.path.join(ROOT, "replays")
REC_ROOT = os.path.join(ROOT, "records")

GAP_S = DG.FIGHT_GAP_S          # 12 s   same merge rule as diagnose.py
JOIN_DIST = DG.FIGHT_JOIN_DIST  # 25
BASE_R = DG.HOME_RADIUS         # 25
MINOR_VALUE = 300               # fights destroying less are "minor"
STRAY_VALUE = 150               # unlogged clusters below this are folded
SMOOTH = 100.0                  # resources added to both sides of a trade
ECON_STEP = 60
ARMY_MARKS = (240, 360, 480, 600, 720, 900)
TIME_LIMIT_S = 1195.0
SCHEMA = 1


def paths(run: str, gid: str):
    log = os.path.join(LOG_ROOT, run, f"{gid}.jsonl")
    rp = sorted(glob.glob(os.path.join(REPLAY_ROOT, run, f"{gid}_*.SC2Replay")))
    return log, (rp[0] if rp else None)


def game_ids(run: str) -> List[str]:
    return [os.path.basename(f)[:-6] for f in sorted(glob.glob(
        os.path.join(LOG_ROOT, run, "g[0-9][0-9][0-9].jsonl")))]


def _dist(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


def _r(x, n=2):
    return None if x is None else round(x, n)


# ── the log's battle records ────────────────────────────────────────────

def _fragments(g) -> List[dict]:
    starts = {e["battle_id"]: e for e in g.by["battle_start"]}
    ends = {e["battle_id"]: e for e in g.by["battle_end"]}
    ticks, states, dmg = defaultdict(list), defaultdict(list), defaultdict(list)
    for e in g.by["battle_tick"]:
        ticks[e["battle_id"]].append(e)
    for e in g.by["unit_state"]:
        states[e["battle_id"]].append(e)
    for e in g.by["damage_event"]:
        dmg[e["battle_id"]].append(e)
    out = []
    for bid, s in starts.items():
        e = ends.get(bid)
        t1 = e["t"] if e else max([s["t"]] + [x["t"] for x in ticks[bid]]
                                  + [x["t"] for x in states[bid]])
        out.append(dict(id=bid, t0=s["t"], t1=t1, start=s, end=e,
                        ticks=ticks[bid], states=states[bid], dmg=dmg[bid]))
    out.sort(key=lambda f: f["t0"])
    return out


def _segments(f: dict) -> List[dict]:
    """A log battle keeps one id while the engagement logger underneath
    closes and reopens with a new roster. Split its unit_state rows into
    those rosters: a new one starts when a tag appears that the current
    roster did not start with."""
    segs = []
    cur = None
    for row in f["states"]:
        us = {u[0] for u in row["us"]}
        th = {u[0] for u in row["them"]}
        if not us and not th:
            continue
        if cur is None or not (us <= cur["us"] and th <= cur["them"]):
            cur = dict(t0=row["t"], t1=row["t"], us=set(us), them=set(th))
            segs.append(cur)
        cur["t1"] = row["t"]
    return segs


def _roster_truth(seg: dict, t_end: float, rep: dict):
    def dead(tags):
        n = 0
        for tag in tags:
            u = rep["units"].get(tag - D.TAG_OFFSET)
            if u and u["died"] is not None and \
                    seg["t0"] - 1 <= u["died"] <= t_end + 2.5:
                n += 1
        return n
    nu, nt = len(seg["us"]), len(seg["them"])
    ud, td = dead(seg["us"]), dead(seg["them"])
    ul, tl = ud / max(nu, 1), td / max(nt, 1)
    # same rule as battle_tracker._verdict, with replay deaths
    if td == nt and ud == nu:
        v = "TRADE"
    elif td == nt:
        v = "WIN" if ul < 0.5 else "PYRRHIC_WIN"
    elif ud == nu:
        v = "LOSS"
    elif ul < 0.2 and tl < 0.2:
        v = "DISENGAGE"
    elif ul > tl + 0.2:
        v = "PYRRHIC_LOSS"
    elif tl > ul + 0.2:
        v = "PYRRHIC_WIN"
    else:
        v = "TRADE"
    return nu, nt, ud, td, v


def _fragment_truth(f: dict, rep: Optional[dict]) -> dict:
    """What a log battle record claims vs what the replay says about the
    same rosters (the log counts a unit that left vision as killed).

    The prediction in battle_start belongs to the FIRST roster; the
    verdict and kill counts in battle_end belong to the LAST one."""
    s, e = f["start"], f["end"]
    segs = _segments(f)
    row = dict(bid=f["id"], t0=f["t0"], dur=round(f["t1"] - f["t0"], 1),
               rosters=len(segs),
               pred_ratio=s.get("pred_ratio"), pred_win_p=s.get("pred_win_p"),
               pred_verdict=s.get("pred_verdict"),
               verdict_log=e["verdict"] if e else None,
               claim_us_dead=sum(e["us_killed"].values()) if e else None,
               claim_them_dead=sum(e["them_killed"].values()) if e else None,
               first_n_us=None, first_n_them=None, first_us_dead=None,
               first_them_dead=None, first_verdict_true=None,
               last_n_us=None, last_n_them=None, last_us_dead=None,
               last_them_dead=None, last_verdict_true=None)
    if rep is None or not segs:
        return row
    first, last = segs[0], segs[-1]
    t_first_end = segs[1]["t0"] if len(segs) > 1 else f["t1"]
    (row["first_n_us"], row["first_n_them"], row["first_us_dead"],
     row["first_them_dead"], row["first_verdict_true"]) = _roster_truth(
        first, t_first_end, rep)
    (row["last_n_us"], row["last_n_them"], row["last_us_dead"],
     row["last_them_dead"], row["last_verdict_true"]) = _roster_truth(
        last, f["t1"], rep)
    return row


# ── fight segmentation ──────────────────────────────────────────────────

def _cluster(frags: List[dict], deaths: List[dict]) -> List[dict]:
    """Group fragments and replay deaths into fights (<= GAP_S apart in
    time and <= JOIN_DIST apart in space)."""
    items = []
    for f in frags:
        xy0 = f["start"].get("xy")
        items.append((f["t0"], 0, "F", f, xy0))
        for tk in f["ticks"]:
            items.append((tk["t"], 1, "T", f, tk.get("us_xy") or xy0))
    for d in deaths:
        items.append((d["t"], 2, "D", d, (d["x"], d["y"])))
    items.sort(key=lambda it: (it[0], it[1]))
    fights: List[dict] = []
    of_frag: Dict[str, dict] = {}
    for t, _, kind, obj, xy in items:
        if kind == "T":
            F = of_frag[obj["id"]]
        else:
            F, best = None, 1e9
            for c in reversed(fights):
                if t - c["t1"] > GAP_S:
                    continue
                d = (min(_dist(xy, p) for p in c["pts"][-8:])
                     if xy and c["pts"] else 0.0)
                if d <= JOIN_DIST and d < best:
                    F, best = c, d
            if F is None:
                F = dict(t0=t, t1=t, pts=[], frags=[], deaths=[])
                fights.append(F)
            if kind == "F":
                of_frag[obj["id"]] = F
                F["frags"].append(obj)
                F["t1"] = max(F["t1"], obj["t1"])
            else:
                F["deaths"].append(obj)
        F["t1"] = max(F["t1"], t)
        if xy:
            F["pts"].append(xy)
    return fights


# ── helpers on the replay ───────────────────────────────────────────────

class Ctx:
    """Per-game lookups shared by the fight and game builders."""

    def __init__(self, g, rep):
        self.g, self.rep = g, rep
        self.T = g.T if g.complete else max(
            (e.get("t", 0) for e in g.ev), default=0.0)
        self.our_th = R.townhalls(rep, R.US) if rep else []
        self.their_th = R.townhalls(rep, R.THEM) if rep else []
        if not self.our_th and g.home:
            self.our_th = [dict(t0=0, done=0, died=None,
                                x=g.home[0], y=g.home[1])]
        self.home = ((self.our_th[0]["x"], self.our_th[0]["y"])
                     if self.our_th else None)
        self.enemy_home = ((self.their_th[0]["x"], self.their_th[0]["y"])
                           if self.their_th else None)
        self.launches = g.by.get("attack_launch", [])
        self.windows = self._attack_windows()
        self.strategy_rows = g.by.get("strategy", [])

    def _attack_windows(self):
        g = self.g
        out = []
        ls = self.launches
        for i, L in enumerate(ls):
            t0 = L["t"]
            cands = [(r["t"], "recall") for r in g.by.get("attack_recall", [])
                     if r["t"] > t0]
            cands += [(c["t"], "cliff_pullout")
                      for c in g.by.get("cliff_guard", [])
                      if c.get("mode") == "pullout" and c["t"] > t0]
            if i + 1 < len(ls):
                cands.append((ls[i + 1]["t"], "relaunch"))
            cands.append((self.T, "game_end"))
            t1, how = min(cands)
            out.append((t0, t1, how))
        return out

    def bases(self, pid, t, done_only=True):
        ths = self.our_th if pid == R.US else self.their_th
        n = 0
        for b in ths:
            start = b["done"] if done_only else b["t0"]
            if start is None or start > t:
                continue
            if b["died"] is not None and b["died"] <= t:
                continue
            n += 1
        return n

    def where(self, xy, t):
        """('home_main'|'home_natural'|'home_exp'|'enemy_main'|
        'enemy_natural'|'enemy_exp'|'midfield', axis) where axis runs
        0.0 at our main to 1.0 at the enemy main."""
        if not xy:
            return "unknown", None

        def nearest(ths):
            best, bi = 1e9, None
            for i, b in enumerate(ths):
                if b["t0"] > t or (b["died"] is not None and b["died"] <= t):
                    continue
                d = _dist(xy, (b["x"], b["y"]))
                if d < best:
                    best, bi = d, i
            return best, bi
        dh, ih = nearest(self.our_th)
        de, ie = nearest(self.their_th)
        axis = None
        if self.home and self.enemy_home:
            hx, hy = self.home
            ex, ey = self.enemy_home
            L2 = (ex - hx) ** 2 + (ey - hy) ** 2
            if L2 > 0:
                axis = round(((xy[0] - hx) * (ex - hx)
                              + (xy[1] - hy) * (ey - hy)) / L2, 2)
        names = ("main", "natural", "exp")
        if dh <= BASE_R and dh <= de:
            return "home_" + names[min(ih, 2)], axis
        if de <= BASE_R:
            return "enemy_" + names[min(ie, 2)], axis
        return "midfield", axis

    def attack_at(self, t):
        for i, (t0, t1, how) in enumerate(self.windows):
            if t0 <= t <= t1 + 20:
                return i
        return None

    def strategy_at(self, t):
        cur = None
        for e in self.strategy_rows:
            if e["t"] <= t:
                cur = e["to"]
        return cur

    def truth_ratio(self, t):
        """Lanchester ratio from the same evaluator the bot uses, fed
        with every army unit actually alive on both sides at time t."""
        if not self.rep:
            return None
        us = R.alive_count(self.rep, R.US, t)
        th = R.alive_count(self.rep, R.THEM, t)
        return _eval(us, th)


def _eval(us: dict, them: dict):
    un = [k for k, n in us.items() for _ in range(n)]
    tn = [k for k, n in them.items() for _ in range(n)]
    try:
        ev = micro_eval.evaluate(un, tn)
    except Exception:
        return None
    if ev.strength_them <= 0 or ev.strength_us <= 0:
        return None
    return round(ev.ratio, 2)


# ── one fight ───────────────────────────────────────────────────────────

TICK_COLS = ["t_rel", "frag", "n_us", "n_them", "us_hp", "them_hp", "dealt",
             "taken", "kills", "losses", "n_w", "n_fire", "n_inr", "th_w",
             "th_inr", "phase", "vis", "vis_high", "us_x", "us_y",
             "them_x", "them_y", "dead_us", "dead_them"]
US_COLS = ["tag", "type", "tracked", "t_first", "t_last", "hp_first",
           "hp_last", "died", "killer", "dealt", "taken", "fire_s", "hold_s",
           "approach_s", "retreat_s", "idle_s", "arrive", "src"]
THEM_COLS = ["tag", "type", "tracked", "t_first", "t_last", "hp_first",
             "hp_last", "died", "killer", "dealt", "taken"]


def _make_fight(fid: str, F: dict, cx: Ctx, run: str, gid: str) -> dict:
    g, rep = cx.g, cx.rep
    frags, deaths = F["frags"], F["deaths"]
    t0 = min([f["t0"] for f in frags] + [d["t"] for d in deaths])
    t1 = max([f["t1"] for f in frags] + [d["t"] for d in deaths])
    dur = round(t1 - t0, 1)
    if frags and frags[0]["start"].get("xy"):
        xy = frags[0]["start"]["xy"]
    else:
        xy = [round(sum(p[0] for p in F["pts"]) / len(F["pts"]), 1),
              round(sum(p[1] for p in F["pts"]) / len(F["pts"]), 1)]
    where, axis = cx.where(xy, t0)

    mic = M.analyse(frags, rep["units"] if rep else None, t0)
    U, E, micro = mic["U"], mic["E"], mic["micro"]

    # ── deaths (replay) by side and category
    def side(pid, c):
        return [d for d in deaths if d["pid"] == pid and d["cat"] in c]
    us_a, th_a = side(R.US, "A"), side(R.THEM, "A")
    us_w, th_w = side(R.US, "W"), side(R.THEM, "W")
    us_s, th_s = side(R.US, "S"), side(R.THEM, "S")
    val = lambda ds: int(sum(d["value"] for d in ds))
    tag_of = lambda d: d["uid"] + D.TAG_OFFSET

    # ── forces committed
    us_types = Counter(D.norm(r["type"]) for r in U.values())
    for d in us_a:
        if tag_of(d) not in U:
            us_types[d["type"]] += 1
    th_types = Counter(D.norm(r["type"]) for r in E.values()
                       if D.cat(r["type"]) == "A")
    for d in th_a:
        if tag_of(d) not in E:
            th_types[d["type"]] += 1
    ticks_all = [tk for f in frags for tk in f["ticks"]]
    vis_peak, vis_comp = 0, {}
    for tk in ticks_all:
        if tk.get("vis", 0) > vis_peak:
            vis_peak, vis_comp = tk["vis"], tk.get("vis_comp", {})
    for k, n in vis_comp.items():
        k = D.norm(k)
        if D.cat(k) == "A":
            th_types[k] = max(th_types[k], n)
    us_types = {k: v for k, v in us_types.items() if v > 0}
    th_types = {k: v for k, v in th_types.items() if v > 0}
    n_us, n_them = sum(us_types.values()), sum(th_types.values())
    army_total = g.at(t0, "army") or 0
    su = R.stat_at(rep["stats"][R.US], t0) if rep else None
    st = R.stat_at(rep["stats"][R.THEM], t0) if rep else None
    us_value = sum(D.value(k) * n for k, n in us_types.items())
    th_value = sum(D.value(k) * n for k, n in th_types.items())

    # ── context
    atk = cx.attack_at(t0)
    strat = cx.strategy_at(t0)
    if where.startswith("home"):
        kind = "defence"
    elif atk is not None:
        kind = "attack"
    else:
        kind = "skirmish"
    aggressor = ("them" if where.startswith("home") else
                 "us" if where.startswith("enemy") or atk is not None
                 else "unclear")
    dmg_us = sum(tk["dmg_to_us"] for tk in ticks_all)
    up = [tk for tk in ticks_all if tk.get("vis", 0) > 0]
    terrain = dict(
        us_h=_r(sum(tk["us_h"] for tk in ticks_all if "us_h" in tk)
                / max(sum(1 for tk in ticks_all if "us_h" in tk), 1), 1)
        if ticks_all else None,
        uphill_share=_r(sum(1 for tk in up if tk["vis_high"] * 2 >= tk["vis"])
                        / len(up), 2) if up else None,
        unseen_dmg_share=_r(sum(tk["dmg_to_us"] for tk in ticks_all
                                if tk.get("unseen")) / dmg_us, 2)
        if dmg_us > 0 else None,
        vis_peak=vis_peak)
    decisions = [dict(t=_r(e["t"] - t0, 1), what=e["kind"],
                      mode=e.get("mode"), army=e.get("army"))
                 for k in ("attack_recall", "cliff_guard")
                 for e in g.by.get(k, []) if t0 - 2 <= e["t"] <= t1 + 2]

    # ── prediction
    s0 = frags[0]["start"] if frags else {}
    ratio = _eval(us_types, th_types)
    pred = dict(
        fight_ratio=ratio,
        fight_win_p=(_r(1 / (1 + math.exp(-2.5 * math.log(max(ratio, 1e-3)))), 2)
                     if ratio else None),
        log_first=dict(ratio=s0.get("pred_ratio"), win_p=s0.get("pred_win_p"),
                       verdict=s0.get("pred_verdict")) if s0 else None,
        launch_ratio=(cx.launches[atk]["ratio"] if atk is not None else None))

    # ── result
    ul, tl = val(us_a) + val(us_w) + val(us_s), val(th_a) + val(th_w) + val(th_s)
    score = math.log((tl + SMOOTH) / (ul + SMOOTH))
    if ul + tl < MINOR_VALUE:
        label = "minor"
    elif score > 0.4:
        label = "won"
    elif score < -0.4:
        label = "lost"
    else:
        label = "even"
    tot_a = val(us_a) + val(th_a)
    result = dict(
        label=label, score=_r(score, 2),
        score_army=_r(math.log((val(th_a) + SMOOTH) / (val(us_a) + SMOOTH)), 2),
        us_lost=dict(Counter(d["type"] for d in us_a + us_w + us_s)),
        them_lost=dict(Counter(d["type"] for d in th_a + th_w + th_s)),
        us_lost_value=ul, them_lost_value=tl,
        us_lost_army=val(us_a), them_lost_army=val(th_a),
        us_lost_workers=len(us_w), them_lost_workers=len(th_w),
        us_lost_structs=len(us_s), them_lost_structs=len(th_s),
        us_dead=len(us_a), them_dead=len(th_a),
        us_loss_frac=_r(len(us_a) / n_us, 2) if n_us else None,
        them_loss_frac=_r(len(th_a) / n_them, 2) if n_them else None,
        trade_share=_r(val(th_a) / tot_a, 2) if tot_a >= 100 else None,
        wiped=bool(n_us >= 6 and len(us_a) >= 0.6 * n_us),
        log_verdicts=[f["end"]["verdict"] if f["end"] else "OPEN"
                      for f in frags],
        log_claim_them_dead=sum(sum(f["end"]["them_killed"].values())
                                for f in frags if f["end"]),
        log_claim_us_dead=sum(sum(f["end"]["us_killed"].values())
                              for f in frags if f["end"]))

    # ── micro measures that need the replay
    th_dead_tags = {tag_of(d) for d in th_a}
    taken_e = sum(r["taken"] for r in E.values())
    micro["dmg_conv"] = (_r(sum(r["taken"] for tag, r in E.items()
                               if tag in th_dead_tags) / taken_e, 3)
                         if taken_e > 0 else None)
    micro["killed_by"] = dict(Counter(
        d["killer_type"] or "?" for d in us_a).most_common(6))
    micro["kills_by"] = dict(Counter(
        d["killer_type"] or "?" for d in th_a).most_common(6))
    ra = mic["retreat_abs"]
    if ra is not None:
        alive = sum(1 for r in U.values() if r["t_first"] <= ra <= r["t_last"])
        micro["alive_frac_at_retreat"] = _r(alive / max(len(U), 1), 2)
        micro["deaths_after_retreat"] = sum(1 for d in us_a if d["t"] > ra)
    # share of our whole army (replay count) in the tracked roster at
    # the moment the roster was largest
    pk_n, pk_t = mic["peak_us"]
    micro["peak_us"] = pk_n
    if rep and pk_n:
        alive = sum(R.alive_count(rep, R.US, pk_t).values())
        micro["commit_share"] = _r(min(1.0, pk_n / max(alive, 1)), 2)
    else:
        micro["commit_share"] = None
    sp = [tk["us_spread"] for tk in ticks_all]
    micro["spread_us"] = _r(sum(sp) / len(sp), 1) if sp else None
    micro.update({k: terrain[k] for k in ("uphill_share", "unseen_dmg_share")})

    # ── coverage of the log's unit tracking
    frag_time = sum(f["t1"] - f["t0"] for f in frags)
    pos_n = pos_tr = pos_tn = pos_ttr = 0
    if rep:
        for pt, plist in rep["pos"]:
            if not (t0 <= pt <= t1):
                continue
            for uid, px, py in plist:
                u = rep["units"][uid]
                if D.cat(R.type_at(u, pt)) != "A":
                    continue
                if min(_dist((px, py), p) for p in F["pts"][-200:] or [xy]) > 20:
                    continue
                tag = uid + D.TAG_OFFSET
                if u["pid"] == R.US:
                    pos_n += 1
                    pos_tr += tag in U
                else:
                    pos_tn += 1
                    pos_ttr += tag in E
    coverage = dict(
        logged=bool(frags), fragments=len(frags), rows=micro["rows"],
        time_share=_r(min(1.0, frag_time / dur), 2) if dur > 0 else
        (1.0 if frags else 0.0),
        us_dead=len(us_a), us_dead_tracked=sum(1 for d in us_a if tag_of(d) in U),
        them_dead=len(th_a),
        them_dead_tracked=sum(1 for d in th_a if tag_of(d) in E),
        damage_events=sum(len(f["dmg"]) for f in frags),
        replay_pos_us=pos_n, replay_pos_us_tracked=pos_tr,
        replay_pos_them=pos_tn, replay_pos_them_tracked=pos_ttr)

    # ── per-row table
    tick_at = {(f["id"], tk["t"]): tk for f in frags for tk in f["ticks"]}
    ticks, last_t = [], t0 - 1e-6
    for r in mic["rows"]:
        tk = tick_at.get((r["frag"], r["t"]), {})
        du = sum(1 for d in us_a if last_t < d["t"] <= r["t"])
        dt_ = sum(1 for d in th_a if last_t < d["t"] <= r["t"])
        last_t = r["t"]
        uxy, txy = tk.get("us_xy") or [None, None], tk.get("them_xy") or [None, None]
        ticks.append([_r(r["t"] - t0, 1), r["frag"], r["n_us"], r["n_them"],
                      r["us_hp"], r["them_hp"], r["dealt"], r["taken"],
                      r["kills"], r["losses"], r["n_w"], r["n_fire"],
                      r["n_inr"], r["th_w"], r["th_inr"], tk.get("phase"),
                      tk.get("vis"), tk.get("vis_high"), uxy[0], uxy[1],
                      txy[0], txy[1], du, dt_])

    # ── per-unit table
    death_of = {tag_of(d): d for d in deaths}

    def died(tag):
        d = death_of.get(tag)
        return (_r(d["t"] - t0, 1), d["killer_type"]) if d else (None, None)
    units_us, units_them = [], []
    for tag, r in U.items():
        dt_, kl = died(tag)
        src = r["src"].most_common(1)[0][0] if r["src"] else None
        units_us.append([tag, r["type"], 1, _r(r["t_first"] - t0, 1),
                         _r(r["t_last"] - t0, 1), int(r["hp_first"]),
                         int(r["hp_last"]), dt_, kl, int(r["dealt"]),
                         int(r["taken"]), _r(r["fire_in"] + r["fire_out"], 1),
                         _r(r["hold"], 1), _r(r["approach"], 1),
                         _r(r["retreat"], 1), _r(r["idle"], 1),
                         _r(r["arrive"] - t0, 1) if r["arrive"] is not None
                         else None, src])
    for d in us_a + us_w:
        if tag_of(d) not in U:
            units_us.append([tag_of(d), d["type"], 0, None, None, None, None,
                             _r(d["t"] - t0, 1), d["killer_type"], None, None,
                             None, None, None, None, None, None, None])
    for tag, r in E.items():
        dt_, kl = died(tag)
        units_them.append([tag, r["type"], 1, _r(r["t_first"] - t0, 1),
                           _r(r["t_last"] - t0, 1), int(r["hp_first"]),
                           int(r["hp_last"]), dt_, kl, int(r["dealt"]),
                           int(r["taken"])])
    for d in th_a + th_w:
        if tag_of(d) not in E:
            units_them.append([tag_of(d), d["type"], 0, None, None, None,
                               None, _r(d["t"] - t0, 1), d["killer_type"],
                               None, None])

    rec = dict(
        schema=SCHEMA, run=run, gid=gid, fid=fid,
        t0=_r(t0, 1), t1=_r(t1, 1), dur=dur,
        fragments=[f["id"] for f in frags],
        context=dict(where=where, axis=axis, xy=xy, kind=kind,
                     aggressor=aggressor, attack_index=atk, strategy=strat,
                     phase=g.at(t0, "phase"), terrain=terrain,
                     decisions=decisions),
        forces=dict(us=us_types, them=th_types, n_us=n_us, n_them=n_them,
                    us_value=us_value, them_value=th_value,
                    army_count_bot=army_total,
                    army_value_us=su["army"] if su else None,
                    army_value_them=st["army"] if st else None,
                    them_seen_peak=vis_peak),
        prediction=pred, result=result, micro=micro, coverage=coverage,
        tick_cols=TICK_COLS, ticks=ticks,
        us_cols=US_COLS, units_us=units_us,
        them_cols=THEM_COLS, units_them=units_them,
        tracks=mic["tracks"])
    return rec


def fight_index_row(f: dict) -> dict:
    """The flat summary of a fight used in the game record's index and
    in fights.csv."""
    c, fo, p, r, m, cv = (f["context"], f["forces"], f["prediction"],
                          f["result"], f["micro"], f["coverage"])
    row = dict(
        fid=f["fid"], t0=f["t0"], dur=f["dur"], where=c["where"],
        axis=c["axis"], kind=c["kind"], strategy=c["strategy"],
        n_us=fo["n_us"], n_them=fo["n_them"],
        us_value=fo["us_value"], them_value=fo["them_value"],
        us_comp=D.comp_str(fo["us"], 4), them_comp=D.comp_str(fo["them"], 4),
        ratio=p["fight_ratio"], win_p=p["fight_win_p"],
        log_ratio=(p["log_first"] or {}).get("ratio"),
        launch_ratio=p["launch_ratio"],
        label=r["label"], score=r["score"], score_army=r["score_army"],
        us_lost_value=r["us_lost_value"], them_lost_value=r["them_lost_value"],
        us_lost_army=r["us_lost_army"], them_lost_army=r["them_lost_army"],
        us_dead=r["us_dead"], them_dead=r["them_dead"],
        us_lost_workers=r["us_lost_workers"],
        us_lost_structs=r["us_lost_structs"],
        them_lost_workers=r["them_lost_workers"],
        them_lost_structs=r["them_lost_structs"],
        us_loss_frac=r["us_loss_frac"], them_loss_frac=r["them_loss_frac"],
        trade_share=r["trade_share"], wiped=int(r["wiped"]),
        logged=int(cv["logged"]), fragments=cv["fragments"],
        time_share=cv["time_share"],
        us_dead_tracked=cv["us_dead_tracked"],
        them_dead_tracked=cv["them_dead_tracked"],
        uphill_share=c["terrain"]["uphill_share"],
        unseen_dmg_share=c["terrain"]["unseen_dmg_share"],
        them_seen_peak=fo["them_seen_peak"],
        pos_us=cv["replay_pos_us"], pos_us_tracked=cv["replay_pos_us_tracked"],
        pos_them=cv["replay_pos_them"],
        pos_them_tracked=cv["replay_pos_them_tracked"],
        n_damage_events=cv.get("damage_events", 0),
        cliff_charge=int(any(d["what"] == "cliff_guard" and d["mode"] == "charge"
                             for d in c["decisions"])),
        cliff_pullout=int(any(d["what"] == "cliff_guard"
                              and d["mode"] == "pullout"
                              for d in c["decisions"])),
        recalled=int(any(d["what"] == "attack_recall" for d in c["decisions"])))
    for k in ("us_ws", "fire_share", "fire_in_share", "fire_out_share",
              "hold_share", "approach_share", "retreat_share", "idle_share",
              "t_first_shot", "t_first_taken", "shot_lag", "inrange_us",
              "inrange_them", "engaged_peak", "arrival_spread_s",
              "never_fired_share", "late_join_share", "focus_hhi",
              "targets_per_tick", "dmg_dealt", "dmg_taken", "dmg_conv",
              "dps_eff", "dps_eff_inrange", "nofire_taken_share", "retreat_t",
              "commit_share", "spread_us", "arrive10_share", "peak_us"):
        row[k] = m.get(k)
    return row


# ── build order, economy, strategy path ─────────────────────────────────

FIRST_OF = ("BARRACKS", "REFINERY", "FACTORY", "STARPORT", "ENGINEERINGBAY",
            "ARMORY", "BUNKER", "MISSILETURRET",
            "GATEWAY", "CYBERNETICSCORE", "ROBOTICSFACILITY", "STARGATE",
            "TWILIGHTCOUNCIL", "FORGE", "PHOTONCANNON", "DARKSHRINE",
            "TEMPLARARCHIVE", "ROBOTICSBAY", "FLEETBEACON",
            "SPAWNINGPOOL", "ROACHWARREN", "BANELINGNEST", "HYDRALISKDEN",
            "SPIRE", "LAIR", "HIVE", "EVOLUTIONCHAMBER", "LURKERDENMP",
            "INFESTATIONPIT", "SPINECRAWLER")


def _build_order(rep: dict, pid: int, T: float) -> dict:
    order = []
    for u in rep["units"].values():
        if u["pid"] != pid:
            continue
        n0 = D.norm(u["type0"])
        if u["init"] and D.cat(n0) == "S":
            order.append([round(u["t0"], 1), n0, u["x"], u["y"]])
        for mt, mn in u["morphs"]:
            mn = (mn or "").upper()
            if mn in ("ORBITALCOMMAND", "PLANETARYFORTRESS", "LAIR", "HIVE",
                      "GREATERSPIRE"):
                order.append([round(mt, 1), mn, u["x"], u["y"]])
    order.sort()
    first = {}
    n_th = 1
    for t, name, _, _ in order:
        if name in D.TOWNHALL and name in ("COMMANDCENTER", "NEXUS", "HATCHERY"):
            n_th += 1
            first[f"BASE{n_th}"] = t
        elif name in FIRST_OF and name not in first:
            first[name] = t
        elif name.endswith("TECHLAB") and "TECHLAB" not in first:
            first["TECHLAB"] = t
        elif name.endswith("REACTOR") and "REACTOR" not in first:
            first["REACTOR"] = t
    army_at, workers_at = {}, {}
    for m in ARMY_MARKS:
        if m <= T:
            army_at[str(m)] = R.alive_count(rep, pid, m, "A")
            workers_at[str(m)] = sum(R.alive_count(rep, pid, m, "W").values())
    made = Counter()
    for u in rep["units"].values():
        if u["pid"] == pid and not u["init"] and u["t0"] > 0 \
                and D.cat(u["type0"]) == "A":
            made[D.norm(u["type0"])] += 1
    return dict(order=order, first=first,
                upgrades=[[t, n] for t, n in rep["upgrades"][pid]],
                army_at=army_at, workers_at=workers_at,
                units_made=dict(made.most_common()))


ECON_COLS = ["t", "workers_us", "workers_them", "income_us", "income_them",
             "army_us", "army_them", "bases_us", "bases_them", "bank_us",
             "bank_them", "supply_us", "supply_them", "lost_us", "lost_them"]


def _econ(cx: Ctx) -> List[list]:
    rep = cx.rep
    ts = list(range(0, int(cx.T) + 1, ECON_STEP))
    if not ts or cx.T - ts[-1] > 5:
        ts.append(round(cx.T, 1))
    rows = []
    for t in ts:
        a = R.stat_at(rep["stats"][R.US], t)
        b = R.stat_at(rep["stats"][R.THEM], t)
        if a is None or b is None:
            continue
        lost = lambda s: s["lost_army"] + s["lost_econ"] + s["lost_tech"]
        rows.append([t, a["workers"], b["workers"], a["income"], b["income"],
                     a["army"], b["army"], cx.bases(R.US, t),
                     cx.bases(R.THEM, t), a["bank"], b["bank"],
                     int(a["food_used"]), int(b["food_used"]),
                     lost(a), lost(b)])
    return rows


def _path(g) -> dict:
    out = g.by["outcome"][0] if g.by.get("outcome") else {}
    l3, last = [], None
    for e in g.by.get("l3", []):
        if e["top"] != last:
            l3.append([e["t"], e["top"], e["conf"]])
            last = e["top"]
    return dict(
        strategy=[[e["t"], e["to"], e["why"]] for e in g.by.get("strategy", [])],
        plan=[[e["t"], e["plan"]] for e in g.by.get("plan_change", [])],
        phase=[[round(t, 1), n] for t, n in out.get("phase_history", [])],
        opponent_class=l3,
        enemy_expand=[[e["t"], e["what"]] for e in g.by.get("enemy_expand", [])],
        scouts=dict(Counter(e["outcome"] for e in g.by.get("scout_outcome", []))),
        defense=[[e["t"], e.get("what"), e.get("level")]
                 for e in g.by.get("defense", []) if e.get("what") != "geometry"],
        knobs=(g.by["strategy"][-1].get("knobs", {})
               if g.by.get("strategy") else {}))


# ── how the game ended ──────────────────────────────────────────────────

def _ending(cx: Ctx, fights: List[dict], attacks: List[dict]) -> dict:
    g, rep, T = cx.g, cx.rep, cx.T
    win = g.outcome == "WIN"
    a = R.stat_at(rep["stats"][R.US], T) if rep else None
    b = R.stat_at(rep["stats"][R.THEM], T) if rep else None
    last = g.snaps[-1] if g.snaps else {}
    structs_left = None
    if rep:
        structs_left = sum(1 for u in rep["units"].values()
                           if u["pid"] == R.US and D.cat(u["type"]) == "S"
                           and u["done"] is not None and u["died"] is None)
    if win:
        reason = "victory"
    elif not g.complete:
        reason = "no_outcome_row"
    elif T >= TIME_LIMIT_S:
        reason = "time_limit"
    elif (structs_left if structs_left is not None
          else sum(last.get("structs", {}).values())) <= 3:
        reason = "eliminated"
    else:
        reason = "left_game"       # resign rule or wall-clock cap
    end = dict(reason=reason, t=round(T, 1), structs_left=structs_left)
    if a and b:
        end.update(army_us=a["army"], army_them=b["army"],
                   workers_us=a["workers"], workers_them=b["workers"],
                   income_us=a["income"], income_them=b["income"],
                   bank_us=a["bank"], bank_them=b["bank"],
                   bases_us=cx.bases(R.US, T), bases_them=cx.bases(R.THEM, T))
    # when did our army fall behind for good?
    t_behind = None
    if rep:
        sa, sb = rep["stats"][R.US], rep["stats"][R.THEM]
        for x, y in zip(reversed(sa), reversed(sb)):
            if y["army"] >= 300 and x["army"] < 0.6 * y["army"]:
                t_behind = x["t"]
            else:
                break
    end["t_army_behind"] = t_behind
    major = [f for f in fights if f["label"] != "minor"]
    worst = min(major, key=lambda f: f["them_lost_value"] - f["us_lost_value"],
                default=None)
    if worst is not None:
        end["worst_fight"] = dict(
            fid=worst["fid"], t0=worst["t0"], where=worst["where"],
            kind=worst["kind"],
            net=worst["them_lost_value"] - worst["us_lost_value"],
            us_lost=worst["us_lost_value"], them_lost=worst["them_lost_value"])
    if win:
        end["cause"] = "won"
        end["evidence"] = "enemy eliminated"
        return end

    recent = [f for f in major if f["t0"] >= T - 180]
    dec = min(recent, key=lambda f: f["them_lost_value"] - f["us_lost_value"],
              default=None)
    dnet = (dec["them_lost_value"] - dec["us_lost_value"]) if dec else 0
    ev = []
    if reason == "eliminated":
        first_home = next((f for f in fights if f["where"].startswith("home")
                           and f["label"] != "minor"), None)
        cause = "killed_early" if T < 480 else "overrun_at_home"
        if first_home:
            ev.append(f"first real home fight {first_home['fid']} at "
                      f"{D.mmss(first_home['t0'])}: {first_home['n_us']} of ours "
                      f"vs {first_home['n_them']} ({first_home['them_comp']})")
        if rep:
            for m in (180, 240, 300):
                if m < T:
                    x = R.stat_at(rep["stats"][R.US], m)
                    y = R.stat_at(rep["stats"][R.THEM], m)
                    ev.append(f"army value at {D.mmss(m)}: us {x['army']} "
                              f"vs them {y['army']}")
    elif reason == "time_limit":
        cause = "unfinished_at_time_limit"
        if a and b:
            en_structs = sum(1 for u in rep["units"].values()
                             if u["pid"] == R.THEM and D.cat(u["type"]) == "S"
                             and u["done"] is not None and u["died"] is None)
            ev.append(f"at 20:00 army value us {a['army']} vs them {b['army']}, "
                      f"enemy structures still standing: {en_structs}")
    elif reason == "left_game":
        # The bot leaves when (largest enemy army it has ever seen) minus
        # (its own army now) stays above a threshold; the log does not
        # say so, and the estimate never comes down when enemies die.
        r_end = ((a["army"] + 100) / (b["army"] + 100)) if a and b else None
        end["army_ratio_end"] = _r(r_end, 2)
        if r_end is not None and r_end >= 0.8:
            cause = "left_while_not_behind"
        elif dec is not None and dnet <= -800:
            cause = ("lost_defence_then_left" if dec["where"].startswith("home")
                     else "lost_attack_then_left")
        else:
            cause = "outgrown_then_left"
        if a and b:
            ev.append(f"when the bot left: army value {a['army']} vs {b['army']}, "
                      f"workers {a['workers']} vs {b['workers']}, income "
                      f"{a['income']} vs {b['income']}, bank {a['bank']} vs "
                      f"{b['bank']}, {structs_left} structures standing")
        if dec is not None:
            ev.append(f"last big fight {dec['fid']} at {D.mmss(dec['t0'])} "
                      f"({dec['where']}, {dec['kind']}): lost {dec['us_lost_value']} "
                      f"vs killed {dec['them_lost_value']} resources, "
                      f"{dec['us_dead']} of {dec['n_us']} army units dead")
            at = next((x for x in attacks
                       if x["t0"] <= dec["t0"] <= x["t1"] + 20), None)
            if at:
                ev.append(f"attack launched at {D.mmss(at['t0'])} on a believed "
                          f"strength ratio {at['ratio_believed']}; with the "
                          f"enemy's real army it was {at['ratio_true']}")
    else:
        cause = "unknown"
    end["cause"] = cause
    end["evidence"] = ev
    return end


# ── audit of the raw log ────────────────────────────────────────────────

def _log_audit(path: str) -> dict:
    rows, byt = Counter(), Counter()
    last, gaps = {}, defaultdict(list)
    n_us = n_them = 0
    with open(path) as fh:
        for line in fh:
            e = json.loads(line)
            k = e.get("kind", "?")
            rows[k] += 1
            byt[k] += len(line)
            if "t" in e:
                key = (k, e.get("battle_id"))
                if key in last and k != "damage_event":
                    gaps[k].append(e["t"] - last[key])
                last[key] = e["t"]
            if k == "unit_state":
                n_us += len(e["us"])
                n_them += len(e["them"])
    med = {}
    for k, v in gaps.items():
        v = sorted(v)
        if len(v) >= 3:
            med[k] = round(v[len(v) // 2], 1)
    return dict(rows=dict(rows), bytes=dict(byt), total_bytes=sum(byt.values()),
                median_gap=med, unit_rows_us=n_us, unit_rows_them=n_them)


# ── the whole game ──────────────────────────────────────────────────────

def build_game(run: str, gid: str, write: bool = True) -> dict:
    log, rp = paths(run, gid)
    g = DG.Game(log)
    g.run = run
    rep, rep_err = None, None
    if rp:
        try:
            rep = R.read_replay(rp)
        except Exception as e:           # keep going on the log alone
            rep_err = f"{type(e).__name__}: {e}"
    cx = Ctx(g, rep)
    meta = g.ev[0]
    T = cx.T

    # fights
    frags = _fragments(g)
    deaths = R.deaths(rep) if rep else []
    clusters = _cluster(frags, deaths)
    fights, stray, nx = [], [], 0
    for F in clusters:
        if not F["frags"]:
            if sum(d["value"] for d in F["deaths"]) < STRAY_VALUE:
                stray.extend(F["deaths"])
                continue
            nx += 1
            fid = f"x{nx:02d}"
        else:
            fid = F["frags"][0]["id"]
        fights.append(_make_fight(fid, F, cx, run, gid))
    index = [fight_index_row(f) for f in fights]
    frag_rows = []
    byid = {x["id"]: x for x in frags}
    for f in fights:
        for bid in f["fragments"]:
            row = _fragment_truth(byid[bid], rep)
            row["fid"] = f["fid"]
            frag_rows.append(row)

    # attacks
    attacks = []
    for i, (L, (t0, t1, how)) in enumerate(zip(cx.launches, cx.windows)):
        su = R.stat_at(rep["stats"][R.US], t0) if rep else None
        st = R.stat_at(rep["stats"][R.THEM], t0) if rep else None
        fs = [x for x in index if x["kind"] == "attack" and t0 <= x["t0"] <= t1 + 20]
        attacks.append(dict(
            i=i, t0=t0, t1=round(t1, 1), ended_by=how, army=L.get("army"),
            ratio_believed=L.get("ratio"), ratio_true=cx.truth_ratio(t0),
            army_value_us=su["army"] if su else None,
            army_value_them=st["army"] if st else None,
            strategy=cx.strategy_at(t0), fights=[x["fid"] for x in fs],
            us_lost=sum(x["us_lost_value"] for x in fs),
            them_lost=sum(x["them_lost_value"] for x in fs)))

    end = _ending(cx, index, attacks)
    race = g.race if g.race != "?" else (g.snaps[-1].get("enemy", {}).get("race", "?")
                                         if g.snaps else "?")
    path = _path(g)
    game = dict(
        schema=SCHEMA, run=run, gid=gid,
        meta=dict(map=meta.get("map"), enemy_race=race,
                  difficulty=meta.get("opp_diff"), ts_utc=meta.get("ts_utc"),
                  env=meta.get("env_overrides", {}),
                  wall_s_est=(round(os.path.getmtime(rp) - meta["ts_utc"])
                              if rp and meta.get("ts_utc") else None),
                  home=cx.home, enemy_home=cx.enemy_home,
                  replay=os.path.relpath(rp, ROOT) if rp else None,
                  replay_error=rep_err),
        result=dict(outcome=g.outcome, win=int(g.outcome == "WIN"),
                    duration=round(T, 1), **end),
        path=path,
        build=(dict(us=_build_order(rep, R.US, T),
                    them=_build_order(rep, R.THEM, T)) if rep else None),
        econ_cols=ECON_COLS, econ=_econ(cx) if rep else [],
        score=g.score,
        attacks=attacks,
        fights=index,
        outside_fights=dict(
            us_n=sum(1 for d in stray if d["pid"] == R.US),
            us_value=sum(d["value"] for d in stray if d["pid"] == R.US),
            them_n=sum(1 for d in stray if d["pid"] == R.THEM),
            them_value=sum(d["value"] for d in stray if d["pid"] == R.THEM)),
        diagnose=DG.diagnose(g))

    if write:
        base = os.path.join(REC_ROOT, run)
        os.makedirs(os.path.join(base, "games"), exist_ok=True)
        os.makedirs(os.path.join(base, "fights"), exist_ok=True)
        with open(os.path.join(base, "games", f"{gid}.json"), "w") as fh:
            json.dump(game, fh, separators=(",", ":"))
        for f in fights:
            with open(os.path.join(base, "fights", f"{gid}_{f['fid']}.json"),
                      "w") as fh:
                json.dump(f, fh, separators=(",", ":"))

    return dict(run=run, gid=gid, game_row=game_row(game),
                fight_rows=[dict(run=run, gid=gid, win=game["result"]["win"],
                                 race=race, **x) for x in index],
                frag_rows=[dict(run=run, gid=gid, **x) for x in frag_rows],
                build_rows=_build_rows(game),
                attack_rows=[dict(run=run, gid=gid, win=game["result"]["win"],
                                  race=race, end_reason=end["reason"],
                                  n_fights=len(a["fights"]),
                                  **{k: v for k, v in a.items() if k != "fights"})
                             for a in attacks],
                unit_rows=_unit_rows(fights),
                event_rows=(_event_rows(cx, deaths, run, gid,
                                        game["result"]["win"]) if rep else []),
                audit=dict(log=_log_audit(log), fragments=len(frags),
                           fights=len(fights), replay=bool(rep),
                           replay_error=rep_err,
                           deaths_us=sum(1 for d in deaths if d["pid"] == R.US
                                         and d["cat"] == "A"),
                           deaths_them=sum(1 for d in deaths
                                           if d["pid"] == R.THEM
                                           and d["cat"] == "A"),
                           game_bytes=len(json.dumps(game, separators=(",", ":"))),
                           fight_bytes=sum(len(json.dumps(f, separators=(",", ":")))
                                           for f in fights)))


def _econ_at(game: dict, t: float) -> Optional[dict]:
    best = None
    for row in game["econ"]:
        if row[0] <= t + 0.5:
            best = row
    return dict(zip(game["econ_cols"], best)) if best else None


def game_row(game: dict) -> dict:
    """One flat row per game for games.csv."""
    res, meta = game["result"], game["meta"]
    T = res["duration"]
    row = dict(run=game["run"], gid=game["gid"], map=meta["map"],
               race=meta["enemy_race"], difficulty=meta["difficulty"],
               win=res["win"], end_reason=res["reason"], cause=res["cause"],
               duration=T, wall_s_est=meta["wall_s_est"],
               t_army_behind=res.get("t_army_behind"))
    for k in ("army_us", "army_them", "workers_us", "workers_them",
              "income_us", "income_them", "bank_us", "bank_them",
              "bases_us", "bases_them", "structs_left"):
        row["end_" + k] = res.get(k)
    for m in (240, 360, 480, 600):
        e = _econ_at(game, m) if T >= m else None
        for k in ("workers_us", "workers_them", "income_us", "income_them",
                  "army_us", "army_them", "bases_us", "bases_them",
                  "supply_us", "bank_us"):
            row[f"{k}_{m}"] = e[k] if e else None
        if e:
            row[f"army_ratio_{m}"] = round((e["army_us"] + 100)
                                           / (e["army_them"] + 100), 2)
        else:
            row[f"army_ratio_{m}"] = None
    b = game["build"] or {}
    for side in ("us", "them"):
        first = (b.get(side) or {}).get("first", {})
        for k in ("BASE2", "BASE3"):
            row[f"t_{k.lower()}_{side}"] = first.get(k)
    fu = (b.get("us") or {}).get("first", {})
    for k in ("BARRACKS", "FACTORY", "STARPORT", "ENGINEERINGBAY", "ARMORY"):
        row[f"t_{k.lower()}"] = fu.get(k)
    ups = dict((n, t) for t, n in reversed((b.get("us") or {}).get("upgrades", [])))
    row["t_stim"] = ups.get("Stimpack")
    row["t_shields"] = ups.get("ShieldWall")
    at = game["attacks"]
    row["n_attacks"] = len(at)
    row["t_first_attack"] = at[0]["t0"] if at else None
    row["first_attack_believed"] = at[0]["ratio_believed"] if at else None
    row["first_attack_true"] = at[0]["ratio_true"] if at else None
    row["n_recalls"] = sum(1 for a in at if a["ended_by"] in ("recall", "cliff_pullout"))
    fs = game["fights"]
    major = [f for f in fs if f["label"] != "minor"]
    row["n_fights"] = len(fs)
    row["n_major"] = len(major)
    for lab in ("won", "lost", "even"):
        row[f"n_{lab}"] = sum(1 for f in major if f["label"] == lab)
    row["us_lost_value"] = sum(f["us_lost_value"] for f in fs)
    row["them_lost_value"] = sum(f["them_lost_value"] for f in fs)
    for kind in ("attack", "defence", "skirmish"):
        ks = [f for f in fs if f["kind"] == kind]
        row[f"{kind}_us_lost"] = sum(f["us_lost_value"] for f in ks)
        row[f"{kind}_them_lost"] = sum(f["them_lost_value"] for f in ks)
    row["n_wipes"] = sum(f["wiped"] for f in fs)
    home = [f for f in major if f["where"].startswith("home")]
    row["t_first_home_fight"] = home[0]["t0"] if home else None
    wf = res.get("worst_fight")
    row["worst_fid"] = wf["fid"] if wf else None
    row["worst_net"] = wf["net"] if wf else None
    row["worst_t"] = wf["t0"] if wf else None
    row["worst_where"] = wf["where"] if wf else None
    # micro, pooled over the fights that mattered (weapon unit-seconds weights)
    tracked = [f for f in major if f.get("us_ws")]
    wsum = sum(f["us_ws"] for f in tracked)
    for k in ("fire_share", "fire_in_share", "hold_share", "approach_share",
              "retreat_share", "idle_share", "inrange_us", "inrange_them",
              "never_fired_share", "focus_hhi", "dps_eff", "nofire_taken_share",
              "commit_share", "arrival_spread_s", "arrive10_share",
              "uphill_share"):
        v = [(f[k], f["us_ws"]) for f in tracked if f.get(k) is not None]
        row["m_" + k] = (round(sum(a * w for a, w in v) / sum(w for _, w in v), 3)
                         if v and wsum > 0 else None)
    sc = game.get("score")
    if sc:
        row["supply_capped_s"] = sc["us"]["time_supply_capped_s"]
        row["avg_unspent"] = sc["us"]["avg_unspent_resources"]
        row["collected_us"] = sc["us"]["resources_collected"]
        row["collected_them"] = sc["them"]["resources_collected"]
    for k, v in game["diagnose"].items():
        row["h_" + k] = None if v is None else int(bool(v))
    return row


def _build_rows(game: dict) -> List[dict]:
    rows = []
    for side in ("us", "them"):
        b = (game["build"] or {}).get(side)
        if not b:
            continue
        nth = Counter()
        for t, name, x, y in b["order"]:
            nth[name] += 1
            rows.append(dict(run=game["run"], gid=game["gid"], side=side,
                             win=game["result"]["win"],
                             race=game["meta"]["enemy_race"], t=t,
                             kind="structure", name=name, nth=nth[name],
                             x=x, y=y))
        for t, name in b["upgrades"]:
            rows.append(dict(run=game["run"], gid=game["gid"], side=side,
                             win=game["result"]["win"],
                             race=game["meta"]["enemy_race"], t=t,
                             kind="upgrade", name=name, nth=1, x=None, y=None))
    return rows


def _unit_rows(fights: List[dict]) -> List[dict]:
    rows = []
    for f in fights:
        if f["result"]["label"] == "minor":
            continue
        base = dict(run=f["run"], gid=f["gid"], fid=f["fid"],
                    kind=f["context"]["kind"], label=f["result"]["label"])
        for u in f["units_us"]:
            rows.append(dict(base, side="us", **dict(zip(US_COLS, u))))
        for u in f["units_them"]:
            rows.append(dict(base, side="them", **dict(zip(THEM_COLS, u))))
    return rows


def _event_rows(cx: Ctx, deaths: List[dict], run: str, gid: str,
                win: int) -> List[dict]:
    """One row per decision the bot logged, with what the replay shows
    happened to both armies just before and after it (an event study)."""
    g, rep = cx.g, cx.rep
    A = [d for d in deaths if d["cat"] == "A"]

    def window(t, lo, hi, pid):
        ds = [d for d in A if d["pid"] == pid and t + lo < d["t"] <= t + hi]
        return len(ds), sum(d["value"] for d in ds)
    rows = []
    for kind in ("attack_launch", "attack_recall", "cliff_guard", "approach",
                 "strategy", "scan"):
        for e in g.by.get(kind, []):
            t = e["t"]
            detail = (e.get("mode") or e.get("state") or e.get("to")
                      or e.get("why") or "")
            su = R.stat_at(rep["stats"][R.US], t) if rep else None
            st = R.stat_at(rep["stats"][R.THEM], t) if rep else None
            row = dict(run=run, gid=gid, win=win, t=t, kind=kind,
                       detail=detail, army=e.get("army"),
                       ratio=e.get("ratio"),
                       army_value_us=su["army"] if su else None,
                       army_value_them=st["army"] if st else None)
            for lo, hi, tag in ((-10, 0, "pre10"), (0, 10, "post10"),
                                (0, 30, "post30")):
                n, v = window(t, lo, hi, R.US)
                row[f"us_dead_{tag}"], row[f"us_lost_{tag}"] = n, v
                n, v = window(t, lo, hi, R.THEM)
                row[f"them_dead_{tag}"], row[f"them_lost_{tag}"] = n, v
            rows.append(row)
    rows.sort(key=lambda r: r["t"])
    return rows


def build_game_safe(args):
    run, gid = args
    try:
        return build_game(run, gid)
    except Exception as e:
        import traceback
        return dict(run=run, gid=gid, error=f"{type(e).__name__}: {e}",
                    trace=traceback.format_exc())
