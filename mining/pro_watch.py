"""pro_watch — watch expert replays and classify what the players do.

Reads replays_pro/*.SC2Replay with sc2reader (tracker events only),
builds a per-player timeline (economy, army, structures with
positions, kills) and labels each player-game with a strategy path:

    L1 opening      (0:00-3:30)   proxy / expand_first / fast_expand /
                                  expand / one_base
    L2 early action (to 6:00)     harass / pressure / all_in / quiet
    L3 midgame      (at 8:00)     bases x army style
    L4 length                     short / mid / long

and with "why did the winner win" flags computed from both timelines
(the same idea as mining/diagnose.py for our own games).

    python -m mining.pro_watch extract [N] [--seed S]   # -> pro_watch.jsonl
    python -m mining.pro_watch report                    # tree + why-won

The older prior/events_25k.parquet cannot answer these questions: it
has no Terran unit production (those are UnitBorn, it reads UnitInit)
and no positions, so proxies and harassment are invisible to it.
"""

from __future__ import annotations

import glob
import json
import math
import os
import random
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPLAY_DIR = os.path.join(ROOT, "replays_pro")
OUT = os.path.join(ROOT, "mining", "pro_watch.jsonl")
FPS = 22.4

TOWNHALL = {"CommandCenter", "Nexus", "Hatchery"}
WORKER = {"SCV", "Probe", "Drone"}
PRODUCTION = {"Barracks", "Factory", "Starport", "Gateway",
              "RoboticsFacility", "Stargate", "WarpGate"}
STATIC_D = {"Bunker", "PhotonCannon", "SpineCrawler", "ShieldBattery"}
NON_ARMY = WORKER | {"MULE", "Larva", "Egg", "Overlord", "Overseer",
                     "Broodling", "Locust", "LocustMP", "Interceptor",
                     "AutoTurret", "Changeling", "CreepTumor",
                     "CreepTumorBurrowed", "CreepTumorQueen",
                     "BroodlingEscort", "KD8Charge", "Queen",
                     "AdeptPhaseShift", "DisruptorPhased", "OverlordTransport",
                     "BanelingCocoon", "RavagerCocoon", "LurkerMPEgg",
                     "BroodLordCocoon", "TransportOverlordCocoon",
                     "OverlordCocoon", "InfestedTerransEgg",
                     "InfestorTerran", "ParasiticBombDummy", "Observer",
                     "WarpPrism", "ForceField", "Nuke", "PointDefenseDrone"}
T_BIO = {"Marine", "Marauder", "Reaper", "Ghost", "Medivac"}
T_MECH = {"Hellion", "HellionTank", "SiegeTank", "SiegeTankSieged",
          "Cyclone", "Thor", "ThorAP", "WidowMine", "WidowMineBurrowed"}
T_AIR = {"Banshee", "VikingFighter", "VikingAssault", "Liberator",
         "LiberatorAG", "Battlecruiser", "Raven"}
SUPPLY = {"Marine": 1, "Marauder": 2, "Reaper": 1, "Ghost": 2, "Medivac": 2,
          "Hellion": 2, "HellionTank": 2, "SiegeTank": 3, "SiegeTankSieged": 3,
          "Cyclone": 3, "Thor": 6, "ThorAP": 6, "WidowMine": 2,
          "WidowMineBurrowed": 2, "Banshee": 3, "VikingFighter": 2,
          "VikingAssault": 2, "Liberator": 3, "LiberatorAG": 3,
          "Battlecruiser": 6, "Raven": 2}
MARKS = (240, 360, 480, 600)


def _dist(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


def watch(path: str):
    """One replay -> list of two player-game dicts (or [] if unusable)."""
    try:
        import sc2reader
        r = sc2reader.load_replay(path, load_level=3)
    except Exception:
        return []
    ps = [p for p in r.players if getattr(p, "play_race", None)
          in ("Terran", "Protoss", "Zerg")]
    if len(ps) != 2 or r.frames < 120 * FPS:
        return []
    pids = [p.pid for p in ps]
    opp = {pids[0]: pids[1], pids[1]: pids[0]}
    P = {p.pid: dict(race=p.play_race[0], name=p.name,
                     won=(p.result == "Win"), start=None,
                     structs=[], units=[], stats=[], deaths=[],
                     kills=[], seen=[]) for p in ps}
    if sum(P[k]["won"] for k in pids) != 1:
        return []
    unit = {}        # unit_id -> [name, pid]
    for e in r.tracker_events:
        n = type(e).__name__
        t = e.frame / FPS
        if n in ("UnitBornEvent", "UnitInitEvent"):
            pid = e.control_pid
            if pid not in P:
                continue
            name = e.unit_type_name
            unit[e.unit_id] = [name, pid]
            xy = (e.x, e.y)
            if e.frame == 0:
                if name in TOWNHALL:
                    P[pid]["start"] = xy
                continue
            if n == "UnitInitEvent" and name not in SUPPLY and (
                    name in TOWNHALL or name in PRODUCTION
                    or name in STATIC_D or not _is_unit(name)):
                P[pid]["structs"].append((round(t, 1), name, xy))
            elif name not in NON_ARMY or name in WORKER:
                P[pid]["units"].append((round(t, 1), name))
        elif n == "UnitTypeChangeEvent":
            u = unit.get(e.unit_id)
            if u is not None:
                u[0] = e.unit_type_name
        elif n == "UnitDiedEvent":
            u = unit.get(e.unit_id)
            if u is None:
                continue
            name, pid = u
            if name in ("Larva", "Egg") or name in NON_ARMY - WORKER:
                continue
            kp = e.killer_pid
            P[pid]["deaths"].append((round(t, 1), name, (e.x, e.y)))
            if kp in P and kp != pid:
                P[kp]["kills"].append((round(t, 1), name, (e.x, e.y)))
        elif n == "UnitPositionsEvent":
            # positions of units that were recently in a fight
            if t > 620:
                continue
            for uo, xy in e.units.items():
                own = getattr(getattr(uo, "owner", None), "pid", None)
                nm = getattr(uo, "name", "") or ""
                if own in P and nm not in NON_ARMY:
                    P[own]["seen"].append((round(t, 1), nm, xy))
        elif n == "PlayerStatsEvent" and e.pid in P:
            P[e.pid]["stats"].append((
                round(t), e.workers_active_count,
                e.minerals_used_active_forces + e.vespene_used_active_forces,
                e.minerals_collection_rate + e.vespene_collection_rate,
                e.resources_lost, e.resources_killed,
                e.minerals_current + e.vespene_current, e.food_used))
    if any(P[k]["start"] is None for k in pids):
        return []
    dur = r.frames / FPS
    out = []
    rid = os.path.basename(path).split(".")[0]
    for pid in pids:
        me, en = P[pid], P[opp[pid]]
        row = _features(me, en, dur)
        row.update(replay=rid, map=r.map_name, pid=pid, race=me["race"],
                   opp_race=en["race"], won=me["won"], dur=round(dur),
                   name=me["name"])
        out.append(row)
    # the classifier for each side also wants the other side's labels
    return out


def _is_unit(name: str) -> bool:
    return name in SUPPLY or name in WORKER


def _at(stats, t, i):
    best = None
    for s in stats:
        if s[0] <= t:
            best = s
        else:
            break
    return best[i] if best else None


def _features(me, en, dur):
    home, enemy = me["start"], en["start"]
    span = _dist(home, enemy)

    def forward(xy):       # past the midline, on the enemy's side
        return _dist(xy, enemy) < _dist(xy, home)

    def near_enemy(xy):    # inside the enemy's main/natural area
        return _dist(xy, enemy) < 0.33 * span

    ths = [s for s in me["structs"] if s[1] in TOWNHALL]
    prod = [s for s in me["structs"] if s[1] in PRODUCTION]
    f = {}
    f["exp1"] = ths[0][0] if ths else None
    f["exp2"] = ths[1][0] if len(ths) > 1 else None
    f["prod1"] = prod[0][0] if prod else None
    f["n_prod_330"] = sum(1 for s in prod if s[0] <= 210)
    f["proxy"] = sorted({s[1] for s in me["structs"]
                         if s[0] <= 240 and forward(s[2])
                         and (s[1] in PRODUCTION or s[1] in STATIC_D)})
    f["gas1"] = next((s[0] for s in me["structs"] if s[1] in (
        "Refinery", "Assimilator", "Extractor")), None)
    for nm in ("Factory", "Starport", "EngineeringBay", "Armory",
               "RoboticsFacility", "Stargate", "TwilightCouncil",
               "DarkShrine", "Spire", "RoachWarren", "BanelingNest",
               "Lair", "Bunker"):
        f["t_" + nm] = next((s[0] for s in me["structs"] if s[1] == nm), None)
    first_units = []
    for t, nm in me["units"]:
        if nm not in WORKER and nm not in first_units:
            first_units.append(nm)
        if len(first_units) >= 6:
            break
    f["first_units"] = first_units

    # economy / army series at the marks
    for m in MARKS:
        f[f"w{m}"] = _at(me["stats"], m, 1)
        f[f"a{m}"] = _at(me["stats"], m, 2)
        f[f"ew{m}"] = _at(en["stats"], m, 1)
        f[f"ea{m}"] = _at(en["stats"], m, 2)
        f[f"bases{m}"] = 1 + sum(1 for s in ths if s[0] <= m)
    end = max(0, dur - 60)
    for k, i in (("w", 1), ("a", 2), ("inc", 3), ("lost", 4), ("killed", 5)):
        f[k + "_end"] = _at(me["stats"], end, i)
        f["e" + k + "_end"] = _at(en["stats"], end, i)

    # economic warfare: enemy workers we killed, and when
    wk = [k for k in me["kills"] if k[1] in WORKER]
    f["wkills_6"] = sum(1 for k in wk if k[0] <= 360)
    f["wkills_10"] = sum(1 for k in wk if k[0] <= 600)
    f["wkills"] = len(wk)
    f["wlost_6"] = sum(1 for d in me["deaths"]
                       if d[1] in WORKER and d[0] <= 360)
    # aggression: our army units dying, or us killing, on their side
    fwd_d = [d for d in me["deaths"] if d[1] not in WORKER and forward(d[2])
             and d[1] in SUPPLY or (d[1] not in WORKER and near_enemy(d[2]))]
    fwd_k = [k for k in me["kills"] if near_enemy(k[2])]
    ev = sorted([d[0] for d in fwd_d] + [k[0] for k in fwd_k])
    f["first_aggr"] = ev[0] if ev else None
    f["aggr_ev_6"] = sum(1 for t in ev if t <= 360)
    f["army_lost_fwd_6"] = sum(1 for d in fwd_d if d[0] <= 360)
    # INTENT, not result: 15-second windows before 6:00 in which we had
    # army in the enemy's area (fighting, dying or killing there).
    act = ([(d[0], d[1]) for d in me["deaths"]
            if d[1] not in WORKER and near_enemy(d[2])]
           + [(k[0], "") for k in me["kills"] if near_enemy(k[2])]
           + [(s[0], s[1]) for s in me["seen"]
              if s[1] not in WORKER and near_enemy(s[2])])
    f["fwd_win_6"] = len({int(t // 15) for t, _ in act if t <= 360})
    f["fwd_win_10"] = len({int(t // 15) for t, _ in act if t <= 600})
    f["fwd_first"] = min((t for t, _ in act), default=None)
    f["fwd_lost_6"] = sum(1 for d in me["deaths"] if d[0] <= 360
                          and d[1] not in WORKER and near_enemy(d[2]))
    f["fwd_types_6"] = sorted({nm for t, nm in act if t <= 360 and nm})[:8]
    f["tl"] = _timeline(me, en, dur, near_enemy,
                        lambda xy: _dist(xy, home) < 0.33 * span, ths)
    # enemy buildings killed outside their main early = natural denied
    f["th_kills_8"] = sum(1 for k in me["kills"]
                          if k[1] in TOWNHALL and k[0] <= 480)
    # composition alive at 8:00 (Terran detail)
    alive = Counter(nm for t, nm in me["units"] if t <= 480)
    for d in me["deaths"]:
        if d[0] <= 480 and alive.get(d[1], 0) > 0:
            alive[d[1]] -= 1
    sup = lambda S: sum(SUPPLY.get(n, 0) * c for n, c in alive.items()
                        if n in S)
    f["bio8"], f["mech8"], f["air8"] = sup(T_BIO), sup(T_MECH), sup(T_AIR)
    return f


def _timeline(me, en, dur, near_enemy, near_home, ths):
    """One row per minute to 15:00:
    [t, bases, workers, army, enemy_army, fwd_presence (15 s windows of
     4), army lost forward, fights at home (our deaths + our kills
     there), enemy workers killed]."""
    rows = []
    for k in range(int(min(dur, 900) // 60)):
        t0, t1 = 60 * k, 60 * (k + 1)
        inw = lambda t: t0 <= t < t1
        act = ([d[0] for d in me["deaths"] if inw(d[0])
                and d[1] not in WORKER and near_enemy(d[2])]
               + [x[0] for x in me["kills"] if inw(x[0]) and near_enemy(x[2])]
               + [x[0] for x in me["seen"] if inw(x[0])
                  and x[1] not in WORKER and near_enemy(x[2])])
        rows.append([
            t1, 1 + sum(1 for x in ths if x[0] <= t1),
            _at(me["stats"], t1, 1) or 0, _at(me["stats"], t1, 2) or 0,
            _at(en["stats"], t1, 2) or 0,
            len({int(t // 15) for t in act}),
            sum(1 for d in me["deaths"] if inw(d[0])
                and d[1] not in WORKER and near_enemy(d[2])),
            sum(1 for d in me["deaths"] if inw(d[0]) and near_home(d[2]))
            + sum(1 for x in me["kills"] if inw(x[0]) and near_home(x[2])),
            sum(1 for x in me["kills"] if inw(x[0]) and x[1] in WORKER)])
    return rows


# ── mapping onto the bot's Strategy axes (mining/strategy.py) ─────────
# Posture.mode / target_first per minute, from what the player did:
#   build     no fighting anywhere
#   defend    fighting at home, nothing forward
#   raid      forward, and it killed workers        (pressure + workers first)
#   contain   forward for most of the minute, lost almost nothing
#   pressure  forward with moderate losses
#   all_in    forward with heavy losses, or forward on one base early

def posture_of(row, prev=None) -> str:
    t, bases, w, a, ea, pres, lost, home, wk = row
    if pres >= 1:
        if lost >= 8 or (bases == 1 and t <= 420 and lost >= 5):
            return "all_in"
        if wk >= 2:
            return "raid"
        if pres >= 3 and lost <= 1:
            return "contain"
        return "pressure"
    if home >= 3:
        return "defend"
    return "build"


def ratio_bucket(a, ea) -> str:
    if ea <= 0 and a <= 0:
        return "even"
    r = a / max(ea, 1)
    return "behind" if r < 0.8 else "ahead" if r > 1.25 else "even"


def tree(race: str = "T"):
    """The learned expert strategy tree: economy class -> posture
    sequence, and posture transition probabilities given the army
    ratio and what the opponent is doing. Written to expert_tree.json."""
    rows, games = load()
    mine = [r for r in rows if r["race"] == race and r["replay"] in games]
    seqs = Counter()
    seq_w = Counter()
    trans = defaultdict(Counter)       # (posture, ratio, enemy posture) -> next
    trans_w = defaultdict(Counter)
    dwell = defaultdict(list)
    for r in mine:
        other = next(x for x in games[r["replay"]] if x is not r)
        ps = [posture_of(x) for x in r["tl"]]
        eps = [posture_of(x) for x in other["tl"]]
        runs = []
        for i, p in enumerate(ps):
            if not runs or runs[-1][0] != p:
                runs.append([p, i, 1])
            else:
                runs[-1][2] += 1
        for p, i0, n in runs:
            dwell[p].append(n)
        key = (r["path"][0],) + tuple(p for p, _, _ in runs[:4])
        seqs[key] += 1
        seq_w[key] += r["won"]
        for i in range(len(ps) - 1):
            row = r["tl"][i]
            ctx = (ps[i], ratio_bucket(row[3], row[4]),
                   "enemy_fwd" if eps[i] in (
                       "raid", "contain", "pressure", "all_in")
                   else "enemy_home")
            trans[ctx][ps[i + 1]] += 1
            trans_w[ctx][ps[i + 1]] += r["won"]
    n = len(mine)
    print(f"expert strategy tree, {race}: {n} player-games\n")
    print("opening economy -> posture sequence (first four stages)")
    for key, c in seqs.most_common(28):
        print(f"  {c:5d} {c / n:4.0%}  win {seq_w[key] / c:4.0%}   "
              + " -> ".join(key))
    print("\nminutes spent in a posture before changing (median)")
    for p, v in sorted(dwell.items(), key=lambda kv: -len(kv[1])):
        v = sorted(v)
        print(f"  {p:9s} {v[len(v) // 2]} min   ({len(v)} spells)")
    print("\nnext minute's posture, given this minute's posture, the army "
          "ratio and the enemy\n(share of cases; win% of the player who "
          "made that move)")
    out = {}
    for ctx in sorted(trans, key=lambda c: -sum(trans[c].values())):
        tot = sum(trans[ctx].values())
        if tot < 400:
            continue
        cells = []
        for nxt, c in trans[ctx].most_common():
            if c / tot >= 0.03:
                cells.append(f"{nxt} {c / tot:.0%} (win {trans_w[ctx][nxt] / c:.0%})")
        print(f"  {ctx[0]:9s} {ctx[1]:6s} {ctx[2]:10s} n={tot:6d}: "
              + ", ".join(cells))
        out["|".join(ctx)] = {nxt: {"p": round(c / tot, 4),
                                    "win": round(trans_w[ctx][nxt] / c, 4),
                                    "n": c}
                              for nxt, c in trans[ctx].items()}
    path = os.path.join(ROOT, "mining", f"expert_tree_{race}.json")
    json.dump(out, open(path, "w"), indent=1)
    print(f"\nwritten: {path}")


# ── classification ────────────────────────────────────────────────────

def classify(f) -> tuple:
    """(L1 opening, L2 early action, L3 midgame, L4 length)."""
    exp1 = f["exp1"] if f["exp1"] is not None else 1e9
    prod1 = f["prod1"] if f["prod1"] is not None else 1e9
    if f["proxy"]:
        l1 = "proxy"
    elif exp1 < prod1:
        l1 = "expand_first"
    elif exp1 <= 120:
        l1 = "fast_expand"
    elif exp1 <= 210:
        l1 = "expand"
    else:
        l1 = "one_base"

    # L2 is what the player TRIED before 6:00 (presence in the enemy's
    # area), not whether it worked. Worker kills are an outcome and are
    # reported separately.
    w6, lost6 = f["fwd_win_6"], f["fwd_lost_6"]
    if w6 < 2:
        l2 = "quiet"
    elif l1 in ("one_base", "proxy") and w6 >= 4 and lost6 >= 6:
        l2 = "all_in"
    elif lost6 <= 4:
        l2 = "harass"          # small force, repeated visits
    else:
        l2 = "pressure"        # committed army

    if f["dur"] < 480:
        l3 = "ended"
    else:
        b = f["bases480"]
        bases = "1base" if b <= 1 else "2base" if b == 2 else "3base+"
        if f["race"] == "T":
            tot = f["bio8"] + f["mech8"] + f["air8"]
            if tot <= 0:
                style = "none"
            elif f["bio8"] >= 0.6 * tot:
                style = "bio"
            elif f["mech8"] >= 0.6 * tot:
                style = "mech"
            elif f["air8"] >= 0.5 * tot:
                style = "air"
            else:
                style = "mixed"
            l3 = f"{bases}_{style}"
        else:
            l3 = bases
    d = f["dur"]
    l4 = "short" if d < 480 else "mid" if d < 840 else "long"
    return l1, l2, l3, l4


WHY = {
    "more_workers_6min": lambda w, l: (w.get("w360") or 0) >= 1.1 * (
        l.get("w360") or 0) and w.get("w360"),
    "more_workers_end": lambda w, l: (w["w_end"] or 0) >= 1.15 * (
        l["w_end"] or 1),
    "bigger_army_end": lambda w, l: (w["a_end"] or 0) >= 1.25 * (
        l["a_end"] or 1),
    "better_trades": lambda w, l: (w["killed_end"] or 0) >= 1.25 * max(
        w["lost_end"] or 0, 1) and (w["killed_end"] or 0) >= 1000,
    "killed_workers_early": lambda w, l: w["wkills_10"] >= 8
        and w["wkills_10"] >= 2 * max(l["wkills_10"], 1),
    "more_bases_8min": lambda w, l: w["dur"] >= 480
        and w["bases480"] > l["bases480"],
    "denied_expansion": lambda w, l: w["th_kills_8"] >= 1,
    "cheese_worked": lambda w, l: bool(w["proxy"]) and w["dur"] < 420,
    "higher_income_end": lambda w, l: (w["inc_end"] or 0) >= 1.2 * (
        l["inc_end"] or 1),
}


# ── CLI ───────────────────────────────────────────────────────────────

def extract(n: int, seed: int = 0):
    files = sorted(glob.glob(os.path.join(REPLAY_DIR, "*.SC2Replay")))
    random.Random(seed).shuffle(files)
    files = files[:n]
    k = 0
    with ProcessPoolExecutor(max_workers=int(os.environ.get(
            "MAX_PARALLEL", "22"))) as ex, open(OUT, "w") as fo:
        for rows in ex.map(watch, files, chunksize=8):
            for row in rows:
                fo.write(json.dumps(row) + "\n")
            k += bool(rows)
    print(f"watched {k} usable of {len(files)} replays -> {OUT}")


def load():
    rows = [json.loads(l) for l in open(OUT)]
    by = defaultdict(list)
    for r in rows:
        r["path"] = classify(r)
        by[r["replay"]].append(r)
    return rows, {k: v for k, v in by.items() if len(v) == 2}


def report(race: str = "T"):
    rows, games = load()
    mine = [r for r in rows if r["race"] == race]
    print(f"{len(games)} games, {len(rows)} player-games, "
          f"{len(mine)} as {race}; win rate "
          f"{sum(r['won'] for r in mine) / max(len(mine), 1):.0%}\n")

    def table(title, key, pool, min_n=25):
        c, w = Counter(), Counter()
        for r in pool:
            k = key(r)
            c[k] += 1
            w[k] += r["won"]
        print(title)
        for k, n in c.most_common():
            if n >= min_n:
                print(f"  {str(k):44s} n={n:5d} {n / len(pool):5.0%}  "
                      f"win {w[k] / n:4.0%}")
        print()

    table(f"L1 opening ({race})", lambda r: r["path"][0], mine)
    print("did the early action hurt their economy? (worker kills by 6:00)")
    for l2 in ("quiet", "harass", "pressure", "all_in"):
        pool = [r for r in mine if r["path"][1] == l2]
        for lo, hi, nm in ((0, 0, "0"), (1, 3, "1-3"), (4, 999, "4+")):
            q = [r for r in pool if lo <= r["wkills_6"] <= hi]
            if len(q) >= 25:
                print(f"  {l2:9s} kills {nm:4s} n={len(q):5d}  "
                      f"win {sum(r['won'] for r in q) / len(q):4.0%}")
    print()
    table("L1 -> L2 early action", lambda r: r["path"][:2], mine)
    table("L1 -> L2 -> L3 midgame", lambda r: r["path"][:3], mine, 40)
    for o in "TPZ":
        table(f"L1 -> L2 vs {o}", lambda r: r["path"][:2],
              [r for r in mine if r["opp_race"] == o], 30)
    # branch probabilities conditional on what the opponent opened with
    table("our L2 given enemy L1 (enemy opening -> our early action)",
          lambda r: (next(x for x in games[r["replay"]]
                          if x is not r)["path"][0], r["path"][1]),
          [r for r in mine if r["replay"] in games], 40)

    print("why did the winner win (all races)")
    hits, none = Counter(), 0
    for g in games.values():
        w = next((x for x in g if x["won"]), None)
        l = next((x for x in g if not x["won"]), None)
        if w is None or l is None:
            continue
        flags = [k for k, fn in WHY.items() if fn(w, l)]
        # the same test on the loser = how often the flag is misleading
        for k in flags:
            hits[k, "w"] += 1
        for k, fn in WHY.items():
            if fn(l, w):
                hits[k, "l"] += 1
        none += not flags
    n = len(games)
    for k in WHY:
        print(f"  {k:24s} true for winner {hits[k, 'w'] / n:4.0%}   "
              f"true for loser {hits[k, 'l'] / n:4.0%}")
    print(f"\n  telemetry check: {none} of {n} wins ({none / n:.0%}) "
          f"match no explanation")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "report"
    if cmd == "extract":
        n = int(sys.argv[2]) if len(sys.argv) > 2 else 2000
        extract(n)
    elif cmd == "tree":
        tree(sys.argv[2] if len(sys.argv) > 2 else "T")
    else:
        report(sys.argv[2] if len(sys.argv) > 2 else "T")
