"""pro_raids — do experts kill off secondary bases, and what sets up a
raid that works?

    python -m mining.pro_raids extract [N]   # N random expert replays
                                             # (default 5000) -> pro_raids.jsonl
    python -m mining.pro_raids report

An "incident" is a burst of deaths at a defender's base that is NOT its
main: defender workers killed by the enemy, attacking army units killed
there, or both, with gaps of at most 15 s. For each one we record what
died, which unit types did the killing, how much static defence stood
there, how old the base was, whether a fight was going on somewhere else
on the map at the same time, and both armies' size.

  raid     few attackers seen (at most 12 units killing or dying) and
           little army lost on either side (under 1,500 resources)
  battle   anything bigger: the main armies met at that base

A raid "works" when it kills 6 or more workers or the town hall dies.
Incidents in the last 90 s of a game are left out (the final collapse).

Replays only carry deaths and births with positions, not where every
unit stood, so the number of attackers is a lower bound (units that
neither killed nor died are invisible) and "the defender's army was
away" is inferred from fighting elsewhere at the same moment.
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

from . import gamerec_data as gd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPLAY_DIR = os.path.join(ROOT, "replays_pro")
OUT = os.path.join(ROOT, "mining", "pro_raids.jsonl")
FPS = 22.4
BASE_R = 14.0
GAP_S = 15.0
STATIC = {"BUNKER", "PHOTONCANNON", "SHIELDBATTERY", "SPINECRAWLER",
          "SPORECRAWLER", "MISSILETURRET", "PLANETARYFORTRESS"}
NOT_ARMY = {"LARVA", "EGG", "OVERLORD", "OVERSEER", "BROODLING", "LOCUST",
            "LOCUSTMP", "LOCUSTMPFLYING", "CHANGELING", "INTERCEPTOR",
            "ADEPTPHASESHIFT", "KD8CHARGE", "AUTOTURRET", "CREEPTUMOR",
            "CREEPTUMORBURROWED", "CREEPTUMORQUEEN", "OVERLORDTRANSPORT",
            "OVERLORDCOCOON", "BANELINGCOCOON", "RAVAGERCOCOON",
            "BROODLORDCOCOON", "TRANSPORTOVERLORDCOCOON", "QUEEN",
            "FORCEFIELD", "DISRUPTORPHASED", "ORACLESTASISTRAP",
            "POINTDEFENSEDRONE", "NUKE", "PARASITICBOMBDUMMY"}
WORKERS = {"SCV", "PROBE", "DRONE"}


def _kind(name: str) -> str:
    """W worker, T town hall, S static defence, A army, X other."""
    if name in WORKERS:
        return "W"
    if name in gd.TOWNHALL:
        return "T"
    if name in STATIC:
        return "S"
    if name in NOT_ARMY or name == "MULE":
        return "X"
    try:
        return "A" if gd.cat(name) == "A" else "X"
    except Exception:
        return "X"


def watch(path: str):
    try:
        import sc2reader
        r = sc2reader.load_replay(path, load_level=3)
    except Exception:
        return None
    ps = [p for p in r.players
          if getattr(p, "play_race", None) in ("Terran", "Protoss", "Zerg")]
    if len(ps) != 2:
        return None
    T = r.frames / FPS
    if T < 360:
        return None
    race = {p.pid: p.play_race[0] for p in ps}
    pids = list(race)
    winner = None
    try:
        winner = r.winner.players[0].pid
    except Exception:
        pass
    units = {}                       # uid -> [type, pid, t, x, y]
    bases = defaultdict(list)        # pid -> [{t, x, y, uid, dead}]
    statics = defaultdict(list)      # pid -> [(t, x, y, uid)]
    deaths = []                      # (t, uid, type, kind, owner, kpid, kuid, x, y)
    dead_t = {}
    stats = defaultdict(list)        # pid -> [(t, army, workers)]
    for ev in r.tracker_events:
        n = ev.name
        if n in ("UnitBornEvent", "UnitInitEvent"):
            pid = getattr(ev, "control_pid", 0)
            if pid not in race:
                continue
            name = gd.norm(ev.unit_type_name)
            t = ev.frame / FPS
            units[ev.unit_id] = [name, pid, t, ev.x, ev.y]
            k = _kind(name)
            if k == "T":
                if not any(math.hypot(b["x"] - ev.x, b["y"] - ev.y) < 6
                           and b["dead"] is None for b in bases[pid]):
                    bases[pid].append({"t": t, "x": ev.x, "y": ev.y,
                                       "uid": ev.unit_id, "dead": None})
            if k == "S":
                statics[pid].append((t, ev.x, ev.y, ev.unit_id))
        elif n == "UnitTypeChangeEvent":
            u = units.get(ev.unit_id)
            if u is not None:
                u[0] = gd.norm(ev.unit_type_name)
        elif n == "UnitDiedEvent":
            u = units.get(ev.unit_id)
            if u is None:
                continue
            t = ev.frame / FPS
            dead_t[ev.unit_id] = t
            name, owner = u[0], u[1]
            k = _kind(name)
            for b in bases[owner]:
                if b["uid"] == ev.unit_id:
                    b["dead"] = t
            kpid = getattr(ev, "killer_pid", None)
            if kpid is None or kpid == owner or kpid not in race:
                continue
            deaths.append((t, ev.unit_id, name, k, owner, kpid,
                           getattr(ev, "killing_unit_id", None), ev.x, ev.y))
        elif n == "PlayerStatsEvent":
            if ev.pid in race:
                stats[ev.pid].append((
                    ev.frame / FPS,
                    ev.minerals_used_active_forces
                    + ev.vespene_used_active_forces,
                    ev.workers_active_count))

    def stat_at(pid, t):
        best = (0, 0, 0)
        for row in stats[pid]:
            if row[0] <= t:
                best = row
            else:
                break
        return best

    out = []
    for D in pids:
        A = [p for p in pids if p != D][0]
        bl = sorted(bases[D], key=lambda b: b["t"])
        if len(bl) < 2:
            continue
        main = bl[0]
        per_base = defaultdict(list)
        for d in deaths:
            t, uid, name, k, owner, kpid, kuid, x, y = d
            if t > T - 90:
                continue
            best, bd = None, BASE_R
            for i, b in enumerate(bl[1:], start=1):
                if b["t"] > t or (b["dead"] is not None and b["dead"] < t - 60):
                    continue
                dd = math.hypot(b["x"] - x, b["y"] - y)
                if dd < bd:
                    best, bd = i, dd
            if best is None:
                continue
            if (owner == D and k in ("W", "A", "S", "T")) or (
                    owner == A and k == "A"):
                per_base[best].append(d)
        for i, ds in per_base.items():
            ds.sort()
            groups, cur = [], [ds[0]]
            for d in ds[1:]:
                if d[0] - cur[-1][0] <= GAP_S:
                    cur.append(d)
                else:
                    groups.append(cur)
                    cur = [d]
            groups.append(cur)
            b = bl[i]
            for g in groups:
                t0, t1 = g[0][0], g[-1][0]
                wk = sum(1 for d in g if d[4] == D and d[3] == "W")
                a_lost = [d for d in g if d[4] == A]
                d_army = [d for d in g if d[4] == D and d[3] == "A"]
                if wk < 1 and len(a_lost) < 2:
                    continue
                killers = Counter()
                kuids = set()
                for d in g:
                    if d[4] == D and d[6] is not None:
                        ku = units.get(d[6])
                        if ku is not None and ku[1] == A:
                            kuids.add(d[6])
                            if d[3] == "W":
                                killers[gd.MERGE.get(ku[0], ku[0])] += 1
                seen = kuids | {d[1] for d in a_lost}
                seen_val = sum(gd.value(units[u][0]) for u in seen
                               if u in units)
                th_died = (b["dead"] is not None
                           and t0 - 5 <= b["dead"] <= t1 + 45)
                n_static = sum(
                    1 for (ts, x, y, uid) in statics[D]
                    if ts <= t0 and dead_t.get(uid, 1e9) > t0
                    and math.hypot(x - b["x"], y - b["y"]) <= 12)
                else_val = 0
                else_d_army = 0
                for d in deaths:
                    if not (t0 - 25 <= d[0] <= t1 + 10) or d[3] != "A":
                        continue
                    if math.hypot(d[7] - b["x"], d[8] - b["y"]) <= 30:
                        continue
                    v = gd.value(d[2])
                    else_val += v
                    if d[4] == D:
                        else_d_army += v
                sa, sd = stat_at(A, t0), stat_at(D, t0)
                a_lost_v = sum(gd.value(d[2]) for d in a_lost)
                d_army_v = sum(gd.value(d[2]) for d in d_army)
                kind = ("raid" if len(seen) <= 12
                        and a_lost_v + d_army_v < 1500 else "battle")
                out.append({
                    "replay": os.path.basename(path)[:-10], "T": round(T),
                    "A": race[A], "D": race[D], "a_won": winner == A,
                    "t": round(t0), "dur": round(t1 - t0),
                    "base": i + 1, "base_age": round(t0 - b["t"]),
                    "d_main": round(math.hypot(b["x"] - main["x"],
                                               b["y"] - main["y"])),
                    "wk": wk, "th_died": bool(th_died),
                    "a_lost": len(a_lost), "a_lost_v": a_lost_v,
                    "d_army": len(d_army), "d_army_v": d_army_v,
                    "seen": len(seen), "seen_v": seen_val,
                    "killers": dict(killers.most_common(4)),
                    "static": n_static, "else_v": else_val,
                    "else_d_army": else_d_army,
                    "army_a": sa[1], "army_d": sd[1], "workers_d": sd[2],
                    "kind": kind, "d_bases": sum(
                        1 for x in bl if x["t"] <= t0
                        and (x["dead"] is None or x["dead"] > t0)),
                })
    # one marker row per player so games without incidents are counted
    for D in pids:
        out.append({"replay": os.path.basename(path)[:-10], "T": round(T),
                    "D": race[D], "A": race[[p for p in pids if p != D][0]],
                    "kind": "game", "n_bases": len(bases[D]),
                    "a_won": winner is not None and winner != D})
    return out


def extract(n: int) -> None:
    files = glob.glob(os.path.join(REPLAY_DIR, "**", "*.SC2Replay"),
                      recursive=True)
    random.seed(7)
    files = random.sample(files, min(n, len(files)))
    done = 0
    with ProcessPoolExecutor(20) as ex, open(OUT, "w") as f:
        for rows in ex.map(watch, files, chunksize=16):
            if rows:
                done += 1
                for r in rows:
                    f.write(json.dumps(r) + "\n")
    print(f"{done} replays -> {OUT}")


def _rate(rows, pred):
    n = len(rows)
    return (sum(1 for r in rows if pred(r)) / n if n else 0.0), n


def report() -> None:
    import statistics as st
    rows = [json.loads(l) for l in open(OUT)]
    games = [r for r in rows if r["kind"] == "game"]
    inc = [r for r in rows if r["kind"] != "game"]
    n_pg = len(games)
    print(f"{n_pg} player-games (as defender) from {n_pg // 2} expert replays")

    by_def = defaultdict(list)
    for r in inc:
        by_def[(r["replay"], r["D"], r["A"])].append(r)
    def share(pred):
        return sum(1 for g in games if any(
            pred(r) for r in by_def.get((g["replay"], g["D"], g["A"]), []))
        ) / n_pg
    print("\nHOW OFTEN (share of player-games in which the player's "
          "secondary bases suffered ...)")
    print(f"  any worker kills by the enemy            {share(lambda r: r['wk'] >= 1):5.0%}")
    print(f"  a burst of 4+ workers killed             {share(lambda r: r['wk'] >= 4):5.0%}")
    print(f"  a burst of 8+ workers killed             {share(lambda r: r['wk'] >= 8):5.0%}")
    print(f"  a secondary town hall destroyed (not the final 90 s) "
          f"{share(lambda r: r['th_died']):5.0%}")
    print(f"  ... by a small raid, not a battle         "
          f"{share(lambda r: r['kind'] == 'raid' and (r['wk'] >= 6 or r['th_died'])):5.0%}")
    per = [len([r for r in v if r["wk"] >= 1]) for v in by_def.values()]
    print(f"  incidents with worker kills per affected player-game: "
          f"median {st.median(per) if per else 0}")

    raids = [r for r in inc if r["kind"] == "raid"]
    ok = lambda r: r["wk"] >= 6 or r["th_died"]
    print(f"\nRAIDS on secondary bases: {len(raids)} "
          f"(battles at secondary bases: {len(inc) - len(raids)})")
    p, n = _rate(raids, ok)
    print(f"  worked (6+ workers or the town hall): {p:.0%} of {n}; "
          f"median workers killed {st.median(r['wk'] for r in raids)}, "
          f"median attackers lost {st.median(r['a_lost'] for r in raids)}")

    def table(title, key, order=None):
        print(f"\n  {title}")
        groups = defaultdict(list)
        for r in raids:
            k = key(r)
            if k is not None:
                groups[k].append(r)
        keys = order or sorted(groups, key=lambda k: -len(groups[k]))
        for k in keys:
            g = groups.get(k, [])
            if len(g) < 25:
                continue
            p, n = _rate(g, ok)
            print(f"    {str(k):24s} n={n:5d}  worked {p:4.0%}  "
                  f"workers killed mean {st.mean(r['wk'] for r in g):4.1f}  "
                  f"attackers lost mean {st.mean(r['a_lost'] for r in g):4.1f}  "
                  f"raider won game {sum(r['a_won'] for r in g) / n:4.0%}")

    table("fighting elsewhere on the map at the same moment (army value "
          "dying 30+ tiles away)",
          lambda r: "none" if r["else_v"] < 200 else
          "some (200-1000)" if r["else_v"] < 1000 else "big (1000+)",
          ["none", "some (200-1000)", "big (1000+)"])
    table("static defence standing at the base",
          lambda r: "0" if r["static"] == 0 else "1" if r["static"] == 1
          else "2+", ["0", "1", "2+"])
    table("which base", lambda r: "natural (2nd)" if r["base"] == 2 else
          "third" if r["base"] == 3 else "4th or later",
          ["natural (2nd)", "third", "4th or later"])
    table("age of the base when hit",
          lambda r: "under 90 s" if r["base_age"] < 90 else
          "90 s - 4 min" if r["base_age"] < 240 else "over 4 min",
          ["under 90 s", "90 s - 4 min", "over 4 min"])
    table("game time", lambda r: "before 5:00" if r["t"] < 300 else
          "5:00-8:00" if r["t"] < 480 else "8:00-12:00" if r["t"] < 720
          else "after 12:00",
          ["before 5:00", "5:00-8:00", "8:00-12:00", "after 12:00"])
    table("attackers seen (killing or dying; a lower bound)",
          lambda r: "1-2" if r["seen"] <= 2 else "3-5" if r["seen"] <= 5
          else "6-12", ["1-2", "3-5", "6-12"])
    table("raider's army against the defender's at that moment",
          lambda r: None if r["army_d"] <= 0 else
          "smaller (<0.8)" if r["army_a"] < 0.8 * r["army_d"] else
          "about equal" if r["army_a"] <= 1.25 * r["army_d"] else
          "bigger (>1.25)",
          ["smaller (<0.8)", "about equal", "bigger (>1.25)"])
    table("defender's soldiers died at the base (it was defended)",
          lambda r: "none" if r["d_army"] == 0 else "1-3" if r["d_army"] <= 3
          else "4+", ["none", "1-3", "4+"])
    table("unit that killed most workers (all races)",
          lambda r: max(r["killers"], key=r["killers"].get)
          if r["killers"] else None)
    print("\n  TERRAN raiders only")
    traids = [r for r in raids if r["A"] == "T"]
    raids_all, raids[:] = list(raids), traids
    table("unit that killed most workers",
          lambda r: max(r["killers"], key=r["killers"].get)
          if r["killers"] else None)
    table("fighting elsewhere at the same moment",
          lambda r: "none" if r["else_v"] < 200 else "some or big",
          ["none", "some or big"])
    table("static defence at the base",
          lambda r: "0" if r["static"] == 0 else "1+", ["0", "1+"])
    raids[:] = raids_all

    print("\nDOES IT WIN GAMES? raider's result by raids that worked "
          "against that defender (association, not proof)")
    cnt = Counter()
    for g in games:
        k = sum(1 for r in by_def.get((g["replay"], g["D"], g["A"]), [])
                if r["kind"] == "raid" and ok(r))
        cnt[(min(k, 3), g["a_won"])] += 1
    for k in range(4):
        w, l = cnt[(k, True)], cnt[(k, False)]
        if w + l:
            print(f"    {k}{'+' if k == 3 else ' '} worked raids: raider "
                  f"won {w / (w + l):4.0%} of {w + l}")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "report"
    if cmd == "extract":
        extract(int(sys.argv[2]) if len(sys.argv) > 2 else 5000)
    else:
        report()
