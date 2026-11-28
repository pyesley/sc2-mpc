"""pro_production — how many Barracks, Factories and Starports do expert
Terrans have at each minute, and how does our bot compare?

    python -m mining.pro_production [N_EXPERT_REPLAYS] [OUR_RUN ...]

Counts buildings started and still standing at each minute mark (a
building under construction counts from the moment it is placed), plus
add-ons and Command Centers. A game only contributes to the minutes it
lasted.
"""
from __future__ import annotations

import glob
import json
import os
import random
import statistics as st
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FPS = 22.4
MARKS = list(range(120, 901, 60))
KIND = {"Barracks": "B", "Factory": "F", "Starport": "S",
        "CommandCenter": "C"}
OUR_RUNS = ["fable_v61_hd_defaults", "fable_v69_hd_cap30", "fable_v74_hd_cap30b",
            "fable_v56_hd_all_nr"]


def count(events, pid):
    built = []                       # (kind, t_start, uid)
    died = {}
    for ev in events:
        n = ev.name
        if n in ("UnitInitEvent", "UnitBornEvent"):
            if getattr(ev, "control_pid", 0) != pid:
                continue
            nm = ev.unit_type_name
            k = KIND.get(nm)
            if k is None:
                if nm.endswith("Reactor"):
                    k = "R"
                elif nm.endswith("TechLab"):
                    k = "T"
                else:
                    continue
            built.append((k, ev.frame / FPS, ev.unit_id))
        elif n == "UnitDiedEvent":
            died[ev.unit_id] = ev.frame / FPS
    out = {}
    for T in MARKS:
        c = defaultdict(int)
        for k, t, uid in built:
            if t <= T and died.get(uid, 1e9) > T:
                c[k] += 1
        out[T] = dict(c)
    first = {}
    for k, t, uid in sorted(built, key=lambda x: x[1]):
        first.setdefault(k, []).append(t)
    return out, {k: v[:8] for k, v in first.items()}


def pro(path):
    try:
        import sc2reader
        r = sc2reader.load_replay(path, load_level=3)
    except Exception:
        return []
    ps = [p for p in r.players
          if getattr(p, "play_race", None) in ("Terran", "Protoss", "Zerg")]
    if len(ps) != 2:
        return []
    rows = []
    for p in ps:
        if p.play_race != "Terran":
            continue
        opp = [q for q in ps if q.pid != p.pid][0].play_race[0]
        c, first = count(r.tracker_events, p.pid)
        rows.append(dict(who="pro", opp=opp, T=r.frames / FPS, c=c, first=first))
    return rows


def ours(args):
    run, logf = args
    race = None
    T = 0
    for line in open(logf):
        if '"plan_change"' in line and race is None:
            race = json.loads(line).get("opp_race")
        elif '"outcome"' in line:
            d = json.loads(line)
            if d["kind"] == "outcome":
                T = d["t"]
    reps = glob.glob(os.path.join(ROOT, "mining", "replays", run,
                                  os.path.basename(logf)[:4] + "_*.SC2Replay"))
    if not reps or not T:
        return []
    try:
        from mining.game_report import load_replay
        rp = load_replay(reps[0])
    except Exception:
        return []
    c, first = count(rp.tracker_events, 1)
    return [dict(who="us", opp=race or "?", T=T, c=c, first=first)]


def table(title, rows):
    print(f"\n{title}  ({len(rows)} player-games)")
    print("  time   n     Barracks   Factory   Starport   all three   "
          "reactors  tech labs   bases   production per base")
    for T in MARKS:
        g = [r["c"][T] for r in rows if r["T"] >= T]
        if len(g) < 8:
            continue
        m = lambda k: st.mean(x.get(k, 0) for x in g)
        tot = [x.get("B", 0) + x.get("F", 0) + x.get("S", 0) for x in g]
        bases = st.mean(max(1, x.get("C", 1)) for x in g)
        print(f"  {T // 60:2d}:00 {len(g):5d}   {m('B'):5.1f}     {m('F'):5.1f}     "
              f"{m('S'):5.1f}      {st.mean(tot):5.1f}      {m('R'):5.1f}     "
              f"{m('T'):5.1f}     {bases:4.1f}       {st.mean(tot) / bases:4.1f}")


def firsts(title, rows):
    print(f"\n{title}: when the n-th building is started (median, m:ss; "
          f"share of games that built it)")
    mm = lambda t: f"{int(t) // 60}:{int(t) % 60:02d}"
    for k, name in (("B", "Barracks"), ("F", "Factory"), ("S", "Starport")):
        cells = []
        for i in range(6):
            ts = [r["first"][k][i] for r in rows
                  if k in r["first"] and len(r["first"][k]) > i]
            if len(ts) >= max(8, 0.1 * len(rows)):
                cells.append(f"#{i + 1} {mm(st.median(ts))} ({len(ts) / len(rows):.0%})")
        print(f"  {name:9s} " + "   ".join(cells))


if __name__ == "__main__":
    args = sys.argv[1:]
    n = int(args[0]) if args and args[0].isdigit() else 2500
    runs = [a for a in args if not a.isdigit()] or OUR_RUNS
    files = glob.glob(os.path.join(ROOT, "replays_pro", "**", "*.SC2Replay"),
                      recursive=True)
    random.seed(11)
    files = random.sample(files, min(n, len(files)))
    jobs = [(r, f) for r in runs for f in sorted(glob.glob(
        os.path.join(ROOT, "mining", "event_logs", r, "g*.jsonl")))]
    with ProcessPoolExecutor(16) as ex:
        P = [x for rows in ex.map(pro, files, chunksize=8) for x in rows]
        U = [x for rows in ex.map(ours, jobs, chunksize=4) for x in rows]
    table("EXPERT TERRANS, all matchups", P)
    table("OUR BOT (vs Harder, tonight's defaults)", U)
    table("EXPERT TERRANS vs Terran", [r for r in P if r["opp"] == "T"])
    table("OUR BOT vs Terran", [r for r in U if r["opp"] == "T"])
    firsts("EXPERT TERRANS, all matchups", P)
    firsts("EXPERT TERRANS vs Terran", [r for r in P if r["opp"] == "T"])
    firsts("OUR BOT, all matchups", U)
    firsts("OUR BOT vs Terran", [r for r in U if r["opp"] == "T"])
