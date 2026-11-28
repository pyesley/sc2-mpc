"""pro_responses — what do expert Terrans build after they see each
enemy unit?

    python -m mining.pro_responses [N_REPLAYS]

For every Terran player and every checkpoint (6:00, 8:00, 10:00, 12:00)
we note which enemy unit types are "prominent" (at least two alive and
15% or more of the enemy army's value) and what the Terran produced in
the following three minutes, as shares of the value produced. For each
enemy unit the report compares those shares with the same matchup and
time when that unit was NOT prominent: lift = share with / share
without. A lift well above 1 is the experts' response to that unit.
"""
from __future__ import annotations

import glob
import os
import random
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor

from . import gamerec_data as gd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FPS = 22.4
MARKS = (360, 480, 600, 720)
WINDOW = 180
SKIP = {"SCV", "MULE", "PROBE", "DRONE", "LARVA", "EGG", "OVERLORD",
        "OVERSEER", "BROODLING", "LOCUST", "LOCUSTMP", "INTERCEPTOR",
        "ADEPTPHASESHIFT", "KD8CHARGE", "AUTOTURRET", "QUEEN", "CHANGELING",
        "OVERLORDTRANSPORT", "OBSERVER", "WARPPRISM", "BANELINGCOCOON",
        "RAVAGERCOCOON", "OVERLORDCOCOON", "BROODLORDCOCOON", "LURKERMPEGG",
        "DISRUPTORPHASED", "ORACLESTASISTRAP", "LOCUSTMPFLYING",
        "TRANSPORTOVERLORDCOCOON", "POINTDEFENSEDRONE", "NUKE"}


def watch(path):
    try:
        import sc2reader
        r = sc2reader.load_replay(path, load_level=3)
    except Exception:
        return []
    ps = [p for p in r.players
          if getattr(p, "play_race", None) in ("Terran", "Protoss", "Zerg")]
    if len(ps) != 2:
        return []
    T = r.frames / FPS
    race = {p.pid: p.play_race[0] for p in ps}
    born = defaultdict(list)          # pid -> [(t, name, uid)]
    died = {}
    for ev in r.tracker_events:
        n = ev.name
        if n == "UnitBornEvent":
            pid = getattr(ev, "control_pid", 0)
            if pid in race:
                nm = gd.norm(ev.unit_type_name)
                nm = gd.MERGE.get(nm, nm)
                if nm not in SKIP and gd.known(nm) and gd.cat(nm) == "A":
                    born[pid].append((ev.frame / FPS, nm, ev.unit_id))
        elif n == "UnitDiedEvent":
            died[ev.unit_id] = ev.frame / FPS
    rows = []
    for p in ps:
        if p.play_race != "Terran":
            continue
        me = p.pid
        en = [q.pid for q in ps if q.pid != me][0]
        for M in MARKS:
            if T < M + WINDOW:
                continue
            alive = Counter(nm for t, nm, uid in born[en]
                            if t <= M and died.get(uid, 1e9) > M)
            tot = sum(gd.value(k) * v for k, v in alive.items())
            if tot < 600:
                continue
            prom = [k for k, v in alive.items()
                    if v >= 2 and gd.value(k) * v >= 0.15 * tot]
            made = Counter()
            for t, nm, uid in born[me]:
                if M < t <= M + WINDOW:
                    made[nm] += gd.value(nm)
            mv = sum(made.values())
            if mv < 400:
                continue
            rows.append((race[en], M, prom,
                         {k: v / mv for k, v in made.items()}))
    return rows


def main(n: int) -> None:
    files = glob.glob(os.path.join(ROOT, "replays_pro", "**", "*.SC2Replay"),
                      recursive=True)
    random.seed(5)
    files = random.sample(files, min(n, len(files)))
    with ProcessPoolExecutor(16) as ex:
        rows = [x for part in ex.map(watch, files, chunksize=8) for x in part]
    print(f"{len(rows)} Terran production windows from {len(files)} expert "
          f"replays\n")
    by_race = defaultdict(list)
    for r in rows:
        by_race[r[0]].append(r)
    for er in "TPZ":
        rs = by_race[er]
        units = Counter(u for r in rs for u in r[2])
        base_all = defaultdict(float)
        for r in rs:
            for k, v in r[3].items():
                base_all[k] += v / len(rs)
        top = ", ".join(f"{gd.short(k, 9)} {v:.0%}" for k, v in sorted(
            base_all.items(), key=lambda kv: -kv[1])[:8])
        print(f"=== enemy {er}: {len(rs)} windows. What Terrans make "
              f"overall (share of value): {top}")
        for e, n_with in units.most_common():
            if n_with < 60:
                continue
            w = [r for r in rs if e in r[2]]
            wo = [r for r in rs if e not in r[2]]
            if len(wo) < 60:
                continue
            sw, so = defaultdict(float), defaultdict(float)
            for r in w:
                for k, v in r[3].items():
                    sw[k] += v / len(w)
            for r in wo:
                for k, v in r[3].items():
                    so[k] += v / len(wo)
            up = sorted(((sw[k] / max(so[k], 0.004), k) for k in sw
                         if sw[k] >= 0.03), reverse=True)
            down = sorted(((sw[k] / max(so[k], 0.004), k) for k in so
                           if so[k] >= 0.05))
            ups = ", ".join(f"{gd.short(k, 9)} {sw[k]:.0%} (x{l:.1f})"
                            for l, k in up[:4] if l >= 1.25)
            dns = ", ".join(f"{gd.short(k, 9)} {sw[k]:.0%} (x{l:.1f})"
                            for l, k in down[:3] if l <= 0.8)
            print(f"  enemy {e:14s} n={n_with:4d}  MORE: {ups or '-'}")
            print(f"  {'':14s}          LESS: {dns or '-'}")
        print()


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 4000)
