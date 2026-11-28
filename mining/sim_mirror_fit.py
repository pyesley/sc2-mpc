"""Simulator against the game for plain machine-controlled fights replayed from the recorded contact
position: mean error with and without the mirrored controller rules. python mining/sim_mirror_fit.py TAG.."""
import sys, json, os, collections, torch
sys.path.insert(0, "/home/pyesley/sc2-mpc")
from mining.fightsim import Sim, UNITS, _value
rows = []
for t in sys.argv[1:]:
    p = f"/home/pyesley/sc2-mpc/mining/arena_results/{t}/trials.jsonl"
    if os.path.exists(p): rows += [json.loads(l) for l in open(p)]
rows = [r for r in rows if r.get("contact", {}).get("units") and r["control"] == "machine" and r["posture"] != "waves"]
cells = collections.defaultdict(list)
for r in rows: cells[(r["key"], r["them_key"], r["posture"], r["up_us"], r["up_them"])].append(r)
print(len(rows), "fights,", len(cells), "match-ups")
res = collections.defaultdict(list)
for k, rs in cells.items():
    arena = sum(r["margin"] for r in rs) / len(rs)
    for mir in (False, True):
        for ke in (0.2, 0.4, 0.6):
            ms = []
            for r in rs[:3]:
                un = [u for u in r["contact"]["units"] if u["name"] in UNITS]
                base = Sim(None, None, units=un, up_us=k[3], up_them=k[4], ctrl_us="machine", B=1, device="cuda", kite_eff=ke, mirror=mir)
                out = base.fork(0, 48, jitter=0.15, seed=5).run(90.0)
                v0u = sum(_value(n) * c for n, c in r["start_us"].items()); v0t = sum(_value(n) * c for n, c in r["start_them"].items())
                ms.append(float((((v0t - out["v_them"]) - (v0u - out["v_us"])) / max(1, v0u)).mean()))
            res[(mir, ke)].append((k, arena, sum(ms) / len(ms)))
def stats(v):
    n = len(v)
    if not n: return "   -"
    mae = sum(abs(a - s) for _, a, s in v) / n
    sign = sum((a > 0) == (s > 0) for _, a, s in v) / n
    return f"{mae:.3f} / {sign:4.0%} (n={n})"
print(f"{'mirror':>7s} {'kite_eff':>8s}   {'all: error / same winner':>28s}   {'enemy upgraded':>24s}   {'enemy with Banelings':>24s}")
for (mir, ke), v in sorted(res.items()):
    up = [x for x in v if x[0][4]]
    bn = [x for x in v if any("BANELING" in r["start_them"] for r in cells[x[0]])]
    print(f"{str(mir):>7s} {ke:8.1f}   {stats(v):>28s}   {stats(up):>24s}   {stats(bn):>24s}")
worst = sorted(res[(True, 0.4)], key=lambda x: -abs(x[1] - x[2]))[:8]
print("\nworst with mirror, kite_eff 0.4:")
for k, a, s_ in worst: print(f"   game {a:+.2f} sim {s_:+.2f}   {k}")
