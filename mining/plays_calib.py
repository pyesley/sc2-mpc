"""Does the simulator rank the plays the way the game does?
python mining/plays_calib.py [TAG ...]   (default: plays)
For every arena fight with a recorded contact position: what the simulator expects of fighting on and
of each play from that position; next to what the forced plays really did."""
import sys, json, os, collections
sys.path.insert(0, "/home/pyesley/sc2-mpc")
import torch
from mining.fightsim import Sim, UNITS
from mining.planner import Playbook, PLAYS
tags = sys.argv[1:] or ["plays"]
rows = []
for t in tags:
    rows += [json.loads(l) for l in open(f"/home/pyesley/sc2-mpc/mining/arena_results/{t}/trials.jsonl")]
PB = Playbook()
dev = "cuda" if torch.cuda.is_available() else "cpu"
real = collections.defaultdict(list); pred = collections.defaultdict(lambda: collections.defaultdict(list))
wins = collections.defaultdict(list)
for r in rows:
    sc = r["them_key"]; real[(sc, r["control"])].append(r["margin"]); wins[(sc, r["control"])].append(r["winner"] == "us")
    un = [u for u in r.get("contact", {}).get("units", []) if u["name"] in UNITS]
    if not un or r["control"] == "playbook": continue
    base = Sim(None, None, units=un, up_us=r["up_us"], up_them=r["up_them"], ctrl_us="machine", B=1, device=dev)
    res = PB.choose(lambda B, seed: base.fork(0, B, jitter=0.15, seed=seed), seed=1)
    for k, v in res["margins"].items(): pred[sc][k].append(v)
    pred[sc]["_choice"].append(res["play"] or "fight")
mean = lambda v: sum(v) / len(v) if v else float("nan")
names = list(PLAYS)
pairs = []
for sc in sorted({k[0] for k in real}):
    print(f"\n{sc}   (controller alone: real {mean(real[(sc,'machine')]):+.2f}, won {sum(wins[(sc,'machine')])}/{len(wins[(sc,'machine')])}; simulator {mean(pred[sc]['fight']):+.2f})")
    print(f"   {'play':14s} {'real gain':>10s} {'won':>6s} {'sim gain':>10s}")
    for n in names:
        rg = mean(real[(sc, 'play-' + n)]) - mean(real[(sc, 'machine')])
        sg = mean(pred[sc][n]) - mean(pred[sc]['fight'])
        w = wins[(sc, 'play-' + n)]
        print(f"   {n:14s} {rg:+10.2f} {sum(w):>3d}/{len(w):<2d} {sg:+10.2f}")
        if rg == rg and sg == sg: pairs.append((sg, rg))
    pb = real[(sc, 'playbook')]
    if pb:
        w = wins[(sc, 'playbook')]
        print(f"   {'PLAYBOOK':14s} {mean(pb) - mean(real[(sc,'machine')]):+10.2f} {sum(w):>3d}/{len(w):<2d}   simulator would choose: {dict(collections.Counter(pred[sc]['_choice']))}")
        ch = collections.Counter(p[1] for r in rows if r['them_key'] == sc and r['control'] == 'playbook' for p in r.get('plans', []))
        print(f"   {'':14s} what it chose in the game: {dict(ch)}")
if len(pairs) > 2:
    import statistics as st
    xs, ys = zip(*pairs)
    mx, my = mean(xs), mean(ys)
    cov = sum((x - mx) * (y - my) for x, y in pairs); vx = sum((x - mx) ** 2 for x in xs); vy = sum((y - my) ** 2 for y in ys)
    print(f"\n{len(pairs)} (scenario, play) pairs: correlation of simulator gain with real gain {cov / (vx * vy) ** 0.5:+.2f}; "
          f"slope {cov / vx:+.2f}; sign agrees in {sum((x > 0) == (y > 0) for x, y in pairs)}/{len(pairs)}; mean sim gain {mx:+.2f}, mean real gain {my:+.2f}")
