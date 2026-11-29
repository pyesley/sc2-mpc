"""Ladder table: python queue/ladder.py [-v]  — finished games of the ladder waves, grouped by level and arm."""
import glob, os, json, collections, math, sys
ROOT = "/home/pyesley/sc2-mpc/mining/event_logs"
LEVEL = {"VH": "Very Hard", "CV": "Cheat Vision", "CM": "Cheat Money", "CI": "Cheat Insane"}
SKIP = {"d_2_CM"}          # cut short by the reboot at 18:52 on 2026-11-28; replayed as d_2b_CM
ARM = {"x": "control", "d": "+ detection", "m": "+ Medivac ratio (void)", "n": "+ Medivacs direct", "a": "+ attack at 4:1",
       "f": "+ controller at home", "b": "with crash", "t": "+ timing by race",
       "h": "no max-supply attack", "e": "attack at 1.5:1",
       "y": "detection default (new control)", "q": "+ enemy model, bar 1.2", "r": "+ enemy model, bar 1.0"}
def arm_of(run):
    p, rnd, a = run.split("_")
    if p == "v": return ("Very Hard", {"G0M0": "with crash", "GSM0": "with crash", "0000": "old defaults"}[a])
    if p == "x" and rnd == "1": return (LEVEL[a], "with crash")
    return (LEVEL[a], ARM[p])
def wilson(k, n, z=1.96):
    if n == 0: return (0, 0)
    p = k / n; d = 1 + z * z / n; c = p + z * z / (2 * n); h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return ((c - h) / d, (c + h) / d)
G = collections.defaultdict(list); waves = collections.defaultdict(list)
for d in sorted(glob.glob(f"{ROOT}/[a-z]_[0-9]*_*")):
    run = os.path.basename(d)
    if run in SKIP: continue
    try: key = arm_of(run)
    except Exception: continue
    w = n = 0
    for f in sorted(glob.glob(d + "/g*.jsonl")):
        g = dict(race="?", build="?", out=None, end=None, T=0)
        for l in open(f):
            if l.startswith('{"kind":"meta"'): g["build"] = json.loads(l)["env_overrides"].get("AI_BUILD", "?")
            elif '"kind":"matchup"' in l: g["race"] = json.loads(l)["race"]
            elif '"kind":"outcome"' in l:
                o = json.loads(l); g["out"] = o["outcome"]; g["end"] = o.get("end_reason"); g["T"] = o["t"]
        if g["out"]:
            G[key].append(g); n += 1; w += g["out"] == "WIN"
    waves[key].append(f"{run} {w}/{n}")
order = ["Very Hard", "Cheat Vision", "Cheat Money", "Cheat Insane"]
aord = ["old defaults", "with crash", "control", "+ detection"]
fmt = lambda L: (f"{sum(g['out']=='WIN' for g in L)}/{len(L)}" if L else "-")
print(f"{'level':13s} {"arm":32s} {'won':>9s} {'95% interval':>13s} {'unfin':>5s}   {'T':>6s} {'P':>6s} {'Z':>6s}   " + " ".join(f"{b:>7s}" for b in ("Rush", "Timing", "Power", "Macro", "Air")))
for key in sorted(G, key=lambda k: (order.index(k[0]) if k[0] in order else 9, aord.index(k[1]) if k[1] in aord else 9, k[1])):
    L = G[key]; k = sum(g["out"] == "WIN" for g in L); lo, hi = wilson(k, len(L))
    print(f"{key[0]:13s} {key[1]:32s} {k:3d}/{len(L):<3d} {100*k/len(L):3.0f}%  {100*lo:3.0f}-{100*hi:3.0f}%   {sum(g['end']=='game_limit' for g in L):5d}   "
          + " ".join(f"{fmt([g for g in L if g['race']==r]):>6s}" for r in "TPZ") + "   "
          + " ".join(f"{fmt([g for g in L if g['build']==b]):>7s}" for b in ("Rush", "Timing", "Power", "Macro", "Air")))
    if "-v" in sys.argv: print("      waves:", "; ".join(waves[key]))
