"""pro_defense — how expert Terrans defend their main ramp and natural.

Questions (Nov 2026): do experts wall the main ramp with two depots and
a barracks? Do they put bunkers at the top of the ramp, or where? Who
turns the natural into a Planetary Fortress? What goes up around the
natural, and does the expansion wait when the opponent looks aggressive?

    python -m mining.pro_defense mapfacts            # needs SC2; ramp, wall
                                                     # slots, natural per map
    python -m mining.pro_defense extract             # Terran build positions
    python -m mining.pro_defense report

Replays carry building positions but no terrain, so the exact wall test
uses the maps installed here (mapfacts); a looser adjacency test covers
every map.
"""

from __future__ import annotations

import glob
import json
import math
import os
import re
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPLAY_DIR = os.path.join(ROOT, "replays_pro")
FACTS = os.path.join(ROOT, "mining", "pro_defense_mapfacts.json")
OUT = os.path.join(ROOT, "mining", "pro_defense.jsonl")
FPS = 22.4
MAPS = ["AbyssalReefLE", "KairosJunctionLE", "CatalystLE", "AcidPlantLE",
        "KingsCoveLE", "BlackpinkLE", "LostandFoundLE", "AscensiontoAiurLE",
        "PortAleksanderLE", "NewRepugnancyLE", "ProximaStationLE",
        "NeonVioletSquareLE", "CyberForestLE", "DreamcatcherLE"]


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", re.sub(r"^\(\d\)", "", s).lower())


def _d(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


# ── map geometry (python-sc2) ─────────────────────────────────────────

def mapfacts():
    os.environ.setdefault("SC2PATH", os.path.expanduser("~/StarCraftII"))
    from sc2 import maps
    from sc2.bot_ai import BotAI
    from sc2.data import Difficulty, Race
    from sc2.main import run_game
    from sc2.player import Bot, Computer

    facts = {}

    class Facts(BotAI):
        async def on_step(self, iteration):
            if iteration > 0:
                return
            gi = self.game_info
            ramps = [r for r in gi.map_ramps if len(r.upper) in (2, 5)]
            exps = list(self.expansion_locations_list)
            starts = [self.start_location] + list(self.enemy_start_locations)
            rows = []
            for s in starts:
                ramp = min(ramps, key=lambda r: r.top_center.distance_to(s))
                cands = sorted((e for e in exps if e.distance_to(s) > 6),
                               key=lambda e: e.distance_to(ramp.bottom_center))
                best, best_d = None, 1e9
                for e in cands[:5]:
                    try:
                        dd = await self._client.query_pathing(
                            ramp.bottom_center, e)
                    except Exception:
                        dd = None
                    if dd and dd < best_d:
                        best, best_d = e, dd
                if best is None and cands:
                    best = cands[0]
                try:
                    depots = [[float(p.x), float(p.y)]
                              for p in ramp.corner_depots]
                    rax = ramp.barracks_correct_placement or \
                        ramp.barracks_in_middle
                    rax = [float(rax.x), float(rax.y)]
                    mid = ramp.depot_in_middle
                    mid = [float(mid.x), float(mid.y)]
                except Exception:
                    depots, rax, mid = [], None, None
                rows.append(dict(
                    start=[float(s.x), float(s.y)],
                    ramp_top=[float(ramp.top_center.x),
                              float(ramp.top_center.y)],
                    ramp_bottom=[float(ramp.bottom_center.x),
                                 float(ramp.bottom_center.y)],
                    wall_depots=depots, wall_rax=rax, wall_mid_depot=mid,
                    natural=[float(best.x), float(best.y)] if best else None))
            facts[self._map_key] = rows
            await self.client.leave()

    for name in MAPS:
        bot = Facts()
        bot._map_key = _norm(name)
        try:
            run_game(maps.get(name),
                     [Bot(Race.Terran, bot),
                      Computer(Race.Zerg, Difficulty.VeryEasy)],
                     realtime=False)
        except Exception as e:
            print(f"{name}: {type(e).__name__}: {e}")
        print(name, "ok" if _norm(name) in facts else "FAILED")
        json.dump(facts, open(FACTS, "w"), indent=1)
    print("written", FACTS)


# ── replay extraction (Terran players) ────────────────────────────────

KEEP = {"SupplyDepot", "Barracks", "Bunker", "EngineeringBay",
        "MissileTurret", "CommandCenter", "Factory", "Starport",
        "Refinery", "SensorTower"}


def watch(path: str):
    try:
        import sc2reader
        r = sc2reader.load_replay(path, load_level=3)
    except Exception:
        return []
    ps = [p for p in r.players if getattr(p, "play_race", None)
          in ("Terran", "Protoss", "Zerg")]
    if len(ps) != 2 or r.frames < 240 * FPS:
        return []
    if sum(p.result == "Win" for p in ps) != 1:
        return []
    start, built, morph, pos = {}, defaultdict(list), defaultdict(list), {}
    terr = {p.pid for p in ps if p.play_race == "Terran"}
    if not terr:
        return []
    for e in r.tracker_events:
        n = type(e).__name__
        if n in ("UnitBornEvent", "UnitInitEvent"):
            pid = e.control_pid
            name = e.unit_type_name
            if e.frame == 0 and name in ("CommandCenter", "Nexus",
                                         "Hatchery"):
                start[pid] = (e.x, e.y)
            if pid in terr and name in KEEP:
                pos[e.unit_id] = (e.x, e.y)
                if e.frame > 0 and e.frame / FPS <= 720:
                    built[pid].append((round(e.frame / FPS, 1), name,
                                       e.x, e.y))
        elif n == "UnitTypeChangeEvent":
            if e.unit_type_name in ("PlanetaryFortress", "OrbitalCommand") \
                    and e.unit_id in pos:
                # owner is not on the event; find it from who built it
                for pid in terr:
                    morph[pid].append((round(e.frame / FPS, 1),
                                       e.unit_type_name, e.unit_id,
                                       pos[e.unit_id][0], pos[e.unit_id][1]))
    rid = os.path.basename(path).split(".")[0]
    out = []
    for p in ps:
        if p.pid not in terr or p.pid not in start:
            continue
        opp = next(q for q in ps if q.pid != p.pid)
        if opp.pid not in start:
            continue
        mine = set((b[2], b[3]) for b in built[p.pid]) | {start[p.pid]}
        out.append(dict(
            replay=rid, pid=p.pid, map=r.map_name, won=p.result == "Win",
            opp_race=opp.play_race[0], dur=round(r.frames / FPS),
            start=start[p.pid], enemy=start[opp.pid],
            built=built[p.pid],
            morph=[m for m in morph[p.pid] if (m[3], m[4]) in mine]))
    return out


def extract():
    files = sorted(glob.glob(os.path.join(REPLAY_DIR, "*.SC2Replay")))
    k = 0
    with ProcessPoolExecutor(max_workers=int(os.environ.get(
            "MAX_PARALLEL", "22"))) as ex, open(OUT, "w") as fo:
        for rows in ex.map(watch, files, chunksize=8):
            for row in rows:
                fo.write(json.dumps(row) + "\n")
                k += 1
    print(f"{k} Terran player-games -> {OUT}")


# ── analysis ──────────────────────────────────────────────────────────

def _first(built, name, n=1, before=1e9):
    xs = [b for b in built if b[1] == name and b[0] <= before]
    return xs[:n]


def analyse(r, facts):
    """Derived facts for one Terran player-game."""
    built, st, en = r["built"], tuple(r["start"]), tuple(r["enemy"])
    span = _d(st, en)
    f = dict(won=r["won"], opp=r["opp_race"], dur=r["dur"])
    depots = _first(built, "SupplyDepot", 3)
    rax = _first(built, "Barracks", 2)
    ccs = _first(built, "CommandCenter", 3)
    f["t_cc2"] = ccs[0][0] if ccs else None
    # adjacency test (any map): first barracks touching both first depots
    f["adj_wall"] = None
    if rax and len(depots) >= 2:
        rx = (rax[0][2] + 0.5, rax[0][3] + 0.5)
        near = [dp for dp in depots[:3]
                if _d((dp[2], dp[3]), rx) <= 3.9 and dp[0] <= 300]
        f["adj_wall"] = len(near) >= 2
        f["adj_one"] = len(near) >= 1
    # exact test (installed maps)
    geo = None
    for g in facts.get(_norm(r["map"]), []):
        if _d(g["start"], st) <= 2.5:
            geo = g
    f["geo"] = geo is not None
    nat = None
    if geo:
        nat = tuple(geo["natural"]) if geo["natural"] else None
        slots = [tuple(x) for x in geo["wall_depots"]]
        rslot = tuple(geo["wall_rax"]) if geo["wall_rax"] else None
        mid = tuple(geo["wall_mid_depot"]) if geo["wall_mid_depot"] else None
        top = tuple(geo["ramp_top"])

        def filled(slot, names, before, tol=1.6):
            return any(b[1] in names and b[0] <= before
                       and _d((b[2], b[3]), slot) <= tol for b in built)
        for lim, tag in ((240, "4"), (420, "7")):
            nd = sum(filled(sl, {"SupplyDepot"}, lim) for sl in slots)
            rx = (rslot is not None and filled(
                rslot, {"Barracks", "EngineeringBay", "Factory"}, lim, 2.1)) \
                or (mid is not None and filled(mid, {"SupplyDepot"}, lim))
            f["wall_depots_" + tag] = nd
            f["wall_full_" + tag] = nd == 2 and rx
            f["wall_any_" + tag] = nd >= 1 or rx
        f["depot1_at_ramp"] = bool(depots) and any(
            _d((depots[0][2], depots[0][3]), sl) <= 1.6 for sl in slots)
        f["rax1_at_ramp"] = bool(rax) and _d((rax[0][2], rax[0][3]), top) <= 6
    elif ccs and _d((ccs[0][2], ccs[0][3]), st) > 15:
        nat = (ccs[0][2] + 0.5, ccs[0][3] + 0.5)
    # second command centre: where was it started?
    f["cc2_in_main"] = None
    if ccs:
        f["cc2_in_main"] = _d((ccs[0][2], ccs[0][3]), st) <= 15
    # bunkers
    f["bunkers"] = []
    for b in built:
        if b[1] != "Bunker" or b[0] > 600:
            continue
        xy = (b[2], b[3])
        if _d(xy, en) < _d(xy, st):
            where = "forward"
        elif geo and _d(xy, tuple(geo["ramp_top"])) <= 7:
            where = "main_ramp"
        elif nat and _d(xy, nat) <= 14:
            where = "natural"
        elif _d(xy, st) <= 22:
            where = "main"
        else:
            where = "other"
        f["bunkers"].append((b[0], where))
    # natural: what stands around it by 5:00 / 7:00
    f["nat_known"] = nat is not None
    if nat:
        for lim, tag in ((300, "5"), (420, "7")):
            c = Counter(b[1] for b in built if b[0] <= lim
                        and b[1] != "CommandCenter"
                        and b[1] != "Refinery"
                        and 2 < _d((b[2], b[3]), nat) <= 13)
            f["nat_" + tag] = dict(c)
    # planetary fortress / orbital, and on which base
    order = [st] + [(c[2], c[3]) for c in _first(built, "CommandCenter", 6)]
    f["pf"], f["oc"] = [], []
    for m in r["morph"]:
        xy = (m[3], m[4])
        idx = min(range(len(order)), key=lambda i: _d(order[i], xy))
        (f["pf"] if m[1] == "PlanetaryFortress" else f["oc"]).append(
            (m[0], idx + 1))
    f["ebay"] = next((b[0] for b in built if b[1] == "EngineeringBay"), None)
    f["turrets_8"] = sum(1 for b in built if b[1] == "MissileTurret"
                         and b[0] <= 480)
    return f


def _pct(xs):
    xs = [x for x in xs if x is not None]
    return (f"{sum(bool(x) for x in xs) / len(xs):4.0%} (n={len(xs)})"
            if xs else "  n/a")


def report():
    facts = json.load(open(FACTS)) if os.path.exists(FACTS) else {}
    rows = [json.loads(l) for l in open(OUT)]
    A = [(r, analyse(r, facts)) for r in rows]
    geo = [(r, f) for r, f in A if f["geo"]]
    print(f"{len(A)} expert Terran player-games; {len(geo)} on maps with "
          f"exact ramp geometry\n")

    print("1. THE MAIN RAMP WALL (exact slots, installed maps)")
    for o in ("all", "Z", "P", "T"):
        g = [f for _, f in geo if o == "all" or f["opp"] == o]
        print(f"   vs {o:3s}: first depot on a wall slot {_pct([f['depot1_at_ramp'] for f in g])} | "
              f"first barracks at the ramp {_pct([f['rax1_at_ramp'] for f in g])} | "
              f"any wall piece by 4:00 {_pct([f['wall_any_4'] for f in g])} | "
              f"FULL wall by 4:00 {_pct([f['wall_full_4'] for f in g])}, by 7:00 {_pct([f['wall_full_7'] for f in g])}")
    g = [f for _, f in geo]
    c = Counter(f["wall_depots_4"] for f in g)
    print("   corner depots in place by 4:00:", {k: f"{v / len(g):.0%}" for k, v in sorted(c.items())})
    for lab, key in (("full wall by 4:00", "wall_full_4"),):
        yes = [f for f in g if f[key]]; no = [f for f in g if not f[key]]
        print(f"   win rate with {lab}: {sum(f['won'] for f in yes) / max(len(yes), 1):.0%} (n={len(yes)}), without: {sum(f['won'] for f in no) / max(len(no), 1):.0%} (n={len(no)})")
    allf = [f for _, f in A]
    print(f"   adjacency check on every map: first barracks touches both early depots {_pct([f['adj_wall'] for f in allf])}, at least one {_pct([f.get('adj_one') for f in allf if f['adj_wall'] is not None])}")

    print("\n2. BUNKERS (built in the first 10 minutes)")
    for o in ("all", "Z", "P", "T"):
        g = [f for _, f in geo if o == "all" or f["opp"] == o]
        any5 = [any(t <= 300 for t, _ in f["bunkers"]) for f in g]
        anyb = [bool(f["bunkers"]) for f in g]
        where = Counter()
        for f in g:
            for w in {w for _, w in f["bunkers"]}:
                where[w] += 1
        print(f"   vs {o:3s}: a bunker by 5:00 {_pct(any5)}, by 10:00 {_pct(anyb)} | games with a bunker at: "
              + ", ".join(f"{k} {v / len(g):.0%}" for k, v in where.most_common()))
    g = [f for _, f in geo]
    ts = sorted(t for f in g for t, w in f["bunkers"] if w == "natural")
    if ts:
        print(f"   natural bunkers go up at a median {ts[len(ts) // 2] // 60:.0f}:{int(ts[len(ts) // 2] % 60):02d} (quartiles {ts[len(ts) // 4]:.0f}s-{ts[3 * len(ts) // 4]:.0f}s)")
    per = [sum(1 for _, w in f["bunkers"] if w == "natural") for f in g if any(w == "natural" for _, w in f["bunkers"])]
    if per:
        print(f"   games with natural bunkers build {sum(per) / len(per):.1f} of them on average")

    print("\n3. THE SECOND COMMAND CENTRE")
    for o in ("all", "Z", "P", "T"):
        g = [f for _, f in allf_by(allf, o) if f["t_cc2"]]
        ts = sorted(f["t_cc2"] for f in g)
        print(f"   vs {o:3s}: started at a median {ts[len(ts) // 2]:.0f}s; built inside the main (to float down later) {_pct([f['cc2_in_main'] for f in g])}")

    print("\n4. PLANETARY FORTRESS vs ORBITAL")
    g = [f for f in allf if f["dur"] >= 600]
    print(f"   games of 10+ minutes: any Planetary Fortress {_pct([bool(f['pf']) for f in g])}; by 8:00 {_pct([any(t <= 480 for t, _ in f['pf']) for f in g])}")
    base = Counter(); n_pf = 0
    for f in g:
        for t, idx in f["pf"]:
            base[idx] += 1; n_pf += 1
    print("   which base becomes the fortress:", {f"base {k}": f"{v / max(n_pf, 1):.0%}" for k, v in sorted(base.items())})
    ob = Counter(); n_oc = 0
    for f in g:
        for t, idx in f["oc"]:
            ob[idx] += 1
    nat_pf = sum(1 for f in g if any(idx == 2 for _, idx in f["pf"]))
    nat_oc = sum(1 for f in g if any(idx == 2 for _, idx in f["oc"]))
    print(f"   the natural (base 2) becomes: Orbital in {nat_oc / len(g):.0%} of games, Planetary Fortress in {nat_pf / len(g):.0%}")
    for o in "ZPT":
        gg = [f for f in g if f["opp"] == o]
        print(f"      vs {o}: natural PF {sum(1 for f in gg if any(i == 2 for _, i in f['pf'])) / len(gg):.1%}, any PF {sum(1 for f in gg if f['pf']) / len(gg):.0%}")

    print("\n5. WHAT STANDS AROUND THE NATURAL (within 13 of it)")
    g = [f for _, f in geo if f["nat_known"] and f["dur"] >= 420]
    for tag, lab in (("5", "by 5:00"), ("7", "by 7:00")):
        c = Counter(); tot = Counter()
        for f in g:
            for k, v in f.get("nat_" + tag, {}).items():
                c[k] += 1; tot[k] += v
        print(f"   {lab}: " + ", ".join(f"{k} in {v / len(g):.0%} of games (avg {tot[k] / v:.1f})" for k, v in c.most_common(7)))
    print(f"   engineering bay: median start {sorted(f['ebay'] for f in allf if f['ebay'])[len([f for f in allf if f['ebay']]) // 2]:.0f}s; 1+ missile turret by 8:00 {_pct([f['turrets_8'] > 0 for f in allf if f['dur'] >= 480])}")
    return A


def allf_by(allf, o):
    return [(None, f) for f in allf if o == "all" or f["opp"] == o]


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "report"
    if cmd == "mapfacts":
        mapfacts()
    elif cmd == "extract":
        extract()
    else:
        report()
