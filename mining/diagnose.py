"""Why was each game won or lost?

Three jobs, one tool:

  1. Per-game diagnosis. Every hypothesis in HYPOTHESES is a small test
     run on one game's JSONL record. It returns True / False, or None
     when the record does not contain what the test needs.
  2. Statistics. Across a set of runs, compare how often each hypothesis
     holds in losses vs wins. A hypothesis that is common in losses and
     rare in wins is a candidate cause; one equally common in both is not.
  3. Telemetry sufficiency. Count losses that no hypothesis explains and
     hypotheses that could not be evaluated (None). Those are the gaps
     in what the games record.

Usage:
    python -m mining.diagnose RUN [RUN ...]          # summary table
    python -m mining.diagnose RUN --games            # plus one line per game
    python -m mining.diagnose RUN --json out.json    # machine-readable
"""

from __future__ import annotations

import glob
import json
import math
import os
import sys
from collections import Counter, defaultdict
from typing import Callable, Dict, List, Optional

LOG_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        "event_logs")

AIR = {"BANSHEE", "VOIDRAY", "MUTALISK", "BATTLECRUISER", "CARRIER",
       "LIBERATOR", "ORACLE", "TEMPEST", "BROODLORD", "PHOENIX",
       "CORRUPTOR", "VIKINGFIGHTER"}
CLOAK = {"BANSHEE", "DARKTEMPLAR", "LURKERMP", "LURKERMPBURROWED",
         "GHOST", "WIDOWMINE", "WIDOWMINEBURROWED"}
CC_NAMES = ("COMMANDCENTER", "ORBITALCOMMAND", "PLANETARYFORTRESS")
HOME_RADIUS = 25.0
FIGHT_GAP_S = 12.0        # records closer in time than this are one fight
FIGHT_JOIN_DIST = 25.0    # ...if they are also this close in space


class Game:
    """One game's record, with the derived series the hypotheses share."""

    def __init__(self, path: str):
        self.path = path
        self.ev = [json.loads(l) for l in open(path)]
        by = defaultdict(list)
        for e in self.ev:
            by[e["kind"]].append(e)
        self.by = by
        self.gid = self.ev[0].get("game_id", os.path.basename(path)[:4])
        self.map = self.ev[0].get("map", "?")
        out = by["outcome"]
        self.complete = bool(out)
        self.outcome = out[0]["outcome"] if out else "?"
        self.T = out[0]["t"] if out else 0.0
        self.snaps = by["snapshot"]
        self.home = (self.snaps[0]["per_cc"][0]["pos"]
                     if self.snaps and self.snaps[0].get("per_cc") else None)
        self.race = next((e["opp_race"] for e in by["plan_change"]), "?")
        self.score = by["score_summary"][0] if by["score_summary"] else None
        # The engagement logger fixes each battle's roster when it opens
        # and closes as soon as either original roster is gone, so one
        # real fight arrives as many short records (54 in one 10-minute
        # game) and reinforcements' deaths are never counted. Hypotheses
        # read the merged fights; the raw records stay in .fragments.
        self.fragments = self._battles()
        self.battles = self._merge_fights(self.fragments)

    # -- helpers -------------------------------------------------------
    def at(self, t: float, key: str):
        best = None
        for s in self.snaps:
            if s["t"] <= t:
                best = s
            else:
                break
        return best.get(key) if best else None

    def ccs(self, t: float) -> int:
        st = self.at(t, "structs") or {}
        return sum(v for k, v in st.items() if k in CC_NAMES)

    def _is_away(self, xy, t: float):
        """A fight is 'at home' if it starts within HOME_RADIUS of ANY of
        our bases at that time, not just the main. On Simple64 the two
        are the same; on a ladder map a defence of the natural or third
        was being counted as an attack."""
        if not xy:
            return None
        pts = [c["pos"] for c in (self.at(t, "per_cc") or [])
               if c.get("pos")]
        if self.home:
            pts.append(self.home)
        if not pts:
            return None
        return min(math.dist(xy, p) for p in pts) >= HOME_RADIUS

    def _battles(self) -> List[dict]:
        starts = {e["battle_id"]: e for e in self.by["battle_start"]}
        ticks = defaultdict(list)
        for e in self.by["battle_tick"]:
            ticks[e["battle_id"]].append(e)
        res = []
        ended = {e["battle_id"]: e for e in self.by["battle_end"]}
        for bid, s in starts.items():
            e = ended.get(bid)
            tk = ticks[bid]
            n_us = sum(s["us"].values())
            if e is not None:
                t_end = e["t"]
                lost = sum(e["us_killed"].values())
                killed = sum(e["them_killed"].values())
            elif tk:
                # The game ended (or the log stopped) in the middle of
                # this battle, so it never got an end record. It is very
                # often the decisive one -- the last stand at home, or
                # the assault that won -- and used to be dropped.
                last = tk[-1]
                t_end = last["t"]
                lost = max(0, n_us - sum(last["us_alive"].values()))
                killed = max(0, sum(s["them"].values())
                             - sum(last["them_alive"].values()))
            else:
                continue
            away = self._is_away(s.get("xy"), s["t"])
            dmg = sum(x["dmg_to_us"] for x in tk)
            has_terrain = any("us_h" in x for x in tk)
            dmg_trap = sum(
                x["dmg_to_us"] for x in tk if "us_h" in x and (
                    x.get("unseen") or x["vis"] == 0
                    or x["vis_high"] * 2 >= x["vis"]))
            res.append(dict(
                t=s["t"], t_end=t_end, xy=s.get("xy"), open=e is None,
                away=away, n_us=n_us, lost=lost,
                n_them_start=sum(s["them"].values()),
                max_vis=max((x.get("vis", 0) for x in tk), default=None)
                if has_terrain else None,
                killed=killed,
                dmg=dmg, dmg_trap=dmg_trap, has_terrain=has_terrain,
                them=s["them"], verdict=s.get("pred_verdict", ""),
                army_before=self.at(s["t"], "army") or n_us))
        return res


    def _army_after(self, t: float):
        """Army count at the first snapshot at or after t."""
        for sn in self.snaps:
            if sn["t"] >= t:
                return sn.get("army")
        return self.snaps[-1].get("army") if self.snaps else None

    def _merge_fights(self, frags: List[dict]) -> List[dict]:
        """Join battle records separated by <= FIGHT_GAP_S and
        <= FIGHT_JOIN_DIST into one fight. Losses are the larger of the
        records' own count and the drop in the snapshot army series
        across the fight (which also sees reinforcements die, but is
        offset by units produced meanwhile)."""
        groups: List[List[dict]] = []
        for b in sorted(frags, key=lambda x: x["t"]):
            g = groups[-1] if groups else None
            if g is not None:
                last = g[-1]
                near = (not b.get("xy") or not last.get("xy")
                        or math.dist(b["xy"], last["xy"]) <= FIGHT_JOIN_DIST)
                if b["t"] - max(x["t_end"] for x in g) <= FIGHT_GAP_S \
                        and near:
                    g.append(b)
                    continue
            groups.append([b])
        out = []
        for g in groups:
            f = dict(g[0])
            f["frags"] = len(g)
            f["t_end"] = max(x["t_end"] for x in g)
            f["n_us"] = max(x["n_us"] for x in g)
            f["n_them_start"] = max(x["n_them_start"] for x in g)
            f["killed"] = sum(x["killed"] for x in g)
            f["dmg"] = sum(x["dmg"] for x in g)
            f["dmg_trap"] = sum(x["dmg_trap"] for x in g)
            f["has_terrain"] = any(x["has_terrain"] for x in g)
            mv = [x["max_vis"] for x in g if x["max_vis"] is not None]
            f["max_vis"] = max(mv) if mv else None
            them = {}
            for x in g:
                for k, v in x["them"].items():
                    them[k] = max(them.get(k, 0), v)
            f["them"] = them
            aw = [x["away"] for x in g if x["away"] is not None]
            f["away"] = (sum(aw) * 2 >= len(aw)) if aw else None
            rec_lost = sum(x["lost"] for x in g)
            after = self._army_after(f["t_end"])
            drop = (f["army_before"] - after) if after is not None else 0
            f["lost_rec"] = rec_lost
            f["lost"] = max(rec_lost, drop, 0)
            f["n_us"] = max(f["n_us"], min(f["lost"], f["army_before"]))
            out.append(f)
        return out


# ── hypotheses ──────────────────────────────────────────────────────────
# Each returns True / False / None (None = record cannot answer).

def h_early_army_wipe(g: Game):
    """Lost >=60% of an army of >=6 in one away battle before 7:00."""
    return any(b["away"] and b["t"] < 420 and b["n_us"] >= 6
               and b["lost"] >= 0.6 * b["n_us"] for b in g.battles)


def h_any_army_wipe(g: Game):
    """Lost >=60% of an army of >=6 in one away battle, any time."""
    return any(b["away"] and b["n_us"] >= 6
               and b["lost"] >= 0.6 * b["n_us"] for b in g.battles)


def h_uphill_or_unseen(g: Game):
    """>=30% of away damage came from higher ground or unseen attackers."""
    aw = [b for b in g.battles if b["away"]]
    if not aw:
        return False
    if not any(b["has_terrain"] for b in aw):
        return None
    dmg = sum(b["dmg"] for b in aw)
    return dmg >= 300 and sum(b["dmg_trap"] for b in aw) >= 0.3 * dmg


def h_attacked_into_bigger_army(g: Game):
    """An away battle with losses where the enemy visibly outnumbered us."""
    aw = [b for b in g.battles if b["away"] and b["lost"] >= 4]
    if not aw:
        return False
    if all(b["max_vis"] is None for b in aw):
        return None
    return any(b["max_vis"] is not None and b["max_vis"] >= b["n_us"]
               for b in aw)


def h_trickle(g: Game):
    """>=3 away battles fought with fewer than 6 units and losses."""
    return sum(1 for b in g.battles
               if b["away"] and b["n_us"] < 6 and b["lost"] >= 1) >= 3


def h_home_overrun(g: Game):
    """Lost >=8 units in battles at home."""
    return sum(b["lost"] for b in g.battles if b["away"] is False) >= 8


def h_home_hit_while_army_away(g: Game):
    """A losing home battle fought with under half of the army present."""
    return any(b["away"] is False and b["lost"] >= 3
               and b["n_us"] < 0.5 * max(b["army_before"], 1)
               for b in g.battles)


def h_home_hit_after_wipe(g: Game):
    """A losing home battle within 150 s after an away army wipe."""
    wipes = [b["t"] for b in g.battles if b["away"] and b["n_us"] >= 6
             and b["lost"] >= 0.6 * b["n_us"]]
    return any(b["away"] is False and b["lost"] >= 3
               and any(0 < b["t"] - w <= 150 for w in wipes)
               for b in g.battles)


def h_no_second_base_by_6min(g: Game):
    if g.T < 360:
        return None
    return g.ccs(360) < 2


def h_few_workers_at_7min(g: Game):
    """Under 30 workers at 7:00."""
    if g.T < 420:
        return None
    return (g.at(420, "workers") or 0) < 30


def h_worker_collapse(g: Game):
    """Workers fell by >=40% from their peak before the last 60 s."""
    peak = 0
    for s in g.snaps:
        if s["t"] > g.T - 60:
            break
        peak = max(peak, s["workers"])
        if peak >= 16 and s["workers"] <= 0.6 * peak:
            return True
    return False


def h_army_small_at_8min(g: Game):
    """Under 16 army units at every snapshot up to 8:00."""
    if g.T < 480:
        return None
    return max((s["army"] for s in g.snaps if s["t"] <= 480), default=0) < 16


def h_supply_blocked(g: Game):
    if not g.score:
        return None
    return g.score["us"]["time_supply_capped_s"] >= 45


def h_floating_money(g: Game):
    """Average unspent resources >= 500."""
    if not g.score:
        return None
    return g.score["us"]["avg_unspent_resources"] >= 500


def h_out_mined(g: Game):
    """Enemy collected >=20% more resources."""
    if not g.score:
        return None
    return (g.score["them"]["resources_collected"]
            >= 1.2 * max(g.score["us"]["resources_collected"], 1))


def h_bad_trades(g: Game):
    """We killed fewer than half as many units as we lost (score screen)."""
    if not g.score:
        return None
    return (g.score["us"]["units_killed"]
            < 0.5 * max(g.score["them"]["units_killed"], 1))


def h_enemy_air(g: Game):
    """Enemy air units took part in a battle we lost units in."""
    return any(b["lost"] >= 2 and any(k in AIR for k in b["them"])
               for b in g.battles)


def h_enemy_cloak(g: Game):
    return any(b["lost"] >= 2 and any(k in CLOAK for k in b["them"])
               for b in g.battles)


def h_stalemate(g: Game):
    """Game ran past 20:00 of game time."""
    return g.T >= 1200


HYPOTHESES: List[Callable[[Game], Optional[bool]]] = [
    h_early_army_wipe, h_any_army_wipe, h_uphill_or_unseen,
    h_attacked_into_bigger_army, h_trickle,
    h_home_overrun, h_home_hit_while_army_away, h_home_hit_after_wipe,
    h_no_second_base_by_6min, h_few_workers_at_7min, h_worker_collapse,
    h_army_small_at_8min, h_supply_blocked, h_floating_money,
    h_out_mined, h_bad_trades, h_enemy_air, h_enemy_cloak, h_stalemate,
]
# Hypotheses that describe an event (something happened) rather than a
# state. A loss with none of these is "unexplained".
EVENT_H = {"early_army_wipe", "any_army_wipe", "uphill_or_unseen",
           "attacked_into_bigger_army", "trickle", "home_overrun",
           "worker_collapse", "enemy_air", "enemy_cloak", "stalemate"}


def diagnose(g: Game) -> Dict[str, Optional[bool]]:
    out = {}
    for h in HYPOTHESES:
        try:
            out[h.__name__[2:]] = h(g)
        except Exception:
            out[h.__name__[2:]] = None
    return out


def load_runs(runs: List[str]) -> List[Game]:
    games = []
    for run in runs:
        for f in sorted(glob.glob(os.path.join(
                LOG_ROOT, run, "g[0-9][0-9][0-9].jsonl"))):
            try:
                g = Game(f)
            except Exception:
                continue
            g.run = run
            games.append(g)
    return games


def _fisher(a: int, b: int, c: int, d: int) -> float:
    """Two-sided Fisher exact p for [[a,b],[c,d]]."""
    n = a + b + c + d
    r1, c1 = a + b, a + c

    def p(x):
        return (math.comb(r1, x) * math.comb(n - r1, c1 - x)
                / math.comb(n, c1))
    p0 = p(a)
    return min(1.0, sum(p(x) for x in range(max(0, c1 - (n - r1)),
                                            min(r1, c1) + 1)
                        if p(x) <= p0 * (1 + 1e-9)))


def summarize(games: List[Game], show_games: bool = False) -> dict:
    done = [g for g in games if g.complete]
    diag = [(g, diagnose(g)) for g in done]
    wins = [(g, d) for g, d in diag if g.outcome == "WIN"]
    losses = [(g, d) for g, d in diag if g.outcome != "WIN"]
    print(f"{len(games)} game records, {len(games) - len(done)} incomplete; "
          f"{len(wins)} wins / {len(losses)} losses "
          f"({100 * len(wins) / max(len(done), 1):.0f}%)")
    by_race = Counter((g.race, g.outcome == "WIN") for g, _ in diag)
    by_map = Counter((g.map, g.outcome == "WIN") for g, _ in diag)
    if len({g.map for g, _ in diag}) > 1:
        print("by map: " + ", ".join(
            f"{m} {by_map[(m, True)]}W/{by_map[(m, False)]}L"
            for m in sorted({g.map for g, _ in diag})))
    print("by enemy race: " + ", ".join(
        f"{r} {by_race[(r, True)]}W/{by_race[(r, False)]}L"
        for r in sorted({g.race for g, _ in diag})))

    rows = []
    for h in HYPOTHESES:
        name = h.__name__[2:]
        lt = sum(1 for _, d in losses if d[name] is True)
        lf = sum(1 for _, d in losses if d[name] is False)
        wt = sum(1 for _, d in wins if d[name] is True)
        wf = sum(1 for _, d in wins if d[name] is False)
        na = sum(1 for _, d in diag if d[name] is None)
        pl = lt / (lt + lf) if lt + lf else float("nan")
        pw = wt / (wt + wf) if wt + wf else float("nan")
        # win rate with and without the condition
        wr_t = wt / (wt + lt) if wt + lt else float("nan")
        wr_f = wf / (wf + lf) if wf + lf else float("nan")
        rows.append(dict(name=name, in_losses=pl, in_wins=pw, na=na,
                         winrate_if_true=wr_t, winrate_if_false=wr_f,
                         n_true=wt + lt, n_false=wf + lf,
                         p=_fisher(lt, lf, wt, wf) if (lt + lf and wt + wf)
                         else float("nan")))
    rows.sort(key=lambda r: (r["p"] if r["p"] == r["p"] else 9))
    print(f"\n{'hypothesis':30s} {'in losses':>9s} {'in wins':>8s} "
          f"{'win% if true':>13s} {'win% if false':>14s} {'p':>7s} {'n/a':>4s}")
    for r in rows:
        print(f"{r['name']:30s} {100 * r['in_losses']:8.0f}% "
              f"{100 * r['in_wins']:7.0f}% "
              f"{100 * r['winrate_if_true']:7.0f}% (n={r['n_true']:3d}) "
              f"{100 * r['winrate_if_false']:7.0f}% (n={r['n_false']:3d}) "
              f"{r['p']:7.3f} {r['na']:4d}")

    unexplained = [g for g, d in losses
                   if not any(d[k] is True for k in EVENT_H)]
    print(f"\ntelemetry check: {len(unexplained)} of {len(losses)} losses "
          f"match no event hypothesis"
          + (": " + ", ".join(f"{g.run[-10:]}/{g.gid}" for g in unexplained[:12])
             if unexplained else ""))
    never = [r["name"] for r in rows if r["na"] == len(diag)]
    if never:
        print("could not be evaluated on any game (missing telemetry): "
              + ", ".join(never))

    if show_games:
        print()
        for g, d in diag:
            flags = [k for k, v in d.items() if v is True]
            print(f"{g.run[-14:]:14s} {g.gid} {g.outcome:4s} t={g.T:5.0f} "
                  f"{g.race} " + " ".join(flags))
    return dict(rows=rows, unexplained=[(g.run, g.gid) for g in unexplained],
                games=[dict(run=g.run, gid=g.gid, outcome=g.outcome, t=g.T,
                            race=g.race, flags=d) for g, d in diag])


def _main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    out_json = None
    if "--json" in sys.argv:
        out_json = sys.argv[sys.argv.index("--json") + 1]
        args = [a for a in args if a != out_json]
    res = summarize(load_runs(args), show_games="--games" in sys.argv)
    if out_json:
        with open(out_json, "w") as f:
            json.dump(res, f, indent=1)


if __name__ == "__main__":
    _main()
