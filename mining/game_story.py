"""game_story — one human-readable PDF per game (about 16-22 pages).

The other per-game artifacts each show one slice: the score-screen PDF
(mining/reports), the per-battle PDF (mining/battles), the map picture
(mining/maps). This tells the whole game as a story a person who did
not write the bot can follow:

   1  At a glance        the game in six sentences, both armies' value
                         with every decision marked, key facts, contents
   2  Why won / lost     the cause, the evidence, the turning points
   3+ Decision timeline  every strategy / phase / plan / attack / recall
                         decision with the numbers that opened it
      Strategy record    each strategy, the world it was chosen in, the
                         switch conditions and how close they came
      Decision gates     strength ratio, army size vs attack size, supply
      Knowledge vs truth what the bot had seen against the replay
      Structures         build-order table (start, finish, where, why),
                         placement maps, oddities
      Production         planner requests vs built, army mix vs plan
      Economy and armies workers, bank, both armies by unit type
      Fights             map + table of every fight (from replay deaths)
      Fight pages        one page per big fight: unit tracks, deaths,
                         damage, firing share, order sources, a reading
      Micro              unit control across all fights
      Lessons            what the bot should do differently
      Glossary           terms, data sources, missing log data

    python -m mining.game_story RUN                # every game + an index
    python -m mining.game_story RUN g003 g017      # just these games
    python -m mining.game_story RUN --index        # only rebuild the index
    -> mining/stories/RUN/g003.pdf, mining/stories/RUN/_index.pdf

Inputs: the JSONL event log (always) and the .SC2Replay (when present:
the truth about both sides). Data is prepared in story_data.py, the
sentences in story_text.py, the drawing in story_pages.py.
"""

from __future__ import annotations

import glob
import os
import sys
import traceback
from collections import Counter, defaultdict
from typing import Dict, List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

from . import diagnose as dg
from . import story_data as sd

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT_ROOT = os.path.join(ROOT, "stories")
BLUE, RED, GREY = "#1f6feb", "#d1242f", "#6e7781"
GREEN, AMBER = "#1a7f37", "#bf8700"
RACE = {"T": "Terran", "P": "Protoss", "Z": "Zerg"}
SHORT = {"macro_pressure": "pressure", "hold_the_line": "hold",
         "all_out": "all out", "worker_raid": "raid",
         "fast_expand": "fast expand", "proxy_rax": "proxy"}


def _mmss(t, _pos=None):
    return sd.mmss(t)


# ── data ──────────────────────────────────────────────────────────────

class Story:
    """One game: the log, the replay and everything derived from them."""

    def __init__(self, run: str, gid: str, light: bool = False):
        self.run, self.gid = run, gid
        self.g = dg.Game(os.path.join(dg.LOG_ROOT, run, f"{gid}.jsonl"))
        g = self.g
        self.T = float(g.T) or (g.snaps[-1]["t"] if g.snaps else 0.0)
        self.map = g.map
        meta = g.ev[0] if g.ev and g.ev[0].get("kind") == "meta" else {}
        self.diff = meta.get("opp_diff", "?")
        self.race = RACE.get(g.race, meta.get("opp_race") or "?")
        self.win = g.outcome == "WIN"
        self.flags = dg.diagnose(g) if g.complete else {}
        self.strategy = [(e["t"], e["to"], e.get("why", ""))
                         for e in g.by.get("strategy", [])]
        self.launches = [e["t"] for e in g.by.get("attack_launch", [])]
        self.recalls = [e["t"] for e in g.by.get("attack_recall", [])]
        self.cliffs = [(e["t"], e.get("mode", ""))
                       for e in g.by.get("cliff_guard", [])]
        self.phases = self._phases()
        self._motion: Dict[int, dict] = {}
        if light:
            return
        self.rp = self._load_replay()
        if not self.T and self.rp is not None:
            self.T = self.rp.end
        self.lm = sd.Landmarks(g, self.rp)
        self.terrain = sd.load_terrain(g.map)
        self.fights = sd.build_fights(g, self.rp)
        self.structs = sd.build_structures(g, self.rp, self.lm)
        nat = self.lm.our_bases[1][1] if len(self.lm.our_bases) > 1 else None
        for b in self.structs:
            b["natural_wall"] = bool(
                nat and b["xy"] and b["name"] in ("SupplyDepot", "Barracks")
                and sd.dist(b["xy"], nat) <= 10
                and self.lm.home and sd.dist(b["xy"], self.lm.home) > 15)
        from . import story_text as tx
        self.decisions = tx.build_decisions(self)
        self.lessons = tx.lessons(self)
        self.end = tx.end_state(self)
        l3 = next((e for e in g.by.get("l3", [])
                   if 110 <= e["t"] <= 130), None)
        fc = self.first_enemy_contact()
        self.summary = dict(
            primary=tx.primary_cause(self),
            l3_top=l3.get("top") if l3 else None,
            l3_conf=l3.get("conf", 0) if l3 else 0,
            enemy_base2=(self.lm.enemy_bases[1][0]
                         if len(self.lm.enemy_bases) > 1 else None),
            contact_t=fc.t0 if fc is not None else None)

    def _phases(self):
        g = self.g
        out = g.by.get("outcome", [])
        if out and out[0].get("phase_history"):
            return [(float(t), n) for t, n in out[0]["phase_history"]]
        res, cur = [], "start"
        for r in g.by.get("lp_solve", []):
            if r.get("phase") and r["phase"] != cur:
                cur = r["phase"]
                res.append((r["t"], cur))
        return res

    def _load_replay(self) -> Optional[sd.ReplayData]:
        files = glob.glob(os.path.join(ROOT, "replays", self.run,
                                       f"{self.gid}_*.SC2Replay"))
        if not files:
            return None
        try:
            return sd.ReplayData(files[0])
        except Exception as e:
            print(f"[game_story] replay unavailable for {self.gid}: "
                  f"{type(e).__name__}: {e}")
            return None

    # -- small helpers --------------------------------------------------
    def strategy_at(self, t):
        cur = None
        for st, name, _ in self.strategy:
            if st <= t:
                cur = name
        return cur

    def path_text(self) -> str:
        if not self.strategy:
            return "(no strategy record in this log)"
        return "  ->  ".join(f"{n} ({_mmss(t)})" for t, n, _ in self.strategy)

    def plan_at(self, t) -> Optional[str]:
        cur = None
        for e in self.g.by.get("plan_change", []):
            if e["t"] <= t + 0.5:
                cur = e["plan"]
        return cur

    def target_at(self, t) -> Optional[dict]:
        cur = None
        for r in self.g.by.get("lp_solve", []):
            if r["t"] <= t + 0.5:
                cur = r.get("target")
            else:
                break
        return cur

    def prev_same_start(self, b) -> Optional[float]:
        """Start time of the previous building of the same type."""
        prev = None
        for x in self.structs:
            if x is b:
                break
            if x["name"] == b["name"]:
                prev = x["t"]
        return prev

    def first_enemy_contact(self):
        """The first fight at one of our bases in which we lost army
        units, several workers or a building."""
        for f in self.fights:
            if self.lm.side(f.xy, f.t0) != "home":
                continue
            if f.n_lost(1, "army") >= 1 or f.n_lost(1, "worker") >= 3 \
                    or f.n_lost(1, "structure") >= 1 \
                    or f.n_lost(2, "army") >= 4:
                return f
        return None

    def fight_motion(self, f) -> dict:
        """How much our tracked units moved during a fight."""
        if f.no in self._motion:
            return self._motion[f.no]
        by = defaultdict(list)
        for st in f.states:
            by[st["battle_id"]].append(st)
        mov = tot = 0
        series = []
        for rows in by.values():
            for a, b in zip(rows, rows[1:]):
                dt = b["t"] - a["t"]
                if dt <= 0 or dt > 4:
                    continue
                pa = {u[0]: (u[2], u[3]) for u in a["us"]}
                n = m = 0
                for u in b["us"]:
                    p = pa.get(u[0])
                    if p is None:
                        continue
                    n += 1
                    if sd.dist(p, (u[2], u[3])) >= 0.7 * dt / 1.5:
                        m += 1
                if n:
                    series.append((b["t"], m / n))
                    mov += m
                    tot += n
        series.sort()
        res = dict(moving=(mov / tot) if tot else None, series=series,
                   net_move=None, d0=None, d1=None, closing=0.0)
        cs = f.centroid_series()
        if len(cs) >= 2:
            res["net_move"] = sd.dist(cs[0][1], cs[-1][1])
            wt = [c for c in cs if c[2] is not None]
            if len(wt) >= 2:
                res["d0"] = sd.dist(wt[0][1], wt[0][2])
                res["d1"] = sd.dist(wt[-1][1], wt[-1][2])
                res["closing"] = res["d0"] - res["d1"]
        self._motion[f.no] = res
        return res


def _path_short(strategy, limit: int = 54) -> str:
    """'pressure > hold > all out', cut at a whole step if too long."""
    names = [SHORT.get(n, n.replace("_", " ")) for _, n, _ in strategy]
    out = ""
    for i, n in enumerate(names):
        nxt = n if not out else out + " > " + n
        if len(nxt) > limit:
            return out + f" > ... (+{len(names) - i})"
        out = nxt
    return out


def _page(title: str, sub: str, win: Optional[bool]):
    fig = plt.figure(figsize=(11, 8.5))
    col = GREEN if win else RED if win is not None else "black"
    fig.text(0.04, 0.955, title, fontsize=17, weight="bold", color=col,
             va="top")
    fig.text(0.04, 0.915, sub, fontsize=10, color=GREY, va="top")
    return fig


# ── index for a whole run ─────────────────────────────────────────────

END_TEXT = {"win": "enemy destroyed", "eliminated": "our base destroyed",
            "left": "bot left the game", "cap": "20:00 clock",
            "unknown": "?"}


def _run_summary(run: str, done: List[Story]) -> dict:
    """What other runs' indexes show about this run (saved as JSON)."""
    n = len(done)
    wins = sum(s.win for s in done)
    present = Counter()
    for s in done:
        for k in {d["title"] for d in s.lessons}:
            present[k] += 1
    prim = Counter(s.summary["primary"]["title"] for s in done
                   if s.summary.get("primary"))
    return dict(run=run, games=n, wins=wins,
                diff=Counter(s.diff for s in done).most_common(1)[0][0]
                if done else "?",
                ends=dict(Counter(s.end["kind"] for s in done)),
                present=dict(present), primary=dict(prim),
                length=sum(s.T for s in done) / max(n, 1))


def index(run: str, stories: List[Story], out_dir: str) -> str:
    """_index.pdf: how the run ended by map and race, which
    recommendations matter (one primary cause per lost game, and how much
    more often each point occurs in losses than in wins), the opponent
    classifier's record, a comparison with other runs, one row per game,
    and the reference pages shared by every game story."""
    import json
    from . import story_pages as sp
    from . import story_text as tx
    path = os.path.join(out_dir, "_index.pdf")
    done = [s for s in stories if s.g.complete]
    n = len(done)
    wins = sum(s.win for s in done)
    losses = n - wins
    summ = _run_summary(run, done)
    try:
        json.dump(summ, open(os.path.join(out_dir, "_summary.json"), "w"),
                  indent=1)
    except Exception:
        pass
    doc = sp.Doc(None, footer=f"{run}   -   index of {n} games")
    doc.n = 0
    pg = doc.page(f"Run {run}  -  endings and what to fix first",
                  f"{wins} wins of {n} ({wins / max(n, 1):.0%}) against "
                  f"the {summ['diff']} AI. A lost game ends in one of "
                  f"three ways: our last building is destroyed, the bot "
                  f"leaves the game (its resign rule or a time limit) "
                  f"with its base standing, or the 20:00 clock runs out.")
    # 1. endings by map and enemy race
    y = pg.heading(0.04, pg.top, "How the games ended, by map and enemy "
                   "race", 10)
    rows = []
    keys = sorted({(s.map, s.race) for s in done})
    for key in keys + [None]:
        grp = [s for s in done if key is None or (s.map, s.race) == key]
        e = Counter(s.end["kind"] for s in grp)
        rows.append([key[0] if key else "all games", key[1] if key else "",
                     str(len(grp)), f"{e['win']}",
                     f"{e['win'] / max(len(grp), 1):.0%}",
                     str(e["eliminated"]), str(e["left"]), str(e["cap"])])
    y, _ = pg.table(0.04, y, [0.11, 0.07, 0.05, 0.05, 0.05, 0.09, 0.09,
                              0.07],
                    ["map", "enemy", "games", "won", "win %",
                     "lost: base destroyed", "lost: bot left",
                     "lost: 20:00 clock"], rows, size=7.6, y_min=0.3)
    # 2. recommendations: primary cause first
    y = pg.heading(0.04, y - 0.008, "What to fix first: one primary cause "
                   "per lost game, then how telling each point is", 10)
    roll: Dict[str, dict] = {}
    for s in done:
        for d in s.lessons:
            r = roll.setdefault(d["title"], dict(w=0, l=0, prim=0, cost=0,
                                                 games=[]))
            r["w" if s.win else "l"] += 1
        p = s.summary.get("primary")
        if p:
            r = roll[p["title"]]
            r["prim"] += 1
            r["cost"] += p.get("cost") or 0
            r["games"].append(s.gid)
    base_rate = losses / max(n, 1)

    def lift(r):
        tot = r["l"] + r["w"]
        return (r["l"] / tot - base_rate) if tot else 0.0
    order = sorted(roll.items(), key=lambda kv: (-kv[1]["prim"],
                                                 -lift(kv[1]),
                                                 -kv[1]["l"]))
    rows = []
    for title, r in order:
        tot = r["l"] + r["w"]
        lr = r["l"] / tot if tot else 0
        tell = ("more often in losses" if lr - base_rate > 0.07 else
                "also common in wins" if tot >= 3 else "few games")
        rows.append([
            title,
            (f"{r['prim']}" if r["prim"] else "-"),
            (f"{r['cost']:,}" if r["cost"] else "-"),
            f"{r['l']} of {losses}", f"{r['w']} of {wins}",
            (f"{lr:.0%} lost ({tell})",
             RED if lr - base_rate > 0.07 else GREY),
            ", ".join(r["games"][:6])
            + (f" +{len(r['games']) - 6}" if len(r["games"]) > 6 else "")])
    y, k = pg.table(0.04, y, [0.275, 0.065, 0.075, 0.065, 0.06, 0.16, 0.22],
                    ["recommendation", "primary cause of N losses",
                     "value lost in those (counted once)", "present in "
                     "losses", "present in wins", f"games with it that "
                     f"were lost (run: {base_rate:.0%})",
                     "games it is the primary cause of"], rows, size=6.8,
                    y_min=0.095, head_size=6.7, pad=0.0022)
    if k < len(rows):
        y = pg.caption(0.04, y, 0.92, f"{len(rows) - k} less frequent "
                       f"points are not shown.", size=7.0)
    pg.caption(0.04, y, 0.92,
               "Every lost game is filed under ONE primary cause: the "
               "first of clock / first wave / cliff-guard charge / sieged "
               "tanks / area damage / attack on an underestimate / "
               "all_out / not shooting / home defence / left the game "
               "that its story raised; its lost value is counted there "
               "only. 'Present in' counts every game whose story raised "
               "the point. The last-but-one column says how telling a "
               "point is: a point present in nearly every win as well is "
               "a habit, not a cause. '+N' = N more games.", size=6.9)
    pg.done()
    # 3. classifier record and comparison with other runs
    pg = doc.page(f"Run {run}  -  classifier record; other runs",
                  "The classifier is recorded only (no decision reads "
                  "it); this page asks whether it would be worth reading.")
    y = pg.heading(0.04, pg.top, "Opponent classifier at 2:00 against "
                   "what the enemy did (replay)", 10)
    with_l3 = [s for s in done if s.summary.get("l3_top")]
    rush = [s for s in with_l3 if s.summary["l3_top"] == "early_rush"
            and s.summary["l3_conf"] >= 0.9]
    other = [s for s in with_l3 if s not in rush]

    def expanded(s):
        t = s.summary.get("enemy_base2")
        return t is not None and t <= 150

    def early_attack(s):
        t = s.summary.get("contact_t")
        return t is not None and t <= 330
    lines = [
        f"It said early_rush with 90%+ confidence at 2:00 in {len(rush)} "
        f"of {len(with_l3)} games.",
        f"In {sum(expanded(s) for s in rush)} of those {len(rush)} the "
        f"enemy had already started a second base by 2:30, which is not a "
        f"one-base rush"
        + (" (" + ", ".join(s.gid for s in rush if expanded(s))[:90] + ")"
           if any(expanded(s) for s in rush) else "") + ".",
        f"An enemy attack on our bases before 5:30 came in "
        f"{sum(early_attack(s) for s in rush)} of the {len(rush)} "
        f"'rush' games and in {sum(early_attack(s) for s in other)} of "
        f"the other {len(other)}.",
        f"We won {sum(s.win for s in rush)} of the {len(rush)} 'rush' "
        f"games and {sum(s.win for s in other)} of the other "
        f"{len(other)}.",
    ]
    if rush and other:
        a = sum(early_attack(s) for s in rush) / len(rush)
        b = sum(early_attack(s) for s in other) / len(other)
        lines.append(
            f"Reading: the label came with an early attack in {a:.0%} of "
            f"games against {b:.0%} without it"
            + (", so as it stands it does not separate rushes from "
               "normal games well enough to drive the build."
               if a - b < 0.3 else
               ", so it carries real information about early attacks."))
    y, _ = pg.bullets(0.04, y, 0.92, lines, size=8.2)
    # other runs
    others = []
    for f in sorted(glob.glob(os.path.join(OUT_ROOT, "*", "_summary.json"))):
        try:
            o = json.load(open(f))
        except Exception:
            continue
        if o.get("run") != run and o.get("games", 0) >= 10:
            others.append(o)
    others = others[:3]
    y = pg.heading(0.04, y - 0.012, "This run beside the other runs that "
                   "have an index", 10)
    if not others:
        pg.flow(0.04, y, 0.92, "No other run has an index yet (build one "
                "with python -m mining.game_story RUN --index and rebuild "
                "this one).", size=8.2)
    else:
        cols = [summ] + others
        hdr = ["", f"{run} (this run)"] + [o["run"] for o in others]

        def pc(o, k, table="present"):
            return f"{o.get(table, {}).get(k, 0) / max(o['games'], 1):.0%}"
        rows = [["AI difficulty"] + [o.get("diff", "?") for o in cols],
                ["games"] + [str(o["games"]) for o in cols],
                ["won"] + [f"{o['wins'] / max(o['games'], 1):.0%}"
                           for o in cols],
                ["lost: base destroyed"]
                + [str(o["ends"].get("eliminated", 0)) for o in cols],
                ["lost: bot left the game"]
                + [str(o["ends"].get("left", 0)) for o in cols],
                ["lost: 20:00 clock"]
                + [str(o["ends"].get("cap", 0)) for o in cols],
                ["average game length"]
                + [_mmss(o.get("length", 0)) for o in cols]]
        tops = [t for t, _ in order[:14]]
        for t in tops:
            rows.append([f"games with: {t}"] + [pc(o, t) for o in cols])
        wd = [0.34] + [0.58 / len(cols)] * len(cols)
        y, _ = pg.table(0.04, y, wd, hdr, rows, size=7.6, y_min=0.08)
        pg.caption(0.04, y, 0.92,
                   "The lower rows give the share of each run's games "
                   "whose story raised the point. A point that is as "
                   "frequent in a run the bot mostly wins as in one it "
                   "mostly loses is not what separates them.")
    pg.done()
    # 4. one row per game
    rows = []
    for s in done:
        es = s.end
        p = s.summary.get("primary")
        tops = [d["title"] for d in s.lessons if not p
                or d["title"] != p["title"]][:1]
        rows.append([
            s.gid, ("WIN" if s.win else "LOSS", GREEN if s.win else RED),
            END_TEXT.get(es["kind"], "?"), s.race[:1], s.map[:12],
            _mmss(s.T), _path_short(s.strategy, 40),
            f"{len(s.launches)} / {len(s.recalls) + len(s.cliffs)}",
            f"{es.get('workers', '?')} / "
            f"{es.get('bases') if es.get('bases') is not None else '?'}",
            (p["title"] if p else "-"),
            "; ".join(tops) + (f"  +{len(s.lessons) - 1 - bool(p)}"
                               if len(s.lessons) - 1 - bool(p) > 0 else "")])
    i, first = 0, True
    while i < len(rows):
        pg = doc.page(f"Run {run}  -  the games" + ("" if first else
                                                    " (continued)"),
                      "One row per game; gNNN.pdf in this folder is its "
                      "story. 'Attacks' = launched / stopped (called off "
                      "or cliff guard). 'End' = our workers / bases when "
                      "the game ended. 'Primary cause' = the one point a "
                      "lost game is filed under on page 1. 'Also' = the "
                      "next point of its story; '+N' = N more in its PDF."
                      if first else "")
        y, k = pg.table(
            0.03, pg.top, [0.04, 0.04, 0.10, 0.02, 0.08, 0.045, 0.17,
                           0.045, 0.05, 0.18, 0.175],
            ["game", "result", "ended by", "vs", "map", "length",
             "strategy path", "attacks", "end: workers / bases",
             "primary cause", "also"], rows[i:], size=6.8, y_min=0.05)
        pg.done()
        if k == 0:
            break
        i += k
        first = False
    sp.page_reference(doc)
    with PdfPages(path) as pdf:
        for _, fig in sorted(doc.figs, key=lambda x: x[0]):
            pdf.savefig(fig)
            plt.close(fig)
    plt.close("all")
    return path


def write_story(s: Story, out_dir: str) -> str:
    from . import story_pages as sp
    path = os.path.join(out_dir, f"{s.gid}.pdf")
    doc = sp.Doc(s)

    def run(fn, *a):
        try:
            fn(doc, *a)
        except Exception:
            print(f"[game_story] {s.gid}: page {fn.__name__} failed")
            traceback.print_exc()

    run(sp.page_why)
    run(sp.page_decisions)
    run(sp.page_strategy)
    run(sp.page_gates)
    run(sp.page_intel)
    run(sp.page_structures)
    run(sp.page_structure_map)
    run(sp.page_production)
    run(sp.page_economy)
    run(sp.page_fights)
    for i, f in enumerate(sp.pick_fights(s)):
        run(sp.page_fight, f, i == 0)
    run(sp.page_micro)
    run(sp.page_lessons)
    run(sp.page_glance)           # last: it lists the pages above
    with PdfPages(path) as pdf:
        for _, fig in sorted(doc.figs, key=lambda x: x[0]):
            pdf.savefig(fig)
            plt.close(fig)
        info = pdf.infodict()
        info["Title"] = f"{s.run} {s.gid} game story"
    plt.close("all")
    return path


def main(argv: List[str]) -> None:
    if not argv:
        print(__doc__)
        return
    run, gids = argv[0], [a for a in argv[1:] if not a.startswith("-")]
    index_only = "--index" in argv
    out_dir = os.path.join(OUT_ROOT, run)
    os.makedirs(out_dir, exist_ok=True)
    files = sorted(glob.glob(os.path.join(dg.LOG_ROOT, run, "g*.jsonl")))
    all_gids = [os.path.basename(f)[:-6] for f in files]
    stories = []
    for gid in (gids or all_gids):
        try:
            s = Story(run, gid)
        except Exception as e:
            print(f"[game_story] {gid}: {type(e).__name__}: {e}")
            continue
        if not index_only:
            print(write_story(s, out_dir))
        # the index needs only the summary; drop the heavy parts
        s.rp = s.terrain = None
        s.fights = []
        stories.append(s)
    if not gids:
        print(index(run, stories, out_dir))


if __name__ == "__main__":
    main(sys.argv[1:])
