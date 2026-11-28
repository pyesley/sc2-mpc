"""raid_report — what the raid policy did, as a PDF.

    python -m mining.raid_report RUN            -> mining/stories/RUN/_raids.pdf

Page 1: the run at a glance (results, raids by the way they started,
workers killed against units lost, lookouts, one row per game).
Then one page per game: a map of where every raid went and how it ended,
where the lookout Marines looked, and a time-ordered list of raid events
next to the main army's attacks.
"""

from __future__ import annotations

import glob
import json
import os
import sys
from collections import Counter, defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CC = ("COMMANDCENTER", "ORBITALCOMMAND", "PLANETARYFORTRESS")
MODE = {"prong": "second prong (main army attacking)",
        "detach": "detachment (no attack out)",
        "redirect": "redirect (attack on main called off)"}
MODE_COL = {"prong": "#1f77b4", "detach": "#ff7f0e", "redirect": "#9467bd"}


def mmss(t) -> str:
    t = int(round(t))
    return f"{t // 60}:{t % 60:02d}"


def load(path: str) -> dict:
    g = dict(gid=os.path.basename(path)[:4], map="?", race="?", build="",
             diff="?", out="?", T=0.0, reason="", raids=[], lookouts=[],
             attacks=[], our_bases=[], scans=0, end_detail={})
    cur = None
    for line in open(path):
        d = json.loads(line)
        k = d["kind"]
        if k == "meta":
            g["map"] = d.get("map", "?")
            g["diff"] = d.get("opp_diff", "?")
            g["build"] = (d.get("env_overrides") or {}).get("AI_BUILD", "")
        elif k == "plan_change" and g["race"] == "?":
            g["race"] = d.get("opp_race", "?")
        elif k == "outcome":
            g["out"], g["T"] = d["outcome"], d["t"]
            g["reason"] = d.get("end_reason", "")
            g["end_detail"] = d.get("end_detail") or {}
        elif k == "attack_launch":
            g["attacks"].append(d["t"])
        elif k == "build" and d.get("what") in CC and d.get("xy"):
            g["our_bases"].append(tuple(d["xy"]))
        elif k == "defense" and d.get("what") == "geometry":
            g["ramp"] = d.get("top")
        elif k == "raid":
            w = d["what"]
            if w == "lookout":
                g["lookouts"].append(d)
            elif w == "launch":
                if d.get("target") is None:
                    g["raids"].append(dict(t=d["t"], mode=d["mode"],
                                           why=d.get("why", ""), n=d.get("n"),
                                           targets=[], no_target=True,
                                           events=[]))
                    cur = None
                else:
                    cur = dict(t=d["t"], mode=d["mode"], why=d.get("why", ""),
                               n=d.get("n"), targets=[d["target"]],
                               guard=d.get("guard"), workers=d.get("workers"),
                               arrived=0, no_target=False, events=[])
                    g["raids"].append(cur)
            elif cur is not None:
                cur["events"].append(d)
                if w == "retarget":
                    cur["targets"].append(d["target"])
                elif w == "arrive":
                    cur["arrived"] += 1
                elif w == "scan":
                    g["scans"] += 1
                elif w == "end":
                    cur.update(end=d["t"], end_why=d["why"],
                               wk=d["workers_killed"], kills=d["kills"],
                               lost=d["lost"], survivors=d.get("survivors"))
                    cur = None
    return g


def summary_page(pdf, run: str, games: list) -> None:
    fig = plt.figure(figsize=(8.27, 11.69))
    fig.text(0.06, 0.965, f"Raid report: {run}", fontsize=15, weight="bold")
    n = len(games)
    wins = sum(g["out"] == "WIN" for g in games)
    raids = [r for g in games for r in g["raids"] if not r["no_target"]]
    wk = sum(r.get("wk", 0) for r in raids)
    lost = sum(r.get("lost", 0) for r in raids)
    arrived = sum(1 for r in raids if r["arrived"])
    destroyed = sum(1 for r in raids for e in r["events"]
                    if e["what"] == "retarget" and e.get("why") == "base destroyed")
    lk = Counter(e["event"] for g in games for e in g["lookouts"])
    lines = [
        f"{n} games, {wins} won ({wins / max(1, n):.0%}).  "
        f"Opponent: built-in AI, {games[0]['diff'] if games else ''}.",
        "",
        f"Raids sent at a confirmed target: {len(raids)}  "
        f"({len(raids) / max(1, n):.1f} per game).  "
        f"Reached the enemy mineral line: {arrived}.",
        f"Enemy workers killed by raids: {wk}  ({wk / max(1, n):.1f} per game).  "
        f"Our units lost raiding: {lost}  ({lost / max(1, n):.1f} per game).",
        f"Times a raid moved on because the base it hit was destroyed: {destroyed}.",
        "",
        f"Lookout Marines sent: {lk['sent']}.  Looks completed: {lk['saw']}.  "
        f"Times chased: {lk['chased']}.  Lost: {lk['lost']}.",
    ]
    y = 0.93
    for ln in lines:
        fig.text(0.06, y, ln, fontsize=9.5)
        y -= 0.017

    # by the way the raid started
    ax = fig.add_axes([0.08, 0.62, 0.86, 0.16])
    modes = ["prong", "detach", "redirect"]
    cnt = [sum(1 for r in raids if r["mode"] == m) for m in modes]
    wkm = [sum(r.get("wk", 0) for r in raids if r["mode"] == m) for m in modes]
    lsm = [sum(r.get("lost", 0) for r in raids if r["mode"] == m) for m in modes]
    x = range(len(modes))
    ax.bar([i - 0.25 for i in x], cnt, 0.25, label="raids", color="#888888")
    ax.bar([i for i in x], wkm, 0.25, label="enemy workers killed",
           color="#2ca02c")
    ax.bar([i + 0.25 for i in x], lsm, 0.25, label="our units lost",
           color="#d62728")
    for i in x:
        for dx, v in ((-0.25, cnt[i]), (0, wkm[i]), (0.25, lsm[i])):
            ax.text(i + dx, v, str(v), ha="center", va="bottom", fontsize=8)
    ax.set_xticks(list(x))
    ax.set_xticklabels([MODE[m] for m in modes], fontsize=8)
    ax.legend(fontsize=8, frameon=False)
    ax.set_title("Raids by the way they started", fontsize=10, loc="left")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)

    # per game table
    fig.text(0.06, 0.585, "Each game", fontsize=10, weight="bold")
    hdr = ("game", "map", "vs", "AI build", "result", "ended", "raids",
           "reached", "workers killed", "units lost", "lookouts sent/lost")
    xs = (0.06, 0.12, 0.25, 0.29, 0.38, 0.46, 0.54, 0.60, 0.67, 0.78, 0.86)
    y = 0.565
    for xx, h in zip(xs, hdr):
        fig.text(xx, y, h, fontsize=7.5, weight="bold")
    y -= 0.014
    for g in games:
        rs = [r for r in g["raids"] if not r["no_target"]]
        lkg = Counter(e["event"] for e in g["lookouts"])
        row = (g["gid"], g["map"][:14], g["race"], g["build"] or "-",
               g["out"], mmss(g["T"]), str(len(rs)),
               str(sum(1 for r in rs if r["arrived"])),
               str(sum(r.get("wk", 0) for r in rs)),
               str(sum(r.get("lost", 0) for r in rs)),
               f"{lkg['sent']} / {lkg['lost']}")
        col = "#1a7f37" if g["out"] == "WIN" else "#b42318"
        for xx, v, c in zip(xs, row, [None] * 4 + [col] + [None] * 6):
            fig.text(xx, y, v, fontsize=7.5, color=c or "black")
        y -= 0.0125
        if y < 0.05:
            break
    fig.text(0.06, 0.025,
             "A raid is only sent at a base whose whole area was seen in the "
             "last 45 s with few enemy soldiers there. 'Result' LOSS includes "
             "games unfinished at the time limit.", fontsize=7, color="#555555")
    pdf.savefig(fig)
    plt.close(fig)


def game_page(pdf, g: dict) -> None:
    fig = plt.figure(figsize=(8.27, 11.69))
    rs = [r for r in g["raids"] if not r["no_target"]]
    wk = sum(r.get("wk", 0) for r in rs)
    lost = sum(r.get("lost", 0) for r in rs)
    col = "#1a7f37" if g["out"] == "WIN" else "#b42318"
    fig.text(0.06, 0.965, f"{g['gid']}  {g['map']}  vs {g['race']}"
             f"{' (' + g['build'] + ' build)' if g['build'] else ''}",
             fontsize=13, weight="bold")
    how = {"game_limit": "unfinished at the time limit",
           "wall_limit": "stopped at the wall-clock limit",
           "victory": "enemy destroyed", "defeat": "our base destroyed",
           "resign": "bot resigned"}.get(g["reason"], g["reason"])
    fig.text(0.06, 0.945, f"{g['out']} at {mmss(g['T'])}"
             f"{' - ' + how if how else ''}", fontsize=10.5, color=col)
    fig.text(0.06, 0.928, f"{len(rs)} raids, {sum(1 for r in rs if r['arrived'])}"
             f" reached a mineral line, {wk} enemy workers killed, {lost} of "
             f"our units lost raiding.", fontsize=9.5)

    # map
    ax = fig.add_axes([0.07, 0.50, 0.60, 0.385])
    ax.set_aspect("equal")
    for i, (x, y) in enumerate(dict.fromkeys(g["our_bases"])):
        ax.scatter([x], [y], marker="s", s=90, color="#1f77b4", zorder=3)
        ax.annotate(f"our base {i + 1}", (x, y), fontsize=6.5,
                    xytext=(4, 4), textcoords="offset points")
    seen_base = {}
    for e in g["lookouts"]:
        if e["event"] == "saw" and e.get("target"):
            key = tuple(e["target"])
            seen_base[key] = seen_base.get(key, False) or bool(e.get("base"))
    for (x, y), is_base in seen_base.items():
        if is_base:
            ax.scatter([x], [y], marker="o", s=60, facecolors="none",
                       edgecolors="#b42318", zorder=2)
        else:
            ax.scatter([x], [y], marker="x", s=28, color="#999999", zorder=2)
    for e in g["lookouts"]:
        if e["event"] == "lost" and e.get("target"):
            ax.scatter([e["target"][0]], [e["target"][1]], marker="+", s=40,
                       color="#444444", zorder=2)
    start = g["our_bases"][0] if g["our_bases"] else None
    for i, r in enumerate(rs, 1):
        prev = start
        c = MODE_COL.get(r["mode"], "#333333")
        for tg in r["targets"]:
            if prev is not None:
                ax.annotate("", xy=tg, xytext=prev, arrowprops=dict(
                    arrowstyle="->", color=c, lw=1.1, alpha=0.75))
            prev = tg
        tg = r["targets"][-1]
        ok = r.get("wk", 0) >= 6
        ax.scatter([tg[0]], [tg[1]], marker="*", s=150 if ok else 70,
                   color=c, edgecolors="black", linewidths=0.4, zorder=4)
        ax.annotate(str(i), tg, fontsize=8, weight="bold",
                    xytext=(5, -9), textcoords="offset points")
    ax.set_title("Where the raids went", fontsize=10, loc="left")
    ax.tick_params(labelsize=6)
    ax.grid(alpha=0.2)
    handles = [plt.Line2D([], [], color=c, lw=2, label=MODE[m])
               for m, c in MODE_COL.items()]
    handles += [
        plt.Line2D([], [], marker="*", ls="", color="#555555", ms=11,
                   label="raid target (large star: 6+ workers killed)"),
        plt.Line2D([], [], marker="o", ls="", mfc="none", mec="#b42318",
                   label="enemy base a lookout saw"),
        plt.Line2D([], [], marker="x", ls="", color="#999999",
                   label="site a lookout found empty"),
        plt.Line2D([], [], marker="+", ls="", color="#444444",
                   label="lookout lost near here"),
        plt.Line2D([], [], marker="s", ls="", color="#1f77b4",
                   label="our bases")]
    fig.legend(handles=handles, loc="upper left",
               bbox_to_anchor=(0.69, 0.91), fontsize=7, frameon=False)

    # timeline strip
    ax2 = fig.add_axes([0.07, 0.42, 0.88, 0.05])
    T = max(g["T"], 60)
    for t in g["attacks"]:
        ax2.axvline(t, color="#d62728", lw=1.2)
    for i, r in enumerate(rs, 1):
        ax2.barh(0, r.get("end", r["t"] + 20) - r["t"], left=r["t"],
                 height=0.6, color=MODE_COL.get(r["mode"], "#333"), alpha=0.8)
        ax2.text(r["t"], 0.45, str(i), fontsize=7)
    ax2.set_xlim(0, T)
    ax2.set_yticks([])
    ticks = list(range(0, int(T) + 1, 120))
    ax2.set_xticks(ticks)
    ax2.set_xticklabels([mmss(t) for t in ticks], fontsize=6.5)
    ax2.set_title("When (bars: raids, numbered as on the map; red lines: the "
                  "main army's attacks)", fontsize=8.5, loc="left")
    for s in ("top", "right", "left"):
        ax2.spines[s].set_visible(False)

    # raid list
    y = 0.385
    fig.text(0.06, y, "Each raid", fontsize=10, weight="bold")
    y -= 0.016
    for i, r in enumerate(rs, 1):
        head = (f"{i}. {mmss(r['t'])}  {MODE.get(r['mode'], r['mode'])}: "
                f"{r['n']} units to ({r['targets'][0][0]:.0f},"
                f"{r['targets'][0][1]:.0f}); seen there before leaving: "
                f"guard {r.get('guard')}, workers "
                f"{'not counted' if r.get('workers') is None else r.get('workers')}")
        fig.text(0.06, y, head, fontsize=7.6, weight="bold",
                 color=MODE_COL.get(r["mode"], "black"))
        y -= 0.0125
        steps = []
        for e in r["events"]:
            w = e["what"]
            if w == "scan":
                steps.append(f"{mmss(e['t'])} scan")
            elif w == "arrive":
                steps.append(f"{mmss(e['t'])} at the mineral line")
            elif w == "retarget":
                steps.append(f"{mmss(e['t'])} on to ({e['target'][0]:.0f},"
                             f"{e['target'][1]:.0f}): {e.get('why', '')}")
            elif w == "flee":
                steps.append(f"{mmss(e['t'])} left: {e.get('why', '')}")
            elif w == "end":
                steps.append(f"{mmss(e['t'])} over - workers killed "
                             f"{e['workers_killed']}, soldiers killed "
                             f"{e['kills']}, lost {e['lost']} of "
                             f"{e['n_launch']}")
        line = "   " + "  |  ".join(steps)
        while line:
            fig.text(0.06, y, line[:150], fontsize=7)
            line = ("      " + line[150:]) if len(line) > 150 else ""
            y -= 0.0115
        y -= 0.003
        if y < 0.07:
            fig.text(0.06, y, f"... {len(rs) - i} more raids not listed",
                     fontsize=7, color="#555555")
            break
    none = [r for r in g["raids"] if r["no_target"]]
    lkg = Counter(e["event"] for e in g["lookouts"])
    fig.text(0.06, 0.035,
             f"Lookouts: {lkg['sent']} sent, {lkg['saw']} looks, chased "
             f"{lkg['chased']} times, {lkg['lost']} lost.  Times an attack "
             f"was called off and no confirmed base was available to raid: "
             f"{len(none)}.", fontsize=7.5, color="#444444")
    pdf.savefig(fig)
    plt.close(fig)


def main(run: str) -> str:
    files = sorted(glob.glob(os.path.join(
        ROOT, "mining", "event_logs", run, "g*.jsonl")))
    games = [load(f) for f in files]
    games = [g for g in games if g["out"] != "?"]
    out_dir = os.path.join(ROOT, "mining", "stories", run)
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, "_raids.pdf")
    with PdfPages(out) as pdf:
        summary_page(pdf, run, games)
        for g in games:
            game_page(pdf, g)
    return out


if __name__ == "__main__":
    for r in sys.argv[1:]:
        print(main(r))
