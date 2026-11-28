"""story_pages — draws the pages of the game story (see game_story.py).

Layout rules used throughout: every text block is wrapped by measuring
it with the renderer, blocks are stacked top-down and never placed by
guess, tables break onto a new page when they run out of room, and
every chart carries a caption saying what it shows and what to read
from it.
"""

from __future__ import annotations

import math
import os
import re
from collections import Counter, defaultdict
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams["figure.max_open_warning"] = 0
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import FuncFormatter

from . import story_data as sd
from . import story_text as tx
from .story_data import mmss, pretty, comp_text, dist, canon

BLUE, RED, GREY = "#1f6feb", "#d1242f", "#6e7781"
GREEN, AMBER, PURPLE = "#1a7f37", "#bf8700", "#8250df"
INK, FAINT = "#24292f", "#d0d7de"
W_IN, H_IN, DPI = 11.0, 8.5, 100
STRAT_COLORS = {
    "macro_pressure": "#ddf4ff", "fast_expand": "#dafbe1",
    "worker_raid": "#fff8c5", "contain": "#ffeff7",
    "hold_the_line": "#ffebe9", "all_out": "#fbefff",
    "proxy_rax": "#f6f8fa",
}
TAG_COLORS = {"STRATEGY": PURPLE, "ATK SIZE": "#57606a",
              "ARMY MIX": "#0550ae", "PHASE": "#57606a", "PLAN": "#0550ae",
              "EXPAND": BLUE, "ATTACK": GREEN, "RECALL": RED, "GUARD": AMBER,
              "SCAN": "#0a7ea4", "SCOUT": "#6e7781", "INTEL": "#9a6700",
              "ECON": "#57606a", "FIGHT": RED, "END": "black",
              "BUILD": "#0a7ea4",
              "DEFENSE": "#bc4c00"}
STATE_COLORS = {"fire_in": "#1a7f37", "hold": "#d1242f",
                "fire_out": "#0a7ea4", "approach": "#54aeff",
                "retreat": "#8250df", "idle": "#8c959f"}
STATE_SHORT = {"fire_in": "in range, firing",
               "hold": "in range, ready, NOT firing",
               "fire_out": "firing at untracked target",
               "approach": "out of range, closing",
               "retreat": "out of range, moving away",
               "idle": "out of range, standing"}
LABEL_COLORS = {"fallback": "#8c959f", "smpc_attack": "#1a7f37",
                "smpc_hold": "#bf8700", "smpc_kite": "#8250df",
                "smpc_retreat": "#d1242f"}
UNIT_COLORS = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd",
               "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22", "#17becf"]


# ── text measuring and wrapping ───────────────────────────────────────

_PROPS: Dict[Tuple[float, bool], FontProperties] = {}
_WCACHE: Dict[Tuple[str, float, bool], float] = {}


def _prop(size: float, bold: bool) -> FontProperties:
    k = (size, bold)
    if k not in _PROPS:
        _PROPS[k] = FontProperties(size=size,
                                   weight="bold" if bold else "normal")
    return _PROPS[k]


_PLURAL = re.compile(r"\b(\d[\d,]*)((?: [A-Za-z'-]+){1,3})\(s\)")


def _clean(s) -> str:
    s = str(s).replace("$", "S").replace("\t", " ")
    if "(s)" in s:
        s = _PLURAL.sub(lambda m: m.group(1) + m.group(2)
                        + ("" if m.group(1) == "1" else "s"), s)
        s = s.replace("(s)", "s")
    return s


def _tw(r, word: str, size: float, bold: bool) -> float:
    k = (word, size, bold)
    w = _WCACHE.get(k)
    if w is None:
        w = r.get_text_width_height_descent(word, _prop(size, bold), False)[0]
        _WCACHE[k] = w
    return w


def wrap(r, text, width_px: float, size: float, bold: bool = False) -> List[str]:
    lines: List[str] = []
    sp = _tw(r, "a a", size, bold) - 2 * _tw(r, "a", size, bold)
    for para in _clean(text).split("\n"):
        cur, cur_w = "", 0.0
        for w in para.split(" "):
            if not w:
                continue
            ww = _tw(r, w, size, bold)
            if not cur:
                cur, cur_w = w, ww
            elif cur_w + sp + ww <= width_px:
                cur, cur_w = cur + " " + w, cur_w + sp + ww
            else:
                lines.append(cur)
                cur, cur_w = w, ww
        lines.append(cur)
    return lines


def _lh(size: float, lh: float = 1.32) -> float:
    return size * lh / 72.0 / H_IN


# ── document and page ─────────────────────────────────────────────────

class Doc:
    """Collects finished pages; page 1 (the summary with the contents
    list) is drawn last and put in front."""

    def __init__(self, s, footer: Optional[str] = None):
        self.s = s
        self.footer = footer or (
            f"{s.run} / {s.gid}   -   {'WIN' if s.win else 'LOSS'} vs "
            f"{s.race} on {s.map}")
        self.figs: List = []
        self.toc: List[Tuple[str, int]] = []
        self.n = 1                      # page 1 is reserved

    def page(self, title: str, sub: str = "", color: str = INK,
             section: Optional[str] = None, number: Optional[int] = None):
        if number is None:
            self.n += 1
            number = self.n
        pg = Pg(self, title, sub, color, number)
        if section:
            self.toc.append((section, number))
        return pg


class Pg:
    def __init__(self, doc: Doc, title: str, sub: str, color: str, number: int):
        self.doc = doc
        self.fig = plt.figure(figsize=(W_IN, H_IN), dpi=DPI)
        self.r = self.fig.canvas.get_renderer()
        self.number = number
        self.fig.text(0.04, 0.965, _clean(title), fontsize=15, weight="bold",
                      color=color, va="top")
        y = 0.928
        if sub:
            y = self.flow(0.04, y, 0.92, sub, size=8.8, color=GREY)
        self.top = y - 0.012
        self.fig.text(0.04, 0.018, doc.footer, fontsize=7, color=GREY)
        self.fig.text(0.96, 0.018, f"page {number}", fontsize=7, color=GREY,
                      ha="right")

    # -- text -----------------------------------------------------------
    def flow(self, x, y, w, text, size=8.6, bold=False, color=INK,
             lh=1.32, max_lines: Optional[int] = None) -> float:
        lines = wrap(self.r, text, w * W_IN * DPI, size, bold)
        if max_lines is not None and len(lines) > max_lines:
            lines = lines[:max_lines]
            lines[-1] = lines[-1][:-3] + "..."
        dy = _lh(size, lh)
        for i, ln in enumerate(lines):
            self.fig.text(x, y - i * dy, ln, fontsize=size, color=color,
                          weight="bold" if bold else "normal", va="top")
        return y - len(lines) * dy

    def height(self, w, text, size=8.6, bold=False, lh=1.32) -> float:
        return len(wrap(self.r, text, w * W_IN * DPI, size, bold)) * _lh(size, lh)

    def bullets(self, x, y, w, items: Sequence[str], size=8.4, gap=0.006,
                numbered=False, y_min=0.05, color=INK) -> Tuple[float, int]:
        """Returns (y, number of items drawn)."""
        ind = 0.016 if not numbered else 0.022
        for i, it in enumerate(items):
            h = self.height(w - ind, it, size)
            if y - h < y_min:
                return y, i
            self.fig.text(x, y, f"{i + 1}." if numbered else "-",
                          fontsize=size, va="top", color=color,
                          weight="bold" if numbered else "normal")
            y = self.flow(x + ind, y, w - ind, it, size=size, color=color) - gap
        return y, len(items)

    def caption(self, x, y, w, text, size=7.6) -> float:
        return self.flow(x, y, w, text, size=size, color="#57606a")

    def heading(self, x, y, text, size=10) -> float:
        self.fig.text(x, y, _clean(text), fontsize=size, weight="bold",
                      va="top", color=INK)
        return y - _lh(size, 1.5)

    def hline(self, x0, x1, y, color=FAINT, lw=0.6):
        self.fig.add_artist(Line2D([x0, x1], [y, y], color=color, lw=lw,
                                   transform=self.fig.transFigure))

    def box(self, x, y, w, h, color="#f6f8fa", z=-5):
        self.fig.add_artist(Rectangle((x, y), w, h, facecolor=color,
                                      edgecolor="none", zorder=z,
                                      transform=self.fig.transFigure))

    def axes(self, rect):
        return self.fig.add_axes(rect)

    # -- table ----------------------------------------------------------
    def table(self, x, y, widths: Sequence[float], header: Sequence[str],
              rows: Sequence[Sequence], size=7.6, y_min=0.05, pad=0.004,
              colors: Optional[Sequence] = None, bold_first=False,
              head_size: Optional[float] = None) -> Tuple[float, int]:
        """Draw rows until the page is full. A cell may be a string or a
        (string, colour) pair. Returns (y after the table, rows drawn)."""
        xs = [x]
        for w in widths[:-1]:
            xs.append(xs[-1] + w)
        total = sum(widths)
        hs = head_size or size
        if header:
            hl = [wrap(self.r, h, (w - 0.008) * W_IN * DPI, hs, True)
                  for h, w in zip(header, widths)]
            hh = max(len(l) for l in hl) * _lh(hs, 1.25) + 2 * pad
            self.box(x - 0.003, y - hh, total + 0.006, hh, "#eaeef2")
            for lines, cx in zip(hl, xs):
                for i, ln in enumerate(lines):
                    self.fig.text(cx, y - pad - i * _lh(hs, 1.25), ln,
                                  fontsize=hs, weight="bold", va="top",
                                  color=INK)
            y -= hh
        done = 0
        for ri, row in enumerate(rows):
            cells = []
            for c, w in zip(row, widths):
                txt, col = (c if isinstance(c, tuple) else (c, INK))
                cells.append((wrap(self.r, txt, (w - 0.008) * W_IN * DPI,
                                   size, False), col))
            rh = max(len(l) for l, _ in cells) * _lh(size, 1.25) + 2 * pad
            if y - rh < y_min:
                break
            if colors is not None and colors[ri]:
                self.box(x - 0.003, y - rh, total + 0.006, rh, colors[ri])
            elif ri % 2 == 1:
                self.box(x - 0.003, y - rh, total + 0.006, rh, "#f6f8fa")
            for ci, ((lines, col), cx) in enumerate(zip(cells, xs)):
                for i, ln in enumerate(lines):
                    self.fig.text(cx, y - pad - i * _lh(size, 1.25), ln,
                                  fontsize=size, va="top", color=col,
                                  weight="bold" if (bold_first and ci == 0)
                                  else "normal")
            y -= rh
            done += 1
        self.hline(x - 0.003, x + total + 0.003, y)
        return y - 0.006, done

    def done(self):
        if os.environ.get("GAME_STORY_CHECK") == "1":
            self.check()
        self.doc.figs.append((self.number, self.fig))

    def check(self):
        """Layout self-test (GAME_STORY_CHECK=1): report text that runs
        off the page, text blocks that overlap each other, text lying
        over a chart, and chart titles wider than the page."""
        r = self.r
        W, H = W_IN * DPI, H_IN * DPI
        boxes = []
        for t in self.fig.texts:
            if not t.get_text().strip():
                continue
            bb = t.get_window_extent(r)
            boxes.append((bb, t.get_text()[:50]))
            if bb.x1 > W - 4 or bb.x0 < 2 or bb.y0 < 2 or bb.y1 > H - 2:
                print(f"[check] p{self.number} off page: {t.get_text()[:60]!r}")
        for i in range(len(boxes)):
            a, ta = boxes[i]
            for j in range(i + 1, len(boxes)):
                b, tb = boxes[j]
                ox = min(a.x1, b.x1) - max(a.x0, b.x0)
                oy = min(a.y1, b.y1) - max(a.y0, b.y0)
                if ox > 2 and oy > 2.5:
                    print(f"[check] p{self.number} overlap: {ta!r} / {tb!r}")
        for ax in self.fig.axes:
            ab = ax.get_window_extent(r)
            for bb, tt in boxes:
                ox = min(ab.x1, bb.x1) - max(ab.x0, bb.x0)
                oy = min(ab.y1, bb.y1) - max(ab.y0, bb.y0)
                if ox > 3 and oy > 3:
                    print(f"[check] p{self.number} text over chart: {tt!r}")
            for tobj in (ax.title, ax._left_title, ax._right_title):
                if tobj.get_text():
                    tb = tobj.get_window_extent(r)
                    if tb.x1 > W - 4:
                        print(f"[check] p{self.number} title too wide: "
                              f"{tobj.get_text()[:50]!r}")


def paged_table(doc: Doc, title: str, sub: str, section: str,
                widths, header, rows, size=7.6, colors=None, intro=None,
                bold_first=False, outro: Optional[str] = None):
    """A table that continues on further pages as needed. If a slightly
    smaller font avoids a nearly empty last page, it is used."""
    probe = plt.figure(figsize=(W_IN, H_IN), dpi=DPI)
    r = probe.canvas.get_renderer()

    def pages_needed(sz):
        per = 0.80 - (0.05 if intro else 0)
        tot = 0.0
        for row in rows:
            n = max(len(wrap(r, c[0] if isinstance(c, tuple) else c,
                             (w - 0.008) * W_IN * DPI, sz, False))
                    for c, w in zip(row, widths))
            tot += n * _lh(sz, 1.25) + 0.008
        return tot / per
    need = pages_needed(size)
    frac = need - int(need)
    if 0 < frac < 0.3:
        for sz in (size - 0.3, size - 0.6, size - 0.9):
            if sz >= 6.4 and pages_needed(sz) <= int(need) * 0.98:
                size = sz
                break
    plt.close(probe)
    i, first = 0, True
    while True:
        pg = doc.page(title + ("" if first else " (continued)"), sub,
                      section=section if first else None)
        y = pg.top
        if first and intro:
            y = pg.flow(0.04, y, 0.92, intro, size=8.4) - 0.01
        y, n = pg.table(0.04, y, widths, header, rows[i:], size=size,
                        colors=colors[i:] if colors else None,
                        bold_first=bold_first, y_min=0.07)
        i += n
        if i >= len(rows) or n == 0:
            if outro and y - pg.height(0.92, outro, 8) > 0.05:
                pg.caption(0.04, y - 0.004, 0.92, outro, size=8)
            pg.done()
            break
        pg.done()
        first = False


# ── chart helpers ─────────────────────────────────────────────────────

def time_axis(ax, T, label=False):
    ax.set_xlim(0, max(T, 60))
    step = 60 if T <= 600 else 120 if T <= 1320 else 240
    ax.set_xticks(range(0, int(T) + 1, step))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda t, _p=None: mmss(t)))
    ax.grid(True, alpha=0.25)
    ax.tick_params(labelsize=7.5)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    if label:
        ax.set_xlabel("game time (m:ss)", fontsize=7.5)


def bands(ax, s, label=True):
    for i, (t, name, _) in enumerate(s.strategy):
        t1 = s.strategy[i + 1][0] if i + 1 < len(s.strategy) else s.T
        ax.axvspan(t, t1, color=STRAT_COLORS.get(name, "#f6f8fa"),
                   zorder=0, lw=0)
        if label and t1 - t > 0.09 * max(s.T, 1):
            ax.text((t + t1) / 2, 1.0, name.replace("_", " "),
                    transform=ax.get_xaxis_transform(), ha="center",
                    va="bottom", fontsize=7.2, color=GREY)


def marks(ax, s):
    tr = ax.get_xaxis_transform()
    for e in s.g.by.get("attack_launch", []):
        ax.axvline(e["t"], color=GREEN, lw=0.9, alpha=0.8, zorder=1)
        ax.plot([e["t"]], [0.97], marker="^", color=GREEN, ms=7,
                transform=tr, clip_on=False, zorder=5)
    for e in s.g.by.get("attack_recall", []):
        ax.axvline(e["t"], color=RED, lw=0.9, ls="--", alpha=0.8, zorder=1)
        ax.plot([e["t"]], [0.97], marker="v", color=RED, ms=7,
                transform=tr, clip_on=False, zorder=5)
    for e in s.g.by.get("cliff_guard", []):
        ax.plot([e["t"]], [0.90], marker="x", color=AMBER, ms=6, mew=1.6,
                transform=tr, clip_on=False, zorder=5)
    for e in s.g.by.get("approach", []):
        if e.get("state") == "assault":
            ax.plot([e["t"]], [0.97], marker="*", color="black", ms=9,
                    transform=tr, clip_on=False, zorder=6)
    for b in s.structs:
        if b["name"] in sd.TOWNHALLS and b["t_done"]:
            ax.plot([b["t_done"]], [0.03], marker="s", color=BLUE, ms=5,
                    transform=tr, clip_on=False, zorder=5)


MARK_LEGEND = ("green ^ attack launched    red v attack called off    "
               "amber x cliff guard fired    black * assault up the enemy "
               "ramp    blue square = one of our new bases finished    "
               "background colour = active strategy")


def fit_bounds(b, rect, pad=4.0, min_size=28.0):
    """Grow (x0, x1, y0, y1) to the aspect of the axes rectangle."""
    x0, x1, y0, y1 = b
    x0, x1, y0, y1 = x0 - pad, x1 + pad, y0 - pad, y1 + pad
    w, h = max(x1 - x0, min_size), max(y1 - y0, min_size)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    asp = (rect[2] * W_IN) / (rect[3] * H_IN)
    if w / h < asp:
        w = h * asp
    else:
        h = w / asp
    return cx - w / 2, cx + w / 2, cy - h / 2, cy + h / 2


def draw_terrain(ax, s, bounds=None):
    """Height shading (lighter = higher) with unwalkable ground in grey."""
    import numpy as np
    T = s.terrain
    if T is not None:
        h = T["terrain"].astype(float)
        p = T["pathing"]
        walk = p > 0
        if bounds is None:
            ys, xs = np.nonzero(walk)
            bounds = (xs.min() - 3, xs.max() + 4, ys.min() - 3, ys.max() + 4)
        lo = h[walk].min() if walk.any() else 0
        hi = h[walk].max() if walk.any() else 255
        H, W = h.shape
        ax.imshow(h, origin="lower", cmap="YlGn_r", vmin=lo - (hi - lo) * 1.2,
                  vmax=hi + (hi - lo) * 0.2, extent=(0, W, 0, H), zorder=0,
                  interpolation="nearest")
        blocked = np.where(walk, np.nan, 1.0)
        ax.imshow(blocked, origin="lower", cmap="Greys", vmin=0, vmax=3.4,
                  extent=(0, W, 0, H), zorder=1, interpolation="nearest")
    elif bounds is None:
        pts = [p for _, p in s.lm.our_bases] + [p for _, p, _ in s.lm.enemy_bases]
        if pts:
            bounds = (min(p[0] for p in pts) - 25, max(p[0] for p in pts) + 25,
                      min(p[1] for p in pts) - 25, max(p[1] for p in pts) + 25)
        else:
            bounds = (0, 180, 0, 180)
    ax.set_xlim(bounds[0], bounds[1])
    ax.set_ylim(bounds[2], bounds[3])
    ax.set_aspect("equal", adjustable="box")
    ax.tick_params(labelsize=6.5, length=2)
    for sp in ax.spines.values():
        sp.set_color(FAINT)
    return bounds


def draw_landmarks(ax, s, bounds, t=None, small=False, names=True,
                   ramp_names=True):
    lm = s.lm
    fs = 6.2 if small else 7

    def inside(p):
        return (p is not None and bounds[0] <= p[0] <= bounds[1]
                and bounds[2] <= p[1] <= bounds[3])

    def label(p, text, color, dy=2.2):
        if names and inside(p):
            ax.text(p[0], p[1] + dy, text, fontsize=fs, color=color,
                    ha="center", va="bottom", zorder=12, weight="bold",
                    bbox=dict(boxstyle="round,pad=0.12", fc="white",
                              ec="none", alpha=0.75))
    for i, (t0, p) in enumerate(lm.our_bases):
        if t is not None and t0 > t:
            continue
        if inside(p):
            ax.plot([p[0]], [p[1]], marker="s", ms=8 if small else 10,
                    mfc="none", mec=BLUE, mew=1.8, zorder=10)
            label(p, "our " + lm.base_name(i), BLUE)
    for i, (t0, p, died) in enumerate(lm.enemy_bases):
        if t is not None and (t0 > t or (died is not None and died < t)):
            continue
        if inside(p):
            ax.plot([p[0]], [p[1]], marker="s", ms=8 if small else 10,
                    mfc="none", mec=RED, mew=1.8, zorder=10)
            label(p, "enemy " + lm.base_name(i), RED)
    for p, text, col in ((lm.our_ramp, "our ramp", BLUE),
                         (lm.enemy_ramp, "enemy ramp", RED)):
        if inside(p):
            ax.plot([p[0]], [p[1]], marker="^", ms=6, color=col, zorder=10)
            if ramp_names:
                label(p, text, col, dy=-5.2 if small else -4.5)
    if inside(lm.staging):
        ax.plot([lm.staging[0]], [lm.staging[1]], marker="D", ms=5,
                color=PURPLE, zorder=10)
        label(lm.staging, "staging", PURPLE, dy=-5.0)


# ── page 1: at a glance (drawn last) ──────────────────────────────────

def page_glance(doc: Doc):
    s, g = doc.s, doc.s.g
    capped = (not s.win) and s.T >= 1195
    title = (f"{s.gid}  -  {'WIN' if s.win else 'LOSS'} vs {s.race} "
             f"({s.diff}) on {s.map}  -  {mmss(s.T)}")
    sub = (f"run {s.run}" + ("   -   hit the 20-minute limit: counted as a "
                              "loss" if capped else "")
           + "   -   our bot plays Terran; all times are game time m:ss; "
           "'replay' marks facts taken from the replay file (the truth), "
           "everything else is what the bot itself logged")
    pg = doc.page(title, sub, GREEN if s.win else RED, number=1)
    y = pg.heading(0.04, pg.top, "The game in brief")
    y = pg.flow(0.04, y, 0.92, tx.story_brief(s), size=8.8) - 0.012

    h = max(0.20, min(0.31, y - 0.47))
    ax = pg.axes([0.07, y - h, 0.89, h - 0.02])
    bands(ax, s)
    if s.rp is not None:
        tt, va = s.rp.value_series(1)
        _, vb = s.rp.value_series(2)
        ax.plot(tt, va, color=BLUE, lw=2, label="our army value")
        ax.plot(tt, vb, color=RED, lw=2, label="enemy army value (replay)")
        ax.set_ylabel("army value (minerals + gas)", fontsize=7.5)
    else:
        ax.plot([x["t"] for x in g.snaps], [x["army"] for x in g.snaps],
                color=BLUE, lw=2, label="our army (units)")
        ax.set_ylabel("army units", fontsize=7.5)
    for f in s.fights:
        if f.kind == "battle" and f.size >= 600:
            ax.axvspan(f.t0, max(f.t1, f.t0 + 4), color=RED if f.result ==
                       "lost" else GREEN if f.result == "won" else GREY,
                       alpha=0.18, lw=0, zorder=1)
            ax.text((f.t0 + f.t1) / 2, 0.80, str(f.no),
                    transform=ax.get_xaxis_transform(), fontsize=6.5,
                    ha="center", color=INK)
    marks(ax, s)
    time_axis(ax, s.T)
    ax.set_ylim(bottom=0)
    hs = ax.get_legend_handles_labels()[0] + [
        Line2D([], [], marker="^", color=GREEN, ls="", ms=7),
        Line2D([], [], marker="v", color=RED, ls="", ms=7),
        Line2D([], [], marker="x", color=AMBER, ls="", ms=6, mew=1.6),
        Line2D([], [], marker="*", color="black", ls="", ms=9),
        Line2D([], [], marker="s", color=BLUE, ls="", ms=5),
        Rectangle((0, 0), 1, 1, fc=RED, alpha=0.25),
        Rectangle((0, 0), 1, 1, fc=GREEN, alpha=0.25)]
    ls_ = ax.get_legend_handles_labels()[1] + [
        "attack launched", "attack called off", "cliff guard fired",
        "assault up the enemy ramp", "our new base finished",
        "battle we lost (number = fight)", "battle we won"]
    ax.legend(hs, ls_, loc="upper center", bbox_to_anchor=(0.5, -0.09),
              ncol=5, fontsize=7, frameon=False, columnspacing=1.4,
              handletextpad=0.5)
    y = y - h - 0.075
    y = pg.caption(0.07, y, 0.89, "Chart: value of both armies over the "
                   "game (units alive x their cost, from the replay). "
                   "Background colour = the strategy active at that time "
                   "(named above the chart). Read: where the red line is "
                   "above the blue one the enemy had the bigger army; a "
                   "sharp drop of a line is an army dying.") - 0.012

    # key numbers (left)
    sc = g.score or {}
    us_sc, th_sc = sc.get("us", {}), sc.get("them", {})
    plans = " -> ".join(f"{e['plan']} ({mmss(e['t'])})"
                        for e in g.by.get("plan_change", [])) or "none"
    phases = " -> ".join(f"{tx.PHASE_ATTACK.get(n, '?')} ({mmss(t)})"
                         for t, n in s.phases) or "never"
    la = g.by.get("attack_launch", [])
    bt = [f for f in s.fights if f.kind == "battle"]
    rows = [
        ("Strategy", s.path_text()),
        ("Army mix", plans),
        ("Attack size", phases),
        ("Attacks", f"{len(la)} launched"
         + (f" (first {mmss(la[0]['t'])})" if la else "")
         + f", {len(g.by.get('attack_recall', []))} called off, "
         f"{len(g.by.get('cliff_guard', []))} cliff-guard reaction(s)"),
        ("Economy", f"{tx.W(s, 360)} workers at 6:00 (experts 44), "
         f"{tx.W(s, 480)} at 8:00 (57); bases {tx.B(s, 360)} at 6:00, "
         f"{tx.B(s, 480)} at 8:00 (experts 3)"
         if s.T >= 480 else
         f"{tx.W(s, min(s.T, 360))} workers at "
         f"{mmss(min(s.T, 360))} (experts 44 at 6:00); "
         f"{tx.B(s, min(s.T, 360))} bases"),
        ("Fights", f"{len(bt)} battles and {len(s.fights) - len(bt)} raids "
         f"or skirmishes; "
         f"value lost {sum(f.value_lost(1) for f in s.fights):,}, "
         f"destroyed {sum(f.value_lost(2) for f in s.fights):,} (replay)"),
    ]
    if us_sc:
        rows.append(("Score screen",
                     f"we killed {us_sc.get('units_killed', '?')} units and "
                     f"razed {us_sc.get('structures_razed', '?')} buildings; "
                     f"they killed {th_sc.get('units_killed', '?')} and "
                     f"razed {th_sc.get('structures_razed', '?')}"))
    y0 = y
    y = pg.heading(0.04, y0, "Key facts", 9.5)
    for k, v in rows:
        pg.fig.text(0.04, y, k, fontsize=8, weight="bold", va="top")
        y = pg.flow(0.125, y, 0.47, v, size=8, max_lines=3) - 0.004
    # contents (right)
    yc = pg.heading(0.64, y0, "What is on the following pages", 9.5)
    for name, no in doc.toc:
        pg.fig.text(0.64, yc, name, fontsize=7.8, va="top")
        pg.fig.text(0.955, yc, str(no), fontsize=7.8, va="top", ha="right",
                    color=GREY)
        yc -= _lh(7.8, 1.32)
    yw = min(y, yc) - 0.008
    words = ("Words. Strategy: the bot's overall posture (when it may "
             "attack, how it defends). Attack size: the army size needed "
             "before an attack may launch; it steps up with a clock-"
             "driven stage. Army mix: the unit recipe against this enemy "
             "race. Value: minerals + gas of the units alive, counted "
             "from the replay - the one size scale used in this "
             "document. Strength ratio: the bot's own estimate of our "
             "army against every enemy unit it has ever seen. Controller: "
             "the bot's micro module (log name SMPC). A full glossary, "
             "the strategy rules and the list of missing log rows are in "
             "_index.pdf in this folder.")
    if yw - pg.height(0.92, words, 7.3) > 0.035:
        pg.caption(0.04, yw, 0.92, words, size=7.3)
    pg.done()


# ── why won / lost ────────────────────────────────────────────────────

def page_why(doc: Doc):
    s = doc.s
    head, ev = tx.why_page(s)
    pg = doc.page(f"Why this game was {'won' if s.win else 'lost'}",
                  "The cause in one paragraph, the evidence for it, and two "
                  "charts that show the turning points. Fight numbers refer "
                  "to the fight pages.", GREEN if s.win else RED,
                  section="Why the game was won or lost")
    y = pg.flow(0.04, pg.top, 0.47, head, size=10.2, bold=True) - 0.014
    y = pg.heading(0.04, y, "Evidence", 9.5)
    rec = tx.recoverable(s)
    y, n = pg.bullets(0.04, y, 0.47, ev, size=8.0 if rec else 8.3,
                      numbered=True, y_min=0.06 if not rec else 0.30)
    if rec and y > 0.2:
        y = pg.heading(0.04, y - 0.006, "Was it recoverable when the bot "
                       "left?", 9.5)
        pg.bullets(0.04, y, 0.47, rec, size=7.9, y_min=0.05)

    if s.rp is not None:
        ax = pg.axes([0.58, 0.60, 0.38, 0.25])
        ax.plot(s.rp.us.t, s.rp.us.collection_rate, color=BLUE, lw=1.8,
                label="our income")
        ax.plot(s.rp.them.t, s.rp.them.collection_rate, color=RED, lw=1.8,
                label="enemy income")
        df = tx.decisive_fight(s)
        if df is not None:
            ax.axvline(df.t0, color=INK, lw=1.0, ls="--")
            ax.text(df.t0, 1.01, f"fight {df.no}",
                    transform=ax.get_xaxis_transform(), fontsize=7,
                    ha="center", va="bottom")
        time_axis(ax, s.T)
        ax.set_ylim(bottom=0)
        ax.legend(fontsize=7, frameon=False, loc="upper left")
        ax.set_title("Income of both sides, minerals + gas per minute "
                     "(replay)", fontsize=8.5, loc="left", pad=12)
        yc = pg.caption(0.58, 0.565, 0.38,
                        "Dashed line: the decisive fight. Read: the side "
                        "with the higher line can replace what it loses; "
                        "a falling line is workers dying or bases lost. "
                        "(The army-value chart is on page 1.)")
        # cumulative losses
        ax = pg.axes([0.58, 0.20, 0.38, 0.25])
        for pid, col, lab in ((1, BLUE, "value we lost"),
                              (2, RED, "value the enemy lost")):
            ts, vs, acc = [0.0], [0.0], 0.0
            for u in s.rp.deaths():
                if u.pid == pid:
                    acc += sd.value(u.name0)
                    ts.append(u.died)
                    vs.append(acc)
            ts.append(s.T)
            vs.append(acc)
            ax.step(ts, vs, where="post", color=col, lw=1.8, label=lab)
        time_axis(ax, s.T, label=True)
        ax.set_ylim(bottom=0)
        ax.legend(fontsize=7, frameon=False, loc="upper left")
        ax.set_title("Running total of value destroyed: units, workers "
                     "and buildings (replay)", fontsize=8.5, loc="left")
        pg.caption(0.58, 0.145, 0.38,
                   "Each step is something dying. Read: a tall blue step is "
                   "a fight we lost badly; when the red line climbs while "
                   "blue stays flat we are killing for free.")
    pg.done()


# ── decision timeline ─────────────────────────────────────────────────

def page_decisions(doc: Doc):
    s = doc.s
    rows, colors = [], []
    for d in s.decisions:
        rows.append([mmss(d["t"]), (d["tag"], TAG_COLORS.get(d["tag"], INK)),
                     d["text"]])
        colors.append("#fff5f5" if d["tag"] == "FIGHT" else
                      "#f5f0ff" if d["tag"] == "STRATEGY" else
                      "#eefbf0" if d["tag"] in ("ATTACK",) else
                      "#fff8e6" if d["tag"] in ("GUARD", "RECALL") else None)
    paged_table(
        doc, "Decision timeline: what the bot decided, when and why",
        "Every decision the log records, in time order, with the numbers "
        "that opened or closed it. STRATEGY = overall posture; ATK SIZE = "
        "the army size needed to attack (a clock-driven stage); ARMY MIX = "
        "which units to build against this enemy; ATTACK / RECALL / GUARD "
        "= army orders; FIGHT = what then happened (replay). Sizes are "
        "given as value = minerals + gas of the units alive (replay); a "
        "'strength ratio' is the bot's own estimate.",
        "Decision timeline (strategy, plans, attacks)",
        [0.045, 0.078, 0.797], ["time", "kind", "what happened and why"],
        rows, size=7.7, colors=colors)


# ── strategy record and switches ──────────────────────────────────────

def _world_line(w: dict) -> str:
    def g(k, d="?"):
        v = w.get(k)
        return d if v is None else v
    return (f"bases {g('bases')}, workers {g('workers')}, army units "
            f"{g('army')}, supply {g('supply')}, minerals banked "
            f"{g('bank')}; strength ratio {tx.fmt_ratio(w.get('army_ratio'))}"
            f"; enemy combat units ever seen {g('enemy_army_seen')}, enemy "
            f"bases known {g('enemy_bases')}; enemy near our bases "
            f"{'YES' if w.get('home_threat') else 'no'}; attacking "
            f"{'YES' if w.get('attacking') else 'no'}; attacks called off "
            f"so far {g('failed_attacks')}; seconds since an enemy was last "
            f"near our bases {g('t_since_threat', 'never')}.")


def _cond_values(name: str, w: dict) -> str:
    if name == "all_out":
        return f"supply {w.get('supply')} (needs 170)"
    if name == "hold_the_line":
        return (f"enemy near bases {'YES' if w.get('home_threat') else 'no'}"
                f", ratio {tx.fmt_ratio(w.get('army_ratio'))} (needs < 1.0)"
                f", attacking {'YES' if w.get('attacking') else 'no'}")
    if name == "contain":
        return f"attacks called off {w.get('failed_attacks')} (needs 2)"
    if name == "macro_pressure":
        return (f"{w.get('t_since_threat')} s since last threat (needs > 60)"
                f", ratio {tx.fmt_ratio(w.get('army_ratio'))} (needs >= 2.0)")
    return ""


def page_strategy(doc: Doc):
    s, g = doc.s, doc.s.g
    evs = g.by.get("strategy", [])
    states = g.by.get("strategy_state", [])
    pg = doc.page("Strategy: each choice, the world it was made in, and "
                  "the alternatives",
                  "One block per strategy the bot was in. 'World' is the "
                  "bot's own summary of the game at that second (its "
                  "belief, not the truth). 'Conditions' are the fixed "
                  "rules that can switch strategy; they are checked every "
                  "second once a strategy has been held 45 s (60 s for "
                  "hold_the_line).",
                  section="Strategy choices and switch conditions")
    y = pg.top
    if not evs:
        pg.flow(0.04, y, 0.9, "This log has no strategy rows.")
        pg.done()
        return
    prev_knobs: dict = {}
    for i, e in enumerate(evs):
        t0 = e["t"]
        t1 = evs[i + 1]["t"] if i + 1 < len(evs) else s.T
        w = e.get("world") or {}
        blocks: List[Tuple[str, str, bool]] = []
        if e.get("from") is None:
            head = f"{mmss(t0)}  START in {e['to']}  (held until {mmss(t1)})"
            why = e.get("why", "")
            blocks.append(("Why", "Fixed by the launch setting W_STRATEGY "
                           "(the person starting the batch chose it); the "
                           "bot did not pick it from scouting."
                           if "W_STRATEGY" in why else why, False))
        else:
            head = (f"{mmss(t0)}  SWITCH {e['from']} -> {e['to']}  "
                    f"(held until {mmss(t1)})")
            blocks.append(("Why", f"The transition '{e.get('why')}' fired: "
                           + tx.COND_TEXT.get(e["to"], ""), False))
        blocks.append(("Meaning", tx.STRATEGY_ABOUT.get(e["to"], ""), False))
        if e.get("from") is not None:
            blocks.append(("World", _world_line(w), False))
            chk = e.get("checks") or {}
            if chk:
                blocks.append(("Conditions", "; ".join(
                    f"-> {k}: {'TRUE' if v else 'false'} "
                    f"[{_cond_values(k, w)}]" for k, v in chk.items()), False))
            if s.rp is not None:
                ea, oa = s.rp.army_at(2, t0), s.rp.army_at(1, t0)
                blocks.append(("Replay truth",
                               f"at {mmss(t0)}: enemy army "
                               f"{sum(ea.values())} units worth "
                               f"{s.rp.army_value_at(2, t0):,.0f} "
                               f"({comp_text(ea, 4)}); ours "
                               f"{sum(oa.values())} worth "
                               f"{s.rp.army_value_at(1, t0):,.0f} "
                               f"({comp_text(oa, 4)}).", False))
        kn = e.get("knobs") or {}
        ch = []
        for k, v in kn.items():
            if prev_knobs.get(k) != v and k in tx.KNOB_TEXT:
                ch.append(tx.knob_text(k, v))
        gone = [k for k in prev_knobs if k not in kn and k in tx.KNOB_TEXT]
        if e.get("from") is None:
            blocks.append(("Sets", "; ".join(ch) + ".", False))
        else:
            txt = "; ".join(ch) if ch else "no new switches"
            if gone:
                txt += ". Switched off again: " + "; ".join(
                    tx.knob_text(k, prev_knobs[k]) for k in gone)
            blocks.append(("Changes", txt + ".", False))
        prev_knobs = kn
        # while it was active
        st = [x for x in states if t0 <= x["t"] < t1]
        if st:
            ratios = [x["world"]["army_ratio"] for x in st
                      if x["world"].get("army_ratio") is not None]
            thr = sum(1 for x in st if x["world"].get("home_threat"))
            sup = max(x["world"].get("supply", 0) for x in st)
            opened = Counter()
            for x in st:
                for k, v in (x.get("checks") or {}).items():
                    if v:
                        opened[k] += 1
            nxt = evs[i + 1]["to"] if i + 1 < len(evs) else None
            txt = (f"{len(st)} half-minute samples. Strength ratio ranged "
                   + (f"{min(ratios):.2f} to {max(ratios):.2f}" if ratios
                      else "unknown (no enemy army seen)")
                   + f"; enemy near our bases in {thr} sample(s); highest "
                   f"supply {sup} (all_out needs 170); attacks called off "
                   f"by the end: {st[-1]['world'].get('failed_attacks')} "
                   f"(contain needs 2).")
            if opened:
                txt += (" Conditions seen true at a sample: "
                        + ", ".join(f"{k} x{v}" for k, v in opened.items())
                        + ".")
            txt += (f" Ended by the switch to {nxt}." if nxt else
                    " Still active when the game ended.")
            blocks.append(("While active", txt, False))
        # height needed
        need = _lh(9.4, 1.6) + sum(
            pg.height(0.80, b[1], 8.2) + 0.004 for b in blocks) + 0.02
        if y - need < 0.05:
            pg.done()
            pg = doc.page("Strategy: each choice, the world it was made "
                          "in, and the alternatives (continued)", "")
            y = pg.top
        pg.box(0.035, y - _lh(9.4, 1.6) + 0.004, 0.93, _lh(9.4, 1.6),
               STRAT_COLORS.get(e["to"], "#f6f8fa"))
        pg.fig.text(0.04, y, head, fontsize=9.4, weight="bold", va="top")
        y -= _lh(9.4, 1.7)
        for k, v, _ in blocks:
            pg.fig.text(0.04, y, k, fontsize=8.2, weight="bold", va="top",
                        color="#57606a")
            y = pg.flow(0.135, y, 0.82, v, size=8.2) - 0.004
        y -= 0.014
    pg.caption(0.04, y, 0.92, "The full list of strategies and the rules "
               "that switch between them is in _index.pdf in this folder.")
    pg.done()


# ── gates over time ───────────────────────────────────────────────────

def page_gates(doc: Doc):
    s, g = doc.s, doc.s.g
    pg = doc.page("The numbers behind the decisions, over time",
                  "Top to bottom: which strategy / attack-size stage / army "
                  "mix was active (a label is left out where it does not "
                  "fit); "
                  "the strength ratio that gates attacks and strategy "
                  "switches; army size against the size needed to attack; "
                  "supply against the 170 needed for all_out.",
                  section="Decision gates over time (charts)")
    x0, w = 0.09, 0.86
    states = g.by.get("strategy_state", [])
    # strips
    ax = pg.axes([x0, 0.775, w, 0.075])
    rowsdef = [("strategy", [(t, n) for t, n, _ in s.strategy]),
               ("phase", [(0.0, "start")] + [(t, n) for t, n in s.phases]),
               ("plan", [(e["t"], e["plan"])
                         for e in g.by.get("plan_change", [])])]
    pal = ["#ddf4ff", "#fff8c5", "#dafbe1", "#ffebe9", "#fbefff", "#f6f8fa"]
    for ri, (name, seq) in enumerate(rowsdef):
        yb = 2 - ri
        for i, (t, n) in enumerate(seq):
            t1 = seq[i + 1][0] if i + 1 < len(seq) else s.T
            col = (STRAT_COLORS.get(n, "#f6f8fa") if name == "strategy"
                   else pal[i % len(pal)])
            ax.barh(yb, t1 - t, left=t, height=0.86, color=col,
                    edgecolor="#8c959f", lw=0.5)
            wpx = (t1 - t) / max(s.T, 60) * w * W_IN * DPI
            if _tw(pg.r, n, 6.6, False) < wpx - 6:
                ax.text(t + (t1 - t) / 2, yb, n, ha="center", va="center",
                        fontsize=6.6)
    ax.set_yticks([2, 1, 0])
    ax.set_yticklabels(["strategy", "attack-size stage", "army mix"],
                       fontsize=7)
    ax.set_ylim(-0.5, 2.5)
    time_axis(ax, s.T)
    ax.grid(False)
    ax.set_xticklabels([])

    # ratio
    ax = pg.axes([x0, 0.56, w, 0.185])
    ts = [x["t"] for x in states if x["world"].get("army_ratio") is not None]
    rs = [min(x["world"]["army_ratio"], 6.0) for x in states
          if x["world"].get("army_ratio") is not None]
    for i, x in enumerate(states):
        if x["world"].get("home_threat"):
            t1 = states[i + 1]["t"] if i + 1 < len(states) else s.T
            ax.axvspan(x["t"], t1, color=RED, alpha=0.13, lw=0)
    for a, b, _ in tx.attacking_spans(s):
        ax.axvspan(a, b, color=GREEN, alpha=0.10, lw=0)
    ax.plot(ts, rs, color=INK, lw=1.4, marker="o", ms=3,
            label="strength ratio (sampled every 30 s)")
    # required ratio over time
    need_t, need_r = [], []
    for t in range(0, int(s.T) + 1, 5):
        need_t.append(t)
        need_r.append(tx.ratio_need_at(s, t))
    ax.step(need_t, need_r, where="post", color=GREEN, lw=1.2, ls="--",
            label="ratio needed to launch an attack")
    ax.axhline(1.0, color=RED, lw=0.9, ls=":",
               label="1.0: below it with enemies at home = hold_the_line")
    for e in g.by.get("attack_launch", []):
        ax.plot([e["t"]], [min(e["ratio"], 6.0)], marker="^", color=GREEN,
                ms=8, zorder=6)
        ax.annotate(f"launch {e['ratio']:.2f}", (e["t"], min(e["ratio"], 6.0)),
                    xytext=(4, 6), textcoords="offset points", fontsize=7,
                    color=GREEN)
    ax.set_ylim(0, 6.2)
    ax.set_ylabel("ours / enemy known", fontsize=7.5)
    ax.legend(fontsize=6.8, frameon=True, framealpha=0.8, edgecolor="none",
              loc="upper left", ncol=3)
    time_axis(ax, s.T)
    ax.set_xticklabels([])

    # army vs need
    ax = pg.axes([x0, 0.36, w, 0.17])
    st_t = [x["t"] for x in g.snaps]
    ax.plot(st_t, [x["army"] for x in g.snaps], color=BLUE, lw=1.8,
            label="our army units")
    nt, nv = [], []
    for x in g.snaps:
        n = tx.attack_need_at(s, x["t"])
        nt.append(x["t"])
        nv.append(n if n < 900 else float("nan"))
    ax.step(nt, nv, where="post", color=GREEN, lw=1.2, ls="--",
            label="army size needed to attack")
    if s.rp is not None:
        ax.plot(s.rp.comp_times, [sum(c.values()) for c in s.rp.comp[2]],
                color=RED, lw=1.2, alpha=0.8,
                label="enemy army units (replay, truth)")
    seen_t = [x["t"] for x in states]
    ax.plot(seen_t, [x["world"].get("enemy_army_seen", 0) for x in states],
            color=RED, lw=1.0, ls=":", label="enemy units the bot had seen")
    for e in g.by.get("attack_launch", []):
        ax.plot([e["t"]], [e["army"]], marker="^", color=GREEN, ms=8, zorder=6)
    for e in g.by.get("attack_recall", []):
        ax.plot([e["t"]], [e["army"]], marker="v", color=RED, ms=8, zorder=6)
    for e in g.by.get("cliff_guard", []):
        ax.plot([e["t"]], [e["army"]], marker="x", color=AMBER, ms=7, mew=1.8,
                zorder=6)
    ax.set_ylim(bottom=0)
    ax.set_ylabel("units", fontsize=7.5)
    ax.legend(fontsize=7, frameon=False, loc="upper left", ncol=2)
    time_axis(ax, s.T)
    ax.set_xticklabels([])

    # supply
    ax = pg.axes([x0, 0.20, w, 0.13])
    ax.plot(st_t, [x["supply"][0] for x in g.snaps], color=BLUE, lw=1.6,
            label="supply used")
    ax.plot(st_t, [x["supply"][1] for x in g.snaps], color=GREY, lw=1.0,
            label="supply cap")
    ax.axhline(170, color=PURPLE, lw=0.9, ls="--")
    ax.text(2, 172, "170: switch to all_out", fontsize=6.5, color=PURPLE)
    ax.set_ylim(0, 210)
    ax.set_ylabel("supply", fontsize=7.5)
    ax.legend(fontsize=7, frameon=False, loc="center left")
    time_axis(ax, s.T, label=True)
    pg.caption(0.04, 0.145, 0.92,
               "How to read. Ratio chart: red background = the bot saw 3+ "
               "enemy combat units near one of our bases at that sample; "
               "green background = an attack was under way. An attack "
               "launches when the black line reaches the dashed green line "
               "AND the army (blue, third chart) reaches its dashed green "
               "line. In the third chart the gap between the solid red line "
               "(enemy units really alive) and the dotted red line (enemy "
               "units the bot had ever seen) is what the bot did not know; "
               "the ratio in the second chart is computed from the dotted "
               "one. Green ^ launch, red v recall, amber x cliff guard.")
    pg.done()


# ── knowledge versus truth ────────────────────────────────────────────

_NONCOMBAT = {"SCV", "Drone", "Probe", "Overlord", "Larva", "Egg", "MULE",
              "Overseer", "Changeling", "Broodling"}


def _seen_text(snap: Optional[dict]) -> str:
    if not snap:
        return "nothing"
    units = (snap.get("enemy") or {}).get("units") or {}
    c = {k: v for k, v in units.items() if canon(k) not in _NONCOMBAT
         and "Changeling" not in k}
    return comp_text(c, 5) if c else "no combat unit yet"


def page_intel(doc: Doc):
    s, g = doc.s, doc.s.g
    pg = doc.page("What the bot knew about the enemy, and what was really "
                  "there",
                  "The bot only knows what its units, scouts and scans have "
                  "seen. Its list keeps the largest count ever seen of each "
                  "enemy unit type (dead units stay on it, unseen ones are "
                  "missing). The replay has the truth.",
                  section="What the bot knew vs the truth (scouting)")
    y = pg.top
    # table of key moments
    moments: List[Tuple[float, str]] = []
    for t in (180, 300, 420, 540, 720, 900):
        if t < s.T - 20:
            moments.append((float(t), "clock"))
    for k, e in enumerate(g.by.get("attack_launch", [])):
        moments.append((e["t"], f"attack {k + 1} launched"))
    for e in g.by.get("strategy", [])[1:]:
        moments.append((e["t"], f"switch to {e['to']}"))
    fc = s.first_enemy_contact()
    if fc is not None:
        moments.append((fc.td0 - 1, f"1 s before the first death of the "
                        f"first enemy attack (fight {fc.no})"))
    moments.sort()
    rows = []
    for t, what in moments[:13]:
        sn = tx.snap_at(s, t + 1.5)
        st = tx.state_at(s, t + 1.5)
        seen_n = st["world"].get("enemy_army_seen") if st else "?"
        if s.rp is not None:
            ea, oa = s.rp.army_at(2, t), s.rp.army_at(1, t)
            truth = (f"{sum(ea.values())} units, value "
                     f"{s.rp.army_value_at(2, t):,.0f}: {comp_text(ea, 4)}")
            ours = (f"{sum(oa.values())} units, value "
                    f"{s.rp.army_value_at(1, t):,.0f}")
        else:
            truth, ours = "no replay", f"{sn.get('army') if sn else '?'} units"
        rows.append([mmss(t), what, f"{seen_n} seen: {_seen_text(sn)}",
                     truth, ours])
    y = pg.heading(0.04, y, "Enemy army: the bot's list against the replay, "
                   "at the moments that mattered", 9.5)
    y, _ = pg.table(0.04, y, [0.045, 0.15, 0.27, 0.33, 0.125],
                    ["time", "moment", "bot's list (largest counts ever "
                     "seen, top types)", "replay: enemy army alive",
                     "our army (replay)"], rows, size=7.4, y_min=0.42)
    y = pg.caption(0.04, y, 0.92,
                   "Read: where the replay column is much larger than the "
                   "bot's list, the attack gate and the strategy switches "
                   "were working with an underestimate. The log keeps only "
                   "the six largest counts, so small numbers of a unit type "
                   "may be missing from the bot's column.") - 0.016

    ybot = y
    # left: scouting
    yl = pg.heading(0.04, ybot, "Scouting missions and sightings", 9.5)
    outs = list(g.by.get("scout_outcome", []))
    srow = []
    for e in g.by.get("scout_dispatch", []):
        o = next((x for x in outs if x["t"] >= e["t"]
                  and x["mission"] == e["spec"]), None)
        if o is not None:
            outs.remove(o)
        srow.append([mmss(e["t"]), e["unit"],
                     e["dest"].replace("enemy_", "").replace("_", " "),
                     (f"{o['outcome']} {mmss(o['t'])}",
                      RED if o["outcome"] == "killed" else INK)
                     if o else "-"])
    for e in g.by.get("scan", []):
        srow.append([mmss(e["t"]), "scan", s.lm.where(e["xy"], e["t"])
                     .replace("at the ", ""), e.get("why", "")])
    for e in g.by.get("detect", []):
        if e.get("what") == "scan":
            srow.append([mmss(e["t"]), "scan", s.lm.where(e["xy"], e["t"])
                         .replace("at the ", ""),
                         "hidden " + str(e.get("unit", "")).title()[:14]])
    srow.sort(key=lambda r: (int(r[0].split(":")[0]) * 60
                             + int(r[0].split(":")[1])))
    killed = sum(1 for e in g.by.get("scout_outcome", [])
                 if e.get("outcome") == "killed")
    yl, n = pg.table(0.04, yl, [0.045, 0.06, 0.17, 0.12],
                     ["sent", "unit", "to", "outcome"], srow[:15], size=7.3,
                     y_min=0.11)
    extra = f" ({len(srow) - n} more not shown)" if n < len(srow) else ""
    yl = pg.caption(0.04, yl, 0.40,
                    f"{len(g.by.get('scout_dispatch', []))} scouts sent, "
                    f"{killed} killed, {len(g.by.get('scan', []))} scanner "
                    f"sweeps{extra}. The log does not record what each "
                    f"scout saw.")
    if s.rp is not None and yl > 0.22:
        first_true: Dict[str, float] = {}
        peak = Counter()
        for t, c in zip(s.rp.comp_times, s.rp.comp[2]):
            for k, v in c.items():
                if v > 0:
                    first_true.setdefault(k, t)
                    peak[k] = max(peak[k], v)
        first_bot: Dict[str, float] = {}
        for sn in g.snaps:
            for k in ((sn.get("enemy") or {}).get("units") or {}):
                first_bot.setdefault(canon(k), sn["t"])
        trow = []
        for k, t in sorted(first_true.items(), key=lambda kv: kv[1])[:9]:
            fb = first_bot.get(k)
            late = fb is None or fb - t >= 90
            trow.append([pretty(k), mmss(t),
                         (mmss(fb) if fb is not None else "never listed",
                          RED if late else INK), str(peak[k])])
        yl = pg.heading(0.04, yl - 0.012, "Enemy unit types: first alive "
                        "vs first on the bot's list", 9.5)
        yl, _ = pg.table(0.04, yl, [0.12, 0.09, 0.12, 0.065],
                         ["enemy unit", "first alive (replay)",
                          "first on the bot's list", "most alive"],
                         trow, size=7.3, y_min=0.08)
        pg.caption(0.04, yl, 0.40,
                   "Red: listed 90+ s after it existed, or never. The log "
                   "keeps only the six largest counts per snapshot, so "
                   "'never listed' can also mean 'seen, but few'.")
    # right: the enemy's real opening + classifier
    yr = pg.heading(0.47, ybot, f"What the enemy ({s.race}) really built "
                    "(replay)", 9.5)
    if s.rp is not None:
        es = [u for u in s.rp.structures(2) if u.t0 > 1]
        skip = {"SupplyDepot", "Pylon", "Extractor", "Refinery",
                "Assimilator", "CreepTumor", "CreepTumorQueen", "TechLab"}
        seq = [f"{mmss(u.t0)} {pretty(u.name0)}" for u in es
               if canon(u.name0) not in skip][:22]
        yr = pg.flow(0.47, yr, 0.49, "Buildings in order (supply and gas "
                     "left out): " + ",  ".join(seq) + ".", size=7.8) - 0.006
        ths = s.rp.townhalls(2)
        eb = s.lm.enemy_bases
        yr = pg.flow(0.47, yr, 0.49,
                     (f"The enemy took {len(eb)} bases; "
                      + ("its 2nd base was started at " if len(eb) == 2
                         else f"bases 2 to {len(eb)} were started at ")
                      + ", ".join(mmss(t0) for t0, _, _ in eb[1:])
                      + (f" ({len(ths)} town halls were built in all, "
                         f"{len(ths) - len(eb)} of them rebuilt on a site "
                         f"already used)." if len(ths) > len(eb) else "."))
                     if len(eb) > 1 else
                     "The enemy stayed on one base.", size=7.8) - 0.006
        known = [f"{e.get('what')} seen at {mmss(e['t'])}"
                 for e in g.by.get("enemy_expand", [])]
        yr = pg.flow(0.47, yr, 0.49, "The bot's log of enemy bases: "
                     + (", ".join(known) if known else "none seen") + ".",
                     size=7.8) - 0.006
        eu = tx.their_upgrades(s)
        if eu:
            yr = pg.flow(0.47, yr, 0.49, "Enemy upgrades finished: "
                         + ", ".join(f"{n} {mmss(t)}" for t, n in eu[:10])
                         + ".", size=7.8) - 0.006
        first = next((f for f in s.fights if s.lm.side(f.xy, f.t0) == "home"
                      and f.n_lost(1, None) > 0), None)
        ea_t = [(t, sum(s.rp.army_at(2, t).values()))
                for t in range(60, int(s.T), 10)]
        for thr in (8,):
            tt = next((t for t, n in ea_t if n >= thr), None)
            if tt is not None:
                yr = pg.flow(0.47, yr, 0.49, f"The enemy army first reached "
                             f"{thr} units at {mmss(tt)}"
                             + (f"; its first attack on our bases began at "
                                f"{mmss(first.t0)}." if first else
                                "; it never attacked our bases."),
                             size=7.8) - 0.006
    l3 = g.by.get("l3", [])
    if l3:
        yr = pg.heading(0.47, yr - 0.006, "Opponent classifier (recorded "
                        "only, no decision uses it)", 9)
        ctx = tx.run_context(s.run)
        txt = "; ".join(
            f"{mmss(e['t'])} " + ", ".join(
                f"{k} {v:.0%}" for k, v in sorted(
                    e.get("belief", {}).items(), key=lambda kv: -kv[1])[:2])
            for e in l3)
        yr = pg.flow(0.47, yr, 0.49, txt + ".", size=7.6) - 0.004
        if ctx["l3_n"] and yr > 0.075:
            pg.caption(0.47, yr, 0.49,
                       f"Across this run it said early_rush >= 90% at 2:00 "
                       f"in {ctx['l3_rush']} of {ctx['l3_n']} games (we won "
                       f"{ctx['l3_rush_wins']} of those and "
                       f"{ctx['l3_other_wins']} of the other "
                       f"{ctx['l3_n'] - ctx['l3_rush']}).")
    pg.done()


# ── structures ────────────────────────────────────────────────────────

def _where_text(s, b) -> str:
    if b["xy"] is None:
        return "?"
    base = (f"{b['base_d']:.0f} from our {s.lm.base_name(b['base_i'])}"
            if b["base_d"] is not None else "")
    if b["name"] in sd.TOWNHALLS:
        base = (f"new base, {b['base_d']:.0f} from our "
                f"{s.lm.base_name(b['base_i'])}" if b["base_d"] is not None
                else "new base")
    return f"({b['xy'][0]:.0f}, {b['xy'][1]:.0f}) {base}"


def page_structures(doc: Doc):
    s = doc.s
    st = s.structs
    detail = st[:60]
    rows, colors = [], []
    seen = Counter()
    for b in st:
        k = seen[b["name"]]
        seen[b["name"]] += 1
        if b["no"] > len(detail):
            continue
        fin = mmss(b["t_done"]) if b["t_done"] else "never"
        if b["t_died"] is not None:
            fin += f"; lost {mmss(b['t_died'])}"
        if b["morph"]:
            fin += f"; Orbital {mmss(b['morph'][0])}"
        far = (b["base_d"] is not None and b["base_d"] > 18
               and b["name"] not in sd.TOWNHALLS)
        nm = pretty(b["name"]) + (f" {k + 1}" if k > 0 and b["name"]
                                  != "SupplyDepot" else "")
        if b["name"] in sd.TOWNHALLS:
            bn, again = tx.cc_label(s, b)
            nm = f"Command Center, base {bn}" + (" (rebuilt)" if again
                                                 else "")
        sn = tx.snap_at(s, b["t"])
        bank = f"{sn['min']} / {sn['gas']}" if sn else "-"
        by, asked, delay, purpose = tx.structure_code(s, b, k)
        slow = delay != "-" and float(delay.split()[0]) >= 60
        rows.append([str(b["no"]), nm, by, asked,
                     mmss(b["t_start"]) if b["t_start"] is not None else "?",
                     (delay, RED if slow else INK), fin,
                     (_where_text(s, b), RED if far else INK), bank,
                     purpose])
        colors.append("#fff5f5" if b["t_died"] is not None else None)
    intro = ("Start, finish and loss times are from the replay; positions "
             "are map coordinates (the map on the next page uses the same "
             "numbers). 'By' = who asked for it: P the planner (first "
             "asked at 'asked'; 'delay' = seconds until it started, red "
             "if 60 or more), S the expansion schedule, R a fixed rule "
             "outside the planner, W the natural-wall rule. What held "
             "back the longest waits is on the production page. Pink "
             "rows were later "
             "destroyed; a red position is more than 18 tiles from any of "
             "our Command Centers (built or about to be built).")
    outro = None
    if len(st) > len(detail):
        rest = st[len(detail):]
        c = Counter(pretty(b["name"]) for b in rest)
        outro = (f"{len(rest)} more buildings were started after "
                 f"{mmss(rest[0]['t'])} and are not listed one by one: "
                 f"{comp_text(c, 12)}. Lost among them: "
                 f"{sum(1 for b in rest if b['t_died'] is not None)}.")
    paged_table(doc, "Structures: what was built, when, where and why",
                "", "Structures: build order table (when, where, why)",
                [0.026, 0.125, 0.022, 0.042, 0.045, 0.042, 0.115, 0.17,
                 0.065, 0.265],
                ["#", "building", "by", "asked", "started", "delay",
                 "finished / fate",
                 "where (x, y), distance to our nearest base",
                 "bank at start (min / gas)", "what it is for"],
                rows, size=7.3, colors=colors, intro=intro, outro=outro)


def page_structure_map(doc: Doc):
    s = doc.s
    st = [b for b in s.structs if b["xy"] is not None]
    pg = doc.page("Structures: where they were placed",
                  "Numbers are the '#' of the structure table. Background: "
                  "lighter green = higher ground, grey = unwalkable (cliffs, "
                  "edges). Blue squares our Command Centers, red squares "
                  "enemy town halls (replay), triangles the top of each "
                  "main ramp.",
                  section="Structures: placement maps and oddities")
    # left: zoom on main + natural
    rect = [0.04, 0.30, 0.50, 0.56]
    early = st[:40]
    pts = [b["xy"] for b in early]
    if s.lm.home:
        pts.append(s.lm.home)
    if s.lm.our_natural:
        pts.append(s.lm.our_natural)
    if s.lm.our_ramp:
        pts.append(s.lm.our_ramp)
    zoom = [p for p in pts if s.lm.home is None or dist(p, s.lm.home) <= 45]
    b = fit_bounds((min(p[0] for p in zoom), max(p[0] for p in zoom),
                    min(p[1] for p in zoom), max(p[1] for p in zoom)),
                   rect, pad=5)
    ax = pg.axes(rect)
    draw_terrain(ax, s, b)
    draw_landmarks(ax, s, b, small=True)
    if s.lm.ours:
        for p in s.lm.ours.get("wall_depots", []):
            ax.plot([p[0]], [p[1]], marker="s", ms=5, mfc="none",
                    mec=AMBER, mew=1.2, zorder=9)
        if s.lm.ours.get("wall_rax"):
            p = s.lm.ours["wall_rax"]
            ax.plot([p[0]], [p[1]], marker="s", ms=8, mfc="none", mec=AMBER,
                    mew=1.2, zorder=9)
    kinds = {"SupplyDepot": "#6e7781", "Barracks": "#1f6feb",
             "Factory": "#8250df", "Starport": "#bf3989",
             "Refinery": "#1a7f37", "CommandCenter": "#0550ae",
             "EngineeringBay": "#bf8700", "Armory": "#bc4c00",
             "Bunker": "#d1242f", "MissileTurret": "#d1242f"}
    for bb in st:
        x, y = bb["xy"]
        if not (b[0] <= x <= b[1] and b[2] <= y <= b[3]):
            continue
        col = kinds.get(bb["name"], "#57606a")
        if bb["name"].endswith(("TechLab", "Reactor")):
            ax.plot([x], [y], marker="o", ms=3.5, color="#57606a", zorder=7)
            continue
        if bb["no"] <= 60:
            ax.text(x, y, str(bb["no"]), fontsize=6.0, ha="center",
                    va="center", color="white", weight="bold", zorder=11,
                    bbox=dict(boxstyle="round,pad=0.18", fc=col, ec="none",
                              alpha=0.95))
        else:
            ax.plot([x], [y], marker="s", ms=3.5, color=col, zorder=7)
    fc = s.first_enemy_contact()
    path_note = ""
    if fc is not None:
        cen = []
        for st_ in fc.states:
            if st_["them"]:
                cen.append((st_["t"],
                            sum(u[2] for u in st_["them"]) / len(st_["them"]),
                            sum(u[3] for u in st_["them"]) / len(st_["them"])))
        if len(cen) < 2 and s.rp is not None:
            byt = defaultdict(list)
            for t, uid, x, y in s.rp.positions:
                u = s.rp.units.get(uid)
                if u is not None and u.pid == 2 and u.kind == "army" \
                        and fc.t0 - 25 <= t <= fc.t1 + 5:
                    byt[t].append((x, y))
            cen = [(t, sum(p[0] for p in v) / len(v),
                    sum(p[1] for p in v) / len(v))
                   for t, v in sorted(byt.items())]
        if len(cen) >= 2:
            ax.plot([p[1] for p in cen], [p[2] for p in cen], color=RED,
                    lw=2.2, alpha=0.85, zorder=12)
            ax.annotate("", xy=(cen[-1][1], cen[-1][2]),
                        xytext=(cen[-2][1], cen[-2][2]),
                        arrowprops=dict(arrowstyle="-|>", color=RED, lw=2.2),
                        zorder=12)
            path_note = (f" Red line with arrow: where the enemy units of "
                         f"the first attack on our base (fight {fc.no}, "
                         f"{mmss(fc.t0)}) were seen, in time order.")
    ax.set_title("Our main and natural: buildings by table number",
                 fontsize=8.5, loc="left")
    yk = 0.275
    xk = 0.04
    for name, col in list(kinds.items())[:9]:
        if xk + 0.011 + _tw(pg.r, pretty(name), 6.6, False) / (W_IN * DPI) \
                > 0.54:
            break                     # keep the legend inside its column
        pg.box(xk, yk - 0.011, 0.008, 0.010, col, z=2)
        pg.fig.text(xk + 0.011, yk, pretty(name), fontsize=6.6, va="top")
        xk += 0.011 + _tw(pg.r, pretty(name), 6.6, False) / (W_IN * DPI) \
            + 0.009
    pg.caption(0.04, 0.25, 0.50,
               "Small grey dots are add-ons (Tech Lab / Reactor); small "
               "squares are buildings after #60." + path_note
               + " Hollow amber squares mark "
               "the standard wall slots at the top of our ramp (two depots "
               "and a Barracks would close the ramp). Read: is production "
               "packed near the Command Center, is the ramp walled, did "
               "anything go down outside the base?")
    # right top: whole map
    rect2 = [0.60, 0.50, 0.36, 0.36]
    ax = pg.axes(rect2)
    bw = draw_terrain(ax, s, None)
    draw_landmarks(ax, s, bw, small=True, names=False)
    for bb in st:
        ax.plot([bb["xy"][0]], [bb["xy"][1]], marker="s", ms=2.2,
                color=BLUE, zorder=6, alpha=0.8)
    if s.rp is not None:
        for u in s.rp.structures(2):
            ax.plot([u.x], [u.y], marker="s", ms=2.2, color=RED, zorder=6,
                    alpha=0.7)
    for i, (t0, p) in enumerate(s.lm.our_bases):
        ax.text(p[0], p[1] + 4, f"{i + 1}", fontsize=6.5, color=BLUE,
                ha="center", weight="bold", zorder=12)
    for i, (t0, p, d) in enumerate(s.lm.enemy_bases):
        ax.text(p[0], p[1] + 4, f"{i + 1}", fontsize=6.5, color=RED,
                ha="center", weight="bold", zorder=12)
    ax.set_title("Whole map: every building of ours (blue) and of the "
                 "enemy (red)", fontsize=8.5, loc="left")
    ob = ", ".join(f"{i + 1} {mmss(t0)}" for i, (t0, p)
                   in enumerate(s.lm.our_bases))
    eb = ", ".join(f"{i + 1} {mmss(t0)}" for i, (t0, p, d)
                   in enumerate(s.lm.enemy_bases))
    yc = pg.caption(0.60, 0.465, 0.36,
                    f"Numbers: order in which bases were started. Ours: "
                    f"{ob}. Enemy: {eb or 'unknown'}.")
    # right bottom: oddities
    yo = pg.heading(0.60, yc - 0.014, "What stands out in the build", 9.5)
    odd = tx.structure_oddities(s)
    if not odd:
        odd = ["Nothing unusual found by the checks (far placements, tech "
               "before army, long waits, open ramp, losses)."]
    pg.bullets(0.60, yo, 0.36, odd, size=7.7, y_min=0.05)
    pg.done()


# ── production ────────────────────────────────────────────────────────

def page_production(doc: Doc):
    s, g = doc.s, doc.s.g
    pg = doc.page("Production: what the planner asked for and what was "
                  "built",
                  "Left: for each building type, when the planner was "
                  "asking for one (grey), when one was started (blue tick) "
                  "and finished (black tick). Right: the army mix the plan "
                  "wanted against the army that existed, and what held "
                  "back the buildings that waited longest.",
                  section="Production: requests vs built, army mix vs plan")
    types = [("BARRACKS", "Barracks"), ("BARRACKSTECHLAB", "Barracks Tech Lab"),
             ("BARRACKSREACTOR", "Barracks Reactor"), ("FACTORY", "Factory"),
             ("FACTORYTECHLAB", "Factory Tech Lab"), ("STARPORT", "Starport"),
             ("STARPORTTECHLAB", "Starport Tech Lab"),
             ("COMMANDCENTER", "Command Center"), ("REFINERY", "Refinery"),
             ("SUPPLYDEPOT", "Supply Depot"),
             ("ENGINEERINGBAY", "Engineering Bay"), ("ARMORY", "Armory"),
             ("BUNKER", "Bunker")]
    types = [(k, n) for k, n in types
             if sd.lp_request_spans(g, k)
             or any(b["what"] == k for b in s.structs)]
    ax = pg.axes([0.135, 0.47, 0.40, 0.38])
    for i, (k, n) in enumerate(types):
        yb = len(types) - 1 - i
        for a, b in sd.lp_request_spans(g, k):
            ax.barh(yb, b - a, left=a, height=0.55, color="#d0d7de", lw=0)
        for b in s.structs:
            if b["what"] == k:
                if b["t_start"] is not None:
                    ax.plot([b["t_start"]] * 2, [yb - 0.36, yb + 0.36],
                            color=BLUE, lw=1.3)
                if b["t_done"]:
                    ax.plot([b["t_done"]] * 2, [yb - 0.22, yb + 0.22],
                            color="black", lw=1.0)
                if b["t_died"]:
                    ax.plot([b["t_died"]], [yb], marker="x", color=RED, ms=4)
    ax.set_yticks(range(len(types)))
    ax.set_yticklabels([n for _, n in reversed(types)], fontsize=7.3)
    ax.set_ylim(-0.6, len(types) - 0.4)
    time_axis(ax, s.T, label=True)
    yc = pg.caption(0.04, 0.405, 0.50,
                    "Grey = the planner had this building in its 'start "
                    "now' list. Blue tick = one was started (replay), black "
                    "tick = finished, red x = destroyed. Read: a long grey "
                    "bar with no blue tick means the planner wanted it but "
                    "money, the production cap (4 production buildings on "
                    "one base, +3 per extra base), a busy parent building "
                    "or a missing free spot held it back. Engineering Bay, "
                    "Armory and Bunker come from fixed rules, so they have "
                    "ticks without grey.")
    # upgrades
    yu = pg.heading(0.04, yc - 0.014, "Upgrades finished (replay)", 9.5)
    ou, eu = tx.our_upgrades(s), tx.their_upgrades(s)
    yu = pg.flow(0.04, yu, 0.50, "Ours: " + (", ".join(
        f"{n} {mmss(t)}" for t, n in ou[:14]) or "none") + ".",
                 size=7.9) - 0.005
    yu = pg.flow(0.04, yu, 0.50, "Enemy: " + (", ".join(
        f"{n} {mmss(t)}" for t, n in eu[:14]) or "none") + ".",
                 size=7.9) - 0.005
    blocked = [x["t"] for x in g.snaps if x["supply"][1] < 200
               and x["supply"][0] >= x["supply"][1] and x["t"] > 30]
    if blocked:
        pg.flow(0.04, yu, 0.50,
                f"Supply was at its cap in {len(blocked)} of the "
                f"{len(g.snaps)} ten-second snapshots (first "
                f"{mmss(blocked[0])}, last {mmss(blocked[-1])}): nothing "
                f"can be trained while that lasts.", size=7.9)

    # right: target vs actual
    yr = pg.heading(0.58, pg.top, "Army mix: plan target against what "
                    "existed (replay)", 9.5)
    rows = []
    times = [t for t in (180, 300, 420, 540, 660, 780, 900, 1080)
             if t < s.T - 5]
    lp = g.by.get("lp_solve", [])
    for t in times:
        tgt = None
        for r in lp:
            if r["t"] <= t:
                tgt = r["target"]
        have = s.rp.army_at(1, t) if s.rp is not None else Counter()
        tg = {k: v for k, v in (tgt or {}).items() if v > 0}
        miss = []
        for k, v in tg.items():
            h = have.get(canon(k), 0)
            if h == 0 and v >= 2:
                miss.append(pretty(k))
        rows.append([mmss(t), tx.phase_at(s, t).replace("_", " "),
                     comp_text(tg, 7),
                     comp_text(have, 7),
                     (", ".join(miss) or "-", RED if miss else INK)])
    yr, _ = pg.table(0.58, yr, [0.035, 0.068, 0.125, 0.075, 0.087],
                     ["time", "phase", "planner target", "army alive",
                      "wanted, had 0"], rows, size=7.0, y_min=0.46)
    yr = pg.caption(0.58, yr, 0.39,
                    "The target grows with the army (it is a ratio). "
                    "'Wanted, had 0' lists unit types the plan asked 2+ of "
                    "and of which none existed: the tech for them was "
                    "missing or the money went elsewhere.") - 0.012
    # the longest waits and what held them
    wb = tx.wait_blockers(s, 4)
    if wb and yr > 0.2:
        yr = pg.heading(0.58, yr, "Longest waits between the planner asking "
                        "and the start", 9.5)
        rows = []
        for w_ in wb:
            b_ = w_["b"]
            rows.append([f"#{b_['no']} {pretty(b_['name'])}: asked "
                         f"{mmss(w_['since'])}, started {mmss(b_['t'])} "
                         f"({w_['lag']:.0f} s)", w_["why"],
                         f"built: {w_['bought']}; trained: {w_['units']}"])
        yr, _ = pg.table(0.58, yr, [0.095, 0.15, 0.145],
                         ["building", "what held it", "what the money "
                          "went into meanwhile"], rows, size=6.7,
                         y_min=0.06)
        if yr > 0.08:
            pg.caption(0.58, yr, 0.39,
                       "'Bank' is minerals in the ten-second snapshots "
                       "during the wait. The production cap is 4 "
                       "production buildings on one base plus 3 per "
                       "further base.", size=7.2)
    pg.done()


def _stack(ax, times, comps, title, top=7):
    peak = Counter()
    for c in comps:
        for k, v in c.items():
            peak[k] = max(peak[k], v)
    names = [k for k, v in peak.most_common(top) if v > 0]
    ax.set_title(title, fontsize=8.5, loc="left")
    if not names:
        ax.text(0.5, 0.5, "no army units", ha="center", va="center",
                transform=ax.transAxes, color=GREY)
        return
    ys = [[max(c.get(n, 0), 0) for c in comps] for n in names]
    other = [max(sum(max(v, 0) for k, v in c.items() if k not in names), 0)
             for c in comps]
    labels = [pretty(n) for n in names]
    if any(other):
        labels, ys = labels + ["other"], ys + [other]
    ax.stackplot(times, ys, labels=labels, alpha=0.85,
                 colors=UNIT_COLORS[:len(labels)], lw=0)
    ax.legend(loc="upper left", fontsize=6.5, frameon=False, ncol=2)
    ax.set_ylabel("units alive", fontsize=7.5)


# ── economy and armies ────────────────────────────────────────────────

EXPERT_WORKERS = [(240, 29), (360, 44), (480, 57), (600, 64)]


def page_economy(doc: Doc):
    s, g = doc.s, doc.s.g
    pg = doc.page("Economy and armies",
                  "Left column: income side. Right column: what each side's "
                  "army was made of (unit counts, workers excluded).",
                  section="Economy and army composition")
    rects = ([0.07, 0.56, 0.40, 0.27], [0.56, 0.56, 0.40, 0.27],
             [0.07, 0.17, 0.40, 0.27], [0.56, 0.17, 0.40, 0.27])
    axes = [pg.axes(r) for r in rects]
    ts = [x["t"] for x in g.snaps]
    ax = axes[0]
    ax.plot(ts, [x["workers"] for x in g.snaps], color=BLUE, lw=2,
            label="our workers")
    if s.rp is not None:
        ax.plot(s.rp.them.t, s.rp.them.workers_active, color=RED, lw=1.6,
                label="enemy workers (replay)")
    ax.plot([t for t, _ in EXPERT_WORKERS if t <= s.T + 120],
            [w for t, w in EXPERT_WORKERS if t <= s.T + 120],
            color="black", ls=":", marker="o", ms=4, lw=1.2,
            label="expert Terran median")
    for b in s.structs:
        if b["name"] in sd.TOWNHALLS and b["t_done"]:
            ax.axvline(b["t_done"], color=BLUE, lw=0.8, alpha=0.5)
    ax.set_title("Workers", fontsize=9, loc="left")
    ax.legend(fontsize=7, frameon=False, loc="upper left")
    time_axis(ax, s.T)
    ax.set_ylim(bottom=0)
    pg.caption(0.07, 0.525, 0.40,
               "Thin blue vertical lines: one of our new bases finished. "
               "Read: a falling blue line is workers being killed; staying "
               "under the dotted expert line means less income than a "
               "standard Terran game.")
    ax = axes[2]
    ax.plot(ts, [x["min"] for x in g.snaps], color="#0969da", lw=1.6,
            label="minerals banked")
    ax.plot(ts, [x["gas"] for x in g.snaps], color="#2da44e", lw=1.6,
            label="gas banked")
    for i, x in enumerate(g.snaps):
        if x["supply"][1] < 200 and x["supply"][0] >= x["supply"][1] \
                and x["t"] > 30:
            ax.axvspan(x["t"], x["t"] + 10, color=AMBER, alpha=0.25, lw=0)
    ax.set_title("Unspent money (lower is better)", fontsize=9, loc="left")
    ax.legend(fontsize=7, frameon=False, loc="upper left")
    time_axis(ax, s.T, label=True)
    ax.set_ylim(bottom=0)
    pg.caption(0.07, 0.115, 0.40,
               "Amber bars: supply was at its cap at that snapshot (nothing "
               "can be trained). Read: a bank climbing past ~500 minerals "
               "means production buildings were missing, idle or supply "
               "blocked.")
    if s.rp is not None:
        _stack(axes[1], s.rp.comp_times, s.rp.comp[1], "Our army by unit "
               "type (replay)")
        _stack(axes[3], s.rp.comp_times, s.rp.comp[2],
               f"Enemy ({s.race}) army by unit type (replay)")
    else:
        for a in (axes[1], axes[3]):
            a.text(0.5, 0.5, "replay not available", ha="center",
                   va="center", transform=a.transAxes, color=GREY)
    for a in (axes[1], axes[3]):
        time_axis(a, s.T, label=a is axes[3])
        a.set_ylim(bottom=0)
    pg.caption(0.56, 0.525, 0.40,
               "Read: a cliff in the stack is an army dying in one fight; "
               "compare the unit types with the plan on the production "
               "page.")
    pg.caption(0.56, 0.115, 0.40,
               "The enemy's real army (the bot never sees this picture). "
               "Read: when air units or tanks appear here, check on the "
               "'what the bot knew' page whether the bot had seen them.")
    pg.done()


# ── fights overview ───────────────────────────────────────────────────

def _res_color(f):
    return RED if f.result == "lost" else GREEN if f.result == "won" else GREY


def page_fights(doc: Doc):
    s = doc.s
    pg = doc.page("The fights: where and how big",
                  "Every fight of the game from the replay's deaths. A "
                  "'battle' is 3+ army units dying close together; a 'raid' "
                  "is workers or buildings being killed outside a battle; a "
                  "'skirmish' is one or two army units dying. "
                  "Circle size = value destroyed on both sides; red = we "
                  "lost more value, green = the enemy lost more, grey = "
                  "even.", section="Fights: map and table of every fight")
    rect = [0.04, 0.20, 0.42, 0.66]
    ax = pg.axes(rect)
    b = draw_terrain(ax, s, None)
    draw_landmarks(ax, s, b, small=True, names=False, ramp_names=False)
    for i, (t0, p_) in enumerate(s.lm.our_bases):
        left_ = p_[0] - b[0] > 30 or i > 0
        ax.text(p_[0] + (-4.5 if left_ else 4.5), p_[1],
                "our main" if i == 0 else str(i + 1), fontsize=6,
                color=BLUE, ha="right" if left_ else "left", va="center",
                weight="bold", zorder=12)
    for i, (t0, p_, d_) in enumerate(s.lm.enemy_bases):
        left_ = p_[0] - b[0] > 30 or i > 0
        ax.text(p_[0] + (-4.5 if left_ else 4.5), p_[1],
                "enemy main" if i == 0 else str(i + 1), fontsize=6,
                color=RED, ha="right" if left_ else "left", va="center",
                weight="bold", zorder=12)
    big = [f for f in s.fights if f.size >= 300 or f.n_lost(1, None)
           + f.n_lost(2, None) >= 4]
    for f in s.fights:
        col = _res_color(f)
        r = 4 + 20 * math.sqrt(min(f.size, 12000) / 12000.0)
        ax.plot([f.xy[0]], [f.xy[1]], marker="o", ms=r, mfc=col, mec="white",
                mew=0.6, alpha=0.55, zorder=8)
    for f in big:
        r_ = 2.5 + 5.5 * math.sqrt(min(f.size, 12000) / 12000.0)
        ax.text(f.xy[0] + r_, f.xy[1] + r_, str(f.no), fontsize=6.5,
                ha="left", va="bottom", weight="bold", zorder=13,
                color="black",
                bbox=dict(boxstyle="round,pad=0.08", fc="white", ec="none",
                          alpha=0.8))
    for e in s.g.by.get("cliff_guard", []):
        ax.plot([e["xy"][0]], [e["xy"][1]], marker="x", ms=8, mew=2,
                color=AMBER, zorder=14)
    es = tx.end_state(s)
    left_txt = ""
    if es["kind"] == "cap" and es.get("enemy_structs"):
        left = es["enemy_structs"]
        for u in left:
            ax.plot([u.x + 0.5], [u.y + 0.5], marker="*", ms=9,
                    color="black", zorder=15)
        cx = sum(u.x for u in left) / len(left)
        cy = sum(u.y for u in left) / len(left)
        mx, my = (b[0] + b[1]) / 2, (b[2] + b[3]) / 2
        ox = 34 if cx < mx else -34
        oy = -30 if cy > my else 30
        ax.annotate(f"{len(left)} enemy buildings\nstill standing at 20:00",
                    xy=(cx, cy), xytext=(cx + ox, cy + oy), fontsize=6.5,
                    ha="center", va="center", weight="bold", zorder=16,
                    arrowprops=dict(arrowstyle="->", color="black", lw=0.9),
                    bbox=dict(boxstyle="round,pad=0.15", fc="#fff8c5",
                              ec="black", lw=0.5))
        left_txt = ("Black stars: enemy buildings still standing when the "
                    "clock ran out. ")
    # each attack: our fighting units' positions joined in time order
    for k, (a, b_, how) in enumerate(tx.attacking_spans(s)):
        pts = sorted((x["t"], x["us_xy"])
                     for x in s.g.by.get("battle_tick", [])
                     if a <= x["t"] <= b_ + 15 and x.get("us_xy"))
        if len(pts) >= 2 and s.lm.home:
            xs = [s.lm.home[0]] + [p[1][0] for p in pts]
            ys = [s.lm.home[1]] + [p[1][1] for p in pts]
            ax.plot(xs, ys, color=GREEN, lw=1.3, ls="--", alpha=0.9,
                    zorder=7)
            ax.annotate("", xy=(xs[-1], ys[-1]), xytext=(xs[-2], ys[-2]),
                        arrowprops=dict(arrowstyle="->", color=GREEN,
                                        lw=1.3), zorder=7)
            pass
    pg.caption(0.04, 0.172, 0.42, size=6.9, text=
               left_txt +
               "Black numbers in white boxes: fights (they match the "
               "table and the fight pages). Coloured numbers left of a "
               "square: the order in which that side took its bases. "
               "Triangles: "
               "top of each main ramp; purple diamond: staging point below "
               "the enemy ramp. Amber x: where the cliff guard fired. "
               "Green dashed line: for each attack, the positions of our "
               "fighting units joined in time order from our main "
               "(straight lines between the moments the army was "
               "fighting; the log has no positions in between). "
               "Read: fights at our squares "
               "are defences, at the enemy's squares attacks; a big red "
               "circle in the middle of the map is an army lost on the "
               "way.")
    rows, colors = [], []
    paged = {f.no for f in pick_fights(s)}
    for f in big[:30]:
        rows.append([
            str(f.no), f"{mmss(f.t0)}-{mmss(f.t1)}",
            f.kind + ", " + s.lm.where(f.xy, f.t0),
            f"{comp_text(f.lost(1, None), 2)} ({f.value_lost(1):,})",
            f"{comp_text(f.lost(2, None), 2)} ({f.value_lost(2):,})",
            "yes" if f.no in paged else "-",
            (f.result, _res_color(f))])
        colors.append("#fff5f5" if f.result == "lost" and f.size >= 600
                      else None)
    y, n = pg.table(0.49, pg.top, [0.025, 0.07, 0.125, 0.105, 0.105, 0.04,
                                   0.035],
                    ["#", "time", "kind, where", "we lost (value)",
                     "enemy lost (value)", "own page", "result"],
                    rows, size=6.9, colors=colors, y_min=0.09)
    more = len(big) - n
    small = len(s.fights) - len(big)
    y = pg.caption(0.49, y, 0.47,
               ("" if more <= 0 else f"{more} more fights not shown. ")
               + (f"{small} very small fights (under 300 value and fewer "
                  f"than 4 deaths, mostly single scouts) are left out of "
                  f"the table. " if small else "")
               + "'Own page' = the fight has a detail page after this one "
               "(battles in which our army was really tested; mop-ups and "
               "raids on workers or buildings are only listed here). "
               "Value = approximate minerals + gas.")
    if y > 0.34 and big:
        h = min(0.24, y - 0.15)
        ax = pg.axes([0.535, y - 0.045 - h, 0.425, h])
        fl = big[:30]
        xi = list(range(len(fl)))
        ax.bar([i - 0.2 for i in xi], [f.value_lost(1) for f in fl], 0.4,
               color=BLUE, label="value we lost")
        ax.bar([i + 0.2 for i in xi], [f.value_lost(2) for f in fl], 0.4,
               color=RED, label="value the enemy lost")
        ax.set_xticks(xi)
        ax.set_xticklabels([f"{f.no}\n{mmss(f.t0)}" for f in fl],
                           fontsize=6.3 if len(fl) <= 16 else 5.2)
        ax.tick_params(axis="y", labelsize=7)
        ax.grid(True, axis="y", alpha=0.25)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.legend(fontsize=7, frameon=False)
        ax.set_title("Value destroyed in each fight (fight number and "
                     "start time below each pair)", fontsize=8.5, loc="left")
    pg.done()


# ── one fight ─────────────────────────────────────────────────────────

def _state_bar(ax, y, c, height=0.7, fs=6.5):
    """One horizontal bar of the six unit states; a hatched grey bar
    when the record cannot say who was in range."""
    m = c.get("m")
    if not (m and c["micro_ok"] and m.get("st")):
        ax.barh(y, 100, height=height, color="#eaeef2", hatch="///",
                edgecolor="#afb8c1", lw=0)
        n = (m or {}).get("n_them", 0)
        ax.text(50, y, f"not measurable ({n} tracked enemy "
                f"{'unit' if n == 1 else 'units'})", ha="center",
                va="center", fontsize=fs, color="#57606a")
        return
    left = 0.0
    for k in sd.STATES:
        v = 100.0 * m["st"][k]
        ax.barh(y, v, left=left, height=height, color=STATE_COLORS[k],
                lw=0)
        if v >= 7:
            ax.text(left + v / 2, y, f"{v:.0f}%", ha="center", va="center",
                    fontsize=fs, color="white", weight="bold")
        left += v


def _time_lines(ax, pts, cmap, t_lo, t_hi, lw=0.8, z=5):
    """A path drawn pale (early) to dark (late)."""
    from matplotlib.collections import LineCollection
    if len(pts) < 2:
        return
    segs = [[(a[1], a[2]), (b[1], b[2])] for a, b in zip(pts, pts[1:])]
    span = max(t_hi - t_lo, 1.0)
    cols = [cmap(0.30 + 0.70 * ((a[0] + b[0]) / 2 - t_lo) / span)
            for a, b in zip(pts, pts[1:])]
    ax.add_collection(LineCollection(segs, colors=cols, linewidths=lw,
                                     zorder=z))


def _fight_map(pg, s, f, c, rect):
    """Where a fight happened: tracks coloured by time, tanks, Medivacs,
    enemy tank range, every death."""
    pts = [(u.dx, u.dy) for u in f.deaths]
    for st in f.states:
        pts.extend((u[2], u[3]) for u in st["us"])
        pts.extend((u[2], u[3]) for u in st["them"])
    for e in c["guard"]:
        pts.append(tuple(e["xy"]))
    xs, ys = sorted(p[0] for p in pts), sorted(p[1] for p in pts)
    lo, hi = int(len(xs) * 0.02), max(int(len(xs) * 0.98) - 1, 0)
    b = fit_bounds((xs[lo], xs[hi], ys[lo], ys[hi]), rect, pad=5, min_size=26)
    ax = pg.axes(rect)
    draw_terrain(ax, s, b)
    draw_landmarks(ax, s, b, t=None, small=True)
    tracks, etracks = defaultdict(list), defaultdict(list)
    kind_us, kind_them = {}, {}
    for st in f.states:
        for u in st["us"]:
            tracks[u[0]].append((st["t"], u[2], u[3], u[1].upper()))
            kind_us[u[0]] = u[1].upper()
        for u in st["them"]:
            etracks[u[0]].append((st["t"], u[2], u[3], u[1].upper()))
            kind_them[u[0]] = u[1].upper()
    t_lo, t_hi = f.t0, max(f.t1, f.t0 + 1)
    blues, reds = plt.get_cmap("Blues"), plt.get_cmap("Reds")
    crowd = len(tracks) > 40
    for trs, cmap, colr in ((tracks, blues, BLUE), (etracks, reds, RED)):
        if not trs:
            continue
        if len(trs) > 40:
            # too many to read: first and last positions plus the path of
            # the group's centre
            first = [tr[0] for tr in trs.values()]
            last = [tr[-1] for tr in trs.values()]
            ax.scatter([p[1] for p in first], [p[2] for p in first], s=5,
                       color=cmap(0.35), zorder=5, lw=0)
            ax.scatter([p[1] for p in last], [p[2] for p in last], s=5,
                       color=cmap(0.95), zorder=6, lw=0)
            cen = []
            for st in f.states:
                grp = st["us"] if trs is tracks else st["them"]
                if grp:
                    cen.append((st["t"], sum(u[2] for u in grp) / len(grp),
                                sum(u[3] for u in grp) / len(grp)))
            _time_lines(ax, cen, cmap, t_lo, t_hi, lw=3.0, z=8)
        else:
            for tr in trs.values():
                _time_lines(ax, tr, cmap, t_lo, t_hi)
                ax.plot([tr[0][1]], [tr[0][2]], marker="o", ms=2.4,
                        color=cmap(0.4), zorder=6)
                ax.plot([tr[-1][1]], [tr[-1][2]], marker="o", ms=2.4,
                        color=cmap(0.98), zorder=6)
    # our tanks and Medivacs at their last tracked position
    for tag, tr in tracks.items():
        k = tr[-1][3]
        if k.startswith("SIEGETANK"):
            ax.plot([tr[-1][1]], [tr[-1][2]], marker="s", ms=6.5,
                    mfc="#0a3069" if k == "SIEGETANKSIEGED" else "white",
                    mec="#0a3069", mew=1.2, zorder=11)
        elif k == "MEDIVAC":
            ax.plot([tr[-1][1]], [tr[-1][2]], marker="P", ms=6,
                    mfc="white", mec="#0a3069", mew=1.0, zorder=11)
    # enemy tanks: tracked, replay samples, and where they died
    etanks = [(tr[-1][1], tr[-1][2], tr[-1][3] == "SIEGETANKSIEGED")
              for tag, tr in etracks.items()
              if tr[-1][3].startswith("SIEGETANK")]
    if s.rp is not None:
        for t, uid, x, y in s.rp.positions:
            u = s.rp.units.get(uid)
            if u is None or u.pid != 2 or not (f.t0 - 6 <= t <= f.t1 + 6):
                continue
            if canon(u.name0) == "SiegeTank":
                etanks.append((x + 0.5, y + 0.5, True))
            elif u.kind == "army" and b[0] <= x <= b[1] \
                    and b[2] <= y <= b[3]:
                ax.plot([x + 0.5], [y + 0.5], marker=".", ms=4, color=RED,
                        alpha=0.35, zorder=4)
        for u in f.deaths:
            if u.pid == 2 and canon(u.name0) == "SiegeTank":
                etanks.append((u.dx + 0.5, u.dy + 0.5, True))
    shown = []
    for x, y, sieged in etanks:
        if any(dist((x, y), q) < 3 for q in shown) or len(shown) >= 10:
            continue
        shown.append((x, y))
        ax.plot([x], [y], marker="s", ms=6.5, mfc="#82071e", mec="black",
                mew=0.6, zorder=11)
        ax.add_patch(plt.Circle((x, y), 13, fill=False, ec="#82071e",
                                ls="--", lw=0.8, alpha=0.7, zorder=7))
    for u in f.deaths:
        ax.plot([u.dx + 0.5], [u.dy + 0.5], marker="x", ms=4.5, mew=1.1,
                color="#0a3069" if u.pid == 1 else "#82071e", zorder=9)
    for e in c["guard"]:
        ax.plot([e["xy"][0]], [e["xy"][1]], marker="X", ms=10, color=AMBER,
                mec="black", mew=0.6, zorder=12)
    for t_ in ax.texts:
        t_.set_clip_on(True)
    note = []
    if crowd:
        note.append("More than 40 of our units: dots are their first "
                    "(pale) and last (dark) positions, the thick line is "
                    "the path of the group's centre.")
    else:
        note.append("Blue lines: paths of our tracked units, pale = "
                    "early, dark = late.")
    note.append("Red: enemy units the bot tracked, same shading; faint "
                "red dots: other enemy army units (replay samples).")
    if any(k.startswith("SIEGETANK") for k in kind_us.values()):
        note.append("Blue square: one of our Siege Tanks at its last "
                    "position (filled = sieged, hollow = not sieged).")
    if any(k == "MEDIVAC" for k in kind_us.values()):
        note.append("White plus: a Medivac.")
    if shown:
        note.append("Dark red square with dashed circle: an enemy Siege "
                    "Tank and its 13-tile siege range.")
    note.append("Dark blue x = one of ours died, dark red x = an enemy "
                "died." + (" Amber X = cliff guard fired." if c["guard"]
                           else "")
                + " Lighter ground is higher; grey is cliff.")
    return " ".join(note)


def page_fight(doc: Doc, f, first: bool):
    s = doc.s
    c = tx.fight_context(s, f)
    m = c.get("m")
    col = _res_color(f)
    short = c["where"].split(" (")[0]
    pg = doc.page(
        f"Fight {f.no}  -  {mmss(f.t0)} to {mmss(f.t1)}  -  "
        f"{f.kind} {short}  -  {f.result.upper()}",
        f"Where: {c['where']}. We lost {comp_text(f.lost(1, None), 5)} (value "
        f"{f.value_lost(1):,}); the enemy lost "
        f"{comp_text(f.lost(2, None), 5)} (value {f.value_lost(2):,}). "
        "Left: where it happened. Right: how it ran, second by second. "
        "Below: the reading.",
        col, section=("Fight pages: how each contested battle unfolded"
                      if first else None))
    top = pg.top
    rect = [0.04, top - 0.345, 0.40, 0.34]
    note = _fight_map(pg, s, f, c, rect)
    ymap = pg.caption(0.04, top - 0.368, 0.41, "Map. " + note, size=7.0)
    # ---- charts --------------------------------------------------------
    x0, w = 0.505, 0.445
    t_lo, t_hi = f.t0 - 2, max(f.t1 + 2, f.t0 + 10)
    charges = [e for e in c["guard"] if e.get("mode") == "charge"]

    def fmt(ax, last=False):
        ax.set_xlim(t_lo, t_hi)
        ax.xaxis.set_major_formatter(FuncFormatter(lambda t, _p=None: mmss(t)))
        ax.tick_params(labelsize=6.8)
        ax.grid(True, alpha=0.25)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        if not last:
            ax.set_xticklabels([])
        for e in charges:
            ax.axvspan(e["t"], e["t"] + 10, color=AMBER, alpha=0.22, lw=0,
                       zorder=0)
        for e in c["guard"]:
            ax.axvline(e["t"], color=AMBER, lw=1.6)
        for e in c["recall"]:
            ax.axvline(e["t"], color=RED, lw=1.0, ls="--")

    hA, gap = 0.064, 0.040
    ya = top - 0.02 - hA
    ax = pg.axes([x0, ya, w, hA])
    for pid, colr in ((1, BLUE), (2, RED)):
        ts_ = [t_lo] + [u.died for u in f.deaths
                        if u.pid == pid and u.kind != "structure"]
        ax.step(ts_ + [t_hi], list(range(len(ts_))) + [len(ts_) - 1],
                where="post", color=colr, lw=1.8)
    ax.set_ylim(bottom=0)
    if f.states:
        axh = ax.twinx()
        axh.plot([st["t"] for st in f.states],
                 [sum(u[4] + u[5] for u in st["us"]) for st in f.states],
                 color=BLUE, lw=1.1, ls="--")
        axh.plot([st["t"] for st in f.states],
                 [sum(u[4] + u[5] for u in st["them"]) for st in f.states],
                 color=RED, lw=1.1, ls="--")
        axh.set_ylim(bottom=0)
        axh.set_ylabel("HP", fontsize=6.5)
        axh.tick_params(labelsize=6.5)
        axh.spines["top"].set_visible(False)
    ax.set_title("A. Units lost so far (replay, solid; ours blue, enemy "
                 "red) and total HP of tracked units (dashed, right)",
                 fontsize=7.6, loc="left", pad=3)
    fmt(ax)

    yb = ya - gap - hA
    ax = pg.axes([x0, yb, w, hA])
    if f.states:
        ax.plot([st["t"] for st in f.states],
                [len(st["us"]) for st in f.states], color=BLUE, lw=1.6)
    if f.ticks:
        ax.plot([x["t"] for x in f.ticks], [x.get("vis", 0) for x in f.ticks],
                color=RED, lw=1.6)
        ax.plot([x["t"] for x in f.ticks],
                [x.get("vis_high", 0) for x in f.ticks], color=RED, lw=1.1,
                ls=":")
    if not (f.states or f.ticks):
        ax.text(0.5, 0.5, "no battle rows in the bot's log for this fight",
                ha="center", va="center", transform=ax.transAxes,
                fontsize=8, color=GREY)
    has_tanks = c["tank_samples"] > 0
    if has_tanks:
        ax.plot([st["t"] for st in f.states],
                [sum(1 for u in st["us"]
                     if u[1].upper() == "SIEGETANKSIEGED")
                 for st in f.states], color=PURPLE, lw=1.4)
        ax.plot([st["t"] for st in f.states],
                [sum(1 for u in st["us"]
                     if u[1].upper().startswith("SIEGETANK"))
                 for st in f.states], color=PURPLE, lw=0.9, ls=":")
    ax.set_ylim(bottom=0)
    ax.set_title("B. Tracked units (blue), enemies visible (red; dotted "
                 "= on high ground), our tanks sieged / all (purple)"
                 if has_tanks else
                 "B. Bot's view: our tracked units (blue), enemies "
                 "visible (red), on high ground (red dotted)",
                 fontsize=7.3, loc="left", pad=3)
    fmt(ax)

    yc = yb - gap - hA
    ax = pg.axes([x0, yc, w, hA])
    if f.states:
        ds = f.damage_series(s.rp) if s.rp is not None else [
            (x["t"], x["dmg_to_them"], x["dmg_to_us"]) for x in f.ticks]
        tt = [d[0] for d in ds]
        ax.bar(tt, [d[1] for d in ds], width=1.1, color=RED, alpha=0.75)
        ax.bar(tt, [-d[2] for d in ds], width=1.1, color=BLUE, alpha=0.75)
        ax.axhline(0, color=INK, lw=0.5)
        if m and c["micro_ok"]:
            ax2 = ax.twinx()
            rows = []
            for r in m["rows"]:
                tot = sum(r["cls"].get(k, 0) for k in sd.STATES)
                if tot >= 3:
                    rows.append((r, tot))
            ax2.plot([r["t"] for r, _ in rows],
                     [100.0 * (r["cls"].get("fire_in", 0)
                               + r["cls"].get("hold", 0)) / tot
                      for r, tot in rows], color="#57606a", lw=1.3)
            fr = [(r["t"], 100.0 * r["cls"].get("fire_in", 0)
                   / (r["cls"].get("fire_in", 0) + r["cls"].get("hold", 0)))
                  for r, _ in rows if r["cls"].get("fire_in", 0)
                  + r["cls"].get("hold", 0) >= 2]
            ax2.plot([a for a, _ in fr], [b_ for _, b_ in fr],
                     color="black", lw=1.4, marker="o", ms=2.5)
            ax2.set_ylim(0, 105)
            ax2.set_ylabel("%", fontsize=6.5)
            ax2.tick_params(labelsize=6.5)
            ax2.spines["top"].set_visible(False)
    ax.set_title("C. Damage: dealt (red, up), taken (blue, down). Lines: "
                 "% in range (grey), % of those firing (black)"
                 if (m and c["micro_ok"]) else
                 "C. Damage: dealt (red, up), taken (blue, down). Too few "
                 "tracked enemies for in-range lines",
                 fontsize=7.6, loc="left", pad=3)
    fmt(ax)

    yd = yc - gap - hA
    ax = pg.axes([x0, yd, w, hA])
    if f.states:
        labs = [k for k, _ in c["labels"].most_common()]
        tt = [st["t"] for st in f.states]
        bottom = [0.0] * len(tt)
        for k in labs:
            vals = []
            for st in f.states:
                n = len(st["us"]) or 1
                vals.append(100.0 * sum(1 for u in st["us"] if u[7] == k) / n)
            ax.bar(tt, vals, bottom=bottom, width=1.2,
                   color=LABEL_COLORS.get(k, "#57606a"),
                   label=tx.LABEL_SHORT.get(k, k))
            bottom = [a + b_ for a, b_ in zip(bottom, vals)]
        mv = s.fight_motion(f).get("series") or []
        if mv:
            ax.plot([a for a, _ in mv], [100 * b_ for _, b_ in mv],
                    color="black", lw=1.4, ls="--", label="% moving")
        ax.set_ylim(0, 150)
        ax.set_yticks([0, 50, 100])
        ax.legend(fontsize=6.3, frameon=False, loc="upper left", ncol=6,
                  borderaxespad=0.1, handlelength=1.4, columnspacing=1.0)
        for e in charges:
            ax.text(e["t"] + 5, 55, "MOVE order", fontsize=6.3,
                    ha="center", va="center", weight="bold",
                    color="#7d4e00", zorder=20,
                    bbox=dict(boxstyle="round,pad=0.15", fc="white",
                              ec="none", alpha=0.85))
    ax.set_title("D. Order source in the log (bars) and % moving (dashed)"
                 + ("; amber = cliff-guard MOVE order" if charges else ""),
                 fontsize=7.6, loc="left", pad=3)
    fmt(ax, last=True)

    # E: where the tracked unit-time went (six states, 100%)
    ye = yd - 0.052 - 0.020
    ax = pg.axes([x0, ye, w, 0.020])
    _state_bar(ax, 0, c, height=0.9, fs=6.3)
    ax.set_xlim(0, 100)
    ax.set_ylim(-0.5, 0.5)
    ax.axis("off")
    ax.set_title("E. Where our tracked units' time went ("
                 + (f"{m['base']} unit-samples, sums to 100%"
                    if (m and c["micro_ok"]) else "not measurable")
                 + ")", fontsize=7.4, loc="left", pad=2)
    for i, k in enumerate(sd.STATES):
        xl = x0 + (i % 3) * 0.15
        yl = ye - 0.006 - (i // 3) * 0.013
        pg.box(xl, yl - 0.010, 0.007, 0.009, STATE_COLORS[k], z=2)
        pg.fig.text(xl + 0.009, yl, STATE_SHORT[k], fontsize=6.0, va="top")

    # ---- reading -------------------------------------------------------
    yr = min(ymap, ye - 0.040) - 0.012
    pg.hline(0.04, 0.96, yr + 0.004)
    yr = pg.heading(0.04, yr - 0.006, "How this fight went", 9.5)
    paras = tx.fight_reading(s, f, c)
    bottom_line = tx.fight_bottom_line(s, f, c)
    if bottom_line:
        yr = pg.flow(0.04, yr, 0.92, "Bottom line: " + bottom_line,
                     size=8.3, bold=True) - 0.006
    size = 8.0
    for trial in (8.0, 7.6, 7.2, 6.9):
        size = trial
        need = sum(pg.height(0.92, p, size) + 0.004 for p in paras)
        if need <= yr - 0.045:
            break
    for p in paras:
        if yr - pg.height(0.92, p, size) < 0.04:
            break
        yr = pg.flow(0.04, yr, 0.92, p, size=size) - 0.004
    pg.done()


def pick_fights(s, limit=5):
    """The fights that get a page of their own: battles in which our
    army was really tested. Mop-ups (won at little cost) and raids on
    workers or buildings stay in the overview table."""
    if getattr(s, "_picked", None) is not None:
        return s._picked
    must = [tx.decisive_fight(s), s.first_enemy_contact()]
    for e in s.g.by.get("cliff_guard", []) + s.g.by.get("attack_recall", []):
        f = tx.fight_at(s, e["t"], 8)
        if f is not None and f.states:
            must.append(f)
    must = [f for f in must if f is not None and f.kind == "battle"]
    cand = [f for f in s.fights if f.kind == "battle" and f.states
            and ((f.value_lost(1, "army") >= 400
                  and len(f.our_tags()) >= 5) or f in must)]
    cand.sort(key=lambda f: (f not in must, -f.value_lost(1)))
    chosen = cand[:max(limit, min(len([f for f in cand if f in must]), 7))]
    for f in must:
        if f not in chosen:
            chosen.append(f)
    chosen = sorted(set(chosen), key=lambda f: f.t0)
    s._picked = chosen
    return chosen


# ── micro summary ─────────────────────────────────────────────────────

def page_micro(doc: Doc):
    s = doc.s
    pg = doc.page("Micro: what the fights show about unit control",
                  "One row and one bar per battle with unit rows in the "
                  "bot's log. Every percentage has ONE base: the samples "
                  "of our tracked weapon units (one unit at one ~1.5 s "
                  "sample). Each sample is in exactly one of six states, "
                  "so a bar sums to 100%. 'In range' means a tracked "
                  "enemy was inside the unit's weapon range.",
                  section="Micro: unit control across all fights")
    fights = [f for f in s.fights if f.kind == "battle" and f.states
              and (f.size >= 300 or len(f.our_tags()) >= 8)][:14]
    rows, colors = [], []
    for f in fights:
        c = tx.fight_context(s, f)
        m = c.get("m") or {}
        st = c.get("st")
        g_ = INK if c["headline_ok"] else "#8c959f"

        def P_(k):
            return (f"{st[k]:.0%}" if st else "n/a", g_)
        rows.append([
            str(f.no), mmss(f.t0),
            {"home": "home", "enemy": "away", "mid": "mid-map"}[c["side"]],
            (f"{c['cov']['tracked']} of {c['cov']['army']}", g_),
            (f"{m.get('n_them', 0)} / {c['vis']} / {c['vis_high']}", g_),
            (str(m.get("base", 0)) if st else "n/a", g_),
            P_("fire_in"), P_("hold"), P_("fire_out"), P_("approach"),
            P_("retreat"), P_("idle"),
            f"{f.value_lost(1):,} / {f.value_lost(2):,}",
            (f.result, _res_color(f))])
        colors.append("#fff5f5" if f.result == "lost" else None)
    y = pg.top
    if rows:
        y, n = pg.table(
            0.04, y, [0.025, 0.04, 0.05, 0.065, 0.085, 0.055, 0.055, 0.07,
                      0.065, 0.065, 0.065, 0.065, 0.095, 0.04],
            ["#", "time", "where", "our units: tracked of army",
             "enemies: tracked / peak visible / peak on high ground",
             "samples (base)", "in range, firing",
             "in range, ready, NOT firing", "firing at untracked target",
             "out of range, closing", "out of range, moving away",
             "out of range, standing", "value lost / destroyed", "result"],
            rows, size=6.9, colors=colors, y_min=0.40, head_size=6.5)
        y = pg.caption(
            0.04, y, 0.92,
            "The six state columns of a row sum to 100%. Grey rows: the "
            "record covers under 70% of our army, so the row describes "
            "only the tracked units; 'n/a': fewer than 3 enemy units were "
            "tracked, so 'in range' cannot be judged. Peak = the largest "
            "count in any one sample; on high ground = more than one "
            "height level above the centre of our units.") - 0.01
        h = min(0.26, max(0.10, 0.028 * len(fights) + 0.03))
        if y - h > 0.20:
            ax = pg.axes([0.17, y - h, 0.78, h - 0.035])
            for i, f in enumerate(fights):
                _state_bar(ax, len(fights) - 1 - i, tx.fight_context(s, f),
                           height=0.72, fs=6.3)
            ax.set_yticks(range(len(fights)))
            ax.set_yticklabels([f"fight {f.no}  {mmss(f.t0)}  {f.result}"
                                for f in reversed(fights)], fontsize=7)
            ax.set_xlim(0, 100)
            ax.set_ylim(-0.6, len(fights) - 0.4)
            ax.set_xticks([])
            for sp in ("top", "right", "left", "bottom"):
                ax.spines[sp].set_visible(False)
            xl = 0.17
            yl = y - h - 0.012
            for k in sd.STATES:
                pg.box(xl, yl - 0.010, 0.008, 0.010, STATE_COLORS[k], z=2)
                pg.fig.text(xl + 0.011, yl, STATE_SHORT[k], fontsize=6.8,
                            va="top")
                xl += 0.011 + _tw(pg.r, STATE_SHORT[k], 6.8, False) \
                    / (W_IN * DPI) + 0.010
            y = pg.caption(
                0.04, yl - 0.02, 0.92,
                "Read: green is useful time. Red is a unit with an enemy "
                "in range and its weapon ready that did not shoot. Light "
                "blue is walking in; grey is standing out of range. A lost "
                "battle with little green and much blue or grey is an "
                "army that was being shot while most of it could not "
                "reach.") - 0.012
    else:
        y = pg.flow(0.04, y, 0.92, "No battle of this game has unit rows "
                    "in the log.") - 0.02
    y = pg.heading(0.04, y, "What this game says about the micro", 9.6)
    pg.bullets(0.04, y, 0.92, tx.micro_findings(s), size=7.9, numbered=True)
    pg.done()


# ── lessons ───────────────────────────────────────────────────────────

def page_lessons(doc: Doc):
    s = doc.s
    items = s.lessons
    title = "What the bot should do differently (from this game's data)"
    sub = ("Each point is an observation with this game's numbers, then a "
           "concrete change, most consequential first: how the game ended, "
           "then the fights that decided it, then habits that cost a "
           "little every game. 'Value lost' is the value of our units and "
           "buildings the point accounts for. How often each point occurs "
           "in the whole run is on page 1 of _index.pdf.")
    pg = doc.page(title, sub, section="What the bot should do differently")
    y = pg.top
    if not items:
        pg.flow(0.04, y, 0.92, "None of the checks found a problem in this "
                "game.")
        pg.done()
        return
    for i, d in enumerate(items):
        head = d["title"] + (f"   (value lost: {d['cost']:,})"
                             if d.get("cost") else "")
        need = (_lh(8.6, 1.5) + pg.height(0.89, d["obs"], 8.2)
                + pg.height(0.89, "Change: " + d["sug"], 8.2) + 0.02)
        if y - need < 0.05:
            pg.done()
            pg = doc.page(title + " (continued)", "")
            y = pg.top
        pg.fig.text(0.04, y, f"{i + 1}.", fontsize=8.8, weight="bold",
                    va="top")
        pg.fig.text(0.07, y, head, fontsize=8.6, weight="bold", va="top")
        y -= _lh(8.6, 1.45)
        y = pg.flow(0.07, y, 0.89, d["obs"], size=8.2) - 0.003
        y = pg.flow(0.07, y, 0.89, "Change: " + d["sug"], size=8.2,
                    color=GREEN, bold=True) - 0.014
    pg.done()


# ── run-level reference (drawn into _index.pdf) ───────────────────────

def page_reference(doc: Doc):
    """Glossary, the strategy rules and the missing log rows: the same
    for every game, so they live in the run's index."""
    pg = doc.page("Reference: words used in the game stories",
                  "The per-game PDFs use these terms. Sizes are always "
                  "'value' (minerals + gas of the units alive, from the "
                  "replay) unless a number is called the bot's own "
                  "estimate.")
    y = pg.top
    half = (len(tx.GLOSSARY) + 1) // 2
    for col, items in ((0.04, tx.GLOSSARY[:half]), (0.52, tx.GLOSSARY[half:])):
        yy = y
        for k, v in items:
            y1 = pg.flow(col, yy, 0.10, k, size=7.8, bold=True)
            y2 = pg.flow(col + 0.11, yy, 0.33, v, size=7.7)
            yy = min(y1, y2) - 0.006
    pg.done()
    pg = doc.page("Reference: strategy rules and data sources",
                  "The bot does not weigh alternatives or look ahead: a "
                  "strategy changes only when one of these fixed "
                  "conditions becomes true.")
    graph = {"macro_pressure": ["all_out", "hold_the_line", "contain"],
             "hold_the_line": ["all_out", "macro_pressure"],
             "contain": ["all_out", "hold_the_line"], "all_out": []}
    rows = []
    for n in ("macro_pressure", "hold_the_line", "all_out", "contain"):
        sw = "; ".join(f"-> {t} when {tx.COND_TEXT[t]}" for t in graph[n]) \
            or "none: it is never left"
        rows.append([n, tx.STRATEGY_ABOUT.get(n, ""), sw])
    y, _ = pg.table(0.04, pg.top, [0.11, 0.38, 0.43],
                    ["strategy", "what it does", "can switch to (checked "
                     "in this order; the first true one fires)"], rows,
                    size=7.6)
    y = pg.heading(0.04, y - 0.012, "Other rules the stories refer to", 9.8)
    y, _ = pg.bullets(0.04, y, 0.92, tx.RULES, size=7.8)
    y = pg.heading(0.04, y - 0.01, "Where the numbers come from", 9.8)
    y, _ = pg.bullets(0.04, y, 0.92, tx.SOURCES, size=7.8)
    pg.done()
    pg = doc.page("Reference: what the logs could not tell (rows to add)",
                  "Each of these would let a story state a fact where it "
                  "now has to infer or stay silent.")
    pg.bullets(0.04, pg.top, 0.92, tx.LOG_GAPS, size=8.2, numbered=True)
    pg.done()
