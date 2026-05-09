"""Post-game per-battle PDF report generator.

Inputs:
  - JSONL event log produced by GameLog (mining/event_logs/<gid>.jsonl)
  - Battle-snapshots sidecar JSON (mining/event_logs/<gid>_battle_snapshots.json)

Output:
  mining/battles/<gid>_battles.pdf — one page per battle with:
    - header (id, t_start, location, predicted vs actual)
    - 3-up scatter snapshots (start / mid / end)
    - tick table (selected columns)
  + a summary cover page across all battles in the game.

The textual JSONL stream is what Claude reads. The PDF is for humans to
spot-check what the bot is actually doing on screen.

Marker conventions:
  blue  = friendly       red  = enemy
  circle = ranged unit   triangle = melee   square = caster   diamond = healer
  faded fill = killed during this battle (last seen here)
"""

from __future__ import annotations

import json
import math
import os
import tempfile
from collections import defaultdict
from typing import Any, Dict, List, Optional, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from . import micro_data as md


# ── helpers ──────────────────────────────────────────────────

def _role_marker(name: str) -> str:
    role = md.role_of(name)
    return {
        "FRONT": "^",   # triangle = melee/front
        "MID": "o",     # circle = mid ranged
        "REAR": "s",    # square = siege/rear
        "SIEGE": "s",
        "CASTER": "P",  # plus
        "HEALER": "D",  # diamond
        "AIR": "v",     # downward triangle
        "WORKER": ".",
    }.get(role, "o")


def _read_jsonl(path: str) -> List[Dict[str, Any]]:
    rows = []
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except Exception:
                pass
    return rows


def _battles_from_log(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Group battle_* events by battle_id. Returns one dict per battle."""
    by_id: Dict[str, Dict[str, Any]] = {}
    for r in rows:
        kind = r.get("kind")
        if kind not in ("battle_start", "battle_tick", "battle_end"):
            continue
        bid = r.get("battle_id")
        if bid is None:
            continue
        b = by_id.setdefault(bid, {"id": bid, "ticks": []})
        if kind == "battle_start":
            b["start"] = r
        elif kind == "battle_tick":
            b["ticks"].append(r)
        elif kind == "battle_end":
            b["end"] = r
    return [b for _, b in sorted(by_id.items())]


def _load_snapshots(snap_path: str) -> Dict[str, List[Dict[str, Any]]]:
    """Load the sidecar snapshot JSON, group by battle_id."""
    out: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    if not os.path.exists(snap_path):
        return out
    try:
        with open(snap_path) as fh:
            rows = json.load(fh)
    except Exception:
        return out
    for r in rows:
        out[r["battle_id"]].append(r)
    for bid in out:
        out[bid].sort(key=lambda s: s["t_rel"])
    return out


# ── plotting ────────────────────────────────────────────────

def _plot_battle_snapshot(snap: Dict[str, Any], ax,
                            title: str,
                            us_dead_tags: set, them_dead_tags: set):
    """Draw a single battle snapshot onto an axis."""
    # Plot us — accept either 5-tuple (legacy) or 8-tuple (new richer format)
    by_role = defaultdict(list)
    for tup in snap["us"]:
        tag = tup[0]; name = tup[1]; x = tup[2]; y = tup[3]
        hp = tup[4]
        by_role[_role_marker(name)].append((tag, x, y, hp))
    for marker, pts in by_role.items():
        xs = [p[1] for p in pts]
        ys = [p[2] for p in pts]
        ax.scatter(xs, ys, c="#1f77ff", marker=marker, s=42,
                    edgecolors="navy", linewidths=0.6, alpha=0.9)
    by_role = defaultdict(list)
    for tup in snap["them"]:
        tag = tup[0]; name = tup[1]; x = tup[2]; y = tup[3]
        hp = tup[4]
        by_role[_role_marker(name)].append((tag, x, y, hp))
    for marker, pts in by_role.items():
        xs = [p[1] for p in pts]
        ys = [p[2] for p in pts]
        ax.scatter(xs, ys, c="#d62728", marker=marker, s=42,
                    edgecolors="darkred", linewidths=0.6, alpha=0.9)

    ax.set_title(title, fontsize=8)
    ax.set_xlabel("x", fontsize=7)
    ax.set_ylabel("y", fontsize=7)
    ax.tick_params(labelsize=6)
    ax.grid(True, alpha=0.2)
    ax.set_aspect("equal", adjustable="datalim")


def _pick_three_snapshots(snaps: List[Dict[str, Any]]) -> List[Tuple[str, Dict]]:
    """Pick t=start, t=mid, t=end snapshots."""
    if not snaps:
        return []
    if len(snaps) == 1:
        return [("t_start (only frame)", snaps[0])]
    if len(snaps) == 2:
        return [("t_start", snaps[0]), ("t_end", snaps[1])]
    mid = len(snaps) // 2
    return [
        (f"t_start (t_rel={snaps[0]['t_rel']:.1f}s)", snaps[0]),
        (f"t_mid   (t_rel={snaps[mid]['t_rel']:.1f}s)", snaps[mid]),
        (f"t_end   (t_rel={snaps[-1]['t_rel']:.1f}s)", snaps[-1]),
    ]


def _render_battle_image(battle: Dict[str, Any],
                          snaps: List[Dict[str, Any]],
                          out_png: str) -> None:
    picks = _pick_three_snapshots(snaps)
    if not picks:
        # No snapshots to plot — write a 1-axis blank
        fig, ax = plt.subplots(figsize=(8, 3))
        ax.text(0.5, 0.5, "no snapshots", ha="center", va="center")
        ax.set_axis_off()
        fig.savefig(out_png, dpi=140)
        plt.close(fig)
        return
    n = len(picks)
    fig, axes = plt.subplots(1, n, figsize=(3.0 * n, 3.0))
    if n == 1:
        axes = [axes]
    # Determine which units died across the battle so we can mark them.
    last = snaps[-1]
    last_us = {tag for tag, *_ in last["us"]}
    last_them = {tag for tag, *_ in last["them"]}
    for i, (label, snap) in enumerate(picks):
        cur_us = {tag for tag, *_ in snap["us"]}
        cur_them = {tag for tag, *_ in snap["them"]}
        us_dead_in_total = (set().union(*[{tag for tag, *_ in s["us"]}
                                           for s in snaps])) - last_us
        them_dead_in_total = (set().union(*[{tag for tag, *_ in s["them"]}
                                             for s in snaps])) - last_them
        _plot_battle_snapshot(snap, axes[i], label,
                                us_dead_in_total, them_dead_in_total)
    fig.tight_layout()
    fig.savefig(out_png, dpi=140)
    plt.close(fig)


# ── PDF assembly ────────────────────────────────────────────

def _battle_summary_row(battle: Dict[str, Any]) -> List[str]:
    s = battle.get("start") or {}
    e = battle.get("end") or {}
    n_ticks = len(battle.get("ticks", []))
    us = ",".join(f"{n}{k[:3]}" for k, n in (s.get("us") or {}).items())
    them = ",".join(f"{n}{k[:3]}" for k, n in (s.get("them") or {}).items())
    pred = s.get("pred_verdict", "?")
    actual = e.get("verdict", "?")
    pp = s.get("pred_win_p", 0.0)
    ce = e.get("calib_err", 0.0)
    return [
        battle["id"],
        f"{s.get('t', '?')}",
        us[:30],
        them[:30],
        pred,
        actual,
        f"{pp:.2f}",
        f"{ce:+.2f}",
        f"{e.get('us_lost', 0)} vs {e.get('them_lost', 0)}",
        str(n_ticks),
    ]


def _build_pdf(out_pdf: str, game_id: str,
                battles: List[Dict[str, Any]],
                battle_imgs: Dict[str, str]) -> None:
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import letter, landscape
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.lib.units import inch
    from reportlab.platypus import (Image, PageBreak, Paragraph,
                                     SimpleDocTemplate, Spacer, Table,
                                     TableStyle)

    os.makedirs(os.path.dirname(os.path.abspath(out_pdf)) or ".",
                 exist_ok=True)
    doc = SimpleDocTemplate(out_pdf,
                             pagesize=landscape(letter),
                             leftMargin=0.4 * inch,
                             rightMargin=0.4 * inch,
                             topMargin=0.4 * inch,
                             bottomMargin=0.4 * inch)
    styles = getSampleStyleSheet()
    story = []

    # ── Cover page: summary table ──────────────────
    story.append(Paragraph(
        f"<b>Battle Report</b> — {game_id} "
        f"({len(battles)} battles)", styles["Heading2"]))
    story.append(Spacer(1, 0.08 * inch))
    table_data = [
        ["id", "t", "us", "them", "pred", "actual",
         "pred_p", "calib_err", "value lost (us/them)", "ticks"],
    ]
    for b in battles:
        table_data.append(_battle_summary_row(b))
    t = Table(table_data, colWidths=[
        0.5 * inch, 0.5 * inch, 1.7 * inch, 1.7 * inch,
        0.9 * inch, 0.9 * inch,
        0.6 * inch, 0.7 * inch,
        1.4 * inch, 0.5 * inch])
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#dfe7ff")),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 7),
        ("ALIGN", (0, 0), (-1, -1), "LEFT"),
        ("BOX", (0, 0), (-1, -1), 0.4, colors.grey),
        ("INNERGRID", (0, 0), (-1, -1), 0.2, colors.lightgrey),
    ]))
    story.append(t)
    story.append(PageBreak())

    # ── One page per battle ────────────────────────
    for b in battles:
        s = b.get("start") or {}
        e = b.get("end") or {}
        header = (f"<b>{b['id']}</b> — t_start={s.get('t', '?')}s "
                  f"&nbsp;|&nbsp; pred=<b>{s.get('pred_verdict', '?')}</b> "
                  f"(p={s.get('pred_win_p', 0):.2f}, "
                  f"loss%={s.get('pred_loss_frac', 0)*100:.0f}) "
                  f"&nbsp;→&nbsp; actual=<b>{e.get('verdict', '?')}</b> "
                  f"&nbsp;|&nbsp; calib_err={e.get('calib_err', 0):+.2f} "
                  f"&nbsp;|&nbsp; dur={e.get('dur', 0):.1f}s")
        story.append(Paragraph(header, styles["Normal"]))
        story.append(Spacer(1, 0.05 * inch))

        comp_text = (
            f"<b>start us:</b> {s.get('us', {})} "
            f"&nbsp;<b>them:</b> {s.get('them', {})} "
            f"&nbsp;<b>HP us/them:</b> {s.get('us_hp', 0)}/{s.get('them_hp', 0)} "
            f"&nbsp;<b>armors us→them:</b> "
            f"{s.get('us_armor', '?')} → {s.get('them_armor', '?')}"
        )
        story.append(Paragraph(comp_text, styles["Normal"]))
        story.append(Spacer(1, 0.05 * inch))

        outcome_text = (
            f"<b>killed us:</b> {e.get('us_killed', {})} "
            f"&nbsp;<b>killed them:</b> {e.get('them_killed', {})} "
            f"&nbsp;<b>value lost us/them:</b> "
            f"{e.get('us_lost', 0)} / {e.get('them_lost', 0)}"
        )
        story.append(Paragraph(outcome_text, styles["Normal"]))
        story.append(Spacer(1, 0.07 * inch))

        # Embed snapshot images
        img_path = battle_imgs.get(b["id"])
        if img_path and os.path.exists(img_path):
            story.append(Image(img_path, width=9.5 * inch, height=3.3 * inch))
        else:
            story.append(Paragraph("(no snapshots captured)", styles["Italic"]))

        # Tick mini-table
        ticks = b.get("ticks", [])
        if ticks:
            tick_rows = [
                ["t_rel", "us_alive", "them_alive", "us_hp", "them_hp",
                 "dmg→them", "dmg→us", "phase", "primitives"],
            ]
            for tk in ticks:
                tick_rows.append([
                    f"{tk.get('t_rel', 0):.1f}",
                    ",".join(f"{n}{k[:3]}"
                              for k, n in (tk.get('us_alive') or {}).items())[:32],
                    ",".join(f"{n}{k[:3]}"
                              for k, n in (tk.get('them_alive') or {}).items())[:32],
                    str(tk.get('us_hp', 0)),
                    str(tk.get('them_hp', 0)),
                    str(tk.get('dmg_to_them', 0)),
                    str(tk.get('dmg_to_us', 0)),
                    tk.get('phase', '?'),
                    ",".join(f"{k}={v}"
                              for k, v in (tk.get('prim') or {}).items())[:32],
                ])
            tt = Table(tick_rows, colWidths=[
                0.5 * inch, 1.6 * inch, 1.6 * inch,
                0.5 * inch, 0.5 * inch, 0.6 * inch, 0.6 * inch,
                0.7 * inch, 1.6 * inch])
            tt.setStyle(TableStyle([
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#eef")),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 6.5),
                ("BOX", (0, 0), (-1, -1), 0.3, colors.grey),
                ("INNERGRID", (0, 0), (-1, -1), 0.15, colors.lightgrey),
            ]))
            story.append(Spacer(1, 0.05 * inch))
            story.append(tt)

        story.append(PageBreak())

    doc.build(story)


# ── public API ──────────────────────────────────────────────

def generate_battle_report(jsonl_path: str,
                            snapshots_path: Optional[str],
                            out_pdf_path: str,
                            game_id: Optional[str] = None) -> int:
    """Produce the per-battle PDF. Returns count of battles found.
    Returns 0 if no battles in the log (no PDF written)."""
    if not os.path.exists(jsonl_path):
        raise FileNotFoundError(jsonl_path)
    rows = _read_jsonl(jsonl_path)
    battles = _battles_from_log(rows)
    if not battles:
        return 0

    snaps_by_id = (_load_snapshots(snapshots_path)
                    if snapshots_path else {})

    # Render scatter images per battle
    with tempfile.TemporaryDirectory() as tmp:
        img_paths: Dict[str, str] = {}
        for b in battles:
            snaps = snaps_by_id.get(b["id"], [])
            png = os.path.join(tmp, f"{b['id']}.png")
            try:
                _render_battle_image(b, snaps, png)
                img_paths[b["id"]] = png
            except Exception as e:
                print(f"[battle_report] render failed for {b['id']}: {e}")
        gid = game_id or os.path.splitext(os.path.basename(jsonl_path))[0]
        _build_pdf(out_pdf_path, gid, battles, img_paths)

    return len(battles)


def _main():
    import argparse
    p = argparse.ArgumentParser(description="Generate per-battle PDF report")
    p.add_argument("jsonl", help="path to game's .jsonl event log")
    p.add_argument("--snapshots",
                    help="path to <gid>_battle_snapshots.json sidecar")
    p.add_argument("--out", help="output .pdf path")
    args = p.parse_args()
    out = args.out
    if out is None:
        gid = os.path.splitext(os.path.basename(args.jsonl))[0]
        out = os.path.join("mining", "battles", f"{gid}_battles.pdf")
    snap = args.snapshots
    if snap is None:
        gid = os.path.splitext(os.path.basename(args.jsonl))[0]
        cand = os.path.join("mining", "event_logs",
                              f"{gid}_battle_snapshots.json")
        if os.path.exists(cand):
            snap = cand
    n = generate_battle_report(args.jsonl, snap, out)
    print(f"wrote {out} ({n} battles)" if n else "no battles found")


if __name__ == "__main__":
    _main()
