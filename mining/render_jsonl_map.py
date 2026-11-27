"""Render spatial patterns from a game JSONL — no live bot required.

Used to retrofit the per-game replay PNG onto already-played batches
that didn't have the geom_log buffers (e.g., the v3 baseline). The
output is less rich than mining/replay_map_dump.py (no terrain or
region overlay) but reveals the most useful pattern: where the
battles actually happened, colored by their predicted verdict.

Usage:
    python -m mining.render_jsonl_map RUN_NAME [output_dir]

Reads mining/event_logs/RUN_NAME/g*.jsonl and writes
mining/maps/RUN_NAME/g*.png (or output_dir/g*.png).
"""

from __future__ import annotations

import glob
import json
import os
import sys
from typing import Dict, List, Optional, Tuple


def _verdict_color(v: str) -> str:
    return {
        "ENGAGE_GOOD": "limegreen",
        "MARGINAL":    "gold",
        "RETREAT":     "red",
        "ENGAGE":      "limegreen",
    }.get(v, "gray")


def _outcome_color(o: str) -> str:
    return {
        "WIN":    "lime",
        "LOSS":   "red",
        "PYRRHIC": "orange",
    }.get(o, "gray")


def _bot_start_from_jsonl(rows) -> Optional[Tuple[float, float]]:
    """Earliest snapshot's first per_cc.pos = bot start_location."""
    for r in rows:
        if r.get("kind") == "snapshot":
            cc_list = r.get("per_cc") or []
            if cc_list:
                pos = cc_list[0].get("pos")
                if pos and len(pos) >= 2:
                    return float(pos[0]), float(pos[1])
    return None


def _enemy_start_estimate(rows, bot_start) -> Optional[Tuple[float, float]]:
    """Approximate enemy main from clustered enemy structure observations
    — fallback if we can't get it directly. battle_start positions
    closer to enemy than bot are also a hint."""
    # Try to find enemy CC observations in build / scout / engagement events
    candidates = []
    for r in rows:
        if r.get("kind") in ("enemy_expand", "scout_outcome"):
            xy = r.get("pos") or r.get("xy")
            if xy and len(xy) >= 2:
                candidates.append((float(xy[0]), float(xy[1])))
    # Fallback: pick the battle position furthest from bot_start.
    if not candidates and bot_start is not None:
        max_d = 0.0
        far_pt = None
        for r in rows:
            if r.get("kind") == "battle_start":
                xy = r.get("xy")
                if xy and len(xy) >= 2:
                    dx = xy[0] - bot_start[0]
                    dy = xy[1] - bot_start[1]
                    d = (dx * dx + dy * dy) ** 0.5
                    if d > max_d:
                        max_d = d
                        far_pt = (float(xy[0]), float(xy[1]))
        if far_pt is not None:
            return far_pt
    if candidates:
        # mean of candidates
        n = len(candidates)
        return (sum(c[0] for c in candidates) / n,
                sum(c[1] for c in candidates) / n)
    return None


def render_jsonl_to_png(jsonl_path: str, output_path: str) -> bool:
    """Render one JSONL into a spatial-pattern PNG. Returns True on
    success."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import matplotlib.patches as mpatches
    except Exception as e:
        print(f"[render_jsonl_map] matplotlib unavailable: {e}")
        return False

    try:
        rows = [json.loads(l) for l in open(jsonl_path)]
    except Exception as e:
        print(f"[render_jsonl_map] read failed for {jsonl_path}: {e}")
        return False

    meta = next((r for r in rows if r.get("kind") == "meta"), {})
    out = next((r for r in rows if r.get("kind") == "outcome"), {})
    score = next((r for r in rows if r.get("kind") == "score_summary"), {})
    map_name = meta.get("map", "?")
    gid = meta.get("game_id", os.path.basename(jsonl_path).replace(".jsonl", ""))
    outcome = out.get("outcome", "?")
    duration = float(out.get("t", 0))

    bot_start = _bot_start_from_jsonl(rows)
    enemy_start = _enemy_start_estimate(rows, bot_start)

    battle_starts = [r for r in rows if r.get("kind") == "battle_start"]
    battle_ends = {r.get("battle_id"): r for r in rows
                    if r.get("kind") == "battle_end"}

    fig, ax = plt.subplots(figsize=(11, 11))

    # Background terrain — load from the cache populated by
    # mining.replay_map_dump on any live run on the same map.
    # Cliffs/unwalkable tiles render as dark stripes, so the
    # spatial pattern of battles is interpretable in context.
    try:
        import numpy as _np
        cache_dir = os.path.join("mining", "maps", "_terrain_cache")
        # Try the map name as recorded in the JSONL, normalized.
        candidates = [
            os.path.join(cache_dir, f"{map_name}.npz"),
            os.path.join(cache_dir,
                          f"{map_name.replace(' ', '_')}.npz"),
        ]
        npz_path = next((p for p in candidates if os.path.exists(p)),
                          None)
        if npz_path is not None:
            data = _np.load(npz_path)
            ax.imshow(data["terrain"], origin="lower", cmap="gray",
                       alpha=0.55, zorder=0)
            blocked = _np.where(data["pathing"] == 0, 1.0, _np.nan)
            ax.imshow(blocked, origin="lower", cmap="Reds",
                       alpha=0.30, zorder=1)
    except Exception as e:
        print(f"[render_jsonl_map] terrain cache load failed: {e}")

    # Plot bot/enemy spawns
    if bot_start:
        ax.scatter([bot_start[0]], [bot_start[1]], marker="X", s=420,
                    c="lime", edgecolors="black", linewidths=2, zorder=10)
        ax.annotate("bot", bot_start,
                     xytext=(8, 8), textcoords="offset points",
                     fontsize=10, color="darkgreen", weight="bold")
    if enemy_start:
        ax.scatter([enemy_start[0]], [enemy_start[1]], marker="X", s=420,
                    c="red", edgecolors="black", linewidths=2, zorder=10)
        ax.annotate("enemy", enemy_start,
                     xytext=(8, 8), textcoords="offset points",
                     fontsize=10, color="darkred", weight="bold")

    # Battle points — colored by predicted verdict, sized by us_hp.
    n_eg = n_marg = n_ret = 0
    for r in battle_starts:
        xy = r.get("xy")
        if not xy or len(xy) < 2:
            continue
        verdict = r.get("pred_verdict", "?")
        col = _verdict_color(verdict)
        us_hp = r.get("us_hp") or 0
        # Marker size proportional to us_hp (larger = bigger commit).
        size = 30 + min(us_hp / 5.0, 280)
        ax.scatter([xy[0]], [xy[1]], marker="o", s=size, c=col,
                    alpha=0.55, edgecolors="black", linewidths=0.5,
                    zorder=6)
        if verdict == "ENGAGE_GOOD" or verdict == "ENGAGE":
            n_eg += 1
        elif verdict == "MARGINAL":
            n_marg += 1
        elif verdict == "RETREAT":
            n_ret += 1
    # Annotate first and last battles with t.
    if battle_starts:
        for r in (battle_starts[0], battle_starts[-1]):
            xy = r.get("xy")
            if xy and len(xy) >= 2:
                t = r.get("t", 0)
                ax.annotate(f"t={t:.0f}", (xy[0], xy[1]),
                             xytext=(4, -14),
                             textcoords="offset points",
                             fontsize=8, color="black",
                             bbox=dict(boxstyle="round,pad=0.2",
                                        fc="white", alpha=0.7))

    # Title
    title = (f"{gid}  outcome={outcome}  dur={duration:.0f}s  "
             f"map={map_name}\n"
             f"battles={len(battle_starts)} "
             f"(EG={n_eg}, MARG={n_marg}, RETREAT={n_ret})  "
             f"kills={score.get('us',{}).get('units_killed',0)}/"
             f"{score.get('them',{}).get('units_killed',0)}  "
             f"raze={score.get('us',{}).get('structures_razed',0)}/"
             f"{score.get('them',{}).get('structures_razed',0)}")
    ax.set_title(title, fontsize=10)

    # Square aspect, padded to map bounds — Simple64 / Simple Test Map
    # both fit in 0..96 with most action in 0..96. Use bounds derived
    # from points if available, else default.
    xs = [bot_start[0] if bot_start else 0, enemy_start[0] if enemy_start else 96]
    ys = [bot_start[1] if bot_start else 0, enemy_start[1] if enemy_start else 96]
    for r in battle_starts:
        xy = r.get("xy")
        if xy and len(xy) >= 2:
            xs.append(xy[0]); ys.append(xy[1])
    if xs and ys:
        pad = 8.0
        ax.set_xlim(min(xs) - pad, max(xs) + pad)
        ax.set_ylim(min(ys) - pad, max(ys) + pad)
    ax.set_aspect("equal")
    ax.grid(True, alpha=0.3)
    ax.set_xlabel("map x")
    ax.set_ylabel("map y")

    legend_handles = [
        mpatches.Patch(color="lime", label="bot main"),
        mpatches.Patch(color="red", label="enemy main"),
        mpatches.Patch(color="limegreen", label="battle: ENGAGE_GOOD"),
        mpatches.Patch(color="gold", label="battle: MARGINAL"),
        mpatches.Patch(color="red", label="battle: RETREAT-pred"),
    ]
    ax.legend(handles=legend_handles, loc="upper right",
               fontsize=8, framealpha=0.7)

    try:
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        fig.savefig(output_path, dpi=110, bbox_inches="tight")
        return True
    except Exception as e:
        print(f"[render_jsonl_map] save failed: {e}")
        return False
    finally:
        try:
            plt.close(fig)
        except Exception:
            pass


def render_run(run_name: str, output_dir: Optional[str] = None) -> int:
    in_dir = os.path.join("mining", "event_logs", run_name)
    if output_dir is None:
        output_dir = os.path.join("mining", "maps", run_name)
    games = sorted(glob.glob(os.path.join(in_dir, "g*.jsonl")))
    n_ok = 0
    for g in games:
        gid = os.path.basename(g).replace(".jsonl", "")
        out = os.path.join(output_dir, f"{gid}.png")
        if render_jsonl_to_png(g, out):
            n_ok += 1
    print(f"[render_jsonl_map] rendered {n_ok}/{len(games)} games "
          f"from {run_name}")
    return n_ok


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)
    run_name = sys.argv[1]
    output_dir = sys.argv[2] if len(sys.argv) > 2 else None
    render_run(run_name, output_dir)
