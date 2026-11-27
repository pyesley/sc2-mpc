"""Per-game spatial-decision PNG dump.

When watching a replay we see what actually happened. This module
shows what the bot *planned* to happen — the bunker tile it picked,
the wall slots it tried to fill, and the sequence of attack waypoints
its A*-with-influence pipeline produced over the game.

Render is best-effort: any failure (no MapAnalyzer, no matplotlib,
empty geom log) just skips the PNG without affecting the rest of the
end-of-game pipeline.

Output: mining/maps/<run_name>/<game_id>.png  (run_name optional)
"""

from __future__ import annotations

import os
from typing import Optional


def _run_subdir(base: str, run_name: str) -> str:
    if run_name:
        return os.path.join(base, run_name)
    return base


def dump_geom_replay_png(bot, output_dir: str, game_id: str,
                          outcome: str = "?") -> Optional[str]:
    """Render the bot's spatial decisions for this game. Returns the
    PNG path on success, None on any failure (logged but non-fatal)."""
    geom_log = getattr(bot, "_geom_log", None)
    if not geom_log:
        return None
    geometry = getattr(bot, "geometry", None)
    if geometry is None:
        return None
    md = geometry.map_data
    if md is None:
        return None
    try:
        import matplotlib
        matplotlib.use("Agg")  # headless
        import matplotlib.pyplot as plt
        import matplotlib.patches as mpatches
    except Exception as e:
        print(f"[replay_map_dump] matplotlib unavailable: {e}")
        return None

    try:
        os.makedirs(output_dir, exist_ok=True)
    except Exception:
        return None

    # Cache terrain + pathing arrays per map so the JSONL-driven
    # renderer (mining/render_jsonl_map.py) can reproduce the same
    # background for already-played games that don't have a live bot.
    try:
        import numpy as _np
        terrain = bot.game_info.terrain_height.data_numpy
        pathing = bot.game_info.pathing_grid.data_numpy
        cache_dir = os.path.join("mining", "maps", "_terrain_cache")
        os.makedirs(cache_dir, exist_ok=True)
        # Sanitize map name into a filename
        map_name = str(getattr(bot.game_info, "map_name", "?")) \
            .replace(" ", "_").replace("/", "_")
        cache_path = os.path.join(cache_dir, f"{map_name}.npz")
        if not os.path.exists(cache_path):
            _np.savez_compressed(
                cache_path,
                terrain=terrain, pathing=pathing)
    except Exception:
        pass

    fig = None
    try:
        # Render the map ourselves rather than calling md.plot_map(),
        # which creates its own figure and doesn't compose with our
        # overlays. We use:
        #   - terrain_height (gray colormap) as background topography
        #   - pathing_grid (overlaid translucent) so cliffs / unpathable
        #     tiles read as dark stripes
        #   - region centers labeled (for region-aware planning debug)
        fig, ax = plt.subplots(figsize=(14, 14))
        try:
            terrain = bot.game_info.terrain_height.data_numpy
            ax.imshow(terrain, origin="lower", cmap="gray",
                       alpha=0.6, zorder=0)
            pathing = bot.game_info.pathing_grid.data_numpy
            # pathing_grid: 1 = walkable, 0 = blocked. Show blocked
            # tiles as faint red overlay so cliffs are obvious.
            import numpy as _np
            blocked = _np.where(pathing == 0, 1.0, _np.nan)
            ax.imshow(blocked, origin="lower", cmap="Reds",
                       alpha=0.35, zorder=1)
        except Exception as e:
            print(f"[replay_map_dump] background render failed: "
                  f"{type(e).__name__}: {e}")
        # Region centers — labels them so we can see what region the
        # bunker / wall lies in (region-aware planning debug).
        try:
            for rid, region in (md.regions or {}).items():
                cx, cy = region.center[0], region.center[1]
                ax.scatter([cx], [cy], marker="*", s=140,
                            facecolor="none", edgecolors="blue",
                            linewidths=1.5, zorder=8)
                ax.annotate(f"R{rid}", (cx, cy),
                             xytext=(6, 6), textcoords="offset points",
                             fontsize=8, color="blue")
        except Exception:
            pass
        # Map chokes — outline so we can see them
        try:
            for c in (getattr(md, "map_chokes", []) or []):
                cc = c.center
                cx = cc[0] if not hasattr(cc, "x") else cc.x
                cy = cc[1] if not hasattr(cc, "y") else cc.y
                ax.scatter([cx], [cy], marker="D", s=80,
                            facecolor="none", edgecolors="purple",
                            linewidths=1.2, zorder=8)
        except Exception:
            pass

        # Bot's start location (green X)
        try:
            sx, sy = bot.start_location.x, bot.start_location.y
            ax.scatter([sx], [sy], marker="X", s=400, c="lime",
                        edgecolors="black", linewidths=2, zorder=10,
                        label="bot main")
        except Exception:
            pass
        # Enemy start (red X)
        try:
            ex, ey = bot.enemy_start_locations[0].x, \
                       bot.enemy_start_locations[0].y
            ax.scatter([ex], [ey], marker="X", s=400, c="red",
                        edgecolors="black", linewidths=2, zorder=10,
                        label="enemy main")
        except Exception:
            pass

        # Bunker placement (cyan square)
        bunker = geom_log.get("bunker_pos")
        if bunker is not None:
            ax.scatter([bunker[0]], [bunker[1]], marker="s", s=350,
                        c="cyan", edgecolors="black", linewidths=2,
                        zorder=11, label="bunker tile")

        # Wall slots (yellow triangles for depots, orange for rax)
        wall_slots = geom_log.get("wall_slots", [])
        for x, y, kind in wall_slots:
            if kind == "depot":
                ax.scatter([x], [y], marker="^", s=200, c="yellow",
                            edgecolors="black", linewidths=1.5, zorder=11)
            else:  # rax
                ax.scatter([x], [y], marker="^", s=300, c="orange",
                            edgecolors="black", linewidths=1.5, zorder=11)

        # Attack waypoint trail.
        # For each sampled step, plot:
        #   centroid (•) → raw_target (square) connected by faint line
        #   tgt (final clamped target, red ×) where the army was actually
        #   sent.
        wps = geom_log.get("attack_waypoints", [])
        for i, wp in enumerate(wps):
            cx, cy = wp["centroid"]
            tx, ty = wp["tgt"]
            ax.plot([cx, tx], [cy, ty], color="magenta", alpha=0.25,
                     linewidth=1, zorder=5)
            ax.scatter([cx], [cy], marker="o", s=20, c="magenta",
                        alpha=0.5, zorder=6)
            ax.scatter([tx], [ty], marker="x", s=40, c="red",
                        alpha=0.6, zorder=7)
            # Annotate the first and last waypoints with the time.
            if i == 0 or i == len(wps) - 1:
                ax.annotate(
                    f"t={wp['t']:.0f}", (tx, ty),
                    xytext=(5, 5), textcoords="offset points",
                    fontsize=8, color="red", zorder=12)

        # Title summarizes: outcome + game_id + counts
        title = (f"{game_id}  outcome={outcome}  "
                 f"t={float(bot.time):.0f}s  "
                 f"map={bot.game_info.map_name}\n"
                 f"bunker={'1' if bunker else '0'}  "
                 f"wall_slots={len(wall_slots)}  "
                 f"attack_waypoints={len(wps)}")
        ax.set_title(title, fontsize=11)

        # Legend (manual since markers are scattered).
        legend_handles = [
            mpatches.Patch(color="lime", label="bot main"),
            mpatches.Patch(color="red", label="enemy main"),
            mpatches.Patch(color="cyan", label="bunker"),
            mpatches.Patch(color="yellow", label="wall depot"),
            mpatches.Patch(color="orange", label="wall rax"),
            mpatches.Patch(color="magenta", label="attack centroid"),
        ]
        ax.legend(handles=legend_handles, loc="upper right",
                   fontsize=8, framealpha=0.7)

        out_path = os.path.join(output_dir, f"{game_id}.png")
        fig.savefig(out_path, dpi=110, bbox_inches="tight")
        return out_path
    except Exception as e:
        print(f"[replay_map_dump] render failed: "
              f"{type(e).__name__}: {e}")
        return None
    finally:
        if fig is not None:
            try:
                import matplotlib.pyplot as plt
                plt.close(fig)
            except Exception:
                pass


def dump_for_macro_bot(bot, run_name: str = "",
                       outcome: str = "?") -> Optional[str]:
    """Convenience entry-point used from MacroBot.on_end. Honors the
    same RUN_NAME nesting as event_logs / replays / reports."""
    out_dir = _run_subdir(
        os.path.join("mining", "maps"), run_name)
    return dump_geom_replay_png(bot, out_dir, bot.game_id,
                                  outcome=outcome)
