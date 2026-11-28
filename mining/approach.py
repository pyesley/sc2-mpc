"""Approach — how the army gets to the enemy, and where it waits.

Nov 2026 (352 games vs Hard): ~4.5 attack launches and ~4 cliff-guard
pull-outs per game. The attack target is "the enemy structure closest
to our start", which sits on the edge of the enemy's plateau, so the
army walked to the foot of the cliff under it, was shot from above
without vision, and pulled out. Again and again.

Two behaviours, each with a switch:

  W_CLIFF_PATH=1   (default on; =0 disables) Route with A* on a grid where low ground within
                   W_CLIFF_DANGER_R (9) of the enemy plateau is
                   expensive, to a staging point below the enemy ramp
                   that is outside that zone. From there go up the
                   ramp, never along the cliff.
  W_CONTAIN=1      (implies the path) Wait at the staging point instead
                   of climbing: kill anything that comes down and any
                   building on the low ground (their natural), and
                   only assault the ramp when the army is
                   W_ASSAULT_RATIO (3.0) times the enemy's known army
                   or supply reaches W_ASSAULT_SUPPLY (150).

States per attack: MARCH -> HOLD -> ASSAULT. Reset at every launch.
"""

from __future__ import annotations

import os
from typing import List, Optional, Tuple

import numpy as np
from sc2.position import Point2

MARCH, HOLD, ASSAULT = "march", "hold", "assault"


def _f(name: str, default: str) -> float:
    return float(os.environ.get(name, default))


def contain_enabled() -> bool:
    return os.environ.get("W_CONTAIN", "0") == "1"


def enabled() -> bool:
    return os.environ.get("W_CLIFF_PATH", "1") == "1" or contain_enabled()


class Approach:
    def __init__(self, bot):
        self.bot = bot
        self.ready = False
        self.failed = False
        self.state = MARCH
        self.plateau: Optional[np.ndarray] = None    # [y][x] bool
        self.danger: Optional[np.ndarray] = None     # [y][x] bool
        self.ramp_top: Optional[Point2] = None
        self.ramp_bottom: Optional[Point2] = None
        self.staging: Optional[Point2] = None
        self._last_tgt: Optional[Point2] = None
        self._wp: Optional[Point2] = None
        self._wp_t: float = -1e9

    # ── one-off map analysis ─────────────────────────────────────────

    def _init(self) -> None:
        if self.ready or self.failed:
            return
        try:
            self._analyse()
            self.ready = True
            print(f"[APPROACH] ramp top={self.ramp_top} "
                  f"bottom={self.ramp_bottom} staging={self.staging} "
                  f"plateau_cells={int(self.plateau.sum())} "
                  f"danger_cells={int(self.danger.sum())}")
            gl = getattr(self.bot, "game_log", None)
            if gl is not None:
                gl._write({"kind": "approach_init",
                           "t": round(float(self.bot.time), 1),
                           "ramp_top": [float(self.ramp_top.x),
                                        float(self.ramp_top.y)],
                           "staging": [float(self.staging.x),
                                       float(self.staging.y)]})
        except Exception as e:
            self.failed = True
            print(f"[APPROACH] init failed: {type(e).__name__}: {e}")

    def _analyse(self) -> None:
        from scipy import ndimage
        bot = self.bot
        gi = bot.game_info
        path = gi.pathing_grid.data_numpy.astype(bool)         # [y][x]
        height = gi.terrain_height.data_numpy.astype(float)    # raw 0-255
        z = -16.0 + 32.0 * height / 255.0
        es = bot.enemy_start_locations[0]
        ex, ey = int(es.x), int(es.y)
        z0 = z[ey, ex]
        # The start cell itself is under the town hall (unpathable);
        # the plateau is every cell at the main's height connected to it.
        level = (z >= z0 - 0.6) & (z <= z0 + 0.6)
        lab, _ = ndimage.label(level)
        self.plateau = lab == lab[ey, ex]
        # Low ground from which the plateau can shoot you.
        dist = ndimage.distance_transform_edt(~self.plateau)
        r = _f("W_CLIFF_DANGER_R", "9")
        self.danger = (dist <= r) & path & ~self.plateau

        ramp = min(gi.map_ramps, key=lambda rp: rp.top_center.distance_to(es))
        self.ramp_top = ramp.top_center
        self.ramp_bottom = ramp.bottom_center

        # Staging: the pathable, non-danger cell closest to the ramp
        # bottom, on the same connected low ground.
        ok = path & ~self.plateau & ~self.danger
        ys, xs = np.nonzero(ok)
        if len(xs) == 0:
            raise RuntimeError("no staging cell")
        d2 = (xs - self.ramp_bottom.x) ** 2 + (ys - self.ramp_bottom.y) ** 2
        # A little margin so the whole blob of units is outside.
        order = np.argsort(d2)
        i = order[min(len(order) - 1, 12)]
        self.staging = Point2((float(xs[i]) + 0.5, float(ys[i]) + 0.5))

    # ── queries ─────────────────────────────────────────────────────

    def on_plateau(self, p) -> bool:
        if self.plateau is None:
            return False
        x, y = int(p.x), int(p.y)
        h, w = self.plateau.shape
        return 0 <= x < w and 0 <= y < h and bool(self.plateau[y, x])

    def low_enemies(self, enemy_units):
        """Enemy units not standing on the enemy plateau — the only
        ones the army may be steered at while it is on the low ground."""
        return enemy_units.filter(
            lambda e: not self.on_plateau(e.position))

    def _body_center(self, my_army) -> Point2:
        """Centre of the main body: the W_BODY_FRACTION (0.6) of the army
        nearest the staging point.

        The plain centroid includes every unit just produced at home. On
        Simple64 that is 45 tiles away and barely matters; on a ladder
        map (mains ~150 apart) it dragged the centroid back so far that
        the army never "arrived" while production continued, and the
        path was planned from a point behind the front. One maxed army
        took 196 s from launch to assault (Acid Plant, Nov 2026) and the
        game hit the 20-minute cap with one enemy building standing.
        W_APPROACH_BODY=0 restores the plain centroid."""
        if os.environ.get("W_APPROACH_BODY", "1") != "1":
            return my_army.center
        units = list(my_army)
        if len(units) <= 4 or self.staging is None:
            return my_army.center
        units.sort(key=lambda u: u.distance_to(self.staging))
        k = max(4, int(len(units) * _f("W_BODY_FRACTION", "0.6")))
        body = units[:k]
        return Point2((sum(u.position.x for u in body) / len(body),
                       sum(u.position.y for u in body) / len(body)))

    def _waypoint(self, frm: Point2, goal: Point2) -> Point2:
        """Next point ~10 tiles along the cliff-avoiding path."""
        bot = self.bot
        now = float(bot.time)
        if self._wp is not None and now - self._wp_t < 2.0:
            return self._wp
        wp = goal
        geo = getattr(bot, "geometry", None)
        md = geo.map_data if geo is not None else None
        if md is not None:
            try:
                grid = md.get_pyastar_grid()
                cost = _f("W_CLIFF_COST", "40")
                dz = self.danger.T if grid.shape == self.danger.T.shape \
                    else self.danger
                grid = grid.copy()
                grid[dz & (grid < np.inf)] += cost
                p = md.pathfind(start=frm, goal=goal, grid=grid)
                if p and len(p) >= 2:
                    q = p[min(int(_f("W_PATH_AHEAD", "14")), len(p) - 1)]
                    wp = q if isinstance(q, Point2) else Point2(q)
            except Exception as e:
                if not getattr(self, "_warned", False):
                    self._warned = True
                    print(f"[APPROACH] pathfind failed: "
                          f"{type(e).__name__}: {e}")
        self._wp, self._wp_t = wp, now
        return wp

    # ── per-step decision ───────────────────────────────────────────

    def reset(self) -> None:
        self.state = MARCH
        self._wp = None
        self._last_tgt = None
        self._topped = False
        self._hunt_done = False
        if hasattr(self, "_hunt_seen_t"):
            del self._hunt_seen_t

    def target(self, my_army, raw_tgt: Point2,
               ratio: Optional[float]) -> Tuple[Point2, bool]:
        """Where the army should attack-move this step.
        Returns (target, reissue): reissue=True means the target moved
        enough that units already walking must be re-ordered."""
        self._init()
        if not self.ready or not my_army.exists:
            return raw_tgt, False
        bot = self.bot
        c = self._body_center(my_army)
        prev_state = self.state

        if self.state == MARCH:
            if c.distance_to(self.staging) <= _f("W_STAGE_ARRIVE", "6"):
                self.state = HOLD
        if self.state == HOLD:
            go = True
            if contain_enabled():
                need = _f("W_ASSAULT_RATIO", "3.0")
                go = ((ratio is not None and ratio >= need)
                      or bot.supply_used >= _f("W_ASSAULT_SUPPLY", "150"))
            if go:
                self.state = ASSAULT
        if self.state == MARCH:
            tgt = self._waypoint(c, self.staging)
        elif self.state == HOLD:
            tgt = self.staging
            low = [s for s in bot.enemy_structures
                   if not self.on_plateau(s.position)
                   and not self._in_danger(s.position)]
            if low:
                tgt = min(low, key=lambda s: s.distance_to(
                    self.staging)).position
        else:  # ASSAULT
            if self.on_plateau(c) or c.distance_to(self.ramp_top) < 4.0:
                self._topped = True
            tgt = raw_tgt if getattr(self, "_topped", False) \
                else self.ramp_top
            if getattr(self, "_topped", False):
                tgt = self._worker_hunt(c) or tgt

        if self.state != prev_state:
            if self.state != ASSAULT:
                self._topped = False
            print(f"[APPROACH] {prev_state} -> {self.state} at "
                  f"t={bot.time:.0f}s army={my_army.amount} "
                  f"ratio={ratio}")
            gl = getattr(bot, "game_log", None)
            if gl is not None:
                try:
                    gl._write({"kind": "approach",
                               "t": round(float(bot.time), 1),
                               "state": self.state,
                               "army": int(my_army.amount),
                               "ratio": None if ratio is None
                               else round(float(ratio), 2)})
                except Exception:
                    pass
        reissue = (self._last_tgt is None
                   or self._last_tgt.distance_to(tgt) > 3.0)
        if reissue:
            self._last_tgt = tgt
        return tgt, reissue

    def _worker_hunt(self, c: Point2) -> Optional[Point2]:
        """W_WORKER_HUNT=1: on the plateau, go for the mineral line
        first. Expert replays: early action that kills workers wins;
        ours aimed at the nearest building. Gives up on a mineral line
        once the army has stood on it for W_HUNT_LINGER_S (8) with no
        worker in sight."""
        if os.environ.get("W_WORKER_HUNT", "0") != "1":
            return None
        bot = self.bot
        try:
            es = bot.enemy_start_locations[0]
            mfs = bot.mineral_field.closer_than(10, es)
            if not mfs.exists:
                return None
            line = es.towards(mfs.center, 4.0)
            workers = [e for e in bot.enemy_units
                       if e.type_id.name in ("SCV", "PROBE", "DRONE")
                       and e.distance_to(line) < 12]
            now = float(bot.time)
            if workers:
                self._hunt_seen_t = now
                return line
            if c.distance_to(line) > 6:
                if getattr(self, "_hunt_done", False):
                    return None
                return line
            if now - getattr(self, "_hunt_seen_t", now) > _f(
                    "W_HUNT_LINGER_S", "8") or not hasattr(
                        self, "_hunt_seen_t"):
                if not hasattr(self, "_hunt_seen_t"):
                    self._hunt_seen_t = now
                    return line
                self._hunt_done = True
                return None
            return line
        except Exception:
            return None

    def _in_danger(self, p) -> bool:
        x, y = int(p.x), int(p.y)
        h, w = self.danger.shape
        return 0 <= x < w and 0 <= y < h and bool(self.danger[y, x])
