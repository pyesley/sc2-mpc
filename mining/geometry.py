"""Tactical/Geometric layer.

The macro bot was hardcoding placements with `cc.position.towards(map_center, 6)`
and committing the army to attack-move targets without checking vision. The
result, observed in micro_hard22_smpc_v5_abc/g017: bunker in a useless corner
far from any choke; Starport placed off the main platform on low ground; army
walking into Stalker fire from invisible high ground.

This layer encapsulates every "where should this go?" query so it can use the
geographic primitives that python-sc2 already exposes:
  - self.main_base_ramp.{top_center,bottom_center,barracks_in_middle,depot_in_middle}
  - self.find_placement(structure, near, addon_place=True)
  - self.is_visible(point) / self.in_pathing_grid(point)
  - self.expansion_locations / self.game_info.map_ramps

Strategic layer outputs *intents* ("place_bunker_at_choke", "attack_along_safe_path");
this layer turns intents into concrete positions / targets. The execution layer
(SMPC + per-unit micro) is unchanged."""

from __future__ import annotations

import os
from typing import Optional, Tuple, List

from sc2.bot_ai import BotAI
from sc2.ids.unit_typeid import UnitTypeId
from sc2.position import Point2

# MapAnalyzer is an optional dependency. When unavailable Geometry
# falls back to native python-sc2 primitives (ramps, find_placement).
# When available it adds: choke detection (more precise than ramps),
# A* pathing that respects an influence grid, and region queries.
try:
    from map_analyzer import MapData  # type: ignore
    _HAS_MAP_ANALYZER = True
except Exception:
    MapData = None  # type: ignore
    _HAS_MAP_ANALYZER = False


class Geometry:
    """Geographic queries for the macro bot. Stateless; takes the bot
    fresh on each call.

    Methods that return Optional[Point2] return None when no valid
    placement exists; the caller should either retry next step or
    fall back gracefully (the previous blind towards-map-center toss
    is strictly worse than skipping a build for one tick)."""

    def __init__(self, bot: BotAI):
        self.bot = bot
        # MapData is expensive to construct (computes regions / chokes
        # from the placement + height grids). One-shot per game; cached.
        self._map_data: Optional["MapData"] = None
        self._ground_grid = None  # cached pyastar grid template
        self._map_data_failed = False

    @property
    def map_data(self) -> Optional["MapData"]:
        """Lazy MapData construction. Returns None when MapAnalyzer
        isn't installed or its initialization raises (e.g., a map
        the analyzer doesn't know how to handle). Disabled by env
        var W_MAP_ANALYZER_DISABLE=1 for ablation."""
        if self._map_data is not None:
            return self._map_data
        if self._map_data_failed:
            return None
        if not _HAS_MAP_ANALYZER:
            return None
        if os.environ.get("W_MAP_ANALYZER_DISABLE", "0") == "1":
            return None
        try:
            self._map_data = MapData(self.bot, loglevel="ERROR")
            return self._map_data
        except Exception as e:
            print(f"[Geometry] MapData init failed: "
                  f"{type(e).__name__}: {e}")
            self._map_data_failed = True
            return None

    # ─── Bunker placement ────────────────────────────────────────────

    def bunker_placement(self) -> Optional[Point2]:
        """Place the bunker at the actual choke between our base and
        the enemy. With MapAnalyzer available we use map_chokes (the
        analyzer finds vision-blocker passages and width-1 corridors,
        not just ramps). Without it we fall back to the closest ramp.

        The corner-bunker bug observed in g017 came from
        `natural.towards(enemy_start_locations[0], 6)` — a blind
        offset in the *direction* of the enemy that lands wherever
        Simple64's geometry happens to put it. Choke-targeted
        placement plants the bunker at the bottleneck the enemy
        actually has to walk through."""
        ths = list(self.bot.townhalls)
        natural: Optional[Point2] = None
        if len(ths) >= 2:
            ths_sorted = sorted(
                ths, key=lambda th: th.position.distance_to(
                    self.bot.start_location))
            natural = ths_sorted[1].position
        elif ths:
            natural = ths[0].position

        if natural is None:
            return None

        # Preferred: closest MapAnalyzer choke between natural and
        # enemy start. Chokes carry geometry (corner_walloff) and are
        # the analyzer's correct answer for "where would I wall."
        md = self.map_data
        if md is not None:
            try:
                enemy = self.bot.enemy_start_locations[0]
                chokes = list(getattr(md, "map_chokes", []) or [])
                if chokes:
                    # Score: minimize distance from natural + bias toward
                    # chokes that lie between natural and enemy (so we
                    # don't pick the choke on the back side of the main).
                    def score(c):
                        cp = Point2((c.center[0], c.center[1])) \
                            if not isinstance(c.center, Point2) \
                            else c.center
                        d_nat = cp.distance_to(natural)
                        d_enemy = cp.distance_to(enemy)
                        # Lower is better. Reward "between" geometry.
                        return d_nat + 0.5 * d_enemy
                    best = min(chokes, key=score)
                    cp = best.center
                    if not isinstance(cp, Point2):
                        cp = Point2((cp[0], cp[1]))
                    # Pull the bunker 2 tiles back toward the natural
                    # so SCVs and marines have room around it.
                    return cp.towards(natural, 2)
            except Exception as e:
                print(f"[Geometry] choke-based bunker failed: "
                      f"{type(e).__name__}: {e}")
                # fall through to fallback

        # Fallback: closest ramp to natural (or main ramp top center
        # if no natural yet).
        if len(ths) >= 2:
            ramps = list(self.bot.game_info.map_ramps or [])
            if ramps:
                closest_ramp = min(
                    ramps,
                    key=lambda r: r.top_center.distance_to(natural))
                return closest_ramp.top_center.towards(natural, 3)
            return natural.towards(self.bot.game_info.map_center, 5)
        ramp = getattr(self.bot, "main_base_ramp", None)
        if ramp is not None:
            top = getattr(ramp, "top_center", None)
            if top is not None:
                return top
        return natural.towards(self.bot.game_info.map_center, 5)

    # ─── Structure placement ────────────────────────────────────────

    async def structure_placement(
            self,
            structure: UnitTypeId,
            anchor: Optional[Point2] = None,
            max_distance: int = 20,
            addon: bool = False) -> Optional[Point2]:
        """Use sc2's find_placement, which validates terrain, building
        footprint, and platform boundaries. Anchor defaults to the main
        CC. addon=True reserves the 2x2 addon space — required for any
        Barracks/Factory/Starport that may want a Tech Lab or Reactor."""
        if anchor is None:
            if self.bot.townhalls.exists:
                anchor = self.bot.townhalls.first.position.towards(
                    self.bot.game_info.map_center, 6)
            else:
                anchor = self.bot.start_location
        try:
            return await self.bot.find_placement(
                structure,
                near=anchor,
                max_distance=max_distance,
                placement_step=2,
                addon_place=addon,
            )
        except Exception:
            return None

    # ─── Vision and pathing ─────────────────────────────────────────

    def has_vision(self, point: Point2) -> bool:
        """Currently-visible tile check. python-sc2 maintains the per-
        tile fog mask, so this is O(1)."""
        try:
            return bool(self.bot.is_visible(point))
        except Exception:
            return False

    def is_walkable(self, point: Point2) -> bool:
        """Is this tile in the pathing grid (i.e., a unit can stand
        here / walk through here). Used to avoid sending the army
        into water / off cliffs / through closed doors."""
        try:
            return bool(self.bot.in_pathing_grid(point))
        except Exception:
            return False

    def attack_target_safe(self, target: Point2) -> Tuple[Point2, bool]:
        """Returns (target, has_vision). Caller decides whether to
        commit the army (vision=True) or send a scout (vision=False).
        g017 showed marines walking into Stalker fire from invisible
        high ground — vision-gating prevents that."""
        return target, self.has_vision(target)

    def safe_path_waypoint(
            self, from_pt: Point2, target: Point2,
            step: int = 12) -> Optional[Point2]:
        """A* path from from_pt to target on a grid where currently-
        visible enemy units add cost (so the path naturally skirts
        around death zones). Returns the waypoint `step` tiles ahead
        along that path — used as the army's attack-move target so
        it advances along the safe path one chunk at a time, picking
        up updated influence each tick.

        Returns None when MapAnalyzer is unavailable or pathing
        fails — caller should fall back to the raw target."""
        md = self.map_data
        if md is None:
            return None
        try:
            grid = md.get_pyastar_grid()
        except Exception as e:
            print(f"[Geometry] get_pyastar_grid failed: "
                  f"{type(e).__name__}: {e}")
            return None
        # Add influence around currently-visible enemy combat units
        # so the path picks routes that don't cross their fire arcs.
        try:
            for u in self.bot.enemy_units:
                # Skip workers/scouts — they don't define danger zones.
                if u.type_id.name in (
                        "SCV", "PROBE", "DRONE", "MULE",
                        "OVERLORD", "OVERSEER", "OBSERVER"):
                    continue
                # Influence radius scales with unit's ground range.
                r = max(6.0, getattr(u, "ground_range", 6.0) + 2.0)
                grid = md.add_cost(
                    position=u.position, radius=r, grid=grid, weight=50)
        except Exception:
            pass  # influence-application is best-effort; path still works
        try:
            path = md.pathfind(start=from_pt, goal=target, grid=grid)
        except Exception as e:
            print(f"[Geometry] pathfind failed: "
                  f"{type(e).__name__}: {e}")
            return None
        if not path or len(path) < 2:
            return None
        # Pick the waypoint `step` indices ahead, or the last point if
        # the path is shorter than that.
        idx = min(step, len(path) - 1)
        wp = path[idx]
        try:
            return Point2(wp) if not isinstance(wp, Point2) else wp
        except Exception:
            return None

    def edge_of_vision_toward(self, target: Point2,
                                from_pt: Point2) -> Point2:
        """Return the furthest point along the line from from_pt toward
        target that the bot currently has vision of, with a guarantee
        of forward progress: if NO point along the path is visible,
        return a scouting waypoint `min_advance` tiles ahead anyway —
        otherwise the army stalls in fog and never reaches the enemy.

        The g017 pattern was marines walking blindly into stalker fire
        on a cliff. We want to halt at vision boundary, NOT to halt at
        the army's current position (the early geom_v2 batch suggested
        that mistake — every game lost with the army never advancing)."""
        if self.has_vision(target):
            return target
        dist = from_pt.distance_to(target)
        if dist < 8:
            return target
        min_advance = 8
        # Probe outward from from_pt in 4-tile steps, take the
        # furthest visible point. Cap at vision edge.
        last_visible = None
        step = 4
        d = step
        max_d = int(dist)
        while d < max_d:
            p = from_pt.towards(target, d)
            if self.has_vision(p):
                last_visible = p
            else:
                break
            d += step
        if last_visible is not None:
            return last_visible
        # Nothing visible ahead — advance min_advance tiles as a scout
        # step rather than freezing in place.
        return from_pt.towards(target, min_advance)

    # ─── Wall / ramp helpers (Terran-specific) ──────────────────────

    def main_ramp_depot_positions(self) -> List[Point2]:
        """The two depot tiles that wall the main ramp. Used to lower
        when our own units need through, raise when enemy approaches."""
        ramp = getattr(self.bot, "main_base_ramp", None)
        if ramp is None:
            return []
        try:
            corner = getattr(ramp, "corner_depots", None)
            if corner is not None:
                return list(corner)
        except Exception:
            pass
        return []

    def main_ramp_barracks_position(self) -> Optional[Point2]:
        """The 3x3 slot in the middle of the main ramp where a Barracks
        completes the Terran wall."""
        ramp = getattr(self.bot, "main_base_ramp", None)
        if ramp is None:
            return None
        try:
            return getattr(ramp, "barracks_in_middle", None)
        except Exception:
            return None

    # ─── Natural wall (MapAnalyzer-driven) ───────────────────────────

    def natural_wall_slots(self) -> dict:
        """Return canonical Terran wall slots for the natural's ramp.

        Output dict shape:
          {"depots": [Point2, ...],   # corner depot positions (usually 2)
           "barracks": Point2 | None}  # middle barracks/factory slot

        Closes the worker-harass entry corridor that drove v3 LOSSes
        like g019 (21 → 0 SCVs in 30s). MDRamp gives us the exact
        wall coordinates — we don't have to guess.

        Returns empty when no natural exists yet, or when MapAnalyzer
        can't find the ramp ascending into the natural region."""
        out = {"depots": [], "barracks": None}
        # Anchor the natural off the canonical expansion list rather
        # than off our actual townhalls — the latter can include a
        # forward-expansion CC that happens to be closer to the enemy
        # than to us, which would wall the wrong ramp (smoke v3b
        # showed wall slots adjacent to the enemy main when the bot
        # took an unusual second-base location).
        try:
            expansions = sorted(
                self.bot.expansion_locations.keys(),
                key=lambda p: p.distance_to(self.bot.start_location))
        except Exception:
            expansions = []
        if len(expansions) < 2:
            return out
        natural = expansions[1]  # closest expansion to our main = natural
        # Sanity check: a real natural should be much closer to our
        # main than to the enemy main. Reject if it isn't.
        try:
            d_us = natural.distance_to(self.bot.start_location)
            d_en = natural.distance_to(self.bot.enemy_start_locations[0])
            if d_us > 0.85 * d_en:
                # Ambiguous candidate — skip rather than wall the wrong ramp.
                return out
        except Exception:
            pass
        md = self.map_data
        if md is None:
            return out
        try:
            regions = md.where_all(natural)
            if not regions:
                return out
            nat_region = regions[0]
            ramps = list(getattr(nat_region, "region_ramps", []) or [])
            if not ramps:
                return out
            # Pick the smallest ramp — that's the choke ramp leading
            # *into* the natural, not the larger ramp going up to the
            # main. Same heuristic as MapAnalyzer's docs.
            ramps.sort(key=lambda r: r.area)
            wall_ramp = ramps[0]
            corner = getattr(wall_ramp, "corner_walloff", None) or []
            middle = getattr(wall_ramp, "middle_walloff_depot", None)
            depot_positions: List[Point2] = []
            for c in corner:
                if isinstance(c, Point2):
                    depot_positions.append(c)
                else:
                    depot_positions.append(Point2((c[0], c[1])))
            out["depots"] = depot_positions
            if middle is not None:
                out["barracks"] = (
                    middle if isinstance(middle, Point2)
                    else Point2((middle[0], middle[1])))
        except Exception as e:
            print(f"[Geometry] natural_wall_slots failed: "
                  f"{type(e).__name__}: {e}")
        return out
