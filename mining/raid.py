"""Raid — hit the enemy's worst-guarded mineral line and leave when their
army comes.

Why. A base that loses its workers stops paying for the enemy's army;
the side that collects more wins the long game. Expert Terran games
(mining/pro_watch.py): early action that kills four or more workers
wins ~65% against ~40% without, and raiding is the one posture that wins
from every game state. Our bot had nothing of the kind: when an attack
on the enemy main was judged too risky the whole army walked home and
waited for more units.

What it does (W_RAID=1; the Strategy record's Posture.raid sets it):

  remember   every enemy unit seen (type, last position, when) and every
             enemy town hall and static defence.
  choose     a known enemy base, not the main, that is CONFIRMED
             unguarded: we have seen its whole area (town hall, mineral
             line and a ring 8 tiles out) within the last W_RAID_FRESH_S
             (45 s) and counted few enemy soldiers there: static defence
             plus army units worth at most W_RAID_GUARD_FRAC (0.4) of
             the raiding party and never more than W_RAID_GUARD_MAX (8).
             A base we have not looked at is never a target. Among the
             confirmed ones: most workers, least guard, farthest from
             the enemy main.
  look       W_RAID_LOOKOUTS (2) single Marines go on reconnaissance
             from W_RAID_LOOK_FROM (240 s): each walks, by its own safe
             path, through a known enemy base that is not confirmed
             (farthest from the enemy main first) or a likely expansion
             site nearest the enemy main, then on to the next. A human
             cannot steer lone Marines round the map while playing; a
             program can. A lookout that is shot at the place marks it
             as held. W_RAID_SCAN_LOOK=1 adds Scanner Sweeps for the
             same purpose (a scan costs a MULE's worth of energy, a
             Marine 50 minerals).
  go         by a path that keeps away from the enemy main's cliffs and
             from enemy units and static defence remembered elsewhere. A
             Scanner Sweep checks the base before the party commits.
  strike     workers first, then the town hall once no worker is left.
             With W_RAID_KILL_BASE=1 the town hall comes first and the
             party stays for it: it only leaves for an enemy force as
             big as itself (half again as big once the town hall is
             below half health).
  leave      as soon as enemy army value within W_RAID_FLEE_R (13) of the
             party reaches W_RAID_FLEE_RATIO (0.6) of the party's own, or
             the party has lost more than half its value. Leaving is a
             plain move order: it does not stop to trade. Once clear it
             picks another base if one qualifies, else goes home.

Three ways a raid starts:

  prong      (W_RAID_PRONG=1) when the main army attacks, a quarter of
             it (8 to 16 Marines and Marauders) goes to a base far from
             that fight. Expert raids work twice as often while the
             armies are fighting somewhere else.
  detach     (W_RAID_DETACH=1) while no attack is out, from W_RAID_FROM
             (300 s), W_RAID_FRAC (0.4) of the Marines and Marauders at
             home, 8 to W_RAID_MAX (16) units, go raiding.
  redirect   (W_RAID_ON_PULLOUT=1) when the cliff guard calls an attack
             on the enemy main off, the army in the field raids instead
             of walking home.

Keeping home safe:

  * a detachment only leaves if W_RAID_HOME_MIN (10) army units stay,
    no rush is expected (defense.py threat level) and nothing hostile
    is near our bases;
  * if enemy ground army worth W_RAID_HOME_ALARM (4) or more shows up
    near our bases, every raid is called home at once;
  * the main attack launching ends the raid; the raiders rejoin it.

Game-log rows: kind `raid`, with `what` = launch | scan | arrive |
retarget | flee | end.
"""

from __future__ import annotations

import math
import os
from typing import Dict, List, Optional, Tuple

import numpy as np
from sc2.ids.ability_id import AbilityId
from sc2.ids.unit_typeid import UnitTypeId
from sc2.position import Point2

from . import intel
from . import micro_data as md

IDLE, TRAVEL, STRIKE, FLEE = "idle", "travel", "strike", "flee"

_TOWNHALL = frozenset({"COMMANDCENTER", "ORBITALCOMMAND", "PLANETARYFORTRESS",
                       "NEXUS", "HATCHERY", "LAIR", "HIVE"})
# static defence that shoots ground units, and what it is worth as guard
_STATIC = {"PHOTONCANNON": 3.0, "SPINECRAWLER": 3.0, "BUNKER": 6.0,
           "PLANETARYFORTRESS": 8.0, "SHIELDBATTERY": 1.0}
_WORKERS = frozenset({"SCV", "PROBE", "DRONE", "MULE"})
_PARTY_TYPES = {UnitTypeId.MARINE, UnitTypeId.MARAUDER}


def _f(name: str, default: str) -> float:
    return float(os.environ.get(name, default))


def _on(name: str, default: str = "0") -> bool:
    return os.environ.get(name, default) == "1"


def enabled() -> bool:
    return _on("W_RAID")


class Raid:
    """One per game. `update(my_army)` early in the step (decides, returns
    the raiders' tags), `act()` late (orders, so they are the last ones
    a raider gets)."""

    def __init__(self, bot):
        self.bot = bot
        self.state = IDLE
        self.mode = ""                       # detach | redirect
        self.tags: set = set()
        self.target: Optional[Point2] = None     # enemy base position
        self.strike_pt: Optional[Point2] = None  # its mineral line
        self.target_kind = "base"            # base | seek
        self.launch_value = 0.0
        self.launch_t = 0.0
        self.n_launch = 0
        self.workers_killed = 0
        self.kills = 0
        self.lost = 0
        self.flee_why = ""
        self._flee_t = 0.0
        self._end_t = -1e9
        self._order_t = -1e9
        self._scanned: Dict[Tuple[int, int], float] = {}
        self._avoid: Dict[Tuple[int, int], float] = {}   # base -> until t
        self._seen_site: Dict[Tuple[int, int], float] = {}
        self._wp: Optional[Point2] = None
        self._wp_t = -1e9
        self._wp_goal: Optional[Point2] = None
        self._pending_redirect: Optional[str] = None
        self._danger = None
        self._danger_tried = False
        self._last_no_worker_t = -1e9
        self._flee_home = False
        self._look_t = -1e9
        self._confirm_t = -1e9
        self._pt_t: Dict[Tuple[int, int, int], float] = {}
        # lookout Marines: tag -> {pos, kind, stops, i, t0, xy, wp, wp_t}
        self.lookouts: Dict[int, dict] = {}
        self._lookout_t = -1e9
        self._lookout_recruit_t = -1e9
        self.lookout_stats = {"sent": 0, "died": 0, "looked": 0,
                              "chased": 0, "chaser_value": 0.0}
        self._area: Dict[Tuple[int, int], List[Point2]] = {}
        self._redirect_until = -1e9
        self._near = 0.0
        # tag -> [name, x, y, t, is_worker]
        self.seen: Dict[int, list] = {}
        self.n_raids = 0
        self.bases_killed = 0
        # Widow Mines sent to the enemy's likely next bases
        self._mine_spot: Dict[int, Point2] = {}
        self._mine_wp: Dict[int, tuple] = {}
        self._mine_planted: Dict[int, Point2] = {}
        self.mines_made = 0
        self.mine_kills = 0
        self._mine_t = -1e9
        self._th_was_alive = False

    # ── helpers ──────────────────────────────────────────────────────
    @property
    def active(self) -> bool:
        return self.state != IDLE

    def _log(self, what: str, **kw) -> None:
        gl = getattr(self.bot, "game_log", None)
        if gl is None:
            return
        try:
            row = {"kind": "raid", "t": round(float(self.bot.time), 1),
                   "what": what}
            row.update(kw)
            gl._write(row)
        except Exception:
            pass

    @staticmethod
    def _xy(p) -> Optional[List[float]]:
        return None if p is None else [round(float(p.x), 1),
                                       round(float(p.y), 1)]

    @staticmethod
    def _key(p) -> Tuple[int, int]:
        return (int(round(p.x)), int(round(p.y)))

    def _val(self, name: str) -> float:
        return float(getattr(self.bot, "_UNIT_VALUE", {}).get(name, 1))

    def _party(self):
        return self.bot.units.tags_in(self.tags)

    def _value(self, units) -> float:
        return sum(self._val(u.type_id.name) for u in units)

    @staticmethod
    def _center(units) -> Point2:
        n = max(1, len(units))
        return Point2((sum(u.position.x for u in units) / n,
                       sum(u.position.y for u in units) / n))

    def _body(self, units, ref: Point2) -> Point2:
        us = sorted(units, key=lambda u: u.distance_to(ref))
        return self._center(us[:max(3, int(len(us) * 0.6))])

    # ── memory of the enemy ──────────────────────────────────────────
    def _remember(self) -> None:
        bot = self.bot
        now = float(bot.time)
        for e in bot.enemy_units:
            n = e.type_id.name
            self.seen[e.tag] = [n, float(e.position.x), float(e.position.y),
                                now, n in _WORKERS]
        dead = getattr(bot.state, "dead_units", None) or ()
        for tag in dead:
            rec = self.seen.pop(tag, None)
            lk = self.lookouts.pop(tag, None)
            if lk is not None:
                self.lookout_stats["died"] += 1
                xy = lk.get("xy")
                near = (xy is not None and math.hypot(
                    xy[0] - lk["pos"].x, xy[1] - lk["pos"].y) < 18)
                if near:
                    self._avoid[self._key(lk["pos"])] = now + _f(
                        "W_RAID_AVOID_S", "75")
                self._log("lookout", event="lost", target=self._xy(lk["pos"]),
                          at_target=bool(near))
                continue
            if tag in self._mine_spot or tag in self._mine_planted:
                spot = self._mine_planted.pop(tag, None)
                self._mine_spot.pop(tag, None)
                self._log("mine", event="lost", planted=spot is not None)
                continue
            if rec is not None and self._mine_planted and any(
                    math.hypot(rec[1] - q.x, rec[2] - q.y) < 7
                    for q in self._mine_planted.values()):
                self.mine_kills += 1
                self._log("mine", event="kill", victim=rec[0],
                          worker=bool(rec[4]))
            if tag in self.tags:
                self.tags.discard(tag)
                self.lost += 1
            elif rec is not None and self.active and self.target is not None:
                if math.hypot(rec[1] - self.target.x,
                              rec[2] - self.target.y) < 18:
                    if rec[4]:
                        self.workers_killed += 1
                    elif md.is_combat(rec[0]):
                        self.kills += 1
        if int(now) % 10 == 0 and int(now) != getattr(self, "_gc_t", -1):
            self._gc_t = int(now)
            for tag in [t for t, r in self.seen.items() if now - r[3] > 240]:
                del self.seen[tag]
        if now - self._confirm_t >= 0.5:
            self._confirm_t = now
            spots = list(bot.expansion_locations_list) + [
                s.position for s in bot.enemy_structures
                if s.type_id.name in _TOWNHALL]
            hold = _f("W_RAID_AREA_HOLD_S", "8")
            for p in spots:
                key = self._key(p)
                pts = self._area_points(p)
                ok = True
                for i, q in enumerate(pts):
                    if bot.is_visible(q):
                        self._pt_t[(key[0], key[1], i)] = now
                    elif now - self._pt_t.get((key[0], key[1], i), -1e9) > hold:
                        ok = False
                if ok:
                    self._seen_site[key] = now

    def _area_points(self, pos: Point2) -> List[Point2]:
        """The base area: the town hall spot, the mineral line and a
        ring W_RAID_AREA_R (8) out, on the base's own level (a scan
        sees up cliffs, a unit does not)."""
        key = self._key(pos)
        pts = self._area.get(key)
        if pts is not None:
            return pts
        bot = self.bot
        r = _f("W_RAID_AREA_R", "7")
        w, h = bot.game_info.map_size
        try:
            z0 = float(bot.get_terrain_z_height(pos))
        except Exception:
            z0 = None
        pts = [pos, self._mineral_line(pos)]
        for k in range(8):
            a = k * math.pi / 4
            q = Point2((pos.x + r * math.cos(a), pos.y + r * math.sin(a)))
            if not (2 <= q.x < w - 2 and 2 <= q.y < h - 2):
                continue
            try:
                if z0 is not None and abs(
                        float(bot.get_terrain_z_height(q)) - z0) > 1.0:
                    continue
            except Exception:
                continue
            pts.append(q)
        self._area[key] = pts
        return pts

    def _area_visible(self, pos: Point2) -> bool:
        bot = self.bot
        return all(bot.is_visible(q) for q in self._area_points(pos))

    def confirmed(self, pos: Point2) -> bool:
        """We have seen this base's whole area in the last
        W_RAID_FRESH_S (45 s). Only then does a small guard count as
        "unguarded" (user's rule, Nov 2026: unguarded means you have
        seen the whole area of the base and confirmed there are few
        enemy soldiers there)."""
        return (float(self.bot.time) - self._seen_site.get(
            self._key(pos), -1e9) <= _f("W_RAID_FRESH_S", "45"))

    def _guard_at(self, pos: Point2, radius: float = 14.0,
                  max_age: Optional[float] = None) -> float:
        """Enemy value that would fight for `pos`: static defence there
        plus army units last seen there recently."""
        bot = self.bot
        now = float(bot.time)
        max_age = _f("W_RAID_MEMORY_S", "60") if max_age is None else max_age
        g = 0.0
        for s in bot.enemy_structures:
            v = _STATIC.get(s.type_id.name)
            if v and s.distance_to(pos) <= 11:
                g += v
        for n, x, y, t, is_worker in self.seen.values():
            if is_worker or not md.is_combat(n) or now - t > max_age:
                continue
            if math.hypot(x - pos.x, y - pos.y) <= radius:
                g += self._val(n)
        return g

    def _workers_at(self, pos: Point2) -> Optional[int]:
        """Workers last seen at the base; None if we never looked."""
        now = float(self.bot.time)
        n = sum(1 for nm, x, y, t, w in self.seen.values()
                if w and now - t <= 240
                and math.hypot(x - pos.x, y - pos.y) <= 11)
        if n == 0 and self._key(pos) not in self._seen_site:
            return None
        return n

    def _mineral_line(self, pos: Point2) -> Point2:
        try:
            mfs = self.bot.mineral_field.closer_than(11, pos)
            if mfs.exists:
                return pos.towards(mfs.center, 3.5)
        except Exception:
            pass
        return pos

    def bases(self) -> List[dict]:
        """Known enemy bases with what we believe about each."""
        bot = self.bot
        main = bot.enemy_start_locations[0]
        out = []
        for s in bot.enemy_structures:
            if s.type_id.name not in _TOWNHALL:
                continue
            p = s.position
            w = self._workers_at(p)
            out.append({
                "pos": p, "main": p.distance_to(main) < 10,
                "guard": self._guard_at(p),
                "confirmed": self.confirmed(p),
                "workers": w, "d_main": float(p.distance_to(main)),
            })
        return out

    def _pick(self, party_value: float, frm: Point2):
        """(position, kind, info) of the best target, or None."""
        bot = self.bot
        now = float(bot.time)
        limit = self._guard_limit(party_value)
        best, best_score, best_info = None, -1e9, None
        known_exp = False
        army_at = self._enemy_army_center()
        for b in self.bases():
            if b["main"] and not _on("W_RAID_MAIN"):
                continue
            known_exp = True
            if self._avoid.get(self._key(b["pos"]), -1e9) > now:
                continue
            if not b["confirmed"]:
                continue                 # not looked at: not a target
            if b["guard"] > limit:
                continue
            workers = 10 if b["workers"] is None else b["workers"]
            score = (workers - 2.0 * b["guard"] + 0.10 * b["d_main"]
                     - 0.04 * float(b["pos"].distance_to(frm)))
            if b["d_main"] < _f("W_RAID_NATURAL_D", "32"):
                score -= _f("W_RAID_NATURAL_PENALTY", "12")   # the natural
            if army_at is not None:
                # hit where their soldiers are not
                score += 0.12 * min(60.0, float(
                    b["pos"].distance_to(army_at)))
            if score > best_score:
                best, best_score = b["pos"], score
                best_info = {"guard": round(b["guard"], 1),
                             "workers": b["workers"],
                             "score": round(score, 1)}
        if best is not None:
            return best, "base", best_info
        if known_exp or not _on("W_RAID_SEEK", "0"):
            return None
        # Nothing known beyond the main: go and look at the likely sites.
        main = bot.enemy_start_locations[0]
        ours = [th.position for th in bot.townhalls] or [bot.start_location]
        sites = sorted(bot.expansion_locations_list,
                       key=lambda p: p.distance_to(main))
        for p in sites[1:int(_f("W_RAID_SEEK_SITES", "4")) + 1]:
            if min(p.distance_to(o) for o in ours) < 20:
                continue
            if now - self._seen_site.get(self._key(p), -1e9) < 120:
                continue                     # looked recently: empty
            if self._avoid.get(self._key(p), -1e9) > now:
                continue
            g = self._guard_at(p)
            if g > limit:
                continue
            return p, "seek", {"guard": round(g, 1), "workers": None}
        return None

    def _enemy_army_center(self) -> Optional[Point2]:
        """Where the enemy's soldiers were seen in the last 30 s."""
        now = float(self.bot.time)
        sx = sy = sw = 0.0
        for n, x, y, t, is_worker in self.seen.values():
            if is_worker or not md.is_combat(n) or now - t > 30:
                continue
            v = self._val(n)
            sx += x * v
            sy += y * v
            sw += v
        if sw < 4:
            return None
        return Point2((sx / sw, sy / sw))

    def _guard_limit(self, party_value: float) -> float:
        """"Few enemy soldiers": at most W_RAID_GUARD_FRAC (0.4) of the
        party's value and never more than W_RAID_GUARD_MAX (8)."""
        return min(_f("W_RAID_GUARD_FRAC", "0.4") * party_value,
                   _f("W_RAID_GUARD_MAX", "8"))

    def _look(self, party_value: float) -> None:
        """Nothing is confirmed unguarded: spend a Scanner Sweep (13
        tiles, covers a whole base) on the most promising place we have
        not looked at. Known bases first, the one farthest from the
        enemy main first; then the likely expansion sites nearest the
        enemy main, to find bases we do not know of."""
        bot = self.bot
        now = float(bot.time)
        # Lookout Marines do the looking by default (50 minerals each
        # against a MULE's worth of energy per scan). W_RAID_SCAN_LOOK=1
        # adds scans; forced with no lookouts.
        if not (_on("W_RAID_SCAN_LOOK") or _f("W_RAID_LOOKOUTS", "3") <= 0):
            return
        if now - self._look_t < _f("W_RAID_LOOK_S", "30"):
            return
        limit = self._guard_limit(party_value)
        cands = [b for b in self.bases()
                 if not b["main"] and not b["confirmed"]
                 and b["guard"] <= limit
                 and self._avoid.get(self._key(b["pos"]), -1e9) <= now]
        pos = None
        if cands:
            pos = max(cands, key=lambda b: b["d_main"])["pos"]
        else:
            main = bot.enemy_start_locations[0]
            ours = [th.position for th in bot.townhalls] or [
                bot.start_location]
            known = [b["pos"] for b in self.bases()]
            sites = sorted(bot.expansion_locations_list,
                           key=lambda p: p.distance_to(main))
            for p in sites[1:int(_f("W_RAID_LOOK_SITES", "5")) + 1]:
                if min(p.distance_to(o) for o in ours) < 20:
                    continue
                if any(p.distance_to(k) < 6 for k in known):
                    continue
                if now - self._seen_site.get(self._key(p), -1e9) < 150:
                    continue
                pos = p
                break
        if pos is None:
            return
        if intel.scan(bot, pos, "raid_look"):
            self._look_t = now
            self._log("scan", target=self._xy(pos), why="look")

    # ── path ─────────────────────────────────────────────────────────
    def _cliff_danger(self):
        if self._danger_tried:
            return self._danger
        self._danger_tried = True
        try:
            from . import approach as approach_mod
            ap = getattr(self.bot, "_approach", None)
            if ap is None:
                ap = approach_mod.Approach(self.bot)
            ap._init()
            self._danger = ap.danger
        except Exception as e:
            print(f"[RAID] no cliff map: {type(e).__name__}: {e}")
        return self._danger

    def _waypoint(self, frm: Point2, goal: Point2) -> Point2:
        now = float(self.bot.time)
        if (self._wp is not None and now - self._wp_t < 1.5
                and self._wp_goal is not None
                and self._wp_goal.distance_to(goal) < 1.0):
            return self._wp
        wp = self._compute_wp(frm, goal)
        self._wp, self._wp_t, self._wp_goal = wp, now, goal
        return wp

    def _compute_wp(self, frm: Point2, goal: Point2) -> Point2:
        """Next point ~12 tiles along a path that keeps off the enemy
        main's cliffs and away from enemy units and static defence
        remembered anywhere but at the goal."""
        bot = self.bot
        now = float(bot.time)
        wp = goal
        geo = getattr(bot, "geometry", None)
        mdata = geo.map_data if geo is not None else None
        if mdata is not None:
            try:
                grid = mdata.get_pyastar_grid().copy()
                danger = self._cliff_danger()
                if danger is not None:
                    dz = danger.T if grid.shape == danger.T.shape else danger
                    grid[dz & (grid < np.inf)] += _f("W_CLIFF_COST", "40")
                keep_r = 14.0
                for s in bot.enemy_structures:
                    if (s.type_id.name in _STATIC
                            and s.distance_to(goal) > keep_r):
                        grid = mdata.add_cost(position=s.position, radius=9,
                                              grid=grid, weight=40)
                for n, x, y, t, is_worker in self.seen.values():
                    if is_worker or not md.is_combat(n) or now - t > 45:
                        continue
                    if math.hypot(x - goal.x, y - goal.y) <= keep_r:
                        continue
                    grid = mdata.add_cost(position=(x, y), radius=9,
                                          grid=grid, weight=20)
                p = mdata.pathfind(start=frm, goal=goal, grid=grid)
                if p and len(p) >= 2:
                    q = p[min(int(_f("W_RAID_PATH_AHEAD", "12")), len(p) - 1)]
                    wp = q if isinstance(q, Point2) else Point2(
                        (float(q[0]), float(q[1])))
            except Exception as e:
                if not getattr(self, "_warned", False):
                    self._warned = True
                    print(f"[RAID] pathfind failed: {type(e).__name__}: {e}")
        return wp

    # ── Widow Mines at the enemy's next bases ────────────────────────
    def _mines_step(self) -> None:
        """W_RAID_MINES=n: keep n Widow Mines burrowed on the mineral
        lines of the expansion sites the enemy is likely to take next
        (user's idea, Nov 2026). A burrowed mine is invisible without
        detection, sees 7 tiles, and its missile kills the first workers
        to arrive. Expert Terran raids where a Widow Mine did the
        killing: 4.2 workers per incident for 1.3 mines lost."""
        want = int(_f("W_RAID_MINES", "0"))
        if want <= 0:
            return
        bot = self.bot
        now = float(bot.time)
        if now < _f("W_RAID_MINES_FROM", "270") or now - self._mine_t < 0.7:
            return
        self._mine_t = now
        walking = bot.units(UnitTypeId.WIDOWMINE)
        down = bot.units(UnitTypeId.WIDOWMINEBURROWED)
        total = (walking.amount + down.amount
                 + bot.already_pending(UnitTypeId.WIDOWMINE))
        dfn = getattr(bot, "defense", None)
        if (total < want
                and self.mines_made < int(_f("W_RAID_MINES_TOTAL", "8"))
                and not (dfn is not None and dfn.level >= 2)):
            for fac in bot.structures(UnitTypeId.FACTORY).ready.idle:
                if (bot.can_afford(UnitTypeId.WIDOWMINE)
                        and bot.supply_left >= 2):
                    fac.train(UnitTypeId.WIDOWMINE)
                    self.mines_made += 1
                    break
        for m in down:
            if m.tag not in self._mine_planted:
                self._mine_planted[m.tag] = m.position
                self._log("mine", event="planted", xy=self._xy(m.position))
        taken = {self._key(p) for p in self._mine_spot.values()}
        for m in walking:
            spot = self._mine_spot.get(m.tag)
            if spot is None:
                spot = self._next_mine_spot(taken)
                if spot is None:
                    continue
                self._mine_spot[m.tag] = spot
                taken.add(self._key(spot))
                self._log("mine", event="sent", xy=self._xy(spot))
            if m.distance_to(spot) < 1.5:
                m(AbilityId.BURROWDOWN_WIDOWMINE)
                continue
            wp, t = self._mine_wp.get(m.tag, (None, -1e9))
            if wp is None or now - t > 1.5:
                wp = self._compute_wp(m.position, spot)
                self._mine_wp[m.tag] = (wp, now)
            m.move(wp)

    def _next_mine_spot(self, taken: set) -> Optional[Point2]:
        """Mineral line of the untaken expansion site nearest the enemy
        main that has no mine yet."""
        bot = self.bot
        main = bot.enemy_start_locations[0]
        ours = [th.position for th in bot.townhalls] or [bot.start_location]
        known = [b["pos"] for b in self.bases()]
        sites = sorted(bot.expansion_locations_list,
                       key=lambda p: p.distance_to(main))
        for p in sites[1:int(_f("W_RAID_MINE_SITES", "7")) + 1]:
            if min(p.distance_to(o) for o in ours) < 25:
                continue
            if any(p.distance_to(k) < 6 for k in known):
                continue                       # already a base
            spot = self._mineral_line(p)
            if self._key(spot) in taken:
                continue
            return spot
        return None

    # ── lookouts: single Marines on reconnaissance ───────────────────
    def _look_targets(self, exclude: set) -> List[Tuple[Point2, str]]:
        """Places worth a look, best first: known enemy bases that are
        not confirmed (farthest from the enemy main first), then the
        likely expansion sites nearest the enemy main not seen lately."""
        bot = self.bot
        now = float(bot.time)
        out: List[Tuple[Point2, str]] = []
        known = self.bases()
        nat_d = _f("W_RAID_NATURAL_D", "32")
        for b in sorted(known, key=lambda b: -b["d_main"]):
            k = self._key(b["pos"])
            if b["main"] or b["confirmed"] or k in exclude:
                continue
            if b["d_main"] < nat_d and not _on("W_RAID_LOOK_NATURAL"):
                continue
            if self._avoid.get(k, -1e9) > now:
                continue
            out.append((b["pos"], "base"))
        main = bot.enemy_start_locations[0]
        ours = [th.position for th in bot.townhalls] or [bot.start_location]
        sites = sorted(bot.expansion_locations_list,
                       key=lambda p: p.distance_to(main))
        for p in sites[1:int(_f("W_RAID_LOOK_SITES", "6")) + 1]:
            k = self._key(p)
            if k in exclude or min(p.distance_to(o) for o in ours) < 20:
                continue
            if p.distance_to(main) < nat_d and not _on("W_RAID_LOOK_NATURAL"):
                continue
            if any(p.distance_to(b["pos"]) < 6 for b in known):
                continue
            if now - self._seen_site.get(k, -1e9) < _f(
                    "W_RAID_SITE_RELOOK_S", "100"):
                continue
            if self._avoid.get(k, -1e9) > now:
                continue
            out.append((p, "site"))
        return out

    def _assign(self, lk: dict, pos: Point2, kind: str) -> None:
        """Route through a base: in from the open side, then to the
        mineral line, so a 9-tile sight sweeps the whole area."""
        line = self._mineral_line(pos)
        front = pos.towards(line, -6.0) if line != pos else pos
        lk.update(pos=pos, kind=kind, stops=[front, line], i=0,
                  t0=float(self.bot.time), wp=None, home=False,
                  tries=0, evade_until=-1e9)

    def _manage_lookouts(self, my_army) -> None:
        bot = self.bot
        now = float(bot.time)
        if now - self._lookout_t < 1.0:
            return
        self._lookout_t = now
        want = int(_f("W_RAID_LOOKOUTS", "3"))
        home = self._home_point()
        for tag, lk in list(self.lookouts.items()):
            u = bot.units.find_by_tag(tag)
            if u is None:                      # e.g. loaded into a bunker
                self.lookouts.pop(tag, None)
                continue
            lk["xy"] = (float(u.position.x), float(u.position.y))
            if lk.get("home"):
                if u.distance_to(home) < 20 or want <= 0:
                    self.lookouts.pop(tag, None)
                continue
            key = self._key(lk["pos"])
            looked = now - self._seen_site.get(key, -1e9) <= 2.0
            # Soldiers sent after a lone Marine are soldiers not standing
            # at another base (user, Nov 2026: with three spies out the
            # enemy must split three ways). So a chased lookout does not
            # give the place up: it steps back along its safe path while
            # anything is within W_RAID_TEASE_R (10), and walks in again
            # once they turn away, up to W_RAID_TEASE_TRIES (4) times.
            chase = sum(
                self._val(e.type_id.name) for e in bot.enemy_units
                if e.type_id.name not in _WORKERS
                and md.is_combat(e.type_id.name)
                and e.distance_to(u) <= _f("W_RAID_TEASE_R", "10"))
            chase += sum(v for st in bot.enemy_structures
                         for v in [_STATIC.get(st.type_id.name)]
                         if v and st.is_ready and st.distance_to(u) <= 8)
            if chase >= 1:
                if now >= lk.get("evade_until", -1e9):
                    lk["tries"] = lk.get("tries", 0) + 1
                    self.lookout_stats["chased"] += 1
                    self.lookout_stats["chaser_value"] += chase
                    self._log("lookout", event="chased",
                              target=self._xy(lk["pos"]),
                              by=round(chase, 1), tries=lk["tries"])
                lk["evade_until"] = now + _f("W_RAID_TEASE_BACK_S", "4")
                lk["wp"] = None
            evading = now < lk.get("evade_until", -1e9)
            danger = lk.get("tries", 0) > int(_f("W_RAID_TEASE_TRIES", "4"))
            if evading and not danger:
                lk["i"] = 0               # come in again afterwards
                continue
            if lk["i"] < len(lk["stops"]) and u.distance_to(
                    lk["stops"][lk["i"]]) < 2.5:
                lk["i"] += 1
            walked = lk["i"] >= len(lk["stops"])
            stale = now - lk["t0"] > _f("W_RAID_LOOK_MAX_S", "150")
            if not (looked or danger or walked or stale):
                continue
            if looked:
                self.lookout_stats["looked"] += 1
                self._log("lookout", event="saw", target=self._xy(lk["pos"]),
                          target_kind=lk["kind"],
                          guard=round(self._guard_at(lk["pos"]), 1),
                          workers=self._workers_at(lk["pos"]),
                          base=any(s.type_id.name in _TOWNHALL
                                   and s.distance_to(lk["pos"]) < 8
                                   for s in bot.enemy_structures))
            exclude = {self._key(o["pos"]) for o in self.lookouts.values()}
            nxt = self._look_targets(exclude)
            if nxt and want > 0:
                self._assign(lk, *nxt[0])
            else:
                lk["home"] = True
                lk["wp"] = None
        # recruit
        if (len(self.lookouts) >= want
                or now < _f("W_RAID_LOOK_FROM", "240")
                or now - self._lookout_recruit_t < _f(
                    "W_RAID_LOOK_RECRUIT_S", "15")):
            return
        dfn = getattr(bot, "defense", None)
        if (dfn is not None and dfn.level >= 2) or self._home_threat() > 0:
            return
        exclude = {self._key(o["pos"]) for o in self.lookouts.values()}
        nxt = self._look_targets(exclude)
        if not nxt:
            return
        anchors = [th.position for th in bot.townhalls] or [
            bot.start_location]
        pool = [u for u in my_army
                if u.type_id == UnitTypeId.MARINE
                and u.tag not in self.tags and u.tag not in self.lookouts
                and min(u.distance_to(a) for a in anchors) <= 35]
        if len(pool) < int(_f("W_RAID_LOOK_MIN_ARMY", "8")):
            return
        pos, kind = nxt[0]
        u = min(pool, key=lambda m: m.distance_to(pos))
        lk: dict = {}
        self._assign(lk, pos, kind)
        self.lookouts[u.tag] = lk
        self._lookout_recruit_t = now
        self.lookout_stats["sent"] += 1
        self._log("lookout", event="sent", target=self._xy(pos),
                  target_kind=kind)

    def _lookout_orders(self, due: bool) -> None:
        bot = self.bot
        now = float(bot.time)
        for tag, lk in self.lookouts.items():
            u = bot.units.find_by_tag(tag)
            if u is None:
                continue
            if lk.get("home") or now < lk.get("evade_until", -1e9):
                goal = self._home_point()      # step back the safe way
            else:
                goal = lk["stops"][min(lk["i"], len(lk["stops"]) - 1)]
            if lk.get("wp") is None or now - lk.get("wp_t", -1e9) > 1.5:
                lk["wp"] = self._compute_wp(u.position, goal)
                lk["wp_t"] = now
            if due or u.is_idle:
                u.move(lk["wp"])

    # ── home safety ──────────────────────────────────────────────────
    def _home_threat(self) -> float:
        bot = self.bot
        dfn = getattr(bot, "defense", None)
        if dfn is not None and dfn.top is not None:
            return float(dfn.theirs)
        anchors = [th.position for th in bot.townhalls] or [
            bot.start_location]
        v = 0.0
        for e in bot.enemy_units:
            n = e.type_id.name
            if e.is_flying or not md.is_combat(n):
                continue
            if min(e.distance_to(a) for a in anchors) <= 28:
                v += self._val(n)
        return v

    def _home_point(self) -> Point2:
        bot = self.bot
        ths = sorted(bot.townhalls.ready,
                     key=lambda th: th.distance_to(bot.start_location))
        if len(ths) >= 2:
            return ths[1].position.towards(bot.start_location, 4)
        return bot.start_location

    # ── starting and ending ──────────────────────────────────────────
    def request_redirect(self, why: str) -> None:
        """An attack on the enemy main was just called off: next step,
        send the army that is out there raiding instead of home."""
        if enabled() and _on("W_RAID_ON_PULLOUT", "1") and not self.active:
            self._pending_redirect = why
            self._redirect_until = float(self.bot.time) + _f(
                "W_RAID_REDIRECT_WAIT_S", "8")

    def _start(self, units, mode: str, why: str) -> bool:
        units = list(units)
        if len(units) < int(_f("W_RAID_MIN", "8")):
            return False
        value = self._value(units)
        frm = self._center(units)
        pick = self._pick(value, frm)
        if pick is None:
            return False
        pos, kind, info = pick
        self.state, self.mode = TRAVEL, mode
        self.tags = {u.tag for u in units}
        self.target, self.target_kind = pos, kind
        self.strike_pt = self._mineral_line(pos)
        self.launch_value, self.n_launch = value, len(units)
        self.launch_t = float(self.bot.time)
        self.workers_killed = self.kills = self.lost = 0
        self.flee_why = ""
        self._wp = None
        self._last_no_worker_t = -1e9
        self.n_raids += 1
        print(f"[RAID] t={self.bot.time:.0f}s {mode} raid ({why}): "
              f"{len(units)} units -> {kind} at ({pos.x:.0f},{pos.y:.0f}) "
              f"{info}")
        self._log("launch", mode=mode, why=why, n=len(units),
                  value=round(value, 1), target=self._xy(pos),
                  target_kind=kind, **(info or {}))
        return True

    def _end(self, why: str) -> None:
        if self.state == IDLE:
            return
        bot = self.bot
        left = self._party()
        print(f"[RAID] t={bot.time:.0f}s raid over ({why}): workers killed "
              f"{self.workers_killed}, army killed {self.kills}, lost "
              f"{self.lost} of {self.n_launch}")
        self._log("end", why=why, workers_killed=self.workers_killed,
                  kills=self.kills, lost=self.lost, n_launch=self.n_launch,
                  survivors=int(left.amount),
                  dur=round(float(bot.time) - self.launch_t, 1),
                  lookouts=dict(self.lookout_stats))
        self.state = IDLE
        self.tags = set()
        self.target = None
        self._end_t = float(bot.time)

    def cancel(self, why: str) -> None:
        """The main attack is going out: raiders rejoin the army."""
        if self.active:
            self._end(why)

    def _try_detach(self, my_army) -> None:
        bot = self.bot
        now = float(bot.time)
        if not _on("W_RAID_DETACH", "1"):
            return
        if now < _f("W_RAID_FROM", "300"):
            return
        if now - self._end_t < _f("W_RAID_COOLDOWN_S", "45"):
            return
        if getattr(bot, "attack_launched", False):
            return
        dfn = getattr(bot, "defense", None)
        if dfn is not None and dfn.level >= 2:
            return                            # a rush is expected
        if self._home_threat() > 0:
            return
        anchors = [th.position for th in bot.townhalls] or [
            bot.start_location]
        home = [u for u in my_army
                if min(u.distance_to(a) for a in anchors) <= 35]
        if len(home) < int(_f("W_RAID_MIN_ARMY", "20")):
            return
        pool = [u for u in home if u.type_id in _PARTY_TYPES
                and u.tag not in self.lookouts]
        n = int(len(home) * _f("W_RAID_FRAC", "0.4"))
        n = max(int(_f("W_RAID_MIN", "8")), min(int(_f("W_RAID_MAX", "16")), n))
        n = min(n, len(pool), len(home) - int(_f("W_RAID_HOME_MIN", "10")))
        if n < int(_f("W_RAID_MIN", "8")):
            return
        enemy_main = bot.enemy_start_locations[0]
        pool.sort(key=lambda u: u.distance_to(enemy_main))
        if not self._start(pool[:n], "detach", "gate closed"):
            self._look(self._value(pool[:n]))

    def _try_prong(self, my_army) -> None:
        """The main army is attacking: send a second party at a base far
        from that fight (W_RAID_PRONG=1).

        Expert replays (mining/pro_raids.py, 23,759 small raids on
        secondary bases): a raid kills 6+ workers or the town hall in
        15% of cases when nothing else is happening on the map, 23% with
        some fighting elsewhere and 35% with a big fight elsewhere. The
        natural is the worst target (15%), a fourth or later base the
        best (34%)."""
        bot = self.bot
        now = float(bot.time)
        if not _on("W_RAID_PRONG", "1"):
            return
        if now - self._end_t < _f("W_RAID_COOLDOWN_S", "45"):
            return
        if self._home_threat() > 0:
            return
        pool = [u for u in my_army if u.type_id in _PARTY_TYPES
                and u.tag not in self.lookouts]
        if len(my_army) < int(_f("W_RAID_PRONG_MIN_ARMY", "24")):
            return
        n = int(len(my_army) * _f("W_RAID_PRONG_FRAC", "0.25"))
        n = max(int(_f("W_RAID_MIN", "8")), min(int(_f("W_RAID_MAX", "16")), n))
        n = min(n, len(pool))
        if n < int(_f("W_RAID_MIN", "8")):
            return
        # the units that are farthest back: they have the shortest way
        # round and are the last the main fight would miss
        enemy_main = bot.enemy_start_locations[0]
        pool.sort(key=lambda u: -u.distance_to(enemy_main))
        self._start(pool[:n], "prong", "main army attacking")

    # ── per step: decide ─────────────────────────────────────────────
    def update(self, my_army) -> set:
        """Returns the tags of units that are raiding this step."""
        # the memory of enemy units is kept whether or not raids are on
        # (the "no bio into tanks" rule in macro_bot reads it)
        self._remember()
        if not enabled():
            if self.active:
                self._end("switched off")
            self.lookouts.clear()
            return set()
        bot = self.bot
        now = float(bot.time)
        self._manage_lookouts(my_army)
        try:
            self._mines_step()
        except Exception as e:
            if not getattr(self, "_mine_warned", False):
                self._mine_warned = True
                print(f"[RAID] mines raised {type(e).__name__}: {e}")

        if self.state == IDLE:
            why = self._pending_redirect
            if why:
                field = [u for u in my_army
                         if u.distance_to(bot.start_location) > 45
                         and not u.is_flying
                         and u.tag not in self.lookouts]
                if self._start(field, "redirect", why):
                    self._pending_redirect = None
                elif now > self._redirect_until:
                    self._pending_redirect = None
                    self._log("launch", mode="redirect", why=why, n=len(field),
                              target=None)
                else:
                    self._look(self._value(field))
            elif now - getattr(self, "_detach_check_t", -1e9) >= 2.0:
                self._detach_check_t = now
                if getattr(bot, "attack_launched", False):
                    self._try_prong(my_army)
                else:
                    self._try_detach(my_army)
            return set(self.tags) | set(self.lookouts)

        party = self._party()
        if not party.exists:
            self._end("party dead")
            return set(self.lookouts)
        if (getattr(bot, "attack_launched", False)
                and not _on("W_RAID_PRONG", "1")):
            self.cancel("main attack launched")
            return set(self.lookouts)

        # home comes first
        if (self.state != FLEE
                and self._home_threat() >= _f("W_RAID_HOME_ALARM", "4")):
            self._flee("home attacked", go_home=True)

        value = self._value(party)
        c = self._body(party, self.strike_pt or self._home_point())
        flee_r = _f("W_RAID_FLEE_R", "15")
        near = 0.0
        for e in bot.enemy_units:
            n = e.type_id.name
            if n in _WORKERS or not md.is_combat(n):
                continue
            if e.distance_to(c) <= flee_r:
                near += self._val(n)
        for s in bot.enemy_structures:
            v = _STATIC.get(s.type_id.name)
            if v and s.is_ready and s.distance_to(c) <= 9:
                near += v
        self._near = near

        if self.state in (TRAVEL, STRIKE):
            flee_ratio = _f("W_RAID_FLEE_RATIO", "0.6")
            loss_frac = (_f("W_RAID_LOSS_FRAC", "0.75")
                         if self.mode == "detach"
                         else _f("W_RAID_LOSS_FRAC_ARMY", "0.6"))
            if _on("W_RAID_KILL_BASE") and self.state == STRIKE:
                # Stay to kill the base (W_RAID_KILL_BASE=1): killed
                # workers are replaced within a minute, a dead town hall
                # costs 400 minerals, ~100 s and every worker's mining
                # there. So once at the mineral line the party only
                # leaves for a force as big as itself, and for nothing
                # short of half again its size once the town hall is
                # below half health.
                flee_ratio = _f("W_RAID_KILL_FLEE_RATIO", "1.0")
                loss_frac = _f("W_RAID_KILL_LOSS_FRAC", "0.5")
                th = self._town_hall()
                if th is not None:
                    hp = (th.health + th.shield) / max(
                        1.0, th.health_max + th.shield_max)
                    if hp < 0.5:
                        flee_ratio = _f("W_RAID_KILL_FINISH_RATIO", "1.5")
            if near >= flee_ratio * value and near > 0:
                self._flee("enemy army arrived", near=near, value=value)
            elif value < loss_frac * self.launch_value:
                self._flee("losses", near=near, value=value)

        if self.state == TRAVEL:
            d = c.distance_to(self.strike_pt)
            key = self._key(self.target)
            if (d < _f("W_RAID_SCAN_R", "38") and key not in self._scanned
                    and not bot.is_visible(self.target)):
                if intel.scan(bot, self.target, "raid"):
                    self._scanned[key] = now
                    self._log("scan", target=self._xy(self.target))
            # the scan (or our own eyes) may show the base is held
            if (now - self._scanned.get(key, -1e9) > 2.0
                    or bot.is_visible(self.target)):
                guard = self._guard_at(self.target, max_age=20)
                if guard > self._guard_limit(value):
                    self._retarget(f"guard {guard:.0f} at target")
            if self.state == TRAVEL and d < _f("W_RAID_ARRIVE_R", "11"):
                if self.target_kind == "seek" and not any(
                        s.type_id.name in _TOWNHALL
                        and s.distance_to(self.target) < 8
                        for s in bot.enemy_structures):
                    self._retarget("nothing at this site")
                else:
                    self.state = STRIKE
                    self._th_was_alive = False
                    self._last_no_worker_t = -1e9
                    self._log("arrive", target=self._xy(self.target),
                              n=int(party.amount),
                              t_travel=round(now - self.launch_t, 1))
        elif self.state == STRIKE:
            th_alive = any(s.type_id.name in _TOWNHALL
                           and s.distance_to(self.target) < 8
                           for s in bot.enemy_structures)
            workers = any(e.type_id.name in _WORKERS
                          and e.distance_to(self.target) < 14
                          for e in bot.enemy_units)
            if not th_alive and getattr(self, "_th_was_alive", False):
                self.bases_killed += 1
                self._log("base_killed", target=self._xy(self.target),
                          n=int(party.amount))
            self._th_was_alive = th_alive
            if not th_alive and not workers:
                self._retarget("base destroyed")
        elif self.state == FLEE:
            home = self._home_point()
            if c.distance_to(home) < 22:
                self._end(self.flee_why)
            elif (not self._flee_home and near == 0
                  and now - self._flee_t > _f("W_RAID_REGROUP_S", "8")
                  and value >= 0.6 * self.launch_value
                  and self._home_threat() == 0):
                # clear of them: hit somewhere else
                pick = self._pick(value, c)
                if pick is not None:
                    self._goto(pick, "after fleeing")
        return set(self.tags) | set(self.lookouts)

    def _town_hall(self):
        if self.target is None:
            return None
        for st in self.bot.enemy_structures:
            if (st.type_id.name in _TOWNHALL
                    and st.distance_to(self.target) < 8):
                return st
        return None

    def _goto(self, pick, why: str) -> None:
        pos, kind, info = pick
        self.target, self.target_kind = pos, kind
        self.strike_pt = self._mineral_line(pos)
        self.state = TRAVEL
        self._wp = None
        self._log("retarget", why=why, target=self._xy(pos),
                  target_kind=kind, **(info or {}))

    def _retarget(self, why: str) -> None:
        now = float(self.bot.time)
        if self.target is not None:
            self._avoid[self._key(self.target)] = now + _f(
                "W_RAID_AVOID_S", "75")
        party = self._party()
        pick = self._pick(self._value(party), self._center(party)) \
            if party.exists else None
        if pick is None:
            self._flee(why, go_home=True)
        else:
            self._goto(pick, why)

    def _flee(self, why: str, go_home: bool = False, **kw) -> None:
        now = float(self.bot.time)
        if self.target is not None:
            self._avoid[self._key(self.target)] = now + _f(
                "W_RAID_AVOID_S", "75")
        self.state = FLEE
        self.flee_why = why
        self._flee_t = now
        self._flee_home = go_home
        self._wp = None
        self._order_t = -1e9
        print(f"[RAID] t={now:.0f}s leaving ({why})")
        self._log("flee", why=why, workers_killed=self.workers_killed,
                  **{k: round(float(v), 1) for k, v in kw.items()})

    # ── per step: orders (call last) ─────────────────────────────────
    def act(self) -> None:
        if not enabled():
            return
        bot = self.bot
        now = float(bot.time)
        due = now - self._order_t >= 0.7
        if due:
            self._order_t = now
        if self.lookouts:
            self._lookout_orders(due)
        if not self.active:
            return
        party = self._party()
        if not party.exists:
            return
        if self.state == TRAVEL:
            c = self._body(party, self.strike_pt)
            wp = self._waypoint(c, self.strike_pt)
            fight = getattr(self, "_near", 0.0) > 0
            for u in party:
                if due or u.is_idle:
                    if fight:
                        u.attack(wp)      # brush a small guard aside
                    else:
                        u.move(wp)
        elif self.state == STRIKE:
            workers = [e for e in bot.enemy_units
                       if e.type_id.name in _WORKERS
                       and e.distance_to(self.target) < 16]
            ths = [s for s in bot.enemy_structures
                   if s.type_id.name in _TOWNHALL
                   and s.distance_to(self.target) < 8]
            kill = _on("W_RAID_KILL_BASE")
            for u in party:
                if not (due or u.is_idle):
                    continue
                if kill and ths:
                    u.attack(ths[0])      # the town hall first
                elif workers:
                    w = min(workers, key=lambda e: e.distance_to(u))
                    u.attack(w)
                elif ths:
                    u.attack(ths[0])
                else:
                    u.attack(self.strike_pt)
        elif self.state == FLEE:
            home = self._home_point()
            c = self._body(party, home)
            wp = self._waypoint(c, home)
            for u in party:
                if due or u.is_idle:
                    u.move(wp)
