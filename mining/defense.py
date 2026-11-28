"""Defense — the main-ramp wall, the natural bunker, and reading the
enemy's opening.

Expert Terrans (20,654 games, mining/pro_defense.py): the first depot
goes on a main-ramp wall slot in 92% of games and the full two-depot +
Barracks wall stands by 4:00 in 82%. A bunker by 5:00 appears in 21% of
games when the enemy does nothing early, 34-48% under pressure and 54%
against a proxy; it stands at the natural (28% of games), not at the top
of the main ramp (5%). The natural is an Orbital in 99% of games.

Our own replays (Nov 2026, 44 games each vs the built-in AI on Acid
Plant + Catalyst): the Harder AI that kills us before 5:00 shows itself
early: 3-4 production buildings by 2:00 and no second base, or a dozen
zerglings by 3:00. It arrives at 3:10-4:20 with 8-13 units against our
2-7. The Hard AI is on one base too in most games, but attacks at
5:35-7:00. So "no second base" alone is a warning (level 1), and the
early-army signs are the alarm (level 2).

Each behaviour has its own switch. The Strategy record's Defense part
sets them; a value on the launch line wins.

  W_RAMP_WALL=1        the first two depots and the first Barracks go
                       on the exact main-ramp slots. Wall depots stay
                       lowered (a door) and are raised while enemy
                       ground combat units are at the ramp and the army
                       is holding.
  W_RAX_FIRST=1        from the first depot until the first Barracks is
                       ordered, its 150 minerals are kept from the
                       refinery and the second depot.
  W_WALL_HOLD=1        an army that is not strong enough waits just
                       inside the wall instead of walking out. Before
                       the natural runs "strong enough" is
                       W_WALL_SALLY_RATIO (1.5) times the attackers;
                       afterwards W_WALL_SALLY_RATIO_LATE (0.7), because
                       then there is a base outside worth fighting for.
  W_DEF_BUNKER=reactive|always|off
                       one garrisoned bunker in front of the natural
                       (inside the main wall while there is no natural),
                       built once the threat level reaches
                       W_DEF_BUNKER_LEVEL (1). SCVs repair it.
  W_DEF_EXPAND=reactive  no new Command Center at threat level 2.
  W_DEF_ARMY_FIRST=1   at threat level 2: no Factory / Starport /
                       Engineering Bay / Armory / second Refinery, and
                       up to W_DEF_RAX (4) Barracks and no add-ons, until released.

Threat level, read once a second:
  0 quiet
  1 one_base  no enemy second base seen from W_DEF_ONEBASE_T (180 s)
              until W_DEF_ONEBASE_UNTIL (420 s)
  2 rush      before W_DEF_WINDOW (330 s), any of: an enemy building on
              our half of the map; 3+ enemy combat units on our half;
              3+ production buildings and no second base before 200 s;
              5+ combat units seen before 200 s, or 8+ before 270 s.
Level 2 lasts until W_DEF_RELEASE_T (360 s), or until the army reaches
W_DEF_SAFE_ARMY (12) with the bunker standing.

Game-log rows: kind `defense`, with `what` = geometry | wall | sealed |
level | door | bunker | expand_wait.
"""

from __future__ import annotations

import math
import os
from typing import Dict, List, Optional, Tuple

from sc2.ids.ability_id import AbilityId
from sc2.ids.unit_typeid import UnitTypeId
from sc2.position import Point2

from . import micro_data as md

QUIET, ONE_BASE, RUSH = 0, 1, 2
LEVEL_NAME = {QUIET: "quiet", ONE_BASE: "one_base", RUSH: "rush"}

_PROD = frozenset({"BARRACKS", "FACTORY", "STARPORT", "GATEWAY", "WARPGATE",
                   "ROBOTICSFACILITY", "STARGATE"})
_HOME_STAYERS = frozenset({"QUEEN"})        # combat units that do not attack
_DEPOTS = {UnitTypeId.SUPPLYDEPOT, UnitTypeId.SUPPLYDEPOTLOWERED}
_TECH = frozenset({UnitTypeId.FACTORY, UnitTypeId.STARPORT,
                   UnitTypeId.ENGINEERINGBAY, UnitTypeId.ARMORY})


def _f(name: str, default: str) -> float:
    return float(os.environ.get(name, default))


def _on(name: str, default: str = "0") -> bool:
    return os.environ.get(name, default) == "1"


def wall_on() -> bool:
    return _on("W_RAMP_WALL")


def bunker_mode() -> str:
    return os.environ.get("W_DEF_BUNKER", "off")


class Defense:
    """One per game. `await step()` once per bot step, before building."""

    def __init__(self, bot):
        self.bot = bot
        # geometry
        self._geo_done = False
        self.top: Optional[Point2] = None
        self.bottom: Optional[Point2] = None
        self.depot_slots: List[Point2] = []
        self.rax_slot: Optional[Point2] = None
        self.hold_pt: Optional[Point2] = None
        self._slot_fail: Dict[Tuple[float, float], int] = {}
        self._slot_order_t: Dict[Tuple[float, float], float] = {}
        self._slot_orders: Dict[Tuple[float, float], int] = {}
        self.no_addon_tags: set = set()
        self._rax_addon_ok = True
        # wall state
        self.wall_t: Optional[float] = None
        self.sealed: Optional[bool] = None
        self._seal_test_t: Optional[float] = None
        self._seal_tries = 0
        self.holding = False
        self._hold_t = -1e9
        self.closed = False
        self._door_t = -1e9
        self.ours = self.theirs = self.at_ramp = 0.0
        # threat
        self.level = QUIET
        self.peak = QUIET
        self.reasons: List[str] = []
        self.signals: Dict[str, object] = {}
        self._structs: Dict[int, Tuple[str, float, float]] = {}
        self._read_t = -1e9
        self._rush_done = False
        self._quiet_since = -1e9
        self.expand_ok = False
        # bunker
        self._bunker_try_t = -1e9
        self._expand_wait_logged = False

    # ── logging ──────────────────────────────────────────────────────
    def _log(self, what: str, **kw) -> None:
        gl = getattr(self.bot, "game_log", None)
        if gl is None:
            return
        try:
            row = {"kind": "defense", "t": round(float(self.bot.time), 1),
                   "what": what}
            row.update(kw)
            gl._write(row)
        except Exception:
            pass

    @staticmethod
    def _xy(p) -> Optional[List[float]]:
        return None if p is None else [round(float(p.x), 1),
                                       round(float(p.y), 1)]

    # ── geometry ─────────────────────────────────────────────────────
    def _geo(self) -> bool:
        if self._geo_done:
            return self.top is not None
        self._geo_done = True
        bot = self.bot
        try:
            ramp = bot.main_base_ramp
            self.top, self.bottom = ramp.top_center, ramp.bottom_center
            self.depot_slots = sorted(ramp.corner_depots,
                                      key=lambda p: (p.x, p.y))
            # W_WALL_RAX=middle (default): the Barracks touches both
            # depots, so the wall is sealed the moment it finishes
            # (walk test on Acid Plant and Catalyst, Nov 2026). Where
            # its add-on would not fit, that Barracks gets none.
            # "correct" shifts it two tiles so an add-on fits; the gap
            # then stays open until the add-on is built.
            mid = ramp.barracks_in_middle
            if os.environ.get("W_WALL_RAX", "middle") == "correct":
                self.rax_slot = ramp.barracks_correct_placement or mid
            else:
                self.rax_slot = mid
                self._rax_addon_ok = bool(ramp.barracks_can_fit_addon)
            self.hold_pt = self.top.towards(
                bot.start_location, _f("W_WALL_HOLD_BACK", "3"))
        except Exception as e:
            print(f"[DEFENSE] no main ramp geometry: {type(e).__name__}: {e}")
            self.top = None
            return False
        self._log("geometry", top=self._xy(self.top),
                  bottom=self._xy(self.bottom),
                  depots=[self._xy(p) for p in self.depot_slots],
                  rax=self._xy(self.rax_slot),
                  addon_ok=self._rax_addon_ok)
        return True

    def _depot_at(self, slot: Point2):
        for d in self.bot.structures.of_type(_DEPOTS):
            if d.position.distance_to(slot) < 1.0:
                return d
        return None

    def _rax_at_slot(self):
        if self.rax_slot is None:
            return None
        for s in self.bot.structures:
            if (s.type_id not in _DEPOTS
                    and s.position.distance_to(self.rax_slot) < 1.5):
                return s
        return None

    def wall_depots(self) -> list:
        out = []
        for slot in self.depot_slots:
            d = self._depot_at(slot)
            if d is not None:
                out.append(d)
        return out

    def wall_complete(self) -> bool:
        if not self._geo() or len(self.depot_slots) < 2:
            return False
        ds = self.wall_depots()
        rax = self._rax_at_slot()
        return (len(ds) == len(self.depot_slots)
                and all(d.is_ready for d in ds)
                and rax is not None and rax.is_ready)

    def is_wall_depot(self, depot) -> bool:
        if not wall_on() or not self._geo():
            return False
        return any(depot.position.distance_to(s) < 1.0
                   for s in self.depot_slots)

    def keep_raised(self, depot) -> bool:
        """Asked by the bot's lower-every-depot rule. True only while
        the door is closed and this module stepped in the last 2 s, so
        a fault here can never leave the wall shut."""
        return (self.closed
                and float(self.bot.time) - self._door_t < 2.0
                and self.is_wall_depot(depot))

    # ── wall placement ───────────────────────────────────────────────
    async def place(self, s: UnitTypeId) -> bool:
        """Put a depot or the first Barracks on a free wall slot. True
        when an order went out (the caller must not place it again)."""
        if not wall_on() or not self._geo():
            return False
        if s == UnitTypeId.SUPPLYDEPOT:
            slots = self.depot_slots
        elif s == UnitTypeId.BARRACKS:
            slots = [self.rax_slot] if self.rax_slot is not None else []
        else:
            return False
        bot = self.bot
        now = float(bot.time)
        is_rax = s == UnitTypeId.BARRACKS
        for slot in slots:
            key = (float(slot.x), float(slot.y))
            if (self._slot_fail.get(key, 0) >= 3
                    or self._slot_orders.get(key, 0) >= 4):
                continue                  # cannot be built: give it up
            if any(st.position.distance_to(slot) < 1.2
                   for st in bot.structures):
                continue
            if now - self._slot_order_t.get(key, -1e9) < 12.0:
                if is_rax:
                    return True           # an SCV is on its way: wait
                continue
            if is_rax and not bot.structures.of_type(_DEPOTS).ready.exists:
                # A Barracks needs a finished depot. Ordered earlier, the
                # order was refused and the Barracks then went to the
                # ordinary spot instead (first smoke test). Wait, and
                # keep its 150 minerals out of reach of the refinery
                # and the second depot (second smoke test: Barracks
                # 18 s late).
                bot.minerals -= 150
                return True
            try:
                ok = await bot.can_place_single(s, slot)
            except Exception:
                ok = False
            if not ok:
                self._slot_fail[key] = self._slot_fail.get(key, 0) + 1
                if self._slot_fail[key] == 3:
                    self._log("wall", slot=self._xy(slot), what_built=s.name,
                              ok=False)
                continue
            w = bot.select_build_worker(slot)
            if w is None:
                return False
            w.build(s, slot)
            self._slot_order_t[key] = now
            self._slot_orders[key] = self._slot_orders.get(key, 0) + 1
            self._log("wall", slot=self._xy(slot), what_built=s.name, ok=True)
            return True
        return False

    def _reserve(self) -> None:
        """Minerals for a wall piece whose SCV is still walking: the
        game only charges when the building is placed, and anything
        bought meanwhile makes the placement fail."""
        bot = self.bot
        # Barracks first (W_RAX_FIRST=1). In about half of all games,
        # with or without a wall, a refinery and the second depot were
        # bought while the first Barracks was 50 minerals short, and it
        # finished at 1:50 instead of 1:33. Experts: depot, Barracks,
        # then gas.
        first_rax = 0
        if (_on("W_RAX_FIRST")
                and not bot.structures(UnitTypeId.BARRACKS).exists
                and bot.already_pending(UnitTypeId.BARRACKS) == 0
                and bot.structures.of_type(_DEPOTS).exists
                and float(bot.time) < 150):
            first_rax = 150
        bot._reserve_first_rax = first_rax
        if not wall_on() or not self._geo():
            return
        now = float(bot.time)
        slots = [(p, 100) for p in self.depot_slots]
        if self.rax_slot is not None:
            slots.append((self.rax_slot, 150))
        for slot, cost in slots:
            key = (float(slot.x), float(slot.y))
            if now - self._slot_order_t.get(key, -1e9) >= 12.0:
                continue
            if any(st.position.distance_to(slot) < 1.2
                   for st in bot.structures):
                continue
            bot.minerals -= cost

    # ── reading the enemy ────────────────────────────────────────────
    def _read(self) -> None:
        bot = self.bot
        now = float(bot.time)
        if now - self._read_t < 1.0:
            return
        self._read_t = now
        home = bot.start_location
        enemy_home = bot.enemy_start_locations[0]
        obs = bot.observation_log
        for s in bot.enemy_structures:
            if s.tag not in self._structs:
                self._structs[s.tag] = (s.type_id.name,
                                        float(s.position.x),
                                        float(s.position.y))
        prod = sum(1 for n, _, _ in self._structs.values() if n in _PROD)
        proxy = sorted({
            n for n, x, y in self._structs.values()
            if math.hypot(x - home.x, y - home.y)
            < math.hypot(x - enemy_home.x, y - enemy_home.y)})
        try:
            enemy_nat = (obs.natural_taken_time is not None
                         or obs._distinct_th_count() >= 2)
        except Exception:
            enemy_nat = False
        seen = 0
        try:
            seen = sum(1 for n, _ in obs.alive.values()
                       if md.is_combat(n) and n.upper() not in _HOME_STAYERS)
        except Exception:
            pass
        half = 0.5 * home.distance_to(enemy_home)
        near = sum(1 for e in bot.enemy_units
                   if md.is_combat(e.type_id.name)
                   and e.type_id.name not in _HOME_STAYERS
                   and e.distance_to(home) < half)
        self.signals = {"prod": prod, "seen": seen, "near": near,
                        "enemy_nat": bool(enemy_nat), "proxy": proxy}

        why: List[str] = []
        if now < _f("W_DEF_WINDOW", "330") and not self._rush_done:
            if proxy:
                why.append("proxy:" + ",".join(proxy)[:40])
            if near >= int(_f("W_DEF_NEAR_N", "3")):
                why.append(f"near:{near}")
            if (prod >= int(_f("W_DEF_PROD_N", "3")) and not enemy_nat
                    and now < _f("W_DEF_PROD_T", "200")):
                why.append(f"prod:{prod}")
            if ((seen >= int(_f("W_DEF_SEEN_N1", "5"))
                 and now < _f("W_DEF_SEEN_T1", "200"))
                    or (seen >= int(_f("W_DEF_SEEN_N2", "8"))
                        and now < _f("W_DEF_SEEN_T2", "270"))):
                why.append(f"seen:{seen}")

        level = self.level
        n_army = self.army_size()
        if why:
            level = RUSH
        elif self.level == RUSH:
            bunker_ok = (bunker_mode() == "off" or bot.structures(
                UnitTypeId.BUNKER).ready.exists)
            if now >= _f("W_DEF_RELEASE_T", "360") or (
                    n_army >= int(_f("W_DEF_SAFE_ARMY", "12")) and bunker_ok):
                self._rush_done = True
                level = QUIET
        # Behind a working defence the next base may go up before the
        # alarm is over: army in place and nothing hostile near home.
        if self.theirs > 0:
            self._quiet_since = now
        self.expand_ok = (
            n_army >= int(_f("W_DEF_EXPAND_ARMY", "8"))
            and now - self._quiet_since >= _f("W_DEF_EXPAND_QUIET_S", "15"))
        if level != RUSH:
            one_base = (not enemy_nat
                        and _f("W_DEF_ONEBASE_T", "180") <= now
                        < _f("W_DEF_ONEBASE_UNTIL", "420"))
            level = ONE_BASE if one_base else QUIET
        if level != self.level:
            self.level = level
            self.peak = max(self.peak, level)
            self.reasons = why
            print(f"[DEFENSE] t={now:.0f}s threat -> {LEVEL_NAME[level]} "
                  f"{why} {self.signals}")
            self._log("level", level=LEVEL_NAME[level], why=why,
                      sig=self.signals)

    def army_size(self) -> int:
        """Army units plus the marines inside bunkers (those are not in
        the bot's unit list)."""
        bot = self.bot
        army = getattr(bot, "_last_my_army", None)
        n = int(army.amount) if army is not None else 0
        for b in bot.structures(UnitTypeId.BUNKER).ready:
            n += int(getattr(b, "cargo_used", 0))
        return n

    # ── holding behind the wall and the depot door ───────────────────
    def _strengths(self) -> None:
        """Unit-value sums near home: ours, theirs (ground combat),
        and theirs within reach of the ramp."""
        bot = self.bot
        val = getattr(bot, "_UNIT_VALUE", {})
        anchors = [th.position for th in bot.townhalls] or [
            bot.start_location]
        if self.top is not None:
            anchors = anchors + [self.top]
        near_r = _f("W_DEF_NEAR_R", "28")
        ramp_r = _f("W_WALL_RAISE_R", "14")
        theirs = at_ramp = 0.0
        for e in bot.enemy_units:
            n = e.type_id.name
            if e.is_flying or not md.is_combat(n):
                continue
            if min(e.distance_to(a) for a in anchors) > near_r:
                continue
            v = float(val.get(n, 1))
            theirs += v
            if self.top is not None and e.distance_to(self.top) <= ramp_r:
                at_ramp += v
        ours = 0.0
        army = getattr(bot, "_last_my_army", None)
        if army is not None:
            for u in army:
                if min(u.distance_to(a) for a in anchors) <= near_r + 8:
                    ours += float(val.get(u.type_id.name, 1))
        for b in bot.structures(UnitTypeId.BUNKER).ready:
            ours += 1.5 * float(getattr(b, "cargo_used", 0))
        self.ours, self.theirs, self.at_ramp = ours, theirs, at_ramp

    def _door(self) -> None:
        bot = self.bot
        now = float(bot.time)
        if not wall_on() or not self._geo():
            self.holding = self.closed = False
            return
        complete = self.wall_complete()
        if complete and self.wall_t is None:
            self.wall_t = now
            self._seal_test_t = now
            print(f"[DEFENSE] wall complete at t={now:.0f}s")
            self._log("wall", complete=True)
            rax = self._rax_at_slot()
            if rax is not None:
                try:
                    rax(AbilityId.RALLY_BUILDING, self.top.towards(
                        bot.start_location, 6))
                except Exception:
                    pass
                if not self._rax_addon_ok:
                    self.no_addon_tags.add(rax.tag)
        want = False
        if complete and _on("W_WALL_HOLD", "1"):
            nat_ready = bot.townhalls.ready.amount >= 2
            need = (_f("W_WALL_SALLY_RATIO_LATE", "0.7") if nat_ready
                    else _f("W_WALL_SALLY_RATIO", "1.5"))
            want = (self.theirs >= _f("W_WALL_HOLD_MIN_ENEMY", "3")
                    and self.ours < need * self.theirs)
        if want:
            self.holding, self._hold_t = True, now
        elif self.holding and now - self._hold_t > _f(
                "W_WALL_HOLD_LATCH_S", "6"):
            self.holding = False
        testing = (self._seal_test_t is not None
                   and now - self._seal_test_t < 1.5)
        # Shut for as long as we hold: tying it to "enemy at the ramp"
        # made it flap open while zerglings circled the natural.
        closed = complete and (self.holding or testing)
        if closed != self.closed and not testing:
            self._log("door", closed=closed, ours=round(self.ours, 1),
                      theirs=round(self.theirs, 1),
                      at_ramp=round(self.at_ramp, 1))
        self.closed, self._door_t = closed, now
        if closed:
            for d in self.wall_depots():
                if d.type_id == UnitTypeId.SUPPLYDEPOTLOWERED and d.is_ready:
                    d(AbilityId.MORPH_SUPPLYDEPOT_RAISE)

    async def _seal_test(self) -> None:
        """Once, right after the wall completes: with the depots up, is
        there still a ground path from inside to the foot of the ramp?"""
        if self._seal_test_t is None or self.sealed is not None:
            return
        bot = self.bot
        if float(bot.time) - self._seal_test_t < 1.0:
            return
        if any(d.type_id == UnitTypeId.SUPPLYDEPOTLOWERED
               for d in self.wall_depots()):
            if float(bot.time) - self._seal_test_t > 1.4:
                self._seal_tries += 1
                if self._seal_tries > 5:              # give up, door open
                    self._seal_test_t = None
                    self._log("sealed", sealed=None)
                else:
                    self._seal_test_t = float(bot.time)   # not up yet
            return
        # Ask for a path from a worker inside the main: a point-to-point
        # query ignores buildings, a unit query does not.
        inside = [w for w in bot.workers
                  if w.distance_to(bot.start_location) < 9]
        if not inside:
            self._seal_test_t = None
            return
        direct = float(inside[0].distance_to(self.bottom))
        try:
            dist = await bot._client.query_pathing(inside[0], self.bottom)
        except Exception as e:
            print(f"[DEFENSE] seal test failed: {type(e).__name__}: {e}")
            dist = -1
        # no path, or only a long way round through another exit
        self.sealed = dist is None or (dist > 0 and dist > 3.0 * direct)
        self._seal_test_t = None
        print(f"[DEFENSE] wall sealed={self.sealed} "
              f"(path {dist}, direct {direct:.0f})")
        self._log("sealed", sealed=self.sealed,
                  path=None if dist is None else round(float(dist), 1))

    def hold_point(self) -> Optional[Point2]:
        """Where a holding army waits, or None when it should fight
        as usual."""
        return self.hold_pt if (self.holding and wall_on()) else None

    # ── what the level asks of the economy ───────────────────────────
    def expansion_allowed(self) -> bool:
        if (os.environ.get("W_DEF_EXPAND", "fixed") == "reactive"
                and self.level == RUSH and not self.expand_ok):
            if not self._expand_wait_logged:
                self._expand_wait_logged = True
                self._log("expand_wait", why=self.reasons)
            return False
        return True

    def army_first(self) -> bool:
        return _on("W_DEF_ARMY_FIRST") and self.level == RUSH

    def addons_allowed(self) -> bool:
        """An add-on stops its Barracks for 18-36 s; not while a rush
        is expected (second smoke test: a Tech Lab went onto the only
        Barracks with eight zerglings at the wall)."""
        return not self.army_first()

    def filter_structures(self, build_structs: list) -> list:
        """Army first: drop tech and extra gas, ask for Barracks."""
        if not self.army_first():
            return build_structs
        bot = self.bot
        n_ref = (bot.gas_buildings.amount
                 + bot.already_pending(UnitTypeId.REFINERY))
        out = [s for s in build_structs
               if s not in _TECH
               and not (s == UnitTypeId.REFINERY and n_ref >= 1)]
        n_rax = (bot.structures(UnitTypeId.BARRACKS).amount
                 + bot.already_pending(UnitTypeId.BARRACKS))
        if (n_rax < int(_f("W_DEF_RAX", "4"))
                and UnitTypeId.BARRACKS not in out):
            out.append(UnitTypeId.BARRACKS)
        return out

    # ── the bunker ───────────────────────────────────────────────────
    def _natural_cc(self):
        """Our second base (finished or under construction)."""
        bot = self.bot
        ths = sorted(bot.townhalls,
                     key=lambda th: th.distance_to(bot.start_location))
        for th in ths:
            if th.distance_to(bot.start_location) > 8:
                return th
        return None

    def _front_of(self, base: Point2, dist: float) -> Point2:
        """A point `dist` from the base along the ground path to the
        enemy main: where an attack arrives."""
        bot = self.bot
        enemy = bot.enemy_start_locations[0]
        try:
            mdata = bot.geometry.map_data
            if mdata is not None:
                start = base.towards(enemy, 4.5)
                path = mdata.pathfind(start=start, goal=enemy,
                                      grid=mdata.get_pyastar_grid())
                for p in path or []:
                    pt = Point2((float(p[0]), float(p[1])))
                    if pt.distance_to(base) >= dist:
                        return pt
        except Exception as e:
            print(f"[DEFENSE] front path failed: {type(e).__name__}: {e}")
        # fallback: away from the mineral line
        try:
            mfs = bot.mineral_field.closer_than(10, base)
            if mfs.exists:
                return base.towards(mfs.center, -dist)
        except Exception:
            pass
        return base.towards(enemy, dist)

    async def _bunker(self) -> None:
        mode = bunker_mode()
        if mode == "off":
            return
        bot = self.bot
        now = float(bot.time)
        if not (_f("W_DEF_BUNKER_FROM", "110") <= now
                <= _f("W_DEF_BUNKER_UNTIL", "420")):
            return
        if mode != "always" and self.level < int(
                _f("W_DEF_BUNKER_LEVEL", "1")):
            return
        if (bot.structures(UnitTypeId.BUNKER).amount
                + bot.already_pending(UnitTypeId.BUNKER)
                >= int(_f("W_DEF_BUNKER_N", "1"))):
            return
        if not bot.structures(UnitTypeId.BARRACKS).ready.exists:
            return
        if now - self._bunker_try_t < 8.0 or bot.minerals < 100:
            return
        nat = self._natural_cc()
        # In front of the natural when there is one to guard: finished,
        # or under construction with no rush expected. With a rush
        # expected and no finished natural, or while the army is
        # holding behind the wall, the bunker goes inside the main.
        outside_ok = (nat is not None and not self.holding
                      and (nat.is_ready or self.level < RUSH))
        if outside_ok:
            anchor = self._front_of(
                nat.position, _f("W_DEF_BUNKER_DIST", "6.5"))
            where = "natural"
        elif self.level >= RUSH and self._geo():
            anchor = self.top.towards(bot.start_location, 7)
            where = "main_ramp"
        else:
            return            # warned, but no natural to guard yet
        try:
            spot = await bot.find_placement(
                UnitTypeId.BUNKER, near=anchor, max_distance=6,
                random_alternative=False, placement_step=1)
        except Exception:
            spot = None
        if spot is None:
            return
        w = bot.select_build_worker(spot)
        if w is None:
            return
        w.build(UnitTypeId.BUNKER, spot)
        self._bunker_try_t = now
        print(f"[DEFENSE] t={now:.0f}s bunker at {where} "
              f"({spot.x:.0f},{spot.y:.0f}) level={LEVEL_NAME[self.level]}")
        self._log("bunker", where=where, xy=self._xy(spot),
                  level=LEVEL_NAME[self.level])

    def garrison_step(self) -> None:
        """Keep the bunker manned (and repaired) while the army is home;
        empty it when the attack goes out. Called after army control so
        these orders are the last ones a marine gets this step."""
        if bunker_mode() == "off":
            return
        bot = self.bot
        bunkers = bot.structures(UnitTypeId.BUNKER).ready
        if not bunkers.exists:
            return
        attacking = bool(getattr(bot, "attack_launched", False))
        marines = bot.units(UnitTypeId.MARINE)
        for b in bunkers:
            enemy_near = any(
                md.is_combat(e.type_id.name) and e.distance_to(b) < 15
                for e in bot.enemy_units)
            if attacking and not enemy_near and _on(
                    "W_DEF_BUNKER_UNLOAD", "1"):
                if getattr(b, "cargo_used", 0) > 0:
                    b(AbilityId.UNLOADALL_BUNKER)
                continue
            left = int(getattr(b, "cargo_left", 0))
            if left > 0 and marines.exists:
                inbound = sum(1 for m in marines if m.order_target == b.tag)
                need = left - inbound
                if need > 0:
                    pool = sorted(
                        (m for m in marines if m.order_target != b.tag),
                        key=lambda m: m.distance_to(b))
                    for m in pool[:need]:
                        if m.distance_to(b) > _f("W_DEF_GARRISON_R", "45"):
                            break
                        m.smart(b)
            if (enemy_near and b.health_percentage < 1.0
                    and _on("W_DEF_REPAIR", "1")):
                n = int(_f("W_DEF_REPAIR_N", "3"))
                busy = sum(1 for w in bot.workers if w.order_target == b.tag)
                if busy < n:
                    for w in bot.workers.closer_than(18, b).sorted(
                            lambda w: w.distance_to(b))[:n - busy]:
                        if w.order_target != b.tag:
                            w.repair(b)

    def _repair_wall(self) -> None:
        """While holding, SCVs repair the wall from the inside (zerglings
        took a 400 HP depot down in 40 s in the second smoke test)."""
        if not (self.holding and wall_on() and _on("W_DEF_REPAIR", "1")):
            return
        bot = self.bot
        pieces = list(self.wall_depots())
        rax = self._rax_at_slot()
        if rax is not None:
            pieces.append(rax)
        hurt = [p for p in pieces if p.is_ready and p.health_percentage < 0.9]
        if not hurt:
            return
        target = min(hurt, key=lambda p: p.health_percentage)
        n = int(_f("W_DEF_REPAIR_N", "3"))
        busy = sum(1 for w in bot.workers if w.order_target == target.tag)
        if busy >= n:
            return
        inside = self.top.towards(bot.start_location, 4)
        pool = sorted((w for w in bot.workers
                       if w.order_target != target.tag
                       and not w.is_constructing_scv),
                      key=lambda w: w.distance_to(inside))
        for w in pool[:n - busy]:
            w.repair(target)

    # ── once per step ────────────────────────────────────────────────
    async def step(self) -> None:
        self._geo()
        self._strengths()
        self._reserve()
        self._read()
        self._door()
        self._repair_wall()
        await self._seal_test()
        await self._bunker()
