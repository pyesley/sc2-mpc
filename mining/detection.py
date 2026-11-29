"""Detection — scans and Missile Turrets against cloaked and burrowed enemies.

Why. Until Nov 28 2026 the bot had no answer to a unit it could not see:
no detection scans, no Missile Turrets, no Raven. Against the Very Hard
AI (44 games with the per-unit controller) a cloaked enemy was in play
in 5 of 15 losses and in none of the 29 wins. One of them, vs the
Terran Air build: two cloaked Banshees killed 6 units and 4 workers at
5:42 while 20 of our 22 units there never fired; at 10:06 the push that
came with them destroyed 56 units and 81 workers for 23; at 12:26 one
Banshee alone took out 2 units, 10 workers and a building against 4
Siege Tanks and 2 Marauders.

W_DETECT=1 (the default since 2026-11-28; W_DETECT=0 switches it off):

  scan     a hidden enemy (cloaked or burrowed, not revealed) within
           W_DETECT_R (10) of at least W_DETECT_MIN_ARMY (3) of our
           units that can shoot it gets a Scanner Sweep. One sweep at a
           time: the next no sooner than W_DETECT_SCAN_S (11 s; a sweep
           lasts 12.3 s) unless the hidden enemy is more than 10 from
           the last sweep.
  turrets  once a hidden threat has been seen (a cloaked or burrowed
           fighter; a Banshee, Dark Templar, Dark Shrine, Lurker, Lurker
           Den or Ghost), W_DETECT_TURRETS (1) Missile Turret at the
           mineral line of every finished base. Needs an Engineering Bay.
  energy   from the first sighting the Orbitals keep one more scan in
           reserve before dropping MULEs (see intel.mule_energy_needed).

Harmless watchers (Observer, Overseer, Changeling) trigger nothing.
Game-log rows: kind `detect`, what = seen | scan | turret.
"""

from __future__ import annotations

import os
from typing import List, Optional

from sc2.ids.ability_id import AbilityId
from sc2.ids.unit_typeid import UnitTypeId as U
from sc2.position import Point2

SCAN_ENERGY = 50
SCAN_RADIUS = 13.0

_HARMLESS = {U.OBSERVER, U.OBSERVERSIEGEMODE, U.OVERSEER,
             U.OVERSEERSIEGEMODE, U.CHANGELING, U.CHANGELINGMARINE,
             U.CHANGELINGMARINESHIELD, U.CHANGELINGZEALOT,
             U.CHANGELINGZERGLING, U.CHANGELINGZERGLINGWINGS,
             U.CREEPTUMORBURROWED, U.CREEPTUMOR, U.CREEPTUMORQUEEN,
             U.LARVA, U.EGG, U.DRONEBURROWED, U.OVERLORD}
# seeing one of these means hidden units are coming
_OMEN = {U.BANSHEE, U.DARKTEMPLAR, U.DARKSHRINE, U.LURKERMP,
         U.LURKERMPBURROWED, U.LURKERDENMP, U.GHOST, U.GHOSTACADEMY,
         U.MOTHERSHIP}


def enabled() -> bool:
    return os.environ.get("W_DETECT", "1") == "1"


def _f(name: str, default: str) -> float:
    try:
        return float(os.environ.get(name, default))
    except ValueError:
        return float(default)


def hidden(bot) -> List:
    """Enemy units in sight that cannot be targeted."""
    return [e for e in bot.enemy_units
            if not e.can_be_attacked and e.type_id not in _HARMLESS]


def threat_seen(bot) -> bool:
    return getattr(bot, "_detect_seen_t", None) is not None


class Detection:
    def __init__(self, bot):
        self.bot = bot
        self._scan_t = -1e9
        self._scan_xy: Optional[Point2] = None
        self._turret_try_t = -1e9
        self._turret_base_t = {}            # town hall tag -> last order
        self.scans = 0
        self.turrets = 0

    def _log(self, what: str, **kw) -> None:
        gl = getattr(self.bot, "game_log", None)
        if gl is None:
            return
        try:
            row = {"kind": "detect", "t": round(float(self.bot.time), 1),
                   "what": what}
            row.update(kw)
            gl._write(row)
        except Exception:
            pass

    # ── scan ─────────────────────────────────────────────────────────
    def _shooters_near(self, e, army, r: float) -> int:
        n = 0
        for u in army:
            if (u.can_attack_air if e.is_flying else u.can_attack_ground):
                if u.distance_to(e) <= r:
                    n += 1
        return n

    def _scan(self, hid: List, army) -> None:
        bot = self.bot
        now = float(bot.time)
        r = _f("W_DETECT_R", "10")
        need = int(_f("W_DETECT_MIN_ARMY", "3"))
        best, best_n = None, 0
        for e in hid:
            if (self._scan_xy is not None
                    and now - self._scan_t < _f("W_DETECT_SCAN_S", "11")
                    and e.distance_to(self._scan_xy) <= 10.0):
                continue                    # still lit by the last sweep
            n = self._shooters_near(e, army, r)
            if n >= need and n > best_n:
                best, best_n = e, n
        if best is None or now - self._scan_t < 2.0:
            return
        oc = None
        for o in bot.townhalls(U.ORBITALCOMMAND).ready:
            if o.energy >= SCAN_ENERGY and (oc is None or o.energy > oc.energy):
                oc = o
        if oc is None:
            return
        # centre the sweep on the hidden units near the chosen one
        grp = [e for e in hid if e.distance_to(best) <= SCAN_RADIUS - 3.0]
        pos = Point2((sum(e.position.x for e in grp) / len(grp),
                      sum(e.position.y for e in grp) / len(grp)))
        oc(AbilityId.SCANNERSWEEP_SCAN, pos)
        self._scan_t, self._scan_xy = now, pos
        self.scans += 1
        print(f"[DETECT] t={now:.0f}s scan on {best.type_id.name} "
              f"({pos.x:.0f},{pos.y:.0f}) with {best_n} shooters near")
        self._log("scan", unit=best.type_id.name, n_hidden=len(grp),
                  shooters=best_n, xy=[round(pos.x, 1), round(pos.y, 1)])

    # ── turrets ──────────────────────────────────────────────────────
    async def _turrets(self) -> None:
        bot = self.bot
        now = float(bot.time)
        per = int(_f("W_DETECT_TURRETS", "1"))
        if per <= 0 or now - self._turret_try_t < 6.0 or bot.minerals < 100:
            return
        if not bot.structures(U.ENGINEERINGBAY).ready.exists:
            return
        if bot.already_pending(U.MISSILETURRET) >= 2:
            return
        turrets = bot.structures(U.MISSILETURRET)
        for th in bot.townhalls.ready:
            mf = bot.mineral_field.closer_than(10, th)
            if not mf:
                continue
            if turrets.closer_than(9, th).amount >= per:
                continue
            # the order is not a structure until the SCV gets there
            if now - self._turret_base_t.get(th.tag, -1e9) < 45.0:
                continue
            # between the town hall and its minerals, on the mineral side
            anchor = th.position.towards(mf.center, 4.5)
            try:
                spot = await bot.find_placement(
                    U.MISSILETURRET, near=anchor, max_distance=5,
                    random_alternative=False, placement_step=1)
            except Exception:
                spot = None
            self._turret_try_t = now
            if spot is None:
                continue
            w = bot.select_build_worker(spot)
            if w is None:
                return
            w.build(U.MISSILETURRET, spot)
            self._turret_base_t[th.tag] = now
            self.turrets += 1
            print(f"[DETECT] t={now:.0f}s Missile Turret at "
                  f"({spot.x:.0f},{spot.y:.0f})")
            self._log("turret", xy=[round(spot.x, 1), round(spot.y, 1)])
            return

    # ── one step ─────────────────────────────────────────────────────
    async def step(self, army) -> None:
        if not enabled():
            return
        bot = self.bot
        hid = hidden(bot)
        if not threat_seen(bot):
            omen = next((e for e in bot.enemy_units | bot.enemy_structures
                         if e.type_id in _OMEN), None)
            first = hid[0] if hid else omen
            if first is not None:
                bot._detect_seen_t = float(bot.time)
                print(f"[DETECT] t={bot.time:.0f}s hidden threat: "
                      f"{first.type_id.name}")
                self._log("seen", unit=first.type_id.name,
                          hidden=bool(hid))
        if hid and army:
            self._scan(hid, army)
        if threat_seen(bot):
            await self._turrets()
