"""Machine micro — per-unit fight control, for every unit, every step.

The older fight control (smpc_micro) picks ONE action for the whole army
(attack / kite / hold / retreat). This module decides for each unit
separately, several times a second, which is the part of fighting a
program can do and a person cannot:

  stim      Stim when a real fight is in reach, never at low health
            without a Medivac near, again when it runs out.
  focus     Every ready weapon gets a target so that no target is given
            more damage than it has health left (no wasted shots);
            Marauders prefer armoured targets, Marines light ones;
            Banelings, spellcasters and tanks first.
  stutter   Between shots each unit moves on its own weapon timer:
            toward a target that is out of range, or
  kite      backward when the enemy near it has the shorter reach and is
            no faster (Marauder vs Roach, anything stimmed vs Zerglings
            and Zealots).
  medivac   Medivacs stay just behind the infantry, on the side away
            from the enemy, and each heals a different wounded unit.
  rotate    A badly hurt unit under fire steps back to the Medivacs and
            returns when healed.
  split     Light units run from a Baneling that is about to reach them.
  form      Arrive together: while nobody is under fire yet and the
            group is strung out, the front waits just outside the
            enemy's reach for the rest (at most W_MM_FORM_S, 6 s).

Each part has a switch (W_MM_STIM, W_MM_FOCUS, W_MM_STUTTER, W_MM_KITE,
W_MM_MEDIVAC, W_MM_ROTATE, W_MM_SPLIT, W_MM_FORM; "0" turns it off) so the arena
(mining/arena.py, control "machine", or "machine-kite-rotate" to switch
parts off) can show what each one adds. Nothing here decides whether to
fight at all; that stays with the attack gate and the recall rules.

The bot uses it when W_MICRO_MACHINE=1 (off by default until the arena
and a full-game batch support it).
"""

from __future__ import annotations

import os
from typing import Dict, List, Optional, Set

from sc2.ids.ability_id import AbilityId
from sc2.ids.buff_id import BuffId
from sc2.ids.unit_typeid import UnitTypeId as U
from sc2.ids.upgrade_id import UpgradeId
from sc2.position import Point2

from . import micro_data as md

_PRIORITY = {            # x on the value of shooting it
    "BANELING": 3.0, "INFESTOR": 2.5, "HIGHTEMPLAR": 2.5, "DISRUPTOR": 2.5,
    "SIEGETANKSIEGED": 2.2, "SIEGETANK": 1.8, "COLOSSUS": 1.8,
    "WIDOWMINE": 1.8, "WIDOWMINEBURROWED": 1.8, "LURKERMPBURROWED": 2.0,
    "RAVAGER": 1.4, "IMMORTAL": 1.2, "MEDIVAC": 0.5, "OVERLORD": 0.05,
    "OVERSEER": 0.2, "QUEEN": 0.9,
}
_LIGHT_BIO = {U.MARINE, U.REAPER, U.GHOST}
_BIO = {U.MARINE, U.MARAUDER}
# Siege Tanks are left to the siege rule (macro_bot._tank_siege): an
# attack order from here would cancel the order to siege.
_NO_CONTROL = {U.SIEGETANK, U.SIEGETANKSIEGED, U.WIDOWMINEBURROWED,
               U.LIBERATORAG}


def enabled() -> bool:
    return os.environ.get("W_MICRO_MACHINE", "0") == "1"


def _on(name: str) -> bool:
    return os.environ.get(name, "1") != "0"


def _f(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, default))
    except ValueError:
        return default


class MachineMicro:
    def __init__(self):
        self._back_until: Dict[int, float] = {}   # tag -> time (rotation)
        self._last_hp: Dict[int, float] = {}
        self.counts: Dict[str, int] = {}
        self._form_since: Optional[float] = None
        self._form_done_t: float = -1e9

    # ── helpers ──────────────────────────────────────────────────────
    @staticmethod
    def _stimmed(u) -> bool:
        b = u.buffs
        return BuffId.STIMPACK in b or BuffId.STIMPACKMARAUDER in b

    @staticmethod
    def _reach(u, e) -> float:
        r = u.air_range if e.is_flying else u.ground_range
        return r + u.radius + e.radius

    @staticmethod
    def _can_hit(u, e) -> bool:
        return u.can_attack_air if e.is_flying else u.can_attack_ground

    @staticmethod
    def _speed(u) -> float:
        try:
            return float(u.real_speed)
        except Exception:
            return float(u.movement_speed)

    @staticmethod
    def _dmg(u, e) -> float:
        try:
            d = u.calculate_damage_vs_target(e)[0]
            if d > 0:
                return float(d)
        except Exception:
            pass
        return 6.0

    # ── one step ─────────────────────────────────────────────────────
    def step(self, bot, army, enemies, target: Optional[Point2] = None,
             skip_tags: Optional[Set[int]] = None) -> Set[int]:
        """Command every unit of `army` that has an enemy fighter within
        reach. Returns the tags commanded; the caller attack-moves the
        rest toward its own target."""
        self.counts = {}
        skip_tags = skip_tags or set()
        foes = [e for e in enemies if md.is_combat(e.type_id.name)
                or e.type_id.name.upper() in ("BANELING", "INFESTOR",
                                              "HIGHTEMPLAR", "MEDIVAC")]
        if not foes:
            return set()
        units = [u for u in army if u.tag not in skip_tags
                 and u.type_id not in _NO_CONTROL]
        if not units:
            return set()
        now = float(bot.time)
        step_frames = float(getattr(bot.client, "game_step", 4))
        # Only the units within reach of an enemy are taken; the rest
        # (reinforcements, units at home) stay with the caller.
        reach = _f("W_MM_REACH", 15.0)
        fighters = [u for u in units if u.type_id != U.MEDIVAC
                    and (u.can_attack_ground or u.can_attack_air)
                    and min(e.distance_to(u) for e in foes) <= reach]
        acted: Set[int] = set()

        def bump(k):
            self.counts[k] = self.counts.get(k, 0) + 1

        if not fighters:
            return acted
        fx = sum(u.position.x for u in fighters) / len(fighters)
        fy = sum(u.position.y for u in fighters) / len(fighters)
        ucentre = Point2((fx, fy))
        near_foes = [e for e in foes if e.distance_to(ucentre) < reach + 8.0]
        if not near_foes:
            return acted
        medics = [u for u in units if u.type_id == U.MEDIVAC
                  and u.distance_to(ucentre) < reach]
        ex = sum(e.position.x for e in near_foes) / len(near_foes)
        ey = sum(e.position.y for e in near_foes) / len(near_foes)
        ecentre = Point2((ex, ey))
        # ── arrive together ─────────────────────────────────────────
        # Nobody is in the enemy's reach yet and the group is strung
        # out: the front holds just outside that reach until four fifths
        # of the group is within 7 of its centre, or 6 s have passed.
        if _on("W_MM_FORM") and len(fighters) >= 6:
            e_reach = max((e.ground_range + e.radius for e in near_foes
                           if e.ground_range > 0), default=0.0) + 0.5
            gaps = {u.tag: min(e.distance_to(u) for e in near_foes)
                    for u in fighters}
            d_front = min(gaps.values())
            together = sum(1 for u in fighters
                           if u.distance_to(ucentre) < 7.0) / len(fighters)
            waited = (now - self._form_since) if self._form_since else 0.0
            if (d_front > e_reach + 0.5 and together < 0.8
                    and waited < _f("W_MM_FORM_S", 6.0)
                    and now - self._form_done_t > 10.0):
                if self._form_since is None:
                    self._form_since = now
                hold_at = e_reach + 2.5
                for u in fighters:
                    if gaps[u.tag] < hold_at:
                        e = min(near_foes, key=lambda x: x.distance_to(u))
                        u.move(u.position.towards(e.position, -1.5))
                    elif gaps[u.tag] > hold_at + 2.0:
                        u.move(u.position.towards(ecentre, 2.0))
                    acted.add(u.tag)
                for m in medics:
                    m.move(ucentre)
                    acted.add(m.tag)
                bump("form")
                return acted
            if self._form_since is not None:
                self._form_since = None
                self._form_done_t = now
        # is this a real fight (worth Stim)?
        real_fight = len(near_foes) >= int(_f("W_MM_STIM_MIN_ENEMIES", 3))
        has_stim = UpgradeId.STIMPACK in bot.state.upgrades
        medic_e = [m for m in medics if m.energy >= 5]

        # ── Medivacs: behind the infantry, each on its own patient ──
        if medics and _on("W_MM_MEDIVAC"):
            back = ucentre.towards(ecentre, -_f("W_MM_MEDIVAC_BACK", 2.5))
            hurt = sorted((u for u in fighters if u.type_id in _BIO
                           and u.health < u.health_max - 5),
                          key=lambda u: u.health / u.health_max)
            taken: Set[int] = set()
            for m in medics:
                pick = None
                if m.energy >= 5:
                    for h in hurt:
                        if h.tag not in taken and m.distance_to(h) < 7.0:
                            pick = h
                            break
                if pick is not None:
                    taken.add(pick.tag)
                    m(AbilityId.MEDIVACHEAL_HEAL, pick)
                    bump("heal")
                elif m.distance_to(back) > 2.0:
                    m.move(back)
                acted.add(m.tag)

        # ── the wounded step back (only with a Medivac to go to) ────
        rotating: Set[int] = set()
        if medic_e and _on("W_MM_ROTATE"):
            frac = _f("W_MM_ROTATE_HP", 0.35)
            for u in fighters:
                if u.type_id not in _BIO:
                    continue
                last = self._last_hp.get(u.tag, u.health)
                hit = u.health < last - 0.5
                hp = u.health / max(1.0, u.health_max)
                until = self._back_until.get(u.tag, 0.0)
                if hp < frac and hit and now >= until:
                    self._back_until[u.tag] = until = now + _f(
                        "W_MM_ROTATE_S", 2.0)
                if now < until and hp < 0.6:
                    m = min(medic_e, key=lambda mm: mm.distance_to(u))
                    spot = m.position.towards(ecentre, -1.5)
                    u.move(spot)
                    rotating.add(u.tag)
                    acted.add(u.tag)
                    bump("rotate")
        for u in fighters:
            self._last_hp[u.tag] = u.health

        # ── split from Banelings ────────────────────────────────────
        fleeing: Set[int] = set()
        if _on("W_MM_SPLIT"):
            banes = [e for e in foes if e.type_id == U.BANELING]
            if banes:
                r_flee = _f("W_MM_BANE_R", 3.0)
                for u in fighters:
                    if u.tag in rotating or u.type_id not in _LIGHT_BIO:
                        continue
                    b = min(banes, key=lambda e: e.distance_to(u))
                    if b.distance_to(u) < r_flee:
                        u.move(u.position.towards(b.position, -3.0))
                        fleeing.add(u.tag)
                        acted.add(u.tag)
                        bump("split")

        # ── Stim ────────────────────────────────────────────────────
        if has_stim and real_fight and _on("W_MM_STIM"):
            for u in fighters:
                if u.type_id not in _BIO or self._stimmed(u):
                    continue
                cost = 10 if u.type_id == U.MARINE else 20
                floor = cost * 2.0
                if not any(m.distance_to(u) < 8.0 for m in medic_e):
                    floor = max(floor, 0.5 * u.health_max)
                if u.health <= floor:
                    continue
                e = min(near_foes, key=lambda x: x.distance_to(u))
                if e.distance_to(u) <= self._reach(u, e) + 2.0:
                    u(AbilityId.EFFECT_STIM_MARINE if u.type_id == U.MARINE
                      else AbilityId.EFFECT_STIM_MARAUDER)
                    bump("stim")

        # ── targets for ready weapons, no overkill ──────────────────
        planned: Dict[int, float] = {}
        hp_left = {e.tag: e.health + e.shield for e in near_foes}
        ready, waiting = [], []
        for u in fighters:
            if u.tag in rotating or u.tag in fleeing:
                continue
            (ready if u.weapon_cooldown <= step_frames else waiting).append(u)
        focus = _on("W_MM_FOCUS")
        options = {}
        for u in ready:
            opts = [e for e in near_foes if self._can_hit(u, e)
                    and u.distance_to(e) <= self._reach(u, e) + 0.3]
            options[u.tag] = opts
        # units with the fewest choices pick first
        for u in sorted(ready, key=lambda x: len(options[x.tag])):
            opts = options[u.tag]
            if not opts:
                self._advance(u, near_foes, target or ecentre, acted, bump)
                continue
            if not focus:
                e = min(opts, key=lambda x: x.distance_to(u))
                u.attack(e)
                acted.add(u.tag)
                continue
            best, best_s = None, -1e9
            for e in opts:
                d = self._dmg(u, e)
                left = hp_left[e.tag] - planned.get(e.tag, 0.0)
                if left <= 0:
                    s = -5.0 + 0.01 * d            # already dead on paper
                else:
                    # share of its remaining life this shot removes, more
                    # for a kill, times how much we want it gone
                    s = min(1.0, d / left) + (0.5 if d >= left else 0.0)
                    s += 0.15 * (1.0 - min(1.0, left / max(
                        1.0, e.health_max + e.shield_max)))
                    s *= _PRIORITY.get(e.type_id.name.upper(), 1.0)
                    s *= 0.6 + 0.4 * d / 20.0      # good weapon for it
                if s > best_s:
                    best, best_s = e, s
            planned[best.tag] = planned.get(best.tag, 0.0) + self._dmg(u, best)
            u.attack(best)
            acted.add(u.tag)
            bump("focus")

        # ── between shots: step forward, or kite ────────────────────
        stutter, kite = _on("W_MM_STUTTER"), _on("W_MM_KITE")
        for u in waiting:
            e = min(near_foes, key=lambda x: x.distance_to(u) - x.radius,
                    default=None)
            if e is None:
                self._advance(u, near_foes, target or ecentre, acted, bump)
                continue
            d = u.distance_to(e)
            mine = self._reach(u, e) if self._can_hit(u, e) else 0.0
            theirs = (e.air_range if u.is_flying else e.ground_range)
            theirs = theirs + u.radius + e.radius if theirs > 0 else 0.0
            if (kite and mine > theirs + 0.75 and theirs > 0
                    and d < mine - 0.4
                    and self._speed(u) >= 0.95 * self._speed(e)):
                u.move(u.position.towards(e.position, -2.0))
                acted.add(u.tag)
                bump("kite")
            elif stutter and (mine <= 0 or d > mine - 0.2):
                # out of reach of the nearest: close in while reloading
                tgt = min((x for x in near_foes if self._can_hit(u, x)),
                          key=lambda x: x.distance_to(u), default=None)
                if tgt is not None and u.distance_to(tgt) > self._reach(
                        u, tgt) - 0.2:
                    u.move(u.position.towards(tgt.position, 1.5))
                    acted.add(u.tag)
                    bump("step")
                else:
                    acted.add(u.tag)       # in reach: let it reload in place
            else:
                acted.add(u.tag)
        # forget the dead now and then
        if len(self._last_hp) > 400:
            alive = {u.tag for u in units}
            self._last_hp = {k: v for k, v in self._last_hp.items()
                             if k in alive}
            self._back_until = {k: v for k, v in self._back_until.items()
                                if k in alive}
        return acted

    def _advance(self, u, foes, target, acted, bump) -> None:
        """Nothing in reach: attack-move at the nearest enemy it can
        hit (or the given target)."""
        cand = [e for e in foes if self._can_hit(u, e)]
        if cand:
            e = min(cand, key=lambda x: x.distance_to(u))
            u.attack(e.position)
        else:
            u.attack(target)
        acted.add(u.tag)
        bump("advance")
