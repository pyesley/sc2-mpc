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
  dive      Against a sieged tank (it cannot shoot closer than 2):
            while reloading, a unit whose nearest enemy is that tank
            runs in under its gun instead of standing in its kill zone;
            nobody steps back to heal inside a sieged tank's reach.
  form      Arrive together: while nobody is under fire yet and the
            group is strung out, the front waits just outside the
            enemy's reach for the rest (at most W_MM_FORM_S, 6 s).

Each part has a switch (W_MM_STIM, W_MM_FOCUS, W_MM_STUTTER, W_MM_KITE,
W_MM_MEDIVAC, W_MM_ROTATE, W_MM_SPLIT, W_MM_FORM, W_MM_DIVE; "0" turns it off) so the arena
(mining/arena.py, control "machine", or "machine-kite-rotate" to switch
parts off) can show what each one adds. Nothing here decides whether to
fight at all; that stays with the attack gate and the recall rules.

What the arena showed (Nov 28 2026, 288 fights: Marine/Marauder/Medivac
groups against three Zerg armies, each part switched off in turn; full
controller +0.88 in a single clash): without Stim +0.59, without kiting
+0.65, without focus fire +0.78; switching off stutter, split, Medivac
handling or rotation changed nothing measurable (+0.87 to +0.90). Those
four stay switchable but have not earned their place yet.

Data, rebuilt each step: arrays of our fighters and the enemies near
them (position, radius, ranges, weapon timer, health, speed), the
distance matrix between the two, a reach matrix (who can hit whom from
where it stands), a damage table per pair of unit types, and a ledger
of damage already promised to each enemy this step. Per-unit memory
(last health, "stepping back until") is keyed by unit tag.

The bot uses it by default; W_MICRO_MACHINE=0 goes back to the old
fight control. 440 games against Harder (Nov 28 2026, rounds 3-6):
145 of 176 won with it against 119 of 176 without (p = 0.002); with
the regroup rule (W_ALLOUT_RECALL) 76 of 88 against 57 of 88 for
neither.
"""

from __future__ import annotations

import os
from typing import Dict, List, Optional, Set, Tuple

import numpy as np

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
    return os.environ.get("W_MICRO_MACHINE", "1") == "1"


def _on(name: str) -> bool:
    return os.environ.get(name, "1") != "0"


# W_MM_ASSUME_UP=1 (off by default; "range" = reach only, "speed" =
# speed only): judge an enemy's reach and speed as if it had its
# upgrades. The game tells us an enemy unit's reach
# and speed without them, so a Marauder (reach 6) backs away from a
# Hydralisk it believes has reach 5 when, with Grooved Spines, it has 6,
# and Marines try to walk away from Zerglings that are faster than they
# are. Seen in the arena, Nov 28 2026: 30 Marines, 10 Marauders, 6
# Medivacs lost to 22 Roaches and 12 upgraded Hydralisks with the last
# Marauders stepping back from Hydralisks they could not out-range.
# Arena, 8 fights x 6 runs (tag `assumeup`): reach and speed together
# +0.08 against a Hydralisk-heavy army but -0.31 against Zerglings and
# Banelings (stepping back from Zerglings pays although they are
# faster); reach only +0.08 against Hydralisks, -0.05 when they have no
# upgrade, nothing elsewhere. Not worth a default: left off.
_FOE_RANGE_UP = {U.HYDRALISK: 1.0, U.COLOSSUS: 2.0}
_FOE_SPEED_UPS = {UpgradeId.ZERGLINGMOVEMENTSPEED, UpgradeId.CENTRIFICALHOOKS,
                  UpgradeId.GLIALRECONSTITUTION,
                  UpgradeId.EVOLVEMUSCULARAUGMENTS, UpgradeId.CHARGE}


def _assume_up() -> Tuple[bool, bool]:
    """(reach, speed) judged as if upgraded."""
    v = os.environ.get("W_MM_ASSUME_UP", "0")
    return v in ("1", "range"), v in ("1", "speed")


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
        self._dmg_cache: Dict[Tuple, float] = {}
        self._dmg_cache_t: float = -1e9

    # ── helpers ──────────────────────────────────────────────────────
    @staticmethod
    def _stimmed(u) -> bool:
        b = u.buffs
        return BuffId.STIMPACK in b or BuffId.STIMPACKMARAUDER in b

    @staticmethod
    def _speed(u, foe_upgraded: bool = False) -> float:
        try:
            if foe_upgraded:
                return float(u.calculate_speed(_FOE_SPEED_UPS))
            return float(u.real_speed)
        except Exception:
            return float(u.movement_speed)

    def _dmg(self, u, e) -> float:
        """Damage of one shot of u on e (bonus, upgrades and armour
        included), cached per pair of unit types for a few seconds."""
        k = (u.type_id, e.type_id)
        d = self._dmg_cache.get(k)
        if d is None:
            try:
                d = float(u.calculate_damage_vs_target(e)[0])
            except Exception:
                d = 0.0
            if d <= 0:
                d = 6.0
            self._dmg_cache[k] = d
        return d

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
        # W_DETECT=1: an enemy that is cloaked or burrowed and not
        # revealed cannot be targeted; an attack order on it is refused
        # and the unit stands. Leave such enemies out until a scan or a
        # turret reveals them (mining/detection.py).
        if os.environ.get("W_DETECT", "1") == "1":
            foes = [e for e in foes if e.can_be_attacked]
        if not foes:
            return set()
        units = [u for u in army if u.tag not in skip_tags
                 and u.type_id not in _NO_CONTROL]
        cand = [u for u in units if u.type_id != U.MEDIVAC
                and (u.can_attack_ground or u.can_attack_air)]
        acted: Set[int] = set()
        if not cand:
            return acted
        now = float(bot.time)
        if now - self._dmg_cache_t > 5.0:       # upgrades may have landed
            self._dmg_cache, self._dmg_cache_t = {}, now
        step_frames = float(getattr(bot.client, "game_step", 4))

        def bump(k):
            self.counts[k] = self.counts.get(k, 0) + 1

        # ── arrays ──────────────────────────────────────────────────
        P = np.array([(u.position.x, u.position.y) for u in cand], float)
        Q = np.array([(e.position.x, e.position.y) for e in foes], float)
        D = np.hypot(P[:, None, 0] - Q[None, :, 0],
                     P[:, None, 1] - Q[None, :, 1])
        # Only the units within reach of an enemy are taken; the rest
        # (reinforcements, units at home) stay with the caller.
        reach = _f("W_MM_REACH", 15.0)
        keep = np.nonzero(D.min(axis=1) <= reach)[0]
        if keep.size == 0:
            return acted
        fighters = [cand[i] for i in keep]
        P, D = P[keep], D[keep]
        uc = P.mean(axis=0)
        ucentre = Point2((float(uc[0]), float(uc[1])))
        fk = np.nonzero(np.hypot(Q[:, 0] - uc[0], Q[:, 1] - uc[1])
                        < reach + 8.0)[0]
        if fk.size == 0:
            return acted
        near = [foes[j] for j in fk]
        Q, D = Q[fk], D[:, fk]
        ec = Q.mean(axis=0)
        ecentre = Point2((float(ec[0]), float(ec[1])))
        F, E = len(fighters), len(near)
        ru = np.array([u.radius for u in fighters])
        re_ = np.array([e.radius for e in near])
        e_fly = np.array([e.is_flying for e in near])
        u_fly = np.array([u.is_flying for u in fighters])
        rg = np.array([u.ground_range for u in fighters])
        ra = np.array([u.air_range for u in fighters])
        cg = np.array([u.can_attack_ground for u in fighters])
        ca = np.array([u.can_attack_air for u in fighters])
        # R[f, e]: distance from which f hits e; CAN[f, e]: can f hit e
        R = (np.where(e_fly[None, :], ra[:, None], rg[:, None])
             + ru[:, None] + re_[None, :])
        CAN = np.where(e_fly[None, :], ca[:, None], cg[:, None])
        e_gr = np.array([e.ground_range for e in near])
        e_ar = np.array([e.air_range for e in near])
        assume_rng, assume_up = _assume_up()
        if assume_rng:
            bonus = np.array([_FOE_RANGE_UP.get(e.type_id, 0.0)
                              for e in near])
            e_gr = e_gr + bonus * (e_gr > 0)
            e_ar = e_ar + bonus * (e_ar > 0)
        gap = D.min(axis=1)                      # to the nearest enemy
        nn = (D - re_[None, :]).argmin(axis=1)   # nearest by its edge
        medics = [u for u in units if u.type_id == U.MEDIVAC
                  and u.distance_to(ucentre) < reach]
        medic_e = [m for m in medics if m.energy >= 5]
        # sieged tanks: who is inside their reach (13), nearest one
        sj = [j for j, e in enumerate(near)
              if e.type_id == U.SIEGETANKSIEGED]
        under_guns = (D[:, sj].min(axis=1) <= 13.5 if sj
                      else np.zeros(F, bool))
        dive = _on("W_MM_DIVE") and bool(sj)

        # ── arrive together ─────────────────────────────────────────
        # Nobody is in the enemy's reach yet and the group is strung
        # out: the front holds just outside that reach until four fifths
        # of the group is within 7 of its centre, or 6 s have passed.
        if _on("W_MM_FORM") and F >= 6:
            has_g = e_gr > 0
            e_reach = (float((e_gr + re_)[has_g].max()) if has_g.any()
                       else 0.0) + 0.5
            together = float((np.hypot(P[:, 0] - uc[0], P[:, 1] - uc[1])
                              < 7.0).mean())
            waited = (now - self._form_since) if self._form_since else 0.0
            if (float(gap.min()) > e_reach + 0.5 and together < 0.8
                    and waited < _f("W_MM_FORM_S", 6.0)
                    and now - self._form_done_t > 10.0):
                if self._form_since is None:
                    self._form_since = now
                hold_at = e_reach + 2.5
                for i, u in enumerate(fighters):
                    if gap[i] < hold_at:
                        u.move(u.position.towards(near[nn[i]].position, -1.5))
                    elif gap[i] > hold_at + 2.0:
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

        real_fight = E >= int(_f("W_MM_STIM_MIN_ENEMIES", 3))
        has_stim = UpgradeId.STIMPACK in bot.state.upgrades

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
        busy = np.zeros(F, bool)                 # rotating or fleeing
        if medic_e and _on("W_MM_ROTATE"):
            frac = _f("W_MM_ROTATE_HP", 0.35)
            for i, u in enumerate(fighters):
                if u.type_id not in _BIO:
                    continue
                if dive and under_guns[i]:
                    continue        # stepping back does not leave a
                                    # sieged tank's reach
                hit = u.health < self._last_hp.get(u.tag, u.health) - 0.5
                hp = u.health / max(1.0, u.health_max)
                until = self._back_until.get(u.tag, 0.0)
                if hp < frac and hit and now >= until:
                    self._back_until[u.tag] = until = now + _f(
                        "W_MM_ROTATE_S", 2.0)
                if now < until and hp < 0.6:
                    m = min(medic_e, key=lambda mm: mm.distance_to(u))
                    u.move(m.position.towards(ecentre, -1.5))
                    busy[i] = True
                    acted.add(u.tag)
                    bump("rotate")
        for u in fighters:
            self._last_hp[u.tag] = u.health

        # ── split from Banelings ────────────────────────────────────
        if _on("W_MM_SPLIT"):
            bj = [j for j, e in enumerate(near) if e.type_id == U.BANELING]
            if bj:
                Db = D[:, bj]
                r_flee = _f("W_MM_BANE_R", 3.0)
                for i, u in enumerate(fighters):
                    if busy[i] or u.type_id not in _LIGHT_BIO:
                        continue
                    k = int(Db[i].argmin())
                    if Db[i, k] < r_flee:
                        u.move(u.position.towards(near[bj[k]].position, -3.0))
                        busy[i] = True
                        acted.add(u.tag)
                        bump("split")

        # ── Stim ────────────────────────────────────────────────────
        if has_stim and real_fight and _on("W_MM_STIM"):
            for i, u in enumerate(fighters):
                if u.type_id not in _BIO or self._stimmed(u):
                    continue
                cost = 10 if u.type_id == U.MARINE else 20
                floor = cost * 2.0
                if not any(m.distance_to(u) < 8.0 for m in medic_e):
                    floor = max(floor, 0.5 * u.health_max)
                if u.health <= floor:
                    continue
                if D[i, nn[i]] <= R[i, nn[i]] + 2.0:
                    u(AbilityId.EFFECT_STIM_MARINE if u.type_id == U.MARINE
                      else AbilityId.EFFECT_STIM_MARAUDER)
                    bump("stim")

        # ── targets for ready weapons, no overkill ──────────────────
        hp_left = np.array([e.health + e.shield for e in near], float)
        hp_max = np.array([max(1.0, e.health_max + e.shield_max)
                           for e in near], float)
        prio = np.array([_PRIORITY.get(e.type_id.name.upper(), 1.0)
                         for e in near], float)
        planned = np.zeros(E)
        cd = np.array([u.weapon_cooldown for u in fighters], float)
        IN = CAN & (D <= R + 0.3)               # in reach right now
        n_opt = IN.sum(axis=1)
        focus = _on("W_MM_FOCUS")
        # Where a unit with nothing in reach walks. Until Nov 28 2026
        # this read `target or ecentre`, and the truth value of a Point2
        # built from numpy numbers (what the attack branch passes: the
        # approach waypoint) raises TypeError. Units with no target are
        # handled first, so in an attack the whole step was thrown away
        # whenever one ready unit had nothing in reach, and the army
        # fell back to plain attack-move: 442 times in one test game.
        # W_MM_OLD_TARGET_BUG=1 brings the error back, to measure it.
        if os.environ.get("W_MM_OLD_TARGET_BUG", "0") == "1":
            aim = target or ecentre
        elif target is None:
            aim = ecentre
        else:
            tp = getattr(target, "position", target)
            aim = Point2((float(tp[0]), float(tp[1])))
        ready = [i for i in range(F) if not busy[i] and cd[i] <= step_frames]
        waiting = [i for i in range(F) if not busy[i] and cd[i] > step_frames]
        # units with the fewest choices pick first
        for i in sorted(ready, key=lambda k: n_opt[k]):
            u = fighters[i]
            opts = np.nonzero(IN[i])[0]
            if opts.size == 0:
                self._advance(u, i, near, D, CAN, aim, acted, bump)
                continue
            if not focus:
                j = int(opts[D[i, opts].argmin()])
                u.attack(near[j])
                acted.add(u.tag)
                continue
            best, best_s, best_d = -1, -1e9, 0.0
            for j in opts:
                d = self._dmg(u, near[j])
                left = hp_left[j] - planned[j]
                if left <= 0:
                    sc = -5.0 + 0.01 * d            # already dead on paper
                else:
                    # share of its remaining life this shot removes, more
                    # for a kill, times how much we want it gone
                    sc = min(1.0, d / left) + (0.5 if d >= left else 0.0)
                    sc += 0.15 * (1.0 - min(1.0, left / hp_max[j]))
                    sc *= prio[j]
                    sc *= 0.6 + 0.4 * d / 20.0      # good weapon for it
                if sc > best_s:
                    best, best_s, best_d = int(j), sc, d
            planned[best] += best_d
            u.attack(near[best])
            acted.add(u.tag)
            bump("focus")

        # ── between shots: step forward, or kite ────────────────────
        stutter, kite = _on("W_MM_STUTTER"), _on("W_MM_KITE")
        for i in waiting:
            u = fighters[i]
            j = int(nn[i])
            e = near[j]
            d = D[i, j]
            mine = R[i, j] if CAN[i, j] else 0.0
            theirs = e_ar[j] if u_fly[i] else e_gr[j]
            theirs = theirs + ru[i] + re_[j] if theirs > 0 else 0.0
            if (dive and not u_fly[i] and e.type_id == U.SIEGETANKSIEGED
                    and d > ru[i] + re_[j] + 0.6):
                u.move(e.position)              # in under its gun
                acted.add(u.tag)
                bump("dive")
            elif (kite and theirs > 0 and mine > theirs + 0.75
                    and d < mine - 0.4
                    and self._speed(u) >= 0.95 * self._speed(
                        e, assume_up)):
                u.move(u.position.towards(e.position, -2.0))
                acted.add(u.tag)
                bump("kite")
            elif stutter and (mine <= 0 or d > mine - 0.2):
                # out of reach of the nearest: close in while reloading
                hit = np.nonzero(CAN[i])[0]
                if hit.size:
                    k = int(hit[D[i, hit].argmin()])
                    if D[i, k] > R[i, k] - 0.2:
                        u.move(u.position.towards(near[k].position, 1.5))
                        bump("step")
                acted.add(u.tag)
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

    @staticmethod
    def _advance(u, i, near, D, CAN, target, acted, bump) -> None:
        """Nothing in reach: attack-move at the nearest enemy it can
        hit (or the given target)."""
        hit = np.nonzero(CAN[i])[0]
        if hit.size:
            k = int(hit[D[i, hit].argmin()])
            u.attack(near[k].position)
        else:
            u.attack(target)
        acted.add(u.tag)
        bump("advance")
