"""M3 — Per-unit tactical primitives applied during engagement.

Three primitives, each independently env-gated:

  W_MICRO_STUTTER_DISABLE       skip kite stutter-step
  W_MICRO_RETREAT_DISABLE       skip retreat-injured
  W_MICRO_FOCUSFIRE_DISABLE     skip focus-fire targeting

Each primitive is a pure function over (bot, units, target/enemy_units)
that issues unit commands and returns the set of unit tags it acted on.
Tags are accumulated by the dispatcher to suppress the fallback
attack-move loop.

Design principles:
  - Idempotent across step calls — re-issuing the same command in
    successive frames is fine.
  - Cheap — no scans of the full map; locality only.
  - Read-only on bot state.
"""

from __future__ import annotations

import os
from typing import Optional, Set

from sc2.position import Point2

from . import micro_data as md


# ── env knobs ────────────────────────────────────────────────

def _disabled(name: str) -> bool:
    return os.environ.get(name, "0") == "1"


def _f(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, str(default)))
    except ValueError:
        return default


# ── stutter-step (kiting) ────────────────────────────────────

def stutter_step(bot, my_units, enemy_units) -> Set[int]:
    """Stutter-step kite: for each ranged unit, alternate between
    attacking when weapon is ready and back-stepping while on cooldown.

    Calibrated parameters (Dec 2025):
      - kite distance = range - 1.0 (stay near max range, not close in)
      - only stutter if our_speed > enemy_speed (otherwise futile)
      - skip stutter if cooldown < 0.2s (about to fire — don't waste it)
      - when target HP is low (<= shot_dmg), prefer attack to finish kill
      - back-step distance scales with weapon range
    """
    if _disabled("W_MICRO_STUTTER_DISABLE"):
        return set()
    if not my_units or not enemy_units:
        return set()

    # Dialed back from 1.0 → 0.5 after pro suite showed too-aggressive
    # kite reduced damage output: marines kept at near-max-range never
    # closed in to apply pressure. 0.5 lets us stay close enough to
    # focus-fire while still capturing some kite benefit.
    kite_margin = _f("W_MICRO_KITE_MARGIN", 0.5)
    cd_skip_threshold = _f("W_MICRO_STUTTER_CD_SKIP", 0.2)

    acted: Set[int] = set()
    for u in my_units:
        try:
            r = u.ground_range
        except AttributeError:
            r = md.range_of(u.type_id.name)
        if r < 3.0:
            continue   # melee — no kiting
        # Find closest enemy
        try:
            en = enemy_units.closest_to(u)
        except (ValueError, IndexError):
            continue
        d = u.distance_to(en)
        if d > r + 2.0:
            continue   # nothing near to kite

        # Speed differential check — kiting only works if we're faster
        try:
            us_speed = u.movement_speed
        except AttributeError:
            us_speed = md.speed_of(u.type_id.name)
        try:
            en_speed = en.movement_speed
        except AttributeError:
            en_speed = md.speed_of(en.type_id.name)
        if us_speed <= en_speed and d < r - kite_margin:
            # We can't outrun the enemy + we're already too close.
            # Don't try to stutter — just attack to maximize damage.
            try:
                u.attack(en)
                acted.add(u.tag)
            except Exception:
                pass
            continue

        cooldown = getattr(u, "weapon_cooldown", 0) or 0
        # If weapon is about to fire, don't interrupt with a move
        if 0 < cooldown <= cd_skip_threshold:
            try:
                u.attack(en)
                acted.add(u.tag)
            except Exception:
                pass
            continue

        if cooldown > 0 and d < r - kite_margin:
            # On cooldown + too close → back-step at near-max-range.
            # Scale the back-step distance with weapon range so longer-
            # ranged units (Marauder, Cyclone) take bigger steps.
            step = max(1.5, r * 0.3)
            away = u.position.towards(en.position, -step)
            u.move(Point2(away))
            acted.add(u.tag)
        elif cooldown <= 0:
            # Weapon ready → attack the closest in-range threat.
            u.attack(en)
            acted.add(u.tag)
    return acted


# ── retreat-injured ──────────────────────────────────────────

def retreat_injured(bot, my_units, enemy_units) -> Set[int]:
    """Units below HP_THRESHOLD pull back. If a Medivac is friendly,
    move toward it; otherwise toward home.

    HP threshold default 30%. Only applied to bio (Marines/Marauders);
    armored mech doesn't retreat the same way."""
    if _disabled("W_MICRO_RETREAT_DISABLE"):
        return set()

    threshold = _f("W_MICRO_RETREAT_HP_FRAC", 0.30)
    bio_only = os.environ.get("W_MICRO_RETREAT_BIO_ONLY", "1") == "1"

    if not my_units:
        return set()

    # Find friendly medivacs once
    medivacs = [u for u in my_units
                 if u.type_id.name.upper() == "MEDIVAC"]
    home = bot.start_location

    acted: Set[int] = set()
    for u in my_units:
        n = u.type_id.name.upper()
        if n == "MEDIVAC":
            continue
        if bio_only and n not in ("MARINE", "MARAUDER", "REAPER", "GHOST"):
            continue
        try:
            hp_max = u.health_max
            hp_now = u.health
        except AttributeError:
            continue
        if hp_max <= 0:
            continue
        if hp_now / hp_max > threshold:
            continue
        # Pick destination: nearest medivac, else home.
        dest = None
        if medivacs:
            mv = min(medivacs, key=lambda m: m.distance_to(u))
            dest = mv.position
        else:
            dest = home
        # If there's an enemy near, retreat AWAY from it (don't run
        # straight through the line).
        try:
            en = enemy_units.closest_to(u) if enemy_units else None
        except Exception:
            en = None
        if en is not None and u.distance_to(en) < 6:
            # Step away from enemy first.
            away = u.position.towards(en.position, -2.5)
            u.move(Point2(away))
        else:
            u.move(dest)
        acted.add(u.tag)
    return acted


# ── focus-fire ───────────────────────────────────────────────

def focus_fire(bot, my_units, enemy_units) -> Set[int]:
    """Concentrate idle attackers on the highest-priority enemy in range.

    Priority = (lowest current HP) × (highest DPS class) × (closest).
    For each unit with a ready weapon and an in-range target list,
    assign attack on the priority pick.

    Cheap heuristic: rank enemies by (HP / threat_score). Lower
    HP/threat = more bang per shot.
    """
    if _disabled("W_MICRO_FOCUSFIRE_DISABLE"):
        return set()
    if not my_units or not enemy_units:
        return set()

    # Sort enemies by priority (lowest HP/dps_class ratio = best target)
    def threat(u):
        n = u.type_id.name.upper()
        # Use the highest of {default, light, armored} — as a unit-power proxy
        table = md.DPS.get(n, {"default": 1.0})
        return max(table.values()) or 1.0

    def priority(en):
        try:
            hp_now = en.health + (getattr(en, "shield", 0) or 0)
        except AttributeError:
            hp_now = 50
        return hp_now / max(threat(en), 1.0)

    sorted_enemies = sorted(enemy_units, key=priority)
    if not sorted_enemies:
        return set()

    acted: Set[int] = set()
    for u in my_units:
        try:
            r = u.ground_range
        except AttributeError:
            r = md.range_of(u.type_id.name)
        cooldown = getattr(u, "weapon_cooldown", 0) or 0
        if cooldown > 0:
            continue
        # Find best enemy within range
        for en in sorted_enemies:
            if u.distance_to(en) <= r + 0.5:
                u.attack(en)
                acted.add(u.tag)
                break
    return acted


# ── Marine split (vs AoE) ────────────────────────────────────

# Enemy types whose AoE attacks make spreading clearly worth weakening
# focus-fire. Pruned to "true splash-vs-bio counters" only — units like
# Liberator/Lurker/SiegeTank/Tempest are line-of-fire not radius-AoE
# and pre-suite testing showed split HURTS in those matchups by
# scattering our DPS instead of preserving it.
_AOE_THREAT_NAMES = {
    "Baneling",            # 35 splash dmg vs light
    "Colossus",            # 24 line splash vs light
    "HighTemplar",         # 80 dmg storm in 1.5 radius
    "Disruptor",           # 145 nova dmg in 1.5 radius
    "Archon",              # 35 splash vs biological
}

# Bio units that benefit from spreading (light-armor, tightly clumped
# by default)
_SPLITTABLE = {"Marine", "Reaper", "Marauder"}


def marine_split(bot, my_units, enemy_units,
                  trigger_radius: float = 12.0,
                  spread_radius: float = 4.0) -> Set[int]:
    """When AoE threats are within `trigger_radius`, fan out splittable
    bio units around their centroid by spread_radius.

    Each unit moves to a deterministic offset (based on its tag) from
    the centroid, so they spread evenly and don't all move to the
    same point.

    Returns set of unit tags that received a split-move command.
    """
    if _disabled("W_MICRO_SPLIT_DISABLE"):
        return set()
    if not my_units or not enemy_units:
        return set()

    # Are there AoE threats nearby?
    threats = [e for e in enemy_units
                if e.type_id.name in _AOE_THREAT_NAMES]
    if not threats:
        return set()
    splittable = [u for u in my_units
                   if u.type_id.name in _SPLITTABLE]
    if len(splittable) < 4:
        # Below 4 units, splitting is pointless.
        return set()

    # Centroid of splittable units
    cx = sum(u.position.x for u in splittable) / len(splittable)
    cy = sum(u.position.y for u in splittable) / len(splittable)
    # Trigger only if at least one threat is within trigger_radius of
    # the centroid (otherwise no need to split).
    in_range = False
    for t in threats:
        d = ((t.position.x - cx) ** 2 + (t.position.y - cy) ** 2) ** 0.5
        if d <= trigger_radius:
            in_range = True
            break
    if not in_range:
        return set()

    # Find a "safe" direction — away from the threat centroid
    tcx = sum(t.position.x for t in threats) / len(threats)
    tcy = sum(t.position.y for t in threats) / len(threats)
    # Direction from threat to us, normalized
    dx, dy = cx - tcx, cy - tcy
    norm = max((dx * dx + dy * dy) ** 0.5, 1e-3)
    away_x, away_y = dx / norm, dy / norm
    # Perp axis for spreading
    perp_x, perp_y = -away_y, away_x

    import math
    acted: Set[int] = set()
    n = len(splittable)
    splittable_sorted = sorted(splittable, key=lambda u: u.tag)
    for i, u in enumerate(splittable_sorted):
        # Spread along perpendicular axis: i in [0, n) → t in [-1, 1]
        t = (2 * i / max(n - 1, 1)) - 1.0
        offset_x = perp_x * t * spread_radius
        offset_y = perp_y * t * spread_radius
        # Step slightly away from threat too (back off)
        target_x = u.position.x + offset_x + away_x * 1.0
        target_y = u.position.y + offset_y + away_y * 1.0
        try:
            from sc2.position import Point2
            u.attack(Point2((target_x, target_y)))
            acted.add(u.tag)
        except Exception:
            pass
    return acted


# ── Ghost EMP cast ───────────────────────────────────────────

# Casters whose energy we want to drain (all have spells that hurt us)
_PRIORITY_EMP_TARGETS = {
    "HighTemplar", "Sentry", "Templar", "Mothership",
    "MothershipCore", "DarkTemplar",   # secondary
}
# Other Protoss units we'd happily drain shields on (cluster check)
_SECONDARY_EMP_TARGETS = {
    "Stalker", "Adept", "Zealot", "Immortal", "Colossus",
    "Archon", "Phoenix", "VoidRay", "Tempest", "Carrier",
    "Disruptor", "Oracle",
}


def ghost_emp_cast(bot, my_units, enemy_units) -> Set[int]:
    """Cast EMP from Ghosts on the best caster cluster.

    Priority targets: HighTemplar (drain energy → no Storm), Sentry,
    Mothership (no Mass Recall, etc.). Secondary targets: clusters of
    Protoss units (drain shields).

    Each Ghost with energy ≥ 75 fires one EMP. Cooldown handled by
    SC2's energy regen (can't double-cast).

    Returns set of Ghost tags that fired EMP this step.
    """
    if _disabled("W_MICRO_EMP_DISABLE"):
        return set()
    if not my_units or not enemy_units:
        return set()
    from sc2.ids.ability_id import AbilityId

    ghosts = [u for u in my_units
              if u.type_id.name.upper() in ("GHOST",)]
    if not ghosts:
        return set()
    # EMP energy cost = 75; EMP range = 10; EMP radius = 1.5
    casters = [e for e in enemy_units
               if e.type_id.name in _PRIORITY_EMP_TARGETS]
    secondary = [e for e in enemy_units
                  if e.type_id.name in _SECONDARY_EMP_TARGETS]

    acted: Set[int] = set()
    for ghost in ghosts:
        try:
            energy = float(getattr(ghost, "energy", 0) or 0)
        except Exception:
            continue
        if energy < 75:
            continue
        best_target = None
        best_score = 0
        # First: any caster within range? If so, target the cluster
        # densest in casters.
        if casters:
            for c in casters:
                if ghost.distance_to(c) > 10.0:
                    continue
                # Score: 10× casters within radius + 1× secondary within radius
                n_cast = sum(1 for c2 in casters
                              if c.distance_to(c2) < 1.5)
                n_sec = sum(1 for s in secondary
                             if c.distance_to(s) < 1.5)
                score = n_cast * 10 + n_sec
                if score > best_score:
                    best_score = score
                    best_target = c.position
        # If no priority caster nearby, EMP a dense secondary cluster
        if best_target is None and len(secondary) >= 3:
            for s in secondary:
                if ghost.distance_to(s) > 10.0:
                    continue
                n = sum(1 for s2 in secondary
                         if s.distance_to(s2) < 1.5)
                if n >= 3 and n > best_score:
                    best_score = n
                    best_target = s.position
        if best_target is None:
            continue
        try:
            ghost(AbilityId.EMP_EMP, best_target)
            acted.add(ghost.tag)
        except Exception as e:
            # Don't spam — silent if cast fails
            pass
    return acted


# ── stim trigger ─────────────────────────────────────────────

def stim_on_contact(bot, my_units, enemy_units) -> Set[int]:
    """Pop stim on Marines / Marauders when an enemy is within +2 of
    weapon range. One stim per unit; the bot's stim ability respects
    its own cooldown / HP-cost. Skip units below 50% HP (dying anyway).
    """
    if _disabled("W_MICRO_STIM_DISABLE"):
        return set()
    if not my_units or not enemy_units:
        return set()
    from sc2.ids.ability_id import AbilityId
    from sc2.ids.buff_id import BuffId
    acted: Set[int] = set()
    for u in my_units:
        n = u.type_id.name.upper()
        if n not in ("MARINE", "MARAUDER"):
            continue
        # Skip if already stimmed
        try:
            buffs = u.buffs
            if BuffId.STIMPACK in buffs or BuffId.STIMPACKMARAUDER in buffs:
                continue
        except Exception:
            pass
        # Need 50%+ HP to pay the stim cost
        try:
            if u.health / u.health_max < 0.5:
                continue
        except Exception:
            pass
        try:
            en = enemy_units.closest_to(u)
        except (ValueError, IndexError):
            continue
        try:
            r = u.ground_range
        except AttributeError:
            r = md.range_of(n)
        if u.distance_to(en) <= r + 2.0:
            ab = (AbilityId.EFFECT_STIM_MARINE if n == "MARINE"
                   else AbilityId.EFFECT_STIM_MARAUDER)
            try:
                u(ab)
                acted.add(u.tag)
            except Exception:
                pass
    return acted
