"""SC2 unit data for the micro layer.

Hand-curated tables covering the units our bot fights for or against.
LotV "Faster" speed; values from liquipedia.

Three related tables:

    HP[unit]            — hit points (incl. plasma shields baked in for
                          Protoss; works because we use HP·DPS as a
                          combat-value proxy, not a literal HP read).
    DPS[unit][target_armor_class]
                        — effective single-target DPS against a target
                          of the given armor class. Includes per-attack
                          bonuses (e.g. Marauder vs armored).
    ARMOR_CLASS[unit]   — what bucket this unit drops into when targeted.

    RANGE[unit]         — weapon ground range (or 0 = melee).
    SPEED[unit]         — base movement speed (game-units / second).
    ROLE[unit]          — formation slot ∈ {FRONT, MID, REAR, HEALER,
                          CASTER, SIEGE, AIR, WORKER, OTHER}.

Rationale for the armor buckets (light / armored / massive / biological):
SC2 has bonus damage by armor type — Marauder hits +10 vs armored,
Hellbat hits +12 vs light, etc. We collapse the full bonus-damage table
into "what's the single-target DPS this unit deals against a target of
class X." For unknown targets we fall back to `default`.

We bias HP·DPS as the "combat value" of one unit. Scaling: across
ranged units the implicit Lanchester-square advantage shows up as the
HP·DPS sum favoring the side with better composition. For melee we
under-count slightly (no surround-bonus) — acceptable for v1.
"""

from __future__ import annotations

from typing import Dict, Optional


# Armor class buckets:
#   "light", "armored", "biological", "massive", "structure", "air_light",
#   "air_armored", "default"
# A unit can carry multiple tags in real SC2; we pick the most-bonus-
# attracting one for simplicity.

ARMOR_CLASS: Dict[str, str] = {
    # Terran
    "SCV": "light",
    "MARINE": "light",
    "MARAUDER": "armored",
    "REAPER": "light",
    "GHOST": "light",
    "HELLION": "light",
    "HELLIONTANK": "armored",        # Hellbat morph
    "WIDOWMINE": "light",
    "CYCLONE": "armored",
    "SIEGETANK": "armored",
    "SIEGETANKSIEGED": "armored",
    "THOR": "armored",
    "MEDIVAC": "air_armored",
    "VIKINGFIGHTER": "air_armored",
    "VIKINGASSAULT": "armored",
    "BANSHEE": "air_light",
    "RAVEN": "air_light",
    "BATTLECRUISER": "air_armored",
    "LIBERATOR": "air_armored",
    "LIBERATORAG": "air_armored",
    "MULE": "light",
    # Zerg
    "DRONE": "light",
    "QUEEN": "biological",
    "ZERGLING": "light",
    "BANELING": "biological",
    "ROACH": "armored",
    "RAVAGER": "biological",
    "HYDRALISK": "light",
    "LURKER": "armored",
    "LURKERMP": "armored",
    "LURKERMPBURROWED": "armored",
    "INFESTOR": "armored",
    "INFESTORTERRAN": "light",
    "ULTRALISK": "armored",
    "MUTALISK": "air_light",
    "CORRUPTOR": "air_armored",
    "BROODLORD": "air_massive",
    "BROODLING": "light",
    "VIPER": "air_armored",
    "SWARMHOSTMP": "armored",
    "OVERSEER": "air_armored",
    "OVERLORD": "air_armored",
    # Protoss
    "PROBE": "light",
    "ZEALOT": "light",
    "STALKER": "armored",
    "ADEPT": "light",
    "SENTRY": "light",
    "HIGHTEMPLAR": "light",
    "DARKTEMPLAR": "light",
    "ARCHON": "biological",
    "IMMORTAL": "armored",
    "COLOSSUS": "armored",
    "DISRUPTOR": "armored",
    "OBSERVER": "air_light",
    "WARPPRISM": "air_armored",
    "PHOENIX": "air_light",
    "VOIDRAY": "air_armored",
    "ORACLE": "air_armored",
    "TEMPEST": "air_armored",
    "CARRIER": "air_armored",
    "MOTHERSHIP": "air_armored",
}


# Hit points (with shields rolled in for Protoss). Worker baseline 45.
HP: Dict[str, int] = {
    # Terran
    "SCV": 45, "MARINE": 45, "MARAUDER": 125, "REAPER": 60, "GHOST": 100,
    "HELLION": 90, "HELLIONTANK": 135, "WIDOWMINE": 90, "CYCLONE": 110,
    "SIEGETANK": 175, "SIEGETANKSIEGED": 175, "THOR": 400,
    "MEDIVAC": 150, "VIKINGFIGHTER": 135, "VIKINGASSAULT": 135,
    "BANSHEE": 140, "RAVEN": 140, "BATTLECRUISER": 550,
    "LIBERATOR": 180, "LIBERATORAG": 180, "MULE": 60,
    # Zerg
    "DRONE": 40, "QUEEN": 175, "ZERGLING": 35, "BANELING": 30,
    "ROACH": 145, "RAVAGER": 120, "HYDRALISK": 90,
    "LURKER": 200, "LURKERMP": 200, "LURKERMPBURROWED": 200,
    "INFESTOR": 90, "INFESTORTERRAN": 50, "ULTRALISK": 500,
    "MUTALISK": 120, "CORRUPTOR": 200, "BROODLORD": 225,
    "BROODLING": 30, "VIPER": 150, "SWARMHOSTMP": 160,
    "OVERSEER": 200, "OVERLORD": 200,
    # Protoss (HP + shields)
    "PROBE": 60, "ZEALOT": 150, "STALKER": 160, "ADEPT": 140,
    "SENTRY": 80, "HIGHTEMPLAR": 80, "DARKTEMPLAR": 80,
    "ARCHON": 360, "IMMORTAL": 350, "COLOSSUS": 350,
    "DISRUPTOR": 200, "OBSERVER": 60, "WARPPRISM": 140,
    "PHOENIX": 200, "VOIDRAY": 250, "ORACLE": 160,
    "TEMPEST": 350, "CARRIER": 550, "MOTHERSHIP": 1050,
}


# Single-target DPS by target armor class. `default` is the catch-all
# (no bonus damage). Values rounded from liquipedia LotV "faster".
# Air targets mapped to air_* keys; ground targets to {light, armored,
# biological, massive, structure}. Units that can't hit a class get 0.
_NA = 0.0
DPS: Dict[str, Dict[str, float]] = {
    # Terran
    "SCV": {"default": 4.7},
    "MARINE": {"default": 9.8, "light": 9.8, "armored": 9.8,
                "air_light": 9.8, "air_armored": 9.8, "air_massive": 9.8},
    "MARAUDER": {"default": 9.3, "light": 9.3, "armored": 18.6,
                  "air_light": _NA, "air_armored": _NA},
    "REAPER": {"default": 10.1, "light": 10.1, "armored": 10.1},
    "GHOST": {"default": 9.3, "light": 9.3, "armored": 18.6,
               "air_light": 9.3, "air_armored": 9.3},
    "HELLION": {"default": 4.5, "light": 12.6, "armored": 4.5},
    "HELLIONTANK": {"default": 12.6, "light": 25.2, "armored": 12.6},
    "WIDOWMINE": {"default": 0},   # one-shot, separate handling
    "CYCLONE": {"default": 30, "light": 30, "armored": 30,
                 "air_light": 30, "air_armored": 30, "air_massive": 30},
    "SIEGETANK": {"default": 18.7, "light": 18.7, "armored": 18.7},
    "SIEGETANKSIEGED": {"default": 18.7, "light": 18.7, "armored": 28.0},
    "THOR": {"default": 65.9, "light": 65.9, "armored": 65.9,
              "air_light": 23.4, "air_armored": 23.4, "air_massive": 23.4},
    "VIKINGFIGHTER": {"default": _NA, "air_light": 14, "air_armored": 28,
                       "air_massive": 28},
    "VIKINGASSAULT": {"default": 16.8, "light": 28, "armored": 28},
    "BANSHEE": {"default": 27, "light": 27, "armored": 27},
    "RAVEN": {"default": 0},
    "BATTLECRUISER": {"default": 49.8, "light": 49.8, "armored": 49.8,
                       "air_light": 31.1, "air_armored": 31.1,
                       "air_massive": 31.1},
    "LIBERATOR": {"default": _NA, "air_light": 65.8, "air_armored": 65.8,
                   "air_massive": 65.8},
    "LIBERATORAG": {"default": 65.0, "light": 65.0, "armored": 65.0},
    "MEDIVAC": {"default": 0},
    "MULE": {"default": 4.7},
    # Zerg
    "DRONE": {"default": 4.7},
    "QUEEN": {"default": 11.2, "light": 11.2, "armored": 11.2,
               "air_light": 12.6, "air_armored": 12.6},
    "ZERGLING": {"default": 10.0, "light": 10.0, "armored": 10.0},
    "BANELING": {"default": 20, "light": 35, "armored": 20,
                  "structure": 80},
    "ROACH": {"default": 11.2, "light": 11.2, "armored": 11.2},
    "RAVAGER": {"default": 14.0, "light": 14.0, "armored": 14.0},
    "HYDRALISK": {"default": 19.6, "light": 19.6, "armored": 19.6,
                   "air_light": 19.6, "air_armored": 19.6,
                   "air_massive": 19.6},
    "LURKER": {"default": 14.0, "light": 14.0, "armored": 28.0},
    "LURKERMP": {"default": 14.0, "light": 14.0, "armored": 28.0},
    "LURKERMPBURROWED": {"default": 14.0, "light": 14.0,
                          "armored": 28.0},
    "INFESTOR": {"default": 0},
    "INFESTORTERRAN": {"default": 6.0, "light": 6.0, "armored": 6.0,
                        "air_light": 6.0, "air_armored": 6.0},
    "ULTRALISK": {"default": 57.4, "light": 57.4, "armored": 57.4,
                   "structure": 86.0},
    "MUTALISK": {"default": 8.4, "light": 8.4, "armored": 8.4,
                  "air_light": 8.4, "air_armored": 8.4,
                  "air_massive": 8.4},
    "CORRUPTOR": {"default": _NA, "air_light": 10.3, "air_armored": 10.3,
                   "air_massive": 14.4},
    "BROODLORD": {"default": 11.4, "light": 11.4, "armored": 11.4},
    "BROODLING": {"default": 6.0},
    "VIPER": {"default": 0},
    "SWARMHOSTMP": {"default": 5.0},   # locusts; rough
    # Protoss
    "PROBE": {"default": 4.7},
    "ZEALOT": {"default": 18.6, "light": 18.6, "armored": 18.6},
    "STALKER": {"default": 9.7, "light": 9.7, "armored": 13.9,
                 "air_light": 9.7, "air_armored": 13.9, "air_massive": 13.9},
    "ADEPT": {"default": 6.2, "light": 12.4, "armored": 6.2},
    "SENTRY": {"default": 8.4, "light": 8.4, "armored": 8.4,
                "air_light": 8.4, "air_armored": 8.4},
    "HIGHTEMPLAR": {"default": 3.2},  # storm handled separately
    "DARKTEMPLAR": {"default": 37.2, "light": 37.2, "armored": 37.2},
    "ARCHON": {"default": 25, "light": 25, "armored": 25, "biological": 35,
                "air_light": 25, "air_armored": 25, "air_massive": 25},
    "IMMORTAL": {"default": 19.2, "light": 19.2, "armored": 39.4},
    "COLOSSUS": {"default": 18.7, "light": 28.0, "armored": 18.7},
    "DISRUPTOR": {"default": 0},   # nova handled separately
    "PHOENIX": {"default": _NA, "air_light": 12.7, "air_armored": 12.7,
                 "air_massive": 12.7},
    "VOIDRAY": {"default": 16.8, "light": 16.8, "armored": 28.0,
                 "air_light": 16.8, "air_armored": 28.0,
                 "air_massive": 28.0},
    "ORACLE": {"default": 24.4, "light": 24.4, "armored": 24.4},
    "TEMPEST": {"default": 21.0, "light": 21.0, "armored": 39.0,
                 "air_light": 21.0, "air_armored": 21.0,
                 "air_massive": 21.0},
    "CARRIER": {"default": 37.4, "light": 37.4, "armored": 37.4,
                 "air_light": 37.4, "air_armored": 37.4,
                 "air_massive": 37.4},
}


# Range (game units). 0 = melee.
RANGE: Dict[str, float] = {
    "SCV": 0.1, "MARINE": 5, "MARAUDER": 6, "REAPER": 5, "GHOST": 6,
    "HELLION": 5, "HELLIONTANK": 2, "CYCLONE": 6,
    "SIEGETANK": 7, "SIEGETANKSIEGED": 13, "THOR": 7,
    "VIKINGFIGHTER": 9, "VIKINGASSAULT": 6, "BANSHEE": 6, "RAVEN": 0,
    "BATTLECRUISER": 6, "LIBERATOR": 5, "LIBERATORAG": 10, "MEDIVAC": 0,
    "DRONE": 0.1, "QUEEN": 5, "ZERGLING": 0.1, "BANELING": 0.1,
    "ROACH": 4, "RAVAGER": 6, "HYDRALISK": 6,
    "LURKER": 9, "LURKERMP": 9, "LURKERMPBURROWED": 9,
    "INFESTOR": 0, "INFESTORTERRAN": 5, "ULTRALISK": 1,
    "MUTALISK": 3, "CORRUPTOR": 6, "BROODLORD": 9, "BROODLING": 0.1,
    "VIPER": 0, "SWARMHOSTMP": 0,
    "PROBE": 0.1, "ZEALOT": 0.1, "STALKER": 6, "ADEPT": 4,
    "SENTRY": 5, "HIGHTEMPLAR": 6, "DARKTEMPLAR": 0.1, "ARCHON": 3,
    "IMMORTAL": 6, "COLOSSUS": 7, "DISRUPTOR": 0,
    "PHOENIX": 5, "VOIDRAY": 6, "ORACLE": 4,
    "TEMPEST": 15, "CARRIER": 8, "MOTHERSHIP": 7,
}


# Movement speed (game units / second). Used for stutter-step.
SPEED: Dict[str, float] = {
    "SCV": 3.94, "MARINE": 3.15, "MARAUDER": 3.15, "REAPER": 3.75,
    "GHOST": 3.94, "HELLION": 4.25, "HELLIONTANK": 3.15,
    "CYCLONE": 4.13, "SIEGETANK": 3.15, "SIEGETANKSIEGED": 0.0,
    "THOR": 2.62, "VIKINGFIGHTER": 4.13, "VIKINGASSAULT": 3.15,
    "BANSHEE": 3.85, "RAVEN": 4.13, "BATTLECRUISER": 2.62,
    "LIBERATOR": 4.72, "LIBERATORAG": 0.0, "MEDIVAC": 4.13,
    "ZERGLING": 4.13, "BANELING": 3.5, "ROACH": 3.15, "RAVAGER": 3.85,
    "HYDRALISK": 3.15, "LURKER": 4.13, "LURKERMP": 4.13,
    "LURKERMPBURROWED": 0.0, "ULTRALISK": 4.13, "MUTALISK": 5.6,
    "CORRUPTOR": 4.72, "BROODLORD": 1.97, "QUEEN": 1.4,
    "ZEALOT": 3.5, "STALKER": 4.13, "ADEPT": 3.5, "SENTRY": 3.15,
    "HIGHTEMPLAR": 2.62, "DARKTEMPLAR": 3.94, "ARCHON": 3.94,
    "IMMORTAL": 3.15, "COLOSSUS": 3.15, "DISRUPTOR": 3.15,
    "PHOENIX": 5.95, "VOIDRAY": 3.5, "ORACLE": 5.6,
    "TEMPEST": 3.15, "CARRIER": 2.62, "MOTHERSHIP": 2.62,
}


# Roles for formation slotting (CONCAVE_ENGAGE).
#   FRONT — high HP, melee or short range; want them at the leading edge
#   MID   — medium-range bread-and-butter DPS
#   REAR  — long-range / siege; protected behind front line
#   HEALER, CASTER, AIR — special handling
ROLE: Dict[str, str] = {
    # Terran
    "SCV": "WORKER", "MARINE": "MID", "MARAUDER": "FRONT",
    "REAPER": "MID", "GHOST": "REAR", "HELLION": "FRONT",
    "HELLIONTANK": "FRONT", "WIDOWMINE": "OTHER",
    "CYCLONE": "MID", "SIEGETANK": "REAR", "SIEGETANKSIEGED": "SIEGE",
    "THOR": "FRONT", "MEDIVAC": "HEALER",
    "VIKINGFIGHTER": "AIR", "VIKINGASSAULT": "MID",
    "BANSHEE": "AIR", "RAVEN": "CASTER", "BATTLECRUISER": "AIR",
    "LIBERATOR": "AIR", "LIBERATORAG": "SIEGE", "MULE": "WORKER",
    # Zerg
    "DRONE": "WORKER", "QUEEN": "MID",
    "ZERGLING": "FRONT", "BANELING": "FRONT", "ROACH": "FRONT",
    "RAVAGER": "MID", "HYDRALISK": "MID",
    "LURKER": "REAR", "LURKERMP": "REAR", "LURKERMPBURROWED": "SIEGE",
    "INFESTOR": "CASTER", "ULTRALISK": "FRONT",
    "MUTALISK": "AIR", "CORRUPTOR": "AIR", "BROODLORD": "AIR",
    "VIPER": "CASTER", "SWARMHOSTMP": "REAR",
    "OVERSEER": "AIR", "OVERLORD": "AIR",
    # Protoss
    "PROBE": "WORKER", "ZEALOT": "FRONT", "STALKER": "MID",
    "ADEPT": "FRONT", "SENTRY": "CASTER", "HIGHTEMPLAR": "CASTER",
    "DARKTEMPLAR": "FRONT", "ARCHON": "FRONT",
    "IMMORTAL": "FRONT", "COLOSSUS": "REAR", "DISRUPTOR": "REAR",
    "OBSERVER": "AIR", "WARPPRISM": "AIR",
    "PHOENIX": "AIR", "VOIDRAY": "AIR", "ORACLE": "AIR",
    "TEMPEST": "AIR", "CARRIER": "AIR", "MOTHERSHIP": "AIR",
}


# Set of names we treat as "combat units" for evaluator/dispatcher.
# Workers + Overlords + buildings are excluded.
NON_COMBAT = {
    "SCV", "DRONE", "PROBE", "MULE",
    "OVERLORD", "OVERLORDTRANSPORT", "OBSERVER", "OVERSEER",
    "CHANGELING", "CHANGELINGMARINE", "CHANGELINGZERGLING",
    "BROODLING", "INTERCEPTOR", "LARVA", "EGG", "BANELINGCOCOON",
    "TRANSPORTOVERLORDCOCOON", "OVERLORDCOCOON",
    "CREEPTUMOR", "CREEPTUMORBURROWED", "CREEPTUMORQUEEN",
    "FORCEFIELD", "STASISTRAP",
}


def _norm(name: str) -> str:
    return (name or "").upper()


def hp_of(name: str) -> float:
    return float(HP.get(_norm(name), 50))


def armor_class_of(name: str) -> str:
    return ARMOR_CLASS.get(_norm(name), "default")


def range_of(name: str) -> float:
    return float(RANGE.get(_norm(name), 0.5))


def speed_of(name: str) -> float:
    return float(SPEED.get(_norm(name), 3.0))


def role_of(name: str) -> str:
    return ROLE.get(_norm(name), "OTHER")


def is_combat(name: str) -> bool:
    n = _norm(name)
    if n in NON_COMBAT:
        return False
    # Anything we have HP/DPS data for and isn't WORKER role
    if role_of(n) in ("WORKER",):
        return False
    return n in HP


def effective_dps(attacker_name: str, target_name: Optional[str]) -> float:
    """DPS the attacker deals against a target of the given armor class.

    If `target_name` is None or the attacker has no entry, returns the
    attacker's `default` DPS (0 for healers / non-combat).
    """
    table = DPS.get(_norm(attacker_name))
    if not table:
        return 0.0
    if target_name is None:
        return float(table.get("default", 0.0))
    armor = armor_class_of(target_name)
    return float(table.get(armor, table.get("default", 0.0)))


# Bio stim multiplier — Marine/Marauder DPS goes ×1.5 when stimmed.
# We assume the bot stims at engagement contact (true for our macro_bot).
# Reaper unaffected.
_STIM_UNITS = {"MARINE", "MARAUDER"}
STIM_MULTIPLIER = 1.5


def is_melee(name: str) -> bool:
    return range_of(name) < 1.5


def adjusted_dps(attacker_name: str,
                  target_name: Optional[str],
                  *,
                  enemy_mostly_ranged: bool = False,
                  assume_stim: bool = True) -> float:
    """Like effective_dps but with combat corrections:

      - Stim: bio units (marine/marauder) get +50% DPS when assume_stim
        is True (default).
      - Melee penalty: melee attackers get ×0.5 DPS when the opposing
        side is mostly ranged (kiting model). This is the canonical
        ranged > melee in open field, captured coarsely.
    """
    base = effective_dps(attacker_name, target_name)
    if base <= 0:
        return 0.0
    n = _norm(attacker_name)
    if assume_stim and n in _STIM_UNITS:
        base *= STIM_MULTIPLIER
    if enemy_mostly_ranged and is_melee(n):
        base *= 0.5
    return base


def fraction_ranged(unit_names) -> float:
    """Fraction of `unit_names` that are ranged (range >= 3)."""
    names = [n for n in unit_names if n]
    if not names:
        return 0.0
    return sum(1 for n in names if range_of(n) >= 3.0) / len(names)


def dominant_armor_class(unit_names) -> str:
    """Most common armor class across a list of unit type names. Used
    to pick the 'representative target' an enemy attacker is shooting
    at when we score the engagement."""
    from collections import Counter
    cnt = Counter()
    for n in unit_names:
        if not n:
            continue
        cnt[armor_class_of(n)] += 1
    if not cnt:
        return "default"
    return cnt.most_common(1)[0][0]
