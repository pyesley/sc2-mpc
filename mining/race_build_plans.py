"""Race-aware build plans for Terran.

A `RaceBuildPlan` is a complete strategic response: target unit
composition, LP unit_weights, upgrade research priority, build flags.
Plans are ratios derived from real Terran build orders (Liquipedia,
Spawning Tool, pro player guides), substituted into the bot's
producible-unit pool (Marine / Marauder / Medivac / Viking / Banshee).

`pick_plan(opp_race, observation_log)` returns the active plan based
on enemy race + observed enemy structures. The first plan whose
`triggers` match wins; the matchup default is the fallback.

Why this exists:
  - macro_hard22 N=22 showed TvP 0% / TvT 14% / TvZ 54%. Bio is good
    vs Z but weak vs P/T. One target_composition for all matchups
    leaves leverage on the table.
  - Soft race-weights (macro_hard22d) wasn't enough — needed
    coordinated changes to weights + targets + upgrades + structure
    builds.

LP-supported units (today): Marine, Marauder, Medivac, VikingFighter,
Banshee. SiegeTank/Liberator/Ghost would need LP rework. Substitutions
in the plans below use only this pool.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional

from sc2.ids.unit_typeid import UnitTypeId
from sc2.ids.upgrade_id import UpgradeId


# ── Plan definition ────────────────────────────────────────

@dataclass(frozen=True)
class RaceBuildPlan:
    """A complete build response for a matchup + enemy state.

    Fields the LP consumes:
      target_composition / unit_weights — passed to solve_economy()

    Fields the macro_bot consumes outside the LP:
      research_priority — ordered list of upgrades to research
      build_armory      — whether to build Armory + L2/L3 weapons/armor
      n_engbay          — target Engineering Bay count
      attack_supply / attack_unit_count — when to push out

    `triggers` is a list of predicates over (observation_log, time_sec).
    A plan is considered ACTIVE when any of its triggers returns True
    (or when triggers is empty and it's the matchup's default).
    """
    name: str
    description: str   # NL summary, for the symbolic event log
    opp_race: str      # "P", "T", "Z"
    target_composition: Dict[UnitTypeId, int]
    unit_weights: Dict[UnitTypeId, float]
    research_priority: List[UpgradeId]
    build_armory: bool = True
    n_engbay: int = 1
    attack_supply: int = 30
    attack_unit_count: int = 18
    triggers: List[Callable] = field(default_factory=list)


# ── Common upgrade-priority lists (ordered) ───────────────

# Stim is the universal first-priority upgrade; without it bio loses
# every fight. Combat Shield (HP+10 on Marines) is critical before any
# AOE engagement. Concussive Shells slow targets — essential for
# kiting Stalker/Roach/Marauder.

_TVP_RESEARCH = [
    UpgradeId.STIMPACK,
    UpgradeId.SHIELDWALL,                      # Combat Shield
    UpgradeId.TERRANINFANTRYWEAPONSLEVEL1,
    UpgradeId.PUNISHERGRENADES,                # Concussive Shells
    UpgradeId.TERRANINFANTRYARMORSLEVEL1,
    UpgradeId.TERRANINFANTRYWEAPONSLEVEL2,
    UpgradeId.TERRANINFANTRYARMORSLEVEL2,
    UpgradeId.TERRANINFANTRYWEAPONSLEVEL3,
    UpgradeId.TERRANINFANTRYARMORSLEVEL3,
]

_TVT_RESEARCH = [
    UpgradeId.STIMPACK,
    UpgradeId.SHIELDWALL,
    UpgradeId.TERRANINFANTRYWEAPONSLEVEL1,
    UpgradeId.PUNISHERGRENADES,
    UpgradeId.TERRANINFANTRYARMORSLEVEL1,
    UpgradeId.BANSHEECLOAK,                    # Cloak (TvT decisive)
    UpgradeId.TERRANINFANTRYWEAPONSLEVEL2,
    UpgradeId.TERRANINFANTRYARMORSLEVEL2,
]

_TVZ_RESEARCH = [
    UpgradeId.STIMPACK,
    UpgradeId.TERRANINFANTRYWEAPONSLEVEL1,     # +1 Wpns before Shield in TvZ
    UpgradeId.SHIELDWALL,
    UpgradeId.TERRANINFANTRYARMORSLEVEL1,      # +1 Armor critical vs Muta/Ling
    UpgradeId.PUNISHERGRENADES,
    UpgradeId.TERRANINFANTRYWEAPONSLEVEL2,
    UpgradeId.TERRANINFANTRYARMORSLEVEL2,
    UpgradeId.TERRANINFANTRYWEAPONSLEVEL3,
    UpgradeId.TERRANINFANTRYARMORSLEVEL3,
]


# ── Plans: TvP ─────────────────────────────────────────────

# Standard TvP bio: 60/30/10 + 4 Vikings reactive. From research:
# "Reaper expand → 3-1-1 (3 Rax / 1 Fact / 1 Port). Two Medivacs +
#  Stim timing push around 6:30-7:00 targeting the third Nexus."

TVP_STANDARD = RaceBuildPlan(
    name="TvP_standard",
    description=(
        "MMM + Liberator vs Protoss. Marine 50% / Marauder 25% / Medivac "
        "10% / Liberator 10% / Viking 5%. Liberator zones Stalker armies "
        "and counters Disruptor. Stim → Combat Shield → +1 Wpns timing "
        "push at 6:30."),
    opp_race="P",
    target_composition={
        UnitTypeId.MARINE: 16,
        UnitTypeId.MARAUDER: 8,
        UnitTypeId.MEDIVAC: 3,
        UnitTypeId.VIKINGFIGHTER: 2,
        UnitTypeId.LIBERATOR: 3,
    },
    unit_weights={
        UnitTypeId.MARINE: 1.0, UnitTypeId.MARAUDER: 0.9,
        UnitTypeId.MEDIVAC: 0.5, UnitTypeId.VIKINGFIGHTER: 0.5,
        UnitTypeId.BANSHEE: 0.0, UnitTypeId.LIBERATOR: 0.8,
        UnitTypeId.SIEGETANK: 0.0, UnitTypeId.SCV: 0.4,
    },
    research_priority=_TVP_RESEARCH,
    build_armory=True, n_engbay=1,
    attack_supply=30, attack_unit_count=20,
)

# vs Robotics (Immortal/Colossus). From research:
# "Robotics → Immortal/Colossus → Marauder share up to 40% vs Immortal;
#  Viking count to 6+ vs Colossus."
TVP_ANTI_ROBO = RaceBuildPlan(
    name="TvP_anti_robo",
    description=(
        "Reactive: enemy has Robotics tech (Immortal/Colossus). Heavier "
        "Marauder + Liberator + Viking. Vikings snipe Colossi; Liberator "
        "anti-ground zoning vs Immortal."),
    opp_race="P",
    target_composition={
        UnitTypeId.MARINE: 12,
        UnitTypeId.MARAUDER: 10,
        UnitTypeId.MEDIVAC: 3,
        UnitTypeId.VIKINGFIGHTER: 6,
        UnitTypeId.LIBERATOR: 3,
    },
    unit_weights={
        UnitTypeId.MARINE: 0.8, UnitTypeId.MARAUDER: 1.2,
        UnitTypeId.MEDIVAC: 0.6, UnitTypeId.VIKINGFIGHTER: 0.9,
        UnitTypeId.BANSHEE: 0.0, UnitTypeId.LIBERATOR: 0.9,
        UnitTypeId.SIEGETANK: 0.0, UnitTypeId.SCV: 0.4,
    },
    research_priority=_TVP_RESEARCH,
    build_armory=True, n_engbay=1,
    attack_supply=32, attack_unit_count=22,
    triggers=[
        lambda log, t: log.has_seen("RoboticsFacility")
                        or log.has_seen("RoboticsBay")
                        or log.has_seen("Immortal")
                        or log.has_seen("Colossus")
    ],
)

# vs Stargate (Oracle/VoidRay/Tempest). From research:
# "Stargate → Oracle hits ~6:30. Mass Marine + 2-3 Vikings; do NOT
#  split workers thinly. Skip Marauder-heavy until Oracle is dead."
TVP_ANTI_SKYTOSS = RaceBuildPlan(
    name="TvP_anti_skytoss",
    description=(
        "Reactive: enemy Stargate seen. Mass Marine + heavy Viking. "
        "Do NOT go Marauder until air threat neutralized."),
    opp_race="P",
    target_composition={
        UnitTypeId.MARINE: 24,
        UnitTypeId.MARAUDER: 4,
        UnitTypeId.MEDIVAC: 3,
        UnitTypeId.VIKINGFIGHTER: 8,
    },
    unit_weights={
        UnitTypeId.MARINE: 1.2, UnitTypeId.MARAUDER: 0.5,
        UnitTypeId.MEDIVAC: 0.5, UnitTypeId.VIKINGFIGHTER: 1.4,
        UnitTypeId.BANSHEE: 0.0, UnitTypeId.SCV: 0.4,
    },
    research_priority=_TVP_RESEARCH,
    build_armory=True, n_engbay=1,
    attack_supply=28, attack_unit_count=20,
    triggers=[
        lambda log, t: log.has_seen("Stargate")
                        or log.has_seen("Oracle")
                        or log.has_seen("VoidRay")
                        or log.has_seen("Tempest")
                        or log.has_seen("Phoenix")
    ],
)


# ── Plans: TvT ─────────────────────────────────────────────

# Standard TvT bio+banshee: From research:
# "Marine 40% / Marauder 25% / Medivac 10% / Viking 15% / Banshee 10%.
#  Air control is decisive in this matchup."
TVT_STANDARD = RaceBuildPlan(
    name="TvT_standard",
    description=(
        "Bio+Tank+Liberator vs Terran. Now that Tank is in our pool, "
        "Tank+Marauder is the proper anti-mech base. Liberator + Viking "
        "for air control. Banshee for cloaked harass."),
    opp_race="T",
    target_composition={
        UnitTypeId.MARINE: 12,
        UnitTypeId.MARAUDER: 8,
        UnitTypeId.MEDIVAC: 3,
        UnitTypeId.VIKINGFIGHTER: 4,
        UnitTypeId.BANSHEE: 2,
        UnitTypeId.SIEGETANK: 4,
        UnitTypeId.LIBERATOR: 2,
    },
    unit_weights={
        UnitTypeId.MARINE: 0.9, UnitTypeId.MARAUDER: 1.0,
        UnitTypeId.MEDIVAC: 0.5, UnitTypeId.VIKINGFIGHTER: 0.9,
        UnitTypeId.BANSHEE: 0.6, UnitTypeId.LIBERATOR: 0.7,
        UnitTypeId.SIEGETANK: 1.0, UnitTypeId.SCV: 0.4,
    },
    research_priority=_TVT_RESEARCH,
    build_armory=True, n_engbay=1,
    attack_supply=32, attack_unit_count=22,
)

# vs Mech (Tank/Cyclone). From research:
# "Tech Lab Factory (Tanks/Cyclone) → Marauder up to 35%, Banshees
#  primary damage (kite Tank lines). Drop-play with Medivacs to bypass."
TVT_ANTI_MECH = RaceBuildPlan(
    name="TvT_anti_mech",
    description=(
        "Reactive: enemy Tech Lab Factory or Tank/Cyclone seen. Out-tank "
        "their tanks: heavy Marauder + own Tank line + Medivac drops to "
        "bypass siege. Banshee for harass + tank kite."),
    opp_race="T",
    target_composition={
        UnitTypeId.MARINE: 10,
        UnitTypeId.MARAUDER: 10,
        UnitTypeId.MEDIVAC: 4,
        UnitTypeId.VIKINGFIGHTER: 4,
        UnitTypeId.BANSHEE: 4,
        UnitTypeId.SIEGETANK: 6,
        UnitTypeId.LIBERATOR: 2,
    },
    unit_weights={
        UnitTypeId.MARINE: 0.8, UnitTypeId.MARAUDER: 1.1,
        UnitTypeId.MEDIVAC: 0.7, UnitTypeId.VIKINGFIGHTER: 0.8,
        UnitTypeId.BANSHEE: 0.9, UnitTypeId.LIBERATOR: 0.7,
        UnitTypeId.SIEGETANK: 1.2, UnitTypeId.SCV: 0.4,
    },
    research_priority=_TVT_RESEARCH,
    build_armory=True, n_engbay=1,
    attack_supply=34, attack_unit_count=24,
    triggers=[
        lambda log, t: log.has_seen("FactoryTechLab")
                        or log.has_seen("SiegeTank")
                        or log.has_seen("Cyclone")
                        or log.has_seen("Thor")
    ],
)


# ── Plans: TvZ ─────────────────────────────────────────────

# Standard TvZ bio: 65/15/15 + Viking reactive. From research:
# "Marine 65% / Marauder 15% / Medivac 15% / Viking 5% (reactive).
#  Marines are the workhorse; Marauders for Roach/Lurker/Ultra."
TVZ_STANDARD = RaceBuildPlan(
    name="TvZ_standard",
    description=(
        "Standard MMM vs Zerg — close to the W_BIO baseline that worked "
        "(60% wr in 22b). Marine is workhorse; Marauder for armored "
        "(Roach/Ravager). Tightened from prior over-ambitious plan that "
        "broke TvZ wr."),
    opp_race="Z",
    target_composition={
        UnitTypeId.MARINE: 18,
        UnitTypeId.MARAUDER: 4,
        UnitTypeId.MEDIVAC: 2,
        UnitTypeId.VIKINGFIGHTER: 0,
    },
    unit_weights={
        UnitTypeId.MARINE: 1.2, UnitTypeId.MARAUDER: 0.7,
        UnitTypeId.MEDIVAC: 0.6, UnitTypeId.VIKINGFIGHTER: 0.0,
        UnitTypeId.BANSHEE: 0.0, UnitTypeId.LIBERATOR: 0.0,
        UnitTypeId.SIEGETANK: 0.0, UnitTypeId.SCV: 0.4,
    },
    research_priority=_TVZ_RESEARCH,
    build_armory=False, n_engbay=1,
    attack_supply=30, attack_unit_count=20,
)

# vs Mutalisk (Spire seen). From research:
# "Spire → Mutalisk hits ~7:00. Mass Marine (60%+), tight clumps near
#  each base, +1 Armor essential."
TVZ_ANTI_MUTA = RaceBuildPlan(
    name="TvZ_anti_muta",
    description=(
        "Reactive: enemy Spire seen — Mutalisk incoming. Mass Marine, "
        "+1 Armor priority over +1 Wpns. Vikings situational (Mutas dodge)."),
    opp_race="Z",
    target_composition={
        UnitTypeId.MARINE: 30,
        UnitTypeId.MARAUDER: 4,
        UnitTypeId.MEDIVAC: 4,
        UnitTypeId.VIKINGFIGHTER: 4,
    },
    unit_weights={
        UnitTypeId.MARINE: 1.4, UnitTypeId.MARAUDER: 0.4,
        UnitTypeId.MEDIVAC: 0.6, UnitTypeId.VIKINGFIGHTER: 0.7,
        UnitTypeId.BANSHEE: 0.0, UnitTypeId.SCV: 0.4,
    },
    # Armor priority shift: +1 Armor before +1 Wpns vs Muta
    research_priority=[
        UpgradeId.STIMPACK,
        UpgradeId.TERRANINFANTRYARMORSLEVEL1,
        UpgradeId.SHIELDWALL,
        UpgradeId.TERRANINFANTRYWEAPONSLEVEL1,
        UpgradeId.PUNISHERGRENADES,
        UpgradeId.TERRANINFANTRYARMORSLEVEL2,
        UpgradeId.TERRANINFANTRYWEAPONSLEVEL2,
    ],
    build_armory=True, n_engbay=2,
    attack_supply=34, attack_unit_count=24,
    triggers=[
        lambda log, t: log.has_seen("Spire")
                        or log.has_seen("Mutalisk")
    ],
)

# vs Lurker. From research:
# "Lurker Den → Marauder up to 35% (better HP vs Lurker spines),
#  Concussive Shells, drop-play behind Lurker line."
TVZ_ANTI_LURKER = RaceBuildPlan(
    name="TvZ_anti_lurker",
    description=(
        "Reactive: Lurker Den / Lurker seen. Marauder up to 35% + Tanks "
        "outrange Lurkers (10 range vs 9). Concussive priority. Drop-play "
        "to bypass creep."),
    opp_race="Z",
    target_composition={
        UnitTypeId.MARINE: 16,
        UnitTypeId.MARAUDER: 10,
        UnitTypeId.MEDIVAC: 4,
        UnitTypeId.VIKINGFIGHTER: 2,
        UnitTypeId.SIEGETANK: 4,
        UnitTypeId.LIBERATOR: 2,
    },
    unit_weights={
        UnitTypeId.MARINE: 1.0, UnitTypeId.MARAUDER: 1.1,
        UnitTypeId.MEDIVAC: 0.8, UnitTypeId.VIKINGFIGHTER: 0.3,
        UnitTypeId.BANSHEE: 0.0, UnitTypeId.LIBERATOR: 0.7,
        UnitTypeId.SIEGETANK: 1.0, UnitTypeId.SCV: 0.4,
    },
    research_priority=[
        UpgradeId.STIMPACK,
        UpgradeId.PUNISHERGRENADES,           # Concussive critical
        UpgradeId.SHIELDWALL,
        UpgradeId.TERRANINFANTRYWEAPONSLEVEL1,
        UpgradeId.TERRANINFANTRYARMORSLEVEL1,
    ],
    build_armory=True, n_engbay=2,
    attack_supply=34, attack_unit_count=24,
    triggers=[
        lambda log, t: log.has_seen("LurkerDen")
                        or log.has_seen("LurkerDenMP")
                        or log.has_seen("Lurker")
                        or log.has_seen("LurkerMP")
                        or log.has_seen("LurkerMPBurrowed")
    ],
)


# ── Plan picker ────────────────────────────────────────────

# Plan registry — enemy-strategy reactive plans listed first so they
# win the trigger race over the matchup default.
_PLANS_BY_RACE: Dict[str, List[RaceBuildPlan]] = {
    "P": [TVP_ANTI_SKYTOSS, TVP_ANTI_ROBO, TVP_STANDARD],
    "T": [TVT_ANTI_MECH, TVT_STANDARD],
    "Z": [TVZ_ANTI_MUTA, TVZ_ANTI_LURKER, TVZ_STANDARD],
}


def pick_plan(opp_race: Optional[str], obs_log,
               game_time: float = 0.0) -> Optional[RaceBuildPlan]:
    """Return the active plan for the (opp_race, observation_log) state.

    Picks the first plan in the race's list whose triggers match. The
    matchup default has empty triggers and acts as the fallback.

    Returns None if opp_race is unknown — caller should fall back to
    the legacy phase.target_composition / phase.unit_weights.
    """
    if opp_race not in _PLANS_BY_RACE:
        return None
    plans = _PLANS_BY_RACE[opp_race]
    for plan in plans:
        if not plan.triggers:
            return plan   # default
        try:
            for trigger in plan.triggers:
                if trigger(obs_log, game_time):
                    return plan
        except Exception:
            continue
    return plans[-1]   # fallback to last (typically the default)
