"""
Should-have-won oracle.

Given an engagement record (start + end snapshots), score whether the
matchup favored us going in and whether we underperformed relative to
that prior. Engagements where we had a value advantage but lost or
traded badly are exactly the scenarios worth pulling into the SMPC
test environment.

Side value = Σ (resource_cost · hp_fraction · matchup_multiplier).

Resource cost approximates "how much board-state this unit represents"
in minerals + gas + supply. HP fraction discounts wounded units.
Matchup multiplier captures the small set of categorical advantages
(marauder/tank vs armored, marine vs light, etc.) — bigger nuances
should be discovered by SMPC iteration, not pre-baked here.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Set

from .engagement_logger import EngagementRecord, UnitSnapshot


# (mineral, gas, supply) per unit. Unknown types fall back to (50, 0, 1).
UNIT_COST = {
    # Terran
    "SCV":         (50,   0, 1),
    "MARINE":      (50,   0, 1),
    "REAPER":      (50,  50, 1),
    "MARAUDER":    (100, 25, 2),
    "GHOST":       (150, 125, 2),
    "HELLION":     (100,  0, 2),
    "HELLIONTANK": (100,  0, 2),
    "WIDOWMINE":   (75,  25, 2),
    "SIEGETANK":   (150, 125, 3),
    "SIEGETANKSIEGED": (150, 125, 3),
    "CYCLONE":     (150, 100, 3),
    "THOR":        (300, 200, 6),
    "VIKING":      (150, 75, 2),
    "VIKINGFIGHTER": (150, 75, 2),
    "VIKINGASSAULT": (150, 75, 2),
    "MEDIVAC":     (100, 100, 2),
    "LIBERATOR":   (150, 150, 3),
    "RAVEN":       (100, 200, 2),
    "BANSHEE":     (150, 100, 3),
    "BATTLECRUISER": (400, 300, 6),
    # Protoss
    "PROBE":       (50,   0, 1),
    "ZEALOT":      (100,  0, 2),
    "STALKER":     (125, 50, 2),
    "ADEPT":       (100, 25, 2),
    "SENTRY":      (50, 100, 2),
    "HIGHTEMPLAR": (50, 150, 2),
    "DARKTEMPLAR":  (125, 125, 2),
    "ARCHON":      (175, 275, 4),
    "IMMORTAL":    (275, 100, 4),
    "COLOSSUS":    (300, 200, 6),
    "DISRUPTOR":   (150, 150, 3),
    "OBSERVER":    (25,  75, 1),
    "WARPPRISM":   (250,  0, 2),
    "PHOENIX":     (150, 100, 2),
    "VOIDRAY":     (200, 150, 4),
    "ORACLE":      (150, 150, 3),
    "TEMPEST":     (250, 175, 5),
    "CARRIER":     (350, 250, 6),
    "MOTHERSHIP":  (300, 300, 8),
    # Zerg
    "DRONE":       (50,   0, 1),
    "ZERGLING":    (25,   0, 1),    # supply 0.5 per ling, so 25/1=25 per supply
    "BANELING":    (50,  25, 0),
    "ROACH":       (75,  25, 2),
    "RAVAGER":     (100, 100, 3),
    "QUEEN":       (150,  0, 2),
    "HYDRALISK":   (100, 50, 2),
    "LURKER":      (150, 150, 3),
    "MUTALISK":    (100, 100, 2),
    "CORRUPTOR":   (150, 100, 2),
    "INFESTOR":    (100, 150, 2),
    "VIPER":       (100, 200, 3),
    "SWARMHOST":   (100, 75, 3),
    "ULTRALISK":   (300, 200, 6),
    "BROODLORD":   (150, 150, 4),
    "OVERLORD":    (100,  0, 0),
    "OVERSEER":    (50,  50, 0),
}

# Categorical attributes (rough, used for the matchup table).
ARMORED = {
    "MARAUDER", "SIEGETANK", "SIEGETANKSIEGED", "THOR", "CYCLONE",
    "BATTLECRUISER", "VIKINGFIGHTER", "VIKINGASSAULT",
    "STALKER", "IMMORTAL", "COLOSSUS", "DISRUPTOR", "ARCHON",
    "VOIDRAY", "TEMPEST", "CARRIER", "MOTHERSHIP",
    "ROACH", "RAVAGER", "ULTRALISK", "BROODLORD",
}
LIGHT = {
    "MARINE", "REAPER", "HELLION", "HELLIONTANK", "WIDOWMINE", "GHOST",
    "MEDIVAC", "BANSHEE", "RAVEN", "LIBERATOR",
    "ZEALOT", "ADEPT", "SENTRY", "HIGHTEMPLAR", "DARKTEMPLAR",
    "PHOENIX", "ORACLE", "OBSERVER",
    "ZERGLING", "BANELING", "QUEEN", "HYDRALISK", "MUTALISK",
    "CORRUPTOR", "INFESTOR", "VIPER",
}
AIR = {
    "MEDIVAC", "BANSHEE", "RAVEN", "LIBERATOR", "VIKINGFIGHTER",
    "BATTLECRUISER", "PHOENIX", "ORACLE", "VOIDRAY", "TEMPEST",
    "CARRIER", "MOTHERSHIP", "MUTALISK", "CORRUPTOR", "VIPER",
    "BROODLORD", "OVERLORD", "OVERSEER",
}

# Matchup multiplier: this unit's effective combat value against an
# enemy with the given categorical mix. (vs_armored, vs_light, vs_air).
# 1.0 is "average". Numbers are deliberately conservative — outsized
# matchups are what we want SMPC to discover.
DEFAULT_MATCHUP = (1.0, 1.0, 0.0)
MATCHUP = {
    "MARINE":      (0.85, 1.0,  1.0),   # mediocre vs armored ground
    "MARAUDER":    (1.4,  0.85, 0.0),   # bonus vs armored, no air
    "SIEGETANK":   (1.4,  1.2,  0.0),
    "SIEGETANKSIEGED": (1.6, 1.4, 0.0),
    "THOR":        (1.3,  1.3,  1.4),
    "VIKINGFIGHTER": (0.0, 0.0, 1.4),
    "MEDIVAC":     (0.0,  0.0,  0.0),   # no DPS, value comes from heals
    "LIBERATOR":   (1.0,  1.4,  1.0),
    "BANSHEE":     (1.0,  1.2,  0.0),
    "GHOST":       (1.0,  1.0,  0.0),
    "ZEALOT":      (1.0,  1.0,  0.0),
    "STALKER":     (1.1,  0.85, 1.0),
    "ADEPT":       (0.85, 1.4,  0.0),
    "IMMORTAL":    (1.6,  0.85, 0.0),
    "COLOSSUS":    (1.0,  1.4,  0.0),
    "VOIDRAY":     (1.4,  1.0,  1.0),
    "ZERGLING":    (0.85, 1.1,  0.0),
    "BANELING":    (0.5,  1.6,  0.0),
    "ROACH":       (1.0,  1.0,  0.0),
    "HYDRALISK":   (1.0,  1.0,  1.1),
    "MUTALISK":    (1.0,  1.0,  1.0),
    "ULTRALISK":   (1.2,  1.4,  0.0),
}


def _resource_value(type_name: str) -> float:
    m, g, s = UNIT_COST.get(type_name, (50, 0, 1))
    return float(m) + 1.5 * float(g) + 25.0 * float(s)


def _hp_fraction(u: UnitSnapshot) -> float:
    total_max = u.hp_max + u.shield_max
    if total_max <= 0:
        return 0.0
    return min(1.0, (u.hp + u.shield) / total_max)


def _categorical_mix(units: List[UnitSnapshot]) -> tuple:
    if not units:
        return (0.0, 0.0, 0.0)
    n_arm = n_lt = n_air = 0
    for u in units:
        in_arm = u.type_name in ARMORED
        in_lt = u.type_name in LIGHT
        if u.is_flying:
            n_air += 1
        if in_arm:
            n_arm += 1
        elif in_lt:
            n_lt += 1
        else:
            # uncategorized → split half
            n_lt += 0.5
            n_arm += 0.5
    total = max(1.0, n_arm + n_lt + n_air)
    return (n_arm / total, n_lt / total, n_air / total)


def _unit_value(u: UnitSnapshot, enemy_mix: tuple) -> float:
    arm, lt, air = enemy_mix
    bonus_arm, bonus_lt, bonus_air = MATCHUP.get(u.type_name, DEFAULT_MATCHUP)
    matchup = bonus_arm * arm + bonus_lt * lt + bonus_air * air
    if matchup <= 0:
        # unit cannot meaningfully damage this enemy mix — keep some
        # residual "blocker" value rather than dropping to zero.
        matchup = 0.25
    return _resource_value(u.type_name) * _hp_fraction(u) * matchup


def side_value(my: List[UnitSnapshot], enemy: List[UnitSnapshot]) -> float:
    enemy_mix = _categorical_mix(enemy)
    return sum(_unit_value(u, enemy_mix) for u in my)


@dataclass
class OracleVerdict:
    pre_advantage: float        # start_my_value / start_enemy_value
    post_my_loss_frac: float    # fraction of start value we lost
    post_enemy_loss_frac: float
    abs_my_loss: float          # absolute value lost (our side)
    abs_enemy_loss: float
    underperformance: float     # actual_my_loss / fair_my_loss given pre_adv
    outcome: str                # "WIN" | "PYRRHIC_WIN" | "TRADE" | "LOSS"
    flagged: bool               # True if scenario worth pulling for SMPC
    reason: str


def evaluate(record: EngagementRecord,
             advantage_threshold: float = 1.3,
             underperformance_threshold: float = 2.0,
             min_duration_sec: float = 1.0,
             min_engagement_value: float = 200.0) -> OracleVerdict:
    """Score one engagement record.

    Mission-gated:
      SKIRMISH — never flagged. A reaper dying after killing 3 SCVs is
                 a successful harassment, not a should-have-won loss.
      DEFEND   — same flag rules as FIGHT.
      FIGHT    — flag if pre_adv ≥ advantage_threshold AND either
                   (a) we lost outright, or
                   (b) actual value loss > underperformance_threshold ×
                       fair-trade expectation given pre_adv. Catches
                       Pyrrhic wins (e.g. 21 marauders kill 1 mutalisk
                       but lose 12 marauders doing it).
    """
    s_my = side_value(record.start.my_units, record.start.enemy_units)
    s_en = side_value(record.start.enemy_units, record.start.my_units)
    e_my = side_value(record.end.my_units, record.start.enemy_units)
    e_en = side_value(record.end.enemy_units, record.start.my_units)

    pre_adv = (s_my / s_en) if s_en > 0 else float("inf")

    my_loss_frac = 1.0 - (e_my / s_my) if s_my > 0 else 0.0
    en_loss_frac = 1.0 - (e_en / s_en) if s_en > 0 else 0.0

    abs_my_loss = max(0.0, s_my - e_my)
    abs_en_loss = max(0.0, s_en - e_en)

    # Fair-trade expectation: in a clean fight at pre_adv ratio of
    # values, our absolute loss should be ≈ enemy_loss / pre_adv.
    # Underperformance = ratio of actual to fair.
    if pre_adv > 0 and pre_adv != float("inf") and abs_en_loss > 0:
        fair_my_loss = abs_en_loss / pre_adv
        underperf = abs_my_loss / max(1.0, fair_my_loss)
    elif abs_en_loss <= 0 and abs_my_loss > 0:
        underperf = float("inf")
    else:
        underperf = 0.0

    # Outcome label
    if not record.end.my_units and record.end.enemy_units:
        outcome = "LOSS"
    elif record.end.my_units and not record.end.enemy_units:
        outcome = ("PYRRHIC_WIN" if underperf > underperformance_threshold
                   else "WIN")
    elif my_loss_frac > en_loss_frac + 0.2:
        outcome = "LOSS"
    elif en_loss_frac > my_loss_frac + 0.2:
        outcome = ("PYRRHIC_WIN" if underperf > underperformance_threshold
                   else "WIN")
    else:
        outcome = "TRADE"

    # Filter rules
    if record.duration < min_duration_sec:
        return OracleVerdict(pre_adv, my_loss_frac, en_loss_frac,
                             abs_my_loss, abs_en_loss, underperf,
                             outcome, False,
                             f"too short ({record.duration:.1f}s)")
    if s_my < min_engagement_value or s_en < min_engagement_value:
        return OracleVerdict(pre_adv, my_loss_frac, en_loss_frac,
                             abs_my_loss, abs_en_loss, underperf,
                             outcome, False,
                             f"too small (my={s_my:.0f}, en={s_en:.0f})")

    mission = getattr(record, "mission", "FIGHT")

    if mission == "SKIRMISH":
        # Small-force probes (scout/harass): pre_adv-based "should win"
        # is the wrong frame — losing the unit is fine if intent was
        # info or worker damage. Eventually a separate cost variant will
        # score these missions on damage-dealt-per-cost rather than
        # trade ratio.
        return OracleVerdict(pre_adv, my_loss_frac, en_loss_frac,
                             abs_my_loss, abs_en_loss, underperf,
                             outcome, False,
                             f"[SKIRMISH] outcome={outcome}, "
                             f"dealt {abs_en_loss:.0f} val for "
                             f"{abs_my_loss:.0f} cost")

    favored_pre = pre_adv >= advantage_threshold
    bled_too_much = underperf > underperformance_threshold
    flagged = favored_pre and (outcome == "LOSS" or bled_too_much)

    if flagged:
        reason = (f"[{mission}] pre_adv={pre_adv:.2f} {outcome}, "
                  f"underperf={underperf:.1f}× "
                  f"(lost {abs_my_loss:.0f} val to deal {abs_en_loss:.0f})")
    else:
        reason = (f"[{mission}] pre_adv={pre_adv:.2f}, outcome={outcome}, "
                  f"loss {my_loss_frac*100:.0f}% / {en_loss_frac*100:.0f}%, "
                  f"underperf={underperf:.1f}×")

    return OracleVerdict(pre_adv, my_loss_frac, en_loss_frac,
                         abs_my_loss, abs_en_loss, underperf,
                         outcome, flagged, reason)
