"""
MacroPolicy — strategic build-phase decision tree.

Each phase is a target *composition* + a list of *transition rules*.
Each step the policy returns the current phase; a phase change is
sticky for ≥10 game-seconds to prevent thrashing on noisy scout data.

Phases:
  start            — bootstrap CC, depot, first rax
  bio_open         — default 1-base bio; default branch
  marauder_focus   — heavy marauder (vs zealot/stalker scouts)
  anti_air         — marines + vikings + early starport (vs air scouts)
  mech_transition  — tanks + marines (vs roach mass / mech mirror)
  expand_safely    — drop a 2nd CC (game_time > 4min)
  late_bio         — 2-base bio with vikings + ghosts

Each phase exposes:
  target_composition: Dict[UnitTypeId, int]
  unit_weights: Dict[UnitTypeId, float]    # priority for the LP
  attack_supply: int                       # supply count to push out
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Tuple

from sc2.bot_ai import BotAI
from sc2.ids.unit_typeid import UnitTypeId

from .scouting import ScoutingTracker


# ─── Phase definitions ────────────────────────────────────────

@dataclass
class Phase:
    name: str
    target_composition: Dict[UnitTypeId, int]
    unit_weights: Dict[UnitTypeId, float]
    attack_supply: int = 28
    attack_unit_count: int = 18

    # List of (predicate, next_phase_name) — first match wins.
    transitions: List[Tuple[Callable[[BotAI, ScoutingTracker], bool], str]] = \
        field(default_factory=list)


# Common weights snippet
W_BIO   = {UnitTypeId.MARINE: 1.0, UnitTypeId.MARAUDER: 0.7,
           UnitTypeId.MEDIVAC: 0.5, UnitTypeId.VIKINGFIGHTER: 0.0,
           UnitTypeId.BANSHEE: 0.0, UnitTypeId.SCV: 0.4}
W_MARAUDER = {UnitTypeId.MARINE: 0.6, UnitTypeId.MARAUDER: 1.2,
              UnitTypeId.MEDIVAC: 0.7, UnitTypeId.VIKINGFIGHTER: 0.0,
              UnitTypeId.BANSHEE: 0.0, UnitTypeId.SCV: 0.4}
W_ANTI_AIR = {UnitTypeId.MARINE: 1.1, UnitTypeId.MARAUDER: 0.4,
              UnitTypeId.MEDIVAC: 0.5, UnitTypeId.VIKINGFIGHTER: 2.0,
              UnitTypeId.BANSHEE: 0.0, UnitTypeId.SCV: 0.4}
W_LATE_BIO = {UnitTypeId.MARINE: 1.0, UnitTypeId.MARAUDER: 0.9,
              UnitTypeId.MEDIVAC: 0.7, UnitTypeId.VIKINGFIGHTER: 0.6,
              UnitTypeId.BANSHEE: 0.5, UnitTypeId.SCV: 0.3}


def _has_scouted_air(bot: BotAI, st: ScoutingTracker) -> bool:
    return st.has_air_threat()


def _has_scouted_zealot_rush(bot: BotAI, st: ScoutingTracker) -> bool:
    return st.has_zealot_rush()


def _has_scouted_zergling_rush(bot: BotAI, st: ScoutingTracker) -> bool:
    return st.has_zergling_rush()


def _has_scouted_roach(bot: BotAI, st: ScoutingTracker) -> bool:
    return st.has_roach_push()


def _has_marauder_target(bot: BotAI, st: ScoutingTracker) -> bool:
    """Generic 'enemy fields ranged armored ground' signal."""
    return (st.score("protoss_stalker") > 1.0
            or st.score("protoss_robo") > 1.0)


def _early(bot: BotAI, _st: ScoutingTracker) -> bool:
    return bot.time < 5 * 60


def _have_first_rax(bot: BotAI, _st: ScoutingTracker) -> bool:
    return bot.structures(UnitTypeId.BARRACKS).ready.exists


def _supply_above(thresh):
    return lambda bot, _st: bot.supply_used >= thresh


def _time_above(t_sec):
    return lambda bot, _st: bot.time >= t_sec


# ─── Phase library ────────────────────────────────────────────

PHASES: Dict[str, Phase] = {
    "start": Phase(
        name="start",
        target_composition={UnitTypeId.MARINE: 4},
        unit_weights=W_BIO,
        attack_unit_count=999,   # never attack from start phase
        transitions=[(_have_first_rax, "bio_open")],
    ),

    "bio_open": Phase(
        name="bio_open",
        target_composition={
            UnitTypeId.MARINE: 16,
            UnitTypeId.MARAUDER: 4,
            UnitTypeId.MEDIVAC: 1,
        },
        unit_weights=W_BIO,
        attack_supply=24,
        attack_unit_count=14,
        transitions=[
            (_has_scouted_air, "anti_air"),
            (_has_scouted_zealot_rush, "marauder_focus"),
            (_has_scouted_zergling_rush, "marauder_focus"),
            (_has_scouted_roach, "marauder_focus"),
            (_has_marauder_target, "marauder_focus"),
            (_time_above(5 * 60), "expand_safely"),
        ],
    ),

    "marauder_focus": Phase(
        name="marauder_focus",
        target_composition={
            UnitTypeId.MARINE: 8,
            UnitTypeId.MARAUDER: 10,
            UnitTypeId.MEDIVAC: 2,
        },
        unit_weights=W_MARAUDER,
        attack_supply=30,
        attack_unit_count=18,
        transitions=[
            (_has_scouted_air, "anti_air"),
            (_time_above(6 * 60), "late_bio"),
        ],
    ),

    "anti_air": Phase(
        name="anti_air",
        target_composition={
            UnitTypeId.MARINE: 20,
            UnitTypeId.MARAUDER: 2,
            UnitTypeId.MEDIVAC: 2,
            UnitTypeId.VIKINGFIGHTER: 8,
        },
        unit_weights=W_ANTI_AIR,
        attack_supply=32,
        attack_unit_count=22,
        # Don't auto-revert if air threat is still present — re-evaluate
        # via the scouting check from late_bio. Transitions on time alone
        # can leave us back in bio while mutas continue to harass.
        transitions=[],
    ),

    "expand_safely": Phase(
        name="expand_safely",
        target_composition={
            UnitTypeId.MARINE: 16,
            UnitTypeId.MARAUDER: 4,
            UnitTypeId.MEDIVAC: 2,
        },
        unit_weights=W_BIO,
        attack_supply=34,
        attack_unit_count=22,
        transitions=[
            (_has_scouted_air, "anti_air"),
            (_supply_above(50), "late_bio"),
            # Fallback: when workers are being harassed faster than replaced,
            # supply trends DOWN and the supply>50 predicate never fires.
            # g007/g014 (v3) deadlocked here for 200+ sec until base died.
            (_time_above(7 * 60), "late_bio"),
        ],
    ),

    "late_bio": Phase(
        name="late_bio",
        target_composition={
            UnitTypeId.MARINE: 24,
            UnitTypeId.MARAUDER: 8,
            UnitTypeId.MEDIVAC: 4,
            UnitTypeId.VIKINGFIGHTER: 4,
            UnitTypeId.BANSHEE: 2,
        },
        unit_weights=W_LATE_BIO,
        attack_supply=60,
        attack_unit_count=30,
        # Stay in late_bio but pivot to anti_air emergency mode if air
        # threat shows up late. Without this an unscouted muta tech
        # switch wipes our worker line uncontested.
        transitions=[(_has_scouted_air, "anti_air")],
    ),
}


# ─── Policy walker ─────────────────────────────────────────────

@dataclass
class MacroPolicy:
    current_phase_name: str = "start"
    last_transition_time: float = 0.0
    history: List[Tuple[float, str]] = field(default_factory=list)
    sticky_window: float = 10.0

    def step(self, bot: BotAI, scouting: ScoutingTracker) -> Phase:
        now = float(bot.time)
        # Sticky lock to prevent flapping.
        if now - self.last_transition_time < self.sticky_window:
            return PHASES[self.current_phase_name]

        cur = PHASES[self.current_phase_name]
        for predicate, next_name in cur.transitions:
            try:
                if predicate(bot, scouting):
                    if next_name != self.current_phase_name:
                        self.history.append((now, next_name))
                        self.current_phase_name = next_name
                        self.last_transition_time = now
                        print(f"[MACRO] phase → {next_name} at t={now:.1f}s "
                              f"(scouting: {scouting.summary()})")
                    return PHASES[next_name]
            except Exception:
                continue
        return cur

    def current(self) -> Phase:
        return PHASES[self.current_phase_name]
