"""Layer C — ScoutActionLibrary + hand-curated seed entries.

The library holds ScoutActionSpec entries indexed by (race, opp_race,
t_bin). The hand-curated seeds in this file are the v1 menu — six
NL-described actions that cover the common Terran scouting tactics.

Replay-mined entries (next session) will be appended via the same
LibraryEntry shape, so the optimizer doesn't need to know the
provenance.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, List, Optional, Tuple

from .spec import (RETREAT_ARRIVED, RETREAT_ARRIVED_AND_DWELLED,
                    RETREAT_LOW_HP, RETREAT_NEVER, RETREAT_SAW_DANGER,
                    RETREAT_TOOK_DAMAGE, ScoutActionSpec, UNIT_MEDIVAC,
                    UNIT_NONE, UNIT_REAPER, UNIT_SCV, make_spec)
from .symbols import Symbol


# ── Library entry ───────────────────────────────────────────

# Time bins used to bucket spec applicability.
# Keep these in sync with the prior pipeline if we ever cross-index.
T_OPENING = "opening"        # 0 - 90s
T_EARLY = "early"            # 90 - 240s
T_MID = "mid"                # 240 - 480s
T_LATE = "late"              # 480 - 900s
T_END = "end"                # 900s+

VALID_T_BINS = frozenset({T_OPENING, T_EARLY, T_MID, T_LATE, T_END})


def t_bin_for(t: float) -> str:
    if t < 90:
        return T_OPENING
    if t < 240:
        return T_EARLY
    if t < 480:
        return T_MID
    if t < 900:
        return T_LATE
    return T_END


@dataclass(frozen=True)
class LibraryEntry:
    spec: ScoutActionSpec
    # State keys this entry is applicable to. Empty set means "any state".
    # Format: (my_race, opp_race_or_None, t_bin)
    applicable_to: Tuple[Tuple[str, Optional[str], str], ...] = ()
    # Empirical frequency (replay-mined). 1.0 for hand-coded seeds —
    # the optimizer multiplicative-prior will treat them uniformly.
    frequency: float = 1.0
    # Provenance: "hand_coded", "replay_mined", "claude_proposed", ...
    provenance: str = "hand_coded"


@dataclass
class ScoutActionLibrary:
    entries: List[LibraryEntry] = field(default_factory=list)

    def candidates_for(self, my_race: str, opp_race: Optional[str],
                        game_time: float) -> List[LibraryEntry]:
        """Entries applicable to the current state. An entry with empty
        `applicable_to` matches every state; otherwise we require at
        least one matching key."""
        bin_now = t_bin_for(game_time)
        out: List[LibraryEntry] = []
        for entry in self.entries:
            if not entry.applicable_to:
                out.append(entry)
                continue
            for (mr, opr, tb) in entry.applicable_to:
                if mr != my_race:
                    continue
                if opr is not None and opp_race is not None and opr != opp_race:
                    continue
                if tb != bin_now:
                    continue
                out.append(entry)
                break
        return out

    def add(self, entry: LibraryEntry) -> None:
        self.entries.append(entry)

    def __len__(self):
        return len(self.entries)


# ── Hand-curated seed library — Terran ──────────────────────

# Notes on expected_obs:
# Maps each spec's predicted observations conditional on the *true*
# opponent class. The optimizer's ΔH calc uses these to weight how
# much information a given scout would yield against the current
# belief. Counts are rough — what we'd see if we successfully
# delivered the scout, not what we'd see in worst case.


def _spec_worker_scout_main_quick() -> ScoutActionSpec:
    return make_spec(
        name="worker_scout_main_quick",
        description=(
            "Send an SCV to the enemy main early in the game. Glance "
            "at production buildings and gas timing, then return home. "
            "Cheap, gives the strongest signal at t < 2:30."),
        unit=UNIT_SCV,
        waypoints=[Symbol.ENEMY_MAIN],
        dwell_at=Symbol.ENEMY_MAIN,
        dwell_seconds=8.0,
        retreat_to=Symbol.HOME_MAIN,
        retreat_when=RETREAT_ARRIVED_AND_DWELLED,
        timeout_sec=120.0,
        area_score=1.0,
        risk_modifier=1.5,    # touches main but retreats fast; medium risk
        expected_obs={
            # Z early_rush: single spawning pool + lings forming
            "early_rush": {"SpawningPool": 1, "Zergling": 6,
                            "Hatchery": 1},
            # P early_rush: gateway + zealots, no expand
            # Mixed Z/P: assume worst-of
            "tech_rush": {"Lair": 1, "RoachWarren": 1, "Refinery": 1,
                           "Hatchery": 1},
            "economic_greedy": {"Hatchery": 2, "Refinery": 1,
                                 "Drone": 12},
            "harass": {"Spire": 1, "Refinery": 1, "Hatchery": 1},
            "standard_macro": {"Hatchery": 1, "SpawningPool": 1,
                                "Refinery": 1, "Drone": 8},
            # If genuinely unknown class, assume we see at least the
            # main + some prod
            "unknown": {"Hatchery": 1, "SpawningPool": 1},
        },
    )


def _spec_worker_check_natural() -> ScoutActionSpec:
    return make_spec(
        name="worker_check_natural",
        description=(
            "Send an SCV to the enemy natural to determine whether "
            "they have expanded. Strong signal for greedy vs 1-base."),
        unit=UNIT_SCV,
        waypoints=[Symbol.ENEMY_NATURAL],
        dwell_at=Symbol.ENEMY_NATURAL,
        dwell_seconds=4.0,
        retreat_to=Symbol.HOME_MAIN,
        retreat_when=RETREAT_ARRIVED_AND_DWELLED,
        timeout_sec=90.0,
        area_score=0.7,
        risk_modifier=0.7,    # natural is rarely defended early; safer
        expected_obs={
            # If they're rushing, no natural — we see nothing here
            "early_rush": {},
            # Tech rush — likely no natural, see only natural pad
            "tech_rush": {},
            # Greedy — natural taken, drones mining
            "economic_greedy": {"Hatchery": 1, "Drone": 4},
            # Harass — usually has expanded (defensive style)
            "harass": {"Hatchery": 1},
            # Standard — depends, give a half signal
            "standard_macro": {"Hatchery": 1},
            "unknown": {},
        },
    )


def _spec_worker_circle_main_perimeter() -> ScoutActionSpec:
    return make_spec(
        name="worker_circle_main_perimeter",
        description=(
            "Send an SCV around the perimeter of the enemy main, peeking "
            "at corners. Sees more area than a direct main poke and "
            "often catches hidden tech buildings. Higher kill risk."),
        unit=UNIT_SCV,
        waypoints=[Symbol.ENEMY_MAIN_CORNER_NE,
                    Symbol.ENEMY_MAIN_CORNER_NW,
                    Symbol.ENEMY_MAIN_CORNER_SW],
        dwell_at=None,
        dwell_seconds=0.0,
        retreat_to=Symbol.HOME_MAIN,
        retreat_when=RETREAT_ARRIVED,
        timeout_sec=120.0,
        area_score=2.5,
        risk_modifier=3.0,    # circles inside enemy main — highest risk
        expected_obs={
            # Hidden tech is the load-bearing signal here
            "early_rush": {"SpawningPool": 1, "Zergling": 6},
            "tech_rush": {"Lair": 1, "Spire": 1, "RoachWarren": 1,
                           "InfestationPit": 1, "BanelingNest": 1},
            "economic_greedy": {"Hatchery": 2, "Refinery": 1},
            "harass": {"Spire": 1, "RoachWarren": 1, "Refinery": 1},
            "standard_macro": {"SpawningPool": 1, "RoachWarren": 1,
                                "Refinery": 1},
            "unknown": {"SpawningPool": 1, "Refinery": 1},
        },
    )


def _spec_reaper_poke_main() -> ScoutActionSpec:
    return make_spec(
        name="reaper_poke_main",
        description=(
            "Take the first reaper and poke the enemy main. Reaper has "
            "vision over cliffs and can pull back at half HP, so this "
            "gives sustained vision compared to an SCV scout."),
        unit=UNIT_REAPER,
        waypoints=[Symbol.ENEMY_MAIN],
        dwell_at=Symbol.ENEMY_MAIN,
        dwell_seconds=15.0,
        retreat_to=Symbol.HOME_MAIN,
        retreat_when=RETREAT_LOW_HP,
        timeout_sec=90.0,
        area_score=2.0,
        risk_modifier=1.0,    # reaper baseline — auto-retreat at low HP
        expected_obs={
            # Reaper sees more than a worker because it dwells longer
            "early_rush": {"SpawningPool": 1, "Zergling": 8,
                            "Queen": 1, "Hatchery": 1},
            "tech_rush": {"Lair": 1, "Spire": 1, "RoachWarren": 1,
                           "Refinery": 1, "InfestationPit": 1},
            "economic_greedy": {"Hatchery": 2, "Drone": 14,
                                 "Queen": 2},
            "harass": {"Spire": 1, "Mutalisk": 2, "Refinery": 1,
                        "Hatchery": 1},
            "standard_macro": {"SpawningPool": 1, "RoachWarren": 1,
                                "Refinery": 1, "Roach": 4},
            "unknown": {"Hatchery": 1, "SpawningPool": 1, "Refinery": 1},
        },
    )


def _spec_reaper_check_natural_mineral_line() -> ScoutActionSpec:
    return make_spec(
        name="reaper_check_natural_mineral_line",
        description=(
            "Reaper jumps onto the natural's mineral line, checks worker "
            "count, and retreats. Diagnostic of how saturated their "
            "natural is — distinguishes greedy from harassed."),
        unit=UNIT_REAPER,
        waypoints=[Symbol.ENEMY_NATURAL_MINERAL_LINE],
        dwell_at=Symbol.ENEMY_NATURAL_MINERAL_LINE,
        dwell_seconds=8.0,
        retreat_to=Symbol.HOME_MAIN,
        retreat_when=RETREAT_LOW_HP,
        timeout_sec=75.0,
        area_score=0.8,
        risk_modifier=1.2,    # natural mineral line; queens may retaliate
        expected_obs={
            "early_rush": {},
            "tech_rush": {},
            "economic_greedy": {"Hatchery": 1, "Drone": 12},
            "harass": {"Hatchery": 1, "Drone": 6},
            "standard_macro": {"Hatchery": 1, "Drone": 10},
            "unknown": {},
        },
    )


def _spec_medivac_overflight_main() -> ScoutActionSpec:
    return make_spec(
        name="medivac_overflight_main",
        description=(
            "Fly an unloaded Medivac across the enemy main. Reveals "
            "tech buildings and air production at low risk because the "
            "medivac is fast and survives unless they have anti-air."),
        unit=UNIT_MEDIVAC,
        waypoints=[Symbol.ENEMY_MAIN_CORNER_NW, Symbol.ENEMY_MAIN,
                    Symbol.ENEMY_MAIN_CORNER_SE],
        dwell_at=None,
        dwell_seconds=0.0,
        retreat_to=Symbol.HOME_MAIN,
        retreat_when=RETREAT_TOOK_DAMAGE,
        timeout_sec=60.0,
        area_score=3.0,
        risk_modifier=1.0,    # medivac is tanky enough at baseline
        expected_obs={
            # Medivac sees tech, air units, mineral line at once
            "early_rush": {"SpawningPool": 1, "Zergling": 8,
                            "Queen": 1, "Hatchery": 1},
            "tech_rush": {"Lair": 1, "Spire": 1, "RoachWarren": 1,
                           "InfestationPit": 1, "Refinery": 1,
                           "HydraliskDen": 1},
            "economic_greedy": {"Hatchery": 2, "Drone": 30,
                                 "Queen": 3},
            "harass": {"Spire": 1, "Mutalisk": 4,
                        "Hatchery": 1, "Refinery": 1},
            "standard_macro": {"RoachWarren": 1, "Refinery": 1,
                                "Roach": 6, "Queen": 2},
            "unknown": {"Hatchery": 1, "Refinery": 1},
        },
    )


def _spec_idle() -> ScoutActionSpec:
    return make_spec(
        name="idle",
        description=(
            "Do nothing. Baseline action; selected when J/cost of every "
            "scouting action is negative or below the activation "
            "threshold."),
        unit=UNIT_NONE,
        waypoints=[],
        dwell_at=None,
        dwell_seconds=0.0,
        retreat_to=Symbol.HOME_MAIN,
        retreat_when=RETREAT_NEVER,
        timeout_sec=1.0,
        area_score=0.0,
        expected_obs={},
    )


# ── Public factory ──────────────────────────────────────────

def default_terran_seed_library() -> ScoutActionLibrary:
    """The v1 hand-coded library for Terran. Six scouting actions plus
    an idle baseline; replay-mined entries get appended later in the
    same library object."""
    lib = ScoutActionLibrary()
    seed_specs = [
        _spec_worker_scout_main_quick(),
        _spec_worker_check_natural(),
        _spec_worker_circle_main_perimeter(),
        _spec_reaper_poke_main(),
        _spec_reaper_check_natural_mineral_line(),
        _spec_medivac_overflight_main(),
        _spec_idle(),
    ]
    for spec in seed_specs:
        # frequency=0.0 makes seeds neutral under W_OPT_FREQ_PRIOR
        # (numerator × (1 + W·0) = unchanged). Replay-mined entries
        # carry positive frequencies that lift them above the seeds.
        # No effect when W_OPT_FREQ_PRIOR=0.0 (default).
        lib.add(LibraryEntry(spec=spec, frequency=0.0,
                              provenance="hand_coded"))
    return lib
