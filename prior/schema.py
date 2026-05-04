"""
State-action schema for the soft prior.

Decisions for v1:
  - Focus Terran (the user's bot race) for the action set, with hooks to
    extend per-race later.
  - State key = (my_race, opp_race, time_bin, supply_bin, structures_sig).
    Minerals/gas dropped in v1 to keep state space manageable; AlphaStar
    used build-order edit distance over (first 20 builds) which is
    similar to our structures_sig.
  - Time bin = 5-second granularity for first 7 minutes (the only window
    where this prior is genuinely useful — see Eureka conversation
    notes).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import FrozenSet, Optional, Tuple


# ─── Action set ──────────────────────────────────────────────────
# We only record build/train events that change the macro state.
# Worker training (SCV/Probe/Drone) is included because pace of
# economy IS a macro decision in the early game.

TERRAN_STRUCTURES = frozenset({
    "CommandCenter", "OrbitalCommand", "PlanetaryFortress",
    "SupplyDepot", "Refinery", "Barracks", "BarracksTechLab",
    "BarracksReactor", "Factory", "FactoryTechLab", "FactoryReactor",
    "Starport", "StarportTechLab", "StarportReactor",
    "EngineeringBay", "Armory", "FusionCore", "GhostAcademy",
    "MissileTurret", "Bunker", "SensorTower",
})

TERRAN_UNITS = frozenset({
    "SCV", "Marine", "Marauder", "Reaper", "Ghost",
    "Hellion", "Hellbat", "WidowMine", "SiegeTank", "Cyclone",
    "Thor", "Medivac", "VikingFighter", "Liberator", "Banshee",
    "Raven", "Battlecruiser",
})

PROTOSS_STRUCTURES = frozenset({
    "Nexus", "Pylon", "Assimilator", "Gateway", "WarpGate",
    "CyberneticsCore", "Forge", "PhotonCannon", "ShieldBattery",
    "TwilightCouncil", "TemplarArchive", "DarkShrine",
    "RoboticsFacility", "RoboticsBay", "Stargate", "FleetBeacon",
})

PROTOSS_UNITS = frozenset({
    "Probe", "Zealot", "Stalker", "Sentry", "Adept", "HighTemplar",
    "DarkTemplar", "Archon", "Immortal", "Colossus", "Disruptor",
    "Observer", "WarpPrism", "Phoenix", "VoidRay", "Oracle",
    "Carrier", "Tempest", "Mothership",
})

ZERG_STRUCTURES = frozenset({
    "Hatchery", "Lair", "Hive", "Extractor", "SpawningPool",
    "EvolutionChamber", "RoachWarren", "BanelingNest",
    "HydraliskDen", "Spire", "GreaterSpire", "InfestationPit",
    "UltraliskCavern", "NydusNetwork", "LurkerDen",
    "SpineCrawler", "SporeCrawler",
})

ZERG_UNITS = frozenset({
    "Drone", "Queen", "Zergling", "Baneling", "Roach", "Ravager",
    "Hydralisk", "Lurker", "Mutalisk", "Corruptor", "BroodLord",
    "Infestor", "Viper", "Ultralisk", "Overlord", "Overseer",
    "SwarmHost",
})

ALL_STRUCTURES = TERRAN_STRUCTURES | PROTOSS_STRUCTURES | ZERG_STRUCTURES
ALL_UNITS = TERRAN_UNITS | PROTOSS_UNITS | ZERG_UNITS

# Race code helpers
RACE_CODE = {"Terran": "T", "Protoss": "P", "Zerg": "Z"}


# ─── State key ───────────────────────────────────────────────────
# Time bins: 5-second granularity through minute 7. Beyond that the
# state space explodes — bin to 30 seconds for the trailing window
# but really, the prior is only trustworthy in the early game.

TIME_BIN_SECONDS_EARLY = 5
TIME_BIN_SECONDS_LATE = 30
EARLY_GAME_CUTOFF_SEC = 7 * 60     # 7:00 in-game
LATE_GAME_CUTOFF_SEC = 15 * 60     # cap; events after this are discarded


def time_bin(time_sec: float) -> int:
    """Returns a non-negative integer bin id from game time in seconds."""
    if time_sec < 0:
        return 0
    if time_sec < EARLY_GAME_CUTOFF_SEC:
        return int(time_sec // TIME_BIN_SECONDS_EARLY)
    # Continue bin numbering past the early cutoff with coarser bins
    early_bins = EARLY_GAME_CUTOFF_SEC // TIME_BIN_SECONDS_EARLY
    extra = (time_sec - EARLY_GAME_CUTOFF_SEC) // TIME_BIN_SECONDS_LATE
    return int(early_bins + extra)


# Supply bins: coarse — stays informative but compresses state space.
SUPPLY_BIN_EDGES = (0, 12, 16, 22, 30, 40, 55, 70, 90, 120, 200)


def supply_bin(supply_used: int) -> int:
    """Bin index 0..len(EDGES)-1."""
    for i in range(len(SUPPLY_BIN_EDGES) - 1):
        if supply_used < SUPPLY_BIN_EDGES[i + 1]:
            return i
    return len(SUPPLY_BIN_EDGES) - 1


@dataclass(frozen=True)
class StateKey:
    """Hashable state signature. Used as a dict key in the lookup table."""
    my_race: str            # "T"/"P"/"Z"
    opp_race: str
    time_b: int             # time_bin output
    supply_b: int           # supply_bin output
    # Frozenset of (struct_name, count) tuples — represents what the
    # player has BUILT so far (regardless of current alive status).
    # Sorted so equality and hash are stable.
    structures: FrozenSet[Tuple[str, int]]

    @staticmethod
    def from_state(my_race: str, opp_race: str, time_sec: float,
                   supply_used: int, structures_count: dict) -> "StateKey":
        return StateKey(
            my_race=my_race,
            opp_race=opp_race,
            time_b=time_bin(time_sec),
            supply_b=supply_bin(supply_used),
            structures=frozenset(structures_count.items()),
        )


# ─── Action ──────────────────────────────────────────────────────
@dataclass(frozen=True)
class Action:
    """An action recorded at the start of a build/train event."""
    kind: str               # "build" or "train"
    target: str             # unit / structure type name (e.g., "Barracks")

    def __str__(self):
        return f"{self.kind}:{self.target}"


# ─── Event row (parquet schema) ──────────────────────────────────
# Stored per (replay, player, event). Aggregator groups by StateKey.
EVENT_COLUMNS = [
    "replay_id", "player_idx",
    "my_race", "opp_race",
    "time_sec", "time_b",
    "supply_used", "supply_b",
    "structures_str",        # repr of frozenset of (type, count)
    "action_kind", "action_target",
    "minerals", "gas",
    "winner_player",         # 1/2 or 0 if unknown — for filtering by winner
]
