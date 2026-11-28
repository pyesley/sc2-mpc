"""ObservationLog — Layer 2 of the adaptive-strategy stack.

Pure, structured tracker of what we have seen of the enemy. No
interpretation; that is Layer 3 (opponent_classifier.py).

Every step the bot calls update(bot). For each enemy unit/structure
currently visible we record:
  - first_seen_time
  - last_seen_time
  - max_count_seen   (max simultaneous count in vision)

Plus a few derived signals (natural_taken_time, first_gas_time, ...)
because those are unambiguous functions of the per-type log.

Test surface:
  - update() must be deterministic in a fake bot.
  - has_seen / first_seen / count_seen must reflect the inputs.
  - natural_taken_time fires the first time we see a townhall at the
    enemy natural expansion location.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple


# ── Type-name buckets (for race classification & natural detection) ──

TOWNHALL_NAMES = frozenset({
    # Terran
    "CommandCenter", "OrbitalCommand", "PlanetaryFortress",
    # Protoss
    "Nexus",
    # Zerg
    "Hatchery", "Lair", "Hive",
})

GAS_STRUCTURE_NAMES = frozenset({
    "Refinery", "Assimilator", "Extractor",
})

# Production buildings, by race — used for "tech committed?" derived signals
TERRAN_PROD = frozenset({"Barracks", "Factory", "Starport"})
PROTOSS_PROD = frozenset({"Gateway", "WarpGate", "RoboticsFacility", "Stargate"})
ZERG_PROD = frozenset({"SpawningPool", "RoachWarren", "BanelingNest",
                        "HydraliskDen", "Spire", "InfestationPit",
                        "UltraliskCavern"})


@dataclass
class TypeObservation:
    """Per-type observation record. Used for both units and structures."""
    type_name: str
    first_seen_time: float
    last_seen_time: float
    max_count_seen: int       # max simultaneous count in our vision
    last_count: int           # most recent count
    # Coarse cluster of one position per first-seen instance.
    # Cap at small N to avoid memory bloat across long games.
    sample_positions: List[Tuple[float, float]] = field(default_factory=list)


@dataclass
class ObservationLog:
    """Pure observational state. No interpretation logic.

    update() walks the bot's currently-visible enemy units/structures
    and merges them with prior observations.
    """
    structures: Dict[str, TypeObservation] = field(default_factory=dict)
    units: Dict[str, TypeObservation] = field(default_factory=dict)
    # Tag memory: every enemy unit seen and not known to be dead,
    # tag -> (type name, last seen). `units[...].max_count_seen` only
    # ever goes up, so after we killed an army the attack gate still
    # counted it (a 74-unit army sat at ratio 1.87 until supply 170).
    alive: Dict[int, Tuple[str, float]] = field(default_factory=dict)

    # Derived signals — set by update() when first satisfied
    natural_taken_time: Optional[float] = None
    third_taken_time: Optional[float] = None
    first_gas_time: Optional[float] = None
    enemy_main_pos: Optional[Tuple[float, float]] = None
    enemy_natural_pos: Optional[Tuple[float, float]] = None

    # Cached count of distinct townhall positions seen (for natural
    # detection without sc2 expansion plumbing in tests)
    _townhall_positions: List[Tuple[float, float]] = field(default_factory=list)

    # ── Update path ──────────────────────────────────────────

    def update(self, bot) -> None:
        """Read enemy_units / enemy_structures from the bot and merge.

        bot is anything with these attributes:
          - time: float (game seconds)
          - enemy_units: iterable of objects with type_id.name and position
          - enemy_structures: iterable of objects with type_id.name and position
          - enemy_start_locations: list of Point2-like (used once for main pos)
        """
        now = float(bot.time)

        # Set enemy_main_pos once
        if self.enemy_main_pos is None:
            try:
                p = bot.enemy_start_locations[0]
                self.enemy_main_pos = (float(p.x), float(p.y))
            except Exception:
                pass

        # Set enemy_natural_pos once if the helper is available
        if self.enemy_natural_pos is None:
            nat = self._infer_natural(bot)
            if nat is not None:
                self.enemy_natural_pos = nat

        self._merge(self.structures, bot.enemy_structures, now,
                    capture_positions=True)
        self._merge(self.units, bot.enemy_units, now,
                    capture_positions=False)
        try:
            for u in bot.enemy_units:
                self.alive[u.tag] = (u.type_id.name, now)
            for tag in (getattr(bot.state, "dead_units", None) or ()):
                self.alive.pop(tag, None)
            # A unit not seen for W_ENEMY_MEMORY_S (300) is forgotten:
            # it may have died out of sight or morphed.
            ttl = float(os.environ.get("W_ENEMY_MEMORY_S", "300"))
            if self.alive and int(now) != getattr(self, "_alive_gc_t", -1):
                self._alive_gc_t = int(now)
                for tag in [t for t, (_, ts) in self.alive.items()
                            if now - ts > ttl]:
                    del self.alive[tag]
        except Exception:
            pass
        # Townhall position tracking: a single type (e.g. Hatchery) can
        # appear at multiple positions. _merge stores only one position
        # per type per tick, so we run a separate pass here that adds
        # any new townhall position to _townhall_positions with a
        # cluster-distance dedupe.
        self._track_townhall_positions(bot.enemy_structures)

        # Derived signals
        self._update_natural_third(now)
        self._update_first_gas(now)

    def _track_townhall_positions(self, enemy_structures) -> None:
        for u in enemy_structures:
            try:
                tname = _normalize_type_name(u.type_id.name)
            except AttributeError:
                continue
            if tname not in TOWNHALL_NAMES:
                continue
            try:
                pos = (float(u.position.x), float(u.position.y))
            except Exception:
                continue
            # Dedupe within a 6-distance cluster
            duplicate = False
            for ex, ey in self._townhall_positions:
                if (ex - pos[0]) ** 2 + (ey - pos[1]) ** 2 < 36.0:
                    duplicate = True
                    break
            if not duplicate:
                self._townhall_positions.append(pos)

    def _merge(self, log: Dict[str, TypeObservation], items, now: float,
               capture_positions: bool) -> None:
        from collections import Counter
        items = list(items)
        counts = Counter()
        first_pos: Dict[str, Tuple[float, float]] = {}
        for u in items:
            try:
                tname = u.type_id.name
            except AttributeError:
                continue
            # Normalize to Title-case style used in our schema
            tname = _normalize_type_name(tname)
            counts[tname] += 1
            if capture_positions and tname not in first_pos:
                try:
                    first_pos[tname] = (float(u.position.x), float(u.position.y))
                except Exception:
                    pass

        for tname, count in counts.items():
            obs = log.get(tname)
            if obs is None:
                obs = TypeObservation(
                    type_name=tname,
                    first_seen_time=now,
                    last_seen_time=now,
                    max_count_seen=count,
                    last_count=count,
                )
                if tname in first_pos:
                    obs.sample_positions.append(first_pos[tname])
                log[tname] = obs
            else:
                obs.last_seen_time = now
                obs.max_count_seen = max(obs.max_count_seen, count)
                obs.last_count = count
                if tname in first_pos and len(obs.sample_positions) < 8:
                    obs.sample_positions.append(first_pos[tname])

    def _infer_natural(self, bot) -> Optional[Tuple[float, float]]:
        """Closest enemy expansion to the enemy main, excluding the main
        itself. Uses bot.expansion_locations_list if available; otherwise
        returns None."""
        main = self.enemy_main_pos
        if main is None:
            return None
        try:
            exps = list(bot.expansion_locations_list)
        except Exception:
            return None
        if not exps:
            return None
        best = None
        best_d2 = None
        for p in exps:
            x, y = float(p.x), float(p.y)
            d2 = (x - main[0]) ** 2 + (y - main[1]) ** 2
            # Skip the main itself (≤4² ≈ 16)
            if d2 < 16.0:
                continue
            if best_d2 is None or d2 < best_d2:
                best_d2 = d2
                best = (x, y)
        return best

    def _update_natural_third(self, now: float) -> None:
        if self.enemy_natural_pos is None or not self._townhall_positions:
            # Without a known natural we still detect "more than one
            # townhall seen" → natural_taken_time at the second one.
            if (self.natural_taken_time is None
                    and self._distinct_th_count() >= 2):
                self.natural_taken_time = now
            if (self.third_taken_time is None
                    and self._distinct_th_count() >= 3):
                self.third_taken_time = now
            return

        nat = self.enemy_natural_pos
        # Closest seen townhall to natural — within 6 distance counts
        if self.natural_taken_time is None:
            for tx, ty in self._townhall_positions:
                d2 = (tx - nat[0]) ** 2 + (ty - nat[1]) ** 2
                if d2 < 36.0:
                    self.natural_taken_time = now
                    break

        if (self.third_taken_time is None
                and self._distinct_th_count() >= 3):
            self.third_taken_time = now

    def _distinct_th_count(self) -> int:
        """Approximate distinct townhall count — clusters ≥6 apart."""
        if not self._townhall_positions:
            return 0
        clusters: List[Tuple[float, float]] = []
        for x, y in self._townhall_positions:
            placed = False
            for cx, cy in clusters:
                if (cx - x) ** 2 + (cy - y) ** 2 < 36.0:
                    placed = True
                    break
            if not placed:
                clusters.append((x, y))
        return len(clusters)

    def _update_first_gas(self, now: float) -> None:
        if self.first_gas_time is not None:
            return
        for gname in GAS_STRUCTURE_NAMES:
            obs = self.structures.get(gname)
            if obs is not None:
                self.first_gas_time = obs.first_seen_time
                return

    # ── Query API ────────────────────────────────────────────

    def has_seen(self, type_name: str) -> bool:
        type_name = _normalize_type_name(type_name)
        return type_name in self.structures or type_name in self.units

    def first_seen(self, type_name: str) -> Optional[float]:
        type_name = _normalize_type_name(type_name)
        for log in (self.structures, self.units):
            obs = log.get(type_name)
            if obs is not None:
                return obs.first_seen_time
        return None

    def count_seen(self, type_name: str) -> int:
        """Max simultaneous count we have ever seen in vision."""
        type_name = _normalize_type_name(type_name)
        for log in (self.structures, self.units):
            obs = log.get(type_name)
            if obs is not None:
                return obs.max_count_seen
        return 0

    def last_count(self, type_name: str) -> int:
        type_name = _normalize_type_name(type_name)
        for log in (self.structures, self.units):
            obs = log.get(type_name)
            if obs is not None:
                return obs.last_count
        return 0

    def enemy_race_inferred(self) -> Optional[str]:
        """Best-effort race inference from anything seen."""
        terran_signals = (TOWNHALL_NAMES & {"CommandCenter", "OrbitalCommand",
                                              "PlanetaryFortress"}) | TERRAN_PROD
        protoss_signals = ({"Nexus", "Pylon"} | PROTOSS_PROD)
        zerg_signals = ({"Hatchery", "Lair", "Hive"} | ZERG_PROD
                         | {"Drone", "Overlord"})
        for name in terran_signals:
            if self.has_seen(name):
                return "T"
        for name in protoss_signals:
            if self.has_seen(name):
                return "P"
        for name in zerg_signals:
            if self.has_seen(name):
                return "Z"
        return None

    def n_production_seen(self) -> int:
        """Total enemy production buildings observed (for greed/aggression)."""
        total = 0
        for name in TERRAN_PROD | PROTOSS_PROD | ZERG_PROD:
            obs = self.structures.get(name)
            if obs is not None:
                total += obs.max_count_seen
        return total

    def summary(self) -> str:
        """One-line debug summary."""
        struct_brief = ",".join(f"{n}×{o.max_count_seen}"
                                 for n, o in sorted(self.structures.items())
                                 if o.max_count_seen > 0)
        unit_brief = ",".join(f"{n}×{o.max_count_seen}"
                               for n, o in sorted(self.units.items())
                               if o.max_count_seen > 0)
        flags = []
        if self.natural_taken_time is not None:
            flags.append(f"nat@{self.natural_taken_time:.0f}")
        if self.third_taken_time is not None:
            flags.append(f"3rd@{self.third_taken_time:.0f}")
        if self.first_gas_time is not None:
            flags.append(f"gas@{self.first_gas_time:.0f}")
        flag_str = " ".join(flags) if flags else "—"
        return (f"race={self.enemy_race_inferred() or '?'} "
                f"struct=[{struct_brief}] unit=[{unit_brief}] {flag_str}")


# ── Helpers ──────────────────────────────────────────────────

def _normalize_type_name(tname: str) -> str:
    """python-sc2's UnitTypeId.name is UPPERCASE (e.g., MARINE,
    SUPPLYDEPOT). Our schema uses Title-case (Marine, SupplyDepot).
    Normalize to Title-case via a small alias table for known multi-
    word types; default to .title() for the rest."""
    aliases = {
        "SUPPLYDEPOT": "SupplyDepot",
        "COMMANDCENTER": "CommandCenter",
        "ORBITALCOMMAND": "OrbitalCommand",
        "PLANETARYFORTRESS": "PlanetaryFortress",
        "BARRACKSTECHLAB": "BarracksTechLab",
        "BARRACKSREACTOR": "BarracksReactor",
        "FACTORYTECHLAB": "FactoryTechLab",
        "FACTORYREACTOR": "FactoryReactor",
        "STARPORTTECHLAB": "StarportTechLab",
        "STARPORTREACTOR": "StarportReactor",
        "ENGINEERINGBAY": "EngineeringBay",
        "FUSIONCORE": "FusionCore",
        "GHOSTACADEMY": "GhostAcademy",
        "MISSILETURRET": "MissileTurret",
        "SENSORTOWER": "SensorTower",
        "WIDOWMINE": "WidowMine",
        "VIKINGFIGHTER": "VikingFighter",
        "VIKINGASSAULT": "VikingAssault",
        "SIEGETANK": "SiegeTank",
        "BATTLECRUISER": "Battlecruiser",
        "HELLIONTANK": "Hellbat",
        "CYBERNETICSCORE": "CyberneticsCore",
        "TWILIGHTCOUNCIL": "TwilightCouncil",
        "TEMPLARARCHIVE": "TemplarArchive",
        "DARKSHRINE": "DarkShrine",
        "ROBOTICSFACILITY": "RoboticsFacility",
        "ROBOTICSBAY": "RoboticsBay",
        "FLEETBEACON": "FleetBeacon",
        "PHOTONCANNON": "PhotonCannon",
        "SHIELDBATTERY": "ShieldBattery",
        "WARPPRISM": "WarpPrism",
        "VOIDRAY": "VoidRay",
        "HIGHTEMPLAR": "HighTemplar",
        "DARKTEMPLAR": "DarkTemplar",
        "SPAWNINGPOOL": "SpawningPool",
        "EVOLUTIONCHAMBER": "EvolutionChamber",
        "ROACHWARREN": "RoachWarren",
        "BANELINGNEST": "BanelingNest",
        "HYDRALISKDEN": "HydraliskDen",
        "GREATERSPIRE": "GreaterSpire",
        "INFESTATIONPIT": "InfestationPit",
        "ULTRALISKCAVERN": "UltraliskCavern",
        "NYDUSNETWORK": "NydusNetwork",
        "LURKERDEN": "LurkerDen",
        "SPINECRAWLER": "SpineCrawler",
        "SPORECRAWLER": "SporeCrawler",
        "SWARMHOST": "SwarmHost",
        "BROODLORD": "BroodLord",
    }
    if tname in aliases:
        return aliases[tname]
    # Already in Title-case (e.g. "Marine") — leave alone
    if tname[:1].isupper() and not tname.isupper():
        return tname
    return tname.title()
