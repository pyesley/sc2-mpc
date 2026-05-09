"""Layer B — ScoutActionSpec.

A ScoutActionSpec is a *declarative* description of a scouting action,
authored in (mostly) natural language. The structured fields encode
the parts the runtime needs to execute — unit type, sequence of named
locations, retreat condition. The free-form `description` field is for
Claude / human reflection only; the runtime never parses it.

The two-surface design keeps the runtime deterministic while preserving
a Claude-friendly representation that survives Eureka iteration.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple


# Retreat clauses understood by the runtime. Spec authors must use one
# of these; arbitrary NL is not parsed.
RETREAT_LOW_HP = "low_hp"                       # < 50% HP
RETREAT_TOOK_DAMAGE = "took_damage"             # any damage taken
RETREAT_ARRIVED = "arrived"                     # reached final waypoint
RETREAT_ARRIVED_AND_DWELLED = "arrived_and_dwelled"
RETREAT_SAW_DANGER = "saw_danger"               # ≥3 aggressive units in vision
RETREAT_NEVER = "never"                         # only timeout / death

VALID_RETREAT_CLAUSES = frozenset({
    RETREAT_LOW_HP,
    RETREAT_TOOK_DAMAGE,
    RETREAT_ARRIVED,
    RETREAT_ARRIVED_AND_DWELLED,
    RETREAT_SAW_DANGER,
    RETREAT_NEVER,
})


# Unit types the runtime can dispatch as scouts. Spec authors should
# stick to these.
UNIT_SCV = "SCV"
UNIT_REAPER = "Reaper"
UNIT_MEDIVAC = "Medivac"
UNIT_OBSERVER = "Observer"
UNIT_OVERLORD = "Overlord"
UNIT_DRONE = "Drone"
UNIT_PROBE = "Probe"
UNIT_NONE = ""    # idle / no-scout action

VALID_UNIT_TYPES = frozenset({
    UNIT_SCV, UNIT_REAPER, UNIT_MEDIVAC,
    UNIT_OBSERVER, UNIT_OVERLORD,
    UNIT_DRONE, UNIT_PROBE, UNIT_NONE,
})


# Opponent-class names that may appear in expected_obs keys.
KNOWN_OPP_CLASSES = frozenset({
    "early_rush", "tech_rush", "economic_greedy",
    "harass", "standard_macro", "unknown",
})


@dataclass(frozen=True)
class ScoutActionSpec:
    """A scouting action expressed as NL + structured fields.

    Authors must populate every field (no hidden defaults that surprise
    Claude when reading specs). `description` is the canonical
    Claude-readable summary; the runtime ignores it.

    Coordinates are *symbolic* — strings from `Symbol`. The runtime
    grounds them at dispatch time via `symbols.ground_symbol`.
    """

    name: str
    description: str
    unit_type: str
    waypoints: Tuple[str, ...]   # ordered list of symbolic waypoints
    dwell_at: Optional[str]      # symbol where we dwell (or None)
    dwell_seconds: float
    retreat_to: str              # symbol to retreat to
    retreat_when: str            # one of VALID_RETREAT_CLAUSES
    timeout_sec: float

    # Expected observations conditional on opponent class.
    # Maps class_name -> {type_name: expected_count_seen}.
    # Used for ΔH (Bayes-adaptive entropy reduction) computation.
    # Empty dict for an unrecognised class means "no signal" — the
    # posterior is assumed equal to the prior (no information).
    expected_obs: Dict[str, Dict[str, int]] = field(default_factory=dict)

    # Coarse area covered by this action, in arbitrary units.
    # Optimizer uses this as the w_A·E[new_area_seen] term.
    # 1.0 ≈ "stand at one location and look around"
    area_score: float = 1.0

    # Per-spec risk multiplier on the unit-type baseline kill probability.
    # 1.0 = baseline; >1.0 = extra dangerous (deep dive, slow circle);
    # <1.0 = safer than baseline (quick peek-and-leave). Authors should
    # set this thoughtfully; the optimizer multiplies it into kill_cost.
    risk_modifier: float = 1.0

    def __post_init__(self):
        # Validate at construction so spec-authoring mistakes fail early
        if self.unit_type not in VALID_UNIT_TYPES:
            raise ValueError(
                f"ScoutActionSpec {self.name!r}: unit_type "
                f"{self.unit_type!r} not in {sorted(VALID_UNIT_TYPES)}")
        if self.retreat_when not in VALID_RETREAT_CLAUSES:
            raise ValueError(
                f"ScoutActionSpec {self.name!r}: retreat_when "
                f"{self.retreat_when!r} not in {sorted(VALID_RETREAT_CLAUSES)}")
        for c in self.expected_obs.keys():
            if c not in KNOWN_OPP_CLASSES:
                raise ValueError(
                    f"ScoutActionSpec {self.name!r}: expected_obs key "
                    f"{c!r} not in {sorted(KNOWN_OPP_CLASSES)}")

    def is_idle(self) -> bool:
        return self.unit_type == UNIT_NONE

    def predicted_unit_types_to_see(self) -> set:
        """Union of all unit/structure types this action might reveal,
        across all opponent classes."""
        out = set()
        for obs in self.expected_obs.values():
            out.update(obs.keys())
        return out


# Ergonomic constructor for the common case (opp-class-conditional obs)
def make_spec(*, name: str, description: str, unit: str,
               waypoints, dwell_at: Optional[str] = None,
               dwell_seconds: float = 0.0,
               retreat_to: str = "home_main",
               retreat_when: str = RETREAT_ARRIVED_AND_DWELLED,
               timeout_sec: float = 90.0,
               expected_obs: Optional[Dict[str, Dict[str, int]]] = None,
               area_score: float = 1.0,
               risk_modifier: float = 1.0) -> ScoutActionSpec:
    return ScoutActionSpec(
        name=name,
        description=description,
        unit_type=unit,
        waypoints=tuple(waypoints),
        dwell_at=dwell_at,
        dwell_seconds=float(dwell_seconds),
        retreat_to=retreat_to,
        retreat_when=retreat_when,
        timeout_sec=float(timeout_sec),
        expected_obs=expected_obs or {},
        area_score=float(area_score),
        risk_modifier=float(risk_modifier),
    )
