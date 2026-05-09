"""Runtime — ScoutActionInstance state machine.

A ScoutActionInstance is the live execution of a ScoutActionSpec for
one game-tick to one game-tick window. It owns:
  - the scout unit's tag
  - the grounded waypoint sequence (concrete (x, y) coordinates)
  - the state machine (DISPATCHING → WAYPOINT i → DWELLING → RETREATING → DONE)

Crucially the state machine is reset every tick by the optimizer:
the optimizer asks the instance "what command should we issue this
tick?" and the instance returns a ScoutCommand or None.

The class is small on purpose. The interesting behaviour is in the
optimizer (action selection) — runtime just executes the picked spec.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Tuple

from ..scout_plan import DONE, MissionOutcome, ScoutCommand
from .spec import (RETREAT_ARRIVED, RETREAT_ARRIVED_AND_DWELLED,
                    RETREAT_LOW_HP, RETREAT_NEVER, RETREAT_SAW_DANGER,
                    RETREAT_TOOK_DAMAGE, ScoutActionSpec)


# Distance at which a unit is "at" a waypoint
WAYPOINT_REACHED_DIST = 4.0

# Aggressive-unit type names for RETREAT_SAW_DANGER
DANGER_UNIT_NAMES = frozenset({
    "Zergling", "Baneling", "Roach", "Hydralisk",
    "Marine", "Marauder", "Hellion", "Reaper",
    "Zealot", "Stalker", "Adept",
})


@dataclass
class ScoutActionInstance:
    """One runtime execution of one ScoutActionSpec."""
    spec: ScoutActionSpec
    scout_tag: int
    waypoints_xy: Tuple[Tuple[float, float], ...]
    retreat_to_xy: Tuple[float, float]

    # State
    state: str = "WAYPOINT"          # WAYPOINT | DWELL | RETREAT | DONE
    waypoint_idx: int = 0
    triggered_at: float = 0.0
    dwell_started_at: Optional[float] = None
    completed_at: Optional[float] = None
    outcome: str = ""
    initial_hp: Optional[float] = None
    saw_danger: bool = False

    def step(self, bot, log) -> Optional[ScoutCommand]:
        """Advance one tick. Returns the move command to issue, or None
        if the mission is done / has nothing to issue."""
        now = float(bot.time)
        if self.state == "DONE":
            return None

        scout = self._find_scout(bot)
        if scout is None:
            self.state = "DONE"
            self.outcome = "killed"
            self.completed_at = now
            return None

        # Track HP for low_hp retreat clause
        try:
            hp = float(scout.health)
            hp_max = float(scout.health_max)
            if self.initial_hp is None and hp_max > 0:
                self.initial_hp = hp
        except Exception:
            hp, hp_max = 1.0, 1.0

        # Scan vision for danger if the spec asks for it
        if self.spec.retreat_when == RETREAT_SAW_DANGER:
            n_danger = 0
            try:
                for u in getattr(bot, "enemy_units", []) or []:
                    try:
                        if u.type_id.name in DANGER_UNIT_NAMES:
                            n_danger += 1
                    except AttributeError:
                        continue
            except Exception:
                n_danger = 0
            if n_danger >= 3:
                self.saw_danger = True

        # Hard timeout
        if now - self.triggered_at >= self.spec.timeout_sec:
            self.state = "DONE"
            self.outcome = "timeout"
            self.completed_at = now
            return None

        # Retreat triggers
        if self._should_retreat(hp, hp_max):
            self.state = "RETREAT"

        # State machine
        if self.state == "WAYPOINT":
            return self._step_waypoint(scout, now)
        if self.state == "DWELL":
            return self._step_dwell(scout, now)
        if self.state == "RETREAT":
            return self._step_retreat(scout, now)
        return None

    # ── State steps ──────────────────────────────────────────

    def _step_waypoint(self, scout, now: float) -> Optional[ScoutCommand]:
        if self.waypoint_idx >= len(self.waypoints_xy):
            # Out of waypoints — go to dwell or retreat
            if self.spec.dwell_at is not None and self.spec.dwell_seconds > 0:
                self.state = "DWELL"
                self.dwell_started_at = now
                return self._issue_move(scout, self._dwell_xy())
            self.state = "RETREAT"
            return self._issue_move(scout, self.retreat_to_xy)

        target = self.waypoints_xy[self.waypoint_idx]
        sx, sy = self._scout_xy(scout)
        d2 = (sx - target[0]) ** 2 + (sy - target[1]) ** 2
        if d2 < WAYPOINT_REACHED_DIST ** 2:
            self.waypoint_idx += 1
            # Recurse into next state
            return self._step_waypoint(scout, now)
        return self._issue_move(scout, target)

    def _step_dwell(self, scout, now: float) -> Optional[ScoutCommand]:
        elapsed = now - (self.dwell_started_at or now)
        if elapsed >= self.spec.dwell_seconds:
            self.state = "RETREAT"
            return self._issue_move(scout, self.retreat_to_xy)
        return self._issue_move(scout, self._dwell_xy())

    def _step_retreat(self, scout, now: float) -> Optional[ScoutCommand]:
        sx, sy = self._scout_xy(scout)
        d2 = (sx - self.retreat_to_xy[0]) ** 2 \
              + (sy - self.retreat_to_xy[1]) ** 2
        # Consider retreat complete when within 8 of home
        if d2 < 8.0 ** 2:
            self.state = "DONE"
            self.outcome = "scouted"
            self.completed_at = now
            return None
        return self._issue_move(scout, self.retreat_to_xy)

    # ── Helpers ──────────────────────────────────────────────

    def _should_retreat(self, hp: float, hp_max: float) -> bool:
        if self.state in ("RETREAT", "DONE"):
            return False
        clause = self.spec.retreat_when
        if clause == RETREAT_NEVER:
            return False
        if clause == RETREAT_LOW_HP:
            return hp_max > 0 and hp / hp_max < 0.5
        if clause == RETREAT_TOOK_DAMAGE:
            return self.initial_hp is not None and hp < self.initial_hp - 1.0
        if clause == RETREAT_SAW_DANGER:
            return self.saw_danger
        # RETREAT_ARRIVED / ARRIVED_AND_DWELLED — handled by waypoint
        # state-transition; not a continuous trigger
        return False

    def _issue_move(self, scout, target_xy: Tuple[float, float]) -> ScoutCommand:
        return ScoutCommand(unit_tag=int(scout.tag),
                             target_xy=target_xy,
                             description=f"{self.spec.name}:{self.state}")

    def _scout_xy(self, scout) -> Tuple[float, float]:
        try:
            return float(scout.position.x), float(scout.position.y)
        except Exception:
            return 0.0, 0.0

    def _dwell_xy(self) -> Tuple[float, float]:
        # The optimizer guarantees waypoints_xy is non-empty when
        # dwell_at is set; but defensively fall back to retreat_to.
        if self.waypoints_xy:
            return self.waypoints_xy[-1]
        return self.retreat_to_xy

    def _find_scout(self, bot):
        if self.scout_tag is None:
            return None
        for collection in (getattr(bot, "units", []),
                            getattr(bot, "workers", [])):
            for u in collection:
                if int(getattr(u, "tag", -1)) == self.scout_tag:
                    return u
        return None

    def make_outcome(self) -> Optional[MissionOutcome]:
        if self.state != "DONE":
            return None
        target = self.waypoints_xy[0] if self.waypoints_xy else None
        return MissionOutcome(
            mission_name=self.spec.name,
            triggered_at=float(self.triggered_at),
            completed_at=float(self.completed_at or 0.0),
            outcome=self.outcome,
            scout_unit_type=self.spec.unit_type,
            target_xy=target,
        )
