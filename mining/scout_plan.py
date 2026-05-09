"""ScoutPlan — Layer 1 of the adaptive-strategy stack.

Time/condition-triggered scout missions. Each mission:
  - has a trigger predicate that fires once per game
  - dispatches a scout unit (worker, reaper, medivac, ...)
  - runs a state machine (PENDING → ACTIVE → DONE)
  - emits an outcome (scouted / killed / timeout)

The intent is structural: the mission queue is the part that knows
"send an SCV at supply 14 toward the enemy main". The macro bot's
on_step calls plan.step(bot, observation_log), which returns a list
of (unit, target_pos) move commands for this tick — the macro bot
translates those into real `unit.move(target)` calls.

This separation lets us unit-test mission triggering / advancement /
completion without an SC2 instance.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, List, Optional, Tuple


# ── Mission state machine ────────────────────────────────────

PENDING = "pending"
ACTIVE = "active"
DONE = "done"


@dataclass
class ScoutCommand:
    """A move/return command for a specific unit, emitted this tick."""
    unit_tag: int
    target_xy: Tuple[float, float]
    description: str = ""


@dataclass
class MissionOutcome:
    """Recorded when a mission finishes — for telemetry + Layer 3."""
    mission_name: str
    triggered_at: float
    completed_at: float
    outcome: str        # "scouted" / "killed" / "timeout" / "no_scout"
    scout_unit_type: str = ""
    target_xy: Optional[Tuple[float, float]] = None


# ── Base mission class ───────────────────────────────────────

class ScoutMission:
    """Override these four methods for each concrete mission.

    The base class handles the PENDING→ACTIVE→DONE bookkeeping.
    """
    name: str = "base"
    timeout_sec: float = 90.0
    scout_unit_type: str = ""    # for telemetry only

    def __init__(self):
        self.state: str = PENDING
        self.triggered_at: Optional[float] = None
        self.completed_at: Optional[float] = None
        self.scout_tag: Optional[int] = None
        self.target_xy: Optional[Tuple[float, float]] = None
        self.outcome: str = ""

    # ── Override these ────────────────────────────────────

    def should_trigger(self, bot, log) -> bool:
        raise NotImplementedError

    def select_scout(self, bot) -> Optional[Any]:
        """Return a unit object to use as scout, or None if none available."""
        raise NotImplementedError

    def compute_target(self, bot, log) -> Optional[Tuple[float, float]]:
        raise NotImplementedError

    def check_completion(self, bot, log, scout) -> str:
        """Return outcome string ("scouted"/"killed"/"timeout") if done,
        empty string if mission still ongoing."""
        raise NotImplementedError

    # ── Driver — the base class glue ──────────────────────

    def step(self, bot, log) -> Optional[ScoutCommand]:
        """Advance the mission. Returns a ScoutCommand to issue this
        tick, or None if no command needed."""
        now = float(bot.time)

        if self.state == DONE:
            return None

        if self.state == PENDING:
            if not self.should_trigger(bot, log):
                return None
            scout = self.select_scout(bot)
            if scout is None:
                # Trigger fired but no scout available — give up rather
                # than block other missions
                self.state = DONE
                self.outcome = "no_scout"
                self.triggered_at = now
                self.completed_at = now
                return None
            target = self.compute_target(bot, log)
            if target is None:
                self.state = DONE
                self.outcome = "no_target"
                self.triggered_at = now
                self.completed_at = now
                return None
            self.state = ACTIVE
            self.triggered_at = now
            self.scout_tag = int(scout.tag)
            self.target_xy = target
            return ScoutCommand(unit_tag=self.scout_tag, target_xy=target,
                                description=f"{self.name}: dispatch")

        # ACTIVE
        scout = self._find_scout(bot)
        # If our scout died, the mission is over
        if scout is None:
            self.state = DONE
            self.outcome = "killed"
            self.completed_at = now
            return None

        # Hard timeout
        if now - (self.triggered_at or now) >= self.timeout_sec:
            self.state = DONE
            self.outcome = "timeout"
            self.completed_at = now
            return None

        # Custom completion check (e.g., reached target, low HP, ...)
        outcome = self.check_completion(bot, log, scout)
        if outcome:
            self.state = DONE
            self.outcome = outcome
            self.completed_at = now
            return None

        # Still ongoing — re-issue move target to keep scout pointed
        return ScoutCommand(unit_tag=self.scout_tag, target_xy=self.target_xy,
                            description=f"{self.name}: continue")

    def _find_scout(self, bot) -> Optional[Any]:
        if self.scout_tag is None:
            return None
        for collection in (getattr(bot, "units", []),
                            getattr(bot, "workers", [])):
            for u in collection:
                if int(getattr(u, "tag", -1)) == self.scout_tag:
                    return u
        return None

    def make_outcome(self) -> Optional[MissionOutcome]:
        if self.state != DONE:
            return None
        return MissionOutcome(
            mission_name=self.name,
            triggered_at=float(self.triggered_at or 0.0),
            completed_at=float(self.completed_at or 0.0),
            outcome=self.outcome,
            scout_unit_type=self.scout_unit_type,
            target_xy=self.target_xy,
        )


# ── Concrete missions ────────────────────────────────────────

class WorkerScoutMission(ScoutMission):
    """Send an SCV to the enemy main at supply N."""
    name = "worker_scout"
    timeout_sec = 120.0
    scout_unit_type = "SCV"

    def __init__(self, trigger_supply: int = 14, dist_threshold: float = 12.0):
        super().__init__()
        self.trigger_supply = trigger_supply
        self.dist_threshold = dist_threshold

    def should_trigger(self, bot, log) -> bool:
        return int(bot.supply_used) >= self.trigger_supply

    def select_scout(self, bot) -> Optional[Any]:
        workers = list(getattr(bot, "workers", []))
        if not workers:
            return None
        # Prefer an idle worker if any; otherwise the first worker
        for w in workers:
            if getattr(w, "is_idle", False):
                return w
        return workers[0]

    def compute_target(self, bot, log) -> Optional[Tuple[float, float]]:
        if log.enemy_main_pos is not None:
            return log.enemy_main_pos
        try:
            p = bot.enemy_start_locations[0]
            return (float(p.x), float(p.y))
        except Exception:
            return None

    def check_completion(self, bot, log, scout) -> str:
        # Scout is "done" when it gets close enough to the enemy main
        # AND we've seen at least one enemy structure (proves we
        # actually arrived rather than counted vision-wedge fluff).
        if self.target_xy is None:
            return ""
        try:
            sx, sy = float(scout.position.x), float(scout.position.y)
        except Exception:
            return ""
        tx, ty = self.target_xy
        d2 = (sx - tx) ** 2 + (sy - ty) ** 2
        if d2 < self.dist_threshold ** 2 and len(log.structures) > 0:
            return "scouted"
        return ""


class ReaperPokeMission(ScoutMission):
    """Use the first reaper to harass and observe the enemy main."""
    name = "reaper_poke"
    timeout_sec = 60.0
    scout_unit_type = "Reaper"

    def __init__(self, hp_retreat_frac: float = 0.5):
        super().__init__()
        self.hp_retreat_frac = hp_retreat_frac

    def should_trigger(self, bot, log) -> bool:
        # Trigger as soon as we have a reaper
        try:
            from sc2.ids.unit_typeid import UnitTypeId
            return bot.units(UnitTypeId.REAPER).amount > 0
        except Exception:
            # In test mode no UnitTypeId — fall back to a duck-typed flag
            return getattr(bot, "_test_have_reaper", False)

    def select_scout(self, bot) -> Optional[Any]:
        try:
            from sc2.ids.unit_typeid import UnitTypeId
            reapers = bot.units(UnitTypeId.REAPER)
            if reapers.amount > 0:
                return reapers.first
            return None
        except Exception:
            return getattr(bot, "_test_reaper_unit", None)

    def compute_target(self, bot, log) -> Optional[Tuple[float, float]]:
        if log.enemy_main_pos is not None:
            return log.enemy_main_pos
        return None

    def check_completion(self, bot, log, scout) -> str:
        # Retreat / done when low HP
        try:
            hp = float(scout.health)
            hp_max = float(scout.health_max)
            if hp_max > 0 and hp / hp_max < self.hp_retreat_frac:
                return "retreated_low_hp"
        except Exception:
            pass
        # Considered scouted once we've observed enemy structures
        if log.n_production_seen() >= 1:
            return "scouted"
        return ""


# ── Plan: the queue ──────────────────────────────────────────

@dataclass
class ScoutPlan:
    missions: List[ScoutMission] = field(default_factory=list)
    completed: List[MissionOutcome] = field(default_factory=list)

    @classmethod
    def default_terran(cls) -> "ScoutPlan":
        """A reasonable default opening scout plan for Terran."""
        return cls(missions=[
            WorkerScoutMission(trigger_supply=14),
            ReaperPokeMission(),
        ])

    def step(self, bot, log) -> List[ScoutCommand]:
        """Advance every mission. Returns a list of commands to issue
        this tick. Missions that finish are popped into self.completed."""
        commands: List[ScoutCommand] = []
        still_pending: List[ScoutMission] = []
        for m in self.missions:
            cmd = m.step(bot, log)
            if cmd is not None:
                commands.append(cmd)
            if m.state == DONE:
                outcome = m.make_outcome()
                if outcome is not None:
                    self.completed.append(outcome)
            else:
                still_pending.append(m)
        self.missions = still_pending
        return commands

    def summary(self) -> str:
        active = sum(1 for m in self.missions if m.state == ACTIVE)
        pending = sum(1 for m in self.missions if m.state == PENDING)
        done = len(self.completed)
        outcomes = ",".join(f"{o.mission_name}:{o.outcome}"
                             for o in self.completed)
        return (f"scout: pending={pending} active={active} done={done} "
                f"[{outcomes}]")
