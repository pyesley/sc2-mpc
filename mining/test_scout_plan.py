"""Unit tests for ScoutPlan.

Run: PYTHONPATH=. python -m mining.test_scout_plan

Uses FakeBot / FakeUnit stand-ins. We test the *pure mission logic*:
trigger conditions, scout selection, target computation, completion
detection, and the ScoutPlan queue rotation. Issuing real SC2 commands
is the macro_bot's job and is verified separately by the integration
smoke test.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, field
from typing import List, Optional

from .observation_log import ObservationLog
from .scout_plan import (
    ACTIVE, DONE, PENDING, MissionOutcome, ScoutCommand, ScoutMission,
    ScoutPlan, WorkerScoutMission)


# ── Test doubles ─────────────────────────────────────────────

@dataclass
class FakeTypeId:
    name: str = "SCV"


@dataclass
class FakePoint2:
    x: float
    y: float


@dataclass
class FakeUnit:
    tag: int
    type_name: str = "SCV"
    px: float = 25.0
    py: float = 150.0
    health: float = 45.0
    health_max: float = 45.0
    is_idle: bool = True

    @property
    def type_id(self) -> FakeTypeId:
        return FakeTypeId(self.type_name)

    @property
    def position(self) -> FakePoint2:
        return FakePoint2(self.px, self.py)


@dataclass
class FakeBot:
    time: float = 0.0
    supply_used: int = 12
    workers: List[FakeUnit] = field(default_factory=list)
    enemy_units: List[FakeUnit] = field(default_factory=list)
    enemy_structures: List[FakeUnit] = field(default_factory=list)
    enemy_start_locations: List[FakePoint2] = field(default_factory=lambda:
        [FakePoint2(150.0, 25.0)])
    expansion_locations_list: List[FakePoint2] = field(default_factory=lambda:
        [FakePoint2(150.0, 25.0), FakePoint2(135.0, 35.0),
         FakePoint2(25.0, 150.0), FakePoint2(40.0, 135.0)])
    units: List[FakeUnit] = field(default_factory=list)


# ── Test harness ─────────────────────────────────────────────

_FAILED = []


def assert_eq(actual, expected, msg=""):
    if actual != expected:
        _FAILED.append(f"  expected {expected!r}, got {actual!r}  ({msg})")


def assert_close(actual, expected, tol=1e-6, msg=""):
    if actual is None:
        _FAILED.append(f"  expected ≈{expected}, got None  ({msg})")
        return
    if abs(actual - expected) > tol:
        _FAILED.append(f"  expected ≈{expected}, got {actual}  ({msg})")


def assert_is_none(actual, msg=""):
    if actual is not None:
        _FAILED.append(f"  expected None, got {actual!r}  ({msg})")


def assert_not_none(actual, msg=""):
    if actual is None:
        _FAILED.append(f"  expected non-None  ({msg})")


def run(name, fn):
    print(f"  test: {name}", end=" ")
    _FAILED.clear()
    try:
        fn()
    except Exception as e:
        import traceback
        _FAILED.append(f"  EXCEPTION: {type(e).__name__}: {e}")
        _FAILED.append(traceback.format_exc())
    if _FAILED:
        print("FAIL")
        for line in _FAILED:
            print(line)
        return False
    print("ok")
    return True


# ── Tests ────────────────────────────────────────────────────

def test_pending_mission_does_not_fire_below_supply():
    m = WorkerScoutMission(trigger_supply=14)
    log = ObservationLog()
    bot = FakeBot(time=10.0, supply_used=12,
                   workers=[FakeUnit(tag=1)])
    cmd = m.step(bot, log)
    assert_eq(cmd, None, "below trigger supply")
    assert_eq(m.state, PENDING)


def test_trigger_at_supply_dispatches_scv():
    """At supply 14, mission should fire and emit a move command."""
    m = WorkerScoutMission(trigger_supply=14)
    log = ObservationLog()
    bot = FakeBot(time=20.0, supply_used=14,
                   workers=[FakeUnit(tag=42)])
    log.update(bot)        # populates enemy_main_pos
    cmd = m.step(bot, log)
    assert_not_none(cmd, "should emit move command")
    assert_eq(m.state, ACTIVE)
    assert_eq(cmd.unit_tag, 42)
    assert_close(cmd.target_xy[0], 150.0)
    assert_close(cmd.target_xy[1], 25.0)
    assert_close(m.triggered_at, 20.0)


def test_trigger_with_no_workers_is_safe():
    """If no scout is available, the mission self-completes as no_scout."""
    m = WorkerScoutMission(trigger_supply=14)
    log = ObservationLog()
    bot = FakeBot(time=20.0, supply_used=14, workers=[])
    cmd = m.step(bot, log)
    assert_eq(cmd, None)
    assert_eq(m.state, DONE)
    assert_eq(m.outcome, "no_scout")


def test_does_not_re_trigger():
    """Once dispatched, the mission tracks the same scout."""
    m = WorkerScoutMission(trigger_supply=14)
    log = ObservationLog()
    scv = FakeUnit(tag=42, px=25.0, py=150.0)
    bot = FakeBot(time=20.0, supply_used=14, workers=[scv], units=[scv])
    log.update(bot)
    m.step(bot, log)        # ACTIVE now
    assert_eq(m.state, ACTIVE)
    bot.time = 25.0
    bot.workers.append(FakeUnit(tag=99))    # new SCV becomes available
    cmd = m.step(bot, log)
    # Mission should still be tracking tag=42, not switching to 99
    assert_eq(cmd.unit_tag, 42, "still tracking original scout")


def test_complete_when_scout_arrives_and_sees_structure():
    """When the scout is near the target AND an enemy structure has
    been observed, mission completes as 'scouted'."""
    m = WorkerScoutMission(trigger_supply=14, dist_threshold=10.0)
    log = ObservationLog()
    scv = FakeUnit(tag=42, px=25.0, py=150.0)
    bot = FakeBot(time=20.0, supply_used=14, workers=[scv], units=[scv])
    log.update(bot)
    m.step(bot, log)
    # Move scout next to the enemy main and add a structure observation
    scv.px, scv.py = 148.0, 27.0
    bot.time = 80.0
    bot.enemy_structures = [FakeUnit(tag=1, type_name="COMMANDCENTER",
                                       px=150.0, py=25.0)]
    log.update(bot)
    cmd = m.step(bot, log)
    assert_eq(m.state, DONE)
    assert_eq(m.outcome, "scouted")
    assert_eq(cmd, None)


def test_complete_when_scout_dies():
    m = WorkerScoutMission(trigger_supply=14)
    log = ObservationLog()
    scv = FakeUnit(tag=42)
    bot = FakeBot(time=20.0, supply_used=14, workers=[scv], units=[scv])
    log.update(bot)
    m.step(bot, log)
    # Scout dies — remove from bot's units/workers
    bot.workers = []
    bot.units = []
    bot.time = 50.0
    cmd = m.step(bot, log)
    assert_eq(m.state, DONE)
    assert_eq(m.outcome, "killed")


def test_complete_on_timeout():
    m = WorkerScoutMission(trigger_supply=14)
    m.timeout_sec = 30.0
    log = ObservationLog()
    scv = FakeUnit(tag=42, px=25.0, py=150.0)
    bot = FakeBot(time=20.0, supply_used=14, workers=[scv], units=[scv])
    log.update(bot)
    m.step(bot, log)
    bot.time = 80.0    # 60s after trigger > 30s timeout
    m.step(bot, log)
    assert_eq(m.state, DONE)
    assert_eq(m.outcome, "timeout")


def test_outcome_recorded_for_completed():
    m = WorkerScoutMission(trigger_supply=14)
    log = ObservationLog()
    bot = FakeBot(time=20.0, supply_used=14, workers=[])
    m.step(bot, log)
    out = m.make_outcome()
    assert_not_none(out)
    assert_eq(out.outcome, "no_scout")
    assert_eq(out.mission_name, "worker_scout")


def test_scoutplan_step_collects_commands():
    """ScoutPlan.step returns one command per active mission."""
    plan = ScoutPlan(missions=[WorkerScoutMission(trigger_supply=14)])
    log = ObservationLog()
    scv = FakeUnit(tag=42)
    bot = FakeBot(time=20.0, supply_used=14, workers=[scv], units=[scv])
    log.update(bot)
    cmds = plan.step(bot, log)
    assert_eq(len(cmds), 1)
    assert_eq(cmds[0].unit_tag, 42)


def test_scoutplan_pops_completed_to_completed_list():
    """A completed mission moves out of plan.missions into plan.completed."""
    plan = ScoutPlan(missions=[WorkerScoutMission(trigger_supply=14)])
    log = ObservationLog()
    bot = FakeBot(time=20.0, supply_used=14, workers=[])  # no scv → no_scout
    plan.step(bot, log)
    assert_eq(len(plan.missions), 0, "no longer pending")
    assert_eq(len(plan.completed), 1, "completed recorded")
    assert_eq(plan.completed[0].outcome, "no_scout")


def test_scoutplan_summary_runs():
    plan = ScoutPlan.default_terran()
    log = ObservationLog()
    bot = FakeBot(time=0.0, supply_used=12)
    plan.step(bot, log)
    s = plan.summary()
    assert_eq("pending" in s, True, f"{s!r}")


# ── Runner ───────────────────────────────────────────────────

TESTS = [
    ("pending_below_supply", test_pending_mission_does_not_fire_below_supply),
    ("trigger_dispatches_scv", test_trigger_at_supply_dispatches_scv),
    ("no_workers_is_safe", test_trigger_with_no_workers_is_safe),
    ("does_not_re_trigger", test_does_not_re_trigger),
    ("complete_on_arrival", test_complete_when_scout_arrives_and_sees_structure),
    ("complete_on_death", test_complete_when_scout_dies),
    ("complete_on_timeout", test_complete_on_timeout),
    ("outcome_recorded", test_outcome_recorded_for_completed),
    ("plan_collects_commands", test_scoutplan_step_collects_commands),
    ("plan_pops_completed", test_scoutplan_pops_completed_to_completed_list),
    ("plan_summary_runs", test_scoutplan_summary_runs),
]


def main():
    print("ScoutPlan tests:")
    n_ok = sum(1 for name, fn in TESTS if run(name, fn))
    print(f"\n{n_ok}/{len(TESTS)} passed")
    return 0 if n_ok == len(TESTS) else 1


if __name__ == "__main__":
    sys.exit(main())
