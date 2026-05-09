"""Unit tests for the scout-action optimizer + library + symbol grounding.

Run: PYTHONPATH=. python -m mining.scout_actions.test_scout_optimizer

Uses test doubles for the python-sc2 bot. We test pure decision logic:
symbol grounding, spec validation, library filtering, J/cost arithmetic,
ΔH computation, slot management. Real SC2 dispatch is verified separately
by the integration smoke test.
"""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass, field
from typing import List, Optional

from ..observation_log import ObservationLog
from ..opponent_classifier import OpponentClassifier
from .library import (LibraryEntry, ScoutActionLibrary, T_OPENING, T_EARLY,
                       T_MID, default_terran_seed_library, t_bin_for)
from .optimizer import ScoutOptimizer, W_OPT_THRESHOLD
from .runtime import ScoutActionInstance
from .spec import (RETREAT_LOW_HP, ScoutActionSpec, UNIT_SCV, make_spec)
from .symbols import Symbol, ground_symbol


# ── Test doubles ────────────────────────────────────────────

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
class FakeRace:
    name: str = "Terran"


@dataclass
class FakeWorkersCollection:
    units: List[FakeUnit]

    @property
    def amount(self):
        return len(self.units)

    def __iter__(self):
        return iter(self.units)


@dataclass
class FakeMineralField:
    px: float
    py: float
    @property
    def position(self):
        return FakePoint2(self.px, self.py)


@dataclass
class FakeBot:
    time: float = 0.0
    supply_used: int = 12
    workers_list: List[FakeUnit] = field(default_factory=list)
    enemy_units: List[FakeUnit] = field(default_factory=list)
    enemy_structures: List[FakeUnit] = field(default_factory=list)
    enemy_start_locations: List[FakePoint2] = field(default_factory=lambda:
        [FakePoint2(150.0, 25.0)])
    expansion_locations_list: List[FakePoint2] = field(default_factory=lambda:
        [FakePoint2(150.0, 25.0), FakePoint2(135.0, 35.0),
         FakePoint2(120.0, 45.0),
         FakePoint2(25.0, 150.0), FakePoint2(40.0, 135.0)])
    units: List[FakeUnit] = field(default_factory=list)
    mineral_field: List[FakeMineralField] = field(default_factory=lambda:
        [FakeMineralField(148.0, 22.0), FakeMineralField(152.0, 22.0),
         FakeMineralField(150.0, 28.0)])
    start_location: FakePoint2 = field(
        default_factory=lambda: FakePoint2(25.0, 150.0))
    race: FakeRace = field(default_factory=FakeRace)
    watchtowers: List = field(default_factory=list)

    @property
    def workers(self):
        return FakeWorkersCollection(self.workers_list)


# ── Test harness (minimal) ──────────────────────────────────

_FAILED = []


def assert_eq(actual, expected, msg=""):
    if actual != expected:
        _FAILED.append(f"  expected {expected!r}, got {actual!r}  ({msg})")


def assert_true(cond, msg=""):
    if not cond:
        _FAILED.append(f"  expected True  ({msg})")


def assert_close(actual, expected, tol=1e-3, msg=""):
    if actual is None:
        _FAILED.append(f"  expected ~{expected}, got None  ({msg})")
        return
    if abs(actual - expected) > tol:
        _FAILED.append(f"  expected ~{expected}, got {actual}  ({msg})")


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


# ── Tests: symbols.py ───────────────────────────────────────

def test_ground_enemy_main_from_bot():
    """If log doesn't yet have enemy_main_pos, fall back to bot.enemy_start_locations[0]."""
    log = ObservationLog()
    bot = FakeBot()
    xy = ground_symbol(Symbol.ENEMY_MAIN, bot, log)
    assert_eq(xy, (150.0, 25.0))


def test_ground_enemy_main_from_log():
    log = ObservationLog()
    log.enemy_main_pos = (123.4, 56.7)
    bot = FakeBot()
    xy = ground_symbol(Symbol.ENEMY_MAIN, bot, log)
    assert_eq(xy, (123.4, 56.7))


def test_ground_home_main():
    log = ObservationLog()
    bot = FakeBot()
    xy = ground_symbol(Symbol.HOME_MAIN, bot, log)
    assert_eq(xy, (25.0, 150.0))


def test_ground_corner_offset():
    log = ObservationLog()
    bot = FakeBot()
    ne = ground_symbol(Symbol.ENEMY_MAIN_CORNER_NE, bot, log)
    nw = ground_symbol(Symbol.ENEMY_MAIN_CORNER_NW, bot, log)
    # ENEMY_MAIN is (150, 25); NE = (+6, +6) = (156, 31)
    assert_close(ne[0], 156.0)
    assert_close(ne[1], 31.0)
    assert_close(nw[0], 144.0)
    assert_close(nw[1], 31.0)


def test_ground_enemy_natural_returns_none_when_unknown():
    log = ObservationLog()
    bot = FakeBot()
    # log.enemy_natural_pos is None until ObservationLog._infer_natural sets it
    xy = ground_symbol(Symbol.ENEMY_NATURAL, bot, log)
    assert_eq(xy, None)


def test_ground_unknown_symbol_raises():
    log = ObservationLog()
    bot = FakeBot()
    try:
        ground_symbol("not_a_real_symbol", bot, log)
    except KeyError:
        return
    _FAILED.append("expected KeyError for typo'd symbol")


def test_ground_mineral_line_centroid():
    log = ObservationLog()
    bot = FakeBot()
    xy = ground_symbol(Symbol.ENEMY_MINERAL_LINE, bot, log)
    # mineral_field has 3 fields near (150, 25); centroid roughly (150, 24)
    assert_close(xy[0], 150.0, tol=1.0)
    assert_close(xy[1], 24.0, tol=2.0)


# ── Tests: spec.py ──────────────────────────────────────────

def test_spec_validates_unit_type():
    try:
        make_spec(name="bad", description="", unit="NotAUnit",
                   waypoints=[], retreat_to=Symbol.HOME_MAIN)
    except ValueError:
        return
    _FAILED.append("expected ValueError for bad unit type")


def test_spec_validates_retreat_when():
    try:
        make_spec(name="bad", description="", unit=UNIT_SCV,
                   waypoints=[Symbol.ENEMY_MAIN], retreat_when="just_yolo",
                   retreat_to=Symbol.HOME_MAIN)
    except ValueError:
        return
    _FAILED.append("expected ValueError for bad retreat_when")


def test_spec_validates_expected_obs_class():
    try:
        make_spec(name="bad", description="", unit=UNIT_SCV,
                   waypoints=[Symbol.ENEMY_MAIN],
                   retreat_to=Symbol.HOME_MAIN,
                   expected_obs={"made_up_class": {"Marine": 1}})
    except ValueError:
        return
    _FAILED.append("expected ValueError for bad opp class in expected_obs")


# ── Tests: library.py ───────────────────────────────────────

def test_default_library_loads():
    lib = default_terran_seed_library()
    assert_true(len(lib) >= 6, "default library has ≥ 6 entries")
    # All entries are ScoutActionSpec-shaped
    for entry in lib.entries:
        assert_true(isinstance(entry, LibraryEntry))
        assert_true(entry.spec.name != "")


def test_t_bin_buckets():
    assert_eq(t_bin_for(0), T_OPENING)
    assert_eq(t_bin_for(60), T_OPENING)
    assert_eq(t_bin_for(120), T_EARLY)
    assert_eq(t_bin_for(300), T_MID)
    assert_eq(t_bin_for(600), "late")


# ── Tests: optimizer scoring ────────────────────────────────

def test_entropy_uniform_is_max():
    h_uniform = ScoutOptimizer._entropy({"a": 0.5, "b": 0.5})
    h_certain = ScoutOptimizer._entropy({"a": 1.0, "b": 0.0})
    assert_true(h_uniform > h_certain)
    assert_close(h_certain, 0.0)
    assert_close(h_uniform, math.log(2))


def test_optimizer_picks_no_action_when_no_workers():
    """No SCV / Reaper / Medivac available → optimizer picks no real
    action (idle is the argmax)."""
    classifier = OpponentClassifier()
    lib = default_terran_seed_library()
    opt = ScoutOptimizer(library=lib, classifier=classifier)
    log = ObservationLog()
    bot = FakeBot(time=60.0, workers_list=[], units=[])
    cmds = opt.step(bot, log)
    # No commands because idle is the only available action and it's a no-op
    assert_eq(len(cmds), 0, "no commands when no scouts available")
    assert_eq(len(opt.active), 0)


def test_optimizer_dispatches_worker_when_available():
    """With idle SCVs and diffuse belief, optimizer should activate a
    worker scout to gain information. Use 14 SCVs (typical scout-dispatch
    supply) so the scarcity factor doesn't overprice the action."""
    classifier = OpponentClassifier()
    lib = default_terran_seed_library()
    opt = ScoutOptimizer(library=lib, classifier=classifier)
    log = ObservationLog()
    scvs = [FakeUnit(tag=i, type_name="SCV") for i in range(40, 54)]
    bot = FakeBot(time=60.0, workers_list=scvs, units=list(scvs))
    log.update(bot)
    cmds = opt.step(bot, log)
    assert_true(len(cmds) >= 1, f"expected dispatch command, got {cmds}")
    assert_true(UNIT_SCV in opt.active,
                 f"SCV slot should be active, got {list(opt.active.keys())}")


def test_optimizer_does_not_double_dispatch_same_slot():
    """If SCV slot is active, optimizer doesn't pick another SCV action."""
    classifier = OpponentClassifier()
    lib = default_terran_seed_library()
    opt = ScoutOptimizer(library=lib, classifier=classifier)
    log = ObservationLog()
    scvs = [FakeUnit(tag=i) for i in range(40, 54)]
    bot = FakeBot(time=60.0, workers_list=scvs, units=list(scvs))
    log.update(bot)
    opt.step(bot, log)             # dispatches an SCV scout
    n_active_after_first = len(opt.active)
    bot.time = 65.0
    bot.workers_list.append(FakeUnit(tag=99))
    opt.step(bot, log)
    assert_eq(len(opt.active), n_active_after_first,
               "no second SCV slot allocated")


def test_delta_h_zero_when_belief_certain():
    """When belief is fully concentrated, no observation can reduce
    entropy further — ΔH should be 0."""
    classifier = OpponentClassifier()
    opt = ScoutOptimizer(library=default_terran_seed_library(),
                          classifier=classifier)
    spec = make_spec(
        name="probe", description="x", unit=UNIT_SCV,
        waypoints=[Symbol.ENEMY_MAIN], retreat_to=Symbol.HOME_MAIN,
        expected_obs={"early_rush": {"Zergling": 6}},
    )
    belief = {"early_rush": 1.0, "tech_rush": 0.0,
              "economic_greedy": 0.0, "harass": 0.0,
              "standard_macro": 0.0, "unknown": 0.0}
    delta = opt._delta_h(spec, ObservationLog(), belief, t=60.0)
    assert_close(delta, 0.0, tol=1e-3)


def test_delta_h_positive_when_belief_diffuse():
    """With diffuse belief and a class-conditional predictor, ΔH should
    be > 0 because the observation discriminates between classes."""
    classifier = OpponentClassifier()
    opt = ScoutOptimizer(library=default_terran_seed_library(),
                          classifier=classifier)
    # Spec predicts a strong tech_rush signal (Lair) only under tech_rush
    spec = make_spec(
        name="probe", description="x", unit=UNIT_SCV,
        waypoints=[Symbol.ENEMY_MAIN], retreat_to=Symbol.HOME_MAIN,
        expected_obs={
            "tech_rush": {"Lair": 1, "Spire": 1},
            "early_rush": {"Zergling": 8, "SpawningPool": 1},
            "economic_greedy": {"Hatchery": 2, "Drone": 12},
            "harass": {"Spire": 1, "Mutalisk": 2},
            "standard_macro": {"RoachWarren": 1, "Refinery": 1},
            "unknown": {},
        },
    )
    # Uniform belief
    belief = {"early_rush": 1/6, "tech_rush": 1/6,
              "economic_greedy": 1/6, "harass": 1/6,
              "standard_macro": 1/6, "unknown": 1/6}
    delta = opt._delta_h(spec, ObservationLog(), belief, t=120.0)
    assert_true(delta > 0.0,
                 f"ΔH should be positive for discriminating obs, got {delta}")


def test_cost_increases_with_risk_modifier():
    """Two specs identical except for risk_modifier — higher risk_modifier
    should cost more. Verifies the explicit-field replaces the previous
    name-substring sniffing."""
    classifier = OpponentClassifier()
    opt = ScoutOptimizer(library=default_terran_seed_library(),
                          classifier=classifier)
    log = ObservationLog()
    scvs = [FakeUnit(tag=i) for i in range(40, 54)]
    bot = FakeBot(time=60.0, workers_list=scvs, units=list(scvs))
    log.update(bot)
    safe_spec = make_spec(
        name="safe", description="x", unit=UNIT_SCV,
        waypoints=[Symbol.ENEMY_NATURAL] if log.enemy_natural_pos
                   else [Symbol.ENEMY_MAIN],
        retreat_to=Symbol.HOME_MAIN, risk_modifier=0.5)
    risky_spec = make_spec(
        name="risky", description="x", unit=UNIT_SCV,
        waypoints=safe_spec.waypoints,
        retreat_to=Symbol.HOME_MAIN, risk_modifier=3.0)
    safe_cost = opt._cost(safe_spec, bot, log, now=60.0)
    risky_cost = opt._cost(risky_spec, bot, log, now=60.0)
    assert_true(risky_cost > safe_cost,
                 f"risky cost {risky_cost} should exceed safe {safe_cost}")


def test_cost_increases_with_waypoint_count():
    """More waypoints → longer duration → higher cost."""
    classifier = OpponentClassifier()
    opt = ScoutOptimizer(library=default_terran_seed_library(),
                          classifier=classifier)
    log = ObservationLog()
    scvs = [FakeUnit(tag=i) for i in range(40, 54)]
    bot = FakeBot(time=60.0, workers_list=scvs, units=list(scvs))
    short_spec = make_spec(
        name="short", description="x", unit=UNIT_SCV,
        waypoints=[Symbol.ENEMY_MAIN],
        retreat_to=Symbol.HOME_MAIN, risk_modifier=1.0)
    long_spec = make_spec(
        name="long", description="x", unit=UNIT_SCV,
        waypoints=[Symbol.ENEMY_MAIN_CORNER_NE,
                    Symbol.ENEMY_MAIN_CORNER_NW,
                    Symbol.ENEMY_MAIN_CORNER_SW],
        retreat_to=Symbol.HOME_MAIN, risk_modifier=1.0)
    short_cost = opt._cost(short_spec, bot, log, now=60.0)
    long_cost = opt._cost(long_spec, bot, log, now=60.0)
    assert_true(long_cost > short_cost,
                 f"long cost {long_cost} should exceed short {short_cost}")


def test_observed_kill_feedback_raises_future_cost():
    """After a mission with outcome='killed', the same spec's future
    cost should grow."""
    classifier = OpponentClassifier()
    opt = ScoutOptimizer(library=default_terran_seed_library(),
                          classifier=classifier)
    log = ObservationLog()
    scvs = [FakeUnit(tag=i) for i in range(40, 54)]
    bot = FakeBot(time=60.0, workers_list=scvs, units=list(scvs))
    spec = make_spec(
        name="probe", description="x", unit=UNIT_SCV,
        waypoints=[Symbol.ENEMY_MAIN],
        retreat_to=Symbol.HOME_MAIN, risk_modifier=1.0)
    cost_zero_kills = opt._cost(spec, bot, log, now=60.0)
    opt.recent_kills["probe"] = 1
    cost_one_kill = opt._cost(spec, bot, log, now=60.0)
    opt.recent_kills["probe"] = 3
    cost_three_kills = opt._cost(spec, bot, log, now=60.0)
    assert_true(cost_one_kill > cost_zero_kills,
                 f"1 kill should raise cost: {cost_zero_kills} → {cost_one_kill}")
    assert_true(cost_three_kills > cost_one_kill,
                 f"more kills should raise cost: {cost_one_kill} → {cost_three_kills}")


def test_kill_outcome_increments_recent_kills():
    """When a mission completes with outcome='killed', the optimizer
    bumps recent_kills[spec_name]."""
    classifier = OpponentClassifier()
    lib = default_terran_seed_library()
    opt = ScoutOptimizer(library=lib, classifier=classifier)
    log = ObservationLog()
    scvs = [FakeUnit(tag=i) for i in range(40, 54)]
    bot = FakeBot(time=60.0, workers_list=scvs, units=list(scvs))
    log.update(bot)
    opt.step(bot, log)        # dispatch some SCV scout
    inst = opt.active.get(UNIT_SCV)
    assert_true(inst is not None, "expected an SCV scout to be active")
    spec_name = inst.spec.name
    # Force a killed outcome
    inst.state = "DONE"
    inst.completed_at = bot.time
    inst.outcome = "killed"
    opt.step(bot, log)        # reap
    assert_eq(opt.recent_kills.get(spec_name, 0), 1,
               f"recent_kills[{spec_name!r}] should be 1")


def test_optimizer_cooldown_prevents_immediate_redispatch():
    """When a mission completes, the slot enters a cooldown period."""
    classifier = OpponentClassifier()
    lib = default_terran_seed_library()
    opt = ScoutOptimizer(library=lib, classifier=classifier)
    log = ObservationLog()
    scvs = [FakeUnit(tag=i) for i in range(40, 54)]
    bot = FakeBot(time=60.0, workers_list=scvs, units=list(scvs))
    log.update(bot)
    opt.step(bot, log)
    # Force completion
    inst = opt.active.get(UNIT_SCV)
    if inst is not None:
        inst.state = "DONE"
        inst.completed_at = bot.time
        inst.outcome = "scouted"
    # Tick again to reap finished mission
    opt.step(bot, log)
    assert_eq(len(opt.active), 0, "active cleared after completion")
    assert_eq(len(opt.completed), 1, "completion recorded")
    # Cooldown should be set; immediate next step should not reactivate
    bot.time = 65.0
    opt.step(bot, log)
    assert_eq(len(opt.active), 0,
               "no immediate reactivation during cooldown")


# ── Runner ──────────────────────────────────────────────────

TESTS = [
    ("ground_enemy_main_from_bot", test_ground_enemy_main_from_bot),
    ("ground_enemy_main_from_log", test_ground_enemy_main_from_log),
    ("ground_home_main", test_ground_home_main),
    ("ground_corner_offset", test_ground_corner_offset),
    ("ground_enemy_natural_unknown", test_ground_enemy_natural_returns_none_when_unknown),
    ("ground_unknown_raises", test_ground_unknown_symbol_raises),
    ("ground_mineral_line", test_ground_mineral_line_centroid),
    ("spec_validates_unit_type", test_spec_validates_unit_type),
    ("spec_validates_retreat_when", test_spec_validates_retreat_when),
    ("spec_validates_expected_obs_class", test_spec_validates_expected_obs_class),
    ("default_library_loads", test_default_library_loads),
    ("t_bin_buckets", test_t_bin_buckets),
    ("entropy_uniform_is_max", test_entropy_uniform_is_max),
    ("no_action_no_workers", test_optimizer_picks_no_action_when_no_workers),
    ("dispatch_worker_when_available",
     test_optimizer_dispatches_worker_when_available),
    ("no_double_dispatch", test_optimizer_does_not_double_dispatch_same_slot),
    ("delta_h_zero_when_certain", test_delta_h_zero_when_belief_certain),
    ("delta_h_positive_when_diffuse",
     test_delta_h_positive_when_belief_diffuse),
    ("cost_with_risk_modifier", test_cost_increases_with_risk_modifier),
    ("cost_with_waypoint_count", test_cost_increases_with_waypoint_count),
    ("kill_feedback_raises_cost",
     test_observed_kill_feedback_raises_future_cost),
    ("killed_outcome_increments_kills",
     test_kill_outcome_increments_recent_kills),
    ("cooldown_prevents_redispatch",
     test_optimizer_cooldown_prevents_immediate_redispatch),
]


def main():
    print("ScoutOptimizer tests:")
    n_ok = sum(1 for name, fn in TESTS if run(name, fn))
    print(f"\n{n_ok}/{len(TESTS)} passed")
    return 0 if n_ok == len(TESTS) else 1


if __name__ == "__main__":
    sys.exit(main())
