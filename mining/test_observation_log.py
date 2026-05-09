"""Unit tests for ObservationLog.

Run: PYTHONPATH=. python -m mining.test_observation_log

No SC2 dependency: uses FakeBot / FakeUnit stand-ins. Each test asserts
the public ObservationLog API behaves correctly under a controlled
input sequence.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, field
from typing import List

from .observation_log import ObservationLog, _normalize_type_name


# ── Test doubles ─────────────────────────────────────────────

@dataclass
class FakeTypeId:
    name: str


@dataclass
class FakePoint2:
    x: float
    y: float


@dataclass
class FakeUnit:
    type_name: str
    px: float = 0.0
    py: float = 0.0

    @property
    def type_id(self) -> FakeTypeId:
        return FakeTypeId(self.type_name)

    @property
    def position(self) -> FakePoint2:
        return FakePoint2(self.px, self.py)


@dataclass
class FakeBot:
    time: float = 0.0
    enemy_units: List[FakeUnit] = field(default_factory=list)
    enemy_structures: List[FakeUnit] = field(default_factory=list)
    # Enemy main at (150, 25). Enemy natural at (135, 35). Enemy
    # third at (115, 50). The other two entries are OUR side of the
    # map (so the natural-inference can't accidentally pick them).
    enemy_start_locations: List[FakePoint2] = field(default_factory=lambda:
        [FakePoint2(150.0, 25.0)])
    expansion_locations_list: List[FakePoint2] = field(default_factory=lambda:
        [FakePoint2(150.0, 25.0),    # enemy main
         FakePoint2(135.0, 35.0),    # enemy natural
         FakePoint2(115.0, 50.0),    # enemy third
         FakePoint2(25.0, 150.0),    # our main
         FakePoint2(40.0, 135.0)])   # our natural


# ── Helpers ──────────────────────────────────────────────────

_FAILED = []


def assert_eq(actual, expected, msg=""):
    if actual != expected:
        _FAILED.append(f"  expected {expected!r}, got {actual!r}  ({msg})")


def assert_close(actual, expected, tol=1e-6, msg=""):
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
        _FAILED.append(f"  EXCEPTION: {type(e).__name__}: {e}")
    if _FAILED:
        print("FAIL")
        for line in _FAILED:
            print(line)
        return False
    print("ok")
    return True


# ── Tests ────────────────────────────────────────────────────

def test_normalize_aliases():
    """The schema-bridge normalizer maps SC2 enum names to Title-case."""
    assert_eq(_normalize_type_name("MARINE"), "Marine", "simple title")
    assert_eq(_normalize_type_name("SUPPLYDEPOT"), "SupplyDepot", "depot alias")
    assert_eq(_normalize_type_name("COMMANDCENTER"), "CommandCenter", "cc alias")
    assert_eq(_normalize_type_name("VIKINGFIGHTER"), "VikingFighter")
    assert_eq(_normalize_type_name("CyberneticsCore"), "CyberneticsCore",
              "already Title-case passes through")
    assert_eq(_normalize_type_name("Marine"), "Marine", "passthrough")


def test_empty_update_is_safe():
    """Updating with no enemy visibility leaves the log empty."""
    log = ObservationLog()
    bot = FakeBot(time=0.0)
    log.update(bot)
    assert_eq(len(log.structures), 0)
    assert_eq(len(log.units), 0)
    assert_is_none(log.first_gas_time, "no gas seen")
    assert_is_none(log.natural_taken_time, "no natural seen")


def test_first_seen_records_time():
    """First observation sets first_seen_time."""
    log = ObservationLog()
    bot = FakeBot(time=15.0,
                  enemy_units=[FakeUnit("PROBE", 25.0, 150.0)])
    log.update(bot)
    assert_close(log.first_seen("Probe"), 15.0)
    assert_eq(log.count_seen("Probe"), 1)


def test_max_count_increases():
    """count_seen tracks the max simultaneous, not the cumulative."""
    log = ObservationLog()
    bot = FakeBot(time=10.0,
                  enemy_units=[FakeUnit("ZEALOT") for _ in range(2)])
    log.update(bot)
    assert_eq(log.count_seen("Zealot"), 2)

    bot.time = 20.0
    bot.enemy_units = [FakeUnit("ZEALOT") for _ in range(5)]
    log.update(bot)
    assert_eq(log.count_seen("Zealot"), 5, "max bumped to 5")

    bot.time = 30.0
    bot.enemy_units = [FakeUnit("ZEALOT") for _ in range(3)]
    log.update(bot)
    assert_eq(log.count_seen("Zealot"), 5, "max stays at 5")
    assert_eq(log.last_count("Zealot"), 3, "last is current")


def test_first_seen_does_not_move():
    """First-seen time is set once and frozen."""
    log = ObservationLog()
    bot = FakeBot(time=30.0, enemy_units=[FakeUnit("STALKER")])
    log.update(bot)
    bot.time = 200.0
    bot.enemy_units = [FakeUnit("STALKER")]
    log.update(bot)
    assert_close(log.first_seen("Stalker"), 30.0)


def test_first_gas_set():
    """first_gas_time fires the moment we see a Refinery / Assimilator."""
    log = ObservationLog()
    bot = FakeBot(time=45.0,
                  enemy_structures=[FakeUnit("ASSIMILATOR", 40.0, 135.0)])
    log.update(bot)
    assert_close(log.first_gas_time, 45.0)


def test_natural_taken_via_position():
    """Seeing a townhall near the enemy natural location sets
    natural_taken_time."""
    log = ObservationLog()
    # Enemy natural is inferred at (135, 35). Nexus at (134, 36) is
    # within d²=2 < 36 of natural ⇒ counts.
    bot = FakeBot(time=180.0,
                  enemy_structures=[FakeUnit("NEXUS", 134.0, 36.0)])
    log.update(bot)
    assert_close(log.natural_taken_time, 180.0, tol=1e-3)


def test_natural_via_count_when_position_unknown():
    """If we have no expansion list, two distinct townhall clusters
    still imply natural_taken."""
    log = ObservationLog()
    bot = FakeBot(time=0.0)
    bot.expansion_locations_list = []   # disables position-based path
    bot.time = 100.0
    bot.enemy_structures = [FakeUnit("HATCHERY", 25.0, 150.0)]
    log.update(bot)
    assert_is_none(log.natural_taken_time)
    bot.time = 220.0
    bot.enemy_structures = [FakeUnit("HATCHERY", 25.0, 150.0),
                             FakeUnit("HATCHERY", 40.0, 135.0)]
    log.update(bot)
    assert_close(log.natural_taken_time, 220.0)


def test_race_inference():
    """enemy_race_inferred returns first-spotted race signal."""
    log = ObservationLog()
    bot = FakeBot(time=15.0, enemy_units=[FakeUnit("PROBE")])
    log.update(bot)
    # Probe alone isn't in the inference set; need a structure
    assert_is_none(log.enemy_race_inferred(), "probe alone insufficient")

    bot.time = 30.0
    bot.enemy_structures = [FakeUnit("PYLON", 30.0, 140.0)]
    log.update(bot)
    assert_eq(log.enemy_race_inferred(), "P", "pylon → protoss")


def test_n_production_seen():
    log = ObservationLog()
    bot = FakeBot(time=120.0,
                  enemy_structures=[FakeUnit("BARRACKS", 25.0, 150.0)])
    log.update(bot)
    assert_eq(log.n_production_seen(), 1)
    bot.time = 180.0
    bot.enemy_structures = [FakeUnit("BARRACKS", 25.0, 150.0),
                             FakeUnit("FACTORY", 26.0, 151.0)]
    log.update(bot)
    assert_eq(log.n_production_seen(), 2)


def test_third_taken_three_clusters():
    """Three distinct townhall clusters → third_taken_time."""
    log = ObservationLog()
    bot = FakeBot(time=0.0)
    bot.expansion_locations_list = []
    bot.time = 60.0
    bot.enemy_structures = [FakeUnit("COMMANDCENTER", 25.0, 150.0)]
    log.update(bot)
    bot.time = 220.0
    bot.enemy_structures = [FakeUnit("COMMANDCENTER", 25.0, 150.0),
                             FakeUnit("ORBITALCOMMAND", 40.0, 135.0)]
    log.update(bot)
    bot.time = 380.0
    bot.enemy_structures = [FakeUnit("COMMANDCENTER", 25.0, 150.0),
                             FakeUnit("ORBITALCOMMAND", 40.0, 135.0),
                             FakeUnit("ORBITALCOMMAND", 60.0, 120.0)]
    log.update(bot)
    assert_close(log.third_taken_time, 380.0)


def test_summary_runs():
    """summary() produces a non-empty string after observations."""
    log = ObservationLog()
    bot = FakeBot(time=60.0,
                  enemy_units=[FakeUnit("STALKER"), FakeUnit("ZEALOT")],
                  enemy_structures=[FakeUnit("PYLON", 30.0, 140.0)])
    log.update(bot)
    s = log.summary()
    assert_eq("race=P" in s, True, f"summary should mention P: {s!r}")


def test_unknown_type_does_not_crash():
    """Unrecognized enum names just get title-cased and stored."""
    log = ObservationLog()
    bot = FakeBot(time=10.0,
                  enemy_units=[FakeUnit("FAKEUNIT_999")])
    log.update(bot)
    assert_eq(log.has_seen("Fakeunit_999"), True)


# ── Runner ───────────────────────────────────────────────────

TESTS = [
    ("normalize_aliases", test_normalize_aliases),
    ("empty_update_is_safe", test_empty_update_is_safe),
    ("first_seen_records_time", test_first_seen_records_time),
    ("max_count_increases", test_max_count_increases),
    ("first_seen_does_not_move", test_first_seen_does_not_move),
    ("first_gas_set", test_first_gas_set),
    ("natural_taken_via_position", test_natural_taken_via_position),
    ("natural_via_count_when_position_unknown", test_natural_via_count_when_position_unknown),
    ("race_inference", test_race_inference),
    ("n_production_seen", test_n_production_seen),
    ("third_taken_three_clusters", test_third_taken_three_clusters),
    ("summary_runs", test_summary_runs),
    ("unknown_type_does_not_crash", test_unknown_type_does_not_crash),
]


def main():
    print("ObservationLog tests:")
    n_ok = sum(1 for name, fn in TESTS if run(name, fn))
    print(f"\n{n_ok}/{len(TESTS)} passed")
    return 0 if n_ok == len(TESTS) else 1


if __name__ == "__main__":
    sys.exit(main())
