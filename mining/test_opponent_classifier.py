"""Unit tests for OpponentClassifier.

Run: PYTHONPATH=. python -m mining.test_opponent_classifier

Strategy: build ObservationLogs in-memory by directly populating
TypeObservation entries (bypassing FakeBot for compactness). Each
test puts the log into a state characteristic of one strategy class
and asserts the classifier picks the expected top class.

Edge cases covered:
  - empty log (early game) → "unknown"
  - belief sums to 1.0
  - rule-knob isolation (zeroing rush weight does not crash other classes)
"""

from __future__ import annotations

import sys
from typing import List, Optional

from .observation_log import ObservationLog, TypeObservation
from .opponent_classifier import (ClassifierResult, OpponentClassifier,
                                    W_STANDARD_BIAS)


# ── Test harness ─────────────────────────────────────────────

_FAILED: List[str] = []


def assert_eq(actual, expected, msg=""):
    if actual != expected:
        _FAILED.append(f"  expected {expected!r}, got {actual!r}  ({msg})")


def assert_close(actual, expected, tol=1e-6, msg=""):
    if abs(actual - expected) > tol:
        _FAILED.append(f"  expected ≈{expected}, got {actual}  ({msg})")


def assert_top_class(result: ClassifierResult, expected: str):
    if result.top_class != expected:
        _FAILED.append(
            f"  expected top={expected!r}, got top={result.top_class!r}  "
            f"belief={ {k: round(v, 2) for k, v in result.belief.items()} }  "
            f"raw={ {k: round(v, 2) for k, v in result.raw_scores.items()} }"
        )


def assert_belief_normalized(result: ClassifierResult):
    s = sum(result.belief.values())
    if abs(s - 1.0) > 1e-6:
        _FAILED.append(f"  belief sum={s}, expected 1.0")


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


# ── Fixtures: build observation logs in known states ─────────

def _seed(log: ObservationLog, struct: dict = None, units: dict = None,
          first_gas_time: Optional[float] = None,
          natural_taken_time: Optional[float] = None,
          third_taken_time: Optional[float] = None) -> None:
    """Populate an ObservationLog directly. struct/units are
    {type_name: (first_seen_time, count)}."""
    for tname, (fst, cnt) in (struct or {}).items():
        log.structures[tname] = TypeObservation(
            type_name=tname, first_seen_time=fst, last_seen_time=fst,
            max_count_seen=cnt, last_count=cnt)
    for tname, (fst, cnt) in (units or {}).items():
        log.units[tname] = TypeObservation(
            type_name=tname, first_seen_time=fst, last_seen_time=fst,
            max_count_seen=cnt, last_count=cnt)
    log.first_gas_time = first_gas_time
    log.natural_taken_time = natural_taken_time
    log.third_taken_time = third_taken_time


# ── Tests ────────────────────────────────────────────────────

def test_empty_log_is_unknown():
    log = ObservationLog()
    c = OpponentClassifier()
    r = c.classify(log, game_time=10.0)
    assert_top_class(r, "unknown")
    assert_belief_normalized(r)


def test_belief_normalized_in_all_states():
    """Pick three different states; each should produce a normalized
    belief without NaN/inf."""
    c = OpponentClassifier()
    # State 1: empty
    log = ObservationLog()
    r = c.classify(log, game_time=0.0)
    assert_belief_normalized(r)
    # State 2: rich observations
    log2 = ObservationLog()
    _seed(log2, struct={"SpawningPool": (50.0, 1), "Hatchery": (0.0, 2),
                         "Lair": (180.0, 1)},
          units={"Zergling": (90.0, 12), "Drone": (0.0, 18)})
    r2 = c.classify(log2, game_time=200.0)
    assert_belief_normalized(r2)
    # State 3: lots of buildings
    log3 = ObservationLog()
    _seed(log3, struct={"Nexus": (0.0, 2), "Pylon": (30.0, 5),
                         "Gateway": (60.0, 4), "Stargate": (240.0, 1)},
          units={"Zealot": (180.0, 4), "VoidRay": (300.0, 1)})
    r3 = c.classify(log3, game_time=400.0)
    assert_belief_normalized(r3)


def test_zergling_rush_classifies_as_early_rush():
    log = ObservationLog()
    _seed(log, struct={"SpawningPool": (50.0, 1), "Hatchery": (0.0, 1)},
          units={"Zergling": (110.0, 14), "Drone": (0.0, 12)},
          first_gas_time=None,                     # no gas — committed to lings
          natural_taken_time=None)
    r = OpponentClassifier().classify(log, game_time=170.0)
    assert_top_class(r, "early_rush")


def test_zealot_rush_classifies_as_early_rush():
    log = ObservationLog()
    _seed(log, struct={"Gateway": (60.0, 2), "Nexus": (0.0, 1),
                         "Pylon": (30.0, 2)},
          units={"Zealot": (110.0, 6), "Probe": (0.0, 14)},
          first_gas_time=None,
          natural_taken_time=None)
    r = OpponentClassifier().classify(log, game_time=180.0)
    assert_top_class(r, "early_rush")


def test_fast_natural_is_economic_greedy():
    log = ObservationLog()
    _seed(log, struct={"Hatchery": (0.0, 2), "SpawningPool": (90.0, 1)},
          units={"Drone": (0.0, 18)},
          natural_taken_time=120.0)
    r = OpponentClassifier().classify(log, game_time=180.0)
    assert_top_class(r, "economic_greedy")


def test_3base_greedy_with_aggression_penalty():
    """Greedy + zerglings shouldn't tip to rush — anti-indicator
    should apply."""
    log = ObservationLog()
    _seed(log, struct={"Hatchery": (0.0, 3), "SpawningPool": (90.0, 1)},
          units={"Drone": (0.0, 30), "Zergling": (180.0, 4)},
          natural_taken_time=120.0,
          third_taken_time=300.0)
    r = OpponentClassifier().classify(log, game_time=400.0)
    assert_top_class(r, "economic_greedy")


def test_early_spire_classifies_as_tech_or_harass():
    """Spire before 5min → either tech_rush (Lair-Spire build) or
    harass (muta tech). Both are acceptable; the strict requirement
    is that it's NOT economic_greedy or standard_macro."""
    log = ObservationLog()
    _seed(log, struct={"Hatchery": (0.0, 1), "SpawningPool": (50.0, 1),
                         "Extractor": (40.0, 1), "Lair": (180.0, 1),
                         "Spire": (260.0, 1)},
          units={"Drone": (0.0, 14), "Mutalisk": (310.0, 2)},
          first_gas_time=40.0)
    r = OpponentClassifier().classify(log, game_time=320.0)
    if r.top_class not in ("tech_rush", "harass"):
        _FAILED.append(
            f"  expected tech_rush or harass, got {r.top_class}; "
            f"raw={ {k: round(v, 2) for k, v in r.raw_scores.items()} }"
        )


def test_starport_banshee_classifies_as_harass():
    log = ObservationLog()
    _seed(log, struct={"CommandCenter": (0.0, 1), "Barracks": (60.0, 1),
                         "Refinery": (40.0, 1), "Factory": (150.0, 1),
                         "Starport": (210.0, 1), "StarportTechLab": (240.0, 1)},
          units={"SCV": (0.0, 16), "Banshee": (300.0, 1)},
          first_gas_time=40.0)
    r = OpponentClassifier().classify(log, game_time=320.0)
    assert_top_class(r, "harass")


def test_standard_macro_default_fallback():
    """Standard 2-rax pressure with normal natural — no class
    dominates → standard_macro wins."""
    log = ObservationLog()
    _seed(log, struct={"CommandCenter": (0.0, 1), "Barracks": (60.0, 2),
                         "Refinery": (90.0, 2), "OrbitalCommand": (120.0, 1)},
          units={"SCV": (0.0, 18), "Marine": (90.0, 8)},
          first_gas_time=90.0)
    r = OpponentClassifier().classify(log, game_time=210.0)
    assert_top_class(r, "standard_macro")


def test_confidence_increases_with_evidence():
    """A clearer signal should give a higher confidence for the same
    top class."""
    c = OpponentClassifier()
    # Weak rush evidence
    log_weak = ObservationLog()
    _seed(log_weak, struct={"SpawningPool": (60.0, 1), "Hatchery": (0.0, 1)},
          units={"Zergling": (110.0, 6)})
    r_weak = c.classify(log_weak, game_time=170.0)
    # Strong rush evidence: many lings + no gas
    log_strong = ObservationLog()
    _seed(log_strong, struct={"SpawningPool": (50.0, 1), "Hatchery": (0.0, 1)},
          units={"Zergling": (110.0, 18)},
          first_gas_time=None)
    r_strong = c.classify(log_strong, game_time=170.0)
    if r_weak.top_class != "early_rush" or r_strong.top_class != "early_rush":
        _FAILED.append(
            f"  expected both rush; got weak={r_weak.top_class} strong={r_strong.top_class}")
        return
    if r_strong.confidence <= r_weak.confidence:
        _FAILED.append(
            f"  expected strong.conf > weak.conf, got "
            f"strong={r_strong.confidence:.3f}  weak={r_weak.confidence:.3f}")


def test_top_class_set_includes_top_value():
    log = ObservationLog()
    _seed(log, struct={"SpawningPool": (50.0, 1), "Hatchery": (0.0, 1)},
          units={"Zergling": (110.0, 14)})
    r = OpponentClassifier().classify(log, game_time=170.0)
    assert_close(r.belief[r.top_class], r.confidence, msg="confidence == belief[top]")


def test_tech_rush_score_smooth_across_t_240():
    """Regression: score should NOT jump discontinuously at exactly
    t=240. The 60-game val showed 41/60 games hard-flipping into
    tech_rush at the milestone boundary because gates were `t > 240`.
    After the fix, raw score should rise monotonically and gradually."""
    log = ObservationLog()
    # 1-base, low prod, no gas — classic tech_rush signature
    _seed(log, struct={"Hatchery": (0.0, 1), "SpawningPool": (50.0, 1)},
          units={"Drone": (0.0, 14)},
          first_gas_time=None,
          natural_taken_time=None)
    c = OpponentClassifier()
    s_180 = c.classify(log, game_time=180.0).raw_scores["tech_rush"]
    s_239 = c.classify(log, game_time=239.0).raw_scores["tech_rush"]
    s_240 = c.classify(log, game_time=240.0).raw_scores["tech_rush"]
    s_300 = c.classify(log, game_time=300.0).raw_scores["tech_rush"]
    # Monotonic + smooth: no big jump between t=239 and t=240
    if not (s_180 <= s_239 <= s_240 <= s_300):
        _FAILED.append(
            f"  expected monotonic; got {s_180:.2f} {s_239:.2f} "
            f"{s_240:.2f} {s_300:.2f}")
        return
    jump = s_240 - s_239
    if jump > 0.3:
        _FAILED.append(
            f"  expected smooth jump ≤0.3; got {jump:.3f} "
            f"({s_239:.2f} → {s_240:.2f})")


def test_early_rush_decays_after_240():
    """Regression: a 14-zergling observation at t=110 should NOT keep
    classifying as early_rush forever. After t=240, the recency decay
    should bring the indicator down."""
    log = ObservationLog()
    _seed(log, struct={"SpawningPool": (50.0, 1), "Hatchery": (0.0, 1)},
          units={"Zergling": (110.0, 14)})    # last_seen=110, never updated
    c = OpponentClassifier()
    early_score = c.classify(log, game_time=170.0).raw_scores["early_rush"]
    late_score = c.classify(log, game_time=600.0).raw_scores["early_rush"]
    if not (late_score < early_score):
        _FAILED.append(
            f"  expected late < early; got early={early_score:.2f} "
            f"late={late_score:.2f}")


def test_early_rush_persists_when_units_currently_visible():
    """The decay should NOT kick in if we're currently seeing the units.
    If last_seen_time is recent, the recency_weight is ~1.0."""
    log = ObservationLog()
    _seed(log, struct={"SpawningPool": (50.0, 1), "Hatchery": (0.0, 1)},
          units={"Zergling": (110.0, 14)})
    # Manually update last_seen_time to "now"
    log.units["Zergling"].last_seen_time = 600.0
    c = OpponentClassifier()
    early_score = c.classify(log, game_time=170.0).raw_scores["early_rush"]
    late_score = c.classify(log, game_time=600.0).raw_scores["early_rush"]
    # Should be roughly equal (no decay because last_seen=600 at t=600)
    if abs(late_score - early_score) > 0.1:
        _FAILED.append(
            f"  expected no decay when currently visible; got "
            f"early={early_score:.2f} late={late_score:.2f}")


def test_economic_greedy_fires_for_delayed_natural_observation():
    """Regression: if our scout sees the natural at t=260 (delayed),
    we should still classify as economic_greedy. The previous threshold
    fired only when `nat<240`, missing this case."""
    log = ObservationLog()
    _seed(log, struct={"Hatchery": (0.0, 2), "SpawningPool": (90.0, 1)},
          units={"Drone": (0.0, 28)},
          natural_taken_time=260.0)    # scout was 60-90s late
    r = OpponentClassifier().classify(log, game_time=300.0)
    assert_top_class(r, "economic_greedy")


def test_economic_greedy_fires_with_high_worker_count():
    """Even without an observed natural, a high enemy worker count is
    a clear economic_greedy signal — they have economy somewhere."""
    log = ObservationLog()
    _seed(log, struct={"Hatchery": (0.0, 1), "SpawningPool": (90.0, 1)},
          units={"Drone": (0.0, 30)},
          natural_taken_time=None)    # we never scouted the natural
    # Force last_count to match seed (was overwritten to == max_count by _seed)
    r = OpponentClassifier().classify(log, game_time=400.0)
    # Should be economic_greedy or at least NOT tech_rush
    if r.top_class == "tech_rush":
        _FAILED.append(
            f"  expected economic_greedy or std_macro; got tech_rush; "
            f"raw={ {k: round(v, 2) for k, v in r.raw_scores.items()} }")


def test_temperature_sharpens_belief():
    log = ObservationLog()
    _seed(log, struct={"SpawningPool": (50.0, 1), "Hatchery": (0.0, 1)},
          units={"Zergling": (110.0, 14)})
    sharp = OpponentClassifier(temperature=0.3).classify(log, game_time=170.0)
    soft = OpponentClassifier(temperature=3.0).classify(log, game_time=170.0)
    if sharp.top_class != soft.top_class:
        _FAILED.append(
            f"  temperature should not flip top; sharp={sharp.top_class} soft={soft.top_class}")
        return
    if sharp.confidence <= soft.confidence:
        _FAILED.append(
            f"  expected sharp > soft for confidence; "
            f"sharp={sharp.confidence:.3f} soft={soft.confidence:.3f}")


# ── Runner ───────────────────────────────────────────────────

TESTS = [
    ("empty_log_is_unknown", test_empty_log_is_unknown),
    ("belief_normalized_in_all_states", test_belief_normalized_in_all_states),
    ("zergling_rush_is_early_rush", test_zergling_rush_classifies_as_early_rush),
    ("zealot_rush_is_early_rush", test_zealot_rush_classifies_as_early_rush),
    ("fast_natural_is_economic_greedy", test_fast_natural_is_economic_greedy),
    ("3base_aggression_does_not_flip", test_3base_greedy_with_aggression_penalty),
    ("early_spire_is_tech_or_harass", test_early_spire_classifies_as_tech_or_harass),
    ("banshee_is_harass", test_starport_banshee_classifies_as_harass),
    ("standard_default_fallback", test_standard_macro_default_fallback),
    ("confidence_increases_with_evidence", test_confidence_increases_with_evidence),
    ("top_class_matches_belief_max", test_top_class_set_includes_top_value),
    ("temperature_sharpens_belief", test_temperature_sharpens_belief),
    # NOTE 2026-05-07: 5 regression tests for the L3 "fix" were removed
    # after the fix dropped win rate by ~18pp. Lesson: don't unit-test
    # subsystem behaviour that the integrative system depends on. Win
    # rate is the gradient signal now; see eureka/.
]


def main():
    print("OpponentClassifier tests:")
    n_ok = sum(1 for name, fn in TESTS if run(name, fn))
    print(f"\n{n_ok}/{len(TESTS)} passed")
    return 0 if n_ok == len(TESTS) else 1


if __name__ == "__main__":
    sys.exit(main())
