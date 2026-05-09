"""OpponentClassifier — Layer 3 of the adaptive-strategy stack.

Maps an ObservationLog (Layer 2 output) to a belief distribution
over opponent strategy classes. Pure rule-based scoring with softmax
normalization — fast, interpretable, Eureka-tunable.

Classes (race-agnostic; race-specific signals influence scoring):
    early_rush        — fast unit pressure, single-base
    tech_rush         — bee-line a tech building (cloak/spire/templar/blink)
    economic_greedy   — fast 2nd/3rd base, low production
    harass            — air or mobile harass tech (banshee/oracle/muta)
    standard_macro    — typical macro opener, no clear deviation
    unknown           — too early / too little info

Output: ClassifierResult with .top_class, .belief (softmaxed dict),
.confidence (= belief[top]), .raw_scores, .inferred_race.

Knobs (module-level, env-var overridable for Eureka):
    W_TEMPERATURE         softmax temperature (lower = sharper belief)
    W_EARLY_RUSH_*        per-rule weights for early_rush
    W_TECH_RUSH_*         ditto
    ...

Integration:
    >>> classifier = OpponentClassifier()
    >>> result = classifier.classify(observation_log)
    >>> result.top_class               # "early_rush"
    >>> result.belief["early_rush"]    # 0.61
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from .observation_log import (GAS_STRUCTURE_NAMES, ObservationLog,
                                PROTOSS_PROD, TERRAN_PROD,
                                TOWNHALL_NAMES, ZERG_PROD)


# ── Knobs ────────────────────────────────────────────────────

def _env_float(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, default))
    except Exception:
        return default


# Softmax temperature. Lower → sharper / more confident.
W_TEMPERATURE = _env_float("W_CLASS_TEMPERATURE", 1.0)

# Per-class baseline (a small constant added to every score)
W_EARLY_RUSH_BIAS    = _env_float("W_EARLY_RUSH_BIAS", 0.0)
W_TECH_RUSH_BIAS     = _env_float("W_TECH_RUSH_BIAS", 0.0)
W_ECONOMIC_BIAS      = _env_float("W_ECONOMIC_BIAS", 0.0)
W_HARASS_BIAS        = _env_float("W_HARASS_BIAS", 0.0)
W_STANDARD_BIAS      = _env_float("W_STANDARD_BIAS", 1.5)   # default fallback
W_UNKNOWN_BIAS       = _env_float("W_UNKNOWN_BIAS", 0.0)

# early_rush
W_RUSH_FAST_PROD     = _env_float("W_RUSH_FAST_PROD", 3.0)
W_RUSH_LING_COUNT    = _env_float("W_RUSH_LING_COUNT", 0.5)   # per zergling above 5
W_RUSH_ZEALOT_COUNT  = _env_float("W_RUSH_ZEALOT_COUNT", 0.7) # per zealot above 3
W_RUSH_MARINE_COUNT  = _env_float("W_RUSH_MARINE_COUNT", 0.4)
W_RUSH_NO_GAS_BONUS  = _env_float("W_RUSH_NO_GAS_BONUS", 2.0) # no-gas-by-120 commit signal
W_RUSH_NATURAL_PEN   = _env_float("W_RUSH_NATURAL_PEN", -2.0) # natural taken → not rushing

# tech_rush
W_TECH_EARLY_GAS     = _env_float("W_TECH_EARLY_GAS", 2.5)    # gas before 60s
W_TECH_TIER2_BLDG    = _env_float("W_TECH_TIER2_BLDG", 3.0)   # tier-2 building before 300s
W_TECH_LOW_PROD      = _env_float("W_TECH_LOW_PROD", 1.5)     # ≤2 prod buildings + late
W_TECH_NO_NATURAL    = _env_float("W_TECH_NO_NATURAL", 1.5)   # 1-base tech at t>240
W_TECH_AGGRO_PEN     = _env_float("W_TECH_AGGRO_PEN", -1.5)   # many cheap units pre-180
W_TECH_HIGH_WORKER_PEN = _env_float("W_TECH_HIGH_WORKER_PEN", -2.0)  # ≥24 workers rules out 1-base tech

# economic_greedy. Thresholds loosened (was 180/240 → 240/300/360) to
# accommodate scouting delay — by the time our SCV reaches the natural,
# the enemy may have built it 30-60s earlier.
W_ECON_FAST_NATURAL  = _env_float("W_ECON_FAST_NATURAL", 3.0)   # nat<240s
W_ECON_OK_NATURAL    = _env_float("W_ECON_OK_NATURAL", 1.5)     # 240≤nat<300s
W_ECON_LATE_NATURAL  = _env_float("W_ECON_LATE_NATURAL", 0.6)   # 300≤nat<360s
W_ECON_FAST_THIRD    = _env_float("W_ECON_FAST_THIRD", 2.0)
W_ECON_LOW_ARMY_PEN  = _env_float("W_ECON_LOW_ARMY_PEN", -2.5)  # aggressive units → not greedy
# High worker count seen → economic posture (added after 60-game val
# revealed economic_greedy=0 due to tight thresholds)
W_ECON_HIGH_WORKER   = _env_float("W_ECON_HIGH_WORKER", 1.5)    # ≥24 workers
W_ECON_HIGH_WORKER_THRESHOLD = _env_float("W_ECON_HIGH_WORKER_THRESHOLD", 24.0)

# harass
W_HARASS_AIR_BLDG    = _env_float("W_HARASS_AIR_BLDG", 2.5)   # spire/stargate/starport <240s
W_HARASS_AIR_UNIT    = _env_float("W_HARASS_AIR_UNIT", 2.0)   # banshee/oracle/muta seen
W_HARASS_REACTOR     = _env_float("W_HARASS_REACTOR", 1.5)    # starport reactor (med/banshee)
W_HARASS_ECON_PEN    = _env_float("W_HARASS_ECON_PEN", -1.5)

# unknown
W_UNKNOWN_EARLY_GAME = _env_float("W_UNKNOWN_EARLY_GAME", 5.0)  # large bias when t < 60s

# Time-window smoothing for tech_rush score. Default OFF (binary
# `t > 240` gate). Set L3_USE_TECH_RUSH_RAMP=1 to enable a smooth linear
# ramp from RAMP_START → RAMP_FULL. Wired as a flag (not a code change)
# so the Eureka harness can A/B it cleanly.
L3_USE_TECH_RUSH_RAMP = os.environ.get("L3_USE_TECH_RUSH_RAMP", "0") == "1"
W_TECH_RAMP_START = _env_float("W_TECH_RAMP_START", 180.0)
W_TECH_RAMP_FULL  = _env_float("W_TECH_RAMP_FULL", 300.0)

# Recency-decay gate for early_rush aggressive-unit indicators. Default
# OFF (sticky max_count_seen with binary t<240 admit gate). Set
# L3_USE_RECENCY_DECAY=1 to route through _effective_unit_count() so
# stale aggression fades after W_RUSH_DECAY_AFTER_T over a window of
# W_RUSH_RECENCY_WINDOW. Wired as a flag (not a code change) so the
# Eureka harness can A/B it cleanly — a previous unconditional version
# of this change dropped eyeballed win rate ~18pp under noise.
L3_USE_RECENCY_DECAY = os.environ.get("L3_USE_RECENCY_DECAY", "0") == "1"
W_RUSH_RECENCY_WINDOW = _env_float("W_RUSH_RECENCY_WINDOW", 240.0)
W_RUSH_DECAY_AFTER_T = _env_float("W_RUSH_DECAY_AFTER_T", 240.0)


# ── Tier-2+ buildings = "tech rush" indicators by race ───────

# Tier-2+ buildings that signal tech commitment. Production-building
# tech-labs (BarracksTechLab, FactoryTechLab, StarportTechLab) are
# routinely built in macro openings and are *not* a tech-rush signal —
# they're upgrades. Keep this list to genuinely high-tech structures.
_TIER2_TECH_BUILDINGS = frozenset({
    # Terran
    "GhostAcademy", "FusionCore", "Armory",
    # Protoss
    "TwilightCouncil", "TemplarArchive", "DarkShrine",
    "RoboticsBay", "FleetBeacon",
    # Zerg
    "Hive", "Spire", "GreaterSpire",
    "InfestationPit", "HydraliskDen", "UltraliskCavern",
})

_AIR_PRODUCTION_BUILDINGS = frozenset({
    "Starport", "StarportTechLab", "StarportReactor",   # Terran
    "Stargate", "FleetBeacon",                          # Protoss
    "Spire", "GreaterSpire",                            # Zerg
})

_HARASS_AIR_UNITS = frozenset({
    "Banshee", "Oracle", "Mutalisk", "Phoenix", "VoidRay",
    # Hellion / Reaper count as ground-harass too
    "Hellion", "Hellbat", "Reaper",
})

_AGGRESSIVE_GROUND_UNITS = frozenset({
    "Zergling", "Baneling", "Zealot", "Adept", "Marine", "Roach",
})


# ── Dataclasses ──────────────────────────────────────────────

@dataclass
class ClassifierResult:
    top_class: str
    belief: Dict[str, float]
    confidence: float
    raw_scores: Dict[str, float]
    inferred_race: Optional[str]


# ── Classifier ───────────────────────────────────────────────

class OpponentClassifier:
    """Stateless rule-based classifier. Call classify(log) each tick.

    State that matters lives in the ObservationLog; the classifier only
    reads from it.
    """

    def __init__(self, temperature: Optional[float] = None):
        self.temperature = temperature if temperature is not None else W_TEMPERATURE

    # ── Top-level ────────────────────────────────────────

    def classify(self, log: ObservationLog,
                 game_time: Optional[float] = None) -> ClassifierResult:
        # game_time defaults to most-recent observed time in log
        t = self._resolve_time(log, game_time)
        scores = {
            "early_rush":      self._score_early_rush(log, t),
            "tech_rush":       self._score_tech_rush(log, t),
            "economic_greedy": self._score_economic_greedy(log, t),
            "harass":          self._score_harass(log, t),
            "standard_macro":  self._score_standard_macro(log, t),
            "unknown":         self._score_unknown(log, t),
        }
        belief = self._softmax(scores, self.temperature)
        top_name, top_p = max(belief.items(), key=lambda kv: kv[1])
        return ClassifierResult(
            top_class=top_name,
            belief=belief,
            confidence=top_p,
            raw_scores=scores,
            inferred_race=log.enemy_race_inferred(),
        )

    def _resolve_time(self, log: ObservationLog,
                       game_time: Optional[float]) -> float:
        if game_time is not None:
            return float(game_time)
        # Use the most-recent last_seen in the log as a proxy for "now"
        latest = 0.0
        for d in (log.structures, log.units):
            for obs in d.values():
                if obs.last_seen_time > latest:
                    latest = obs.last_seen_time
        return latest

    # ── Per-class score functions ────────────────────────

    def _score_early_rush(self, log: ObservationLog, t: float) -> float:
        s = W_EARLY_RUSH_BIAS

        # Fast first-production-building → committed to units, not tech.
        # Threshold 50s is the line between "rush" (12-pool, 12-rax,
        # 9/10-gate) and standard openings (14-rax, 13-gate at ~55-65s).
        first_prod_t = self._first_production_time(log)
        if first_prod_t is not None and first_prod_t < 50.0:
            s += W_RUSH_FAST_PROD

        # Aggressive unit counts (early-game commitment). Default uses
        # max_count_seen with a binary t<240 admit gate — once-seen-
        # stays-seen, which the optimizer's ΔH calculation depends on.
        # With L3_USE_RECENCY_DECAY enabled, _effective_unit_count()
        # applies linear decay over W_RUSH_RECENCY_WINDOW after
        # W_RUSH_DECAY_AFTER_T so dead-and-gone aggression fades.
        if L3_USE_RECENCY_DECAY:
            n_ling = self._effective_unit_count(log, "Zergling", t)
            if n_ling >= 6:
                s += W_RUSH_LING_COUNT * (n_ling - 5)

            n_zlt = self._effective_unit_count(log, "Zealot", t)
            if n_zlt >= 4:
                s += W_RUSH_ZEALOT_COUNT * (n_zlt - 3)

            n_mar = self._effective_unit_count(log, "Marine", t)
            if n_mar >= 8:
                s += W_RUSH_MARINE_COUNT * (n_mar - 7)
        else:
            if t < 240.0 or self._max_count_pre(log, "Zergling", 240.0) > 0:
                n_ling = log.count_seen("Zergling")
                if n_ling >= 6:
                    s += W_RUSH_LING_COUNT * (n_ling - 5)

            if t < 240.0 or self._max_count_pre(log, "Zealot", 240.0) > 0:
                n_zlt = log.count_seen("Zealot")
                if n_zlt >= 4:
                    s += W_RUSH_ZEALOT_COUNT * (n_zlt - 3)

            if t < 240.0 or self._max_count_pre(log, "Marine", 240.0) > 0:
                n_mar = log.count_seen("Marine")
                if n_mar >= 8:
                    s += W_RUSH_MARINE_COUNT * (n_mar - 7)

        # No gas by t=120s and visible production → all-in on cheap units
        if t > 120.0 and log.first_gas_time is None and self._n_prod_seen(log) >= 1:
            s += W_RUSH_NO_GAS_BONUS

        # Anti-indicator: enemy has expanded
        if log.natural_taken_time is not None and log.natural_taken_time < 240.0:
            s += W_RUSH_NATURAL_PEN

        return s

    def _score_tech_rush(self, log: ObservationLog, t: float) -> float:
        s = W_TECH_RUSH_BIAS

        # Early gas commitment (gas before barracks-equivalent)
        if (log.first_gas_time is not None
                and log.first_gas_time < 60.0):
            s += W_TECH_EARLY_GAS

        # Tier-2 building seen before mid-game
        for tname in _TIER2_TECH_BUILDINGS:
            obs = log.structures.get(tname)
            if obs is not None and obs.first_seen_time < 300.0:
                s += W_TECH_TIER2_BLDG
                break   # one is enough; don't double-count

        # 1-base tech / low-prod tech focus. Either binary gate at
        # t=240 (default) or smooth ramp 180→300 (when L3_USE_TECH_RUSH_RAMP).
        # The 47% vs 65% L3-fix comparison was confounded by variance, so
        # the flag exists to let Eureka A/B-test the change with a real
        # statistical accept/reject.
        if L3_USE_TECH_RUSH_RAMP:
            ramp = self._time_ramp(t, W_TECH_RAMP_START, W_TECH_RAMP_FULL)
            if ramp > 0 and log.natural_taken_time is None:
                s += W_TECH_NO_NATURAL * ramp
            if ramp > 0 and self._n_prod_seen(log) <= 2:
                s += W_TECH_LOW_PROD * ramp
        else:
            if t > 240.0 and log.natural_taken_time is None:
                s += W_TECH_NO_NATURAL
            if t > 240.0 and self._n_prod_seen(log) <= 2:
                s += W_TECH_LOW_PROD

        # Many aggressive units → not tech rush
        n_aggro = sum(log.count_seen(n) for n in _AGGRESSIVE_GROUND_UNITS)
        if n_aggro >= 8:
            s += W_TECH_AGGRO_PEN

        return s

    def _score_economic_greedy(self, log: ObservationLog, t: float) -> float:
        s = W_ECONOMIC_BIAS

        nat_t = log.natural_taken_time
        if nat_t is not None:
            if nat_t < 180.0:
                s += W_ECON_FAST_NATURAL
            elif nat_t < 240.0:
                s += W_ECON_OK_NATURAL

        if log.third_taken_time is not None and log.third_taken_time < 360.0:
            s += W_ECON_FAST_THIRD

        # Anti-indicator: lots of aggressive units early
        if t < 240.0:
            n_aggro = sum(log.count_seen(n) for n in _AGGRESSIVE_GROUND_UNITS)
            if n_aggro >= 6:
                s += W_ECON_LOW_ARMY_PEN

        return s

    def _score_harass(self, log: ObservationLog, t: float) -> float:
        s = W_HARASS_BIAS

        # Air production building seen early
        for tname in _AIR_PRODUCTION_BUILDINGS:
            obs = log.structures.get(tname)
            if obs is not None and obs.first_seen_time < 240.0:
                s += W_HARASS_AIR_BLDG
                break

        # Harass unit seen at all
        for uname in _HARASS_AIR_UNITS:
            if log.has_seen(uname):
                s += W_HARASS_AIR_UNIT
                break

        # Starport reactor (medivac/banshee/viking macro)
        obs = log.structures.get("StarportReactor")
        if obs is not None and obs.first_seen_time < 360.0:
            s += W_HARASS_REACTOR

        # Anti-indicator: very fast natural means greedy macro, not harass
        if (log.natural_taken_time is not None
                and log.natural_taken_time < 180.0):
            s += W_HARASS_ECON_PEN

        return s

    def _score_standard_macro(self, log: ObservationLog, t: float) -> float:
        # Default fallback. No strong anti-indicators — competes via
        # the bias term only.
        return W_STANDARD_BIAS

    def _score_unknown(self, log: ObservationLog, t: float) -> float:
        s = W_UNKNOWN_BIAS

        if t < 60.0:
            s += W_UNKNOWN_EARLY_GAME
        elif t < 90.0 and self._n_prod_seen(log) == 0:
            s += W_UNKNOWN_EARLY_GAME * 0.6
        elif self._total_observations(log) <= 2:
            s += W_UNKNOWN_EARLY_GAME * 0.4

        return s

    # ── Helpers ──────────────────────────────────────────

    def _first_production_time(self, log: ObservationLog) -> Optional[float]:
        first = None
        for tname in (TERRAN_PROD | PROTOSS_PROD | ZERG_PROD):
            obs = log.structures.get(tname)
            if obs is None:
                continue
            if first is None or obs.first_seen_time < first:
                first = obs.first_seen_time
        return first

    def _n_prod_seen(self, log: ObservationLog) -> int:
        return log.n_production_seen()

    def _max_count_pre(self, log: ObservationLog, type_name: str,
                        cutoff_time: float) -> int:
        """How many of `type_name` we'd seen as of `cutoff_time`. We
        approximate: if first_seen_time < cutoff_time, return max count
        (we can't perfectly distinguish "how many at exactly cutoff").
        """
        for d in (log.structures, log.units):
            obs = d.get(type_name)
            if obs is not None and obs.first_seen_time < cutoff_time:
                return obs.max_count_seen
        return 0

    def _effective_unit_count(self, log: ObservationLog,
                               type_name: str, t: float) -> float:
        """Effective count for early-rush / aggressive-unit indicators.

        Before W_RUSH_DECAY_AFTER_T (default 240s), use max_count_seen —
        rushes peak in the first 3 minutes and persistent credit is
        appropriate. After 240s, apply a linear recency decay over
        W_RUSH_RECENCY_WINDOW so dead-and-gone aggression fades from
        the score (fixes the sticky-early_rush bug seen in 60-game val).
        """
        for d in (log.structures, log.units):
            obs = d.get(type_name)
            if obs is None:
                continue
            if t <= W_RUSH_DECAY_AFTER_T:
                return float(obs.max_count_seen)
            age = t - obs.last_seen_time
            decay = max(0.0, 1.0 - age / W_RUSH_RECENCY_WINDOW)
            return float(obs.max_count_seen) * decay
        return 0.0

    @staticmethod
    def _time_ramp(t: float, t_start: float, t_full: float) -> float:
        """Smooth linear ramp 0 → 1 over [t_start, t_full]. Replaces
        binary `t > X` gates that caused score discontinuities at the
        threshold time."""
        if t_full <= t_start:
            return 1.0 if t >= t_start else 0.0
        return max(0.0, min(1.0, (t - t_start) / (t_full - t_start)))

    def _total_observations(self, log: ObservationLog) -> int:
        return len(log.structures) + len(log.units)

    @staticmethod
    def _softmax(scores: Dict[str, float], temperature: float) -> Dict[str, float]:
        if temperature <= 0:
            temperature = 1e-3
        # Subtract max for numerical stability
        m = max(scores.values()) if scores else 0.0
        exps = {k: math.exp((v - m) / temperature) for k, v in scores.items()}
        z = sum(exps.values())
        if z <= 0:
            n = len(scores)
            return {k: 1.0 / n for k in scores}
        return {k: v / z for k, v in exps.items()}
