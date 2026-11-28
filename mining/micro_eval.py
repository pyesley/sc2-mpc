"""M0 — Lanchester-aware engagement evaluator.

Replaces the linear `our_v >= their_v × ratio` gate in macro_bot. The
linear gate is unaware of compositional matchups (10 marines look
"valuable" by supply count, but they melt to 4 Roaches).

Decision pipeline:
  1. Strength_us  = Σ HP_i · effective_DPS(i → enemy_dom_armor)
  2. Strength_them = Σ HP_j · effective_DPS(j → us_dom_armor)
  3. ratio = Strength_us / max(Strength_them, ε)
  4. verdict:
        ratio ≥ ENGAGE_GOOD_THRESHOLD       → ENGAGE_GOOD
        ratio ≥ ENGAGE_MARGINAL_THRESHOLD   → MARGINAL
        else                                 → RETREAT

Lanchester intuition: HP·DPS sums are the right currency because
attrition rate is DPS, lifespan is HP/incoming_DPS. The product gives a
unit's expected damage-output integrated over its life. Two sides in a
ranged firefight, the side with higher Σ HP·DPS wins; the residual
fraction is approximately √(1 - (other/me)²) of starting strength
(continuous square law).

Env knobs (Eureka-targetable):
  W_ENGAGE_GOOD_THRESHOLD     default 1.20
  W_ENGAGE_MARGINAL_THRESHOLD default 0.80
  W_LANCHESTER_DISABLE        default 0  (1 → fall back to linear)
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from typing import Iterable, List, Optional, Tuple

from . import micro_data as md


VERDICT_ENGAGE_GOOD = "ENGAGE_GOOD"
VERDICT_MARGINAL = "MARGINAL"
VERDICT_RETREAT = "RETREAT"


@dataclass
class EvalResult:
    verdict: str
    strength_us: float
    strength_them: float
    ratio: float
    win_prob: float
    expected_loss_frac: float
    n_us: int
    n_them: int
    us_dom_armor: str
    them_dom_armor: str

    def is_engage(self) -> bool:
        return self.verdict in (VERDICT_ENGAGE_GOOD, VERDICT_MARGINAL)


def _good_threshold() -> float:
    try:
        return float(os.environ.get("W_ENGAGE_GOOD_THRESHOLD", "1.20"))
    except ValueError:
        return 1.20


def _marginal_threshold() -> float:
    # Default raised 0.80 → 1.00 after first-game calibration: a single
    # MARGINAL fight at pred_p=0.56 traded to a TRADE (us_lost=13). We
    # only want to commit when ratio favors us. ENGAGE_GOOD threshold
    # (1.20) is unchanged — the calibration data showed those calls are
    # well-calibrated.
    try:
        return float(os.environ.get("W_ENGAGE_MARGINAL_THRESHOLD", "1.00"))
    except ValueError:
        return 1.00


def _names_from_units(units) -> List[str]:
    """Pull type-name strings out of a python-sc2 Units collection or
    a plain iterable of (name|object)."""
    out = []
    for u in units:
        try:
            out.append(u.type_id.name)
        except AttributeError:
            try:
                out.append(u.name)
            except AttributeError:
                if isinstance(u, str):
                    out.append(u)
    return out


def _expand_observed(obs_units_dict) -> List[str]:
    """Expand an ObservationLog.units mapping (`{type_name: Obs}` where
    Obs has `max_count_seen`) into a flat list of type-name copies."""
    flat = []
    for type_name, obs in obs_units_dict.items():
        n = max(int(getattr(obs, "max_count_seen", 1)), 1)
        flat.extend([type_name] * n)
    return flat


def evaluate(my_unit_names: Iterable[str],
             enemy_unit_names: Iterable[str]) -> EvalResult:
    """Pure function; takes type-name strings. Use the wrappers below
    when calling from a python-sc2 bot context."""
    us = [n for n in my_unit_names if md.is_combat(n)]
    them = [n for n in enemy_unit_names if md.is_combat(n)]

    n_us = len(us)
    n_them = len(them)
    us_arm = md.dominant_armor_class(us)
    them_arm = md.dominant_armor_class(them)

    if not them:
        s_us = sum(md.hp_of(n) * md.adjusted_dps(n, None) for n in us)
        return EvalResult(verdict=VERDICT_ENGAGE_GOOD if s_us > 0 else VERDICT_RETREAT,
                          strength_us=s_us, strength_them=0.0,
                          ratio=float("inf") if s_us > 0 else 0.0,
                          win_prob=1.0 if s_us > 0 else 0.0,
                          expected_loss_frac=0.0,
                          n_us=n_us, n_them=0,
                          us_dom_armor=us_arm, them_dom_armor=them_arm)

    us_ranged_frac = md.fraction_ranged(us)
    them_ranged_frac = md.fraction_ranged(them)
    us_mostly_ranged = us_ranged_frac >= 0.5
    them_mostly_ranged = them_ranged_frac >= 0.5

    # If `them` is mostly ranged, our melee units suffer the kite penalty;
    # vice versa.
    s_us = sum(
        md.hp_of(n) * _adj_dps_to_dominant(n, them_arm,
                                            enemy_mostly_ranged=them_mostly_ranged)
        for n in us)
    s_them = sum(
        md.hp_of(n) * _adj_dps_to_dominant(n, us_arm,
                                            enemy_mostly_ranged=us_mostly_ranged)
        for n in them)

    if s_them <= 1e-6:
        ratio = float("inf") if s_us > 0 else 0.0
        verdict = VERDICT_ENGAGE_GOOD if s_us > 0 else VERDICT_RETREAT
        return EvalResult(verdict=verdict, strength_us=s_us,
                          strength_them=s_them, ratio=ratio,
                          win_prob=1.0 if s_us > 0 else 0.0,
                          expected_loss_frac=0.0,
                          n_us=n_us, n_them=n_them,
                          us_dom_armor=us_arm, them_dom_armor=them_arm)

    ratio = s_us / s_them

    # Lanchester square law residual: if we win (s_us > s_them), our
    # surviving fraction ≈ √(1 - (s_them/s_us)²).
    if s_us > s_them:
        survive_frac = math.sqrt(max(0.0, 1.0 - (s_them / s_us) ** 2))
        expected_loss_frac = 1.0 - survive_frac
    else:
        # We lose — expected loss is 100%, enemy retains √(1-(us/them)²).
        expected_loss_frac = 1.0

    # Win probability via logistic on log-ratio. log(1.2) ≈ 0.18, log(0.8)
    # ≈ -0.22. Steepness k=2.5 → ratio 1.5 → ~70% win prob.
    win_prob = 1.0 / (1.0 + math.exp(-2.5 * math.log(max(ratio, 1e-3))))

    good_th = _good_threshold()
    marg_th = _marginal_threshold()
    if ratio >= good_th:
        verdict = VERDICT_ENGAGE_GOOD
    elif ratio >= marg_th:
        verdict = VERDICT_MARGINAL
    else:
        verdict = VERDICT_RETREAT

    return EvalResult(verdict=verdict, strength_us=s_us,
                      strength_them=s_them, ratio=ratio,
                      win_prob=win_prob,
                      expected_loss_frac=expected_loss_frac,
                      n_us=n_us, n_them=n_them,
                      us_dom_armor=us_arm, them_dom_armor=them_arm)


def _avg_dps_to_dominant(attacker_name: str,
                         dominant_armor_target: str) -> float:
    """Effective DPS lookup keyed on already-resolved armor class."""
    table = md.DPS.get(md._norm(attacker_name))
    if not table:
        return 0.0
    return float(table.get(dominant_armor_target,
                            table.get("default", 0.0)))


def _adj_dps_to_dominant(attacker_name: str,
                          dominant_armor_target: str,
                          *,
                          enemy_mostly_ranged: bool) -> float:
    """As _avg_dps_to_dominant but with stim/kite adjustments."""
    base = _avg_dps_to_dominant(attacker_name, dominant_armor_target)
    if base <= 0:
        return 0.0
    n = md._norm(attacker_name)
    if n in md._STIM_UNITS:
        base *= md.STIM_MULTIPLIER
    if enemy_mostly_ranged and md.is_melee(n):
        base *= 0.5
    return base


# ── python-sc2 wrappers ──────────────────────────────────────────

def evaluate_units(my_units, enemy_units) -> EvalResult:
    """Wrapper for a bot context. Pass python-sc2 Units objects (or any
    iterable of objects with `.type_id.name`)."""
    return evaluate(_names_from_units(my_units),
                     _names_from_units(enemy_units))


def evaluate_with_observation(my_units, observation_log) -> EvalResult:
    """When the actual enemy units aren't in vision, fall back to the
    observation-log's max-count history."""
    # W_ENEMY_EST=memory: count enemy units seen and not known dead
    # (ObservationLog.alive) instead of the largest count ever seen at
    # once, which never comes down after we kill them.
    if (os.environ.get("W_ENEMY_EST", "max") == "memory"
            and hasattr(observation_log, "alive")):
        enemy_flat = [n for n, _ in observation_log.alive.values()]
    else:
        enemy_flat = _expand_observed(observation_log.units)
    return evaluate(_names_from_units(my_units), enemy_flat)
