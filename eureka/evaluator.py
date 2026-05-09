"""Evaluator — accept/reject a candidate run vs the current baseline.

One-sided proportion z-test: H0 is "candidate p ≤ baseline p". Reject
H0 (i.e., accept the proposal) when z is large and p is small.

We deliberately use a *liberal* default α=0.10 because:
- 60 games per side gives ~13pp 95% CI; we don't want every meaningful
  improvement rejected for failing strict significance.
- False accepts get caught the next iteration when the new baseline
  doesn't replicate.
- Tighter α (e.g., 0.05) is appropriate when the risk of bad accepts
  is high (e.g., right before a release); set explicitly then.
"""

from __future__ import annotations

import math
from typing import Optional

from .proposal import RunResult, Verdict


def evaluate(baseline: RunResult, candidate: RunResult,
             alpha: float = 0.10,
             require_min_delta_pp: float = 0.0) -> Verdict:
    """One-sided z-test: is candidate's win rate > baseline's?

    Args:
        baseline: the current accepted baseline RunResult.
        candidate: the new RunResult under test.
        alpha: significance threshold (one-sided).
        require_min_delta_pp: even if p < alpha, reject if delta is
            below this (in percentage points). Useful for filtering
            out statistically-significant-but-trivial gains.
    """
    p1 = baseline.win_rate
    p2 = candidate.win_rate
    n1 = baseline.n_games
    n2 = candidate.n_games
    delta_pp = (p2 - p1) * 100.0

    if n1 == 0 or n2 == 0:
        return Verdict(accepted=False, z_score=0.0, p_value=1.0,
                        delta_pp=delta_pp,
                        baseline_id=baseline.proposal_id,
                        candidate_id=candidate.proposal_id,
                        alpha=alpha,
                        note="empty run; cannot evaluate")

    pooled = (baseline.wins + candidate.wins) / (n1 + n2)
    se = math.sqrt(max(1e-9, pooled * (1.0 - pooled) * (1.0 / n1 + 1.0 / n2)))
    z = (p2 - p1) / se

    # One-sided p-value (we only care about positive z = candidate better)
    p_value = 1.0 - _phi(z)

    accepted = (p_value < alpha) and (delta_pp >= require_min_delta_pp)
    note = (f"baseline={p1*100:.1f}% (n={n1})  "
            f"candidate={p2*100:.1f}% (n={n2})  "
            f"Δ={delta_pp:+.1f}pp  z={z:.2f}  p={p_value:.3f}")
    return Verdict(accepted=accepted, z_score=z, p_value=p_value,
                    delta_pp=delta_pp,
                    baseline_id=baseline.proposal_id,
                    candidate_id=candidate.proposal_id,
                    alpha=alpha, note=note)


def _phi(z: float) -> float:
    """Standard normal CDF — Abramowitz & Stegun approximation."""
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))
