"""SMPC cost function for army-level decision making.

J = w_lost · us_value_lost
   - w_killed · them_value_killed
   + w_time · time_elapsed
   + w_hp_drag · (us_value_lost / us_value_initial)
   - w_kill_bonus · (1 if we_won else 0)
   + w_retreat_pref · retreat_amount
   + w_engage_pref · -engage_amount

Lower is better. Eureka iterates over the W_SMPC_W_* env vars to find a
cost function that produces good army behavior.

Action-specific bias terms encode "preferences":
  - W_SMPC_W_ATTACK_BIAS — adds to ATTACK cost; positive discourages
  - W_SMPC_W_RETREAT_BIAS — adds to RETREAT cost; positive discourages
The defaults make ATTACK slightly preferred over RETREAT (we want a
bot that fights, not flees).
"""

from __future__ import annotations

import os
from typing import Optional

from .lanchester_sim import (RolloutResult, supply_cost, ACTION_ATTACK,
                              ACTION_KITE, ACTION_HOLD, ACTION_RETREAT)


def _f(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, str(default)))
    except ValueError:
        return default


def cost(rollout_result: RolloutResult,
          us_value_initial: float,
          them_value_initial: float) -> float:
    """Score one rollout. Lower = better action choice."""
    w_lost = _f("W_SMPC_W_LOST", 1.0)
    w_killed = _f("W_SMPC_W_KILLED", 1.5)   # we want to kill MORE than we lose
    w_time = _f("W_SMPC_W_TIME", 5.0)
    w_hp_drag = _f("W_SMPC_W_HP_DRAG", 50.0)
    # Convex hp_drag REMOVED (default 0): grid-sweep + 4 patch attempts
    # all showed adding this term regresses the suite score. The linear
    # hp_drag is sufficient.
    w_hp_drag_quad = _f("W_SMPC_W_HP_DRAG_QUAD", 0.0)
    w_kill_bonus = _f("W_SMPC_W_KILL_BONUS", 500.0)
    w_attack_bias = _f("W_SMPC_W_ATTACK_BIAS", 0.0)
    w_retreat_bias = _f("W_SMPC_W_RETREAT_BIAS", 100.0)
    # v1 default kite bias 30 (back to original — the 0/15 attempts
    # both regressed by tipping rollouts toward over-kiting in
    # winnable fights).
    w_kite_bias = _f("W_SMPC_W_KITE_BIAS", 30.0)
    w_hold_bias = _f("W_SMPC_W_HOLD_BIAS", 50.0)

    j = (w_lost * rollout_result.us_value_lost
         - w_killed * rollout_result.them_value_killed
         + w_time * rollout_result.duration_s)

    if us_value_initial > 0:
        # HP-drag: penalize losing a large fraction of our army even if
        # we technically "won." Linear + convex (squared) terms.
        loss_frac = rollout_result.us_value_lost / us_value_initial
        j += w_hp_drag * loss_frac
        j += w_hp_drag_quad * (loss_frac ** 2)

    if rollout_result.we_won:
        j -= w_kill_bonus

    # Action-specific biases — encode "we'd rather attack than retreat"
    # Ratio-gated ATTACK bonus disabled by default (set to 0): the
    # WIN-pattern subagent's prediction was right (committing more to
    # ATTACK should help in WIN scenarios) but the empirical test
    # regressed because the bias also engaged hopeless fights.
    w_attack_ratio_bonus = _f("W_SMPC_W_ATTACK_RATIO_BONUS", 0.0)
    ratio = us_value_initial / max(them_value_initial, 1.0)

    if rollout_result.action == ACTION_ATTACK:
        j += w_attack_bias
        if ratio > 1.0:
            j += w_attack_ratio_bonus
    elif rollout_result.action == ACTION_RETREAT:
        j += w_retreat_bias
    elif rollout_result.action == ACTION_KITE:
        j += w_kite_bias
    elif rollout_result.action == ACTION_HOLD:
        j += w_hold_bias

    return j


def explain(rollout_result: RolloutResult,
             us_value_initial: float,
             them_value_initial: float) -> str:
    """Pretty-print the cost breakdown for one action — for debugging."""
    j = cost(rollout_result, us_value_initial, them_value_initial)
    return (f"{rollout_result.action:8s} J={j:+8.1f}  "
            f"us_lost={rollout_result.us_value_lost:5.0f}  "
            f"them_killed={rollout_result.them_value_killed:5.0f}  "
            f"t={rollout_result.duration_s:.1f}s  "
            f"won={rollout_result.we_won}")
