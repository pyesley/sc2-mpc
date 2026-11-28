"""
EconomyLP — cvxpy MILP for production scheduling.

Each call: given current resources + structures + a *target composition*
from the macro policy, returns a "what to do next" recommendation —
which units to start training and whether to add a new structure.

Decision variables (over a fixed horizon H game-seconds):
  n_unit[type] ∈ ℤ⁺      units to train in next H sec
  d_struct[type] ∈ {0,1} build (at most) one new structure of type
  d_addon[type] ∈ {0,1}  add an addon to an existing barracks

Constraints:
  - Mineral / gas budget over H using current rates
  - Supply: trained units must fit in supply_left + 8 × d_supply_depot
  - Production capacity: each effective production building × H/build_time
    is the cap on units it can produce
  - Prereqs (linearized): can't build starport without factory, can't
    train marauder without tech-lab on a barracks, etc.
  - Target ceiling: don't overshoot the target composition

Objective:
  Maximize Σ w_unit · n_unit + Σ b_struct · d_struct
  where w_unit comes from the phase target and b_struct is a small
  bonus for building a structure that's currently the bottleneck.

Solver: HIGHS (MILP). On observed game states the problem has ~12
variables / ~15 constraints — solves in ~5-20 ms.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import cvxpy as cp
import numpy as np

from sc2.ids.unit_typeid import UnitTypeId


HORIZON_SEC = 30.0       # how far ahead the LP looks each call


# (mineral, gas, supply, train_time_sec)
UNIT_COSTS = {
    UnitTypeId.SCV:      (50,   0, 1, 12),
    UnitTypeId.MARINE:   (50,   0, 1, 18),
    UnitTypeId.MARAUDER: (100, 25, 2, 21),
    UnitTypeId.MEDIVAC:  (100, 100, 2, 30),
    UnitTypeId.VIKINGFIGHTER: (150, 75, 2, 30),
    UnitTypeId.BANSHEE:  (150, 100, 3, 43),
    # Anti-mech / siege options. Tank requires Factory + TechLab;
    # Liberator requires Starport (any).
    UnitTypeId.SIEGETANK: (150, 125, 3, 32),
    UnitTypeId.LIBERATOR: (150, 150, 3, 43),
}

# (mineral, gas) — supply contribution noted separately
STRUCT_COSTS = {
    UnitTypeId.SUPPLYDEPOT: (100,   0),
    UnitTypeId.BARRACKS:    (150,   0),
    UnitTypeId.FACTORY:     (150, 100),
    UnitTypeId.STARPORT:    (150, 100),
    UnitTypeId.REFINERY:    (75,    0),
    UnitTypeId.COMMANDCENTER: (400, 0),
    UnitTypeId.BARRACKSTECHLAB:  (50, 25),
    UnitTypeId.BARRACKSREACTOR:  (50, 50),
    UnitTypeId.FACTORYTECHLAB:   (50, 25),
    UnitTypeId.FACTORYREACTOR:   (50, 50),
    UnitTypeId.STARPORTTECHLAB:  (50, 25),
}

SUPPLY_DEPOT_PROVIDES = 8
CC_PROVIDES = 15


@dataclass
class EconomyState:
    """Snapshot of bot state, as needed by the LP."""
    minerals: float
    gas: float
    mineral_rate: float           # per game-second
    gas_rate: float
    supply_left: int
    pending_supply_depots: int    # depots being built (not counted in supply_left yet)

    # Existing structure counts (READY ones — pending excluded)
    n_cc: int = 1
    n_rax: int = 0
    n_rax_techlab: int = 0
    n_rax_reactor: int = 0
    n_factory: int = 0
    n_factory_techlab: int = 0
    n_factory_reactor: int = 0
    n_starport: int = 0
    n_starport_techlab: int = 0
    n_starport_reactor: int = 0
    n_refinery: int = 0

    # Existing unit counts
    n_marine: int = 0
    n_marauder: int = 0
    n_medivac: int = 0
    n_viking: int = 0
    n_banshee: int = 0
    n_siegetank: int = 0
    n_liberator: int = 0

    pending: Dict[UnitTypeId, int] = field(default_factory=dict)


@dataclass
class EconomyDecision:
    """LP output. Actionable recommendations."""
    train: Dict[UnitTypeId, int] = field(default_factory=dict)
    build_structures: List[UnitTypeId] = field(default_factory=list)
    build_addons: List[UnitTypeId] = field(default_factory=list)
    objective_value: float = 0.0
    solve_time_ms: float = 0.0


def solve_economy(state: EconomyState,
                  target_composition: Dict[UnitTypeId, int],
                  unit_weights: Dict[UnitTypeId, float],
                  horizon: float = HORIZON_SEC) -> EconomyDecision:
    """Solve the production LP. target_composition is the desired final
    count of each unit type; unit_weights are per-unit priorities for
    the objective."""
    H = horizon

    # ── Variables ─────────────────────────────────────────────
    n = {}
    for u in (UnitTypeId.SCV, UnitTypeId.MARINE, UnitTypeId.MARAUDER,
              UnitTypeId.MEDIVAC, UnitTypeId.VIKINGFIGHTER,
              UnitTypeId.BANSHEE, UnitTypeId.SIEGETANK,
              UnitTypeId.LIBERATOR):
        n[u] = cp.Variable(integer=True, nonneg=True, name=f"n_{u.name}")

    d_struct = {}
    for s in (UnitTypeId.SUPPLYDEPOT, UnitTypeId.BARRACKS,
              UnitTypeId.FACTORY, UnitTypeId.STARPORT,
              UnitTypeId.REFINERY, UnitTypeId.COMMANDCENTER):
        d_struct[s] = cp.Variable(boolean=True, name=f"d_{s.name}")

    d_addon = {}
    for a in (UnitTypeId.BARRACKSTECHLAB, UnitTypeId.BARRACKSREACTOR,
              UnitTypeId.FACTORYTECHLAB, UnitTypeId.FACTORYREACTOR,
              UnitTypeId.STARPORTTECHLAB):
        d_addon[a] = cp.Variable(boolean=True, name=f"d_{a.name}")

    cons: List = []

    # ── Resource budget ───────────────────────────────────────
    minerals_avail = state.minerals + state.mineral_rate * H
    gas_avail = state.gas + state.gas_rate * H

    m_used = sum(n[u] * UNIT_COSTS[u][0] for u in n)
    m_used = m_used + sum(d_struct[s] * STRUCT_COSTS[s][0] for s in d_struct)
    m_used = m_used + sum(d_addon[a] * STRUCT_COSTS[a][0] for a in d_addon)

    g_used = sum(n[u] * UNIT_COSTS[u][1] for u in n)
    g_used = g_used + sum(d_struct[s] * STRUCT_COSTS[s][1] for s in d_struct)
    g_used = g_used + sum(d_addon[a] * STRUCT_COSTS[a][1] for a in d_addon)

    cons.append(m_used <= minerals_avail)
    cons.append(g_used <= gas_avail)

    # ── Supply ────────────────────────────────────────────────
    # Pending depots arriving in the horizon count toward supply: they
    # complete in ~21 sec and we plan over 30 sec. Without this the LP
    # keeps recommending another depot every solve, queueing them ten
    # deep before any production building is started.
    # Also subtract pending UNITS' supply demand: when an already-being-
    # trained marine pops it consumes 1 supply, so the LP must reserve
    # that capacity rather than spending it on a new train.
    pending_unit_supply = sum(state.pending.get(u, 0) * UNIT_COSTS[u][2]
                              for u in UNIT_COSTS)
    supply_used_by_train = sum(n[u] * UNIT_COSTS[u][2] for u in n)
    supply_provided = (state.supply_left
                       + SUPPLY_DEPOT_PROVIDES * state.pending_supply_depots
                       + SUPPLY_DEPOT_PROVIDES * d_struct[UnitTypeId.SUPPLYDEPOT]
                       + CC_PROVIDES * d_struct[UnitTypeId.COMMANDCENTER]
                       - pending_unit_supply)
    cons.append(supply_used_by_train <= supply_provided)

    # ── Production capacity ───────────────────────────────────
    # Structures take time to build; treat new structure as 50% effective
    # over the horizon. (Conservative — actual ratio depends on H vs build_time.)
    eff_rax = state.n_rax + 0.5 * d_struct[UnitTypeId.BARRACKS]
    eff_factory = state.n_factory + 0.5 * d_struct[UnitTypeId.FACTORY]
    eff_starport = state.n_starport + 0.5 * d_struct[UnitTypeId.STARPORT]
    eff_cc = state.n_cc + 0.5 * d_struct[UnitTypeId.COMMANDCENTER]

    # Marines: can be trained from any rax (reactor doubles output).
    n_rax_reactor_eff = state.n_rax_reactor   # don't credit new reactors mid-horizon
    cons.append(
        n[UnitTypeId.MARINE] <=
        (eff_rax + n_rax_reactor_eff) * (H / UNIT_COSTS[UnitTypeId.MARINE][3])
    )
    # Marauders: only from tech-lab rax.
    n_rax_techlab_eff = state.n_rax_techlab + 0.5 * d_addon[UnitTypeId.BARRACKSTECHLAB]
    cons.append(
        n[UnitTypeId.MARAUDER] <=
        n_rax_techlab_eff * (H / UNIT_COSTS[UnitTypeId.MARAUDER][3])
    )
    # Medivacs/Vikings: from starport (reactor doubles).
    eff_starport_total = eff_starport + state.n_starport_reactor
    cons.append(
        n[UnitTypeId.MEDIVAC] + n[UnitTypeId.VIKINGFIGHTER] <=
        eff_starport_total * (H / UNIT_COSTS[UnitTypeId.MEDIVAC][3])
    )
    # A building can always START one unit inside the horizon, however
    # long that unit takes. The capacities below used H / build_time,
    # and with H = 30 s that is 0.94 for a Siege Tank (32 s) and 0.70
    # for a Banshee (43 s). The variables are integers, so one tech-lab
    # Factory could never be given a tank: zero Siege Tanks in 132
    # games (Nov 2026). W_LP_CAP_CEIL=0 restores the old arithmetic.
    import os as _os
    _ceil = _os.environ.get("W_LP_CAP_CEIL", "1") == "1"

    def _cap(u):
        per = H / UNIT_COSTS[u][3]
        return max(1.0, per) if _ceil else per

    # Banshees: only from tech-lab starport.
    cons.append(
        n[UnitTypeId.BANSHEE] <=
        state.n_starport_techlab * _cap(UnitTypeId.BANSHEE)
    )
    # Liberators: from any starport (reactor doubles); shares capacity
    # with Medivac/Viking — they all train at the starport.
    cons.append(
        n[UnitTypeId.MEDIVAC] + n[UnitTypeId.VIKINGFIGHTER]
            + n[UnitTypeId.LIBERATOR] <=
        eff_starport_total * (H / UNIT_COSTS[UnitTypeId.MEDIVAC][3])
    )
    # Siege Tanks: from factory with tech-lab. Reactor cannot build
    # Tanks. Shares capacity with whatever else the Factory could
    # produce (we only model Tank from factory in this LP).
    cons.append(
        n[UnitTypeId.SIEGETANK] <=
        state.n_factory_techlab * _cap(UnitTypeId.SIEGETANK)
    )
    # Tank requires existing factory tech-lab (not a planned one —
    # build time exceeds horizon).
    if state.n_factory_techlab == 0:
        cons.append(n[UnitTypeId.SIEGETANK] == 0)
    # SCVs: from CCs (no addon).
    cons.append(
        n[UnitTypeId.SCV] <= eff_cc * (H / UNIT_COSTS[UnitTypeId.SCV][3])
    )

    # ── Prereqs (linearized) ──────────────────────────────────
    # Starport needs factory ready or being built (count 1 if either).
    factory_or_pending = state.n_factory + d_struct[UnitTypeId.FACTORY]
    cons.append(d_struct[UnitTypeId.STARPORT] <= factory_or_pending)
    # Factory needs barracks.
    rax_or_pending = state.n_rax + d_struct[UnitTypeId.BARRACKS]
    cons.append(d_struct[UnitTypeId.FACTORY] <= rax_or_pending)
    # Refinery needs at least 1 CC and counts ≤ 2 × n_cc total.
    cons.append(d_struct[UnitTypeId.REFINERY]
                + state.n_refinery <= 2 * state.n_cc)
    # Tech lab / reactor can only attach to an existing rax that lacks one.
    rax_no_addon = max(0, state.n_rax - state.n_rax_techlab - state.n_rax_reactor)
    cons.append(d_addon[UnitTypeId.BARRACKSTECHLAB]
                + d_addon[UnitTypeId.BARRACKSREACTOR] <= rax_no_addon)
    # Same for factory and starport.
    fact_no_addon = max(0, state.n_factory - state.n_factory_techlab
                        - state.n_factory_reactor)
    cons.append(d_addon[UnitTypeId.FACTORYTECHLAB]
                + d_addon[UnitTypeId.FACTORYREACTOR] <= fact_no_addon)
    sp_no_addon = max(0, state.n_starport - state.n_starport_techlab
                      - state.n_starport_reactor)
    cons.append(d_addon[UnitTypeId.STARPORTTECHLAB] <= sp_no_addon)
    # Marauder train requires existing tech lab (not a planned one — addon
    # build time exceeds the horizon for cheap addons too).
    if state.n_rax_techlab == 0:
        cons.append(n[UnitTypeId.MARAUDER] == 0)

    # ── Target ceiling: don't overshoot ───────────────────────
    target_rem = {
        UnitTypeId.MARINE: max(0, target_composition.get(UnitTypeId.MARINE, 0)
                                  - state.n_marine - state.pending.get(UnitTypeId.MARINE, 0)),
        UnitTypeId.MARAUDER: max(0, target_composition.get(UnitTypeId.MARAUDER, 0)
                                    - state.n_marauder - state.pending.get(UnitTypeId.MARAUDER, 0)),
        UnitTypeId.MEDIVAC: max(0, target_composition.get(UnitTypeId.MEDIVAC, 0)
                                   - state.n_medivac - state.pending.get(UnitTypeId.MEDIVAC, 0)),
        UnitTypeId.VIKINGFIGHTER: max(0,
            target_composition.get(UnitTypeId.VIKINGFIGHTER, 0)
            - state.n_viking - state.pending.get(UnitTypeId.VIKINGFIGHTER, 0)),
        UnitTypeId.BANSHEE: max(0, target_composition.get(UnitTypeId.BANSHEE, 0)
                                   - state.n_banshee - state.pending.get(UnitTypeId.BANSHEE, 0)),
        UnitTypeId.SIEGETANK: max(0, target_composition.get(UnitTypeId.SIEGETANK, 0)
                                     - state.n_siegetank
                                     - state.pending.get(UnitTypeId.SIEGETANK, 0)),
        UnitTypeId.LIBERATOR: max(0, target_composition.get(UnitTypeId.LIBERATOR, 0)
                                     - state.n_liberator
                                     - state.pending.get(UnitTypeId.LIBERATOR, 0)),
    }
    for u, cap in target_rem.items():
        cons.append(n[u] <= cap)

    # SCV target: 16 per existing CC + 8 from a planned CC, hard-capped
    # at 22 (saturation cap on a 2-base economy).
    scv_room = max(0, 22 - state.pending.get(UnitTypeId.SCV, 0)
                       - sum(getattr(state, f"n_marine"  if False else "n_marine", 0)
                             for _ in [0])  # noop; just keeping structure
                       )
    cap_per_cc = 16 * state.n_cc + 8   # +8 even if CC pending — cheap upper bound
    scv_room = min(22, cap_per_cc)
    cons.append(n[UnitTypeId.SCV] <= scv_room)

    # ── Objective ─────────────────────────────────────────────
    # Weighted production + structure bonuses for bottleneck-relief.
    obj_units = sum(unit_weights.get(u, 0.0) * n[u] for u in n)

    # Structure bonus = small reward for adding capacity if we're behind
    # target on a unit type that requires it.
    # Critical-bottleneck bonus: zero-of-something gets a much bigger
    # weight than "we want more of something." Without this the LP
    # can endlessly prefer SCVs/depots over the first rax.
    has_bio_target = (target_composition.get(UnitTypeId.MARINE, 0)
                      + target_composition.get(UnitTypeId.MARAUDER, 0) > 0)
    has_air_target = (target_composition.get(UnitTypeId.MEDIVAC, 0)
                      + target_composition.get(UnitTypeId.VIKINGFIGHTER, 0)
                      + target_composition.get(UnitTypeId.BANSHEE, 0)
                      + target_composition.get(UnitTypeId.LIBERATOR, 0) > 0)
    has_tank_target = target_composition.get(UnitTypeId.SIEGETANK, 0) > 0
    # Gas-demand-aware refinery: any planned unit that costs gas creates
    # pressure to open gas. Without this the LP under-prioritizes the
    # refinery and gas mining starts ~30-60 sec late.
    needs_gas = any(target_composition.get(u, 0) > 0
                    for u in (UnitTypeId.MARAUDER, UnitTypeId.MEDIVAC,
                              UnitTypeId.VIKINGFIGHTER, UnitTypeId.BANSHEE,
                              UnitTypeId.SIEGETANK, UnitTypeId.LIBERATOR))
    # Don't bonus a new depot when one is already on the way; the
    # supply constraint will still force one if it's actually needed.
    no_pending_depot = state.pending_supply_depots == 0
    struct_bonuses = {
        UnitTypeId.BARRACKS: (
            80.0 if (state.n_rax == 0 and has_bio_target)
            else (20.0 if has_bio_target and state.n_rax < 3 else 3.0)
        ),
        UnitTypeId.FACTORY: (
            60.0 if (state.n_factory == 0
                     and (state.n_rax >= 1
                          and (has_air_target or has_tank_target))) else 0.0
        ),
        UnitTypeId.STARPORT: (
            60.0 if (state.n_starport == 0 and has_air_target
                     and state.n_factory >= 1) else 5.0
        ),
        UnitTypeId.SUPPLYDEPOT: (
            25.0 if (state.supply_left < 4 and no_pending_depot)
            else (1.0 if (state.supply_left < 8 and no_pending_depot)
                  else 0.0)
        ),
        UnitTypeId.REFINERY: (
            80.0 if (state.n_refinery == 0 and needs_gas)
            else (20.0 if (needs_gas and state.n_refinery < state.n_cc * 2)
                  else (12.0 if (state.n_refinery < state.n_cc * 2
                                  and state.n_rax > 0) else 0.0))
        ),
        UnitTypeId.COMMANDCENTER: (
            12.0 if (state.n_cc < 2 and state.minerals > 350) else 0.0
        ),
    }
    obj_struct = sum(struct_bonuses.get(s, 0.0) * d_struct[s] for s in d_struct)
    addon_bonuses = {
        UnitTypeId.BARRACKSTECHLAB: 10.0 if (state.n_rax_techlab == 0
                                             and state.n_rax > 0) else 2.0,
        UnitTypeId.BARRACKSREACTOR: 6.0 if (state.n_rax_reactor == 0
                                            and state.n_rax > 1) else 1.0,
        # Factory tech-lab is critical when Tank is in target.
        UnitTypeId.FACTORYTECHLAB: (
            30.0 if (has_tank_target and state.n_factory_techlab == 0
                     and state.n_factory > 0) else 1.0
        ),
        UnitTypeId.FACTORYREACTOR: 1.0,   # rarely needed (Hellion only)
        # Starport tech-lab needed for Banshee Cloak research.
        UnitTypeId.STARPORTTECHLAB: (
            8.0 if (target_composition.get(UnitTypeId.BANSHEE, 0) > 0
                    and state.n_starport_techlab == 0
                    and state.n_starport > 0) else 1.0
        ),
    }
    obj_addon = sum(addon_bonuses.get(a, 0.0) * d_addon[a] for a in d_addon)

    obj = cp.Maximize(obj_units + obj_struct + obj_addon)

    # ── Solve ─────────────────────────────────────────────────
    prob = cp.Problem(obj, cons)
    import time as _t
    t0 = _t.time()
    try:
        prob.solve(solver=cp.HIGHS, verbose=False)
    except Exception as e:
        # Fall back gracefully
        return EconomyDecision(solve_time_ms=(_t.time() - t0) * 1000.0)
    elapsed = (_t.time() - t0) * 1000.0

    if prob.status not in ("optimal", "optimal_inaccurate"):
        return EconomyDecision(solve_time_ms=elapsed)

    decision = EconomyDecision(solve_time_ms=elapsed,
                                objective_value=float(prob.value))
    for u, var in n.items():
        v = int(round(float(var.value or 0.0)))
        if v > 0:
            decision.train[u] = v
    for s, var in d_struct.items():
        if (var.value or 0.0) > 0.5:
            decision.build_structures.append(s)
    for a, var in d_addon.items():
        if (var.value or 0.0) > 0.5:
            decision.build_addons.append(a)
    return decision
