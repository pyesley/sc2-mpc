"""
Slim MPC for the banshee-harass scenario.

Single controlled unit (banshee) → simpler state + sampler than the
army-vs-army MPCs. Sampler proposes a small set of biased moves:
  - toward nearest live SCV
  - toward nearest unseen structure
  - away from marine
  - tangent (orbit marine while shooting)
  - hold

Forward sim:
  - Banshee moves, fires at nearest SCV in range (27 dps, no bonus)
  - Marine chases banshee (speed 2.25 < banshee 3.85, can never catch),
    fires at range 5 (9.8 dps)
  - SCVs don't attack air; they idle / scatter
  - Structure-seen flags update each step (any structure within sight 10
    becomes seen permanently)
"""

import importlib
import os
import numpy as np
from dataclasses import replace as dc_replace
from typing import Dict, List, Tuple


COST_MODULE_NAME = os.environ.get("COST_MODULE", "cost_banshee_harass")
_cost_mod = importlib.import_module(COST_MODULE_NAME)
compute_cost = _cost_mod.compute_cost


BANSHEE_RANGE = 6.0
BANSHEE_DPS = 27.0
BANSHEE_SPEED = 3.85
BANSHEE_SIGHT = 10.0
MARINE_RANGE = 5.0
MARINE_DPS = 9.8
MARINE_SPEED = 2.25
TURRET_RANGE = 7.0
TURRET_DPS = 39.0


MPC_N_CANDIDATES = 32
MPC_HORIZON = 8
MPC_DT = 0.4
MPC_N_SCENARIOS = 2


def _step_forward(state, action, dt, rng):
    bp = state.banshee_pos.copy()
    bhp = state.banshee_hp
    b_alive = state.banshee_alive
    scv_p = [p.copy() for p in state.scv_positions]
    scv_hps = list(state.scv_hps)
    scv_alive = list(state.scv_alive)
    m_p = [p.copy() for p in state.marine_positions]
    m_hps = list(state.marine_hps)
    m_alive = list(state.marine_alive)
    struct_p = [p.copy() for p in state.structure_positions]
    struct_seen = list(state.structure_seen)

    if not b_alive:
        return dc_replace(state, step=state.step + 1, time=state.time + dt)

    # Move banshee
    moved = False
    n = float(np.linalg.norm(action))
    if n > 0.1:
        bp = bp + (action / n) * BANSHEE_SPEED * dt
        moved = True

    # Banshee fires at nearest SCV in range (only if not moving fast)
    live_idx = [i for i, a in enumerate(scv_alive) if a]
    if live_idx and not moved:
        dists = [(i, float(np.linalg.norm(bp - scv_p[i]))) for i in live_idx]
        in_range = [(i, d) for i, d in dists if d <= BANSHEE_RANGE]
        if in_range:
            i, _ = min(in_range, key=lambda t: scv_hps[t[0]])
            scv_hps[i] -= BANSHEE_DPS * dt
            if scv_hps[i] <= 0:
                scv_hps[i] = 0.0
                scv_alive[i] = False

    # Marines chase banshee, shoot if in range
    for k, alive in enumerate(m_alive):
        if not alive:
            continue
        r = bp - m_p[k]
        d = float(np.linalg.norm(r))
        if d > MARINE_RANGE:
            m_p[k] = m_p[k] + (r / max(d, 0.001)) * MARINE_SPEED * dt
        d2 = float(np.linalg.norm(bp - m_p[k]))
        if d2 <= MARINE_RANGE:
            bhp -= MARINE_DPS * dt
            if bhp <= 0:
                bhp = 0.0
                b_alive = False

    # Static turrets fire if banshee in range
    if b_alive:
        for k, alive in enumerate(state.turret_alive):
            if not alive:
                continue
            d = float(np.linalg.norm(bp - state.turret_positions[k]))
            if d <= TURRET_RANGE:
                bhp -= TURRET_DPS * dt
                if bhp <= 0:
                    bhp = 0.0
                    b_alive = False
                    break

    # Update structure-seen flags
    if b_alive:
        for k, seen in enumerate(struct_seen):
            if not seen:
                if float(np.linalg.norm(bp - struct_p[k])) <= BANSHEE_SIGHT:
                    struct_seen[k] = True

    return dc_replace(
        state,
        banshee_pos=bp, banshee_hp=bhp, banshee_alive=b_alive,
        scv_positions=scv_p, scv_hps=scv_hps, scv_alive=scv_alive,
        marine_positions=m_p, marine_hps=m_hps, marine_alive=m_alive,
        structure_seen=struct_seen,
        step=state.step + 1, time=state.time + dt,
    )


def _sample_action(state, rng) -> np.ndarray:
    if not state.banshee_alive:
        return np.zeros(2)

    # Find current target candidate
    live_scvs = [(i, state.scv_positions[i])
                 for i, a in enumerate(state.scv_alive) if a]
    unseen_structs = [state.structure_positions[k]
                      for k, s in enumerate(state.structure_seen) if not s]
    live_marines = [(k, state.marine_positions[k])
                    for k, a in enumerate(state.marine_alive) if a]
    live_turrets = [(k, state.turret_positions[k])
                    for k, a in enumerate(state.turret_alive) if a]

    nearest_scv = (min(live_scvs, key=lambda t: np.linalg.norm(state.banshee_pos - t[1]))[1]
                   if live_scvs else None)
    nearest_unseen = (min(unseen_structs,
                          key=lambda p: np.linalg.norm(state.banshee_pos - p))
                      if unseen_structs else None)
    nearest_marine = (min(live_marines, key=lambda t: np.linalg.norm(state.banshee_pos - t[1]))[1]
                      if live_marines else None)
    nearest_turret = (min(live_turrets, key=lambda t: np.linalg.norm(state.banshee_pos - t[1]))[1]
                      if live_turrets else None)

    mode = rng.integers(6)
    if mode == 0 and nearest_scv is not None:
        # Toward nearest SCV until in range
        d = float(np.linalg.norm(state.banshee_pos - nearest_scv))
        if d > BANSHEE_RANGE - 0.5:
            r = (nearest_scv - state.banshee_pos) / max(d, 0.001)
            return r + 0.15 * rng.standard_normal(2)
        return np.zeros(2)
    if mode == 1 and nearest_unseen is not None:
        r = nearest_unseen - state.banshee_pos
        d = float(np.linalg.norm(r))
        if d > BANSHEE_SIGHT - 1.0:
            return r / max(d, 0.001) + 0.15 * rng.standard_normal(2)
        return np.zeros(2)
    if mode == 2:
        # Away from nearest marine OR turret (whichever is closer/threat)
        threats = []
        if nearest_marine is not None:
            threats.append((nearest_marine, MARINE_RANGE + 1.0))
        if nearest_turret is not None:
            threats.append((nearest_turret, TURRET_RANGE + 1.0))
        if threats:
            tp, danger_radius = min(threats, key=lambda t:
                np.linalg.norm(state.banshee_pos - t[0]) - t[1])
            r = state.banshee_pos - tp
            d = float(np.linalg.norm(r))
            if d < danger_radius:
                return r / max(d, 0.001) + 0.15 * rng.standard_normal(2)
        return np.zeros(2)
    if mode == 3 and nearest_marine is not None and nearest_scv is not None:
        # Tangent: stay range 6 from SCV, perpendicular to marine direction
        r_marine = state.banshee_pos - nearest_marine
        d_m = float(np.linalg.norm(r_marine))
        away = r_marine / max(d_m, 0.001)
        tangent = np.array([-away[1], away[0]])
        if rng.random() < 0.5:
            tangent = -tangent
        return tangent + 0.15 * rng.standard_normal(2)
    if mode == 4:
        # Hold and shoot
        return np.zeros(2)
    # Random small drift
    return 0.5 * rng.standard_normal(2)


def mpc_select_action(state) -> Tuple[np.ndarray, Dict[str, float]]:
    rng = np.random.default_rng()
    best_cost = float("inf")
    best_action = np.zeros(2)
    best_components: Dict[str, float] = {}

    for _ in range(MPC_N_CANDIDATES):
        first_action = _sample_action(state, rng)
        actions_seq = [first_action] + [_sample_action(state, rng)
                                         for _ in range(MPC_HORIZON - 1)]
        scenario_costs = []
        scenario_components = None
        for _s in range(MPC_N_SCENARIOS):
            srng = np.random.default_rng(rng.integers(2**32))
            sim = state
            for h in range(MPC_HORIZON):
                sim = _step_forward(sim, actions_seq[h], MPC_DT, srng)
                if not sim.banshee_alive:
                    break
            c, comp = compute_cost(sim)
            scenario_costs.append(c)
            if scenario_components is None:
                scenario_components = comp
        cand_cost = float(np.mean(scenario_costs))
        if cand_cost < best_cost:
            best_cost = cand_cost
            best_action = first_action
            best_components = scenario_components or {}

    return best_action, best_components
