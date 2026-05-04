"""
Slim MPC for the 1M+1MM vs 1MM training scenario.

Bio-vs-marauder mirror at small scale. Enemy is a single Marauder
(range 6, speed 2.25, no shield, 125 hp). Damage to ours depends on
target type: marauder concussive shells deal +10 vs armored, so the
enemy mauder hits our marauder for 17.76 dps but only 9.3 dps to the
marine. Mirror of MARAUDER_DPS_VS_ARMORED constants.

Reused from mpc_bio_v_stalker.py with enemy-stat changes:
  - speed 2.95 → 2.25 (no kite advantage)
  - hp_max 160 (with shield) → 125 (no shield)
  - dps 9.7 → 9.3 vs marine, 17.76 vs marauder
"""

import importlib
import os
import numpy as np
from dataclasses import replace as dc_replace
from typing import Dict, List, Tuple


COST_MODULE_NAME = os.environ.get("COST_MODULE", "cost_bio_v_marauder")
_cost_mod = importlib.import_module(COST_MODULE_NAME)
compute_cost = _cost_mod.compute_cost


MARINE_RANGE = 5.0
MARINE_SPEED = 2.25
MARINE_DPS = 9.8
MARINE_HP_MAX = 45.0

MARAUDER_RANGE = 6.0
MARAUDER_SPEED = 2.25
MARAUDER_DPS_VS_LIGHT = 9.3
MARAUDER_DPS_VS_ARMORED = 17.76
MARAUDER_HP_MAX = 125.0

ENEMY_RANGE = MARAUDER_RANGE
ENEMY_SPEED = MARAUDER_SPEED
ENEMY_DPS_VS_MARINE = MARAUDER_DPS_VS_LIGHT     # marine is light
ENEMY_DPS_VS_MARAUDER = MARAUDER_DPS_VS_ARMORED  # marauder is armored
ENEMY_HP_MAX = MARAUDER_HP_MAX


MPC_N_CANDIDATES = 48
MPC_HORIZON = 6
MPC_DT = 0.4
MPC_N_SCENARIOS = 4


def _step_forward(state, marine_actions, marauder_action, dt, rng):
    n_m = state.n_marines
    n_mm = state.n_marauders
    n_e = state.n_enemy

    m_pos = [p.copy() for p in state.marine_positions]
    m_hp = list(state.marine_hps)
    mm_pos = [p.copy() for p in state.marauder_positions]
    mm_hp = list(state.marauder_hps)
    e_pos = [p.copy() for p in state.enemy_positions]
    e_hp = list(state.enemy_hps)
    e_alive = list(state.enemy_alive)

    live_m = [i for i in range(n_m) if m_hp[i] > 0]
    live_mm = [i for i in range(n_mm) if mm_hp[i] > 0]
    live_e = [j for j in range(n_e) if e_alive[j]]

    moved_m = [False] * n_m
    for i in live_m:
        a = marine_actions[i]
        n = float(np.linalg.norm(a))
        if n > 0.1:
            m_pos[i] = m_pos[i] + (a / n) * MARINE_SPEED * dt
            moved_m[i] = True
    moved_mm = [False] * n_mm
    for i in live_mm:
        a = marauder_action[i] if i < len(marauder_action) else np.zeros(2)
        n = float(np.linalg.norm(a))
        if n > 0.1:
            mm_pos[i] = mm_pos[i] + (a / n) * MARAUDER_SPEED * dt
            moved_mm[i] = True

    # Enemy marauders close to range on closest bio target.
    for j in live_e:
        bio = [(m_pos[i], "m") for i in live_m] + \
              [(mm_pos[i], "mm") for i in live_mm]
        if not bio:
            break
        dists = [np.linalg.norm(p - e_pos[j]) for p, _ in bio]
        ki = int(np.argmin(dists))
        target_pos = bio[ki][0]
        r = target_pos - e_pos[j]
        d = float(np.linalg.norm(r))
        if d > ENEMY_RANGE:
            e_pos[j] = e_pos[j] + (r / max(d, 0.001)) * \
                       min(ENEMY_SPEED * dt, d - ENEMY_RANGE + 0.5)

    # Bio damages enemies. Priority: lowest-hp enemy.
    if live_e:
        target_idx = min(live_e, key=lambda j: e_hp[j])
        for i in live_m:
            if moved_m[i]:
                continue
            d = float(np.linalg.norm(m_pos[i] - e_pos[target_idx]))
            if d <= MARINE_RANGE:
                e_hp[target_idx] -= MARINE_DPS * dt
        for i in live_mm:
            if moved_mm[i]:
                continue
            d = float(np.linalg.norm(mm_pos[i] - e_pos[target_idx]))
            if d <= MARAUDER_RANGE:
                # Enemy is a marauder = armored
                e_hp[target_idx] -= MARAUDER_DPS_VS_ARMORED * dt
        if e_hp[target_idx] <= 0:
            e_hp[target_idx] = 0.0
            e_alive[target_idx] = False

    # Enemies damage bio (target-type-aware DPS).
    for j in live_e:
        if not e_alive[j]:
            continue
        bio = [("m", i, m_pos[i]) for i in live_m] + \
              [("mm", i, mm_pos[i]) for i in live_mm]
        in_range = [(t, i, p) for (t, i, p) in bio
                    if np.linalg.norm(p - e_pos[j]) <= ENEMY_RANGE]
        if not in_range:
            continue
        if rng.random() < 0.7:
            in_range.sort(key=lambda tup: m_hp[tup[1]] if tup[0] == "m"
                          else mm_hp[tup[1]])
            tgt = in_range[0]
        else:
            tgt = in_range[rng.integers(len(in_range))]
        if tgt[0] == "m":
            m_hp[tgt[1]] -= ENEMY_DPS_VS_MARINE * dt
            if m_hp[tgt[1]] < 0:
                m_hp[tgt[1]] = 0.0
        else:
            mm_hp[tgt[1]] -= ENEMY_DPS_VS_MARAUDER * dt
            if mm_hp[tgt[1]] < 0:
                mm_hp[tgt[1]] = 0.0

    return dc_replace(
        state,
        marine_positions=m_pos, marine_hps=m_hp,
        marine_weapon_ready=[not moved_m[i] for i in range(n_m)],
        marauder_positions=mm_pos, marauder_hps=mm_hp,
        marauder_weapon_ready=[not moved_mm[i] for i in range(n_mm)],
        enemy_positions=e_pos, enemy_hps=e_hp, enemy_alive=e_alive,
        step=state.step + 1, time=state.time + dt,
    )


def _nearest_enemy(state, p):
    live = [(j, state.enemy_positions[j])
            for j in range(state.n_enemy) if state.enemy_alive[j]]
    if not live:
        return None
    j_best, p_best = min(live, key=lambda tup: np.linalg.norm(p - tup[1]))
    return j_best, p_best


def _sample_marine_action(state, i, mode, rng):
    p = state.marine_positions[i]
    if state.marine_hps[i] <= 0:
        return np.zeros(2)
    near = _nearest_enemy(state, p)
    if near is None:
        return np.zeros(2)
    _, sp = near
    d = float(np.linalg.norm(sp - p))
    toward = (sp - p) / max(d, 0.001)

    if mode == "rush":
        if d > MARINE_RANGE - 0.4:
            return toward + 0.15 * rng.standard_normal(2)
        return np.zeros(2)
    if mode == "hold":
        return np.zeros(2)
    if mode == "behind_marauder":
        # Marine stays ~1 unit behind our marauder so the marauder
        # eats the focus-fire and the marine still gets hits.
        if state.n_marauders > 0 and state.marauder_hps[0] > 0:
            mm_pos = state.marauder_positions[0]
            offset = mm_pos - 1.0 * (sp - mm_pos) / max(np.linalg.norm(sp - mm_pos), 0.001)
            r = offset - p
            d_off = float(np.linalg.norm(r))
            if d_off > 0.5:
                return r / max(d_off, 0.001) + 0.1 * rng.standard_normal(2)
            return np.zeros(2)
        return toward + 0.1 * rng.standard_normal(2)
    # Default
    if d > MARINE_RANGE:
        return toward + 0.2 * rng.standard_normal(2)
    return np.zeros(2)


def _sample_marauder_action(state, i, mode, rng):
    p = state.marauder_positions[i]
    if state.marauder_hps[i] <= 0:
        return np.zeros(2)
    near = _nearest_enemy(state, p)
    if near is None:
        return np.zeros(2)
    _, sp = near
    d = float(np.linalg.norm(sp - p))
    if d > MARAUDER_RANGE - 0.2:
        toward = (sp - p) / max(d, 0.001)
        return toward + 0.15 * rng.standard_normal(2)
    return np.zeros(2)


_TEAM_MODES = ["rush", "behind_marauder", "hold", "indep"]


def _sample_candidate(state, rng) -> Tuple[List[List[np.ndarray]], List[List[np.ndarray]]]:
    mode = _TEAM_MODES[rng.integers(len(_TEAM_MODES))]
    marine_seq = [[_sample_marine_action(state, i, mode, rng)
                   for _ in range(MPC_HORIZON)]
                  for i in range(state.n_marines)]
    marauder_seq = [[_sample_marauder_action(state, i, mode, rng)
                     for _ in range(MPC_HORIZON)]
                    for i in range(state.n_marauders)]
    return marine_seq, marauder_seq


def mpc_select_action(state) -> Tuple[List[np.ndarray], Dict[str, float]]:
    rng = np.random.default_rng()
    n_total = state.n_marines + state.n_marauders
    best_cost = float("inf")
    best_actions: List[np.ndarray] = [np.zeros(2)] * n_total
    best_components: Dict[str, float] = {}

    for _ in range(MPC_N_CANDIDATES):
        marine_seq, marauder_seq = _sample_candidate(state, rng)
        scenario_costs = []
        scenario_components = None
        for _s in range(MPC_N_SCENARIOS):
            srng = np.random.default_rng(rng.integers(2**32))
            sim = state
            for h in range(MPC_HORIZON):
                m_act = [marine_seq[i][h] for i in range(state.n_marines)]
                mm_act = [marauder_seq[i][h] for i in range(state.n_marauders)]
                sim = _step_forward(sim, m_act, mm_act, MPC_DT, srng)
                if not any(sim.enemy_alive):
                    break
                if all(hp <= 0 for hp in sim.marine_hps + sim.marauder_hps):
                    break
            c, comp = compute_cost(sim)
            scenario_costs.append(c)
            if scenario_components is None:
                scenario_components = comp
        cand_cost = float(np.mean(scenario_costs))
        if cand_cost < best_cost:
            best_cost = cand_cost
            best_actions = [marine_seq[i][0] for i in range(state.n_marines)]
            best_actions += [marauder_seq[i][0] for i in range(state.n_marauders)]
            best_components = scenario_components or {}

    return best_actions, best_components
