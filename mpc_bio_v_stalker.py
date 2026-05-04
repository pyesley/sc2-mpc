"""
Slim MPC for the 5M+1MM vs 2S training scenario.

  - Action: per-unit unit-direction (or zeros = hold and shoot priority).
  - Sampler: per-unit heuristic (close-on-stalker for marines, hold-at-edge
    for marauder), with team modes overlaid (rush, focus_fire_left,
    focus_fire_right, hold).
  - Forward sim: same simplified DPS+motion as scenario_3v2.py, adapted
    for marauder and 2 stalkers.
  - Selection: mean cost across stochastic stalker target-switch rolls.

Designed to be small (~250 lines) so cost iteration is cheap and the
file stays readable. CVaR/larger horizons can come later.
"""

import importlib
import os
import numpy as np
from dataclasses import replace as dc_replace
from typing import Dict, List, Tuple


COST_MODULE_NAME = os.environ.get("COST_MODULE", "cost_bio_v_stalker")
_cost_mod = importlib.import_module(COST_MODULE_NAME)
compute_cost = _cost_mod.compute_cost


# Game constants (canonical SC2 values, audited per CLAUDE notes)
MARINE_RANGE = 5.0
MARINE_SPEED = 2.25
MARINE_DPS = 9.8
MARINE_HP_MAX = 45.0

MARAUDER_RANGE = 6.0
MARAUDER_SPEED = 2.25
MARAUDER_DPS_VS_LIGHT = 9.3
MARAUDER_DPS_VS_ARMORED = 17.76        # +10 vs armored, stalker IS armored
MARAUDER_HP_MAX = 125.0

STALKER_RANGE = 6.0
STALKER_SPEED = 2.95
STALKER_DPS = 9.7
STALKER_HP_MAX = 160.0                 # 80 hp + 80 shield


# MPC tunables
MPC_N_CANDIDATES = 48
MPC_HORIZON = 6
MPC_DT = 0.4
MPC_N_SCENARIOS = 4    # stochastic stalker target rolls per candidate


# ─── Forward simulator ─────────────────────────────────────────

def _step_forward(state, marine_actions, marauder_action, dt, rng):
    """Mutate-style: returns a NEW state one dt later."""
    n_m = state.n_marines
    n_mm = state.n_marauders
    n_s = state.n_stalkers

    m_pos = [p.copy() for p in state.marine_positions]
    m_hp = list(state.marine_hps)
    mm_pos = [p.copy() for p in state.marauder_positions]
    mm_hp = list(state.marauder_hps)
    s_pos = [p.copy() for p in state.stalker_positions]
    s_hp = list(state.stalker_hps)
    s_alive = list(state.stalker_alive)

    live_m = [i for i in range(n_m) if m_hp[i] > 0]
    live_mm = [i for i in range(n_mm) if mm_hp[i] > 0]
    live_s = [j for j in range(n_s) if s_alive[j]]

    # Move marines
    moved_m = [False] * n_m
    for i in live_m:
        a = marine_actions[i]
        n = float(np.linalg.norm(a))
        if n > 0.1:
            m_pos[i] = m_pos[i] + (a / n) * MARINE_SPEED * dt
            moved_m[i] = True
    # Move marauder
    moved_mm = [False] * n_mm
    for i in live_mm:
        a = marauder_action[i] if i < len(marauder_action) else np.zeros(2)
        n = float(np.linalg.norm(a))
        if n > 0.1:
            mm_pos[i] = mm_pos[i] + (a / n) * MARAUDER_SPEED * dt
            moved_mm[i] = True

    # Move each stalker toward closest bio target (kite behavior optional but
    # keep it simple: close to range).
    for j in live_s:
        bio_positions = [(m_pos[i], "m") for i in live_m] + \
                         [(mm_pos[i], "mm") for i in live_mm]
        if not bio_positions:
            break
        dists = [np.linalg.norm(p - s_pos[j]) for p, _ in bio_positions]
        ki = int(np.argmin(dists))
        target_pos = bio_positions[ki][0]
        r = target_pos - s_pos[j]
        d = float(np.linalg.norm(r))
        if d > STALKER_RANGE:
            s_pos[j] = s_pos[j] + (r / max(d, 0.001)) * \
                       min(STALKER_SPEED * dt, d - STALKER_RANGE + 0.5)

    # Bio damages stalkers (stationary units fire). Priority: lowest-HP stalker.
    if live_s:
        target_idx = min(live_s, key=lambda j: s_hp[j])
        for i in live_m:
            if moved_m[i]:
                continue
            d = float(np.linalg.norm(m_pos[i] - s_pos[target_idx]))
            if d <= MARINE_RANGE:
                s_hp[target_idx] -= MARINE_DPS * dt
        for i in live_mm:
            if moved_mm[i]:
                continue
            d = float(np.linalg.norm(mm_pos[i] - s_pos[target_idx]))
            if d <= MARAUDER_RANGE:
                s_hp[target_idx] -= MARAUDER_DPS_VS_ARMORED * dt
        if s_hp[target_idx] <= 0:
            s_hp[target_idx] = 0.0
            s_alive[target_idx] = False

    # Stalkers damage bio. Stochastic target choice across the live bio list
    # to model SC2 stalker target-switching.
    for j in live_s:
        if not s_alive[j]:
            continue
        bio = [("m", i, m_pos[i]) for i in live_m] + \
              [("mm", i, mm_pos[i]) for i in live_mm]
        in_range = [(t, i, p) for (t, i, p)
                    in bio if np.linalg.norm(p - s_pos[j]) <= STALKER_RANGE]
        if not in_range:
            continue
        # Bias: prefer lowest-HP target (SC2 stalker AI heuristic)
        # but with 30% chance pick a random in-range target.
        if rng.random() < 0.7:
            in_range.sort(key=lambda tup: m_hp[tup[1]] if tup[0] == "m"
                          else mm_hp[tup[1]])
            tgt = in_range[0]
        else:
            tgt = in_range[rng.integers(len(in_range))]
        if tgt[0] == "m":
            m_hp[tgt[1]] -= STALKER_DPS * dt
            if m_hp[tgt[1]] < 0:
                m_hp[tgt[1]] = 0.0
        else:
            mm_hp[tgt[1]] -= STALKER_DPS * dt
            if mm_hp[tgt[1]] < 0:
                mm_hp[tgt[1]] = 0.0

    # Build new state
    return dc_replace(
        state,
        marine_positions=m_pos, marine_hps=m_hp,
        marine_weapon_ready=[not moved_m[i] for i in range(n_m)],
        marauder_positions=mm_pos, marauder_hps=mm_hp,
        marauder_weapon_ready=[not moved_mm[i] for i in range(n_mm)],
        stalker_positions=s_pos, stalker_hps=s_hp, stalker_alive=s_alive,
        step=state.step + 1, time=state.time + dt,
    )


# ─── Action sampling ───────────────────────────────────────────

def _enemy_centroid(state):
    live = [j for j in range(state.n_stalkers) if state.stalker_alive[j]]
    if not live:
        return None
    return np.mean([state.stalker_positions[j] for j in live], axis=0)


def _nearest_stalker(state, p):
    live = [(j, state.stalker_positions[j])
            for j in range(state.n_stalkers) if state.stalker_alive[j]]
    if not live:
        return None
    j_best, p_best = min(live, key=lambda tup: np.linalg.norm(p - tup[1]))
    return j_best, p_best


def _sample_marine_action(state, i, mode, rng):
    p = state.marine_positions[i]
    if state.marine_hps[i] <= 0:
        return np.zeros(2)
    near = _nearest_stalker(state, p)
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
    if mode == "focus_left" or mode == "focus_right":
        # Bias toward the picked stalker
        target_j = 0 if mode == "focus_left" else state.n_stalkers - 1
        if not state.stalker_alive[target_j]:
            target_j = next((j for j in range(state.n_stalkers)
                             if state.stalker_alive[j]), 0)
        sp_t = state.stalker_positions[target_j]
        d_t = float(np.linalg.norm(sp_t - p))
        if d_t > MARINE_RANGE - 0.4:
            r = (sp_t - p) / max(d_t, 0.001)
            return r + 0.15 * rng.standard_normal(2)
        return np.zeros(2)
    # Default = independent: heuristic close-then-shoot
    if d > MARINE_RANGE:
        return toward + 0.2 * rng.standard_normal(2)
    return np.zeros(2)


def _sample_marauder_action(state, i, mode, rng):
    p = state.marauder_positions[i]
    if state.marauder_hps[i] <= 0:
        return np.zeros(2)
    near = _nearest_stalker(state, p)
    if near is None:
        return np.zeros(2)
    _, sp = near
    d = float(np.linalg.norm(sp - p))
    if d > MARAUDER_RANGE - 0.2:
        toward = (sp - p) / max(d, 0.001)
        return toward + 0.15 * rng.standard_normal(2)
    return np.zeros(2)


_TEAM_MODES = ["rush", "focus_left", "focus_right", "hold", "indep"]


def _sample_candidate(state, rng) -> Tuple[List[List[np.ndarray]], List[List[np.ndarray]]]:
    """Returns (marine_actions, marauder_actions) where each is a list of
    per-unit lists of length HORIZON."""
    mode = _TEAM_MODES[rng.integers(len(_TEAM_MODES))]
    marine_seq = [[_sample_marine_action(state, i, mode, rng)
                   for _ in range(MPC_HORIZON)]
                  for i in range(state.n_marines)]
    marauder_seq = [[_sample_marauder_action(state, i, mode, rng)
                     for _ in range(MPC_HORIZON)]
                    for i in range(state.n_marauders)]
    return marine_seq, marauder_seq


# ─── MPC select ────────────────────────────────────────────────

def mpc_select_action(state) -> Tuple[List[np.ndarray], Dict[str, float]]:
    """Returns (actions, accumulated_components)."""
    rng = np.random.default_rng()
    n_total = state.n_marines + state.n_marauders
    best_cost = float("inf")
    best_actions: List[np.ndarray] = [np.zeros(2)] * n_total
    best_components: Dict[str, float] = {}

    for _ in range(MPC_N_CANDIDATES):
        marine_seq, marauder_seq = _sample_candidate(state, rng)
        # Multi-scenario rollout (stochastic stalker targeting)
        scenario_costs = []
        scenario_components = None
        for _s in range(MPC_N_SCENARIOS):
            srng = np.random.default_rng(rng.integers(2**32))
            sim = state
            for h in range(MPC_HORIZON):
                m_act = [marine_seq[i][h] for i in range(state.n_marines)]
                mm_act = [marauder_seq[i][h] for i in range(state.n_marauders)]
                sim = _step_forward(sim, m_act, mm_act, MPC_DT, srng)
                if not any(sim.stalker_alive):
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
            # First-step actions for each unit
            best_actions = [marine_seq[i][0] for i in range(state.n_marines)]
            best_actions += [marauder_seq[i][0] for i in range(state.n_marauders)]
            best_components = scenario_components or {}

    return best_actions, best_components
