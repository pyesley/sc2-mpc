"""
Harass-mission cost: kill workers + find structures, don't die.

Two-objective per the user's spec — each enemy worker killed and each
distinct enemy structure observed earn negative (reward) score.
Survival pressure penalizes hp loss; a hard W_DEATH penalty makes
engaging the marine (range 5) unprofitable. W_AVOID_MARINE keeps the
banshee at range > 5 from the marine; W_REACH_TARGET pulls toward
nearest objective (live SCV or unseen structure) so the banshee
doesn't drift uselessly.

Module-level W_* are the Eureka knobs. Same pattern as the FIGHT
costs.
"""

import numpy as np
from typing import Dict, Tuple


BANSHEE_RANGE = 6.0
BANSHEE_HP_MAX = 140.0
MARINE_RANGE = 5.0
TURRET_RANGE = 7.0


W_WORKER_KILL    = -12.0
W_STRUCT_SEEN    = -6.0
W_HP_LOSS        = 18.0
W_DEATH          = 100.0
W_AVOID_MARINE   = 12.0
W_AVOID_TURRET   = 50.0
MARINE_AVOID_BUFFER = 0.8
TURRET_AVOID_BUFFER = 2.0
W_REACH_TARGET   = 0.4
W_FIRING_RANGE   = -2.5


def compute_cost(state) -> Tuple[float, Dict[str, float]]:
    components: Dict[str, float] = {}

    if not state.banshee_alive:
        components["death"] = W_DEATH
        components["worker_kill"] = W_WORKER_KILL * state.n_scvs_killed
        components["struct_seen"] = W_STRUCT_SEEN * state.n_structures_seen
        return float(sum(components.values())), components

    components["worker_kill"] = W_WORKER_KILL * state.n_scvs_killed
    components["struct_seen"] = W_STRUCT_SEEN * state.n_structures_seen

    components["hp_loss"] = W_HP_LOSS * (1.0 - state.banshee_hp / BANSHEE_HP_MAX)

    # Marine avoidance — quadratic cliff at d < 5.5
    avoid_m = 0.0
    for k, alive in enumerate(state.marine_alive):
        if not alive:
            continue
        d = float(np.linalg.norm(state.banshee_pos - state.marine_positions[k]))
        threat_radius = MARINE_RANGE + MARINE_AVOID_BUFFER
        if d < threat_radius:
            avoid_m += (threat_radius - d) ** 2
    components["avoid_marine"] = W_AVOID_MARINE * avoid_m

    # Turret avoidance — same shape, larger buffer + bigger weight
    avoid_t = 0.0
    for k, alive in enumerate(state.turret_alive):
        if not alive:
            continue
        d = float(np.linalg.norm(state.banshee_pos - state.turret_positions[k]))
        threat_radius = TURRET_RANGE + TURRET_AVOID_BUFFER
        if d < threat_radius:
            avoid_t += (threat_radius - d) ** 2
    components["avoid_turret"] = W_AVOID_TURRET * avoid_t

    # Pick a current target: closest live SCV, else nearest unseen structure.
    live_scv_pos = [state.scv_positions[i] for i, a in enumerate(state.scv_alive) if a]
    unseen_struct = [state.structure_positions[k]
                     for k, s in enumerate(state.structure_seen) if not s]
    target_pos = None
    target_kind = None
    if live_scv_pos:
        target_pos = min(live_scv_pos,
                         key=lambda p: np.linalg.norm(state.banshee_pos - p))
        target_kind = "scv"
    elif unseen_struct:
        target_pos = min(unseen_struct,
                         key=lambda p: np.linalg.norm(state.banshee_pos - p))
        target_kind = "struct"

    if target_pos is not None:
        d = float(np.linalg.norm(state.banshee_pos - target_pos))
        # Reach: encourage proximity to objective (linear).
        components["reach_target"] = W_REACH_TARGET * d
        # Firing range bonus only when target is a SCV (we shoot it).
        if target_kind == "scv" and d <= BANSHEE_RANGE:
            components["firing_range"] = W_FIRING_RANGE
        else:
            components["firing_range"] = 0.0
    else:
        components["reach_target"] = 0.0
        components["firing_range"] = 0.0

    return float(sum(components.values())), components
