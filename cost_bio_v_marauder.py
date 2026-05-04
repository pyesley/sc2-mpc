"""
Cost function for the 1M+1MM vs 1MM training scenario.

Mirror of cost_bio_v_stalker but with marauder-enemy stats. Same
primitives apply because both stalker and marauder have range 6 — the
"marines must close" engagement geometry is identical. Differences:
  - enemy hp_max 125 (no shield)
  - W_KILL_ZONE applies the same: marine stuck at d ∈ (5, 6.5] gets
    shot at without shooting back
  - Enemy concussive deals MORE damage to our marauder than a stalker
    did (17.76 vs 9.7), so survival weight on the marauder matters
    more here. Initial W_BIO_HP_LOSS / W_BIO_DEATH bumped accordingly.
"""

import numpy as np
from typing import Dict, Tuple

from cost_primitives import (engage_marine_vs_stalker,
                              engage_marauder_vs_stalker)


MARINE_RANGE = 5.0
MARAUDER_RANGE = 6.0
MARAUDER_HP_MAX = 125.0
MARINE_HP_MAX = 45.0
ENEMY_HP_MAX = 125.0   # enemy is marauder, no shield


W_ENEMY_HP      = 12.0
W_WIN_BONUS     = -25.0
W_BIO_HP_LOSS   = 12.0
W_BIO_DEATH     = 25.0     # tiny composition — each death is half the army
W_MARINE_ENGAGE = 4.0
W_MARAUDER_ENGAGE = 4.0
W_FOCUS_FIRE    = -3.5
W_KILL_ZONE     = 8.0
W_COHESION      = 1.5
COHESION_THRESHOLD = 4.0


def compute_cost(state) -> Tuple[float, Dict[str, float]]:
    components: Dict[str, float] = {}
    n_m, n_mm, n_e = state.n_marines, state.n_marauders, state.n_enemy
    live_m = [i for i in range(n_m) if state.marine_hps[i] > 0]
    live_mm = [i for i in range(n_mm) if state.marauder_hps[i] > 0]
    live_e = [j for j in range(n_e) if state.enemy_alive[j]]

    if not live_e:
        components["enemy_hp"] = W_WIN_BONUS
    else:
        total_e_hp = sum(state.enemy_hps[j] for j in live_e)
        components["enemy_hp"] = W_ENEMY_HP * (total_e_hp / (n_e * ENEMY_HP_MAX))

    if not live_m and not live_mm:
        components["bio_survival"] = 100.0
    else:
        m_hp = sum(state.marine_hps[i] for i in live_m)
        mm_hp = sum(state.marauder_hps[i] for i in live_mm)
        max_hp_total = n_m * MARINE_HP_MAX + n_mm * MARAUDER_HP_MAX
        hp_loss_frac = 1.0 - (m_hp + mm_hp) / max_hp_total
        n_dead = (n_m - len(live_m)) + (n_mm - len(live_mm))
        components["bio_survival"] = (W_BIO_HP_LOSS * hp_loss_frac
                                       + W_BIO_DEATH * n_dead)

    if not live_e or (not live_m and not live_mm):
        for k in ("marine_engage", "marauder_engage", "focus_fire",
                  "kill_zone", "cohesion"):
            components[k] = 0.0
        return float(sum(components.values())), components

    d_m_e = np.array([[np.linalg.norm(state.marine_positions[i]
                                       - state.enemy_positions[j])
                       for j in live_e] for i in live_m]) \
            if live_m else np.zeros((0, len(live_e)))
    d_mm_e = np.array([[np.linalg.norm(state.marauder_positions[i]
                                        - state.enemy_positions[j])
                        for j in live_e] for i in live_mm]) \
             if live_mm else np.zeros((0, len(live_e)))

    if d_m_e.size > 0:
        d_min_per_marine = d_m_e.min(axis=1)
        # Same primitive as stalker variant — "must close, no kite" —
        # works for any range-6 enemy that outranges the marine.
        components["marine_engage"] = float(W_MARINE_ENGAGE *
            engage_marine_vs_stalker(d_min_per_marine).sum())
    else:
        components["marine_engage"] = 0.0

    if d_mm_e.size > 0:
        d_min_per_mm = d_mm_e.min(axis=1)
        components["marauder_engage"] = float(W_MARAUDER_ENGAGE *
            engage_marauder_vs_stalker(d_min_per_mm).sum())
    else:
        components["marauder_engage"] = 0.0

    weakest = min(live_e, key=lambda j: state.enemy_hps[j])
    weakest_pos = state.enemy_positions[weakest]
    n_in_range = 0
    for i in live_m:
        if np.linalg.norm(state.marine_positions[i] - weakest_pos) <= MARINE_RANGE:
            n_in_range += 1
    for i in live_mm:
        if np.linalg.norm(state.marauder_positions[i] - weakest_pos) <= MARAUDER_RANGE:
            n_in_range += 1
    components["focus_fire"] = W_FOCUS_FIRE * n_in_range

    if d_m_e.size > 0:
        d_min_per_marine = d_m_e.min(axis=1)
        in_zone = ((d_min_per_marine > MARINE_RANGE)
                   & (d_min_per_marine <= MARINE_RANGE + 1.5))
        components["kill_zone"] = float(W_KILL_ZONE * in_zone.sum())
    else:
        components["kill_zone"] = 0.0

    bio_pos = ([state.marine_positions[i] for i in live_m]
               + [state.marauder_positions[i] for i in live_mm])
    if len(bio_pos) >= 2:
        max_pair = 0.0
        for a in range(len(bio_pos)):
            for b in range(a + 1, len(bio_pos)):
                dab = np.linalg.norm(bio_pos[a] - bio_pos[b])
                if dab > max_pair:
                    max_pair = dab
        if max_pair > COHESION_THRESHOLD:
            components["cohesion"] = float(W_COHESION
                                            * (max_pair - COHESION_THRESHOLD))
        else:
            components["cohesion"] = 0.0
    else:
        components["cohesion"] = 0.0

    return float(sum(components.values())), components
