"""
Cost function for the 5M+1MM vs 2S training scenario.

  - stalker_hp_drive    drive damage onto stalkers
  - bio_survival        survival pressure (HP loss + per-death)
  - marine_engage       marines must close to MARINE_RANGE (5)
  - marauder_engage     marauder holds at MARAUDER_RANGE (6) edge
  - focus_fire          reward concentrated DPS on weakest stalker
  - kill_zone_avoid     penalize marines stuck in d ∈ (5.0, 6.0]
                        (stalker outranges marine — get out of there)
  - bio_cohesion        stay together so neither side can isolate one unit

Module-level W_* weights are the Eureka knobs. Override them in
cost_bio_v_stalker_v1a.py / _v1b.py / etc. via `from cost_bio_v_stalker
import compute_cost; W_MARINE_ENGAGE = 12.0; ...` then re-export
compute_cost referencing those names. Or just edit weights here and
diff via the eureka harness.
"""

import os
import numpy as np
from typing import Dict, Tuple

from cost_primitives import (engage_marine_vs_stalker,
                              engage_marauder_vs_stalker)


# Game constants
MARINE_RANGE = 5.0
MARAUDER_RANGE = 6.0
STALKER_HP_MAX = 160.0
MARINE_HP_MAX = 45.0
MARAUDER_HP_MAX = 125.0


# ─── Tunable weights (the Eureka knobs) ────────────────────────
W_STALKER_HP    = 12.0
W_WIN_BONUS     = -20.0
W_BIO_HP_LOSS   = 8.0
W_BIO_DEATH     = 18.0      # per dead bio unit
W_MARINE_ENGAGE = 4.0
W_MARAUDER_ENGAGE = 4.0
W_FOCUS_FIRE    = -3.0      # negative = reward
W_KILL_ZONE     = 6.0
W_COHESION      = 2.0
COHESION_THRESHOLD = 5.0    # max pairwise bio dist before penalty
# Penalty per alive bio standing at the rollout end-state in a cell
# the enemy sees but we don't (state.vision_bad). Default 0 keeps
# existing variants unchanged. The dispatcher attaches the vision grid
# (mining/obs_vision.py); variants can turn the weight on either by
# importing cost_bio_v_stalker_vision (sets 3.0) OR by setting the env
# var W_VISION_ASYMMETRY at runtime — useful when the macro game hard-
# codes cost_bio_v_stalker via the registry.
W_VISION_ASYMMETRY = float(os.environ.get("W_VISION_ASYMMETRY", "0.0"))


def compute_cost(state) -> Tuple[float, Dict[str, float]]:
    components: Dict[str, float] = {}
    n_m, n_mm, n_s = state.n_marines, state.n_marauders, state.n_stalkers
    live_m = [i for i in range(n_m) if state.marine_hps[i] > 0]
    live_mm = [i for i in range(n_mm) if state.marauder_hps[i] > 0]
    live_s = [j for j in range(n_s) if state.stalker_alive[j]]

    # ── 1. Stalker HP drive / win bonus ──
    if not live_s:
        components["stalker_hp"] = W_WIN_BONUS
    else:
        total_s_hp = sum(state.stalker_hps[j] for j in live_s)
        components["stalker_hp"] = W_STALKER_HP * (
            total_s_hp / (n_s * STALKER_HP_MAX))

    # ── 2. Bio survival ──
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

    # Bail early if combat is over
    if not live_s or (not live_m and not live_mm):
        for k in ("marine_engage", "marauder_engage", "focus_fire",
                  "kill_zone", "cohesion"):
            components[k] = 0.0
        return float(sum(components.values())), components

    # Distances from each bio unit to each stalker
    d_m_s = np.array([[np.linalg.norm(state.marine_positions[i]
                                       - state.stalker_positions[j])
                       for j in live_s] for i in live_m]) \
            if live_m else np.zeros((0, len(live_s)))
    d_mm_s = np.array([[np.linalg.norm(state.marauder_positions[i]
                                        - state.stalker_positions[j])
                        for j in live_s] for i in live_mm]) \
             if live_mm else np.zeros((0, len(live_s)))

    # ── 3. Marine engage cost (close to MARINE_RANGE) ──
    if d_m_s.size > 0:
        # min over stalkers per marine
        d_min_per_marine = d_m_s.min(axis=1)
        components["marine_engage"] = float(W_MARINE_ENGAGE *
            engage_marine_vs_stalker(d_min_per_marine).sum())
    else:
        components["marine_engage"] = 0.0

    # ── 4. Marauder engage (hold at edge of MARAUDER_RANGE) ──
    if d_mm_s.size > 0:
        d_min_per_mm = d_mm_s.min(axis=1)
        components["marauder_engage"] = float(W_MARAUDER_ENGAGE *
            engage_marauder_vs_stalker(d_min_per_mm).sum())
    else:
        components["marauder_engage"] = 0.0

    # ── 5. Focus fire bonus ──
    weakest = min(live_s, key=lambda j: state.stalker_hps[j])
    weakest_pos = state.stalker_positions[weakest]
    n_in_range = 0
    for i in live_m:
        if np.linalg.norm(state.marine_positions[i] - weakest_pos) <= MARINE_RANGE:
            n_in_range += 1
    for i in live_mm:
        if np.linalg.norm(state.marauder_positions[i] - weakest_pos) <= MARAUDER_RANGE:
            n_in_range += 1
    components["focus_fire"] = W_FOCUS_FIRE * n_in_range

    # ── 6. Kill zone avoid (marines at d ∈ (5, 6]) ──
    if d_m_s.size > 0:
        # Take min distance per marine. If 5 < d <= 6, marine is in
        # stalker-shoots-marine-can't-fire-back zone. Penalize.
        d_min_per_marine = d_m_s.min(axis=1)
        in_zone = ((d_min_per_marine > MARINE_RANGE)
                   & (d_min_per_marine <= MARINE_RANGE + 1.5))
        components["kill_zone"] = float(W_KILL_ZONE * in_zone.sum())
    else:
        components["kill_zone"] = 0.0

    # ── 7. Bio cohesion ──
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

    # ── 8. Vision asymmetry (rollout end-state only) ──
    bad = getattr(state, "vision_bad", None)
    origin = getattr(state, "vision_origin", None)
    if W_VISION_ASYMMETRY > 0.0 and bad is not None and origin is not None:
        cell = float(getattr(state, "vision_cell_size", 1.0))
        H, W = bad.shape
        n_in_bad = 0
        for p in bio_pos:
            cx = int(np.floor((p[0] - origin[0]) / cell))
            cy = int(np.floor((p[1] - origin[1]) / cell))
            if 0 <= cy < H and 0 <= cx < W and bad[cy, cx]:
                n_in_bad += 1
        components["vision_asymmetry"] = W_VISION_ASYMMETRY * n_in_bad
    else:
        components["vision_asymmetry"] = 0.0

    return float(sum(components.values())), components
