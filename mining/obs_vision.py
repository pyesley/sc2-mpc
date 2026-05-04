"""
Build vision context grids from a python-sc2 BotAI observation.

The vision-asymmetry cost (in cost_bio.py and the per-variant cost
modules that opt in) needs two HxW boolean grids:

  us_vision    — cells we currently see (visible, not fogged)
  enemy_vision — cells the enemy can see (approximated from enemy
                  unit positions × sight ranges)

Their AND-NOT (`enemy_vision & ~us_vision`) is the "bad" mask: cells
where the enemy would see us if we moved there but we can't see the
enemy from where we are. Walking into such cells is the failure mode
the user observed in the macro game (marines walked past hidden enemy
on high ground).

Approximations / known limitations:
  - enemy sight is rasterized as a flat circle of radius `sight_range`.
    True SC2 vision is occluded by cliffs and obstacles; we ignore that
    here. The mask therefore over-estimates enemy vision near high
    ground, which is conservative for the "don't walk past them" goal.
  - Only currently-observed enemy units contribute. Unscouted enemies
    on high ground produce no warning. (Combine with a memory layer
    later if needed.)
  - Map origin assumed (0, 0) and cell_size=1.0 — matches the python-sc2
    Pixelmap convention.
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from sc2.bot_ai import BotAI


def build_vision_ctx(bot: BotAI) -> Optional[dict]:
    """Return {'bad', 'origin', 'cell_size'} or None if obs not ready.

    'bad' is HxW bool — True = cell is a "they-see-we-don't" trap.
    """
    vis = getattr(bot.state, "visibility", None)
    if vis is None:
        return None
    try:
        us = np.asarray(vis.data_numpy, dtype=np.int32) >= 2
    except Exception:
        return None
    if us.size == 0:
        return None

    H, W = us.shape
    yy, xx = np.ogrid[:H, :W]
    enemy = np.zeros((H, W), dtype=bool)

    # Both visible enemy units and enemy structures provide vision.
    sources = list(bot.enemy_units) + list(bot.enemy_structures)
    for u in sources:
        try:
            cx = int(u.position.x)
            cy = int(u.position.y)
            r = float(u.sight_range)
        except Exception:
            continue
        if r <= 0.0:
            continue
        # Bound box around (cy, cx) to avoid scanning the full map per unit.
        r_int = int(np.ceil(r)) + 1
        y_lo = max(0, cy - r_int)
        y_hi = min(H, cy + r_int + 1)
        x_lo = max(0, cx - r_int)
        x_hi = min(W, cx + r_int + 1)
        if y_lo >= y_hi or x_lo >= x_hi:
            continue
        sub_yy = yy[y_lo:y_hi]
        sub_xx = xx[:, x_lo:x_hi]
        d2 = (sub_yy - cy) ** 2 + (sub_xx - cx) ** 2
        enemy[y_lo:y_hi, x_lo:x_hi] |= d2 <= r * r

    bad = enemy & ~us
    return {
        "bad": bad,
        "origin": np.array([0.0, 0.0], dtype=np.float64),
        "cell_size": 1.0,
        # Carry the raw grids for callers that may want them (e.g. for
        # populating per-state us_vision / enemy_vision fields).
        "us": us,
        "enemy": enemy,
    }
