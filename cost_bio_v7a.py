"""
Bio cost — variant v7a: v6a + vision-asymmetry penalty.

Adds W_VISION_ASYMMETRY=3.0 on top of v6a (cohesion + marauder_front +
HOLD-heavy mode mix). When the BioState carries vision grids
(populated either by VISION_TEST=1 in scenario_bio.py or by a real
python-sc2 obs bridge), bio units are penalized for standing in cells
the enemy sees but we do not — the "marines walked past enemy on high
ground" failure mode the user observed.

W_VISION_ASYMMETRY = 3.0 is a starting weight matched roughly to
W_COHESION (5.0) and a touch lighter than W_FOCUS_FIRE (2.5 per
attacker, but it's negated/reward). Eureka iteration target: weight,
threshold buffer (currently strict ==1 mismatch), and possibly a soft
falloff so cells just past the boundary aren't as punitive as deep
into the danger zone.

To run with the synthetic high-ground test grid:
    SC2PATH=/home/pyesley/StarCraftII VISION_TEST=1 \
        COST_MODULE=cost_bio_v7a python scenario_bio.py
"""

import numpy as np
from cost_bio import compute_cost, compute_cost_batch
import cost_bio
import mpc_vectorized_bio
from cost_bio_v1b import _marauder_front_single, _marauder_front_batch

cost_bio.EXTRA_COST_FN = _marauder_front_single
cost_bio.EXTRA_COST_FN_BATCH = _marauder_front_batch
mpc_vectorized_bio.MODE_PROBS = np.array([0.16, 0.16, 0.14, 0.22, 0.32])

cost_bio.W_COHESION = 5.0
cost_bio.W_VISION_ASYMMETRY = 3.0
