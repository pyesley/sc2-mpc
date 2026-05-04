"""
Bio-v-stalker cost variant with vision-asymmetry penalty active.

Inherits everything from cost_bio_v_stalker and turns on
W_VISION_ASYMMETRY=3.0. The dispatcher (mining/smpc_dispatcher.py)
attaches state.vision_bad from the python-sc2 visibility map +
enemy unit sight rasterization (mining/obs_vision.py). The cost then
penalizes rollout end-states where bio sits in cells the enemy sees
but we do not.

This is the macro-game counterpart to cost_bio_v7a (which uses
cost_bio.py). The two trees are independent — they consume different
state classes — but the W=3.0 starting weight is shared so weight
sweeps move together.
"""

from cost_bio_v_stalker import compute_cost
import cost_bio_v_stalker

cost_bio_v_stalker.W_VISION_ASYMMETRY = 3.0
