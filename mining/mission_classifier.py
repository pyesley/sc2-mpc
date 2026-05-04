"""
Engagement mission inference.

When an engagement opens, classify it into one of:

  FIGHT     — main army-vs-army contact. Trade efficiency matters;
              underperformance vs pre-fight value advantage gets flagged.
  SKIRMISH  — small force probe (1-3 units, far from our main). Covers
              both scouting (info-gathering) and harassment (worker
              kills). The "should win" frame doesn't apply — losing
              the unit is acceptable if intent was to gather info or
              kill workers. Oracle does NOT flag SKIRMISH outcomes.
  DEFEND    — engagement is happening near our main base. Same flag
              logic as FIGHT but the mission tag changes which cost
              variant SMPC will eventually pick.

The heuristic bot today only does whole-army a-moves, so almost every
engagement classifies as FIGHT or DEFEND. The hooks are in place for
phase 2 when the macro starts dispatching reaper scouts, drops, etc.
"""

from __future__ import annotations

from typing import List, Tuple

from .engagement_logger import UnitSnapshot


HOME_RADIUS = 30.0          # contact within this of our main = DEFEND
SKIRMISH_MAX_COUNT = 4      # ≤ this many units far from home = small-force probe


def classify_mission(my_units: List[UnitSnapshot],
                     enemy_units: List[UnitSnapshot],
                     contact_center: Tuple[float, float],
                     our_main: Tuple[float, float]) -> str:
    cx, cy = contact_center
    mx, my_ = our_main
    home_dist = ((cx - mx) ** 2 + (cy - my_) ** 2) ** 0.5

    if home_dist < HOME_RADIUS:
        return "DEFEND"

    # Small-force criterion: a 1-medivac-3-marauder drop or a 2-reaper
    # raid both count as 4 or fewer units. Resource value is NOT used —
    # an expensive but small force (e.g. 1 banshee) is still a probe.
    if len(my_units) <= SKIRMISH_MAX_COUNT:
        return "SKIRMISH"

    return "FIGHT"
