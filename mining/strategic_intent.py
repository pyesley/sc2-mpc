"""Strategic layer — emits geographic *intents*.

The macro bot today couples policy decisions ("we're in expand_safely") directly
to hardcoded primitives ("build a bunker at start.towards(map_center, 5)").
Watching micro_hard22_smpc_v5_abc/g017 made the cost of that coupling visible:
the bot built a bunker, but in a corner; placed a Starport, but off the platform;
attacked the enemy, but past invisible Stalkers on high ground.

Splitting into Strategic → Tactical → Execution lets the Strategic layer say
"I want a bunker at the natural's choke" and the Tactical layer (geometry.py)
decide which exact tile that is, without the Strategic layer needing to know
about ramps or pathing grids.

For v1 the Strategic layer is thin — most outputs are derivable from the
existing MacroPolicy phase. The point is to establish the seam so:
  - bunker placement, structure placement, attack pathing all flow through
    Geometry instead of being scattered across macro_bot
  - future intents (wall_natural, deny_high_ground_vision, secure_third) can
    be added without rewriting the LP or the execution layer.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class Intent:
    """A geographic ask. The Strategic layer emits these; the Tactical
    layer (geometry.py) turns them into positions / paths / vision
    checks. The execution layer never sees Intent directly."""
    name: str
    metadata: Dict[str, Any] = field(default_factory=dict)
    # Higher = more important. Tactical layer can drop low-priority
    # intents when resources / time are scarce.
    priority: int = 5


# Canonical intent names. Keep this list short — every intent is a
# new code path in Geometry. Adding one without a corresponding
# Geometry method is a no-op.
INTENT_PLACE_BUNKER     = "place_bunker"
INTENT_WALL_NATURAL     = "wall_natural"
INTENT_WALL_MAIN_RAMP   = "wall_main_ramp"
INTENT_ATTACK_PATH      = "attack_path"
INTENT_DENY_VISION      = "deny_high_ground_vision"
INTENT_SECURE_THIRD     = "secure_third"


class StrategyLayer:
    """Reads policy phase + scouting state, emits intents. Stateless
    across calls — re-derives the full intent set each step."""

    def __init__(self):
        self._last_intents: List[Intent] = []

    def step(self, bot, phase, scouting) -> List[Intent]:
        """Return the active intent list for this game step."""
        intents: List[Intent] = []

        # Static defense — wanted any time we're past the opening and
        # the natural is taken or about to be taken. The Tactical layer
        # decides where exactly the bunker goes (natural choke vs main
        # ramp depending on what's been built).
        if phase.name in ("expand_safely", "marauder_focus", "late_bio",
                           "anti_air"):
            intents.append(Intent(
                name=INTENT_PLACE_BUNKER,
                priority=7,
                metadata={"phase": phase.name},
            ))

        # Wall the main ramp early — Terran's first 3 supply depots +
        # 1 barracks form the canonical wall. We only emit this in the
        # opening; later phases assume the wall is already up.
        if phase.name in ("start", "bio_open"):
            intents.append(Intent(
                name=INTENT_WALL_MAIN_RAMP,
                priority=8,
                metadata={"phase": phase.name},
            ))

        # Vision-gated attack — when committed to attacking, prefer
        # paths where we have or can establish vision. The Tactical
        # layer translates this to "scout first, then commit."
        if getattr(bot, "attack_launched", False):
            intents.append(Intent(
                name=INTENT_ATTACK_PATH,
                priority=9,
                metadata={"phase": phase.name},
            ))

        self._last_intents = intents
        return intents

    def has_intent(self, name: str) -> bool:
        return any(i.name == name for i in self._last_intents)
