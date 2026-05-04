"""
Write extracted engagement records as runnable scenario files.

Output: a `scenario_extracted_<engagement_id>.py` in the target dir
that, when executed, reproduces the recorded composition + spawn
positions on Flat32 with both armies a-moving by default. This file is
the seed for hand-crafting an SMPC + cost variant: copy it to
`scenario_<name>.py`, swap the a-move loop for an MPC call, write the
matching cost. The same translation pattern as scenario_bio.py.
"""

from __future__ import annotations

import os
from typing import List, Tuple

from .engagement_logger import EngagementRecord, UnitSnapshot


SCENARIO_TEMPLATE = '''"""
Extracted engagement: {engagement_id}

Source game: build_order={build_order}, opponent={opponent_race} ({opponent_difficulty}), map={map_name}
Mission classification: {mission}
Engagement composition (start):
  Us:    {our_summary}
  Them:  {enemy_summary}
Outcome in source game: my_lost={my_lost_count}, enemy_lost={enemy_lost_count}, duration={duration:.1f}s

Spawn positions are translated so the engagement centroid lands at
MAP_CENTER on Flat32. By default both sides a-move; replace the
on_step body with an MPC call to test a candidate cost function.
"""

import sys

from sc2 import maps
from sc2.bot_ai import BotAI
from sc2.data import Race, Difficulty
from sc2.ids.unit_typeid import UnitTypeId
from sc2.main import run_game
from sc2.player import Bot, Computer
from sc2.position import Point2

MAP_CENTER = Point2((32, 32))
TIME_LIMIT = 60.0

# (UnitTypeId, count_unused, Point2, player_id) — Player 1 = us, 2 = them.
SPAWN_LIST = [
{spawn_lines}
]


class ExtractedBot(BotAI):
    def __init__(self):
        super().__init__()
        self.scenario_started = False
        self.setup_done = False
        self.step_count = 0
        self.our_tags = []
        self.enemy_tags = []
        self.game_over = False

    async def on_step(self, iteration: int):
        if self.game_over:
            return

        if not self.scenario_started:
            await self._setup()
            self.scenario_started = True
            return

        if not self.setup_done:
            if self.units.amount >= {n_our} and self.enemy_units.amount >= {n_enemy}:
                self.our_tags = [u.tag for u in self.units][:{n_our}]
                self.enemy_tags = [u.tag for u in self.enemy_units][:{n_enemy}]
                self.setup_done = True
                print(f"Extracted scenario ready: "
                      f"{{len(self.our_tags)}} ours vs {{len(self.enemy_tags)}} theirs")
            return

        ours = [self.units.find_by_tag(t) for t in self.our_tags]
        ours = [u for u in ours if u is not None]
        theirs = [self.enemy_units.find_by_tag(t) for t in self.enemy_tags]
        theirs = [u for u in theirs if u is not None]

        if not ours:
            self._end("LOSS", "all our units dead")
            return
        if not theirs:
            self._end("WIN", "all enemies dead")
            return
        if self.time > TIME_LIMIT:
            self._end("TIMEOUT", f"{{len(ours)}} vs {{len(theirs)}} alive")
            return

        # Default behavior: a-move toward enemy centroid. SWAP THIS OUT
        # for an MPC call when iterating a new cost function on this
        # scenario.
        ex = sum(u.position.x for u in theirs) / len(theirs)
        ey = sum(u.position.y for u in theirs) / len(theirs)
        target = Point2((ex, ey))
        for u in ours:
            if u.is_idle or self.step_count % 10 == 0:
                u.attack(target)

        self.step_count += 1

    async def _setup(self):
        if self.units:
            await self.client.debug_kill_unit(self.units)
        if self.enemy_units:
            await self.client.debug_kill_unit(self.enemy_units)
        for type_id, _count, pos, player in SPAWN_LIST:
            await self.client.debug_create_unit([[type_id, 1, pos, player]])

    def _end(self, result: str, reason: str):
        self.game_over = True
        print(f"GAME OVER: {{result}} — {{reason}}")
        print(f"Steps: {{self.step_count}}, Game time: {{self.time:.1f}}s")

    async def on_end(self, game_result):
        pass


def main():
    run_game(
        maps.get("Flat32"),
        [
            Bot(Race.{our_race}, ExtractedBot()),
            Computer(Race.{enemy_race}, Difficulty.VeryEasy),
        ],
        realtime=False,
    )


if __name__ == "__main__":
    main()
'''


# Mapping of unit type names to their python-sc2 race for the
# Bot/Computer race declaration. Used only for the run_game call.
_TERRAN_TYPES = {
    "MARINE", "MARAUDER", "MEDIVAC", "REAPER", "GHOST", "HELLION",
    "HELLIONTANK", "WIDOWMINE", "SIEGETANK", "SIEGETANKSIEGED",
    "CYCLONE", "THOR", "VIKING", "VIKINGFIGHTER", "VIKINGASSAULT",
    "LIBERATOR", "RAVEN", "BANSHEE", "BATTLECRUISER", "SCV",
}
_PROTOSS_TYPES = {
    "PROBE", "ZEALOT", "STALKER", "ADEPT", "SENTRY", "HIGHTEMPLAR",
    "DARKTEMPLAR", "ARCHON", "IMMORTAL", "COLOSSUS", "DISRUPTOR",
    "OBSERVER", "WARPPRISM", "PHOENIX", "VOIDRAY", "ORACLE", "TEMPEST",
    "CARRIER", "MOTHERSHIP",
}
_ZERG_TYPES = {
    "DRONE", "ZERGLING", "BANELING", "ROACH", "RAVAGER", "QUEEN",
    "HYDRALISK", "LURKER", "MUTALISK", "CORRUPTOR", "INFESTOR",
    "VIPER", "SWARMHOST", "ULTRALISK", "BROODLORD", "OVERLORD",
    "OVERSEER",
}


def _race_of(units: List[UnitSnapshot]) -> str:
    counts = {"Terran": 0, "Protoss": 0, "Zerg": 0}
    for u in units:
        n = u.type_name.upper()
        if n in _TERRAN_TYPES:
            counts["Terran"] += 1
        elif n in _PROTOSS_TYPES:
            counts["Protoss"] += 1
        elif n in _ZERG_TYPES:
            counts["Zerg"] += 1
    return max(counts.items(), key=lambda kv: kv[1])[0]


def _summary(units: List[UnitSnapshot]) -> str:
    counts = {}
    for u in units:
        counts[u.type_name] = counts.get(u.type_name, 0) + 1
    return ", ".join(f"{n}×{c}" for n, c in sorted(counts.items()))


def _centroid(units: List[UnitSnapshot]) -> Tuple[float, float]:
    if not units:
        return (0.0, 0.0)
    cx = sum(u.pos[0] for u in units) / len(units)
    cy = sum(u.pos[1] for u in units) / len(units)
    return (cx, cy)


def write_scenario(record: EngagementRecord, out_dir: str) -> str:
    """Write a runnable scenario file. Returns the file path."""
    os.makedirs(out_dir, exist_ok=True)

    all_start = record.start.my_units + record.start.enemy_units
    cx, cy = _centroid(all_start)

    spawn_lines = []
    for u in record.start.my_units:
        x = u.pos[0] - cx + 32.0
        y = u.pos[1] - cy + 32.0
        spawn_lines.append(
            f"    (UnitTypeId.{u.type_name.upper()}, 1, "
            f"Point2(({x:.2f}, {y:.2f})), 1),"
        )
    for u in record.start.enemy_units:
        x = u.pos[0] - cx + 32.0
        y = u.pos[1] - cy + 32.0
        spawn_lines.append(
            f"    (UnitTypeId.{u.type_name.upper()}, 1, "
            f"Point2(({x:.2f}, {y:.2f})), 2),"
        )

    body = SCENARIO_TEMPLATE.format(
        engagement_id=record.engagement_id,
        build_order=record.build_order,
        opponent_race=record.opponent_race,
        opponent_difficulty=record.opponent_difficulty,
        map_name=record.map_name,
        mission=getattr(record, "mission", "FIGHT"),
        our_summary=_summary(record.start.my_units),
        enemy_summary=_summary(record.start.enemy_units),
        my_lost_count=len(record.my_lost_tags),
        enemy_lost_count=len(record.enemy_lost_tags),
        duration=record.duration,
        spawn_lines="\n".join(spawn_lines),
        n_our=len(record.start.my_units),
        n_enemy=len(record.start.enemy_units),
        our_race=_race_of(record.start.my_units),
        enemy_race=_race_of(record.start.enemy_units),
    )

    out_path = os.path.join(
        out_dir, f"scenario_extracted_{record.engagement_id}.py")
    with open(out_path, "w") as f:
        f.write(body)
    return out_path
