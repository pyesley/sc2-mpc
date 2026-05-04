"""
The heuristic scenario-mining bot.

Runs a chosen build order, attacks when the army hits a count threshold,
and lets the engagement logger snapshot every fight. After the game
ends, runs the oracle on each engagement and dumps a runnable scenario
file for any flagged "should-have-won" loss.

Stdout is structured for the run_selfplay harness:
  GAME RESULT: <WIN|LOSS|TIE> — <build> vs Computer(<diff>)
  ENGAGEMENT: <id> | my=<summary> vs en=<summary> | <verdict_reason>
  FLAGGED_SCENARIO: <path>
"""

from __future__ import annotations

import os
import time
from collections import Counter
from typing import List, Optional

from sc2.bot_ai import BotAI
from sc2.data import Result
from sc2.position import Point2
from sc2.unit import Unit

from .build_orders import get_build_order, BUILD_ORDERS
from .engagement_logger import EngagementLogger, UnitSnapshot
from . import oracle
from . import scenario_dump


def _summary(units: List[UnitSnapshot]) -> str:
    counts = Counter(u.type_name for u in units)
    return ",".join(f"{n}×{c}" for n, c in sorted(counts.items()))


class MiningBot(BotAI):
    def __init__(self,
                 build_name: str,
                 opponent_race: str,
                 opponent_difficulty: str,
                 map_name: str,
                 log_dir: str,
                 extracted_dir: str,
                 attack_count: Optional[int] = None,
                 game_id: str = ""):
        super().__init__()
        self.build_order = get_build_order(build_name)
        self.build_name = build_name
        self.opponent_race = opponent_race
        self.opponent_difficulty = opponent_difficulty
        self.map_name = map_name
        self.log_dir = log_dir
        self.extracted_dir = extracted_dir
        self.attack_count = attack_count if attack_count is not None \
            else self.build_order.attack_army_supply
        self.game_id = game_id or f"{int(time.time())}_{os.getpid()}"

        os.makedirs(log_dir, exist_ok=True)
        log_path = os.path.join(
            log_dir,
            f"engagements_{build_name}_{opponent_difficulty}_{self.game_id}.jsonl",
        )
        self.logger = EngagementLogger(
            log_path=log_path,
            build_order=build_name,
            opponent_race=opponent_race,
            opponent_difficulty=opponent_difficulty,
            map_name=map_name,
        )
        self.attack_launched = False
        self.attack_target: Optional[Point2] = None
        self.last_print_step = 0

    async def on_step(self, iteration: int):
        if iteration == 0:
            print(f"GAME START: build={self.build_name} "
                  f"opponent={self.opponent_race}({self.opponent_difficulty}) "
                  f"map={self.map_name}")
            self.attack_target = self.enemy_start_locations[0]

        await self.build_order.step(self)

        my_army = self.build_order.army_units(self)
        self.logger.step(self, my_army)

        if not self.attack_launched and my_army.amount >= self.attack_count:
            self.attack_launched = True
            print(f"ATTACK LAUNCHED at step {iteration} "
                  f"with {my_army.amount} army units")

        if self.attack_launched and my_army.exists:
            for u in my_army.idle:
                u.attack(self.attack_target)
            # Light periodic re-issue: if a unit got distracted, push it on.
            if iteration % 100 == 0:
                for u in my_army:
                    if u.distance_to(self.attack_target) > 8:
                        u.attack(self.attack_target)

        # Harass dispatch: send each idle harass unit (e.g. banshee)
        # solo to the enemy main as soon as it's produced. They never
        # join the main army; they live or die on their own. The
        # mission_classifier will tag their engagements as SKIRMISH
        # because they are 1-unit and far from our home.
        for hu in self.build_order.harass_units(self):
            if hu.is_idle:
                hu.attack(self.enemy_start_locations[0])

        if iteration - self.last_print_step >= 200:
            self.last_print_step = iteration
            print(f"  step={iteration} t={self.time:5.1f}s "
                  f"workers={self.workers.amount} army={my_army.amount} "
                  f"supply={self.supply_used}/{self.supply_cap}")

    async def on_end(self, game_result):
        self.logger.finalize_game(self)

        if game_result == Result.Victory:
            outcome = "WIN"
        elif game_result == Result.Defeat:
            outcome = "LOSS"
        else:
            outcome = "TIE"
        print(f"GAME RESULT: {outcome} — {self.build_name} vs "
              f"Computer({self.opponent_difficulty})")
        print(f"  total_engagements={len(self.logger.records)} "
              f"final_time={self.time:.1f}s")

        n_flagged = 0
        for rec in self.logger.records:
            verdict = oracle.evaluate(rec)
            mine_str = _summary(rec.start.my_units)
            enemy_str = _summary(rec.start.enemy_units)
            print(f"ENGAGEMENT: {rec.engagement_id} | "
                  f"my=[{mine_str}] vs en=[{enemy_str}] | "
                  f"{verdict.reason}")
            if verdict.flagged:
                n_flagged += 1
                try:
                    path = scenario_dump.write_scenario(rec, self.extracted_dir)
                    print(f"FLAGGED_SCENARIO: {path}")
                except Exception as e:
                    print(f"FLAGGED_SCENARIO: ERROR {e}")
        print(f"FLAGGED_TOTAL: {n_flagged}")
