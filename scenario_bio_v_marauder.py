"""
Training scenario: 1 Marauder + 1 Marine vs 1 enemy Marauder.

Distilled from battle #001 in mining/BATTLE_LIBRARY.md (1.55× pre-fight
advantage, recurring 5× across the Harder/VeryHard mining batch — the
strongest tuning signal we have). Source-game LOSS dealt 0 damage in
4.5s, classic case of the marine stepping into range-6 enemy fire
while unable to fire back at range 5.

Optimal micro:
  1. Our marauder leads — same range as enemy marauder, same dps in
     the marauder-vs-marauder duel (concussive shells armored bonus
     applies BOTH ways).
  2. Marine closes through the kill zone fast and stays at range 5.
  3. Once both ours are in range, focus fire kills enemy marauder in
     ~3 sec while ours bleed but survive.

State uses generic `enemy_*` field names so future single-enemy-type
variants (vs 1 hydra, vs 1 banshee, etc.) can reuse this scaffold.
"""

import os
import sys
import importlib
import numpy as np
from dataclasses import dataclass
from typing import Dict, List, Optional

from sc2 import maps
from sc2.bot_ai import BotAI
from sc2.data import Race, Difficulty
from sc2.ids.unit_typeid import UnitTypeId
from sc2.main import run_game
from sc2.player import Bot, Computer
from sc2.position import Point2

COST_MODULE_NAME = os.environ.get("COST_MODULE", "cost_bio_v_marauder")
_cost_mod = importlib.import_module(COST_MODULE_NAME)
compute_cost = _cost_mod.compute_cost


N_MARINES = int(os.environ.get("BVM_N_MARINES", 1))
N_MARAUDERS = int(os.environ.get("BVM_N_MARAUDERS", 1))
N_ENEMY = int(os.environ.get("BVM_N_ENEMY", 1))

MAP_CENTER = Point2((32, 32))
TIME_LIMIT = 30.0


@dataclass
class StateBVM:
    marine_positions: List[np.ndarray]
    marine_hps: List[float]
    marine_weapon_ready: List[bool]
    marauder_positions: List[np.ndarray]
    marauder_hps: List[float]
    marauder_weapon_ready: List[bool]
    enemy_positions: List[np.ndarray]
    enemy_hps: List[float]
    enemy_alive: List[bool]
    n_marines: int
    n_marauders: int
    n_enemy: int
    step: int
    time: float


class BotBVM(BotAI):
    def __init__(self):
        super().__init__()
        self.scenario_started = False
        self.setup_done = False
        self.marine_tags: List[int] = []
        self.marauder_tags: List[int] = []
        self.enemy_tags: List[int] = []
        self.step_count = 0
        self.total_components: Dict[str, float] = {}
        self.game_over = False

    async def on_step(self, iteration: int):
        if self.game_over:
            return

        if not self.scenario_started:
            await self.setup_scenario()
            self.scenario_started = True
            return

        if not self.setup_done:
            marines = self.units(UnitTypeId.MARINE)
            marauders = self.units(UnitTypeId.MARAUDER)
            enemies = self.enemy_units(UnitTypeId.MARAUDER)
            ready = (marines.amount >= N_MARINES
                     and marauders.amount >= N_MARAUDERS
                     and enemies.amount >= N_ENEMY)
            if ready:
                self.marine_tags = [u.tag for u in marines][:N_MARINES]
                self.marauder_tags = [u.tag for u in marauders][:N_MARAUDERS]
                self.enemy_tags = [u.tag for u in enemies][:N_ENEMY]
                self.setup_done = True
                print(f"BVM scenario ready: {N_MARINES}M+{N_MARAUDERS}MM "
                      f"vs {N_ENEMY} enemy MM")
            return

        def _resolve(tags, container):
            return [container.find_by_tag(t) for t in tags]

        marines = _resolve(self.marine_tags, self.units)
        marauders = _resolve(self.marauder_tags, self.units)
        enemies = _resolve(self.enemy_tags, self.enemy_units)

        n_bio_alive = sum(1 for u in marines + marauders if u is not None)
        n_e_alive = sum(1 for u in enemies if u is not None)

        if n_bio_alive == 0:
            self.end_game("LOSS", "All bio dead")
            return
        if n_e_alive == 0:
            self.end_game("WIN", "All enemies killed")
            return
        if self.time > TIME_LIMIT:
            self.end_game("TIMEOUT",
                          f"{n_bio_alive} bio vs {n_e_alive} enemies")
            return

        def _pos(u, default=(999.0, 999.0)):
            return np.array([u.position.x, u.position.y]) if u else np.array(default)

        marine_positions = [_pos(u) for u in marines]
        marine_hps = [u.health if u else 0.0 for u in marines]
        marine_ready = [(u.weapon_cooldown == 0) if u else False for u in marines]
        marauder_positions = [_pos(u) for u in marauders]
        marauder_hps = [u.health if u else 0.0 for u in marauders]
        marauder_ready = [(u.weapon_cooldown == 0) if u else False for u in marauders]
        enemy_positions = [_pos(u) for u in enemies]
        enemy_hps = [u.health if u else 0.0 for u in enemies]
        enemy_alive = [u is not None for u in enemies]

        state = StateBVM(
            marine_positions=marine_positions, marine_hps=marine_hps,
            marine_weapon_ready=marine_ready,
            marauder_positions=marauder_positions, marauder_hps=marauder_hps,
            marauder_weapon_ready=marauder_ready,
            enemy_positions=enemy_positions, enemy_hps=enemy_hps,
            enemy_alive=enemy_alive,
            n_marines=N_MARINES, n_marauders=N_MARAUDERS, n_enemy=N_ENEMY,
            step=self.step_count, time=self.time,
        )
        self.step_count += 1

        baseline = os.environ.get("BVM_BASELINE", "0")
        if baseline == "1":
            live_enemy_pos = [u.position for u in enemies if u is not None]
            if live_enemy_pos:
                cx = sum(p.x for p in live_enemy_pos) / len(live_enemy_pos)
                cy = sum(p.y for p in live_enemy_pos) / len(live_enemy_pos)
                tgt_pos = Point2((cx, cy))
                for u in marines + marauders:
                    if u is not None:
                        u.attack(tgt_pos)
            actions = [np.zeros(2)] * (N_MARINES + N_MARAUDERS)
            components = {}
            self._suppress_action_loop = True
        else:
            from mpc_bio_v_marauder import mpc_select_action
            actions, components = mpc_select_action(state)
            for k, v in components.items():
                self.total_components[k] = self.total_components.get(k, 0.0) + v
            self._suppress_action_loop = False

        live_enemies = [u for u in enemies if u is not None]
        priority = (min(live_enemies, key=lambda u: u.health)
                    if live_enemies else None)

        if not getattr(self, "_suppress_action_loop", False):
            units_in_order = marines + marauders
            for i, u in enumerate(units_in_order):
                if u is None or i >= len(actions):
                    continue
                a = actions[i]
                if float(np.linalg.norm(a)) > 0.1:
                    tgt = Point2((u.position.x + a[0] * 3,
                                  u.position.y + a[1] * 3))
                    u.move(tgt)
                elif priority is not None:
                    u.attack(priority)

        if self.step_count % 10 == 0:
            ehp = sum(u.health for u in live_enemies)
            mhp = sum(u.health for u in marines + marauders if u is not None)
            print(f"  step {self.step_count:3d} t={self.time:4.1f}s | "
                  f"bio_alive={n_bio_alive}/{N_MARINES + N_MARAUDERS} "
                  f"mhp={mhp:4.0f} | "
                  f"enemy={n_e_alive}/{N_ENEMY} ehp={ehp:4.0f}")

    async def setup_scenario(self):
        if self.units:
            await self.client.debug_kill_unit(self.units)
        if self.enemy_units:
            await self.client.debug_kill_unit(self.enemy_units)

        c = MAP_CENTER
        # Bio LEFT, enemy RIGHT, gap ~9 units (just past mutual range 6).
        for i in range(N_MARINES):
            await self.client.debug_create_unit([
                [UnitTypeId.MARINE, 1,
                 Point2((c.x - 4.0, c.y + 0.5)), 1],
            ])
        for i in range(N_MARAUDERS):
            await self.client.debug_create_unit([
                [UnitTypeId.MARAUDER, 1,
                 Point2((c.x - 4.5, c.y - 0.8)), 1],
            ])
        for i in range(N_ENEMY):
            await self.client.debug_create_unit([
                [UnitTypeId.MARAUDER, 1,
                 Point2((c.x + 4.5, c.y + 0.0 + 1.5 * i)), 2],
            ])
        print(f"Spawned: {N_MARINES}M + {N_MARAUDERS}MM vs {N_ENEMY} MM "
              f"(gap ~9 units)")

    def end_game(self, result: str, reason: str):
        self.game_over = True
        print(f"\n{'='*60}")
        print(f"GAME OVER: {result} — {reason}")
        print(f"Steps: {self.step_count}, Game time: {self.time:.1f}s")
        print("Accumulated cost components:")
        for k, v in sorted(self.total_components.items()):
            print(f"  {k:30s}: {v:10.2f}")
        print(f"{'='*60}\n")

    async def on_end(self, game_result):
        pass


def main():
    print(f"BVM scenario [{COST_MODULE_NAME}]: "
          f"{N_MARINES}M+{N_MARAUDERS}MM vs {N_ENEMY}MM on Flat32")
    run_game(
        maps.get("Flat32"),
        [
            Bot(Race.Terran, BotBVM()),
            Computer(Race.Terran, Difficulty.VeryEasy),
        ],
        realtime=False,
    )


if __name__ == "__main__":
    main()
