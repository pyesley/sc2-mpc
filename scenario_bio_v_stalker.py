"""
Training scenario: 5 Marines + 1 Marauder vs 2 Stalkers.

Distilled from battle #029 in mining/BATTLE_LIBRARY.md (1.49× pre-fight
advantage, lost 5.4× fair-trade in 8s). The mining-extracted spawn
played as a clean WIN under a-move on Flat32 because the units
re-clumped before contact. This scenario instead forces the harder
problem the source game presented: marines start OUT of range
(stalkers at distance ~16) and must close while taking fire. Marauder
range 6 = stalker range 6, so the marauder can engage from the line
while marines cross the kill zone.

Optimal micro:
  1. Marauder advances to range 6, attacks first.
  2. Marines close to range 5 fast — straight-line, no spreading,
     focus fire on one stalker (kill order doesn't matter, both
     stalkers same threat).
  3. Don't let marines get caught at d ∈ (5, 6] — that's the kill zone
     where stalker outranges marine.

Cost variants in cost_bio_v_stalker.py override module-level weights;
mpc/sim live in mpc_bio_v_stalker.py.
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

COST_MODULE_NAME = os.environ.get("COST_MODULE", "cost_bio_v_stalker")
_cost_mod = importlib.import_module(COST_MODULE_NAME)
compute_cost = _cost_mod.compute_cost


N_MARINES = int(os.environ.get("BVS_N_MARINES", 1))
N_MARAUDERS = int(os.environ.get("BVS_N_MARAUDERS", 1))
N_STALKERS = int(os.environ.get("BVS_N_STALKERS", 1))

MARINE_RANGE = 5.0
MARAUDER_RANGE = 6.0
STALKER_RANGE = 6.0

MAP_CENTER = Point2((32, 32))
TIME_LIMIT = 30.0


@dataclass
class StateBVS:
    marine_positions: List[np.ndarray]
    marine_hps: List[float]
    marine_weapon_ready: List[bool]
    marauder_positions: List[np.ndarray]
    marauder_hps: List[float]
    marauder_weapon_ready: List[bool]
    stalker_positions: List[np.ndarray]
    stalker_hps: List[float]      # hp + shield combined
    stalker_alive: List[bool]
    n_marines: int
    n_marauders: int
    n_stalkers: int
    step: int
    time: float
    # Optional vision-asymmetry context. When `vision_bad` is populated
    # (HxW bool, True = enemy_vision & ~us_vision), cost variants may
    # penalize bio in those cells. dataclasses.replace() in the MPC
    # rollout preserves these across timesteps. Defaults None → the
    # vision_asymmetry cost component is zero.
    vision_bad: Optional[np.ndarray] = None
    vision_origin: Optional[np.ndarray] = None
    vision_cell_size: float = 1.0


class BotBVS(BotAI):
    def __init__(self):
        super().__init__()
        self.scenario_started = False
        self.setup_done = False
        self.marine_tags: List[int] = []
        self.marauder_tags: List[int] = []
        self.stalker_tags: List[int] = []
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
            stalkers = self.enemy_units(UnitTypeId.STALKER)
            ready = (marines.amount >= N_MARINES
                     and marauders.amount >= N_MARAUDERS
                     and stalkers.amount >= N_STALKERS)
            if ready:
                self.marine_tags = [u.tag for u in marines][:N_MARINES]
                self.marauder_tags = [u.tag for u in marauders][:N_MARAUDERS]
                self.stalker_tags = [u.tag for u in stalkers][:N_STALKERS]
                self.setup_done = True
                print(f"BVS scenario ready: {N_MARINES}M+{N_MARAUDERS}MM "
                      f"vs {N_STALKERS}S")
            return

        def _resolve(tags, container):
            return [container.find_by_tag(t) for t in tags]

        marines = _resolve(self.marine_tags, self.units)
        marauders = _resolve(self.marauder_tags, self.units)
        stalkers = _resolve(self.stalker_tags, self.enemy_units)

        n_bio_alive = sum(1 for u in marines + marauders if u is not None)
        n_e_alive = sum(1 for u in stalkers if u is not None)

        if n_bio_alive == 0:
            self.end_game("LOSS", "All bio dead")
            return
        if n_e_alive == 0:
            self.end_game("WIN", "All stalkers killed")
            return
        if self.time > TIME_LIMIT:
            self.end_game("TIMEOUT",
                          f"{n_bio_alive} bio vs {n_e_alive} stalkers")
            return

        def _pos(u, default=(999.0, 999.0)):
            return np.array([u.position.x, u.position.y]) if u else np.array(default)

        marine_positions = [_pos(u) for u in marines]
        marine_hps = [u.health if u else 0.0 for u in marines]
        marine_ready = [(u.weapon_cooldown == 0) if u else False for u in marines]
        marauder_positions = [_pos(u) for u in marauders]
        marauder_hps = [u.health if u else 0.0 for u in marauders]
        marauder_ready = [(u.weapon_cooldown == 0) if u else False for u in marauders]
        stalker_positions = [_pos(u) for u in stalkers]
        stalker_hps = [(u.health + u.shield) if u else 0.0 for u in stalkers]
        stalker_alive = [u is not None for u in stalkers]

        state = StateBVS(
            marine_positions=marine_positions, marine_hps=marine_hps,
            marine_weapon_ready=marine_ready,
            marauder_positions=marauder_positions, marauder_hps=marauder_hps,
            marauder_weapon_ready=marauder_ready,
            stalker_positions=stalker_positions, stalker_hps=stalker_hps,
            stalker_alive=stalker_alive,
            n_marines=N_MARINES, n_marauders=N_MARAUDERS,
            n_stalkers=N_STALKERS,
            step=self.step_count, time=self.time,
        )
        self.step_count += 1

        baseline = os.environ.get("BVS_BASELINE", "0")
        if baseline == "1":
            # True a-move-to-position baseline (no focus-fire micro).
            # Each unit attack-moves to the centroid of stalkers; SC2
            # picks targets organically. This mimics what the heuristic
            # mining bot does in the real game.
            live_stalkers_pos = [u.position for u in stalkers if u is not None]
            if live_stalkers_pos:
                cx = sum(p.x for p in live_stalkers_pos) / len(live_stalkers_pos)
                cy = sum(p.y for p in live_stalkers_pos) / len(live_stalkers_pos)
                tgt_pos = Point2((cx, cy))
                for u in marines + marauders:
                    if u is not None:
                        u.attack(tgt_pos)
            actions = [np.zeros(2)] * (N_MARINES + N_MARAUDERS)
            components = {}
            # Skip the second action-execution pass below.
            self._suppress_action_loop = True
        else:
            from mpc_bio_v_stalker import mpc_select_action
            actions, components = mpc_select_action(state)
            for k, v in components.items():
                self.total_components[k] = self.total_components.get(k, 0.0) + v
            self._suppress_action_loop = False

        live_stalkers = [u for u in stalkers if u is not None]
        priority = (min(live_stalkers, key=lambda u: u.health + u.shield)
                    if live_stalkers else None)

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
            ehp = sum(u.health + u.shield for u in live_stalkers)
            mhp = sum(u.health for u in marines + marauders if u is not None)
            print(f"  step {self.step_count:3d} t={self.time:4.1f}s | "
                  f"bio_alive={n_bio_alive}/{N_MARINES + N_MARAUDERS} "
                  f"mhp={mhp:4.0f} | "
                  f"stalkers={n_e_alive}/{N_STALKERS} ehp={ehp:4.0f}")

    async def setup_scenario(self):
        if self.units:
            await self.client.debug_kill_unit(self.units)
        if self.enemy_units:
            await self.client.debug_kill_unit(self.enemy_units)

        c = MAP_CENTER
        # Bio LEFT, stalkers RIGHT, gap ~9 (stalker range 6 + buffer).
        # Tight bio cluster forces them to compete for shooting lanes;
        # stalker range advantage over marines (6 vs 5) is the obstacle.
        for i in range(N_MARINES):
            dx = -4.0 + (i % 3) * 1.0
            dy = -1.0 + (i // 3) * 1.0
            await self.client.debug_create_unit([
                [UnitTypeId.MARINE, 1, Point2((c.x + dx, c.y + dy)), 1],
            ])
        for i in range(N_MARAUDERS):
            await self.client.debug_create_unit([
                [UnitTypeId.MARAUDER, 1,
                 Point2((c.x - 4.5, c.y + 0.5 + 1.0 * i)), 1],
            ])
        for i in range(N_STALKERS):
            await self.client.debug_create_unit([
                [UnitTypeId.STALKER, 1,
                 Point2((c.x + 4.5, c.y - 0.5 + 1.5 * i)), 2],
            ])
        print(f"Spawned: {N_MARINES}M + {N_MARAUDERS}MM vs {N_STALKERS}S "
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
    print(f"BVS scenario [{COST_MODULE_NAME}]: "
          f"{N_MARINES}M+{N_MARAUDERS}MM vs {N_STALKERS}S on Flat32")
    run_game(
        maps.get("Flat32"),
        [
            Bot(Race.Terran, BotBVS()),
            Computer(Race.Protoss, Difficulty.VeryEasy),
        ],
        realtime=False,
    )


if __name__ == "__main__":
    main()
