"""
Harass training scenario: 1 Banshee vs 6 SCVs + 1 Marine + 4 structures.

This is the first SMPC scenario for SKIRMISH-class missions. The
"win" frame is different from FIGHT scenarios — we don't expect to
kill the entire enemy roster. Mission success is the *information +
economic damage* the banshee deals before retreating or dying.

Two-objective cost (matches user's harass spec):
  1. Kill enemy workers (each SCV killed = score)
  2. Find enemy structures (each distinct structure entering banshee
     sight range = score, additive across the mission)

End conditions:
  WIN     — all SCVs dead OR all 4 structures seen (mission goals
            achieved)
  TIMEOUT — 45 sec, partial-credit by counts
  LOSS    — banshee dies

Banshee mechanics:
  140 HP, 27 dps at range 6 (no bonuses), speed 3.85, sight 10.
  CAN'T be attacked by SCVs (no anti-air). Marine range 5 can hit it.
  Banshee speed 3.85 > marine 2.25 — kite is trivial in clear ground.
"""

import os
import sys
import importlib
import numpy as np
from dataclasses import dataclass
from typing import Dict, List

from sc2 import maps
from sc2.bot_ai import BotAI
from sc2.data import Race, Difficulty
from sc2.ids.unit_typeid import UnitTypeId
from sc2.main import run_game
from sc2.player import Bot, Computer
from sc2.position import Point2

COST_MODULE_NAME = os.environ.get("COST_MODULE", "cost_banshee_harass")
_cost_mod = importlib.import_module(COST_MODULE_NAME)
compute_cost = _cost_mod.compute_cost


N_SCVS = 6
N_MARINES = 3
N_TURRETS = 1
N_STRUCTURES = 4

BANSHEE_SIGHT = 10.0

MAP_CENTER = Point2((32, 32))
TIME_LIMIT = 45.0


@dataclass
class StateBH:
    banshee_pos: np.ndarray
    banshee_hp: float
    banshee_alive: bool
    scv_positions: List[np.ndarray]
    scv_hps: List[float]
    scv_alive: List[bool]
    marine_positions: List[np.ndarray]
    marine_hps: List[float]
    marine_alive: List[bool]
    turret_positions: List[np.ndarray]   # static AA, range 7, dps 39
    turret_alive: List[bool]
    structure_positions: List[np.ndarray]
    structure_seen: List[bool]
    step: int
    time: float

    @property
    def n_scvs_killed(self) -> int:
        return sum(1 for a in self.scv_alive if not a)

    @property
    def n_structures_seen(self) -> int:
        return sum(1 for s in self.structure_seen if s)


class BotBH(BotAI):
    def __init__(self):
        super().__init__()
        self.scenario_started = False
        self.setup_done = False
        self.banshee_tag = 0
        self.scv_tags: List[int] = []
        self.marine_tags: List[int] = []
        self.structure_tags: List[int] = []
        self.structure_positions: List[np.ndarray] = []
        self.structure_seen: List[bool] = []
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
            banshees = self.units(UnitTypeId.BANSHEE)
            scvs = self.enemy_units(UnitTypeId.SCV)
            marines = self.enemy_units(UnitTypeId.MARINE)
            turrets = self.enemy_structures(UnitTypeId.MISSILETURRET)
            non_turret_structs = self.enemy_structures.filter(
                lambda s: s.type_id != UnitTypeId.MISSILETURRET)
            ready = (banshees.amount >= 1 and scvs.amount >= N_SCVS
                     and marines.amount >= N_MARINES
                     and turrets.amount >= N_TURRETS
                     and non_turret_structs.amount >= N_STRUCTURES)
            if ready:
                self.banshee_tag = banshees.first.tag
                self.scv_tags = [u.tag for u in scvs][:N_SCVS]
                self.marine_tags = [u.tag for u in marines][:N_MARINES]
                self.turret_tags = [t.tag for t in turrets][:N_TURRETS]
                self.structure_tags = [s.tag for s in non_turret_structs][:N_STRUCTURES]
                self.structure_positions = [
                    np.array([s.position.x, s.position.y])
                    for s in non_turret_structs[:N_STRUCTURES]
                ]
                self.structure_seen = [False] * N_STRUCTURES
                self.setup_done = True
                print(f"BH scenario ready: 1 Banshee vs "
                      f"{N_SCVS}SCV+{N_MARINES}M+{N_TURRETS}T"
                      f"+{N_STRUCTURES}struct")
            return

        banshee = self.units.find_by_tag(self.banshee_tag)
        scvs = [self.enemy_units.find_by_tag(t) for t in self.scv_tags]
        marines = [self.enemy_units.find_by_tag(t) for t in self.marine_tags]
        turrets = [self.enemy_structures.find_by_tag(t) for t in self.turret_tags]

        # Update structure-seen flags (set TRUE if banshee within sight).
        if banshee is not None:
            bp = np.array([banshee.position.x, banshee.position.y])
            for k, sp in enumerate(self.structure_positions):
                if not self.structure_seen[k]:
                    if np.linalg.norm(bp - sp) <= BANSHEE_SIGHT:
                        self.structure_seen[k] = True

        # Win/lose checks
        if banshee is None:
            self.end_game("LOSS",
                          f"banshee died "
                          f"(killed {sum(1 for s in scvs if s is None)}/{N_SCVS} scvs, "
                          f"saw {sum(self.structure_seen)}/{N_STRUCTURES} structs)")
            return
        n_scvs_killed = sum(1 for s in scvs if s is None)
        n_struct_seen = sum(self.structure_seen)
        if n_scvs_killed >= N_SCVS:
            self.end_game("WIN", f"all {N_SCVS} scvs killed, "
                                  f"{n_struct_seen}/{N_STRUCTURES} structs seen")
            return
        if n_struct_seen >= N_STRUCTURES and n_scvs_killed >= 3:
            self.end_game("WIN", f"all {N_STRUCTURES} structs seen, "
                                  f"{n_scvs_killed}/{N_SCVS} scvs killed")
            return
        if self.time > TIME_LIMIT:
            label = "WIN" if (n_scvs_killed >= 3 or n_struct_seen >= 3) else "TIMEOUT"
            self.end_game(label,
                          f"{n_scvs_killed}/{N_SCVS} scvs killed, "
                          f"{n_struct_seen}/{N_STRUCTURES} structs seen")
            return

        def _pos(u, default=(999.0, 999.0)):
            return np.array([u.position.x, u.position.y]) if u else np.array(default)

        bp = _pos(banshee)
        bhp = banshee.health if banshee else 0.0
        scv_p = [_pos(u) for u in scvs]
        scv_hps = [u.health if u else 0.0 for u in scvs]
        scv_alive = [u is not None for u in scvs]
        m_p = [_pos(u) for u in marines]
        m_hps = [u.health if u else 0.0 for u in marines]
        m_alive = [u is not None for u in marines]
        t_p = [_pos(u) for u in turrets]
        t_alive = [u is not None for u in turrets]

        state = StateBH(
            banshee_pos=bp, banshee_hp=bhp, banshee_alive=True,
            scv_positions=scv_p, scv_hps=scv_hps, scv_alive=scv_alive,
            marine_positions=m_p, marine_hps=m_hps, marine_alive=m_alive,
            turret_positions=t_p, turret_alive=t_alive,
            structure_positions=list(self.structure_positions),
            structure_seen=list(self.structure_seen),
            step=self.step_count, time=self.time,
        )
        self.step_count += 1

        baseline = os.environ.get("BH_BASELINE", "0")
        if baseline == "1":
            # A-move baseline: attack-move toward CC (the first structure).
            tgt_pos = Point2((self.structure_positions[0][0],
                              self.structure_positions[0][1]))
            banshee.attack(tgt_pos)
            components = {}
            self._suppress_action_loop = True
        else:
            from mpc_banshee_harass import mpc_select_action
            action, components = mpc_select_action(state)
            for k, v in components.items():
                self.total_components[k] = self.total_components.get(k, 0.0) + v
            if float(np.linalg.norm(action)) > 0.1:
                # Move command — kite away or chase
                tgt = Point2((banshee.position.x + action[0] * 4,
                              banshee.position.y + action[1] * 4))
                banshee.move(tgt)
            else:
                # Hold + attack lowest-HP visible SCV
                live_scvs = [u for u in scvs if u is not None]
                if live_scvs:
                    target = min(live_scvs, key=lambda u: u.health)
                    banshee.attack(target)
                else:
                    # No more SCVs in sight — head toward unseen structure
                    unseen = [self.structure_positions[k] for k in range(N_STRUCTURES)
                              if not self.structure_seen[k]]
                    if unseen:
                        sp = unseen[0]
                        banshee.move(Point2((float(sp[0]), float(sp[1]))))

        if self.step_count % 10 == 0:
            print(f"  step {self.step_count:3d} t={self.time:4.1f}s "
                  f"| bhp={bhp:3.0f} | scvs_dead={N_SCVS-sum(scv_alive)}"
                  f"/{N_SCVS} | seen={sum(self.structure_seen)}"
                  f"/{N_STRUCTURES}")

    async def setup_scenario(self):
        if self.units:
            await self.client.debug_kill_unit(self.units)
        if self.enemy_units:
            await self.client.debug_kill_unit(self.enemy_units)
        if self.enemy_structures:
            await self.client.debug_kill_unit(self.enemy_structures)

        c = MAP_CENTER
        # Banshee on left
        await self.client.debug_create_unit([
            [UnitTypeId.BANSHEE, 1, Point2((c.x - 12.0, c.y)), 1],
        ])
        # Enemy mineral line on the right with a CC + 3 supply depots
        # arranged loosely so the banshee has to travel to "see" them.
        struct_offsets = [
            (UnitTypeId.COMMANDCENTER, 8.0, 0.0),
            (UnitTypeId.SUPPLYDEPOT,   12.0, -4.0),
            (UnitTypeId.SUPPLYDEPOT,   12.0,  4.0),
            (UnitTypeId.BARRACKS,      14.0,  0.0),
        ]
        for sid, dx, dy in struct_offsets:
            await self.client.debug_create_unit([
                [sid, 1, Point2((c.x + dx, c.y + dy)), 2],
            ])
        # 6 SCVs clustered near CC
        for i in range(N_SCVS):
            await self.client.debug_create_unit([
                [UnitTypeId.SCV, 1,
                 Point2((c.x + 7.0 + (i % 3) * 0.7,
                         c.y - 1.0 + (i // 3) * 0.7)), 2],
            ])
        # 3 Marines spread around the worker line
        marine_offsets = [(7.5, 1.5), (10.0, -2.0), (10.0, 2.0)]
        for dx, dy in marine_offsets[:N_MARINES]:
            await self.client.debug_create_unit([
                [UnitTypeId.MARINE, 1, Point2((c.x + dx, c.y + dy)), 2],
            ])
        # 1 Missile Turret defending the CC (range 7 anti-air, 39 dps)
        for _ in range(N_TURRETS):
            await self.client.debug_create_unit([
                [UnitTypeId.MISSILETURRET, 1, Point2((c.x + 9.0, c.y + 0.0)), 2],
            ])
        print(f"Spawned: 1 Banshee | {N_SCVS}SCV + {N_MARINES}M + "
              f"{N_TURRETS}T + {N_STRUCTURES}struct")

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
    print(f"BH scenario [{COST_MODULE_NAME}]: 1 Banshee harass on Flat32")
    run_game(
        maps.get("Flat32"),
        [
            Bot(Race.Terran, BotBH()),
            Computer(Race.Terran, Difficulty.VeryEasy),
        ],
        realtime=False,
    )


if __name__ == "__main__":
    main()
