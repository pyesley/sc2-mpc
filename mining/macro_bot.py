"""
MacroBot — replaces MiningBot's fixed BuildOrder with the strategic
stack: ScoutingTracker → MacroPolicy → EconomyLP → action execution.

The combat layer (engagement_logger, SMPC dispatch via SMPC_REGISTRY)
is reused unchanged. Banshees follow the harass-mission dispatch
pattern from `mining/build_orders.py::BuildOrder.harass_units`.

Every game step:
  1. ScoutingTracker.update()  — observe enemy units / structures
  2. MacroPolicy.step()        — pick / advance current build phase
  3. (every ~3 game sec) EconomyLP.solve() — get production plan
  4. Execute training / building actions from the plan
  5. Engagement logger + harass dispatch (unchanged)

LP solve is throttled to 3 game-seconds because the plan is in absolute
counts ("train 5 marines this horizon"), not "now-only". Re-solving
every step would be redundant compute.
"""

from __future__ import annotations

import os
import time
from collections import Counter
from typing import Dict, List, Optional

from sc2.bot_ai import BotAI
from sc2.data import Result
from sc2.ids.ability_id import AbilityId
from sc2.ids.unit_typeid import UnitTypeId
from sc2.ids.upgrade_id import UpgradeId
from sc2.position import Point2

from .economy_lp import EconomyState, EconomyDecision, solve_economy
from .engagement_logger import EngagementLogger, UnitSnapshot
from .macro_policy import MacroPolicy, Phase, PHASES
from .scouting import ScoutingTracker
from .smpc_dispatcher import SMPCDispatcher
from . import oracle, scenario_dump


def _summary(units: List[UnitSnapshot]) -> str:
    counts = Counter(u.type_name for u in units)
    return ",".join(f"{n}×{c}" for n, c in sorted(counts.items()))


class MacroBot(BotAI):
    def __init__(self,
                 opponent_race: str,
                 opponent_difficulty: str,
                 map_name: str,
                 log_dir: str,
                 extracted_dir: str,
                 game_id: str = ""):
        super().__init__()
        self.opponent_race = opponent_race
        self.opponent_difficulty = opponent_difficulty
        self.map_name = map_name
        self.log_dir = log_dir
        self.extracted_dir = extracted_dir
        self.game_id = game_id or f"{int(time.time())}_{os.getpid()}"

        self.scouting = ScoutingTracker()
        self.policy = MacroPolicy()
        self.dispatcher = SMPCDispatcher()
        self.last_lp_solve_time = -10.0
        self.lp_decision: Optional[EconomyDecision] = None
        self.last_distribute_time = -100.0

        os.makedirs(log_dir, exist_ok=True)
        log_path = os.path.join(
            log_dir,
            f"engagements_macro_{opponent_difficulty}_{self.game_id}.jsonl",
        )
        self.logger = EngagementLogger(
            log_path=log_path,
            build_order="macro",
            opponent_race=opponent_race,
            opponent_difficulty=opponent_difficulty,
            map_name=map_name,
        )
        self.attack_launched = False
        self.attack_target: Optional[Point2] = None

    async def on_step(self, iteration: int):
        if iteration == 0:
            print(f"[MACRO] game start; opponent={self.opponent_race}"
                  f"({self.opponent_difficulty}) map={self.map_name}")
            self.attack_target = self.enemy_start_locations[0]

        # Layer 1: Scouting
        self.scouting.update(self)

        # Layer 1: Strategic phase
        phase = self.policy.step(self, self.scouting)

        # Universals (depots lower, OC upgrade, MULE drops, depot trigger)
        await self._universals()

        # Layer 2: re-solve LP every ~3 game-seconds OR if decision is None
        if (self.lp_decision is None
                or self.time - self.last_lp_solve_time >= 3.0):
            await self._solve_and_apply_lp(phase)
            self.last_lp_solve_time = self.time

        # Layer 3: training (each step — uses cached LP plan)
        await self._train_from_plan()

        # Combat: army control + engagement logger + SMPC dispatch
        my_army = self._army_units(phase)
        self.logger.step(self, my_army)

        if (not self.attack_launched
                and my_army.amount >= phase.attack_unit_count):
            self.attack_launched = True
            print(f"[MACRO] ATTACK at t={self.time:.0f}s with "
                  f"{my_army.amount} army units (phase={phase.name})")

        # SMPC dispatch: if a registered cost variant matches the active
        # engagement, the dispatcher overrides a-move for those units.
        smpc_acted_tags: set = set()
        active_engagement = getattr(self.logger, "_active", None)
        if active_engagement is not None:
            try:
                smpc_acted_tags = self.dispatcher.maybe_dispatch(self, active_engagement)
            except Exception as e:
                print(f"[MACRO] SMPC dispatch raised {e}")

        if self.attack_launched and my_army.exists:
            tgt = self._current_attack_target()
            for u in my_army.idle:
                if u.tag in smpc_acted_tags:
                    continue
                u.attack(tgt)
            if iteration % 100 == 0:
                for u in my_army:
                    if u.tag in smpc_acted_tags:
                        continue
                    if u.distance_to(tgt) > 8:
                        u.attack(tgt)

        # Banshee harass dispatch
        for hu in self.units(UnitTypeId.BANSHEE):
            if hu.is_idle:
                hu.attack(self.enemy_start_locations[0])

        # Periodic status print
        if iteration > 0 and iteration % 200 == 0:
            print(f"  step={iteration} t={self.time:5.0f}s "
                  f"phase={self.policy.current_phase_name:14s} "
                  f"workers={self.workers.amount} "
                  f"army={my_army.amount} "
                  f"supply={self.supply_used}/{self.supply_cap} "
                  f"scout='{self.scouting.summary()}'")

    # ─── Universals (depot lower, OC, MULEs) ──────────────────

    async def _universals(self):
        for d in self.structures(UnitTypeId.SUPPLYDEPOT).ready:
            d(AbilityId.MORPH_SUPPLYDEPOT_LOWER)
        for cc in self.townhalls(UnitTypeId.COMMANDCENTER).ready.idle:
            if (self.structures(UnitTypeId.BARRACKS).ready.exists
                    and self.can_afford(UnitTypeId.ORBITALCOMMAND)):
                cc(AbilityId.UPGRADETOORBITAL_ORBITALCOMMAND)
        for oc in self.townhalls(UnitTypeId.ORBITALCOMMAND).ready:
            if oc.energy >= 50 and self.mineral_field.exists:
                mf = self.mineral_field.closest_to(oc)
                oc(AbilityId.CALLDOWNMULE_CALLDOWNMULE, mf)
        # Stim research opportunistically
        for tl in self.structures(UnitTypeId.BARRACKSTECHLAB).ready.idle:
            if (UpgradeId.STIMPACK not in self.state.upgrades
                    and self.can_afford(UpgradeId.STIMPACK)):
                tl.research(UpgradeId.STIMPACK)
        # Throttle distribute_workers — calling it every step cancels
        # in-progress build orders by re-tasking the build SCV to the
        # mineral line. Every 20 game-sec is enough for rebalancing
        # after a new CC saturates.
        if self.time - self.last_distribute_time >= 20.0:
            await self.distribute_workers()
            self.last_distribute_time = self.time

    # ─── Build the EconomyState snapshot ──────────────────────

    def _state_snapshot(self) -> EconomyState:
        # Income rate ≈ 0.65 minerals/sec per worker on minerals,
        # 0.65 gas/sec per worker on gas (simplified). Refine later.
        n_workers = self.workers.amount
        n_gas_workers = sum(1 for r in self.gas_buildings.ready
                              if r.assigned_harvesters)
        n_gas_workers = min(n_workers, sum(min(3, r.assigned_harvesters)
                                            for r in self.gas_buildings.ready))
        n_mineral_workers = max(0, n_workers - n_gas_workers)
        return EconomyState(
            minerals=float(self.minerals),
            gas=float(self.vespene),
            mineral_rate=0.7 * n_mineral_workers,
            gas_rate=0.65 * n_gas_workers,
            supply_left=int(self.supply_left),
            pending_supply_depots=int(self.already_pending(UnitTypeId.SUPPLYDEPOT)),
            n_cc=(self.townhalls(UnitTypeId.COMMANDCENTER).ready.amount
                  + self.townhalls(UnitTypeId.ORBITALCOMMAND).ready.amount
                  + self.townhalls(UnitTypeId.PLANETARYFORTRESS).ready.amount),
            n_rax=self.structures(UnitTypeId.BARRACKS).ready.amount,
            n_rax_techlab=self.structures(UnitTypeId.BARRACKSTECHLAB).ready.amount,
            n_rax_reactor=self.structures(UnitTypeId.BARRACKSREACTOR).ready.amount,
            n_factory=self.structures(UnitTypeId.FACTORY).ready.amount,
            n_starport=self.structures(UnitTypeId.STARPORT).ready.amount,
            n_starport_techlab=self.structures(UnitTypeId.STARPORTTECHLAB).ready.amount,
            n_starport_reactor=self.structures(UnitTypeId.STARPORTREACTOR).ready.amount,
            n_refinery=self.structures(UnitTypeId.REFINERY).ready.amount,
            n_marine=self.units(UnitTypeId.MARINE).amount,
            n_marauder=self.units(UnitTypeId.MARAUDER).amount,
            n_medivac=self.units(UnitTypeId.MEDIVAC).amount,
            n_viking=(self.units(UnitTypeId.VIKINGFIGHTER).amount
                      + self.units(UnitTypeId.VIKINGASSAULT).amount),
            n_banshee=self.units(UnitTypeId.BANSHEE).amount,
            pending={
                UnitTypeId.MARINE:  int(self.already_pending(UnitTypeId.MARINE)),
                UnitTypeId.MARAUDER: int(self.already_pending(UnitTypeId.MARAUDER)),
                UnitTypeId.MEDIVAC: int(self.already_pending(UnitTypeId.MEDIVAC)),
                UnitTypeId.VIKINGFIGHTER: int(self.already_pending(UnitTypeId.VIKINGFIGHTER)),
                UnitTypeId.BANSHEE: int(self.already_pending(UnitTypeId.BANSHEE)),
                UnitTypeId.SCV:     int(self.already_pending(UnitTypeId.SCV)),
            },
        )

    async def _solve_and_apply_lp(self, phase: Phase):
        state = self._state_snapshot()
        self.lp_decision = solve_economy(state, phase.target_composition,
                                          phase.unit_weights)
        # The LP optimizes over a 30-sec horizon, so it can legitimately
        # recommend several structures together (it knows resources will
        # arrive over the horizon). But the bot has only the current
        # bank — naive "issue all in dict order" lets the cheap depot
        # eat minerals before the critical barracks can afford. Sort
        # by per-step importance so bottlenecks go first.
        priority = self._struct_priority(state, phase)
        ordered = sorted(self.lp_decision.build_structures,
                         key=lambda s: -priority.get(s, 0))
        for s in ordered:
            await self._build_structure(s)
        for a in self.lp_decision.build_addons:
            self._build_addon(a)

    def _struct_priority(self, state: EconomyState, phase: Phase) -> Dict[UnitTypeId, float]:
        """Per-call build priority. Critical bottlenecks (zero rax,
        zero starport when air needed) outrank cheap supply spam."""
        has_bio = (phase.target_composition.get(UnitTypeId.MARINE, 0)
                   + phase.target_composition.get(UnitTypeId.MARAUDER, 0) > 0)
        has_air = (phase.target_composition.get(UnitTypeId.MEDIVAC, 0)
                   + phase.target_composition.get(UnitTypeId.VIKINGFIGHTER, 0)
                   + phase.target_composition.get(UnitTypeId.BANSHEE, 0) > 0)
        return {
            # Hard supply block — top priority
            UnitTypeId.SUPPLYDEPOT: 100 if state.supply_left <= 1 else 30,
            # Critical first-of-its-kind production buildings
            UnitTypeId.BARRACKS:   90 if (state.n_rax == 0 and has_bio) else 40,
            UnitTypeId.FACTORY:    85 if (state.n_factory == 0
                                          and state.n_rax >= 1 and has_air) else 35,
            UnitTypeId.STARPORT:   85 if (state.n_starport == 0
                                          and state.n_factory >= 1 and has_air) else 35,
            # Less critical
            UnitTypeId.REFINERY:   60 if state.n_refinery < 2 * state.n_cc else 10,
            UnitTypeId.COMMANDCENTER: 20,
        }

    async def _build_structure(self, s: UnitTypeId):
        if not self.townhalls.exists or not self.workers.exists:
            return
        if not self.can_afford(s):
            return
        # Allow at most 1 in-progress non-supply structure of each type.
        # For supply: allow up to 2 pending if supply_left already 0
        # (mid-game spike), else only 1 — prevents the early-game
        # depot-spam loop where the LP keeps recommending depots
        # because pending ones aren't counted against supply yet.
        pend = self.already_pending(s)
        if s == UnitTypeId.SUPPLYDEPOT:
            limit = 2 if self.supply_left == 0 else 1
            if pend >= limit:
                return
        elif pend >= 1:
            return
        if s == UnitTypeId.REFINERY:
            for cc in self.townhalls.ready:
                for vg in self.vespene_geyser.closer_than(15.0, cc):
                    if not self.gas_buildings.closer_than(1.0, vg):
                        ok = await self.build(s, vg)
                        if not ok:
                            print(f"[MACRO_DBG] build(REFINERY) returned False")
                        return
            return
        if s == UnitTypeId.COMMANDCENTER:
            try:
                target = await self.get_next_expansion()
                if target is not None:
                    ok = await self.build(s, near=target)
                    if not ok:
                        print(f"[MACRO_DBG] build(CC) returned False, target={target}")
            except Exception as e:
                print(f"[MACRO_DBG] CC expansion raised: {e}")
            return
        cc = self.townhalls.first
        anchor = cc.position.towards(self.game_info.map_center, 6)
        try:
            await self.build(s, near=anchor)
        except Exception:
            pass

    def _build_addon(self, a: UnitTypeId):
        # Pick first ready idle rax that has no addon yet.
        for rax in self.structures(UnitTypeId.BARRACKS).ready.idle:
            if rax.add_on_tag == 0 and self.can_afford(a):
                rax.build(a)
                return

    # ─── Training (consumes the cached LP plan) ───────────────

    async def _train_from_plan(self):
        plan = self.lp_decision
        if plan is None or not plan.train:
            return

        # Train SCVs
        scv_target = plan.train.get(UnitTypeId.SCV, 0)
        scv_pending = self.already_pending(UnitTypeId.SCV)
        for cc in self.townhalls.ready.idle:
            if (scv_pending < scv_target and self.can_afford(UnitTypeId.SCV)
                    and self.supply_left >= 1):
                cc.train(UnitTypeId.SCV)
                scv_pending += 1

        # Bio: marauder from techlab rax, marine from any other.
        marine_target = plan.train.get(UnitTypeId.MARINE, 0)
        marauder_target = plan.train.get(UnitTypeId.MARAUDER, 0)
        marine_pending = self.already_pending(UnitTypeId.MARINE)
        marauder_pending = self.already_pending(UnitTypeId.MARAUDER)
        for rax in self.structures(UnitTypeId.BARRACKS).ready.idle:
            if rax.has_techlab and marauder_pending < marauder_target:
                if (self.can_afford(UnitTypeId.MARAUDER)
                        and self.supply_left >= 2):
                    rax.train(UnitTypeId.MARAUDER)
                    marauder_pending += 1
            elif marine_pending < marine_target:
                if (self.can_afford(UnitTypeId.MARINE)
                        and self.supply_left >= 1):
                    rax.train(UnitTypeId.MARINE)
                    marine_pending += 1

        # Air units from starport.
        medivac_target = plan.train.get(UnitTypeId.MEDIVAC, 0)
        viking_target = plan.train.get(UnitTypeId.VIKINGFIGHTER, 0)
        banshee_target = plan.train.get(UnitTypeId.BANSHEE, 0)
        medivac_pending = self.already_pending(UnitTypeId.MEDIVAC)
        viking_pending = (self.already_pending(UnitTypeId.VIKINGFIGHTER)
                          + self.already_pending(UnitTypeId.VIKINGASSAULT))
        banshee_pending = self.already_pending(UnitTypeId.BANSHEE)

        for sp in self.structures(UnitTypeId.STARPORT).ready.idle:
            if sp.has_techlab and banshee_pending < banshee_target:
                if (self.can_afford(UnitTypeId.BANSHEE)
                        and self.supply_left >= 3):
                    sp.train(UnitTypeId.BANSHEE)
                    banshee_pending += 1
            elif medivac_pending < medivac_target:
                if (self.can_afford(UnitTypeId.MEDIVAC)
                        and self.supply_left >= 2):
                    sp.train(UnitTypeId.MEDIVAC)
                    medivac_pending += 1
            elif viking_pending < viking_target:
                if (self.can_afford(UnitTypeId.VIKINGFIGHTER)
                        and self.supply_left >= 2):
                    sp.train(UnitTypeId.VIKINGFIGHTER)
                    viking_pending += 1

    # ─── Army definition for engagement logger ────────────────

    def _current_attack_target(self) -> Point2:
        # Prefer visible enemy structures; fall back to original
        # spawn location.
        if self.enemy_structures.exists:
            return self.enemy_structures.closest_to(
                self.start_location).position
        return self.attack_target

    def _army_units(self, phase: Phase):
        army_types = (set(phase.target_composition.keys())
                      - {UnitTypeId.SCV, UnitTypeId.BANSHEE})
        # Always include both viking modes since SC2 may have both.
        if UnitTypeId.VIKINGFIGHTER in army_types:
            army_types.add(UnitTypeId.VIKINGASSAULT)
        return self.units.filter(lambda u: u.type_id in army_types)

    # ─── Game end ─────────────────────────────────────────────

    async def on_end(self, game_result):
        self.logger.finalize_game(self)

        if game_result == Result.Victory:
            outcome = "WIN"
        elif game_result == Result.Defeat:
            outcome = "LOSS"
        else:
            outcome = "TIE"
        print(f"GAME RESULT: {outcome} — macro vs "
              f"Computer({self.opponent_difficulty})")
        print(f"  total_engagements={len(self.logger.records)} "
              f"final_time={self.time:.1f}s "
              f"phase_history={self.policy.history}")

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
        print(f"SMPC_LAST_VARIANT: {self.dispatcher.last_variant_used}")
