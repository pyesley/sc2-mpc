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
from .game_log import (GameLog, label_position, structures_summary,
                        summarize_units_by_type)
from .race_build_plans import pick_plan as _pick_race_plan
from .race_build_plans import RaceBuildPlan
from .macro_policy import MacroPolicy, Phase, PHASES
from .macro_prior import MacroPriorScorer
from .observation_log import ObservationLog
from .opponent_classifier import OpponentClassifier
from .scout_plan import ScoutPlan
from .scout_actions import ScoutOptimizer, default_terran_seed_library
from .scouting import ScoutingTracker
from .smpc_dispatcher import SMPCDispatcher
from .micro_dispatcher import MicroDispatcher
from .battle_tracker import BattleTracker
from .geometry import Geometry
from .strategic_intent import (StrategyLayer, INTENT_ATTACK_PATH,
                                INTENT_PLACE_BUNKER)
from . import oracle, scenario_dump
from . import intel
from . import approach as approach_mod
from . import openings
from . import strategy as strategy_mod
from . import defense as defense_mod
from . import raid as raid_mod
from . import responses as responses_mod
from . import detection as detection_mod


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
        self.observation_log = ObservationLog()
        self.scout_plan = ScoutPlan.default_terran()
        self.opponent_classifier = OpponentClassifier()
        # Layer 1 v2: scout optimizer (NL-spec library + J/cost picker).
        # Set SCOUT_OPTIMIZER_DISABLE=1 to fall back to fixed-trigger
        # ScoutPlan for A/B comparison.
        self.scout_optimizer_disabled = (
            os.environ.get("SCOUT_OPTIMIZER_DISABLE", "0") == "1")
        # Build library: hand-coded seeds + replay-mined entries (if
        # the mined pickle exists and SCOUT_MINED_LIB_DISABLE != "1").
        _scout_library = default_terran_seed_library()
        if os.environ.get("SCOUT_MINED_LIB_DISABLE", "0") != "1":
            from .scout_mining.library_builder import attach_to_library
            mined_path = os.environ.get(
                "SCOUT_MINED_LIB_PATH",
                os.path.join(os.path.dirname(__file__),
                              "scout_mining/scout_freq_25k.pkl"))
            if os.path.exists(mined_path):
                attach_to_library(_scout_library, mined_path)
        self.scout_optimizer = ScoutOptimizer(
            library=_scout_library,
            classifier=self.opponent_classifier,
        )
        # Snapshot of classification at each "milestone" time, so we
        # can judge identification speed at game end. Maps t (seconds)
        # → ClassifierResult.
        self.classification_history: Dict[int, object] = {}
        self.policy = MacroPolicy()
        self.strategy = StrategyLayer()
        # geometry is constructed lazily in on_step — needs the BotAI
        # to be fully initialized (specifically self.main_base_ramp,
        # which requires the game to have started).
        self.geometry: Optional[Geometry] = None
        # Spatial decision log — read by replay_map_dump on game end
        # so we can render a PNG showing what the bot *planned* to do
        # geographically. Bunker tile, wall slots used, and a sampled
        # history of (raw_target, A*-rerouted, vision-clamped) attack
        # waypoints. Capped to keep memory bounded for long games.
        self._geom_log = {
            "bunker_pos": None,
            "wall_slots": [],
            "attack_waypoints": [],
        }
        self.dispatcher = SMPCDispatcher()
        self.micro = MicroDispatcher()
        self.battle_tracker = None  # constructed lazily in on_step (needs game_log)
        self.prior_scorer = MacroPriorScorer()
        self.last_lp_solve_time = -10.0
        self.lp_decision: Optional[EconomyDecision] = None
        self.last_distribute_time = -100.0
        self.last_obs_log_time = -100.0
        self.last_classify_time = -100.0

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
        # Early-resign hysteresis tracker. Holds the game-time when we
        # first observed a hopeless army deficit; reset to None when
        # the deficit recovers below threshold.
        self._resign_first_t: Optional[float] = None
        self._resigned: bool = False

        # Symbolic per-game event log for Claude. One JSONL file per
        # game next to the .SC2Replay. Disabled by GAME_LOG_DISABLE=1.
        # When RUN_NAME is set, the JSONL is nested under that name
        # (matches the per-batch convention for replays/event_logs).
        self._game_log_enabled = (
            os.environ.get("GAME_LOG_DISABLE", "0") != "1")
        self.run_name = os.environ.get("RUN_NAME", "").strip()
        if self._game_log_enabled:
            log_out_dir = os.path.join("mining", "event_logs",
                                         self.run_name) if self.run_name \
                          else "mining/event_logs"
            self.game_log = GameLog(self.game_id, out_dir=log_out_dir)
        else:
            self.game_log = None
        # Internal trackers used to bridge engagement_logger / scout
        # optimizer state into game_log events on transition.
        self._gl_records_seen = 0
        self._gl_eng_active_id = None
        self._gl_scout_completed_seen: set = set()
        self._gl_scout_active_specs: set = set()
        self._gl_l3_milestones_emitted: set = set()
        self._gl_buildings_done_seen: set = set()
        self._gl_enemy_natural_emitted = False
        self._gl_enemy_third_emitted = False

    async def on_step(self, iteration: int):
        if iteration == 0:
            print(f"[MACRO] game start; opponent={self.opponent_race}"
                  f"({self.opponent_difficulty}) map={self.map_name}")
            self.attack_target = self.enemy_start_locations[0]
            if self.game_log is not None:
                # Emit meta now that the game has started and bot.race is
                # populated (it's not available in __init__).
                try:
                    my_race = self.race.name[0]   # 'Terran' → 'T'
                except Exception:
                    my_race = "T"
                env_overrides = {
                    k: v for k, v in os.environ.items()
                    if k.startswith(("L3_", "W_OPT_", "W_PRIOR_",
                                      "W_TECH_", "W_RUSH_", "MACRO_PRIOR_",
                                      "SCOUT_", "W_DEF_", "W_RAMP_",
                                      "W_WALL_", "W_RAX_", "AI_BUILD",
                                      "W_PROD_", "W_RAID", "W_MEDIVAC",
                                      "W_ATTACK_", "W_GAME_LIMIT",
                                      "W_NO_BIO", "W_TANK_", "W_RESP"))
                }
                self.game_log.emit_meta(
                    my_race=my_race,
                    opp_race=self.opponent_race,
                    opp_diff=self.opponent_difficulty,
                    map_name=self.map_name,
                    env_overrides=env_overrides,
                )

        # Lazy Geometry init — main_base_ramp is None until the game has
        # started so we can't construct it in __init__.
        if self.geometry is None:
            self.geometry = Geometry(self)

        # Layer 1: Scouting (legacy heuristic tracker)
        self.scouting.update(self)

        # Layer 2: ObservationLog (structured enemy observations)
        self.observation_log.update(self)

        # Running estimate of the enemy's army (mining/enemy_live.py):
        # always fed and logged; used by the attack gate only with
        # W_ENEMY_MODEL=1.
        try:
            if getattr(self, "_enemy_live", None) is None:
                from .enemy_live import LiveEnemy
                self._enemy_live = LiveEnemy()
            self._enemy_live.step(self)
        except Exception as e:
            if not getattr(self, "_enemy_live_err", False):
                self._enemy_live_err = True
                print(f"[ENEMY_MODEL] step raised {type(e).__name__}: {e}")

        # Layer 3: Opponent classification (read-only — does not drive
        # decisions yet; we accumulate snapshots for game-end telemetry).
        self._classify_periodic()

        # Layer 1 (new): ScoutPlan dispatch
        await self._dispatch_scout_commands()

        # Layer 1: Strategic phase
        phase = self.policy.step(self, self.scouting)

        # Strategic intents — emits geographic asks the Tactical layer
        # (Geometry) consumes. For v1 most logic still keys off `phase`
        # directly; intents drive what they currently can drive (bunker
        # placement, vision-gated attack) and serve as the seam for
        # future strategic decisions (wall_natural, deny_high_ground,
        # secure_third) without rewriting policy / LP / execution.
        try:
            self.strategy.step(self, phase, self.scouting)
        except Exception as e:
            if iteration % 200 == 0:
                print(f"[MACRO] strategy.step raised {e}")

        # Strategy graph (mining/strategy.py): classify the world, apply
        # transitions, and set the switches the executors below read.
        try:
            if getattr(self, "game_plan", None) is None:
                self.game_plan = strategy_mod.StrategyGraph(self)
            self.game_plan.step()
        except Exception as e:
            if iteration % 200 == 0:
                print(f"[MACRO] strategy graph raised {e}")
        # Defence (mining/defense.py): read the enemy's opening, work
        # the main-ramp wall door, place the bunker.
        try:
            if getattr(self, "defense", None) is None:
                self.defense = defense_mod.Defense(self)
            await self.defense.step()
        except Exception as e:
            if iteration % 200 == 0:
                print(f"[MACRO] defense step raised "
                      f"{type(e).__name__}: {e}")
        # Opening-specific work first so it gets the minerals.
        try:
            await openings.proxy_step(self)
        except Exception as e:
            if iteration % 200 == 0:
                print(f"[MACRO] proxy_step raised {e}")
        # Universals (depots lower, OC upgrade, MULE drops, depot trigger)
        await self._universals()
        # Static defense (Bunker at natural) — outside the LP because
        # the LP's target_composition doesn't include Bunker. Targets
        # the still-trickle Hard losses where the home base gets overrun
        # before army rebuild completes.
        await self._build_static_defense(phase)
        # Wall the natural — depots + middle barracks at the canonical
        # MDRamp slots. Hard losses like g019 had 21 → 0 SCVs through
        # an open natural choke; this closes that corridor.
        await self._build_natural_wall()
        # Macro-strategy fixes from hand-watched replay analysis: force
        # 2nd CC if stuck on one base; build EngineeringBay + Armory +
        # upgrades; rebalance workers across CCs.
        await self._build_expansion()
        await self._build_engbay_and_upgrades()
        await self._rebalance_workers()

        # Layer 2: re-solve LP every ~3 game-seconds OR if decision is None
        if (self.lp_decision is None
                or self.time - self.last_lp_solve_time >= 3.0):
            await self._solve_and_apply_lp(phase)
            self.last_lp_solve_time = self.time

        # Add-ons the expert way (W_PROD_EXPERT=1), before training so a
        # building due an add-on is not given another unit first.
        try:
            self._expert_addons()
        except Exception as e:
            if iteration % 200 == 0:
                print(f"[MACRO] expert add-ons raised "
                      f"{type(e).__name__}: {e}")
        # Layer 3: training (each step — uses cached LP plan)
        await self._train_from_plan()

        # Combat: army control + engagement logger + SMPC dispatch
        my_army = self._army_units(phase)
        self._last_my_army = my_army
        # Cloaked and burrowed enemies (mining/detection.py, W_DETECT=1):
        # Scanner Sweeps where our units can shoot, turrets at the
        # mineral lines once a hidden threat has been seen.
        if detection_mod.enabled():
            try:
                if getattr(self, "detection", None) is None:
                    self.detection = detection_mod.Detection(self)
                await self.detection.step(my_army)
            except Exception as e:
                if iteration % 200 == 0:
                    print(f"[MACRO] detection step raised "
                          f"{type(e).__name__}: {e}")
        # Raids on weakly guarded enemy mineral lines (mining/raid.py,
        # W_RAID=1). Raiders stay in `my_army` for the attack gate but
        # are left alone by the home-defence branch below.
        raid_tags: set = set()
        try:
            if getattr(self, "raid", None) is None:
                self.raid = raid_mod.Raid(self)
            raid_tags = self.raid.update(my_army)
        except Exception as e:
            if iteration % 200 == 0:
                print(f"[MACRO] raid update raised {type(e).__name__}: {e}")
        # Responses to what the enemy has (mining/responses.py,
        # W_RESPONSES=1): several can be active beside the strategy.
        try:
            if getattr(self, "responses", None) is None:
                self.responses = responses_mod.Responses(self)
            self.responses.step()
        except Exception as e:
            if iteration % 200 == 0:
                print(f"[MACRO] responses raised {type(e).__name__}: {e}")
        # Early-resign on hopeless army deficit. Saves wall-time during
        # diagnostic runs; we surrender once a sustained value gap proves
        # the game is effectively lost. on_end still fires → all reports
        # are written. Disable with W_RESIGN_DISABLE=1.
        if await self._maybe_resign(my_army):
            return
        self.logger.step(self, my_army)
        # Lazy-construct the battle tracker once game_log is wired.
        if (self.battle_tracker is None
                and self.game_log is not None
                and os.environ.get("BATTLE_TRACKER_DISABLE", "0") != "1"):
            self.battle_tracker = BattleTracker(self.game_log, self.micro)
        if self.battle_tracker is not None:
            try:
                self.battle_tracker.step(self, self.logger, my_army)
            except Exception as e:
                if iteration % 200 == 0:
                    print(f"[battle_tracker] step raised {e}")
        # Bridge engagement_logger → game_log on transitions
        self._gl_bridge_engagements()
        # Bridge scout optimizer/plan → game_log dispatch + outcome
        self._gl_bridge_scouts()
        # Bridge observation_log → game_log enemy expansion events
        self._gl_bridge_enemy_expansion()
        # Periodic snapshot (self-throttled to ~10s)
        if self.game_log is not None:
            try:
                _apm = float(self.state.score.current_apm)
            except Exception:
                _apm = None
            self.game_log.emit_snapshot(
                t=self.time,
                supply_used=int(self.supply_used),
                supply_cap=int(self.supply_cap),
                n_workers=int(self.workers.amount),
                n_army=int(my_army.amount),
                minerals=float(self.minerals),
                gas=float(self.vespene),
                structures_summary=structures_summary(self),
                phase_name=phase.name,
                scout_summary=str(self.scouting.summary())[:60],
                per_cc=self._per_cc_workers(),
                enemy_obs=self._enemy_obs_snapshot(),
                rush_signals=self._rush_signals(),
                apm=_apm,
            )

        # If the army has crashed below a regroup fraction of the attack
        # threshold, drop back to "regrouping" mode so newly-trained units
        # rally home instead of trickle-feeding the enemy. Discovered via
        # symbolic-log analysis: losses had 77.7% of engagements with
        # us ≤ 3 units; wins had 1.8%.
        REGROUP_FRACTION = float(os.environ.get("W_REGROUP_FRACTION", "0.4"))
        # Attack discipline (Nov 2026 diagnosis: 72% of losses had an
        # away battle against a visibly larger army, and a called-off
        # attack only stopped NEW units leaving — the ones already on
        # attack-move walked on and died in threes and fours).
        #   * call the attack off once the army is under
        #     W_RECALL_FRACTION (0.5) of the size it launched with,
        #   * actually recall every unit, and
        #   * ask for a larger army (x W_RECALL_GROW, 1.2) next time.
        # W_ATTACK_DISCIPLINE_DISABLE=1 restores the old rule.
        discipline = os.environ.get("W_ATTACK_DISCIPLINE_DISABLE", "0") != "1"
        attack_need = openings.attack_need(self, phase.attack_unit_count)
        regroup_below = attack_need * REGROUP_FRACTION
        launch_size = getattr(self, "_attack_launch_size", 0)
        if discipline:
            regroup_below = max(regroup_below, launch_size * float(
                os.environ.get("W_RECALL_FRACTION", "0.5")))
        if (self.attack_launched
                and my_army.amount < regroup_below):
            self.attack_launched = False
            print(f"[MACRO] REGROUP at t={self.time:.0f}s with "
                  f"{my_army.amount} army units "
                  f"(need {phase.attack_unit_count} to re-attack)")
            if discipline:
                self._attack_min_count = min(60, int(launch_size * float(
                    os.environ.get("W_RECALL_GROW", "1.2"))) + 1)
                for u in my_army:
                    u.move(self.start_location)
                if self.game_log is not None:
                    self.game_log._write({
                        "kind": "attack_recall", "t": round(float(self.time), 1),
                        "army": int(my_army.amount), "launched": launch_size,
                        "next_min": self._attack_min_count})

        # Pre-engagement gate: only commit to attack if the Lanchester
        # evaluator says we should. W_LANCHESTER_DISABLE=1 falls back to
        # the linear ratio gate (W_ENGAGE_VALUE_RATIO) for A/B.
        if (not self.attack_launched
                and my_army.amount >= max(attack_need,
                                          getattr(self, "_attack_min_count", 0))):
            if os.environ.get("W_LANCHESTER_DISABLE", "0") == "1":
                # Legacy linear gate
                ENGAGE_VALUE_RATIO = float(
                    os.environ.get("W_ENGAGE_VALUE_RATIO", "1.3"))
                our_v = self._army_value(my_army)
                their_v = self._enemy_visible_combat_value()
                if their_v == 0 or our_v >= their_v * ENGAGE_VALUE_RATIO:
                    self.attack_launched = True
                    print(f"[MACRO] ATTACK (linear) at t={self.time:.0f}s "
                          f"army={my_army.amount} "
                          f"us={our_v:.0f} them={their_v:.0f}")
            else:
                # Lanchester evaluator — uses the obs log for hidden
                # enemy units (covers fog-of-war).
                from . import micro_eval
                ev = micro_eval.evaluate_with_observation(
                    my_army, self.observation_log)
                # Assaulting a defended base needs a margin, and the
                # enemy estimate is whatever scouts happened to see, so
                # it runs low. Require W_ATTACK_RATIO (2.0) in Lanchester
                # strength unless we are close to maxed out.
                need = (float(os.environ.get("W_ATTACK_RATIO", "2.0"))
                        if discipline and self.supply_used < 180 else 0.0)
                # W_ENEMY_MODEL=1 (off by default): judge against the
                # enemy army the model estimates (prior from past games,
                # corrected by sightings and kills). That estimate is
                # about right instead of half, so the bar is
                # W_EM_ATTACK_RATIO (1.2), not 2.0.
                em = getattr(self, "_enemy_live", None)
                em_used = False
                if em is not None and em.use():
                    try:
                        flat = em.enemy_flat(float(self.time))
                        if flat:
                            ev = micro_eval.evaluate(
                                micro_eval._names_from_units(my_army), flat)
                            em_used = True
                            if need > 0:
                                need = float(os.environ.get(
                                    "W_EM_ATTACK_RATIO", "1.2"))
                    except Exception as e:
                        if not getattr(self, "_enemy_gate_err", False):
                            self._enemy_gate_err = True
                            print(f"[ENEMY_MODEL] gate raised "
                                  f"{type(e).__name__}: {e}")
                # W_ALLOUT_RECALL > 0 (strategy all_out recalls a beaten
                # army instead of feeding it): the regrouped army must
                # not wait at home for ever on an enemy estimate that
                # only ever grows, so at 190 supply it goes.
                engage = ev.is_engage() or (
                    float(os.environ.get("W_ALLOUT_RECALL", "0.5") or 0) > 0
                    and self.supply_used >= 190)
                # W_RACE_TIMING=1 (off by default): when to attack
                # depends on the enemy race (see _race_timing).
                if os.environ.get("W_RACE_TIMING", "0") == "1":
                    need, hold = self._race_timing(need)
                    if hold and self.supply_used < 190:
                        engage = False
                # Look before leaping: scan the enemy main, then let the
                # gate re-evaluate against what the scan showed.
                if (engage and ev.ratio >= need
                        and intel.pre_attack_scan(self)):
                    pass
                elif (engage and ev.ratio >= need
                      and self._bio_into_tanks(my_army, near=False)):
                    # known enemy tanks and nothing to answer them with:
                    # the infantry stays home (W_NO_BIO_INTO_TANKS=1)
                    if self.time - getattr(self, "_tank_hold_log_t", -1e9) > 30:
                        self._tank_hold_log_t = float(self.time)
                        if self.game_log is not None:
                            self.game_log._write({
                                "kind": "tank_hold",
                                "t": round(float(self.time), 1),
                                "army": int(my_army.amount),
                                "enemy_tanks": getattr(self, "_tank_seen_n", 0),
                                "answer": round(getattr(
                                    self, "_tank_answer", 0.0), 1)})
                elif engage and ev.ratio >= need:
                    self.attack_launched = True
                    if getattr(self, "_approach", None) is not None:
                        self._approach.reset()
                    self._attack_launch_size = int(my_army.amount)
                    if self.game_log is not None:
                        self.game_log._write({
                            "kind": "attack_launch",
                            "t": round(float(self.time), 1),
                            "army": int(my_army.amount),
                            "ratio": round(float(ev.ratio), 2),
                            "us": round(float(ev.strength_us)),
                            "them": round(float(ev.strength_them)),
                            "enemy_model": em_used})
                    print(f"[MACRO] ATTACK ({ev.verdict}) at t={self.time:.0f}s "
                          f"army={my_army.amount} ratio={ev.ratio:.2f} "
                          f"win_p={ev.win_prob:.2f} "
                          f"strength us={ev.strength_us:.0f} "
                          f"them={ev.strength_them:.0f}")
                elif iteration % 200 == 0:
                    print(f"[MACRO] HOLD at t={self.time:.0f}s "
                          f"army={my_army.amount}>=thresh ratio={ev.ratio:.2f} "
                          f"(verdict={ev.verdict})")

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
            if raid_tags:
                # a second prong is out (mining/raid.py): the main
                # attack commands only the units that stayed with it
                my_army = my_army.tags_not_in(raid_tags)
            try:
                held = self._hold_reinforcements(my_army)
                if held:
                    my_army = my_army.tags_not_in(held)
            except Exception as e:
                if iteration % 200 == 0:
                    print(f"[MACRO] reinforcement hold raised "
                          f"{type(e).__name__}: {e}")
        elif not self.attack_launched:
            self._attack_tags_live = False
            self._reinf_since = None
        if self.attack_launched and my_army.exists:
            raw_tgt = self._current_attack_target()
            # Two-stage attack target rewriting:
            #  1. MapAnalyzer A* with influence — picks a path that
            #     skirts visible enemy units instead of cutting through
            #     their fire arcs. Returns next waypoint along the
            #     path (~12 tiles ahead) so the army advances in chunks
            #     and the path replans each step.
            #  2. edge_of_vision_toward — clamps the waypoint back to
            #     the edge of currently-visible territory so the army
            #     never marches blindly past a fog boundary.
            tgt = raw_tgt
            safe_wp = None
            # Cliff-avoiding approach / contain below the enemy ramp
            # (mining/approach.py; W_CLIFF_PATH=1 or W_CONTAIN=1).
            ap = None
            ap_enemies = None
            ap_reissue = False
            if approach_mod.enabled():
                if getattr(self, "_approach", None) is None:
                    self._approach = approach_mod.Approach(self)
                ap = self._approach
                try:
                    tgt, ap_reissue = ap.target(
                        my_army, raw_tgt, intel.army_ratio(self, my_army))
                    if ap.ready and ap.state != approach_mod.ASSAULT:
                        ap_enemies = ap.low_enemies(self.enemy_units)
                except Exception as e:
                    if iteration % 200 == 0:
                        print(f"[MACRO] approach raised {e}")
            # Default OFF: the v3 PNG diagnostic showed both A* and
            # vision-edge clamp the army to a near-target (~5-15 tiles
            # ahead) so it never reaches the enemy main. SC2's native
            # attack-move pathing carries marines all the way to the
            # raw target — we shouldn't override that without a per-
            # unit "stop walking into invisible fire" micro behavior,
            # which is a different problem. Opt-in via env vars.
            if (self.geometry is not None
                    and os.environ.get("W_VISION_GATE_ENABLE", "0") == "1"):
                centroid = my_army.center
                if os.environ.get("W_ASTAR_ENABLE", "0") == "1":
                    safe_wp = self.geometry.safe_path_waypoint(
                        centroid, raw_tgt, step=12)
                    if safe_wp is not None:
                        tgt = safe_wp
                tgt = self.geometry.edge_of_vision_toward(tgt, centroid)
            # Sample attack waypoints every ~30 game-seconds for the
            # replay PNG (uncapped lists blow memory in long games).
            wps = self._geom_log["attack_waypoints"]
            if not wps or self.time - wps[-1]["t"] > 30.0:
                wps.append({
                    "t": float(self.time),
                    "centroid": (float(my_army.center.x),
                                  float(my_army.center.y)),
                    "raw": (float(raw_tgt.x), float(raw_tgt.y)),
                    "safe": (float(safe_wp.x), float(safe_wp.y))
                              if safe_wp is not None else None,
                    "tgt": (float(tgt.x), float(tgt.y)),
                })
                if len(wps) > 60:
                    # Keep first/last; drop the middle of the oldest
                    # half so we never grow without bound.
                    self._geom_log["attack_waypoints"] = (
                        wps[:1] + wps[-50:])
            # M0/M1/M3 micro layer — runs before fallback attack-move.
            # Returns set of unit tags it took control of so we don't
            # double-issue commands. W_MICRO_DISABLE=1 reverts to the
            # previous select-and-a-move behavior.
            micro_acted_tags: set = set()
            # A contain only climbs the ramp once it has the numbers,
            # so the guard must not call that assault off.
            committed = (ap is not None and ap.ready
                         and approach_mod.contain_enabled()
                         and ap.state == approach_mod.ASSAULT)
            guard_tags = None if committed else self._cliff_guard(my_army)
            if guard_tags is None:
                guard_tags = self._tank_refuse(my_army)
            if guard_tags is None:
                try:
                    air_tags = self._air_leash(my_army, tgt)
                    if air_tags:
                        smpc_acted_tags = set(smpc_acted_tags) | air_tags
                except Exception as e:
                    if iteration % 200 == 0:
                        print(f"[MACRO] air leash raised "
                              f"{type(e).__name__}: {e}")
            try:
                if guard_tags is None:
                    micro_acted_tags = self.micro.step(
                        self, my_army, tgt, skip_tags=smpc_acted_tags,
                        enemy_units=ap_enemies)
                else:
                    # Guard took the whole army this step (pull-out or
                    # ramp charge); nothing else may re-command it.
                    micro_acted_tags = set(my_army.tags)
            except Exception as e:
                if iteration % 200 == 0:
                    print(f"[MACRO] micro dispatch raised {e}")
            skip = smpc_acted_tags | micro_acted_tags
            for u in my_army.idle:
                if u.tag in skip:
                    continue
                u.attack(tgt)
            if iteration % 100 == 0:
                for u in my_army:
                    if u.tag in skip:
                        continue
                    if u.distance_to(tgt) > 8:
                        u.attack(tgt)
            if ap_reissue and guard_tags is None:
                for u in my_army:
                    if u.tag not in skip:
                        u.attack(tgt)
        elif my_army.exists:
            if raid_tags:
                my_army = my_army.tags_not_in(raid_tags)
            # Defense priority: if any enemy unit (incl. scouts) is
            # near our base, attack-move the closest defender at it.
            # Replay observation: enemy scouts walked into our base
            # while idle marines did nothing.
            # Simple64 mains are only ~45 apart, so "within 30 of a
            # townhall" reached the enemy's ramp. v18 logs: the remaining
            # unlaunched wipes were all 26-39 from home.
            def_r = float(os.environ.get("W_DEFENSE_RADIUS", "24"))
            home_threat = self._closest_enemy_near_home(radius=def_r)
            # Defence leash (Nov 2026 diagnosis: 26 of 28 army wipes in
            # losses happened with NO attack launched — the defence
            # branch handed the army to SMPC, whose ATTACK aims at the
            # centroid of every visible enemy, so chasing one scout
            # walked 15 units to the foot of the enemy's cliff).
            # Defence now only reacts to enemies near our bases, and any
            # unit beyond W_DEFENSE_LEASH (25) of every townhall is
            # called back. W_DEFENSE_LEASH=0 restores the old behaviour.
            leash = float(os.environ.get("W_DEFENSE_LEASH", "30"))
            leashed_tags: set = set()
            near_enemies = None
            if leash > 0:
                anchors = [th.position for th in self.townhalls] or [
                    self.start_location]
                near_enemies = self.enemy_units.filter(
                    lambda e: min(e.distance_to(a) for a in anchors) < def_r + 3.0)
                proxy_rally = openings.rally_point(self)
                for u in my_army:
                    if min(u.distance_to(a) for a in anchors) > leash:
                        if proxy_rally is not None:
                            # proxy opening: units made at the enemy's
                            # door gather there, they are not recalled
                            if u.is_idle and u.distance_to(proxy_rally) > 4:
                                u.attack(proxy_rally)
                        else:
                            # attack-move, so a unit coming back still
                            # shoots what it meets (move = hold fire).
                            u.attack(self.start_location)
                        leashed_tags.add(u.tag)
                if leashed_tags:
                    my_army = my_army.tags_not_in(leashed_tags)
            dfn = getattr(self, "defense", None)
            hold_pt = dfn.hold_point() if dfn is not None else None
            if not my_army.exists:
                pass
            elif hold_pt is not None:
                # Outnumbered with a wall standing: wait just inside it
                # (attack-move, so units fire at whatever comes up).
                now = float(self.time)
                due = now - getattr(self, "_def_last_cmd_t", -1e9) >= 1.0
                if due:
                    self._def_last_cmd_t = now
                for u in my_army:
                    if u.tag in smpc_acted_tags:
                        continue
                    if (due or u.is_idle) and u.distance_to(hold_pt) > 2.5:
                        u.attack(hold_pt)
            elif (home_threat is not None and os.environ.get(
                    "W_DEFENSE_SIMPLE", "1") == "1"):
                # First-wave fix (Nov 2026, 88 games): the enemy's first
                # wave is ~12 units at ~6:10. In losses only ~23% of our
                # units were firing during it: SMPC chose KITE / RETREAT
                # at home (one game kited for 120 s without shooting),
                # or claimed nothing and left units walking to the rally
                # on a move order. At home there is nowhere to retreat
                # to, so: every unit attack-moves at the nearest threat.
                # Re-issued once a second, and at once for idle units.
                # W_DEFENSE_SIMPLE=0 restores the SMPC defence.
                now = float(self.time)
                due = now - getattr(self, "_def_last_cmd_t", -1e9) >= 1.0
                if due:
                    self._def_last_cmd_t = now
                tpos = home_threat.position
                # W_DEF_MACHINE=1 (off by default): the per-unit
                # controller (mining/micro_machine.py: Stim, focus
                # fire, stepping back, Baneling split) also fights at
                # home. Until Nov 28 2026 it ran only in attacks; of 22
                # losses to the Very Hard AI, 15 were decided by a
                # fight at our own bases, fought by plain attack-move.
                def_acted: set = set()
                if (os.environ.get("W_DEF_MACHINE", "0") == "1"
                        and os.environ.get("W_MICRO_MACHINE", "1") == "1"):
                    try:
                        def_acted = self.micro.step(
                            self, my_army, tpos,
                            skip_tags=smpc_acted_tags,
                            enemy_units=near_enemies)
                    except Exception as e:
                        if iteration % 200 == 0:
                            print(f"[MACRO] defence machine raised "
                                  f"{type(e).__name__}: {e}")
                for u in my_army:
                    if u.tag in smpc_acted_tags or u.tag in def_acted:
                        continue
                    if due or u.is_idle:
                        u.attack(tpos)
            elif home_threat is not None:
                # SMPC also runs in defense — without this, SMPC only
                # fires when attack_launched=True (offensive push),
                # and Hard AI rushes happen in the defensive phase
                # leaving the bot with the per-unit-trickle fallback.
                # The dispatcher's micro.step() picks ATTACK and
                # commands ALL units to engage the threat centroid
                # via SMPC's attack-move-to-enemy-centroid action.
                defense_acted: set = set()
                try:
                    defense_acted = self.micro.step(
                        self, my_army, home_threat,
                        skip_tags=smpc_acted_tags,
                        enemy_units=near_enemies)
                except Exception as e:
                    if iteration % 200 == 0:
                        print(f"[MACRO] defense micro raised {e}")
                skip = smpc_acted_tags | defense_acted
                # Fallback: idle units that SMPC didn't claim attack
                # the closest threat (covers the case when SMPC is
                # disabled, no enemies in vision, or returns empty).
                for u in my_army.idle:
                    if u.tag in skip:
                        continue
                    u.attack(home_threat)
            else:
                # Regrouping — rally idle units to home so they don't
                # auto-mine or wander. Tried rally-to-ramp-top as a
                # forward defensive position; regressed (3/22 → 9/22)
                # because it made the bot too passive (sat at ramp,
                # never attacked out). Reverting to start_location.
                rally = openings.rally_point(self) or self.start_location
                # First-wave hold (W_RALLY_RAMP=1, off by default until
                # a batch supports it): while on one base and before
                # W_RALLY_RAMP_UNTIL, wait just inside the top of the
                # main ramp. The wave (9-13 units, 4:40-6:10) must come
                # up it, cannot see up it, and meets the whole army at
                # once instead of finding it spread round the CC. Uses
                # attack-move so units fire on the way. The old test
                # of this idea (May) used move() and no time limit.
                ramp_hold = False
                if ((os.environ.get("W_RALLY_RAMP", "0") == "1"
                        and (self.townhalls.amount <= 1
                             or os.environ.get(
                                 "W_RALLY_RAMP_ANY_BASES", "0") == "1")
                        and self.time < float(os.environ.get(
                            "W_RALLY_RAMP_UNTIL", "420")))
                        or intel.wave_incoming(self)):
                    top = self._defensive_rally_point()
                    if top is not self.start_location:
                        rally = top.towards(
                            self.start_location, float(os.environ.get(
                                "W_RALLY_RAMP_BACK", "3")))
                        ramp_hold = True
                for u in my_army.idle:
                    if u.tag in smpc_acted_tags:
                        continue
                    if ramp_hold:
                        if u.distance_to(rally) > 4.0:
                            u.attack(rally)
                    else:
                        u.move(rally)

        try:
            self._tank_siege()
        except Exception as e:
            if iteration % 200 == 0:
                print(f"[MACRO] tank siege raised {e}")

        # Raid orders go out after all other army control.
        try:
            if getattr(self, "responses", None) is not None:
                self.responses.act()
            if getattr(self, "raid", None) is not None:
                self.raid.act()
        except Exception as e:
            if iteration % 200 == 0:
                print(f"[MACRO] raid act raised {type(e).__name__}: {e}")

        # Bunker garrison — load idle marines into ready bunkers.
        try:
            if getattr(self, "defense", None) is not None:
                self.defense.garrison_step()
            self._garrison_bunkers()
        except Exception as e:
            if iteration % 200 == 0:
                print(f"[MACRO] bunker garrison raised {e}")

        # Banshee harass dispatch
        if not self._matchup_composition():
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

        # Periodic ObservationLog + ScoutPlan summary (every 30 game-sec)
        if self.time - self.last_obs_log_time >= 30.0:
            self.last_obs_log_time = self.time
            print(f"  [OBS] t={self.time:5.0f}s  "
                  f"{self.observation_log.summary()}  "
                  f"{self.scout_plan.summary()}")

    # ─── Layer 3: opponent classification (read-only) ────────

    # Milestone times we snapshot at. Picked to cover transitions
    # ("did we know by 2:00?", "did we know by 4:00?", ...). The
    # classifier still runs every step for the live belief, but we
    # only persist snapshots at these times.
    _CLASSIFY_MILESTONES_S = (60, 120, 180, 240, 360, 480, 600)

    def _classify_periodic(self):
        # Run the classifier at most once every 5 game-seconds; cheap,
        # but no need to recompute every step.
        if self.time - self.last_classify_time < 5.0:
            return
        self.last_classify_time = self.time
        try:
            result = self.opponent_classifier.classify(
                self.observation_log, game_time=self.time)
        except Exception as e:
            print(f"[CLASSIFY] error {type(e).__name__}: {e}")
            return
        # Snapshot at first crossing of each milestone
        t = int(self.time)
        for ms in self._CLASSIFY_MILESTONES_S:
            if t >= ms and ms not in self.classification_history:
                self.classification_history[ms] = result
                # Mirror into game_log
                if (self.game_log is not None
                        and ms not in self._gl_l3_milestones_emitted):
                    self._gl_l3_milestones_emitted.add(ms)
                    try:
                        belief = dict(getattr(result, "belief", {}) or {})
                        if belief:
                            top = max(belief.items(), key=lambda kv: kv[1])
                            self.game_log.emit_l3(
                                t=float(self.time),
                                top_class=top[0],
                                conf=float(top[1]),
                                belief=belief,
                            )
                    except Exception:
                        pass

    # ─── ScoutPlan command dispatch ───────────────────────────

    async def _dispatch_scout_commands(self):
        """Translate scout commands into real unit.move calls.

        Source switches between ScoutPlan (fixed-trigger, baseline) and
        ScoutOptimizer (Layer 1 v2, J/cost picker over NL-spec library)
        based on the SCOUT_OPTIMIZER_DISABLE env var.

        We re-issue the move every tick (rather than only on dispatch)
        so the scout doesn't get stuck on auto-mining when the worker
        idles after arriving. The cost is tiny — one Move command per
        active mission per step."""
        try:
            if self.scout_optimizer_disabled:
                cmds = self.scout_plan.step(self, self.observation_log)
            else:
                cmds = self.scout_optimizer.step(self, self.observation_log)
        except Exception as e:
            print(f"[SCOUT] step raised {type(e).__name__}: {e}")
            return
        for cmd in cmds:
            unit = self.units.find_by_tag(cmd.unit_tag)
            if unit is None:
                # Could be a worker that auto-mining no longer surfaces
                # via .units; fall back to scanning workers
                unit = self.workers.find_by_tag(cmd.unit_tag)
            if unit is None:
                continue
            try:
                unit.move(Point2(cmd.target_xy))
            except Exception:
                pass

    # ─── Universals (depot lower, OC, MULEs) ──────────────────

    def _active_race_plan(self, phase: Phase) -> Optional[RaceBuildPlan]:
        """Resolve the active RaceBuildPlan based on enemy race + obs.
        Returns None if disabled or race unknown — caller falls back
        to phase defaults."""
        if os.environ.get("W_RACE_PLAN_DISABLE", "0") == "1":
            return None
        # Legacy rule: the anti_air phase replaces the matchup plan
        # ("it's already specialized"). Nov 2026, 132 ladder-map games:
        # that phase is entered in 120 of them at 8-10 minutes (any
        # Starport or Raven is enough), has no exit, and builds
        # marines + 8 Vikings. So the TvT plan's tanks and marauders
        # were never built -- not one Siege Tank in 132 games -- and
        # the anti-mech plan could not trigger. With a matchup
        # Composition (mining/strategy.py) the plan always decides and
        # Vikings are fitted to the enemy's air (_fit_vikings).
        if (phase.unit_weights.get(UnitTypeId.VIKINGFIGHTER, 0) >= 1.5
                and not self._matchup_composition()):
            return None
        try:
            opp = self.observation_log.enemy_race_inferred()
        except Exception:
            opp = None
        if opp is None:
            return None
        try:
            return _pick_race_plan(opp, self.observation_log,
                                    float(self.time))
        except Exception:
            return None

    def _matchup_composition(self) -> bool:
        """True when the active Strategy's Composition gives the army to
        the matchup plan for this enemy race (W_COMP_MATCHUP_RACES, e.g.
        "PTZ"; empty = the legacy phase override)."""
        races = os.environ.get("W_COMP_MATCHUP_RACES", "")
        if not races:
            return False
        try:
            opp = self.observation_log.enemy_race_inferred()
        except Exception:
            opp = None
        return bool(opp) and opp in races

    # How much anti-air each enemy flyer calls for, in Vikings. Medivacs,
    # Ravens, Overlords, Observers and Warp Prisms need none: those were
    # what tripped the old phase.
    _AIR_NEED = {
        "battlecruiser": 3.0, "carrier": 3.0, "mothership": 3.0,
        "tempest": 2.5, "broodlord": 2.0, "colossus": 1.5,
        "voidray": 1.0, "liberator": 1.0, "liberatorag": 1.0,
        "banshee": 1.0, "vikingfighter": 1.0, "corruptor": 1.0,
        "phoenix": 0.5, "oracle": 0.5, "mutalisk": 0.25,
    }

    def _enemy_air_need(self) -> float:
        need = 0.0
        try:
            for name, obs in self.observation_log.units.items():
                w = self._AIR_NEED.get(name.lower())
                if w:
                    need += w * max(int(obs.max_count_seen), 0)
        except Exception:
            pass
        return need

    def _fit_vikings(self, target: Dict, weights: Dict):
        """W_VIKINGS=scaled: Vikings follow the enemy's real air power
        (W_VIKING_PER_AIR, default 1.0, capped at W_VIKING_MAX 12)
        instead of a fixed count. No air seen = no Vikings; the 600
        minerals and 300 gas go into the ground army."""
        if os.environ.get("W_VIKINGS", "plan") != "scaled":
            return target, weights
        need = self._enemy_air_need()
        want = min(int(float(os.environ.get("W_VIKING_MAX", "12"))),
                   int(-(-need * float(
                       os.environ.get("W_VIKING_PER_AIR", "1.0")) // 1)))
        target = dict(target)
        weights = dict(weights)
        target[UnitTypeId.VIKINGFIGHTER] = max(want, 0)
        if want <= 0:
            weights[UnitTypeId.VIKINGFIGHTER] = 0.0
        else:
            weights[UnitTypeId.VIKINGFIGHTER] = max(
                weights.get(UnitTypeId.VIKINGFIGHTER, 0.0), 0.9)
        return target, weights

    def _fit_medivacs(self, target: Dict) -> Dict:
        """W_MEDIVAC_PER_BIO (0 = off): ask for at least this many
        Medivacs per Marine + Marauder we own, up to W_MEDIVAC_MAX (10).

        Nov 2026, replays: expert Terrans with a bio army have 1.2-1.4
        Medivacs per 10 bio from 8:00 on (4 Medivacs with 30 bio at
        10:00) and the first one at 5:50. Our bot had 0.3-0.5 per 10
        (1-2 Medivacs with 55 bio at 10:00), first at 7:20-8:00: the
        plans do ask for 3 per 24 bio, but spare money goes into
        Marines from every idle Barracks, so bio outruns the mix."""
        per = float(os.environ.get("W_MEDIVAC_PER_BIO", "0"))
        if per <= 0:
            return target
        bio = (self.units(UnitTypeId.MARINE).amount
               + self.units(UnitTypeId.MARAUDER).amount)
        want = min(int(float(os.environ.get("W_MEDIVAC_MAX", "10"))),
                   int(bio * per))
        if want > target.get(UnitTypeId.MEDIVAC, 0):
            target = dict(target)
            target[UnitTypeId.MEDIVAC] = want
        return target

    def _tank_siege(self) -> None:
        """W_TANK_SIEGE=1: Siege Tanks siege when ground targets are in
        siege range and nothing is on top of them, and unsiege a few
        seconds after the last target is gone. Without this the tanks
        the matchup plans ask for fight at range 7 with a third of
        their damage."""
        if os.environ.get("W_TANK_SIEGE", "0") != "1":
            return
        tanks = self.units(UnitTypeId.SIEGETANK)
        sieged = self.units(UnitTypeId.SIEGETANKSIEGED)
        if not tanks.exists and not sieged.exists:
            return
        from . import micro_data as _md
        ground = [e for e in self.enemy_units
                  if not e.is_flying and _md.is_combat(e.type_id.name)]
        static = [s for s in self.enemy_structures
                  if s.type_id.name in ("BUNKER", "PHOTONCANNON",
                                        "SPINECRAWLER", "PLANETARYFORTRESS",
                                        "SHIELDBATTERY")]
        targets = ground + static
        now = float(self.time)
        seen = getattr(self, "_tank_seen_t", None)
        if seen is None:
            seen = self._tank_seen_t = {}
        r_siege = float(os.environ.get("W_TANK_SIEGE_RANGE", "12.5"))
        # W_TANK_VS_TANK=1 (off until tested in games): one sieged enemy
        # tank inside our siege range is reason enough to siege. Arena,
        # Nov 28 2026: with the two-target rule, seven of our tanks
        # drove one at a time into four sieged tanks (range 13 against
        # 7 unsieged) and all died without killing one.
        duel = os.environ.get("W_TANK_VS_TANK", "0") == "1"
        for t in tanks:
            near = [e for e in targets if e.distance_to(t) <= r_siege]
            close = any(e.distance_to(t) <= 4.0 for e in ground)
            if duel and not close and any(
                    e.type_id == UnitTypeId.SIEGETANKSIEGED
                    and e.distance_to(t) <= 13.0 for e in ground):
                t(AbilityId.SIEGEMODE_SIEGEMODE)
                seen[t.tag] = now
                continue
            if len(near) >= int(float(os.environ.get(
                    "W_TANK_SIEGE_MIN", "2"))) and not close:
                t(AbilityId.SIEGEMODE_SIEGEMODE)
                seen[t.tag] = now
        for t in sieged:
            if any(e.distance_to(t) <= r_siege + 1.5 for e in targets):
                seen[t.tag] = now
            elif now - seen.get(t.tag, now) > float(os.environ.get(
                    "W_TANK_UNSIEGE_S", "3")):
                t(AbilityId.UNSIEGE_UNSIEGE)
            elif t.tag not in seen:
                seen[t.tag] = now

    def _race_adjusted_target(self, phase: Phase) -> Dict[UnitTypeId, int]:
        """Returns phase.target_composition unchanged. Race adjustment
        is now applied via unit_weights (see _race_adjusted_weights),
        which the LP uses as a soft preference. Adjusting target_comp
        directly was too aggressive — macro_hard22c (race-target run)
        produced max_army=18 in losses (vs 27-29 baseline) because
        target_marauder=12 hit the techlab bottleneck."""
        return dict(phase.target_composition)

    def _race_adjusted_weights(self, phase: Phase) -> Dict[UnitTypeId, float]:
        """Race-aware unit_weights. The LP maximizes a weighted sum;
        bumping a weight makes the LP pick more of that unit *within
        the constraints it can satisfy*. This is the soft-injection
        pattern AlphaStar uses (KL toward race-statistic z).

        Disabled by W_RACE_WEIGHTS_DISABLE=1.
        """
        weights = dict(phase.unit_weights)
        if os.environ.get("W_RACE_WEIGHTS_DISABLE", "0") == "1":
            return weights
        try:
            opp = self.observation_log.enemy_race_inferred()
        except Exception:
            opp = None
        if opp is None:
            return weights
        # Don't override pure anti-air phase — those weights are
        # already specialized.
        if weights.get(UnitTypeId.VIKINGFIGHTER, 0) >= 1.5:
            return weights
        if opp == "P":
            # vs Protoss: bump Marauder (anti-armored Stalker/Immortal),
            # bump Viking (anti-Colossus/Tempest). Marines stay strong.
            weights[UnitTypeId.MARAUDER] = max(
                weights.get(UnitTypeId.MARAUDER, 0), 1.0)
            weights[UnitTypeId.VIKINGFIGHTER] = max(
                weights.get(UnitTypeId.VIKINGFIGHTER, 0), 0.6)
        elif opp == "T":
            # vs Terran: Marauder mirror, Viking for their Medivacs/Vikings.
            weights[UnitTypeId.MARAUDER] = max(
                weights.get(UnitTypeId.MARAUDER, 0), 1.0)
            weights[UnitTypeId.VIKINGFIGHTER] = max(
                weights.get(UnitTypeId.VIKINGFIGHTER, 0), 0.6)
        # vs Z: keep W_BIO defaults (Marine 1.0 dominant)
        return weights

    def _enemy_obs_snapshot(self) -> Dict[str, Any]:
        """Compact summary of enemy state for the snapshot event.
        Used by Claude to verify rush detection AND for post-hoc
        analysis of when we should have known X.
        """
        out: Dict[str, Any] = {}
        try:
            log = self.observation_log
            # Race
            r = log.enemy_race_inferred()
            if r:
                out["race"] = r
            # Top enemy unit types we've seen by max_count_seen
            unit_counts = {
                t: o.max_count_seen
                for t, o in log.units.items()
                if o.max_count_seen > 0
            }
            top = sorted(unit_counts.items(), key=lambda kv: -kv[1])[:6]
            if top:
                out["units"] = dict(top)
            # Did we see their natural?
            if log.natural_taken_time is not None:
                out["nat_t"] = round(float(log.natural_taken_time), 1)
            if log.third_taken_time is not None:
                out["third_t"] = round(float(log.third_taken_time), 1)
            # Closest visible enemy combat unit distance to home
            try:
                threats = self.enemy_units.filter(
                    lambda u: u.can_attack and not u.is_structure
                              and not u.is_worker
                )
                if threats.exists:
                    closest = threats.closest_to(self.start_location)
                    out["closest_dist"] = round(
                        float(closest.distance_to(self.start_location)), 1)
            except Exception:
                pass
        except Exception:
            pass
        return out

    def _per_cc_workers(self):
        """Return list of {pos, a, i} dicts per townhall. Used by the
        snapshot event so Claude can see over/under-saturation."""
        out = []
        try:
            for th in self.townhalls:
                try:
                    out.append({
                        "pos": [round(float(th.position.x), 1),
                                 round(float(th.position.y), 1)],
                        "a": int(getattr(th, "assigned_harvesters", 0)),
                        "i": int(getattr(th, "ideal_harvesters", 16)),
                    })
                except Exception:
                    continue
        except Exception:
            pass
        return out

    async def _rebalance_workers(self):
        """Transfer at most one SCV per call from over-saturated to
        under-saturated townhalls. Discovered via hand-watched g003:
        bot left ~3 extra workers at home_main while natural was
        under-saturated. Disabled by W_REBALANCE_DISABLE=1."""
        if os.environ.get("W_REBALANCE_DISABLE", "0") == "1":
            return
        ths = list(self.townhalls.ready)
        if len(ths) < 2:
            return
        over: List = []
        under: List = []
        for th in ths:
            try:
                a = int(th.assigned_harvesters)
                i = int(th.ideal_harvesters)
            except (AttributeError, TypeError):
                continue
            if a > i + 1:
                over.append(th)
            elif a < i - 1:
                under.append(th)
        if not over or not under:
            return
        # Transfer one mineral worker per call (avoid disrupting build)
        src = over[0]
        dst = under[0]
        try:
            mins_dst = self.mineral_field.closer_than(10, dst)
        except Exception:
            return
        if not mins_dst:
            return
        # Find an SCV at the src that's mining (not building / repairing)
        src_workers = self.workers.closer_than(8, src)
        if not src_workers:
            return
        scv = None
        for w in src_workers:
            try:
                # Skip workers that are constructing or repairing
                if w.is_constructing_scv:
                    continue
            except AttributeError:
                pass
            scv = w
            break
        if scv is None:
            return
        try:
            scv.gather(mins_dst.closest_to(dst))
        except Exception:
            pass

    # Combat-unit type names for rush detection. Aggressive units pros
    # produce in rushes vs Terran — keep this conservative (false-pos
    # is OK, false-neg costs us the game).
    _RUSH_UNIT_NAMES = frozenset({
        "Zergling", "Baneling", "Roach", "Ravager", "Hydralisk",
        "Zealot", "Stalker", "Adept", "DarkTemplar",
        "Marine", "Marauder", "Reaper", "Hellion",
    })

    def _rush_signals(self) -> Dict[str, Any]:
        """Compute observation-based rush detection. Returns a dict
        with per-signal booleans + the OR'd verdict. Logged into
        snapshot so post-hoc analysis can verify which signals fire
        when.

        Only uses DIRECT observation of enemy combat units near our
        base. Earlier signals based on 'haven't seen enemy natural
        yet' / 'count of seen combat units' fired in 22/22 games
        because they conflate 'haven't scouted' with 'enemy is
        rushing.' Direct-observation signals fire only when we
        actually see threat at our doorstep.
        """
        sig: Dict[str, Any] = {
            "close_enemy": False,
            "midfield_enemy": False,
            "verdict": False,
        }
        # No need to detect rushes after t=360 — the response window
        # has passed.
        if self.time > float(os.environ.get("W_RUSH_WINDOW_T", "360")):
            return sig
        # Signal 1: enemy combat unit within 35u of our start.
        radius_close = float(os.environ.get("W_RUSH_HOME_RADIUS", "35"))
        try:
            threats_close = self.enemy_units.filter(
                lambda u: u.can_attack and not u.is_structure
                          and not u.is_worker
                          and u.distance_to(self.start_location) < radius_close
            )
            sig["close_enemy"] = bool(threats_close.exists)
        except Exception:
            pass
        # Signal 2: ≥3 enemy combat units in our half (within 60u of
        # start_location). Catches en-route rushes before they hit home.
        radius_half = float(os.environ.get("W_RUSH_HALF_RADIUS", "60"))
        try:
            threats_half = self.enemy_units.filter(
                lambda u: u.can_attack and not u.is_structure
                          and not u.is_worker
                          and u.distance_to(self.start_location) < radius_half
            )
            sig["midfield_enemy"] = (threats_half.amount >= 3)
        except Exception:
            pass
        sig["verdict"] = bool(sig["close_enemy"] or sig["midfield_enemy"])
        return sig

    def _is_rush_threat(self) -> bool:
        return bool(self._rush_signals()["verdict"])

    def _defensive_rally_point(self):
        """Return the position our defending army should rally to. For
        Terran on standard maps this is the top of the main base ramp:
        forward-positioned (vision down the ramp), choke advantage,
        and units there can intercept rushes before they reach
        production buildings.

        Falls back to start_location if main_base_ramp isn't available
        (some maps have flat starts).
        """
        try:
            ramp = self.main_base_ramp
            if ramp is not None:
                top = getattr(ramp, "top_center", None)
                if top is not None:
                    return top
        except Exception:
            pass
        return self.start_location

    def _race_timing(self, need: float):
        """W_RACE_TIMING=1: (ratio needed to launch, hold) by enemy race
        and clock. Median army value of the Very Hard AI in 66 games
        (Nov 28 2026) at 6 / 8 / 10 / 12 min: Zerg 1,400 / 2,700 /
        3,800 / 3,800 (it builds workers first); Protoss 2,300 / 4,100
        / 6,100 / 5,450; ours 1,100 / 2,800 / 4,200 / 5,400. So:
          Protoss  no attack before W_RT_P_HOLD (720 s): its army peaks
                   at ten minutes and ours passes it at twelve;
          Zerg     between W_RT_Z_FROM (360) and W_RT_Z_UNTIL (540) the
                   bar drops to W_RT_Z_RATIO (1.5): press while its
                   army is the smallest and its upgrades are not in;
          Terran   unchanged."""
        try:
            race = self.observation_log.enemy_race_inferred()
        except Exception:
            race = None
        r = str(race or "")[:1].upper()
        t = float(self.time)
        hold = False
        if r == "P" and t < float(os.environ.get("W_RT_P_HOLD", "720")):
            hold = True
        elif (r == "Z" and float(os.environ.get("W_RT_Z_FROM", "360")) <= t
                < float(os.environ.get("W_RT_Z_UNTIL", "540"))):
            need = min(need, float(os.environ.get("W_RT_Z_RATIO", "1.5")))
        key = (r, hold, need)
        if key != getattr(self, "_rt_last", None):
            self._rt_last = key
            if self.game_log is not None and (hold or r == "Z"):
                try:
                    self.game_log._write({
                        "kind": "race_timing", "t": round(t, 1), "race": r,
                        "hold": hold, "need": round(need, 2)})
                except Exception:
                    pass
        return need, hold

    def _closest_enemy_near_home(self, radius: float = 30.0):
        """Return the closest enemy unit (any kind: scout, combat, etc.)
        within `radius` of any of our townhalls, or None.

        Used by the home-defense rule so idle marines engage scouts /
        early aggressive units instead of standing by while the enemy
        walks into our base. Scouts (workers) included on purpose —
        even a single SCV scout in our base costs us info if we let
        it leave."""
        try:
            ths = list(self.townhalls)
            if not ths:
                ths = [self.start_location]
            best = None
            best_d = float("inf")
            for u in self.enemy_units:
                if u.is_flying and not u.can_attack:
                    # Skip overlords / observer over our base — not
                    # worth pulling marines off rally
                    continue
                for th in ths:
                    try:
                        d = u.distance_to(th.position
                                            if hasattr(th, "position")
                                            else th)
                    except Exception:
                        continue
                    if d < radius and d < best_d:
                        best_d = d
                        best = u
            return best
        except Exception:
            return None

    def _scv_emergency_defense(self) -> set:
        """Pull SCVs to defend when 3+ enemy combat units harass a
        townhall. v3 g007 had a 22 → 1 SCV death spiral over 3 min
        while the bot kept mining; same pattern in g014. Tracks which
        SCVs were pulled so they don't get unilaterally re-tasked.
        Disable with W_SCV_DEFEND_DISABLE=1."""
        if os.environ.get("W_SCV_DEFEND_DISABLE", "0") == "1":
            return set()
        pulled: set = set()
        if not self.townhalls.exists or not self.workers.exists:
            return pulled
        # Anything other than combat units shouldn't trigger an SCV
        # pull (an Overlord overhead doesn't justify abandoning mining).
        non_combat = {UnitTypeId.SCV, UnitTypeId.PROBE, UnitTypeId.DRONE,
                       UnitTypeId.OVERLORD, UnitTypeId.OVERSEER,
                       UnitTypeId.OBSERVER, UnitTypeId.MULE,
                       UnitTypeId.LARVA, UnitTypeId.EGG}
        threshold_n = int(os.environ.get("W_SCV_DEFEND_N", "3"))
        threshold_r = float(os.environ.get("W_SCV_DEFEND_R", "12.0"))
        n_pull = int(os.environ.get("W_SCV_DEFEND_PULL", "6"))
        for th in self.townhalls:
            threats = [u for u in self.enemy_units
                        if u.type_id not in non_combat
                        and not (u.is_flying and not u.can_attack)
                        and u.distance_to(th.position) <= threshold_r]
            if len(threats) < threshold_n:
                continue
            closest = min(threats,
                           key=lambda e: e.distance_to(th.position))
            try:
                ordered = self.workers.sorted(
                    lambda w: w.distance_to(th.position))
            except Exception:
                continue
            for w in ordered[:n_pull]:
                try:
                    w.attack(closest.position)
                    pulled.add(w.tag)
                except Exception:
                    pass
        return pulled

    _RESERVE_EXEMPT = frozenset({
        UnitTypeId.COMMANDCENTER, UnitTypeId.SCV, UnitTypeId.SUPPLYDEPOT,
        UnitTypeId.ORBITALCOMMAND})

    def can_afford(self, item_id, check_supply_cost: bool = True) -> bool:
        """BotAI.can_afford, minus the expansion fund. While a scheduled
        Command Center is owed, `_reserve_min` minerals are off limits
        to everything except the CC itself, workers, depots and the
        Orbital upgrade. Without this the planner spent every mineral as
        it arrived and the "fast" expansion went down at 3:20-4:40."""
        res = getattr(self, "_reserve_min", 0)
        if res > 0 and item_id not in self._RESERVE_EXEMPT:
            try:
                if self.calculate_cost(item_id).minerals > self.minerals - res:
                    return False
            except Exception:
                pass
        # Barracks first (W_RAX_FIRST=1, set by mining/defense.py): from
        # the first depot until the first Barracks is ordered, its 150
        # minerals are kept from everything but the Barracks and SCVs.
        res = getattr(self, "_reserve_first_rax", 0)
        if res > 0 and item_id not in (UnitTypeId.BARRACKS, UnitTypeId.SCV):
            try:
                if self.calculate_cost(item_id).minerals > self.minerals - res:
                    return False
            except Exception:
                pass
        # First Starport on time (W_PROD_STARPORT_FIRST=1, see
        # _expert_structures): its 150 minerals / 100 gas are kept from
        # everything but the Starport, SCVs, depots and the town hall.
        res = getattr(self, "_reserve_tech", None)
        if res and item_id not in self._TECH_RESERVE_EXEMPT:
            try:
                c = self.calculate_cost(item_id)
                if c.minerals > self.minerals - res[0] or (
                        c.vespene > 0
                        and c.vespene > self.vespene - res[1]):
                    return False
            except Exception:
                pass
        return super().can_afford(item_id, check_supply_cost)

    _TECH_RESERVE_EXEMPT = frozenset({
        UnitTypeId.STARPORT, UnitTypeId.SCV, UnitTypeId.SUPPLYDEPOT,
        UnitTypeId.COMMANDCENTER, UnitTypeId.ORBITALCOMMAND,
        UnitTypeId.BUNKER})

    def _gas_throttle(self) -> None:
        """Stop mining gas nobody is spending (W_GAS_THROTTLE=1).

        Nov 2026, ladder maps: 480-570 gas banked at 6:00 with under
        100 minerals, in every configuration. The marine/marauder army
        needs little gas, yet every base got two refineries and six
        workers on them. While gas is above W_GAS_HIGH (300) and above
        the mineral bank, all but W_GAS_KEEP (1) refineries are closed:
        their workers go to minerals and no new refinery is built.
        Reopens below W_GAS_LOW (100)."""
        if os.environ.get("W_GAS_THROTTLE", "0") != "1":
            self._gas_closed = False
            return
        gas, mins = float(self.vespene), float(self.minerals)
        closed = getattr(self, "_gas_closed", False)
        if not closed and gas >= float(os.environ.get(
                "W_GAS_HIGH", "300")) and gas > mins:
            closed = True
        elif closed and gas <= float(os.environ.get("W_GAS_LOW", "100")):
            closed = False
        if closed != getattr(self, "_gas_closed", False):
            self._gas_closed = closed
            if self.game_log is not None:
                self.game_log._write({
                    "kind": "gas_throttle", "t": round(float(self.time), 1),
                    "closed": closed, "gas": gas, "min": mins})
        if not closed:
            return
        refs = sorted(self.gas_buildings.ready, key=lambda r: r.tag)
        keep = int(float(os.environ.get("W_GAS_KEEP", "1")))
        shut = {r.tag for r in refs[keep:]}
        if not shut or not self.townhalls.ready.exists:
            return
        for w in self.workers:
            if w.order_target in shut:
                th = self.townhalls.ready.closest_to(w)
                mfs = self.mineral_field.closer_than(10, th)
                if mfs.exists:
                    w.gather(mfs.closest_to(w))

    def _expand_schedule(self):
        """Game times at which the 2nd, 3rd, ... base are due, from
        W_EXPAND_SCHEDULE ("100,300,540"). Empty = no schedule (the
        race-timed second base only). Expert Terrans (12,957 games of
        10+ minutes): second base at a median 1:44, third at 4:58,
        44 workers at 6:00; our bot had 28-30 workers and two bases."""
        raw = os.environ.get("W_EXPAND_SCHEDULE", "")
        try:
            return [float(x) for x in raw.split(",") if x.strip()]
        except ValueError:
            return []

    def _expand_min_t(self) -> float:
        """Earliest game time for the second Command Center, by enemy
        race. Nov 2026, 88 games each way: expanding at 200 s vs 345 s
        won P 28% -> 54%, T 48% -> 37%, Z 48% -> 28%. So only Protoss
        gets the late expansion. W_EXPAND_FORCE_T overrides every race;
        W_EXPAND_T_P / _T / _Z override one. Race is inferred from the
        first sighting (~25 s); unknown uses the early time."""
        allr = os.environ.get("W_EXPAND_FORCE_T")
        if allr is not None:
            return float(allr)
        ov = openings.expand_time_override()
        if ov is not None:
            return ov
        race = None
        try:
            race = self.observation_log.enemy_race_inferred()
        except Exception:
            pass
        default = {"P": "345", "T": "200", "Z": "200"}.get(race, "200")
        return float(os.environ.get(f"W_EXPAND_T_{race}", default))

    async def _build_expansion(self):
        """Force 2nd Command Center after a time threshold if still
        on one base. Hand-watched replay analysis (hard_run2/g003)
        showed never-expanded for the entire game while the enemy
        expanded — top systemic failure. Disabled by W_EXPAND_DISABLE=1.

        Cooldown of W_EXPAND_COOLDOWN_S (default 25s) between attempts
        prevents the bot from spamming `self.build` while the SCV is
        en-route (already_pending() can briefly return 0 in that window
        causing a runaway loop — observed in macro_hard/g002 with 854
        CC build commands queued).

        Rush gate (Fix C): suspend expansion when enemy combat units
        are near home, regardless of cooldown / timing.
        """
        if os.environ.get("W_EXPAND_DISABLE", "0") == "1":
            return
        self._reserve_min = 0
        dfn = getattr(self, "defense", None)
        if dfn is not None and not dfn.expansion_allowed():
            return                # a rush is expected: army first
        sched = self._expand_schedule()
        if sched:
            await self._expand_on_schedule(sched)
            return
        # Default raised 200 -> 345 (Nov 2026, 308 games): the enemy's
        # first wave arrives at ~4:40-5:00. Games whose second CC went
        # down at 6:00 or later won 54% (15/28); earlier ones 26%. The
        # 400 minerals are 8 marines when they are needed most.
        if not intel.expansion_safe(
                self, getattr(self, "_last_my_army", []),
                self._expand_min_t()):
            return
        if self._is_rush_threat():
            if self.game_log is not None and not getattr(
                    self, "_gl_rush_emitted", False):
                self._gl_rush_emitted = True
                # Quick lightweight emit; reuse build event with a
                # synthetic 'what'.
                try:
                    self.game_log._write({
                        "kind": "rush_detected",
                        "t": round(float(self.time), 1),
                    })
                except Exception:
                    pass
            print(f"[MACRO] EXPAND-SUSPEND at t={self.time:.0f}s "
                  f"(rush threat near home)")
            return
        cooldown = float(os.environ.get("W_EXPAND_COOLDOWN_S", "25"))
        if (self.time - getattr(self, "_last_expand_attempt", -1e9)
                < cooldown):
            return
        n_cc_total = (self.townhalls.amount
                       + self.already_pending(UnitTypeId.COMMANDCENTER))
        if n_cc_total >= 2:
            return
        if not self.can_afford(UnitTypeId.COMMANDCENTER):
            return
        try:
            location = await self.get_next_expansion()
            if location is None:
                return
            await self.build(UnitTypeId.COMMANDCENTER, near=location)
            self._last_expand_attempt = float(self.time)
            print(f"[MACRO] EXPAND at t={self.time:.0f}s "
                  f"(forced — n_cc was {n_cc_total})")
            # Don't emit_build here — on_building_construction_complete
            # will emit when the CC actually finishes. Emitting at
            # command-time would double-count and leak failed attempts.
        except Exception as e:
            print(f"[MACRO] expansion build failed: "
                  f"{type(e).__name__}: {e}")

    async def _expand_on_schedule(self, sched) -> None:
        """Take the bases the schedule says are due, and start saving
        W_EXPAND_SAVE_LEAD (25 s) before each one."""
        now = float(self.time)
        lead = float(os.environ.get("W_EXPAND_SAVE_LEAD", "25"))
        n_cc = (self.townhalls.ready.amount
                + self.already_pending(UnitTypeId.COMMANDCENTER))
        due = 1 + sum(1 for t in sched if now >= t)
        due_soon = 1 + sum(1 for t in sched if now >= t - lead)
        if n_cc >= due_soon:
            return
        if self._is_rush_threat():
            return                 # army first; no fund while under attack
        if os.environ.get("W_EXPAND_RESERVE", "1") == "1":
            self._reserve_min = 400
        if n_cc >= due:
            return                 # only saving so far
        cooldown = float(os.environ.get("W_EXPAND_COOLDOWN_S", "25"))
        if now - getattr(self, "_last_expand_attempt", -1e9) < cooldown:
            return
        if not self.can_afford(UnitTypeId.COMMANDCENTER):
            return
        try:
            location = await self.get_next_expansion()
            if location is None:
                return
            await self.build(UnitTypeId.COMMANDCENTER, near=location)
            self._last_expand_attempt = now
            print(f"[MACRO] EXPAND (schedule) at t={now:.0f}s "
                  f"bases {n_cc} -> {n_cc + 1}, due {due}")
        except Exception as e:
            print(f"[MACRO] scheduled expansion failed: "
                  f"{type(e).__name__}: {e}")

    async def _build_engbay_and_upgrades(self):
        """Build 1 Engineering Bay + 1 Armory and research the L1/L2/L3
        infantry upgrades. Hand-watched analysis: zero EngBay/Armory
        built across observed games — bot never had upgrades despite
        bio-heavy comp. Disabled by W_EBAY_DISABLE=1.

        L2 and L3 weapons/armor research happens at the EngBay but
        REQUIRES Armory to exist. So we build Armory after EngBay, then
        the same EngBay grinds through L1 → L2 → L3."""
        if os.environ.get("W_EBAY_DISABLE", "0") == "1":
            return
        if self.time < float(os.environ.get("W_EBAY_T", "180")):
            return
        if not self.structures(UnitTypeId.BARRACKS).ready.exists:
            return
        dfn = getattr(self, "defense", None)
        if dfn is not None and dfn.army_first():
            return
        # Upgrades wait for the second base (see _cap_production): on one
        # base the 275+ minerals are worth more as units or the CC.
        if (os.environ.get("W_PROD_CAP_DISABLE", "0") != "1"
                and self.townhalls.amount < 2
                and not self.structures(UnitTypeId.ENGINEERINGBAY).exists):
            return
        # 1) Build EngBay (requires Barracks)
        n_ebay_total = (self.structures(UnitTypeId.ENGINEERINGBAY).amount
                         + self.already_pending(UnitTypeId.ENGINEERINGBAY))
        if n_ebay_total < 1:
            cooldown = float(os.environ.get("W_EBAY_COOLDOWN_S", "20"))
            if (self.time - getattr(self, "_last_ebay_attempt", -1e9)
                    < cooldown):
                return
            if self.can_afford(UnitTypeId.ENGINEERINGBAY):
                try:
                    pos = self.start_location.towards(
                        self.game_info.map_center, 6)
                    await self.build(UnitTypeId.ENGINEERINGBAY, near=pos)
                    self._last_ebay_attempt = float(self.time)
                except Exception:
                    pass
            return
        # 2) Build Armory (requires Factory). Enables L2 / L3 research.
        # DEFAULT OFF — macro_hard2 N=10 showed Armory-tax may regress
        # win rate vs Hard (50% → 30%, p=0.18 within noise). Re-enable
        # via W_ARMORY_DISABLE=0 when running longer-game tests.
        n_armory = (self.structures(UnitTypeId.ARMORY).amount
                     + self.already_pending(UnitTypeId.ARMORY))
        # Re-enabled by default — macro_hard22 N=22 showed losses are
        # LONGER games (913s avg) which gives upgrade research time
        # to pay off. The Armory tax is acceptable in slow attrition.
        armory_disabled = os.environ.get("W_ARMORY_DISABLE", "0") == "1"
        if (not armory_disabled
                and n_armory < 1
                and self.structures(UnitTypeId.FACTORY).ready.exists):
            cooldown = float(os.environ.get("W_ARMORY_COOLDOWN_S", "20"))
            if (self.time - getattr(self, "_last_armory_attempt", -1e9)
                    >= cooldown):
                if self.can_afford(UnitTypeId.ARMORY):
                    try:
                        pos = self.start_location.towards(
                            self.game_info.map_center, 6)
                        await self.build(UnitTypeId.ARMORY, near=pos)
                        self._last_armory_attempt = float(self.time)
                    except Exception:
                        pass
        # 2b) W_LATE_SPEND=1: a second Engineering Bay once on two
        # bases, so weapons and armour are researched side by side.
        late = self._late_spend()
        if (late and n_ebay_total == 1
                and self.time >= float(os.environ.get("W_LATE_EBAY2_T", "420"))
                and self.townhalls.ready.amount >= 2
                and self.minerals >= 250
                and self.time - getattr(self, "_last_ebay_attempt", -1e9) >= 20):
            try:
                pos = self.start_location.towards(
                    self.game_info.map_center, 8)
                await self.build(UnitTypeId.ENGINEERINGBAY, near=pos)
                self._last_ebay_attempt = float(self.time)
            except Exception:
                pass
        # 3) Research upgrades from the active plan's research_priority
        #    list (in order). This includes Stim/Combat Shield (at
        #    rax techlab), Concussive Shells (at rax techlab),
        #    Cloak/Hyperflight (at starport techlab), and infantry
        #    weapons/armor L1/L2/L3 (at engbay; L2/L3 require Armory).
        plan_priority: List = []
        try:
            plan = self._active_race_plan_unconditional()
            if plan is not None:
                plan_priority = list(plan.research_priority)
        except Exception:
            pass
        if not plan_priority:
            # Default: weapons/armor only
            plan_priority = [
                UpgradeId.TERRANINFANTRYWEAPONSLEVEL1,
                UpgradeId.TERRANINFANTRYARMORSLEVEL1,
                UpgradeId.TERRANINFANTRYWEAPONSLEVEL2,
                UpgradeId.TERRANINFANTRYARMORSLEVEL2,
            ]
        rsp = getattr(self, "responses", None)
        if rsp is not None:
            plan_priority = rsp.research() + plan_priority
        if late:
            # every plan goes on to level 3, and tanks get their guns
            for up in (UpgradeId.TERRANINFANTRYWEAPONSLEVEL1,
                       UpgradeId.TERRANINFANTRYARMORSLEVEL1,
                       UpgradeId.TERRANINFANTRYWEAPONSLEVEL2,
                       UpgradeId.TERRANINFANTRYARMORSLEVEL2,
                       UpgradeId.TERRANINFANTRYWEAPONSLEVEL3,
                       UpgradeId.TERRANINFANTRYARMORSLEVEL3):
                if up not in plan_priority:
                    plan_priority.append(up)
            n_tank = (self.units(UnitTypeId.SIEGETANK).amount
                      + self.units(UnitTypeId.SIEGETANKSIEGED).amount)
            if n_tank >= 3 and self.vespene >= 300:
                plan_priority += [UpgradeId.TERRANVEHICLEWEAPONSLEVEL1,
                                  UpgradeId.TERRANVEHICLEWEAPONSLEVEL2,
                                  UpgradeId.TERRANVEHICLEWEAPONSLEVEL3]
        await self._research_in_priority_order(plan_priority)

    def _late_spend(self) -> bool:
        """W_LATE_SPEND=1: put a large bank to work.

        880 games vs Harder (Nov 28 2026): games over by 18:00 were won
        84%, games still going at 18:00 only 32%. In those long games
        the bank was 3,000-7,000 at 14:00-18:00 and over 10,000 later
        (Zerg games: 13,000 minerals at 26:00) on 8-12 Barracks, one
        Factory and one Engineering Bay, with supply at 150-170 in the
        losses: income was larger than the buildings could spend. With
        this switch a second Engineering Bay is built on two bases, all
        infantry upgrades go to level 3, tanks get vehicle weapons, and
        while more than W_LATE_BANK (800) minerals are banked after
        W_LATE_T (7:00) another Barracks may be added beyond the
        per-base cap (up to W_LATE_RAX_MAX 16), and a Factory (up to 3,
        not against Zerg) when gas is over 500."""
        return os.environ.get("W_LATE_SPEND", "0") == "1"

    def _active_race_plan_unconditional(self) -> Optional[RaceBuildPlan]:
        """Same as _active_race_plan but doesn't check the phase
        Viking-weight gate (so research kicks in even during anti_air
        phase). Used for upgrade research only."""
        if os.environ.get("W_RACE_PLAN_DISABLE", "0") == "1":
            return None
        try:
            opp = self.observation_log.enemy_race_inferred()
        except Exception:
            opp = None
        if opp is None:
            return None
        try:
            return _pick_race_plan(opp, self.observation_log,
                                    float(self.time))
        except Exception:
            return None

    async def _research_in_priority_order(self, priority_list: List):
        """Research upgrades from priority_list in order. Each upgrade
        may go to engbay / rax-techlab / starport-techlab / armory.
        We only queue the first un-researched upgrade across all idle
        researchers — keeps timings predictable."""
        armory_ready = self.structures(UnitTypeId.ARMORY).ready.exists
        # L2/L3 inf weapons/armor require Armory
        L2_L3 = {
            UpgradeId.TERRANINFANTRYWEAPONSLEVEL2,
            UpgradeId.TERRANINFANTRYARMORSLEVEL2,
            UpgradeId.TERRANINFANTRYWEAPONSLEVEL3,
            UpgradeId.TERRANINFANTRYARMORSLEVEL3,
        }
        # Map upgrade → which structure researches it
        eb_upgrades = {
            UpgradeId.TERRANINFANTRYWEAPONSLEVEL1,
            UpgradeId.TERRANINFANTRYARMORSLEVEL1,
            UpgradeId.TERRANINFANTRYWEAPONSLEVEL2,
            UpgradeId.TERRANINFANTRYARMORSLEVEL2,
            UpgradeId.TERRANINFANTRYWEAPONSLEVEL3,
            UpgradeId.TERRANINFANTRYARMORSLEVEL3,
        }
        rax_tl_upgrades = {
            UpgradeId.STIMPACK,
            UpgradeId.SHIELDWALL,
            UpgradeId.PUNISHERGRENADES,
        }
        sp_tl_upgrades = {
            UpgradeId.BANSHEECLOAK,
            UpgradeId.BANSHEESPEED,
        }
        armory_upgrades = {
            UpgradeId.TERRANVEHICLEWEAPONSLEVEL1,
            UpgradeId.TERRANVEHICLEWEAPONSLEVEL2,
            UpgradeId.TERRANVEHICLEWEAPONSLEVEL3,
        }
        # Walk the priority list; skip already-done / pending; queue
        # the next un-researched upgrade on a free building.
        for up in priority_list:
            if up in self.state.upgrades:
                continue
            if self.already_pending_upgrade(up):
                continue
            if up in L2_L3 and not armory_ready:
                continue
            if not self.can_afford(up):
                continue
            # Pick the right researcher
            if up in eb_upgrades:
                buildings = self.structures(UnitTypeId.ENGINEERINGBAY).ready.idle
            elif up in rax_tl_upgrades:
                buildings = self.structures(UnitTypeId.BARRACKSTECHLAB).ready.idle
            elif up in sp_tl_upgrades:
                buildings = self.structures(UnitTypeId.STARPORTTECHLAB).ready.idle
            elif up in armory_upgrades:
                buildings = self.structures(UnitTypeId.ARMORY).ready.idle
            else:
                continue
            if not buildings.exists:
                continue
            try:
                buildings.first.research(up)
                return   # one per call to keep things slow
            except Exception:
                continue

    async def _build_static_defense(self, phase: Phase):
        """Build static defense (Bunker at natural) during defensive
        phases. Targets the 'still-trickle' Hard losses where home base
        gets overrun before army rebuild completes. Disabled by
        W_DEFENSE_DISABLE=1.

        Lightweight: only Bunker for now (Barracks-tech, no engineering
        bay required). MissileTurret/PlanetaryFortress are deferred.
        """
        if os.environ.get("W_DEFENSE_DISABLE", "0") == "1":
            return
        if self.time < float(os.environ.get("W_DEFENSE_START_T", "180")):
            return
        if not self.structures(UnitTypeId.BARRACKS).ready.exists:
            return
        # Re-enabled (default 1) now that _garrison_bunkers loads marines.
        # Earlier comment (Hard-3 0% vs Hard-2 20%): the regression was
        # because the bunker stood empty as a free-target for the enemy.
        target_bunkers = int(os.environ.get("W_BUNKER_COUNT", "1"))
        if target_bunkers <= 0:
            return
        n_bunker = self.structures(UnitTypeId.BUNKER).amount
        n_bunker_pending = self.already_pending(UnitTypeId.BUNKER)
        if n_bunker + n_bunker_pending >= target_bunkers:
            return
        if not self.can_afford(UnitTypeId.BUNKER):
            return
        # Geography-aware bunker placement: at the natural's choke
        # (or main ramp if pre-natural). Replaces the previous blind
        # `anchor.towards(enemy_start_locations[0], 6)` which g017
        # showed lands the bunker in a useless corner on Simple64.
        if self.geometry is None:
            return
        target_pos = self.geometry.bunker_placement()
        if target_pos is None:
            return
        # Record the chosen tile for the replay PNG even if the build
        # subsequently fails (placement decision is what we want to
        # see when watching the replay).
        self._geom_log["bunker_pos"] = (
            float(target_pos.x), float(target_pos.y))
        try:
            await self.build(UnitTypeId.BUNKER, near=target_pos)
        except Exception as e:
            print(f"[MACRO] static-defense build failed: "
                  f"{type(e).__name__}: {e}")

    async def _build_natural_wall(self):
        """Place 2 supply depots + 1 barracks at the natural's choke
        ramp slots, closing the worker-harass corridor that drove v3
        LOSSes (g019 lost 21 SCVs in 30s through an open natural).
        Slots come from MapAnalyzer's MDRamp.corner_walloff and
        middle_walloff_depot — the canonical Terran wall positions.
        Skips slots that already have a structure within 2u, so the
        method is idempotent. Disabled by W_WALL_NATURAL_DISABLE=1."""
        if os.environ.get("W_WALL_NATURAL_DISABLE", "0") == "1":
            return
        if self.geometry is None:
            return
        # Need at least the natural CC down (or being built) — no point
        # walling a base that doesn't exist yet.
        if (self.townhalls.amount + self.already_pending(
                UnitTypeId.COMMANDCENTER)) < 2:
            return
        # Don't lay wall in the very first 60 game-seconds; the natural
        # CC SCV needs to be in place first.
        if self.time < 90.0:
            return
        slots = self.geometry.natural_wall_slots()
        depot_slots: list = slots.get("depots") or []
        rax_slot = slots.get("barracks")
        if not depot_slots and rax_slot is None:
            return
        # Record the slot set once for the replay PNG (idempotent).
        if not self._geom_log["wall_slots"] and (depot_slots or rax_slot):
            wl = [(float(p.x), float(p.y), "depot") for p in depot_slots]
            if rax_slot is not None:
                wl.append((float(rax_slot.x), float(rax_slot.y), "rax"))
            self._geom_log["wall_slots"] = wl

        def _slot_blocked(p: Point2) -> bool:
            # Already-placed structure within 2u or pending build there.
            for s in self.structures:
                try:
                    if s.position.distance_to(p) <= 2.0:
                        return True
                except Exception:
                    continue
            for w in self.workers:
                # An SCV currently constructing at this exact tile means
                # a build order is already in flight — don't double up.
                if (w.is_constructing_scv
                        and w.position.distance_to(p) <= 2.5):
                    return True
            return False

        # Depots first (cheaper, faster build, plug the gaps).
        for slot in depot_slots:
            if _slot_blocked(slot):
                continue
            if not self.can_afford(UnitTypeId.SUPPLYDEPOT):
                return
            try:
                ok = await self.build(UnitTypeId.SUPPLYDEPOT, near=slot)
                if ok:
                    return  # one wall slot per call — avoid spam
            except Exception:
                continue
        # Then the barracks middle slot. Don't build a second rax just
        # for walling — only fill the slot if we'd be building a rax
        # anyway (LP recommended one) AND no rax is in flight.
        if (rax_slot is not None
                and not _slot_blocked(rax_slot)
                and self.lp_decision is not None
                and UnitTypeId.BARRACKS in (
                    self.lp_decision.build_structures or [])
                and self.already_pending(UnitTypeId.BARRACKS) == 0
                and self.can_afford(UnitTypeId.BARRACKS)):
            try:
                await self.build(UnitTypeId.BARRACKS, near=rax_slot)
            except Exception:
                pass

    def _garrison_bunkers(self) -> set:
        """Load up to 4 idle marines into each ready bunker. Pairs
        with W_BUNKER_COUNT=1 — without garrison the bunker is
        useless. Returns set of marine tags being garrisoned so the
        caller can skip re-issuing other commands to them."""
        if os.environ.get("W_GARRISON_DISABLE", "0") == "1":
            return set()
        garrisoned: set = set()
        for b in self.structures(UnitTypeId.BUNKER).ready:
            cargo = getattr(b, "cargo_left", 0)
            if cargo <= 0:
                continue
            # Pull idle marines within 25u of the bunker.
            try:
                pool = self.units(UnitTypeId.MARINE).filter(
                    lambda u: u.is_idle
                              and u.distance_to(b.position) <= 25.0)
                pool = pool.sorted(lambda u: u.distance_to(b.position))
            except Exception:
                continue
            for u in pool[:cargo]:
                try:
                    u.smart(b)
                    garrisoned.add(u.tag)
                except Exception:
                    pass
        return garrisoned

    async def _universals(self):
        dfn = getattr(self, "defense", None)
        for d in self.structures(UnitTypeId.SUPPLYDEPOT).ready:
            if dfn is not None and dfn.keep_raised(d):
                continue          # wall door closed (mining/defense.py)
            d(AbilityId.MORPH_SUPPLYDEPOT_LOWER)
        for cc in self.townhalls(UnitTypeId.COMMANDCENTER).ready.idle:
            if (self.structures(UnitTypeId.BARRACKS).ready.exists
                    and self.can_afford(UnitTypeId.ORBITALCOMMAND)):
                cc(AbilityId.UPGRADETOORBITAL_ORBITALCOMMAND)
        for oc in self.townhalls(UnitTypeId.ORBITALCOMMAND).ready:
            if (oc.energy >= intel.mule_energy_needed(self)
                    and self.mineral_field.exists):
                mf = self.mineral_field.closest_to(oc)
                oc(AbilityId.CALLDOWNMULE_CALLDOWNMULE, mf)
        intel.maybe_train_reaper(self)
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
        try:
            self._gas_throttle()
        except Exception as e:
            if int(self.time) % 60 == 0:
                print(f"[MACRO] gas throttle raised {e}")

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
            n_factory_techlab=self.structures(UnitTypeId.FACTORYTECHLAB).ready.amount,
            n_factory_reactor=self.structures(UnitTypeId.FACTORYREACTOR).ready.amount,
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
            n_siegetank=(self.units(UnitTypeId.SIEGETANK).amount
                          + self.units(UnitTypeId.SIEGETANKSIEGED).amount),
            n_liberator=(self.units(UnitTypeId.LIBERATOR).amount
                          + self.units(UnitTypeId.LIBERATORAG).amount),
            pending={
                UnitTypeId.MARINE:  int(self.already_pending(UnitTypeId.MARINE)),
                UnitTypeId.MARAUDER: int(self.already_pending(UnitTypeId.MARAUDER)),
                UnitTypeId.MEDIVAC: int(self.already_pending(UnitTypeId.MEDIVAC)),
                UnitTypeId.VIKINGFIGHTER: int(self.already_pending(UnitTypeId.VIKINGFIGHTER)),
                UnitTypeId.BANSHEE: int(self.already_pending(UnitTypeId.BANSHEE)),
                UnitTypeId.SCV:     int(self.already_pending(UnitTypeId.SCV)),
            },
        )

    def _scaled_target(self, target: Dict) -> Dict:
        """Max-out fix: phase / race-plan compositions are fixed counts
        (32-42 units), and the LP caps training at target minus owned, so
        once the count was met the bot stopped making army for the rest
        of the game (127/157 supply, 9000 minerals banked, 84 production
        buildings). Treat the composition as a RATIO instead: when we own
        most of it, scale every entry up so there is always more to
        build, keeping the mix. Supply (200) is the only ceiling.
        W_ARMY_SCALE_DISABLE=1 restores fixed counts."""
        if os.environ.get("W_ARMY_SCALE_DISABLE", "0") == "1":
            return target
        total = sum(target.values())
        if total <= 0:
            return target
        owned = 0
        for u in target:
            try:
                owned += self.units(u).amount + self.already_pending(u)
            except Exception:
                pass
        if owned < 0.75 * total:
            return target
        # Keep the target ~1/3 ahead of what we own.
        k = (owned / total) * 1.35 + 0.1
        if k <= 1.0:
            return target
        return {u: int(-(-v * k // 1)) for u, v in target.items()}

    async def _solve_and_apply_lp(self, phase: Phase):
        state = self._state_snapshot()
        # Race-aware build plan. The plan provides target_composition,
        # unit_weights, and research priorities tuned to the matchup
        # AND to observed enemy strategy (e.g., Stargate seen → mass
        # Marine + Vikings; Lurker Den seen → heavy Marauder).
        plan = self._active_race_plan(phase)
        target = (plan.target_composition if plan
                   else dict(phase.target_composition))
        weights = (plan.unit_weights if plan
                    else dict(phase.unit_weights))
        target, weights = dict(target), dict(weights)
        fit = plan is not None and self._matchup_composition()
        if fit and os.environ.get("W_VIKINGS", "plan") == "scaled":
            # Vikings are a count matched to the enemy's air, not a share
            # of the army, so they are set after the mix is scaled up.
            base = {u: v for u, v in target.items()
                    if u != UnitTypeId.VIKINGFIGHTER}
            target, weights = self._fit_vikings(
                self._scaled_target(base), weights)
        else:
            target = self._scaled_target(target)
        target = self._fit_medivacs(target)
        rsp = getattr(self, "responses", None)
        if rsp is not None:
            target, weights = rsp.adjust(target, weights)
        self._last_target = dict(target)
        # Track plan changes for the symbolic log
        if plan is not None and getattr(self, "_active_plan_name", None) != plan.name:
            self._active_plan_name = plan.name
            print(f"[MACRO] PLAN={plan.name} at t={self.time:.0f}s "
                  f"({plan.description[:80]})")
            if self.game_log is not None:
                try:
                    self.game_log._write({
                        "kind": "plan_change",
                        "t": round(float(self.time), 1),
                        "plan": plan.name,
                        "opp_race": plan.opp_race,
                    })
                except Exception:
                    pass
        blended_weights = self.prior_scorer.blend_unit_weights(weights, self)
        self.lp_decision = solve_economy(state, target, blended_weights)
        if self.game_log is not None:
            try:
                target_comp_str = {
                    (k.name if hasattr(k, "name") else str(k)): int(v)
                    for k, v in (target or {}).items()
                }
                build_structs = [
                    (s.name if hasattr(s, "name") else str(s))
                    for s in (self.lp_decision.build_structures or [])
                ]
                build_addons = [
                    (a.name if hasattr(a, "name") else str(a))
                    for a in (self.lp_decision.build_addons or [])
                ]
                # Dedupe: only emit when phase / target / build set changes.
                # The LP fires every 3 game-sec but the same plan often
                # repeats — emitting all of them is ~80% of file volume.
                signature = (phase.name, tuple(sorted(target_comp_str.items())),
                              tuple(build_structs), tuple(build_addons))
                if signature != getattr(self, "_gl_last_lp_sig", None):
                    self._gl_last_lp_sig = signature
                    self.game_log.emit_lp_solve(
                        t=float(self.time),
                        phase_name=phase.name,
                        target_comp=target_comp_str,
                        build_structs=build_structs,
                        build_addons=build_addons,
                    )
            except Exception:
                pass
        # The LP optimizes over a 30-sec horizon, so it can legitimately
        # recommend several structures together (it knows resources will
        # arrive over the horizon). But the bot has only the current
        # bank — naive "issue all in dict order" lets the cheap depot
        # eat minerals before the critical barracks can afford. Sort
        # by per-step importance so bottlenecks go first.
        priority = self._struct_priority(state, phase)
        priority = self.prior_scorer.blend_struct_priorities(priority, self)
        # Rush gate: if rush threat detected, drop CommandCenter from
        # the LP's recommendations so we don't sink 400 minerals into
        # a 2nd CC while the enemy is at our doorstep. (The direct
        # _build_expansion path is already gated; this catches the
        # LP-recommended-CC bypass.)
        build_structs = list(self.lp_decision.build_structures)
        if self._is_rush_threat():
            before = len(build_structs)
            build_structs = [s for s in build_structs
                              if s != UnitTypeId.COMMANDCENTER]
            if len(build_structs) != before and not getattr(
                    self, "_lp_rush_filter_logged", False):
                self._lp_rush_filter_logged = True
                print(f"[MACRO] LP-RUSH-FILTER at t={self.time:.0f}s "
                      f"removed CC from build queue")
        build_structs = self._cap_production(build_structs)
        build_structs = self._expert_structures(build_structs)
        ordered = sorted(build_structs,
                         key=lambda s: -priority.get(s, 0))
        for s in ordered:
            await self._build_structure(s)
        if self._depots_ahead() and UnitTypeId.SUPPLYDEPOT not in ordered:
            await self._build_structure(UnitTypeId.SUPPLYDEPOT)
        if os.environ.get("W_PROD_EXPERT", "0") != "1":
            for a in self.lp_decision.build_addons:
                self._build_addon(a)

    _LEASHED_AIR = frozenset({UnitTypeId.BANSHEE, UnitTypeId.VIKINGFIGHTER,
                              UnitTypeId.LIBERATOR})

    def _air_leash(self, my_army, tgt) -> set:
        """W_AIR_LEASH=R (0 = off): Banshees, Vikings and Liberators do
        not fly ahead of the infantry. One that is more than R from the
        centre of the ground army and nearer the target than that
        centre is moved back to it. Returns the tags it commanded.

        Why: fliers are faster than Marines and were given the same
        attack order, so they reached the enemy first and alone. 459
        Banshees in 66 games against Terran (Nov 28 2026): 403 lost,
        median life 41-52 s, two thirds of them on the enemy's side of
        the map, most to Marines; sending reinforcements in groups of
        ten did not change it."""
        r = float(os.environ.get("W_AIR_LEASH", "0") or 0)
        if r <= 0:
            return set()
        ground = [u for u in my_army if not u.is_flying]
        if len(ground) < 8:
            return set()
        ground.sort(key=lambda u: u.distance_to(tgt))
        body = ground[:max(4, int(len(ground) * 0.6))]
        c = Point2((sum(u.position.x for u in body) / len(body),
                    sum(u.position.y for u in body) / len(body)))
        d_body = c.distance_to(tgt)
        out = set()
        for u in my_army:
            if u.type_id not in self._LEASHED_AIR:
                continue
            if u.distance_to(c) > r and u.distance_to(tgt) < d_body + 2:
                u.move(c)
                out.add(u.tag)
        return out

    def _hold_reinforcements(self, my_army) -> set:
        """W_REINFORCE_GROUP=N (0 = off): units made while an attack is
        out wait at home until N of them have gathered, then leave
        together. Returns the tags still waiting (the attack must not
        command them).

        Why: after the max-out attack every new unit walked to the
        fight alone. 3,590 fights after that point (880 games, Nov 28
        2026): 45% with five of ours or fewer, half of them outnumbered
        two to one. Banshees against Terran: 293 built in 44 games, 258
        lost, median life 41 s, 184 of them on the enemy's side of the
        map, shot by Marines.

        The units present when the attack starts belong to it. Anything
        made later is a reinforcement: it gathers at the main base,
        defends if the base is attacked, and is released with the
        others once N are waiting (or the first has waited 90 s). One
        that is already far from home counts as with the army."""
        n_group = int(float(os.environ.get("W_REINFORCE_GROUP", "0") or 0))
        if n_group <= 0:
            return set()
        if not getattr(self, "_attack_tags_live", False):
            self._attack_tags = set(my_army.tags)
            self._attack_tags_live = True
            return set()
        new = my_army.tags_not_in(self._attack_tags)
        if not new.exists:
            self._reinf_since = None
            return set()
        anchors = [th.position for th in self.townhalls] or [
            self.start_location]
        home_r = float(os.environ.get("W_REINFORCE_HOME_R", "30"))
        waiting = new.filter(
            lambda u: min(u.distance_to(a) for a in anchors) < home_r)
        self._attack_tags |= set(new.tags) - set(waiting.tags)
        if not waiting.exists:
            self._reinf_since = None
            return set()
        # Released when N have gathered, or when the first of them has
        # waited W_REINFORCE_WAIT_S (90 s): near the supply cap new
        # units only replace losses, a few a minute. (First version
        # released at once at 195 supply; in its first wave the median
        # group was one unit, 44 "groups" a game.)
        now = float(self.time)
        if getattr(self, "_reinf_since", None) is None:
            self._reinf_since = now
        if (waiting.amount >= n_group
                or now - self._reinf_since >= float(
                    os.environ.get("W_REINFORCE_WAIT_S", "90"))):
            self._reinf_since = None
            self._attack_tags |= set(waiting.tags)
            gl = getattr(self, "game_log", None)
            if gl is not None:
                gl._write({"kind": "reinforce", "t": round(float(self.time), 1),
                           "group": int(waiting.amount),
                           "army": int(my_army.amount)})
            return set()
        due = now - getattr(self, "_reinf_cmd_t", -1e9) >= 1.0
        if due:
            self._reinf_cmd_t = now
        threat = self._closest_enemy_near_home(radius=float(
            os.environ.get("W_DEFENSE_RADIUS", "24")))
        rally = self.start_location
        for u in waiting:
            if threat is not None:
                if due or u.is_idle:
                    u.attack(threat.position)
            elif u.distance_to(rally) > 8 and (due or u.is_idle):
                u.move(rally)
        return set(waiting.tags)

    def _depots_ahead(self) -> bool:
        """W_DEPOT_AHEAD=1: build supply before production needs it.

        880 games vs Harder (Nov 28 2026): at 10:00 the bot stood at
        154 of 164 supply and was supply-blocked at that instant in 40%
        of games against Terran (23% Protoss, 12% Zerg); the score
        screen showed a median 114 s per game at the cap (the built-in
        AI: about 57 s). One depot at a time (two once already blocked)
        adds 8 supply per 21 s, while eight Barracks and four Command
        Centers ask for about 25 in that time.

        Rule: count the supply our buildings can train in the next 30 s
        (about 2 per production slot, a Reactor is two slots, 2.5 per
        Command Center); when free supply plus depots under way is
        less than that, another depot may start, up to W_DEPOT_MAX_PENDING
        (4) at once. Sets self._depots_wanted; returns True when a
        depot should be ordered now."""
        self._depots_wanted = 0
        if os.environ.get("W_DEPOT_AHEAD", "0") != "1":
            return False
        if self.supply_cap >= 200 or self.time < float(
                os.environ.get("W_DEPOT_AHEAD_T", "240")):
            return False
        slots = 0.0
        for kind in (UnitTypeId.BARRACKS, UnitTypeId.FACTORY,
                     UnitTypeId.STARPORT):
            for b in self.structures(kind).ready:
                slots += 2.0 if b.has_reactor else 1.0
        need = 2.0 * slots + 2.5 * self.townhalls.ready.amount
        pend = self.already_pending(UnitTypeId.SUPPLYDEPOT)
        soon = self.supply_left + 8 * pend
        room = (200 - self.supply_cap) / 8.0
        want = int(min(float(os.environ.get("W_DEPOT_MAX_PENDING", "4")),
                       room + 0.99, (need - soon) / 8.0 + pend + 0.99))
        if soon >= need or want <= pend:
            return False
        self._depots_wanted = want
        return True

    def _cap_production(self, build_structs):
        """Don't build more production than the income can run.

        Diagnosis (Nov 2026, 88 games): by 6:00 the median game had 5
        barracks + factory + starport + ebay + armory on ONE base with 23
        workers, a bank near zero and an army stuck at ~10. The money
        went into buildings that then sat idle, instead of units, workers
        and a second base.

        Cap: W_PROD_PER_BASE_1 production buildings (rax+factory+starport,
        default 4) on one base, plus W_PROD_PER_BASE (default 3) for each
        further base. Engineering bay / armory wait for the second base.
        W_PROD_CAP_DISABLE=1 turns this off.
        """
        if os.environ.get("W_PROD_CAP_DISABLE", "0") == "1":
            return build_structs
        try:
            prod_types = (UnitTypeId.BARRACKS, UnitTypeId.FACTORY,
                          UnitTypeId.STARPORT)
            n_prod = 0
            for pt in prod_types:
                n_prod += (self.structures(pt).amount
                           + self.already_pending(pt))
            # flying / lifted variants are rare here; ignore them
            n_cc = self.townhalls.ready.amount
            first = int(os.environ.get("W_PROD_PER_BASE_1", "4"))
            more = int(os.environ.get("W_PROD_PER_BASE", "3"))
            cap = first + more * max(0, n_cc - 1)
            # Tried and rejected (v22, 44 games): lifting the cap when
            # >=350 minerals are banked. It spent the ~500 that sits
            # idle at 5:00 and raised the 7:00 army from 21 to 25, but
            # the bank never reached 400 for the second CC and the win
            # rate fell from 42% to 23%. That idle money is the
            # expansion fund. Off unless W_PROD_CAP_BANK is set > 0.
            bank = float(os.environ.get("W_PROD_CAP_BANK", "0"))
            if bank > 0 and self.minerals >= bank:
                cap = n_prod + 1
            sched = self._expand_schedule()
            if sched:
                expand_ok = self.time >= sched[0]
            else:
                expand_ok = intel.expansion_safe(
                    self, getattr(self, "_last_my_army", []),
                    self._expand_min_t())
            dfn = getattr(self, "defense", None)
            if dfn is not None:
                expand_ok = expand_ok and dfn.expansion_allowed()
                build_structs = dfn.filter_structures(build_structs)
            out = []
            if openings.hold_home_barracks(self):
                build_structs = [x for x in build_structs
                                 if x != UnitTypeId.BARRACKS]
            for s in build_structs:
                if (s == UnitTypeId.REFINERY
                        and getattr(self, "_gas_closed", False)):
                    continue   # gas is piling up; see _gas_throttle
                if (s == UnitTypeId.COMMANDCENTER
                        and not expand_ok):
                    continue   # no planner-driven expansion before the
                               # first wave either (see _build_expansion)
                if s in prod_types:
                    # Always allow the first of each kind (tech path).
                    have = (self.structures(s).amount
                            + self.already_pending(s))
                    if n_prod >= cap and have >= 1:
                        continue
                    n_prod += 1
                elif s in (UnitTypeId.ENGINEERINGBAY, UnitTypeId.ARMORY):
                    if n_cc < 2:
                        continue
                out.append(s)
            return out
        except Exception as e:
            print(f"[MACRO] production cap raised {e}")
            return build_structs

    def _struct_priority(self, state: EconomyState, phase: Phase) -> Dict[UnitTypeId, float]:
        """Per-call build priority. Critical bottlenecks (zero rax,
        zero starport when air needed) outrank cheap supply spam."""
        has_bio = (phase.target_composition.get(UnitTypeId.MARINE, 0)
                   + phase.target_composition.get(UnitTypeId.MARAUDER, 0) > 0)
        has_air = (phase.target_composition.get(UnitTypeId.MEDIVAC, 0)
                   + phase.target_composition.get(UnitTypeId.VIKINGFIGHTER, 0)
                   + phase.target_composition.get(UnitTypeId.BANSHEE, 0) > 0)
        # With a matchup Composition the real target (which may hold
        # tanks, liberators, banshees) decides the tech buildings.
        tgt = getattr(self, "_last_target", None)
        if tgt and self._matchup_composition():
            has_air = (tgt.get(UnitTypeId.MEDIVAC, 0)
                       + tgt.get(UnitTypeId.VIKINGFIGHTER, 0)
                       + tgt.get(UnitTypeId.BANSHEE, 0)
                       + tgt.get(UnitTypeId.LIBERATOR, 0) > 0
                       or tgt.get(UnitTypeId.SIEGETANK, 0) > 0)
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
            limit = max(limit, getattr(self, "_depots_wanted", 0))
            if pend >= limit:
                return
        elif pend >= 1:
            # A rush is expected and money is piling up: a second
            # Barracks may start alongside the first.
            dfn = getattr(self, "defense", None)
            if not (s == UnitTypeId.BARRACKS and pend < 2
                    and dfn is not None and dfn.army_first()
                    and self.minerals >= 300):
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
        # Main-ramp wall (W_RAMP_WALL=1): the first two depots and the
        # first Barracks go on the exact wall slots.
        dfn = getattr(self, "defense", None)
        if dfn is not None and s in (UnitTypeId.SUPPLYDEPOT,
                                     UnitTypeId.BARRACKS):
            try:
                if await dfn.place(s):
                    return
            except Exception as e:
                print(f"[MACRO] wall placement raised "
                      f"{type(e).__name__}: {e}")
        # Geography-aware placement: ask Geometry for a valid tile via
        # find_placement, which respects terrain/cliff/footprint. The
        # previous `cc.position.towards(map_center, 6)` produced
        # off-platform Starports (g017) and randomly-located Barracks.
        # addon_place=True for production structures so they don't
        # block their own future Tech Lab / Reactor placement.
        cc = self.townhalls.first
        anchor = cc.position.towards(self.game_info.map_center, 6)
        addon_needed = s in (UnitTypeId.BARRACKS, UnitTypeId.FACTORY,
                              UnitTypeId.STARPORT)
        target = None
        # Production buildings always get a spot with room for their
        # add-on (W_ADDON_PLACEMENT=0 undoes this). With the general
        # placement switch off they were dropped anywhere near the
        # anchor, and the single Factory could not take its Tech Lab in
        # 4 of 6 games: the planner asked for it ~100 times a game.
        addon_room = (addon_needed and os.environ.get(
            "W_ADDON_PLACEMENT", "1") == "1")
        if self.geometry is not None and (addon_room or os.environ.get(
                "W_FIND_PLACEMENT_DISABLE", "0") != "1"):
            target = await self.geometry.structure_placement(
                s, anchor=anchor, max_distance=20, addon=addon_needed)
        if target is None:
            target = anchor
        try:
            await self.build(s, near=target)
        except Exception:
            pass

    def _producers(self, kind: UnitTypeId):
        """Buildings of `kind` that can take a training order now.
        Default: the idle ones. With W_PROD_EXPERT=1 a building with a
        Reactor takes two orders at once, and a building that is about
        to get its add-on is left alone so it becomes idle."""
        ready = self.structures(kind).ready
        if os.environ.get("W_PROD_EXPERT", "0") != "1":
            return ready.idle
        wait = getattr(self, "_addon_wait", set())
        out = []
        for b in ready:
            if b.tag in wait:
                continue
            if len(b.orders) < (2 if b.has_reactor else 1):
                out.append(b)
        return out

    def _expert_addons(self) -> None:
        """W_PROD_EXPERT=1: add-ons the way expert Terrans build them.

        Expert replays (mining/pro_production.py, 1,514 player-games):
        2.0 Reactors by 6:00 and 4.0 by 10:00 on 2.8 and 5.0 Barracks;
        our bot had 0.4 Reactors all game, a Tech Lab on nearly every
        building and twice the buildings (16.5 against 10 at 14:00) for
        a smaller army. So: the first Barracks gets a Reactor, at most
        two Barracks get Tech Labs (one while there are two or fewer),
        every other Barracks a Reactor; Factories get Tech Labs (tanks);
        the first Starport a Reactor (two Medivacs at a time), a second
        one a Tech Lab."""
        self._addon_wait = set()
        if os.environ.get("W_PROD_EXPERT", "0") != "1":
            return
        dfn = getattr(self, "defense", None)
        if dfn is not None and not dfn.addons_allowed():
            return
        skip = dfn.no_addon_tags if dfn is not None else set()
        rax = self.structures(UnitTypeId.BARRACKS).ready
        n_tl = sum(1 for b in rax if b.has_techlab)
        n_re = sum(1 for b in rax if b.has_reactor)
        want_tl = 1 if rax.amount <= 2 else 2
        todo = []
        for b in rax:
            if b.add_on_tag != 0 or b.tag in skip:
                continue
            if n_re >= 1 and n_tl < want_tl:
                todo.append((b, UnitTypeId.BARRACKSTECHLAB))
                n_tl += 1
            else:
                todo.append((b, UnitTypeId.BARRACKSREACTOR))
                n_re += 1
        for b in self.structures(UnitTypeId.FACTORY).ready:
            if b.add_on_tag == 0:
                todo.append((b, UnitTypeId.FACTORYTECHLAB))
        sps = self.structures(UnitTypeId.STARPORT).ready
        sp_re = sum(1 for b in sps if b.has_reactor)
        rsp = getattr(self, "responses", None)
        need_tl = (rsp is not None
                   and rsp.wants_addon(UnitTypeId.STARPORTTECHLAB)
                   and not any(b.has_techlab for b in sps))
        for b in sps:
            if b.add_on_tag == 0:
                if need_tl:
                    todo.append((b, UnitTypeId.STARPORTTECHLAB))
                    need_tl = False
                elif sp_re == 0:
                    todo.append((b, UnitTypeId.STARPORTREACTOR))
                    sp_re += 1
                else:
                    todo.append((b, UnitTypeId.STARPORTTECHLAB))
        for b, addon in todo[:2]:
            if not self.can_afford(addon):
                continue
            if b.is_idle:
                try:
                    b.build(addon)
                except Exception:
                    pass
            else:
                self._addon_wait.add(b.tag)   # finish the unit, then build

    def _expert_structures(self, build_structs):
        """W_PROD_EXPERT=1: the Starport by about 3:00 (experts' median
        2:58; ours 4:55) and a second Factory against Terran from 7:00
        on two bases (experts: 1.9 Factories at 10:00 in that matchup,
        we never built a second)."""
        self._reserve_tech = None
        dfn = getattr(self, "defense", None)
        if dfn is not None and dfn.army_first():
            return build_structs
        out = list(build_structs)
        n = lambda u: (self.structures(u).amount
                       + self.already_pending(u))
        # buildings an active response needs (a second Factory or
        # Starport), once on two bases
        rsp = getattr(self, "responses", None)
        if rsp is not None and self.townhalls.ready.amount >= 2:
            for u, k in rsp.wants_structures().items():
                if n(u) < k and u not in out:
                    out.append(u)
        if (self._late_spend()
                and self.time >= float(os.environ.get("W_LATE_T", "420"))
                and self.townhalls.ready.amount >= 2
                and self.minerals >= float(
                    os.environ.get("W_LATE_BANK", "800"))):
            if (UnitTypeId.BARRACKS not in out
                    and self.already_pending(UnitTypeId.BARRACKS) == 0
                    and n(UnitTypeId.BARRACKS) < int(
                        os.environ.get("W_LATE_RAX_MAX", "16"))):
                out.append(UnitTypeId.BARRACKS)
            race_ls = None
            try:
                race_ls = self.observation_log.enemy_race_inferred()
            except Exception:
                pass
            if (race_ls != "Z" and self.vespene >= 500
                    and UnitTypeId.FACTORY not in out
                    and self.already_pending(UnitTypeId.FACTORY) == 0
                    and self.structures(UnitTypeId.FACTORY).ready.exists
                    and n(UnitTypeId.FACTORY) < 3):
                out.append(UnitTypeId.FACTORY)
        if os.environ.get("W_PROD_EXPERT", "0") != "1":
            return out
        if (self.time >= float(os.environ.get("W_PROD_STARPORT_T", "170"))
                and self.structures(UnitTypeId.FACTORY).ready.exists
                and n(UnitTypeId.STARPORT) == 0):
            if UnitTypeId.STARPORT not in out:
                out.append(UnitTypeId.STARPORT)
            # 440 games (Nov 28 2026): asking for it was not enough. The
            # Factory was done at 3:18 but the Starport at 5:07, because
            # the bank sat at 60-95 minerals and the cheaper Engineering
            # Bay (done 3:29), second Barracks and Armory (4:51) were
            # bought first. W_PROD_STARPORT_FIRST=1 holds its price back
            # and lets those three wait.
            if os.environ.get("W_PROD_STARPORT_FIRST", "0") == "1":
                self._reserve_tech = (150, 100)
                out = [u for u in out if u not in (
                    UnitTypeId.ENGINEERINGBAY, UnitTypeId.ARMORY,
                    UnitTypeId.BARRACKS)]
        race = None
        try:
            race = self.observation_log.enemy_race_inferred()
        except Exception:
            pass
        if (race == "T"
                and self.time >= float(os.environ.get(
                    "W_PROD_FACTORY2_T", "420"))
                and self.townhalls.ready.amount >= 2
                and n(UnitTypeId.FACTORY) == 1
                and UnitTypeId.FACTORY not in out):
            out.append(UnitTypeId.FACTORY)
        return out

    def _build_addon(self, a: UnitTypeId):
        # Pick the right parent structure for this addon type.
        if a in (UnitTypeId.BARRACKSTECHLAB, UnitTypeId.BARRACKSREACTOR):
            parents = self.structures(UnitTypeId.BARRACKS).ready.idle
        elif a in (UnitTypeId.FACTORYTECHLAB, UnitTypeId.FACTORYREACTOR):
            parents = self.structures(UnitTypeId.FACTORY).ready.idle
        elif a in (UnitTypeId.STARPORTTECHLAB, UnitTypeId.STARPORTREACTOR):
            parents = self.structures(UnitTypeId.STARPORT).ready.idle
        else:
            return
        dfn = getattr(self, "defense", None)
        if dfn is not None and not dfn.addons_allowed():
            return
        for parent in parents:
            if dfn is not None and parent.tag in dfn.no_addon_tags:
                continue
            if parent.add_on_tag == 0 and self.can_afford(a):
                try:
                    parent.build(a)
                    return
                except Exception:
                    continue

    # ─── Training (consumes the cached LP plan) ───────────────

    async def _train_from_plan(self):
        plan = self.lp_decision
        if plan is None or not plan.train:
            return

        # Train SCVs — capped at W_WORKER_CAP. Replay observation:
        # bot kept producing SCVs past saturation; with the cap it
        # stops at sane numbers and routes minerals to army.
        worker_cap = int(os.environ.get("W_WORKER_CAP", "65"))
        scv_target = plan.train.get(UnitTypeId.SCV, 0)
        scv_pending = self.already_pending(UnitTypeId.SCV)
        cur_workers = self.workers.amount
        for cc in self.townhalls.ready.idle:
            if (cur_workers + scv_pending >= worker_cap):
                break
            if (scv_pending < scv_target and self.can_afford(UnitTypeId.SCV)
                    and self.supply_left >= 1):
                cc.train(UnitTypeId.SCV)
                scv_pending += 1

        # Bio: marauder from techlab rax, marine from any other.
        marine_target = plan.train.get(UnitTypeId.MARINE, 0)
        marauder_target = plan.train.get(UnitTypeId.MARAUDER, 0)
        marine_pending = self.already_pending(UnitTypeId.MARINE)
        marauder_pending = self.already_pending(UnitTypeId.MARAUDER)
        ordered_tags = set()
        for rax in self._producers(UnitTypeId.BARRACKS):
            if rax.has_techlab and marauder_pending < marauder_target:
                if (self.can_afford(UnitTypeId.MARAUDER)
                        and self.supply_left >= 2):
                    rax.train(UnitTypeId.MARAUDER)
                    marauder_pending += 1
                    ordered_tags.add(rax.tag)
            elif marine_pending < marine_target:
                if (self.can_afford(UnitTypeId.MARINE)
                        and self.supply_left >= 1):
                    rax.train(UnitTypeId.MARINE)
                    marine_pending += 1
                    ordered_tags.add(rax.tag)
        # Spare money goes to idle barracks only AFTER the Starports and
        # the Factory have taken what the plan gives them; the other
        # way round the marines ate the bank and 4-8 Starports made
        # ~15 units a game. W_IDLE_SPEND_LAST=0 restores the old order.
        spend_last = os.environ.get("W_IDLE_SPEND_LAST", "1") == "1"
        if not spend_last:
            self._spend_idle(ordered_tags, worker_cap)

        # Air units from starport.
        medivac_target = plan.train.get(UnitTypeId.MEDIVAC, 0)
        viking_target = plan.train.get(UnitTypeId.VIKINGFIGHTER, 0)
        banshee_target = plan.train.get(UnitTypeId.BANSHEE, 0)
        medivac_pending = self.already_pending(UnitTypeId.MEDIVAC)
        viking_pending = (self.already_pending(UnitTypeId.VIKINGFIGHTER)
                          + self.already_pending(UnitTypeId.VIKINGASSAULT))
        banshee_pending = self.already_pending(UnitTypeId.BANSHEE)

        liberator_target = plan.train.get(UnitTypeId.LIBERATOR, 0)
        liberator_pending = self.already_pending(UnitTypeId.LIBERATOR)

        # W_RESP_DIRECT=1: Banshees an active response asks for (enemy
        # Siege Tanks) are trained first at every Tech Lab Starport.
        sp_used = set()
        if os.environ.get("W_RESP_DIRECT", "0") == "1":
            rsp = getattr(self, "responses", None)
            want_b = rsp.wanted(UnitTypeId.BANSHEE) if rsp is not None else 0
            if want_b > 0:
                n_b = (self.units(UnitTypeId.BANSHEE).amount
                       + banshee_pending)
                for sp in self._producers(UnitTypeId.STARPORT):
                    if n_b >= want_b:
                        break
                    if (sp.has_techlab and self.supply_left >= 3
                            and self.can_afford(UnitTypeId.BANSHEE)):
                        sp.train(UnitTypeId.BANSHEE)
                        sp_used.add(sp.tag)
                        n_b += 1
                        banshee_pending += 1
        # W_MEDIVAC_DIRECT=1 (with W_MEDIVAC_PER_BIO, off by default):
        # the Starports make the Medivacs the ratio asks for before
        # anything else. Raising the target alone did nothing: 88 games
        # vs the Very Hard AI (Nov 28 2026) had 2.1 Medivacs at 10:00
        # with W_MEDIVAC_PER_BIO=0.12 against 2.0 without, because the
        # planner spends on cheaper units first.
        if os.environ.get("W_MEDIVAC_DIRECT", "0") == "1":
            per_m = float(os.environ.get("W_MEDIVAC_PER_BIO", "0") or 0)
            if per_m > 0:
                bio_n = (self.units(UnitTypeId.MARINE).amount
                         + self.units(UnitTypeId.MARAUDER).amount)
                want_m = min(int(float(os.environ.get("W_MEDIVAC_MAX", "10"))),
                             int(bio_n * per_m))
                have_m = (self.units(UnitTypeId.MEDIVAC).amount
                          + medivac_pending)
                for sp in self._producers(UnitTypeId.STARPORT):
                    if have_m >= want_m:
                        break
                    if sp.tag in sp_used:
                        continue
                    if (self.can_afford(UnitTypeId.MEDIVAC)
                            and self.supply_left >= 2):
                        sp.train(UnitTypeId.MEDIVAC)
                        sp_used.add(sp.tag)
                        have_m += 1
                        medivac_pending += 1
        for sp in self._producers(UnitTypeId.STARPORT):
            if sp.tag in sp_used:
                continue
            if sp.has_techlab and banshee_pending < banshee_target:
                if (self.can_afford(UnitTypeId.BANSHEE)
                        and self.supply_left >= 3):
                    sp.train(UnitTypeId.BANSHEE)
                    banshee_pending += 1
            elif liberator_pending < liberator_target:
                if (self.can_afford(UnitTypeId.LIBERATOR)
                        and self.supply_left >= 3):
                    sp.train(UnitTypeId.LIBERATOR)
                    liberator_pending += 1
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

        # Siege Tank from Factory + TechLab.
        siegetank_target = plan.train.get(UnitTypeId.SIEGETANK, 0)
        siegetank_pending = self.already_pending(UnitTypeId.SIEGETANK)
        for f in self._producers(UnitTypeId.FACTORY):
            if f.has_techlab and siegetank_pending < siegetank_target:
                if (self.can_afford(UnitTypeId.SIEGETANK)
                        and self.supply_left >= 3):
                    f.train(UnitTypeId.SIEGETANK)
                    siegetank_pending += 1
        if spend_last:
            self._spend_idle(ordered_tags, worker_cap)

    def _spend_idle(self, ordered_tags, worker_cap) -> None:
        """Never leave a barracks or command center idle with money banked.

        Diagnosis (Nov 2026, v15 batches): with the production cap on,
        the median bank climbed to ~570 minerals by 9:00 while the army
        stayed at ~12 and workers at ~22. The plan trains `target - owned`
        of a fixed composition, so once the marine quota is met the
        non-techlab barracks stop, and marauders trickle out of the one
        techlab. This pass runs after the plan and puts spare money into
        marines / marauders / SCVs. W_IDLE_SPEND_DISABLE=1 turns it off;
        W_IDLE_SPEND_RESERVE (default 150) minerals are left for builds.
        """
        if os.environ.get("W_IDLE_SPEND_DISABLE", "0") == "1":
            return
        try:
            reserve = (float(os.environ.get("W_IDLE_SPEND_RESERVE", "150"))
                       + getattr(self, "_reserve_min", 0))
            dfn = getattr(self, "defense", None)
            if dfn is not None and dfn.army_first():
                reserve = 50.0    # rush expected: marines now
            # SCVs up to saturation of the bases we have (16 + 6 each).
            n_bases = self.townhalls.ready.amount
            if self._expand_schedule():
                # A Command Center under construction counts: experts
                # keep making SCVs while the natural builds and move
                # them over when it lands. Without this the SCV count
                # stood still from 2:00 to 3:10.
                n_bases += int(self.already_pending(UnitTypeId.COMMANDCENTER))
            want_workers = min(worker_cap, 22 * n_bases)
            n_workers = (self.workers.amount
                         + self.already_pending(UnitTypeId.SCV))
            for cc in self.townhalls.ready.idle:
                if n_workers >= want_workers:
                    break
                if cc.tag in ordered_tags or cc.orders:
                    continue
                if (self.minerals >= 50 and self.supply_left >= 1
                        and self.can_afford(UnitTypeId.SCV)):
                    cc.train(UnitTypeId.SCV)
                    n_workers += 1
            if os.environ.get("W_PROD_EXPERT", "0") == "1":
                # Tanks before more Marines: a Tech Lab Factory never
                # sits idle while the plan wants tanks (vs Terran we
                # had 1.4 tanks at 10:00 against their 5).
                tgt = getattr(self, "_last_target", None) or {}
                if tgt.get(UnitTypeId.SIEGETANK, 0) > 0:
                    n_tank = (self.units(UnitTypeId.SIEGETANK).amount
                              + self.units(UnitTypeId.SIEGETANKSIEGED).amount
                              + self.already_pending(UnitTypeId.SIEGETANK))
                    for fac in self._producers(UnitTypeId.FACTORY):
                        if not fac.has_techlab:
                            continue
                        if n_tank >= int(os.environ.get("W_TANK_MAX", "10")):
                            break
                        if (self.minerals >= 150 and self.vespene >= 125
                                and self.supply_left >= 3):
                            fac.train(UnitTypeId.SIEGETANK)
                            n_tank += 1
            for rax in self._producers(UnitTypeId.BARRACKS):
                if rax.tag in ordered_tags:
                    continue
                if self.minerals < reserve + 50:
                    break
                if (rax.has_techlab and self.vespene >= 25
                        and self.minerals >= reserve + 100
                        and self.supply_left >= 2):
                    rax.train(UnitTypeId.MARAUDER)
                elif self.supply_left >= 1:
                    rax.train(UnitTypeId.MARINE)
        except Exception as e:
            print(f"[MACRO] idle spend raised {e}")

    # ─── Army definition for engagement logger ────────────────

    _NOT_A_TARGET = frozenset({
        UnitTypeId.CREEPTUMOR, UnitTypeId.CREEPTUMORBURROWED,
        UnitTypeId.CREEPTUMORQUEEN})

    def _army_body_center(self, ref: Point2):
        """Centre of the 60% of the army nearest `ref` (the all-unit
        centroid is dragged home by reinforcements on a large map)."""
        army = getattr(self, "_last_my_army", None)
        if army is None or not army.exists:
            return None
        units = sorted(army, key=lambda u: u.distance_to(ref))
        body = units[:max(4, int(len(units) * 0.6))]
        return Point2((sum(u.position.x for u in body) / len(body),
                       sum(u.position.y for u in body) / len(body)))

    def _current_attack_target(self) -> Point2:
        # Prefer visible enemy structures; fall back to original
        # spawn location.
        # Razing fix (Nov 2026, ladder maps; W_RAZE_NEAREST=0 undoes it).
        # The target used to be the enemy structure closest to OUR
        # start. Inside the enemy base that sent a 100-unit army back
        # across the map after a forward pylon or a creep tumor (which
        # cannot even be attacked without detection): one army left the
        # enemy main at 14:40 and came back at 17:15, and the game hit
        # the cap with five buildings standing. Now creep tumors are
        # never targets, and once the army is up the enemy ramp it takes
        # the structure nearest to itself.
        raze = os.environ.get("W_RAZE_NEAREST", "1") == "1"
        structs = self.enemy_structures
        if raze and structs.exists:
            structs = structs.filter(
                lambda s: s.type_id not in self._NOT_A_TARGET)
        if structs.exists:
            self._hunt_idx = None
            ref = self.start_location
            ap = getattr(self, "_approach", None)
            if raze and (ap is None or not approach_mod.enabled()
                         or (ap.ready and ap.state == approach_mod.ASSAULT
                             and getattr(ap, "_topped", False))):
                body = self._army_body_center(
                    self.enemy_start_locations[0]
                    if getattr(self, "_raze_last", None) is None
                    else self._raze_last)
                if body is not None and self.attack_launched:
                    ref = body
            tgt = structs.closest_to(ref).position
            self._raze_last = tgt
            return tgt
        # Finish-the-game fix: no enemy structure known. If the army is
        # already standing on the current target and it is empty, sweep
        # the expansion locations (nearest to the enemy main first) to
        # find whatever is left, instead of idling at the dead main
        # until the game ties. W_HUNT_DISABLE=1 turns this off.
        if os.environ.get("W_HUNT_DISABLE", "0") != "1":
            try:
                army = self._army_units(
                    PHASES[self.policy.current_phase_name])
                body = (self._army_body_center(self.attack_target)
                        if raze else None)
                if body is None and army.exists:
                    body = army.center
                if body is not None and body.distance_to(
                        self.attack_target) < 6.0:
                    spots = sorted(
                        self.expansion_locations_list,
                        key=lambda p: p.distance_to(
                            self.enemy_start_locations[0]))
                    idx = getattr(self, "_hunt_idx", None)
                    idx = 0 if idx is None else idx + 1
                    self._hunt_idx = idx
                    self.attack_target = spots[idx % len(spots)]
                    # Look ahead with a scan so the sweep does not walk
                    # to every empty base on a 14-base map.
                    if raze:
                        intel.scan(self, spots[(idx + 1) % len(spots)],
                                   "hunt")
            except Exception:
                pass
        return self.attack_target

    def _army_units(self, phase: Phase):
        # Use the active race plan's composition if available; the
        # phase target may not include Tank/Liberator yet.
        plan = self._active_race_plan_unconditional()
        if plan is not None:
            army_types = set(plan.target_composition.keys())
        else:
            army_types = set(phase.target_composition.keys())
        army_types -= {UnitTypeId.SCV}
        if not self._matchup_composition():
            army_types -= {UnitTypeId.BANSHEE}   # legacy: solo harass
        # Always include both viking + tank + liberator transformed modes
        if UnitTypeId.VIKINGFIGHTER in army_types:
            army_types.add(UnitTypeId.VIKINGASSAULT)
        if UnitTypeId.SIEGETANK in army_types:
            army_types.add(UnitTypeId.SIEGETANKSIEGED)
        if UnitTypeId.LIBERATOR in army_types:
            army_types.add(UnitTypeId.LIBERATORAG)
        return self.units.filter(lambda u: u.type_id in army_types)

    # Approximate "supply value" per combat unit type for the engage-
    # ment gate. These mirror SC2's actual food costs; the values are
    # used only as a relative-strength heuristic.
    _UNIT_VALUE = {
        # Terran
        "MARINE": 1, "MARAUDER": 2, "REAPER": 1, "GHOST": 2, "HELLION": 2,
        "HELLIONTANK": 2, "WIDOWMINE": 2, "SIEGETANK": 3, "SIEGETANKSIEGED": 3,
        "CYCLONE": 3, "THOR": 6, "VIKINGFIGHTER": 2, "VIKINGASSAULT": 2,
        "MEDIVAC": 2, "LIBERATOR": 3, "LIBERATORAG": 3, "RAVEN": 2, "BANSHEE": 3,
        "BATTLECRUISER": 6,
        # Protoss
        "ZEALOT": 2, "STALKER": 2, "ADEPT": 2, "SENTRY": 2, "HIGHTEMPLAR": 2,
        "DARKTEMPLAR": 2, "ARCHON": 4, "IMMORTAL": 4, "COLOSSUS": 6,
        "DISRUPTOR": 3, "PHOENIX": 2, "VOIDRAY": 4, "ORACLE": 3, "TEMPEST": 6,
        "CARRIER": 6, "MOTHERSHIP": 8, "WARPPRISM": 2, "OBSERVER": 1,
        # Zerg
        "ZERGLING": 1, "BANELING": 1, "ROACH": 2, "RAVAGER": 3, "HYDRALISK": 2,
        "LURKER": 3, "LURKERMP": 3, "LURKERMPBURROWED": 3, "INFESTOR": 2,
        "ULTRALISK": 6, "MUTALISK": 2, "CORRUPTOR": 2, "BROODLORD": 4,
        "VIPER": 3, "SWARMHOSTMP": 3, "QUEEN": 2, "OVERSEER": 1,
    }

    _TANK_NAMES = ("SIEGETANK", "SIEGETANKSIEGED")

    def _bio_into_tanks(self, my_army, near: bool) -> bool:
        """W_NO_BIO_INTO_TANKS=1: is this an infantry army about to walk
        into enemy Siege Tanks it has no answer to?

        Nov 2026, 254 games vs Harder: against Terran we attacked about
        four times a game and were wiped out in 83% of those attacks,
        losing 1.73 of army value for every 1 destroyed (0.75 against
        Protoss, 0.85 against Zerg). A typical one: 35 Marines and 6
        Marauders into 15 Marines, 5 tanks and 4 Marauders, 2,975 lost
        for nothing. Sieged tanks out-range and splash infantry; the
        answers are our own tanks, units that fly (Banshee, Liberator,
        Battlecruiser), or not being there.

        near=True  (army in the field): W_TANK_FEAR_N (2) or more enemy
                   tanks seen in the last 30 s within W_TANK_FEAR_R (17)
                   of the army's main body.
        near=False (about to launch): that many seen anywhere in the
                   last W_TANK_MEMORY_S (180 s).
        True when the army is at least 60% Marines and Marauders and our
        answer (tanks + 0.7 per Banshee / Liberator / Battlecruiser) is
        under W_TANK_ANSWER (0.7) per enemy tank. Ignored from
        W_TANK_IGNORE_SUPPLY (185): a maxed army has to go."""
        if os.environ.get("W_NO_BIO_INTO_TANKS", "0") != "1":
            return False
        if self.supply_used >= float(os.environ.get(
                "W_TANK_IGNORE_SUPPLY", "185")):
            return False
        n_army = my_army.amount
        if n_army == 0:
            return False
        bio = sum(1 for u in my_army if u.type_id in (
            UnitTypeId.MARINE, UnitTypeId.MARAUDER))
        if bio < 0.6 * n_army:
            return False
        answer = (self.units(UnitTypeId.SIEGETANK).amount
                  + self.units(UnitTypeId.SIEGETANKSIEGED).amount
                  + 0.7 * (self.units(UnitTypeId.BANSHEE).amount
                           + self.units(UnitTypeId.LIBERATOR).amount
                           + self.units(UnitTypeId.LIBERATORAG).amount
                           + self.units(UnitTypeId.BATTLECRUISER).amount))
        raid = getattr(self, "raid", None)
        seen = raid.seen if raid is not None else {}
        now = float(self.time)
        if near:
            body = self._army_body_center(
                self.enemy_start_locations[0]) or my_army.center
            r = float(os.environ.get("W_TANK_FEAR_R", "17"))
            n = sum(1 for nm, x, y, t, _w in seen.values()
                    if nm in self._TANK_NAMES and now - t <= 30
                    and (x - body.x) ** 2 + (y - body.y) ** 2 <= r * r)
        else:
            mem = float(os.environ.get("W_TANK_MEMORY_S", "180"))
            n = sum(1 for nm, x, y, t, _w in seen.values()
                    if nm in self._TANK_NAMES and now - t <= mem)
        self._tank_seen_n, self._tank_answer = n, answer
        return (n >= int(os.environ.get("W_TANK_FEAR_N", "2"))
                and answer < float(os.environ.get(
                    "W_TANK_ANSWER", "0.7")) * n)

    def _tank_refuse(self, my_army):
        """In the field and the tanks are just ahead: turn round instead
        of walking in. The attack is called off and, if raids are on,
        the army goes for a base the tanks are not at. Returns the tags
        it commanded, or None."""
        try:
            if not self._bio_into_tanks(my_army, near=True):
                return None
        except Exception as e:
            print(f"[MACRO] tank policy raised {type(e).__name__}: {e}")
            return None
        self.attack_launched = False
        self._attack_min_count = max(
            getattr(self, "_attack_min_count", 0), int(my_army.amount))
        acted = set()
        for u in my_army:
            u.move(self.start_location)
            acted.add(u.tag)
        if getattr(self, "raid", None) is not None:
            self.raid.request_redirect("tanks_ahead")
        print(f"[MACRO] TANKS AHEAD at t={self.time:.0f}s: "
              f"{self._tank_seen_n} enemy tanks, answer "
              f"{self._tank_answer:.1f}; {my_army.amount} units turn back")
        if self.game_log is not None:
            self.game_log._write({
                "kind": "tank_refuse", "t": round(float(self.time), 1),
                "army": int(my_army.amount),
                "enemy_tanks": self._tank_seen_n,
                "answer": round(self._tank_answer, 1)})
        return acted

    def _cliff_guard(self, my_army):
        """Stop the army dying at the foot of a cliff / ramp.

        Replay + tick logs (Nov 2026): in ~3 of 4 losses the first big
        loss was the army standing on low ground below the enemy main,
        shot by units on the plateau it had no vision of, dealing ~zero
        damage. Attack-move makes that worse: units stop to "fight"
        where they are hit.

        Trigger: units lost HP this step and the visible enemy combat
        units near them are mostly on higher ground, or there are none
        visible at all. Two hits within 2 s arm it.

        Response:
          * clearly stronger than everything we have seen
            (value >= W_CLIFF_CHARGE_RATIO x enemy) -> CHARGE: plain
            move to the enemy main for W_CLIFF_CHARGE_S so the army
            gets up the ramp and gains vision instead of stalling.
          * otherwise -> PULL OUT: move home, cancel the attack and
            require a W_CLIFF_GROW x larger army before the next one.

        Returns None when idle, else the set of tags it commanded.
        W_CLIFF_GUARD_DISABLE=1 turns it off.
        """
        if os.environ.get("W_CLIFF_GUARD_DISABLE", "0") == "1":
            return None
        try:
            t = float(self.time)
            # An ongoing charge keeps going until it expires or the
            # army has climbed.
            charge_until = getattr(self, "_cliff_charge_until", -1.0)
            top = self.enemy_start_locations[0]
            top_h = float(self.get_terrain_z_height(top))
            if t < charge_until:
                acted = set()
                for u in my_army:
                    if float(self.get_terrain_z_height(u.position)) < top_h - 1.0:
                        u.move(top)
                    else:
                        u.attack(top)
                    acted.add(u.tag)
                return acted

            prev = getattr(self, "_cliff_hp", {})
            cur = {u.tag: float(u.health + u.shield) for u in my_army}
            self._cliff_hp = cur
            hit = [u for u in my_army
                   if u.tag in prev and cur[u.tag] < prev[u.tag] - 0.5]
            if not hit:
                return None
            cx = sum(u.position.x for u in hit) / len(hit)
            cy = sum(u.position.y for u in hit) / len(hit)
            c = Point2((cx, cy))
            h = float(self.get_terrain_z_height(c))
            from . import micro_data as _md
            near = [e for e in self.enemy_units
                    if _md.is_combat(e.type_id.name) and e.distance_to(c) < 12.0]
            high = sum(1 for e in near
                       if float(self.get_terrain_z_height(e.position)) > h + 1.0)
            trapped = (not near) or (high * 2 >= len(near))
            if not trapped:
                return None
            if not near:
                intel.scan_unseen_attackers(self, c)
            last = getattr(self, "_cliff_last_hit_t", -1e9)
            self._cliff_last_hit_t = t
            if t - last > 2.0 or t - last <= 0.0:
                return None          # first hit only arms the guard

            ratio = float(os.environ.get("W_CLIFF_CHARGE_RATIO", "1.5"))
            ours = self._army_value(my_army)
            theirs = self._enemy_visible_combat_value()
            mode = "charge" if ours >= ratio * max(theirs, 1.0) else "pullout"
            acted = set()
            if mode == "charge":
                self._cliff_charge_until = t + float(
                    os.environ.get("W_CLIFF_CHARGE_S", "10"))
                for u in my_army:
                    u.move(top)
                    acted.add(u.tag)
            else:
                grow = float(os.environ.get("W_CLIFF_GROW", "1.4"))
                self._attack_min_count = min(60, int(my_army.amount * grow) + 1)
                self.attack_launched = False
                self._cliff_last_hit_t = -1e9
                for u in my_army:
                    u.move(self.start_location)
                    acted.add(u.tag)
                if getattr(self, "raid", None) is not None:
                    self.raid.request_redirect("cliff_pullout")
            print(f"[MACRO] CLIFF_GUARD {mode} at t={t:.0f}s army="
                  f"{my_army.amount} us={ours:.0f} them={theirs:.0f} "
                  f"vis={len(near)} high={high} at=({cx:.0f},{cy:.0f})")
            if self.game_log is not None:
                self.game_log._write({
                    "kind": "cliff_guard", "t": round(t, 1), "mode": mode,
                    "army": int(my_army.amount), "us": round(ours, 1),
                    "them": round(theirs, 1), "vis": len(near),
                    "high": high, "xy": [round(cx, 1), round(cy, 1)],
                    "next_min": getattr(self, "_attack_min_count", 0)})
            return acted
        except Exception as e:
            print(f"[MACRO] cliff guard raised {e}")
            return None

    def _army_value(self, army_units) -> float:
        """Total approximate supply value of our army."""
        v = 0.0
        for u in army_units:
            try:
                v += self._UNIT_VALUE.get(u.type_id.name, 1)
            except AttributeError:
                v += 1
        return v

    # Rough mineral+vespene cost per supply unit. Used by _maybe_resign
    # to convert supply-value (small numbers) into mineral-equivalent
    # value (the threshold the user set).
    _SUPPLY_TO_MINERAL_COST = 50

    async def _maybe_resign(self, my_army) -> bool:
        """Surrender if the visible enemy army has outstripped ours by
        more than W_RESIGN_THRESHOLD (mineral+vespene equivalent) for
        at least W_RESIGN_HYSTERESIS_S consecutive game-seconds.

        Returns True if we resigned this step (caller should bail out
        of on_step). on_end will still fire so all reports get written.
        """
        if self._resigned:
            return True
        # Wall-clock cap: leave the game after W_WALL_LIMIT_S real seconds
        # (default 300; 0 = no cap) so one stalemate cannot hold up a
        # batch. Leaving counts as a loss; on_end still writes all logs.
        try:
            wall_limit = float(os.environ.get("W_WALL_LIMIT_S", "300"))
        except ValueError:
            wall_limit = 300.0
        if getattr(self, "_wall_t0", None) is None:
            self._wall_t0 = time.monotonic()
        try:
            game_limit = float(os.environ.get("W_GAME_LIMIT_S", "1200"))
        except ValueError:
            game_limit = 1200.0
        if game_limit > 0 and self.time > game_limit:
            # Same idea in game time (default 20:00, 0 = no cap): an
            # unfinished game past this point is scored as a loss.
            print(f"[MACRO] GAME-TIME LIMIT at t={self.time:.0f}s")
            self._end_reason = "game_limit"
            try:
                await self.client.leave()
            except Exception as e:
                print(f"[MACRO] client.leave() failed: {e}")
            self._resigned = True
            return True
        if wall_limit > 0 and time.monotonic() - self._wall_t0 > wall_limit:
            print(f"[MACRO] WALL TIMEOUT at t={self.time:.0f}s game time "
                  f"after {wall_limit:.0f}s wall")
            self._end_reason = "wall_limit"
            try:
                await self.client.leave()
            except Exception as e:
                print(f"[MACRO] client.leave() failed: {e}")
            self._resigned = True
            return True
        # Off by default since Nov 2026 (W_RESIGN_DISABLE=0 turns it back
        # on). The rule below counts the LARGEST number of each enemy
        # unit ever seen, which never drops when they die, so after an
        # even trade the bot walked out of games it was not losing: 19
        # and 26 of 40 games in two Harder batches ended that way, with
        # 65+ workers and 4-5 bases standing. Without it the same
        # configurations won 18% and 45%.
        if os.environ.get("W_RESIGN_DISABLE", "1") == "1":
            return False
        try:
            threshold = float(os.environ.get("W_RESIGN_THRESHOLD", "2000"))
            hysteresis = float(os.environ.get("W_RESIGN_HYSTERESIS_S", "10"))
            grace_s = float(os.environ.get("W_RESIGN_GRACE_S", "120"))
        except ValueError:
            threshold, hysteresis, grace_s = 2000.0, 10.0, 120.0

        # No early-resign in the opening — AI variance is highest then
        # and we can recover from a rough start.
        if self.time < grace_s:
            return False

        our_supply = self._army_value(my_army)
        their_supply = self._enemy_visible_combat_value()
        our_cost = our_supply * self._SUPPLY_TO_MINERAL_COST
        their_cost = their_supply * self._SUPPLY_TO_MINERAL_COST
        deficit = their_cost - our_cost

        if deficit > threshold:
            if self._resign_first_t is None:
                self._resign_first_t = self.time
            elif self.time - self._resign_first_t >= hysteresis:
                print(f"[MACRO] RESIGN at t={self.time:.0f}s — "
                      f"army deficit={deficit:.0f} > {threshold} "
                      f"for {self.time - self._resign_first_t:.1f}s "
                      f"(our={our_cost:.0f} vs their={their_cost:.0f})")
                self._end_reason = "resign"
                self._end_detail = {"our_value": round(our_cost),
                                    "their_value": round(their_cost)}
                try:
                    await self.client.leave()
                except Exception as e:
                    print(f"[MACRO] client.leave() failed: {e}")
                self._resigned = True
                return True
        else:
            self._resign_first_t = None
        return False

    def _enemy_visible_combat_value(self) -> float:
        """Sum of approximate supply value across enemy unit types
        we've ever seen, weighted by max_count_seen.

        Uses max_count_seen rather than last_count because units exit
        vision frequently and we want a conservative (over-)estimate of
        enemy strength when deciding whether to engage."""
        total = 0.0
        for type_name, obs in self.observation_log.units.items():
            up = type_name.upper()
            v = self._UNIT_VALUE.get(up)
            if v is None:
                # Unknown / non-combat — skip workers, overlords used as
                # supply, etc. (Overlord excluded; queens kept since they
                # fight; workers excluded.)
                if up in ("SCV", "DRONE", "PROBE", "OVERLORD",
                           "OVERLORDTRANSPORT", "MULE",
                           "CHANGELING", "CHANGELINGMARINE",
                           "CHANGELINGZERGLING", "BROODLING",
                           "INTERCEPTOR", "LARVA", "EGG"):
                    continue
                # Default to 1 for unknown combat types
                v = 1
            total += v * obs.max_count_seen
        return total

    # ─── Engagement / scout bridges to game_log ──────────────

    def _gl_bridge_engagements(self):
        """Detect transitions in the engagement_logger and emit
        engagement_start / engagement_end events to the game log."""
        if self.game_log is None:
            return
        # 1) New active engagement?
        active = getattr(self.logger, "_active", None)
        if active is not None and self._gl_eng_active_id is None:
            try:
                start = active.start
                # Use the start snapshot for opening composition
                us_str = self._compose_str(start.my_units)
                them_str = self._compose_str(start.enemy_units)
                cx, cy = active.contact_center
                where = self._label_engagement_where((cx, cy))
                self._gl_eng_active_id = id(active)
                self.game_log.emit_engagement_start(
                    t=float(self.time),
                    where=where, us=us_str, them=them_str,
                )
            except Exception:
                self._gl_eng_active_id = id(active)
        elif active is None:
            self._gl_eng_active_id = None
        # 2) New record finalized?
        records = getattr(self.logger, "records", []) or []
        n = len(records)
        if n > self._gl_records_seen:
            for rec in records[self._gl_records_seen:n]:
                try:
                    us_lost_str = self._compose_lost_str(
                        rec.start.my_units, rec.my_lost_tags)
                    them_lost_str = self._compose_lost_str(
                        rec.start.enemy_units, rec.enemy_lost_tags)
                    verdict = self._engagement_verdict(rec)
                    where = self._label_engagement_where_from_record(rec)
                    self.game_log.emit_engagement_end(
                        t=float(rec.end.time),
                        where=where,
                        us_lost=us_lost_str,
                        them_lost=them_lost_str,
                        verdict=verdict,
                    )
                except Exception:
                    pass
            self._gl_records_seen = n

    def _gl_bridge_enemy_expansion(self):
        """Detect enemy natural/third taken via observation_log and
        emit a one-shot enemy_expand event each time."""
        if self.game_log is None:
            return
        try:
            log = self.observation_log
            if (not self._gl_enemy_natural_emitted
                    and log.natural_taken_time is not None):
                self._gl_enemy_natural_emitted = True
                xy = log.enemy_natural_pos
                self.game_log.emit_enemy_expand(
                    t=float(log.natural_taken_time),
                    kind="natural",
                    where_xy=tuple(xy) if xy else None,
                )
            if (not self._gl_enemy_third_emitted
                    and log.third_taken_time is not None):
                self._gl_enemy_third_emitted = True
                self.game_log.emit_enemy_expand(
                    t=float(log.third_taken_time),
                    kind="third",
                )
        except Exception:
            pass

    def _gl_bridge_scouts(self):
        """Detect new scout dispatches and outcomes."""
        if self.game_log is None:
            return
        # Pick the active source (optimizer or plan) — same logic as on_end
        scout_source = (self.scout_plan if self.scout_optimizer_disabled
                          else self.scout_optimizer)
        # New active dispatches: optimizer.active is a Dict[unit_type, instance]
        try:
            active = getattr(scout_source, "active", None) or {}
            current_specs = set()
            for unit_type, inst in active.items():
                spec = getattr(inst, "spec", None)
                if spec is not None:
                    current_specs.add(spec.name)
            new_specs = current_specs - self._gl_scout_active_specs
            for spec_name in new_specs:
                # Find the instance to grab dest symbol
                for unit_type, inst in active.items():
                    spec = getattr(inst, "spec", None)
                    if spec is None or spec.name != spec_name:
                        continue
                    dest_sym = (spec.waypoints[0]
                                 if spec.waypoints else "?")
                    self.game_log.emit_scout_dispatch(
                        t=float(self.time),
                        spec_name=spec_name,
                        unit_type=unit_type or spec.unit_type,
                        dest_symbol=str(dest_sym),
                    )
                    break
            self._gl_scout_active_specs = current_specs
        except Exception:
            pass
        # New completed outcomes
        try:
            completed = list(getattr(scout_source, "completed", []) or [])
            for o in completed:
                key = (getattr(o, "mission_name", ""),
                        getattr(o, "completed_at", -1))
                if key in self._gl_scout_completed_seen:
                    continue
                self._gl_scout_completed_seen.add(key)
                self.game_log.emit_scout_outcome(
                    t=float(getattr(o, "completed_at", self.time)),
                    mission_name=str(getattr(o, "mission_name", "?")),
                    outcome=str(getattr(o, "outcome", "?")),
                )
        except Exception:
            pass

    @staticmethod
    def _compose_str(unit_snapshots) -> str:
        from collections import Counter
        c = Counter(getattr(u, "type_name", "?") for u in unit_snapshots)
        # Tight notation: '4 Marine, 1 Marauder'
        return ", ".join(f"{n} {name}" for name, n in
                          sorted(c.items(), key=lambda kv: -kv[1])) or "0"

    @staticmethod
    def _compose_lost_str(start_units, lost_tags) -> str:
        from collections import Counter
        lost_set = set(lost_tags or [])
        c = Counter()
        for u in start_units:
            tag = getattr(u, "tag", None)
            if tag in lost_set:
                c[getattr(u, "type_name", "?")] += 1
        return ", ".join(f"{n} {name}" for name, n in
                          sorted(c.items(), key=lambda kv: -kv[1])) or "0"

    @staticmethod
    def _engagement_verdict(rec) -> str:
        n_us_start = len(rec.start.my_units) or 1
        n_them_start = len(rec.start.enemy_units) or 1
        us_lost = len(rec.my_lost_tags or [])
        them_lost = len(rec.enemy_lost_tags or [])
        us_pct = us_lost / n_us_start
        them_pct = them_lost / n_them_start
        if them_pct >= 0.7 and us_pct < 0.3:
            return "win"
        if us_pct >= 0.7 and them_pct < 0.3:
            return "loss"
        if them_pct >= 0.5 and us_pct >= 0.5:
            return "pyrrhic_win" if them_pct > us_pct else "pyrrhic_loss"
        if them_pct < 0.2 and us_pct < 0.2:
            return "disengage"
        return "trade"

    def _label_engagement_where(self, xy) -> str:
        try:
            anchors = {
                "home_main": (float(self.start_location.x),
                                float(self.start_location.y)),
                "enemy_main": (float(self.enemy_start_locations[0].x),
                                float(self.enemy_start_locations[0].y)),
            }
            return label_position(xy, anchors, threshold=18.0)
        except Exception:
            return f"({xy[0]:.0f},{xy[1]:.0f})"

    def _label_engagement_where_from_record(self, rec) -> str:
        # Pull center from the start snapshot (avg my_units pos)
        try:
            xs = [u.x for u in rec.start.my_units] or [0.0]
            ys = [u.y for u in rec.start.my_units] or [0.0]
            cx, cy = sum(xs) / len(xs), sum(ys) / len(ys)
            return self._label_engagement_where((cx, cy))
        except Exception:
            return "unknown"

    # ─── Game end ─────────────────────────────────────────────

    async def on_end(self, game_result):
        self.logger.finalize_game(self)
        # Bridge any final engagement transition before close
        self._gl_bridge_engagements()
        self._gl_bridge_scouts()

        if game_result == Result.Victory:
            outcome = "WIN"
        else:
            # Classify everything that isn't Victory as a loss.
            # Result.Defeat → LOSS (real defeat or our resign).
            # Result.Tie    → LOSS (stalemate / SC2 game-timeout — bot
            #                       didn't finish the enemy, counts as
            #                       a loss for win-rate purposes).
            outcome = "LOSS"
        print(f"GAME RESULT: {outcome} — macro vs "
              f"Computer({self.opponent_difficulty})")
        print(f"  total_engagements={len(self.logger.records)} "
              f"final_time={self.time:.1f}s "
              f"phase_history={self.policy.history}")

        # Layer 1 + 2 game-end telemetry — one structured line for
        # aggregation across many games.
        race = self.observation_log.enemy_race_inferred() or "?"
        race_first_seen_t = None
        # Find earliest first_seen_time of any structure/unit that
        # implied the race (proxy for "when did we know?")
        for log_dict in (self.observation_log.structures,
                          self.observation_log.units):
            for obs in log_dict.values():
                if (race_first_seen_t is None
                        or obs.first_seen_time < race_first_seen_t):
                    race_first_seen_t = obs.first_seen_time
        nat_t = self.observation_log.natural_taken_time
        third_t = self.observation_log.third_taken_time
        gas_t = self.observation_log.first_gas_time
        n_prod = self.observation_log.n_production_seen()
        # Pull scout outcomes from whichever source is driving dispatch
        scout_source = (self.scout_plan if self.scout_optimizer_disabled
                          else self.scout_optimizer)
        scout_outcomes = ",".join(
            f"{o.mission_name}:{o.outcome}@{o.completed_at:.0f}"
            for o in scout_source.completed) or "—"
        scout_pending = len(scout_source.missions)
        scout_mode = "plan" if self.scout_optimizer_disabled else "optimizer"
        print(f"[LAYER1V2] mode={scout_mode} "
              f"completed={len(scout_source.completed)} "
              f"pending={scout_pending} "
              f"outcomes={scout_outcomes}")
        print(f"[LAYER12] race={race} "
              f"race_t={race_first_seen_t if race_first_seen_t is not None else -1:.0f} "
              f"nat_t={nat_t if nat_t is not None else -1:.0f} "
              f"third_t={third_t if third_t is not None else -1:.0f} "
              f"gas_t={gas_t if gas_t is not None else -1:.0f} "
              f"n_prod={n_prod} "
              f"scout_done={scout_outcomes} "
              f"scout_pending={scout_pending}")

        # Spatial-decision PNG — what the bot *planned* geographically.
        # See mining/maps/<run>/<game_id>.png. Best-effort; failure to
        # render shouldn't block the rest of on_end.
        try:
            from .replay_map_dump import dump_for_macro_bot
            run_name = os.environ.get("RUN_NAME", "").strip()
            png_path = dump_for_macro_bot(
                self, run_name=run_name, outcome=outcome)
            if png_path:
                print(f"[MACRO] geom_replay_png={png_path}")
        except Exception as e:
            print(f"[MACRO] geom replay dump failed: "
                  f"{type(e).__name__}: {e}")

        # Dump the per-battle position snapshots for the post-game
        # report renderer.
        if self.battle_tracker is not None:
            try:
                snap_dir = (os.path.join("mining", "event_logs", self.run_name)
                             if self.run_name else "mining/event_logs")
                snap_path = os.path.join(
                    snap_dir, f"{self.game_id}_battle_snapshots.json")
                self.battle_tracker.dump_snapshots(snap_path)
            except Exception as e:
                print(f"[battle_tracker] dump on_end failed: {e}")

        # Symbolic game log: final outcome + close
        if self.game_log is not None:
            try:
                # How it ended, not just who won: the bot leaving at a
                # limit or by its resign rule is scored LOSS like a
                # destroyed base, and analysis must tell them apart.
                reason = getattr(self, "_end_reason", None) or {
                    "WIN": "victory", "LOSS": "defeat"}.get(outcome, "tie")
                self.game_log.emit_outcome(
                    t=float(self.time),
                    outcome=outcome,
                    n_engagements=len(self.logger.records),
                    phase_history=list(self.policy.history),
                    end_reason=reason,
                    end_detail=dict(
                        getattr(self, "_end_detail", None) or {},
                        wall_s=round(time.monotonic() - getattr(
                            self, "_wall_t0", time.monotonic())),
                        workers=int(self.workers.amount),
                        bases=int(self.townhalls.amount),
                        structures=int(self.structures.amount)),
                )
            finally:
                self.game_log.close()

    # ─── python-sc2 callback for build completion ─────────────

    async def on_building_construction_complete(self, unit):
        if self.game_log is None:
            return
        try:
            xy = (float(unit.position.x), float(unit.position.y))
            # Symbolic where (best effort): nearest of home_main /
            # home_natural / midfield via simple distance test.
            where_symbol = self._symbolic_anchor_for(xy)
            self.game_log.emit_build(
                t=float(self.time),
                kind_built="structure",
                what=unit.type_id.name,
                where_symbol=where_symbol,
                where_xy=xy,
            )
            # Townhall completed → emit_expand for our 2nd+ CC
            if (unit.type_id in (UnitTypeId.COMMANDCENTER,
                                   UnitTypeId.ORBITALCOMMAND,
                                   UnitTypeId.PLANETARYFORTRESS)):
                n_cc = self.townhalls.amount
                if n_cc >= 2:
                    self.game_log.emit_expand(
                        t=float(self.time), n_cc=int(n_cc),
                        where_xy=xy,
                    )
        except Exception:
            pass

    def _symbolic_anchor_for(self, xy) -> Optional[str]:
        try:
            home = (float(self.start_location.x),
                     float(self.start_location.y))
            d_home = ((xy[0] - home[0])**2 + (xy[1] - home[1])**2)**0.5
            if d_home < 8.0:
                return "home_main"
            # nearest known townhall
            nearest = None
            best_d = float("inf")
            for th in self.townhalls:
                tx, ty = float(th.position.x), float(th.position.y)
                d = ((xy[0] - tx)**2 + (xy[1] - ty)**2)**0.5
                if d < best_d:
                    best_d = d
                    nearest = (tx, ty)
            if nearest is not None and best_d < 12.0:
                return "near_th"
            return "midfield"
        except Exception:
            return None

        # Layer 3 game-end telemetry — one [LAYER3] line per milestone
        # so we can aggregate "what did we think the opp was doing at t?"
        # across many games and judge classifier accuracy.
        for ms in self._CLASSIFY_MILESTONES_S:
            res = self.classification_history.get(ms)
            if res is None:
                print(f"[LAYER3] t={ms} top=— conf=— belief=—")
                continue
            belief_str = ",".join(f"{k}={p:.2f}"
                                    for k, p in sorted(res.belief.items()))
            print(f"[LAYER3] t={ms} top={res.top_class} "
                  f"conf={res.confidence:.2f} belief={belief_str}")
        # Final classification (whatever the last call computed)
        try:
            final_res = self.opponent_classifier.classify(
                self.observation_log, game_time=self.time)
            belief_str = ",".join(f"{k}={p:.2f}"
                                    for k, p in sorted(final_res.belief.items()))
            print(f"[LAYER3_FINAL] t={int(self.time)} "
                  f"top={final_res.top_class} "
                  f"conf={final_res.confidence:.2f} "
                  f"belief={belief_str}")
        except Exception as e:
            print(f"[LAYER3_FINAL] error {e}")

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
