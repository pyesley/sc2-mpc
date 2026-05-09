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
                                      "SCOUT_"))
                }
                self.game_log.emit_meta(
                    my_race=my_race,
                    opp_race=self.opponent_race,
                    opp_diff=self.opponent_difficulty,
                    map_name=self.map_name,
                    env_overrides=env_overrides,
                )

        # Layer 1: Scouting (legacy heuristic tracker)
        self.scouting.update(self)

        # Layer 2: ObservationLog (structured enemy observations)
        self.observation_log.update(self)

        # Layer 3: Opponent classification (read-only — does not drive
        # decisions yet; we accumulate snapshots for game-end telemetry).
        self._classify_periodic()

        # Layer 1 (new): ScoutPlan dispatch
        await self._dispatch_scout_commands()

        # Layer 1: Strategic phase
        phase = self.policy.step(self, self.scouting)

        # Universals (depots lower, OC upgrade, MULE drops, depot trigger)
        await self._universals()
        # Static defense (Bunker at natural) — outside the LP because
        # the LP's target_composition doesn't include Bunker. Targets
        # the still-trickle Hard losses where the home base gets overrun
        # before army rebuild completes.
        await self._build_static_defense(phase)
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

        # Layer 3: training (each step — uses cached LP plan)
        await self._train_from_plan()

        # Combat: army control + engagement logger + SMPC dispatch
        my_army = self._army_units(phase)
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
        if (self.attack_launched
                and my_army.amount < phase.attack_unit_count * REGROUP_FRACTION):
            self.attack_launched = False
            print(f"[MACRO] REGROUP at t={self.time:.0f}s with "
                  f"{my_army.amount} army units "
                  f"(need {phase.attack_unit_count} to re-attack)")

        # Pre-engagement gate: only commit to attack if the Lanchester
        # evaluator says we should. W_LANCHESTER_DISABLE=1 falls back to
        # the linear ratio gate (W_ENGAGE_VALUE_RATIO) for A/B.
        if (not self.attack_launched
                and my_army.amount >= phase.attack_unit_count):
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
                if ev.is_engage():
                    self.attack_launched = True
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
            tgt = self._current_attack_target()
            # M0/M1/M3 micro layer — runs before fallback attack-move.
            # Returns set of unit tags it took control of so we don't
            # double-issue commands. W_MICRO_DISABLE=1 reverts to the
            # previous select-and-a-move behavior.
            micro_acted_tags: set = set()
            try:
                micro_acted_tags = self.micro.step(
                    self, my_army, tgt, skip_tags=smpc_acted_tags)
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
        elif my_army.exists:
            # Defense priority: if any enemy unit (incl. scouts) is
            # near our base, attack-move the closest defender at it.
            # Replay observation: enemy scouts walked into our base
            # while idle marines did nothing.
            home_threat = self._closest_enemy_near_home(radius=30.0)
            if home_threat is not None:
                for u in my_army.idle:
                    if u.tag in smpc_acted_tags:
                        continue
                    u.attack(home_threat)
            else:
                # Regrouping — rally idle units to home so they don't
                # auto-mine or wander.
                rally = self.start_location
                for u in my_army.idle:
                    if u.tag in smpc_acted_tags:
                        continue
                    u.move(rally)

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
        # Don't override anti_air phase — it's already specialized
        if phase.unit_weights.get(UnitTypeId.VIKINGFIGHTER, 0) >= 1.5:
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
        if self.time < float(os.environ.get("W_EXPAND_FORCE_T", "200")):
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
        await self._research_in_priority_order(plan_priority)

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
        # Default 0 — bunker construction without garrison logic was a
        # net regression at Hard (Hard-3 0% vs Hard-2 20%). Set to 1 via
        # env var to re-enable when garrison logic is added.
        target_bunkers = int(os.environ.get("W_BUNKER_COUNT", "0"))
        if target_bunkers <= 0:
            return
        n_bunker = self.structures(UnitTypeId.BUNKER).amount
        n_bunker_pending = self.already_pending(UnitTypeId.BUNKER)
        if n_bunker + n_bunker_pending >= target_bunkers:
            return
        if not self.can_afford(UnitTypeId.BUNKER):
            return
        # Place near the natural — sort our townhalls and pick the one
        # furthest from the start (i.e., the natural). Fall back to the
        # main if no natural yet.
        ths = list(self.townhalls)
        if len(ths) >= 2:
            ths.sort(key=lambda th: th.position.distance_to(
                self.start_location))
            anchor = ths[1].position
        elif ths:
            anchor = ths[0].position
        else:
            return
        # Push the bunker 6u toward the enemy (covers the natural ramp
        # for most maps).
        try:
            target_pos = anchor.towards(
                self.enemy_start_locations[0], 6)
        except Exception:
            target_pos = anchor
        try:
            await self.build(UnitTypeId.BUNKER, near=target_pos)
        except Exception as e:
            print(f"[MACRO] static-defense build failed: "
                  f"{type(e).__name__}: {e}")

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
                    for k, v in (phase.target_composition or {}).items()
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
        ordered = sorted(build_structs,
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
        # Pick the right parent structure for this addon type.
        if a in (UnitTypeId.BARRACKSTECHLAB, UnitTypeId.BARRACKSREACTOR):
            parents = self.structures(UnitTypeId.BARRACKS).ready.idle
        elif a in (UnitTypeId.FACTORYTECHLAB, UnitTypeId.FACTORYREACTOR):
            parents = self.structures(UnitTypeId.FACTORY).ready.idle
        elif a in (UnitTypeId.STARPORTTECHLAB, UnitTypeId.STARPORTREACTOR):
            parents = self.structures(UnitTypeId.STARPORT).ready.idle
        else:
            return
        for parent in parents:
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

        liberator_target = plan.train.get(UnitTypeId.LIBERATOR, 0)
        liberator_pending = self.already_pending(UnitTypeId.LIBERATOR)

        for sp in self.structures(UnitTypeId.STARPORT).ready.idle:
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
        for f in self.structures(UnitTypeId.FACTORY).ready.idle:
            if f.has_techlab and siegetank_pending < siegetank_target:
                if (self.can_afford(UnitTypeId.SIEGETANK)
                        and self.supply_left >= 3):
                    f.train(UnitTypeId.SIEGETANK)
                    siegetank_pending += 1

    # ─── Army definition for engagement logger ────────────────

    def _current_attack_target(self) -> Point2:
        # Prefer visible enemy structures; fall back to original
        # spawn location.
        if self.enemy_structures.exists:
            return self.enemy_structures.closest_to(
                self.start_location).position
        return self.attack_target

    def _army_units(self, phase: Phase):
        # Use the active race plan's composition if available; the
        # phase target may not include Tank/Liberator yet.
        plan = self._active_race_plan_unconditional()
        if plan is not None:
            army_types = set(plan.target_composition.keys())
        else:
            army_types = set(phase.target_composition.keys())
        army_types -= {UnitTypeId.SCV, UnitTypeId.BANSHEE}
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
        if os.environ.get("W_RESIGN_DISABLE", "0") == "1":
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
                self.game_log.emit_outcome(
                    t=float(self.time),
                    outcome=outcome,
                    n_engagements=len(self.logger.records),
                    phase_history=list(self.policy.history),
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
