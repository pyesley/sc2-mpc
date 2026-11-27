"""ScoutOptimizer — Layer 1 v2.

Each tick the optimizer:
  1. Advances any currently-active ScoutActionInstances (one per
     unit-type slot — SCV / Reaper / Medivac / etc.).
  2. For each free unit-type slot, scores every applicable library
     entry against the current belief and picks the argmax of
     J(a) / cost(a).

The objective:
                 w_H · ΔH(belief, predicted_obs_a)
                 + w_U · E[# new unit types]
                 + w_B · E[# new structure types]
                 + w_A · area_score(a)
    J(a)  =      ─────────────────────────────────────────
                 cost(a, game_state)

ΔH is the Bayes-adaptive expected entropy reduction of the
opponent-class belief after running action a. Concretely:

    ΔH(a) = H(prior) − Σ_c prior[c] · H(classify(log + obs_a[c]))

Cost is unit-type and game-state dependent — pulling an SCV at t=15s
with 12 SCVs is expensive; at t=12:00 with 60 SCVs it's near zero.
"""

from __future__ import annotations

import math
import os
import copy
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from ..observation_log import (GAS_STRUCTURE_NAMES, ObservationLog,
                                 PROTOSS_PROD, TERRAN_PROD, TOWNHALL_NAMES,
                                 TypeObservation, ZERG_PROD)
from ..opponent_classifier import OpponentClassifier
from ..scout_plan import DONE, MissionOutcome, ScoutCommand
from .library import LibraryEntry, ScoutActionLibrary
from .runtime import ScoutActionInstance
from .spec import ScoutActionSpec, UNIT_NONE, UNIT_REAPER, UNIT_SCV
from .symbols import ground_symbol


# ── Knobs (env-var overridable for Eureka) ───────────────────

def _env_float(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, default))
    except Exception:
        return default


# Numerator weights
W_OPT_H = _env_float("W_OPT_H", 4.0)              # ΔH (nats)
W_OPT_U = _env_float("W_OPT_U", 0.5)              # new unit types
W_OPT_B = _env_float("W_OPT_B", 0.7)              # new structure types
W_OPT_A = _env_float("W_OPT_A", 0.2)              # area_score

# Activation threshold — argmax must clear this to fire (else idle)
W_OPT_THRESHOLD = _env_float("W_OPT_THRESHOLD", 0.05)

# Cost knobs — per unit type baseline kill probability.
# spec.risk_modifier multiplies into these (default 1.0).
W_OPT_SCV_BASE_RISK = _env_float("W_OPT_SCV_BASE_RISK", 0.15)
W_OPT_SCV_VALUE = _env_float("W_OPT_SCV_VALUE", 50.0)
W_OPT_SCV_DURATION_RATE = _env_float("W_OPT_SCV_DURATION_RATE", 0.27)
# minerals lost per second of pulled-SCV time (~16/min)

W_OPT_REAPER_BASE_RISK = _env_float("W_OPT_REAPER_BASE_RISK", 0.15)
W_OPT_REAPER_VALUE = _env_float("W_OPT_REAPER_VALUE", 75.0)

W_OPT_MEDIVAC_BASE_RISK = _env_float("W_OPT_MEDIVAC_BASE_RISK", 0.05)
W_OPT_MEDIVAC_VALUE = _env_float("W_OPT_MEDIVAC_VALUE", 200.0)

# Path-length / dwell parameters in the duration estimate
W_OPT_TRAVEL_PER_WP_SEC = _env_float("W_OPT_TRAVEL_PER_WP_SEC", 10.0)

# Observed-kill feedback. After every mission with outcome="killed",
# the optimizer increments self.recent_kills[spec_name]; cost grows as
# (1 + W_OPT_KILL_PENALTY * recent_kills). No decay in v1 — kills
# accumulate over the game so the optimizer learns to abandon doomed
# specs. Add decay later if conditions change mid-game (e.g., after
# we kill their static defense).
W_OPT_KILL_PENALTY = _env_float("W_OPT_KILL_PENALTY", 1.0)

# Idle has a tiny non-zero cost to break ties — picking idle when J=0
# and other actions are also J=0 should not require a tiebreak.
W_OPT_IDLE_COST = _env_float("W_OPT_IDLE_COST", 0.5)

# Frequency-prior multiplier (boost actions that pros use)
W_OPT_FREQ_PRIOR = _env_float("W_OPT_FREQ_PRIOR", 0.0)

# Cooldown after a finished mission before the same unit-type slot
# can pick a new action. Prevents thrashing.
W_OPT_SLOT_COOLDOWN_SEC = _env_float("W_OPT_SLOT_COOLDOWN_SEC", 30.0)


# ── Structure type lookup (for splitting new-types into U vs B) ──

STRUCTURE_TYPE_NAMES = frozenset(
    TOWNHALL_NAMES | GAS_STRUCTURE_NAMES
    | TERRAN_PROD | PROTOSS_PROD | ZERG_PROD
    | {
        # Tier-2 / tech buildings the classifier looks at
        "GhostAcademy", "FusionCore", "Armory",
        "TwilightCouncil", "TemplarArchive", "DarkShrine",
        "RoboticsBay", "FleetBeacon",
        "InfestationPit", "HydraliskDen", "UltraliskCavern",
        "GreaterSpire",
        # Common static defense / common buildings spec authors might use
        "EngineeringBay", "Bunker", "MissileTurret", "SensorTower",
        "PhotonCannon", "ShieldBattery", "PylonCharged", "Pylon",
        "SpineCrawler", "SporeCrawler", "NydusNetwork", "LurkerDen",
    }
)


# ── Score breakdown (for telemetry) ──────────────────────────

@dataclass
class ActionScore:
    spec_name: str
    available: bool
    delta_h: float
    new_units: float
    new_structs: float
    area: float
    numerator: float
    cost: float
    j_per_cost: float
    reason_unavailable: str = ""


# ── Optimizer ────────────────────────────────────────────────

class ScoutOptimizer:
    """Layer 1 v2 picker. Replaces ScoutPlan when enabled.

    Feeds the same ScoutCommand list per tick that ScoutPlan did, so
    the macro_bot dispatch code stays unchanged. Differs only in
    *which* action gets activated and *when*.
    """

    def __init__(self, library: ScoutActionLibrary,
                 classifier: OpponentClassifier):
        self.library = library
        self.classifier = classifier
        # Per-unit-type-slot state
        self.active: Dict[str, ScoutActionInstance] = {}
        # Cooldown end times, per unit-type slot
        self.cooldown_until: Dict[str, float] = {}
        # Completed missions (compatible with ScoutPlan API)
        self.completed: List[MissionOutcome] = []
        # Per-spec count of "killed" outcomes — feeds into future cost
        # so the optimizer learns to abandon doomed specs.
        self.recent_kills: Dict[str, int] = {}
        # Last belief — kept for telemetry
        self.last_belief: Dict[str, float] = {}
        self.last_scores: List[ActionScore] = []

    # ── Telemetry compatibility ──────────────────────────────

    @property
    def missions(self):
        """Compatibility shim with ScoutPlan: 'pending' missions = active."""
        return list(self.active.values())

    def summary(self) -> str:
        active = sum(1 for _ in self.active.values())
        done = len(self.completed)
        outcomes = ",".join(f"{o.mission_name}:{o.outcome}"
                             for o in self.completed)
        return f"scout: active={active} done={done} [{outcomes}]"

    # ── Per-tick driver ─────────────────────────────────────

    def step(self, bot, log: ObservationLog) -> List[ScoutCommand]:
        commands: List[ScoutCommand] = []
        now = float(bot.time)

        # 1) Advance active instances; collect commands and reap finished ones
        finished_slots: List[str] = []
        for unit_type, inst in self.active.items():
            cmd = inst.step(bot, log)
            if cmd is not None:
                commands.append(cmd)
            if inst.state == "DONE":
                outcome = inst.make_outcome()
                if outcome is not None:
                    self.completed.append(outcome)
                    if outcome.outcome == "killed":
                        # Bump per-spec kill count → raises future cost
                        spec_name = inst.spec.name
                        self.recent_kills[spec_name] = (
                            self.recent_kills.get(spec_name, 0) + 1)
                finished_slots.append(unit_type)
                self.cooldown_until[unit_type] = now + W_OPT_SLOT_COOLDOWN_SEC
        for ut in finished_slots:
            del self.active[ut]

        # 2) Pick new actions for free slots
        try:
            self.last_belief = self.classifier.classify(log,
                                                         game_time=now).belief
        except Exception:
            self.last_belief = {}
        new_cmd = self._pick_for_free_slots(bot, log, now)
        if new_cmd is not None:
            commands.append(new_cmd)

        return commands

    # ── Action selection ────────────────────────────────────

    def _pick_for_free_slots(self, bot, log: ObservationLog,
                              now: float) -> Optional[ScoutCommand]:
        """Score all candidate library entries and instantiate the
        argmax-J/cost one whose unit-type slot is currently free.

        Returns the first move command for the newly instantiated
        action, or None if no action was activated this tick."""
        my_race = self._my_race(bot)
        opp_race = log.enemy_race_inferred()
        candidates = self.library.candidates_for(my_race, opp_race, now)

        best_score = -math.inf
        best_entry: Optional[LibraryEntry] = None
        best_breakdown: Optional[ActionScore] = None
        scores: List[ActionScore] = []

        for entry in candidates:
            spec = entry.spec
            # Skip slots that are busy or cooling down
            slot = spec.unit_type
            if slot != UNIT_NONE:
                if slot in self.active:
                    scores.append(ActionScore(spec.name, False, 0, 0, 0,
                                                0, 0, 0, 0,
                                                "slot_busy"))
                    continue
                if self.cooldown_until.get(slot, 0.0) > now:
                    scores.append(ActionScore(spec.name, False, 0, 0, 0,
                                                0, 0, 0, 0,
                                                "slot_cooldown"))
                    continue
            if slot == UNIT_SCV:
                from .. import intel
                scv_kills = sum(
                    1 for o in self.completed
                    if o.outcome == "killed"
                    and getattr(o, "scout_unit_type", "") in ("", UNIT_SCV)
                    and "medivac" not in o.mission_name
                    and "reaper" not in o.mission_name)
                if not intel.scv_scout_allowed(bot, spec.name, scv_kills):
                    scores.append(ActionScore(spec.name, False, 0, 0, 0,
                                                0, 0, 0, 0,
                                                "scv_restraint"))
                    continue
            # Score the spec
            score = self._score_spec(spec, entry, bot, log, now)
            scores.append(score)
            if not score.available:
                continue
            if score.j_per_cost > best_score:
                best_score = score.j_per_cost
                best_entry = entry
                best_breakdown = score

        self.last_scores = scores

        if best_entry is None or best_breakdown is None:
            return None
        # Below threshold → idle
        if best_breakdown.j_per_cost < W_OPT_THRESHOLD:
            # If 'idle' was the argmax (which happens at t<60), we still
            # don't activate anything — idle is a no-op.
            return None
        if best_entry.spec.is_idle():
            return None

        # Instantiate and run the first tick
        return self._instantiate(best_entry.spec, bot, log, now)

    # ── Scoring ─────────────────────────────────────────────

    def _score_spec(self, spec: ScoutActionSpec, entry: LibraryEntry,
                     bot, log: ObservationLog, now: float) -> ActionScore:
        # Idle is special — always available, fixed score
        if spec.is_idle():
            return ActionScore(spec.name, True, 0, 0, 0, 0,
                                0.0, W_OPT_IDLE_COST, 0.0)

        # Unit availability
        if not self._has_available_unit(bot, spec.unit_type):
            return ActionScore(spec.name, False, 0, 0, 0, 0, 0, 0, 0,
                                f"no_{spec.unit_type}_available")
        # Symbols groundable?
        wp_xy = self._ground_waypoints(spec, bot, log)
        if wp_xy is None:
            return ActionScore(spec.name, False, 0, 0, 0, 0, 0, 0, 0,
                                "ungroundable_waypoint")

        # Numerator components
        delta_h = self._delta_h(spec, log, self.last_belief, now)
        new_units, new_structs = self._expected_new_types(spec, log)

        numerator = (W_OPT_H * delta_h
                      + W_OPT_U * new_units
                      + W_OPT_B * new_structs
                      + W_OPT_A * spec.area_score)

        # Apply optional frequency prior
        if W_OPT_FREQ_PRIOR > 0:
            numerator *= (1.0 + W_OPT_FREQ_PRIOR * entry.frequency)

        # Denominator
        cost = self._cost(spec, bot, log, now)
        cost = max(cost, 0.1)   # clamp away from zero
        j_per_cost = numerator / cost

        return ActionScore(spec_name=spec.name,
                            available=True,
                            delta_h=delta_h,
                            new_units=new_units,
                            new_structs=new_structs,
                            area=spec.area_score,
                            numerator=numerator,
                            cost=cost,
                            j_per_cost=j_per_cost)

    def _delta_h(self, spec: ScoutActionSpec, log: ObservationLog,
                  belief: Dict[str, float], t: float) -> float:
        if not belief or not spec.expected_obs:
            return 0.0
        H_prior = self._entropy(belief)
        if H_prior <= 1e-6:
            return 0.0
        H_post_expected = 0.0
        for c, p_c in belief.items():
            if p_c < 1e-4:
                continue
            obs = spec.expected_obs.get(c, {})
            if not obs:
                # No predicted observations for this class —
                # posterior == prior → H_post = H_prior
                H_post_expected += p_c * H_prior
                continue
            log_clone = self._clone_with_obs(log, obs, t)
            try:
                posterior = self.classifier.classify(
                    log_clone, game_time=t).belief
            except Exception:
                posterior = belief
            H_post_expected += p_c * self._entropy(posterior)
        return max(0.0, H_prior - H_post_expected)

    def _expected_new_types(self, spec: ScoutActionSpec,
                             log: ObservationLog) -> Tuple[float, float]:
        """Expected counts of (new_unit_types, new_struct_types), weighted
        by current belief."""
        if not self.last_belief:
            return 0.0, 0.0
        n_units = 0.0
        n_structs = 0.0
        for c, p_c in self.last_belief.items():
            if p_c < 1e-4:
                continue
            obs = spec.expected_obs.get(c, {})
            for type_name in obs:
                if log.has_seen(type_name):
                    continue
                if type_name in STRUCTURE_TYPE_NAMES:
                    n_structs += p_c
                else:
                    n_units += p_c
        return n_units, n_structs

    def _cost(self, spec: ScoutActionSpec, bot,
               log: ObservationLog, now: float) -> float:
        ut = spec.unit_type
        if ut == UNIT_NONE:
            return W_OPT_IDLE_COST

        # Path-length-aware duration. Each waypoint takes ~10s of travel
        # plus the spec's dwell time plus a return leg. This matters
        # because a 3-waypoint perimeter circle takes much longer (and
        # is more dangerous) than a 1-waypoint quick poke.
        n_wp = max(1, len(spec.waypoints))
        duration = (n_wp * W_OPT_TRAVEL_PER_WP_SEC
                     + spec.dwell_seconds
                     + W_OPT_TRAVEL_PER_WP_SEC)   # return leg

        # Per-unit-type baseline kill probability × spec.risk_modifier.
        # No more name-substring sniffing — authors set risk_modifier
        # explicitly when writing a spec.
        if ut == UNIT_SCV:
            base_risk = W_OPT_SCV_BASE_RISK
            unit_value = W_OPT_SCV_VALUE
            n_scvs = self._n_workers(bot)
            scarcity = max(0.4, min(3.0, 14.0 / max(1, n_scvs)))
            mineral_cost = duration * W_OPT_SCV_DURATION_RATE * scarcity
        elif ut == UNIT_REAPER:
            base_risk = W_OPT_REAPER_BASE_RISK
            unit_value = W_OPT_REAPER_VALUE
            mineral_cost = 0.0
        else:    # Medivac, Observer, Overlord, Drone, Probe — fall through
            base_risk = W_OPT_MEDIVAC_BASE_RISK
            unit_value = W_OPT_MEDIVAC_VALUE
            mineral_cost = 0.0

        risk = base_risk * spec.risk_modifier
        kill_cost = risk * unit_value

        # Observed-kill feedback: if this spec has been killed N times
        # already this game, scale future cost by (1 + W·N). With
        # default penalty=1.0: 1 kill → 2x, 2 kills → 3x, ...
        kill_count = self.recent_kills.get(spec.name, 0)
        feedback_mult = 1.0 + W_OPT_KILL_PENALTY * kill_count

        return (mineral_cost + kill_cost) * feedback_mult

    # ── Instantiation ──────────────────────────────────────

    def _instantiate(self, spec: ScoutActionSpec, bot,
                      log: ObservationLog, now: float) -> Optional[ScoutCommand]:
        scout = self._select_scout(bot, spec.unit_type)
        if scout is None:
            return None
        wp_xy = self._ground_waypoints(spec, bot, log)
        if wp_xy is None:
            return None
        retreat_xy = ground_symbol(spec.retreat_to, bot, log)
        if retreat_xy is None:
            try:
                retreat_xy = (float(bot.start_location.x),
                               float(bot.start_location.y))
            except Exception:
                retreat_xy = wp_xy[0]
        inst = ScoutActionInstance(
            spec=spec,
            scout_tag=int(scout.tag),
            waypoints_xy=tuple(wp_xy),
            retreat_to_xy=retreat_xy,
            triggered_at=now,
        )
        self.active[spec.unit_type] = inst
        # Run one tick to emit the dispatch command
        return inst.step(bot, log)

    # ── Helpers ─────────────────────────────────────────────

    def _ground_waypoints(self, spec: ScoutActionSpec, bot,
                           log: ObservationLog
                           ) -> Optional[List[Tuple[float, float]]]:
        wps: List[Tuple[float, float]] = []
        for sym in spec.waypoints:
            xy = ground_symbol(sym, bot, log)
            if xy is None:
                return None
            wps.append(xy)
        # If the spec dwells but has no waypoints (shouldn't happen),
        # treat dwell_at as the waypoint.
        if not wps and spec.dwell_at is not None:
            xy = ground_symbol(spec.dwell_at, bot, log)
            if xy is None:
                return None
            wps.append(xy)
        return wps

    def _has_available_unit(self, bot, unit_type: str) -> bool:
        return self._select_scout(bot, unit_type) is not None

    def _select_scout(self, bot, unit_type: str):
        if unit_type == UNIT_NONE:
            return None
        if unit_type == UNIT_SCV:
            workers = list(getattr(bot, "workers", []) or [])
            if not workers:
                return None
            for w in workers:
                if getattr(w, "is_idle", False):
                    return w
            return workers[0]
        # Other unit types — find from bot.units by type-name match.
        units = list(getattr(bot, "units", []) or [])
        for u in units:
            try:
                if u.type_id.name.upper() == unit_type.upper():
                    return u
            except AttributeError:
                continue
        return None

    def _n_workers(self, bot) -> int:
        try:
            return int(bot.workers.amount)
        except Exception:
            try:
                return len(list(bot.workers))
            except Exception:
                return 16

    def _my_race(self, bot) -> str:
        try:
            r = bot.race.name
            return {"Terran": "T", "Protoss": "P", "Zerg": "Z"}.get(r, "T")
        except Exception:
            return "T"

    def _clone_with_obs(self, log: ObservationLog,
                         obs: Dict[str, int], t: float) -> ObservationLog:
        """Return a deep-copied ObservationLog with `obs` (a dict of
        type_name → count) merged in as if observed at time t. Used
        for ΔH posterior computation."""
        clone = copy.deepcopy(log)
        for type_name, count in obs.items():
            target_dict = (clone.structures
                            if type_name in STRUCTURE_TYPE_NAMES
                            else clone.units)
            existing = target_dict.get(type_name)
            if existing is None:
                target_dict[type_name] = TypeObservation(
                    type_name=type_name,
                    first_seen_time=t,
                    last_seen_time=t,
                    max_count_seen=count,
                    last_count=count,
                )
            else:
                existing.last_seen_time = t
                existing.max_count_seen = max(
                    existing.max_count_seen, count)
                existing.last_count = count
        return clone

    @staticmethod
    def _entropy(belief: Dict[str, float]) -> float:
        h = 0.0
        for p in belief.values():
            if p > 1e-9:
                h -= p * math.log(p)
        return h
