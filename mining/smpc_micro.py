"""Hierarchical SMPC controller for army-level micro decisions.

Replaces the phase-machine dispatcher (PHASE_APPROACH / ENGAGED /
RETREAT). For each step:

  1. Sample candidate actions {ATTACK, KITE, HOLD, RETREAT}
  2. Roll each forward via lanchester_sim.rollout()
  3. Score with smpc_cost.cost()
  4. Pick lowest-cost action
  5. Translate to per-unit commands

Replanning cadence: every W_SMPC_REPLAN_S game-seconds (default 1.5).
Between replans, the cached action is executed.

Per-unit command translation:
  ATTACK     → u.attack(enemy_centroid)            (attack-move forward)
  KITE       → u.attack(point towards home)        (attack-move backward)
  HOLD       → u.attack(my_position) for each unit (stand and shoot)
  RETREAT    → u.attack(home)                      (attack-move home)

The KEY architectural change vs the phase machine: actions are CHOSEN
to minimize cost, not gated on hard thresholds. So in 5M-vs-8Z, the
SMPC will pick KITE if it has the lowest cost (kills 2 zealots, no
losses, time penalty acceptable) over ATTACK (catastrophic loss).

Env knobs:
  W_USE_SMPC=1               → use this controller (default off, dispatcher uses phase machine)
  W_SMPC_REPLAN_S=1.5        → re-plan cadence in game-seconds
  W_SMPC_HORIZON_S=10.0      → rollout horizon
  W_SMPC_DEBUG=1             → print explain() for each decision
"""

from __future__ import annotations

import os
from collections import Counter
from dataclasses import dataclass
from typing import Dict, List, Optional, Set, Tuple

from sc2.position import Point2

from . import lanchester_sim as lan
from . import micro_data as md
from . import micro_primitives
from . import smpc_cost


@dataclass
class SMPCDecision:
    """The output of one SMPC step. Used by the dispatcher to issue
    per-unit commands and by the GameLog for telemetry."""
    action: str
    target_xy: Point2
    explain: str = ""        # human-readable breakdown
    rollout_results: Optional[List] = None   # all candidate rollouts


def _f(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, str(default)))
    except ValueError:
        return default


def _comp_dict(units) -> Dict[str, int]:
    c: Counter = Counter()
    for u in units:
        try:
            c[u.type_id.name] += 1
        except AttributeError:
            pass
    return dict(c)


def _centroid(units) -> Optional[Point2]:
    if not units:
        return None
    n = 0
    sx = sy = 0.0
    for u in units:
        sx += u.position.x
        sy += u.position.y
        n += 1
    if n == 0:
        return None
    return Point2((sx / n, sy / n))


class SMPCController:
    """Stateful — caches the most-recent action so we don't re-plan
    every step. Replans every REPLAN_S game-seconds."""

    def __init__(self):
        self._last_decision_t: float = -1e9
        self._cached_decision: Optional[SMPCDecision] = None

    @staticmethod
    def enabled() -> bool:
        return os.environ.get("W_USE_SMPC", "0") == "1"

    def decide(self, my_units, enemy_units,
                home_position: Point2,
                game_time: float,
                force: bool = False) -> Optional[SMPCDecision]:
        """Return the chosen action + target. If not time to re-plan,
        return cached decision. The first call always plans (force is
        implicit when there's no cached decision)."""
        replan_s = _f("W_SMPC_REPLAN_S", 0.5)
        if not force and self._cached_decision is not None:
            if game_time - self._last_decision_t < replan_s:
                return self._cached_decision

        us_comp = _comp_dict(my_units)
        them_comp = _comp_dict(enemy_units)

        # Filter out non-combat / structures
        us_comp = {k: v for k, v in us_comp.items() if md.is_combat(k)}
        them_comp = {k: v for k, v in them_comp.items() if md.is_combat(k)}

        if not us_comp:
            return None

        # Distance: us-centroid to enemy-centroid, or far if no enemy.
        us_c = _centroid(my_units)
        them_c = _centroid(enemy_units) if enemy_units else None
        distance = (us_c.distance_to(them_c) if (us_c and them_c) else 30.0)

        horizon = _f("W_SMPC_HORIZON_S", 10.0)

        # Candidate actions to evaluate.
        actions = [lan.ACTION_ATTACK, lan.ACTION_KITE,
                    lan.ACTION_HOLD, lan.ACTION_RETREAT]
        # (drop-HOLD-in-range fix tried and regressed; reverted to
        # always considering all 4 actions)

        # Roll out each candidate
        us_value_init = lan.supply_cost(us_comp)
        them_value_init = lan.supply_cost(them_comp)
        results = []
        for a in actions:
            r = lan.rollout(us_comp, them_comp, action=a,
                             distance=distance, horizon_s=horizon)
            j = smpc_cost.cost(r, us_value_init, them_value_init)
            results.append((j, r))

        results.sort(key=lambda kv: kv[0])
        best_j, best_r = results[0]

        # Engagement-entry veto: if the rollout-time win probability is
        # very low (we'd lose a fight we're choosing to start), force
        # RETREAT. The pre-engagement evaluator and the SMPC's J-min
        # were reaching opposite conclusions on the same state — this
        # was the dominant pattern across 9/12 LOSS narratives.
        veto_threshold = _f("W_SMPC_VETO_WIN_P", 0.35)
        # win_prob from the best action's rollout (lower is more likely
        # we'd lose). Apply only when there's still a battle to RETREAT
        # from (enemy_units present).
        if (enemy_units
                and best_r.action in (lan.ACTION_ATTACK, lan.ACTION_HOLD)
                and best_r.us_value_lost > 0):
            # Use the alternative RETREAT rollout's J — if RETREAT is
            # within 50% of best_J cost, force it.
            retreat_pair = next((p for p in results
                                  if p[1].action == lan.ACTION_RETREAT),
                                 None)
            best_pair = (best_j, best_r)
            if retreat_pair is not None:
                # Compute "would we win at all?" — we already have
                # rollout. Use the win indicator from best_r.
                # Heuristic: us_value_lost / us_value_init > 0.6 → force retreat
                if (us_value_init > 0
                        and best_r.us_value_lost / us_value_init > 0.6):
                    best_j, best_r = retreat_pair

        # Symmetric hysteresis: small bias against switching action
        # to dampen Lanchester rollout noise. Asymmetric (30% to leave
        # ATTACK) was tried and regressed the suite. Default 10% in
        # both directions.
        hyst = _f("W_SMPC_HYSTERESIS_FRAC", 0.10)
        hyst_attack = _f("W_SMPC_HYSTERESIS_ATTACK_FRAC", 0.10)
        if (self._cached_decision is not None
                and best_r.action != self._cached_decision.action):
            # Re-find the cached action's J under the current rollout
            cached_action = self._cached_decision.action
            cached_j = next((j for j, r in results
                              if r.action == cached_action), None)
            if cached_j is not None:
                # Use stronger hysteresis when leaving ATTACK
                effective_hyst = (hyst_attack
                                    if cached_action == lan.ACTION_ATTACK
                                    else hyst)
                threshold = cached_j - abs(cached_j) * effective_hyst
                if best_j > threshold:
                    # Not a big enough improvement — stick with cached
                    best_r = next(r for j, r in results
                                   if r.action == cached_action)
                    best_j = cached_j

        # Compose target xy
        target_xy = self._action_to_target(best_r.action, us_c,
                                              them_c, home_position)

        explain_lines = []
        for j, r in results:
            star = "*" if r.action == best_r.action else " "
            explain_lines.append(f" {star} {smpc_cost.explain(r, us_value_init, them_value_init)}")
        explain = "\n".join(explain_lines)

        decision = SMPCDecision(
            action=best_r.action,
            target_xy=target_xy,
            explain=explain,
            rollout_results=[r for _j, r in results],
        )
        self._cached_decision = decision
        self._last_decision_t = game_time

        if os.environ.get("W_SMPC_DEBUG", "0") == "1":
            print(f"[SMPC] t={game_time:.1f}s "
                  f"us={us_comp} them={them_comp} dist={distance:.1f}\n"
                  f"{explain}\n"
                  f"  → action={best_r.action}  target={target_xy}")

        return decision

    @staticmethod
    def _action_to_target(action: str,
                            us_c: Optional[Point2],
                            them_c: Optional[Point2],
                            home: Point2) -> Point2:
        """Map an action to a target Point2 the per-unit attack-move
        should aim at."""
        if us_c is None:
            return home
        if action == lan.ACTION_ATTACK:
            # Toward enemy centroid, or further into enemy territory
            if them_c is None:
                return home   # no enemy known; do nothing-ish
            return Point2((them_c.x, them_c.y))
        elif action == lan.ACTION_KITE:
            # Step backward — away from enemy, but not all the way home.
            # Aim at a point ~6 game-units behind us along the (us → home) axis.
            if them_c is None:
                return us_c
            # direction = us_c - them_c, scaled to ~6u
            dx = us_c.x - them_c.x
            dy = us_c.y - them_c.y
            d = max((dx * dx + dy * dy) ** 0.5, 1e-3)
            return Point2((us_c.x + (dx / d) * 6.0,
                            us_c.y + (dy / d) * 6.0))
        elif action == lan.ACTION_HOLD:
            return us_c
        elif action == lan.ACTION_RETREAT:
            return home
        return home

    def step(self, bot, my_units, enemy_units,
              home_position: Point2) -> Set[int]:
        """Issue per-unit commands based on the SMPC decision. Returns
        set of unit tags commanded.

        Per-action execution:
          ATTACK  → attack-move toward enemy (commit to engage)
          KITE    → stutter-step (real kiting via M3 primitive)
          HOLD    → focus-fire on closest in-range enemy
          RETREAT → attack-move home

        Churn protection: ATTACK and RETREAT only re-issue commands on
        decision change or to idle units. KITE and HOLD must run every
        step (they're per-tick primitives by nature).
        """
        prev_decision = self._cached_decision
        prev_t = self._last_decision_t
        decision = self.decide(my_units, enemy_units,
                                 home_position, float(bot.time))
        if decision is None:
            return set()
        replanned = (prev_decision is None
                      or prev_decision.action != decision.action
                      or self._last_decision_t != prev_t)

        action = decision.action

        # Ghost EMP — fire at engagement-start for ATTACK / HOLD / KITE.
        # Execution-layer counterpart to the alpha-strike model.
        if action in (lan.ACTION_ATTACK, lan.ACTION_HOLD,
                       lan.ACTION_KITE):
            try:
                micro_primitives.ghost_emp_cast(
                    bot, my_units, enemy_units)
            except Exception:
                pass

        # Stim (W_SMPC_STIM=1, off by default until tested): this
        # route used to bypass the phase machine's stim_on_contact, so
        # with W_USE_SMPC=1 - every benchmark game - Marines and
        # Marauders never used the Stimpack the bot researches by 7:10.
        # Arena, Nov 28 2026 (mining/arena.py, 24 Marauders vs 30
        # Roaches, same cost): margin +0.58 and Stim on 0% of steps with
        # this control; +0.77 with attack-move plus Stim on contact.
        if (action in (lan.ACTION_ATTACK, lan.ACTION_HOLD, lan.ACTION_KITE)
                and os.environ.get("W_SMPC_STIM", "0") == "1"):
            try:
                from sc2.ids.upgrade_id import UpgradeId as _Up
                if _Up.STIMPACK in bot.state.upgrades:
                    fighters = bot.enemy_units.tags_in(
                        {e.tag for e in enemy_units
                         if md.is_combat(e.type_id.name)})
                    if fighters:
                        micro_primitives.stim_on_contact(
                            bot, my_units, fighters)
            except Exception:
                pass

        # Marine split — only on committed ATTACK (not HOLD). HOLD's
        # value comes from concentrated focus-fire; spreading there
        # weakens DPS. KITE handles spacing via stutter-step naturally.
        split_acted: Set[int] = set()
        if action == lan.ACTION_ATTACK:
            try:
                split_acted = micro_primitives.marine_split(
                    bot, my_units, enemy_units)
            except Exception:
                split_acted = set()

        # KITE: per-step stutter-step. This IS the execution layer for
        # ranged-vs-melee fights. The decision layer says "kite" — the
        # M3 primitive does the actual back-step-and-shoot rhythm.
        if action == lan.ACTION_KITE:
            return self._exec_kite(bot, my_units, enemy_units, decision)

        # HOLD: focus-fire each step on closest in-range enemy.
        if action == lan.ACTION_HOLD:
            return self._exec_hold(bot, my_units, enemy_units, decision)

        # ATTACK / RETREAT: ALWAYS issue the command (no churn check).
        # The previous churn protection (replanned or is_idle) caused
        # this bug: units with stale prior orders (from macro_bot's
        # initial attack_launched fallback toward enemy_main) wouldn't
        # get re-commanded by SMPC. Instead they'd fall through to
        # macro_bot's fallback that issues u.attack(enemy_main_corner),
        # making marines walk AWAY from harassers in their base.
        # In a 14M vs 2M defensive engagement, marines marched to
        # enemy main while 2 harassers shot them in the back — 0
        # damage dealt over 12s, all 14 dead.
        # Re-issuing attack-move every replan keeps the target fresh
        # and aligned with SMPC's decision (which uses actual enemy
        # centroid). SC2 attack-move is idempotent for the unit's
        # current behavior — re-issuing does not break stutter.
        acted: Set[int] = set(split_acted)
        for u in my_units:
            if u.tag in split_acted:
                continue
            try:
                u.attack(decision.target_xy)
                acted.add(u.tag)
            except Exception:
                pass
        return acted

    @staticmethod
    def _exec_kite(bot, my_units, enemy_units,
                    decision: SMPCDecision) -> Set[int]:
        """Stutter-step kite: run M3 stutter_step primitive on the army.
        Units that don't get a stutter command (because no enemy is in
        their kite range) fall back to attack-move toward the kite
        target (so they don't sit idle)."""
        acted: Set[int] = set()
        # Filter enemy_units to combat units (drops workers/structures)
        try:
            combat = bot.enemy_units.filter(
                lambda e: md.is_combat(e.type_id.name))
        except Exception:
            combat = enemy_units
        # 1. Stutter primitive (handles ranged kite with cooldown checks)
        try:
            stutter_acted = micro_primitives.stutter_step(
                bot, my_units, combat)
            acted |= stutter_acted
        except Exception:
            pass
        # 2. Anyone the primitive didn't claim → attack-move to kite target
        for u in my_units:
            if u.tag in acted:
                continue
            try:
                u.attack(decision.target_xy)
                acted.add(u.tag)
            except Exception:
                pass
        return acted

    @staticmethod
    def _exec_hold(bot, my_units, enemy_units,
                    decision: SMPCDecision) -> Set[int]:
        """Stand-and-shoot: focus_fire primitive for everyone. Units
        without a target fall back to attack-move at current position."""
        acted: Set[int] = set()
        try:
            combat = bot.enemy_units.filter(
                lambda e: md.is_combat(e.type_id.name))
        except Exception:
            combat = enemy_units
        try:
            focus_acted = micro_primitives.focus_fire(
                bot, my_units, combat)
            acted |= focus_acted
        except Exception:
            pass
        for u in my_units:
            if u.tag in acted:
                continue
            try:
                u.attack(u.position)   # hold position, attack incoming
                acted.add(u.tag)
            except Exception:
                pass
        return acted

    def last_action(self) -> str:
        if self._cached_decision is None:
            return "?"
        return self._cached_decision.action
