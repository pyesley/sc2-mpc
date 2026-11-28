"""MicroDispatcher — orchestrates the M0/M1/M3 stack.

Each `step()` call:
  1. Gather visible enemy combat units near the target.
  2. Run M0 evaluator → ENGAGE_GOOD / MARGINAL / RETREAT.
  3. Pick a phase:
        APPROACH  — no enemy in vision yet, run formation toward target
        ENGAGED   — enemy in vision, run M3 primitives
        RETREAT   — evaluator says we lose, fall back home
  4. Issue commands for whichever phase. Return set of unit tags acted
     on so the caller's fallback attack-move loop can skip them.

Per the `don't-bundle-changes` lesson: the dispatcher is one switch
(`W_MICRO_DISABLE=1`) that disables EVERYTHING. Each primitive within
also has its own toggle. That makes A/B clean.
"""

from __future__ import annotations

import os
from typing import Optional, Set

from sc2.position import Point2

from . import micro_data as md
from . import micro_eval
from . import micro_formation
from . import micro_primitives
from . import smpc_micro


PHASE_APPROACH = "APPROACH"
PHASE_ENGAGED = "ENGAGED"
PHASE_RETREAT = "RETREAT"


class MicroDispatcher:
    """Stateful — keeps the previous engagement decision so we don't
    flap between phases inside a single fight."""

    def __init__(self):
        self._last_phase: str = PHASE_APPROACH
        self._last_eval_t: float = -1e9
        self._cached_eval: Optional[micro_eval.EvalResult] = None
        # Sticky: once we commit to ENGAGED, don't downgrade to APPROACH
        # until the engagement ends (army split or all enemies gone).
        self._sticky_engaged_until_t: float = -1.0
        # Game-time the current formation hold began (None = not holding).
        self._formation_start_t: Optional[float] = None
        # Per-step tag → primitive map of which unit was claimed by which
        # primitive. Reset at the start of each step(); read after the
        # call via last_acted_by_unit(). last_counts() is a derived view.
        self._last_acted_by_unit: dict = {}
        # Optional SMPC controller. Lazily constructed only when needed.
        self._smpc: Optional[smpc_micro.SMPCController] = None

    @staticmethod
    def disabled() -> bool:
        return os.environ.get("W_MICRO_DISABLE", "0") == "1"

    def step(self, bot, my_army, target: Point2,
              skip_tags: Optional[Set[int]] = None,
              enemy_units=None) -> Set[int]:
        """Drive micro for the current step. Returns set of unit tags
        the dispatcher took control of (caller skips these in its
        fallback attack-move loop)."""
        # Reset per-step counters
        self._last_acted_by_unit = {}
        if self.disabled():
            return set()
        if not my_army:
            return set()

        # ── Machine micro (on by default, W_MICRO_MACHINE=0 off): per-unit
        # control of the units that have an enemy within reach
        # (mining/micro_machine.py). Units it does not take are left to
        # the caller's attack-move.
        from . import micro_machine
        if micro_machine.enabled():
            if getattr(self, "_mm", None) is None:
                self._mm = micro_machine.MachineMicro()
            foes = enemy_units if enemy_units is not None else bot.enemy_units
            try:
                acted = self._mm.step(bot, my_army, foes, target,
                                      skip_tags=skip_tags)
            except Exception as e:
                print(f"[MACHINE] step raised {type(e).__name__}: {e}")
                return set()
            for tag in acted:
                self._last_acted_by_unit[tag] = "machine"
            self._last_phase = "MACHINE"
            return acted

        # ── SMPC route: hierarchical controller (W_USE_SMPC=1) ──
        # When enabled, bypass the phase machine entirely. SMPC
        # samples actions, rolls forward via Lanchester sim, picks the
        # lowest-cost action, and commands all units accordingly.
        if smpc_micro.SMPCController.enabled():
            if self._smpc is None:
                self._smpc = smpc_micro.SMPCController()
            # Finish-the-game fix: SMPC only has something to decide when
            # an enemy COMBAT unit is visible. With none in sight its
            # ATTACK action targets `home` (them_c is None) or the worker
            # centroid, so the army walked home / chased SCVs and never
            # razed a defenceless base (50-min ties counted as losses).
            # Claim nothing here so the caller's attack-move at the enemy
            # structure target takes over. W_SMPC_NO_ENEMY_PASSTHROUGH=0
            # restores the old behaviour.
            # `enemy_units` lets the caller restrict what SMPC reacts to
            # (home defence passes only enemies near our bases; otherwise
            # ATTACK aims at the centroid of everything visible anywhere,
            # which marched the whole army across the map).
            smpc_enemies = (enemy_units if enemy_units is not None
                            else bot.enemy_units)
            if os.environ.get("W_SMPC_NO_ENEMY_PASSTHROUGH", "1") == "1":
                if not any(md.is_combat(e.type_id.name)
                           for e in smpc_enemies):
                    self._last_phase = "SMPC_PASSTHROUGH"
                    return set()
            try:
                home = bot.start_location
                acted = self._smpc.step(bot, my_army, smpc_enemies,
                                          home_position=home)
                # Tag all SMPC-commanded units with the action name
                action = self._smpc.last_action()
                for tag in acted:
                    self._last_acted_by_unit[tag] = f"smpc_{action.lower()}"
                # Surface the SMPC action via last_phase() so observers
                # (battle_tracker, scenario_suite) report what's really
                # being done instead of a stale phase-machine label.
                self._last_phase = f"SMPC_{action}"
                return acted
            except Exception as e:
                print(f"[SMPC] step raised {e}")
                return set()

        # Filter out units already commanded by SMPC etc.
        skip_tags = skip_tags or set()
        units = [u for u in my_army if u.tag not in skip_tags]
        if not units:
            return set()

        # Find enemy combat units within sight of the army.
        # Use bot.enemy_units (visible only) restricted to combat types.
        enemy_combat = [
            e for e in bot.enemy_units
            if md.is_combat(e.type_id.name)
        ]
        # Also add visible structures in the army's vicinity (we'll
        # razed them if engaged).
        # For evaluator: only count combat units, not structures.

        # Re-run evaluator at most every 1.5 game-seconds.
        t = float(bot.time)
        eval_due = (t - self._last_eval_t) >= 1.5 or self._cached_eval is None
        if eval_due:
            self._cached_eval = micro_eval.evaluate_units(
                units, enemy_combat)
            self._last_eval_t = t

        ev = self._cached_eval

        # ── Phase selection ─────────────────────────
        # Scan ALL friendly units (not just the first 8 by tag): with
        # a 24-unit army the first 8 may all be in the rear and miss
        # an in-vision enemy that the front of the army is engaging.
        # That stalled the bot in the smoke run — APPROACH/formation
        # kept claiming all unit tags and canceling the attack-move
        # fallback while the front line was actually in a fight.
        any_enemy_close = False
        for e in enemy_combat:
            for u in units:
                if u.distance_to(e) < 12.0:
                    any_enemy_close = True
                    break
            if any_enemy_close:
                break

        if ev.verdict == micro_eval.VERDICT_RETREAT and any_enemy_close:
            phase = PHASE_RETREAT
        elif any_enemy_close:
            phase = PHASE_ENGAGED
            self._sticky_engaged_until_t = t + 4.0
        elif self._sticky_engaged_until_t > t:
            phase = PHASE_ENGAGED
        else:
            phase = PHASE_APPROACH

        self._last_phase = phase
        if phase != PHASE_APPROACH:
            self._formation_start_t = None   # re-arm the formation hold

        # ── Execute ────────────────────────────────
        acted: Set[int] = set()

        if phase == PHASE_RETREAT:
            # PHASE_RETREAT was a death trap: u.move() silences auto-attack,
            # so retreating units couldn't fire on pursuers and got shot in
            # the back (smoking-gun battle: 15 marines flee from 1 marine
            # for 18s, dealt 0 dmg, lost 590 hp). Disabled by default; the
            # macro-level regroup gate handles disengagement properly.
            # Set W_PHASE_RETREAT_ENABLE=1 to re-enable (uses attack-move).
            if os.environ.get("W_PHASE_RETREAT_ENABLE", "0") != "1":
                return set()
            home = bot.start_location
            for u in units:
                away = u.position.towards(home, 4.0)
                u.attack(Point2(away))   # attack-move, not move
                acted.add(u.tag)
                self._last_acted_by_unit[u.tag] = "phase_retreat"
            return acted

        if phase == PHASE_ENGAGED:
            # M3 primitives, in priority order. Each returns set of tags
            # it acted on; later primitives skip already-acted units.
            from sc2.units import Units
            unit_pool = list(units)
            unit_units = bot.units.tags_in([u.tag for u in unit_pool])
            enemy_units_obj = bot.enemy_units.filter(
                lambda e: md.is_combat(e.type_id.name))

            # 1. Stim trigger (just a buff toggle, doesn't claim tags)
            stim_acted = micro_primitives.stim_on_contact(
                bot, unit_units, enemy_units_obj)
            for tag in stim_acted:
                # Stim is supplementary — don't overwrite a real source
                self._last_acted_by_unit.setdefault(tag, "stim")

            # 2. Retreat injured (highest priority — peel before they die)
            r_acted = micro_primitives.retreat_injured(
                bot, unit_units, enemy_units_obj)
            acted |= r_acted
            for tag in r_acted:
                self._last_acted_by_unit[tag] = "retreat"
            # 3. Stutter-step on remaining ranged units
            remaining = bot.units.tags_in(
                [u.tag for u in unit_units if u.tag not in acted])
            s_acted = micro_primitives.stutter_step(
                bot, remaining, enemy_units_obj)
            acted |= s_acted
            for tag in s_acted:
                self._last_acted_by_unit[tag] = "stutter"
            # 4. Focus-fire whoever's still untouched
            remaining = bot.units.tags_in(
                [u.tag for u in unit_units if u.tag not in acted])
            f_acted = micro_primitives.focus_fire(
                bot, remaining, enemy_units_obj)
            acted |= f_acted
            for tag in f_acted:
                self._last_acted_by_unit[tag] = "focus"
            return acted

        # PHASE_APPROACH: run concave formation toward target
        if os.environ.get("W_MICRO_FORMATION_DISABLE", "0") == "1":
            return set()

        # If ANY combat enemy is visible at all, skip formation and let
        # the fallback attack-move take over. Formation locking the army
        # at engage_distance from a target while there are enemies in
        # the area cancels in-progress attack commands and stalls the
        # push (smoke-test bug: army parked outside enemy_main, only
        # killed scouts after t=557s).
        if enemy_combat:
            self._formation_start_t = None
            return set()

        # Don't form up if we're miles away — only when within
        # FORMATION_TRIGGER_DIST of target (or the army centroid is).
        trigger_dist = float(os.environ.get(
            "W_MICRO_FORMATION_TRIGGER_DIST", "20.0"))
        cent = micro_formation._centroid(units)
        if cent is None:
            return set()
        if cent.distance_to(target) > trigger_dist:
            self._formation_start_t = None
            return set()

        # Finish-the-game fix: the formation is a staging step, not a
        # destination. Slots sit ENGAGE_DISTANCE (9) from the target and
        # are reached with move(), so with no enemy army in sight the
        # units held there forever, out of weapon range of the buildings
        # they were sent to kill. After W_FORMATION_MAX_HOLD_S of forming
        # up, release to the caller's attack-move; the timer re-arms when
        # an enemy combat unit shows up or the army leaves the area.
        # W_FORMATION_MAX_HOLD_S=0 restores hold-forever.
        max_hold = float(os.environ.get("W_FORMATION_MAX_HOLD_S", "6.0"))
        if max_hold > 0:
            if self._formation_start_t is None:
                self._formation_start_t = t
            elif t - self._formation_start_t > max_hold:
                return set()

        # Issue formation moves. Only the units actually issued a move
        # are claimed — units already at their slot fall through to the
        # caller's attack-move loop so they don't sit idle.
        formation_acted = micro_formation.assign_formation(units, target)
        for tag in formation_acted:
            self._last_acted_by_unit[tag] = "formation"
        return formation_acted

    def last_eval(self) -> Optional[micro_eval.EvalResult]:
        return self._cached_eval

    def last_phase(self) -> str:
        return self._last_phase

    def last_acted_by_unit(self) -> dict:
        """Per-tag map: which primitive commanded each unit this step.
        Tags absent from the map were not claimed (caller's fallback
        attack-move handled them)."""
        return dict(self._last_acted_by_unit)

    def last_counts(self) -> dict:
        """Per-step primitive command counts (derived from last_acted_by_unit)."""
        from collections import Counter
        c = Counter(self._last_acted_by_unit.values())
        return {k: c.get(k, 0) for k in
                 ("stim", "retreat", "stutter", "focus",
                  "formation", "phase_retreat")}
