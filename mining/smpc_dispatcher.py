"""
SMPCDispatcher — runtime bridge from a detected engagement to a tuned
SMPC cost variant.

Each step the MacroBot has at most one active engagement (logger's
_active). We:
  1. Read its start_my_tags / start_enemy_tags.
  2. Compute a composition signature ("MARAUDER×1,MARINE×1 vs ...")
     and look up the variant in mining/SMPC_REGISTRY.
  3. If a variant is registered, build its variant-specific State
     dataclass from current unit positions + HPs, call its
     `mpc_select_action`, and issue per-unit move/attack commands.
  4. Return the set of unit tags we acted on, so MacroBot's a-move
     loop can skip them.

If no variant matches, return empty — MacroBot's normal a-move runs.

Adding a new variant: implement `_build_X_state()` and add an entry
to `_DISPATCHERS`.
"""

from __future__ import annotations

import importlib
from collections import Counter
from typing import Callable, Dict, List, Optional, Set, Tuple

import numpy as np

from sc2.bot_ai import BotAI
from sc2.ids.unit_typeid import UnitTypeId
from sc2.position import Point2
from sc2.unit import Unit

from .engagement_logger import _Active
from .obs_vision import build_vision_ctx
from .SMPC_REGISTRY import BATTLE_TO_VARIANT


# ─── Composition key ──────────────────────────────────────────

def _comp_key(units: List[Unit]) -> str:
    """Same shape as BATTLE_LIBRARY entries: 'MARAUDER×1,MARINE×1'."""
    counts = Counter(u.type_id.name for u in units)
    return ",".join(f"{n}×{c}" for n, c in sorted(counts.items()))


# ─── State builders, one per variant ──────────────────────────

def _np_pos(u: Unit) -> np.ndarray:
    return np.array([float(u.position.x), float(u.position.y)])


def _build_bio_v_marauder_state(my_units: List[Unit],
                                 enemy_units: List[Unit],
                                 step: int, time: float,
                                 vision_ctx: Optional[dict] = None):
    """Build StateBVM for cost_bio_v_marauder. Expects 1M + 1MM vs 1MM
    but accepts close matches (more bio is fine; we just take the
    first slot of each)."""
    marines = [u for u in my_units if u.type_id == UnitTypeId.MARINE][:1]
    marauders = [u for u in my_units if u.type_id == UnitTypeId.MARAUDER][:1]
    enemies = [u for u in enemy_units if u.type_id == UnitTypeId.MARAUDER][:1]
    if not marines or not marauders or not enemies:
        return None

    StateBVM = importlib.import_module("scenario_bio_v_marauder").StateBVM
    kwargs = dict(
        marine_positions=[_np_pos(u) for u in marines],
        marine_hps=[float(u.health) for u in marines],
        marine_weapon_ready=[u.weapon_cooldown == 0 for u in marines],
        marauder_positions=[_np_pos(u) for u in marauders],
        marauder_hps=[float(u.health) for u in marauders],
        marauder_weapon_ready=[u.weapon_cooldown == 0 for u in marauders],
        enemy_positions=[_np_pos(u) for u in enemies],
        enemy_hps=[float(u.health) for u in enemies],
        enemy_alive=[True] * len(enemies),
        n_marines=1, n_marauders=1, n_enemy=1,
        step=step, time=time,
    )
    _attach_vision(kwargs, StateBVM, vision_ctx)
    state = StateBVM(**kwargs)
    return state, marines + marauders, enemies


def _build_bio_v_stalker_state(my_units: List[Unit],
                                enemy_units: List[Unit],
                                step: int, time: float,
                                vision_ctx: Optional[dict] = None):
    """Build StateBVS for cost_bio_v_stalker. Expects N_MARINES + N_MARAUDERS
    bio vs N_STALKERS stalkers, with some N matching what's registered.
    Reads current numbers from the inputs."""
    marines = [u for u in my_units if u.type_id == UnitTypeId.MARINE]
    marauders = [u for u in my_units if u.type_id == UnitTypeId.MARAUDER]
    stalkers = [u for u in enemy_units if u.type_id == UnitTypeId.STALKER]
    if not (marines or marauders) or not stalkers:
        return None

    sbvs_mod = importlib.import_module("scenario_bio_v_stalker")
    StateBVS = sbvs_mod.StateBVS
    n_m = len(marines)
    n_mm = len(marauders)
    n_s = len(stalkers)

    kwargs = dict(
        marine_positions=[_np_pos(u) for u in marines],
        marine_hps=[float(u.health) for u in marines],
        marine_weapon_ready=[u.weapon_cooldown == 0 for u in marines],
        marauder_positions=[_np_pos(u) for u in marauders],
        marauder_hps=[float(u.health) for u in marauders],
        marauder_weapon_ready=[u.weapon_cooldown == 0 for u in marauders],
        stalker_positions=[_np_pos(u) for u in stalkers],
        stalker_hps=[float(u.health + u.shield) for u in stalkers],
        stalker_alive=[True] * n_s,
        n_marines=n_m, n_marauders=n_mm, n_stalkers=n_s,
        step=step, time=time,
    )
    _attach_vision(kwargs, StateBVS, vision_ctx)
    state = StateBVS(**kwargs)
    return state, marines + marauders, stalkers


def _attach_vision(kwargs: dict, state_cls, vision_ctx: Optional[dict]) -> None:
    """If the state class declares vision_bad / vision_origin /
    vision_cell_size fields and we have a non-None ctx, populate them.
    Silent no-op for state classes that haven't opted in (forward-compat
    with StateBVM / older states that don't yet declare these fields)."""
    if vision_ctx is None:
        return
    field_names = set(getattr(state_cls, "__dataclass_fields__", {}).keys())
    if "vision_bad" in field_names:
        kwargs["vision_bad"] = vision_ctx.get("bad")
    if "vision_origin" in field_names:
        kwargs["vision_origin"] = vision_ctx.get("origin")
    if "vision_cell_size" in field_names:
        kwargs["vision_cell_size"] = vision_ctx.get("cell_size", 1.0)


_DISPATCHERS = {
    "cost_bio_v_marauder": (_build_bio_v_marauder_state,
                             "mpc_bio_v_marauder",
                             "mpc_select_action"),
    "cost_bio_v_stalker":  (_build_bio_v_stalker_state,
                             "mpc_bio_v_stalker",
                             "mpc_select_action"),
}


class SMPCDispatcher:
    """Drop-in component the MacroBot calls each step."""

    def __init__(self):
        self._mpc_cache: Dict[str, Callable] = {}
        self.last_variant_used: Optional[str] = None

    def _get_mpc(self, variant: str) -> Optional[Callable]:
        if variant in self._mpc_cache:
            return self._mpc_cache[variant]
        if variant not in _DISPATCHERS:
            return None
        _, mpc_mod_name, mpc_fn_name = _DISPATCHERS[variant]
        try:
            mod = importlib.import_module(mpc_mod_name)
            fn = getattr(mod, mpc_fn_name)
            self._mpc_cache[variant] = fn
            return fn
        except Exception as e:
            print(f"[SMPC] failed to load {variant}: {e}")
            return None

    def maybe_dispatch(self, bot: BotAI,
                        active: _Active) -> Set[int]:
        """If an SMPC variant matches the active engagement, run it and
        issue commands. Returns the set of unit tags we issued commands
        to (caller's a-move loop should skip them)."""
        my_units = [u for u in bot.units if u.tag in active.start_my_tags]
        enemy_units = [u for u in bot.enemy_units
                       if u.tag in active.start_enemy_tags]
        if not my_units or not enemy_units:
            return set()

        my_comp = _comp_key(my_units)
        en_comp = _comp_key(enemy_units)
        key = f"{my_comp} vs {en_comp}"
        variant = BATTLE_TO_VARIANT.get(key)

        if variant is None:
            # Fuzzy match — only for SIZE-SIMILAR compositions to a
            # tuned variant. Dispatching on a 14M vs 1S engagement uses
            # a 5M+1MM vs 2S cost function in a regime it wasn't tuned
            # for AND ignores the reinforcements arriving from the
            # rest of the enemy army. Size-cap keeps SMPC active only
            # when the engagement actually matches a registered shape.
            n_my = len(my_units)
            n_en = len(enemy_units)
            all_bio = all(u.type_id in (UnitTypeId.MARINE, UnitTypeId.MARAUDER)
                          for u in my_units)
            if (all_bio and n_my <= 8 and n_en <= 3
                    and all(u.type_id == UnitTypeId.STALKER
                            for u in enemy_units)):
                variant = "cost_bio_v_stalker"
            elif (all_bio and n_my <= 3 and n_en == 1
                  and all(u.type_id == UnitTypeId.MARAUDER
                          for u in enemy_units)):
                variant = "cost_bio_v_marauder"

        if variant is None or variant not in _DISPATCHERS:
            return set()

        builder, _, _ = _DISPATCHERS[variant]
        # Build vision context once per dispatch. State classes that
        # declare vision fields will have them populated; others ignore
        # silently (see _attach_vision).
        try:
            vision_ctx = build_vision_ctx(bot)
        except Exception as e:
            print(f"[SMPC] vision_ctx build failed: {e}")
            vision_ctx = None
        result = builder(my_units, enemy_units,
                          step=int(bot.time * 22.4),  # game step ~22.4 fps
                          time=float(bot.time),
                          vision_ctx=vision_ctx)
        if result is None:
            return set()
        state, ordered_my, ordered_enemy = result

        mpc_fn = self._get_mpc(variant)
        if mpc_fn is None:
            return set()

        try:
            actions, _components = mpc_fn(state)
        except Exception as e:
            print(f"[SMPC] {variant} mpc raised {e}")
            return set()

        # Execute per-unit
        live_enemies = [u for u in ordered_enemy if u is not None]
        priority = (min(live_enemies, key=lambda u: u.health + u.shield)
                    if live_enemies else None)

        acted_tags: Set[int] = set()
        for i, u in enumerate(ordered_my):
            if u is None or i >= len(actions):
                continue
            a = actions[i]
            n = float(np.linalg.norm(a))
            if n > 0.1:
                tgt = Point2((u.position.x + a[0] * 3,
                              u.position.y + a[1] * 3))
                u.move(tgt)
            elif priority is not None:
                u.attack(priority)
            acted_tags.add(int(u.tag))

        if variant != self.last_variant_used:
            print(f"[SMPC] dispatch → {variant} for {key}")
            self.last_variant_used = variant
        return acted_tags
