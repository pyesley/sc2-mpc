"""Mean-field combat simulator (Lanchester ODE).

Foundation for SMPC: given an army composition and an enemy composition
plus an action choice, fast-forward the engagement and predict who's
left.

This is NOT a full SC2 simulator. It captures the dominant dynamics:
  - Each side's Σ effective DPS attrits the other side's Σ HP
  - Action choice modulates effective DPS (kite reduces ours and theirs,
    hold-ground keeps both at full, attack increases ours via stim)
  - Distance changes based on action and speed differential
  - When distance > our_max_range, we deal 0 DPS (out of range)

It's deterministic — for SMPC we may add stochastic noise around weights
later, but the mean-field rollout is enough for picking among 5-10
candidate actions.

Time complexity: O(action_horizon / dt). For dt=0.5s, horizon=10s,
that's 20 steps per rollout. With 5 candidate actions, 100 rollouts/s
of decision-time is trivial.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from . import micro_data as md


# Action enum — what the army is doing for the next horizon
ACTION_ATTACK = "ATTACK"      # Push forward at full DPS, accept all incoming
ACTION_KITE = "KITE"          # Back-step while shooting; ranged DPS only
ACTION_HOLD = "HOLD"          # Stand in place; both sides at full DPS
ACTION_RETREAT = "RETREAT"    # Run home; no shooting, no incoming if out of range


# DPS multipliers per (action, side). E.g. when our action is ATTACK,
# we deal full stim DPS. When KITE, we deal ranged-only DPS at 0.6× (we
# spend half time moving) but enemy melee can't catch us so their DPS ×0.3.
# These coefficients are coarse but tunable.
ACTION_DPS_MULT_US: Dict[str, float] = {
    ACTION_ATTACK: 1.0,
    ACTION_KITE: 0.6,
    ACTION_HOLD: 1.0,
    ACTION_RETREAT: 0.0,
}
# Multiplier applied to ENEMY incoming DPS depending on OUR action.
ACTION_DPS_MULT_INCOMING: Dict[str, float] = {
    ACTION_ATTACK: 1.0,
    ACTION_KITE: 0.4,         # melee can't catch ranged kite (mostly)
    ACTION_HOLD: 1.0,
    ACTION_RETREAT: 0.5,      # we get shot in the back but out-of-range eventually
}


@dataclass
class ArmyState:
    """Compact army state used by the simulator. Tracks composition
    (count by type) and total HP. Position only matters as distance
    between centroids."""
    comp: Dict[str, int] = field(default_factory=dict)
    total_hp: float = 0.0
    # Cached — recomputed on init / after attrition
    _hp_per_unit_avg: float = 0.0

    @classmethod
    def from_comp(cls, comp: Dict[str, int]) -> "ArmyState":
        total_hp = 0.0
        for name, n in comp.items():
            total_hp += n * md.hp_of(name)
        s = cls(comp=dict(comp), total_hp=total_hp)
        s._recompute_avg()
        return s

    def _recompute_avg(self) -> None:
        n = sum(self.comp.values())
        self._hp_per_unit_avg = self.total_hp / n if n > 0 else 0.0

    def total_units(self) -> int:
        return sum(self.comp.values())

    def total_value(self) -> float:
        """Mineral+vespene cost approximation. Used for cost function."""
        return md.role_of  # placeholder, replaced below

    def is_dead(self) -> bool:
        return self.total_hp <= 0.0 or self.total_units() == 0


def _supply_cost(comp: Dict[str, int]) -> float:
    """Coarse mineral+vespene value of a composition. Sum per-unit
    rough cost (Marine ~50, Marauder ~125, Stalker ~175, etc.)."""
    rough_cost = {
        "MARINE": 50, "MARAUDER": 125, "REAPER": 75, "GHOST": 200,
        "HELLION": 100, "HELLIONTANK": 100, "SIEGETANK": 275,
        "SIEGETANKSIEGED": 275, "THOR": 500, "MEDIVAC": 100,
        "VIKINGFIGHTER": 225, "VIKINGASSAULT": 225, "BANSHEE": 250,
        "RAVEN": 150, "BATTLECRUISER": 700, "LIBERATOR": 225,
        "LIBERATORAG": 225,
        "ZERGLING": 25, "BANELING": 50, "ROACH": 100, "RAVAGER": 150,
        "HYDRALISK": 150, "LURKER": 200, "ULTRALISK": 575,
        "MUTALISK": 200, "CORRUPTOR": 250, "BROODLORD": 575,
        "QUEEN": 150, "INFESTOR": 250, "VIPER": 250,
        "ZEALOT": 100, "STALKER": 175, "ADEPT": 150, "SENTRY": 150,
        "HIGHTEMPLAR": 200, "DARKTEMPLAR": 200, "ARCHON": 400,
        "IMMORTAL": 275, "COLOSSUS": 500, "DISRUPTOR": 250,
        "PHOENIX": 250, "VOIDRAY": 400, "ORACLE": 300,
        "TEMPEST": 600, "CARRIER": 600,
    }
    total = 0.0
    for name, n in comp.items():
        total += n * rough_cost.get(md._norm(name), 50)
    return total


@dataclass
class RolloutResult:
    """Output of a single rollout."""
    action: str
    us_value_lost: float
    them_value_killed: float
    us_hp_remaining: float
    them_hp_remaining: float
    us_alive_count: int
    them_alive_count: int
    duration_s: float
    distance_final: float
    we_won: bool
    # Per-step trace, for debugging
    trace: List[Tuple[float, float, float]] = field(default_factory=list)
    # (t, us_hp, them_hp)


def _effective_dps(comp_attacker: Dict[str, int],
                    comp_target: Dict[str, int]) -> float:
    """Σ HP·DPS analog used by micro_eval. Returns total DPS attacker
    deals into target's dominant armor class, modulated by splash
    multipliers when the target army is large+clumped.

    The splash multiplier model: AOE units (Colossus, Baneling, Hellbat)
    hit multiple targets per attack when targets are dense. We treat
    the target as a "fluid" of light/armored units; AOE attackers get
    a multiplier that grows with target count up to a per-unit cap.
    """
    target_armor = md.dominant_armor_class(list(comp_target.keys()))
    target_n = sum(comp_target.values())
    total = 0.0
    for name, n in comp_attacker.items():
        table = md.DPS.get(md._norm(name))
        if not table:
            continue
        dps = table.get(target_armor, table.get("default", 0))
        splash = _splash_multiplier(name, target_n, target_armor)
        total += n * dps * splash
    return total


def _splash_multiplier(attacker_name: str, target_n: int,
                         target_armor: str) -> float:
    """Splash damage multiplier based on attacker type + target density.

    Colossus: line beam splashes ~4 targets when target_n >= 12, scaling.
    Baneling: AOE radius hits ~5 targets when zerglings vs clumped army.
    Hellbat: cone splash, ~3 targets vs light.
    """
    n = md._norm(attacker_name)
    # Colossus: thermal lances hit a line ~3u long. Vs clumped light,
    # average ~min(4, target_n/3) units per beam.
    if n in ("COLOSSUS",):
        if target_armor in ("light", "biological"):
            return min(4.0, max(1.0, target_n / 3.0))
        return min(2.0, max(1.0, target_n / 6.0))
    # Baneling: 2.2 radius, kills self per hit. ~5 targets in a clumped
    # marine ball. Treat as DPS multiplier (1 baneling per 0.4s in big
    # fight is plausible).
    if n in ("BANELING",):
        return min(5.0, max(1.0, target_n / 2.5))
    # Hellbat: cone splash vs light.
    if n in ("HELLIONTANK",):
        if target_armor == "light":
            return min(3.0, max(1.0, target_n / 4.0))
    # Liberator AG, Tank: also splash but less dramatic.
    if n in ("LIBERATORAG", "SIEGETANKSIEGED"):
        return min(2.5, max(1.0, target_n / 6.0))
    # Splash from explosions (BC yamato, archon, etc.) — small effect
    if n in ("ARCHON",):
        return min(2.0, max(1.0, target_n / 8.0))
    return 1.0


def _alpha_strikes(comp_attacker: Dict[str, int],
                    comp_target: Dict[str, int],
                    *, ghost_emp_counter: int = 0) -> float:
    """One-shot area-effect damage applied at t=0 of an engagement.
    Returns total HP damage delivered to target.

    HT psi-storm: 80 dmg over 2.85s in a 1.5 radius. Treat as 80 ×
        min(target_n, 8) per HT, capped at 8 targets per storm.
    Disruptor nova: 145 dmg in 1.5 radius. ~5 targets clumped.
    Ghost EMP counter: each Ghost cancels 1 HT's storm (drains energy).

    Storms are limited by HT energy (HT starts at 50, regens; effectively
    1-2 storms per HT in a typical fight). We treat each HT as casting
    1 storm in this engagement, minus EMP cancellations.
    """
    target_n = sum(comp_target.values())
    target_armor = md.dominant_armor_class(list(comp_target.keys()))
    # Bio (light + biological) gets the worst of storm splash
    storm_target_count = min(8, max(1, target_n // 2)) if target_armor in (
        "light", "biological") else min(4, max(1, target_n // 4))

    # Comp dicts may be keyed in PascalCase (from observation_log, e.g.
    # "HighTemplar") OR ALL-CAPS (from u.type_id.name, e.g.
    # "HIGHTEMPLAR"). Normalize via md._norm so we catch both.
    norm_attacker = {md._norm(k): v for k, v in comp_attacker.items()}
    total = 0.0
    n_ht = norm_attacker.get("HIGHTEMPLAR", 0)
    n_active_ht = max(0, n_ht - ghost_emp_counter)
    total += n_active_ht * 80.0 * storm_target_count

    # Disruptors
    n_dis = norm_attacker.get("DISRUPTOR", 0)
    nova_target_count = min(6, max(1, target_n // 3))
    total += n_dis * 145.0 * nova_target_count

    return total


def _avg_speed(comp: Dict[str, int]) -> float:
    """Composition-weighted average speed (game units / sec)."""
    if not comp:
        return 0.0
    total_n = sum(comp.values())
    if total_n == 0:
        return 0.0
    s = 0.0
    for name, n in comp.items():
        s += n * md.speed_of(name)
    return s / total_n


def _max_range(comp: Dict[str, int]) -> float:
    if not comp:
        return 0.0
    return max((md.range_of(name) for name in comp.keys()), default=0.0)


def _attrit_continuous(comp: Dict[str, int], total_hp: float,
                         damage_taken: float) -> Tuple[Dict[str, int], float]:
    """Continuous-HP attrition: subtract damage from a continuous total
    HP pool, then derive how many units died based on HP per unit.

    A side dies in HP order — weakest unit type first. If the side has
    mixed comp (e.g. 12 Marines + 4 Marauders), Marines (45 HP each)
    take damage first; once Marines are gone, Marauders (125 HP) take
    the rest.

    Returns (new_comp, new_total_hp).
    """
    if damage_taken <= 0 or not comp:
        return dict(comp), total_hp
    new_total = max(0.0, total_hp - damage_taken)

    # Recompose units from new_total. Iterate weakest-HP type first.
    new_comp: Dict[str, int] = {}
    types_sorted = sorted(comp.keys(), key=lambda n: md.hp_of(n))
    hp_left = new_total
    for name in types_sorted:
        unit_hp = md.hp_of(name)
        max_n = comp[name]
        if hp_left <= 0:
            break
        # How many full units of this type can we keep?
        # Take min of starting count and floor(hp_left / unit_hp).
        # The "partial" remainder of HP carries to the next type.
        n_full = min(max_n, int(hp_left // unit_hp))
        # Account for partial HP unit (still alive but below full HP).
        # We treat "any HP > 0" as a live unit for count purposes.
        partial = (hp_left - n_full * unit_hp)
        keep = n_full + (1 if (partial > 0 and n_full < max_n) else 0)
        if keep > 0:
            new_comp[name] = keep
        hp_left -= keep * unit_hp   # may go slightly negative due to partial
        if hp_left <= 0:
            break
    return new_comp, new_total


def rollout(us_comp: Dict[str, int],
            them_comp: Dict[str, int],
            *,
            action: str = ACTION_ATTACK,
            distance: float = 8.0,
            horizon_s: float = 10.0,
            dt: float = 0.5) -> RolloutResult:
    """Forward-rollout a mean-field combat for `horizon_s` seconds.

    `distance` is the initial distance between army centroids.
    `action` modulates effective DPS via ACTION_DPS_MULT_*.

    Returns a RolloutResult with predicted survivors + value lost/killed.
    """
    us_state = ArmyState.from_comp(us_comp)
    them_state = ArmyState.from_comp(them_comp)
    us_value_init = _supply_cost(us_comp)
    them_value_init = _supply_cost(them_comp)
    trace: List[Tuple[float, float, float]] = []

    # Alpha-strike pass: HT psi-storm, Disruptor nova fire at engagement
    # start, before normal DPS attrition. Ghost EMPs nullify N HTs.
    # ATTACK / HOLD trigger immediate alpha strikes; KITE / RETREAT
    # delay engagement so storms don't necessarily land.
    if action in (ACTION_ATTACK, ACTION_HOLD):
        # Same case-normalization issue: comp may have "GHOST" or "Ghost"
        n_ghost = sum(v for k, v in us_state.comp.items()
                       if md._norm(k) == "GHOST")
        them_alpha = _alpha_strikes(them_state.comp, us_state.comp,
                                      ghost_emp_counter=n_ghost)
        us_state.comp, us_state.total_hp = _attrit_continuous(
            us_state.comp, us_state.total_hp, them_alpha)
        # Our side's alpha (Disruptor only — we're terran here typically)
        us_alpha = _alpha_strikes(us_state.comp, them_state.comp,
                                    ghost_emp_counter=0)
        them_state.comp, them_state.total_hp = _attrit_continuous(
            them_state.comp, them_state.total_hp, us_alpha)

    # Approach speed: difference between sides. ATTACK → close in fast,
    # KITE → maintain or widen distance, HOLD → 0, RETREAT → run away.
    us_speed = _avg_speed(us_state.comp)
    them_speed = _avg_speed(them_state.comp)

    # Net closing rate (positive = closing). Assume the enemy is also
    # trying to close (canonical SC2 AI behavior).
    if action == ACTION_ATTACK:
        # Both sides advance — close at sum of speeds
        closing = us_speed + them_speed
    elif action == ACTION_KITE:
        # We back off at our speed; enemy chases at theirs.
        # Net closing = them_speed - us_speed (positive if they're faster)
        closing = max(them_speed - us_speed, 0.0)
    elif action == ACTION_HOLD:
        # We don't move; enemy advances toward us
        closing = them_speed
    elif action == ACTION_RETREAT:
        # We sprint away at full speed; enemy chases
        closing = max(them_speed - us_speed, 0.0) - us_speed * 0.5
    else:
        closing = 0.0

    # Slowdowns: us moving a chunk toward enemy means closer
    # (positive closing). For KITE, distance grows.
    cur_dist = distance
    elapsed = 0.0
    while elapsed < horizon_s:
        # In-range? Use the side with the larger max range to gate
        # (whoever's longer-ranged starts shooting first).
        us_max_r = _max_range(us_state.comp)
        them_max_r = _max_range(them_state.comp)
        # Effective DPS this tick
        us_dps_full = _effective_dps(us_state.comp, them_state.comp)
        them_dps_full = _effective_dps(them_state.comp, us_state.comp)
        us_dps_eff = us_dps_full * ACTION_DPS_MULT_US.get(action, 1.0)
        them_dps_eff = them_dps_full * ACTION_DPS_MULT_INCOMING.get(action, 1.0)
        # In-range gating
        if cur_dist > us_max_r + 0.5:
            us_dps_eff = 0.0
        if cur_dist > them_max_r + 0.5:
            them_dps_eff = 0.0

        # Apply continuous attrition over dt — the comp is recomputed
        # to count any unit with hp > 0 as alive.
        us_dmg_taken = them_dps_eff * dt
        them_dmg_taken = us_dps_eff * dt
        us_state.comp, us_state.total_hp = _attrit_continuous(
            us_state.comp, us_state.total_hp, us_dmg_taken)
        them_state.comp, them_state.total_hp = _attrit_continuous(
            them_state.comp, them_state.total_hp, them_dmg_taken)

        # Update distance
        cur_dist = max(0.5, cur_dist - closing * dt)

        elapsed += dt
        trace.append((elapsed, us_state.total_hp, them_state.total_hp))

        # Termination
        if us_state.total_hp <= 0 or them_state.total_hp <= 0:
            break

    us_value_remaining = _supply_cost(us_state.comp)
    them_value_remaining = _supply_cost(them_state.comp)
    return RolloutResult(
        action=action,
        us_value_lost=us_value_init - us_value_remaining,
        them_value_killed=them_value_init - them_value_remaining,
        us_hp_remaining=us_state.total_hp,
        them_hp_remaining=them_state.total_hp,
        us_alive_count=us_state.total_units(),
        them_alive_count=them_state.total_units(),
        duration_s=elapsed,
        distance_final=cur_dist,
        we_won=(them_state.total_hp <= 0 and us_state.total_hp > 0),
        trace=trace,
    )


def supply_cost(comp: Dict[str, int]) -> float:
    """Public alias of the internal helper — used by smpc_cost."""
    return _supply_cost(comp)
