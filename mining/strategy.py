"""Strategy — the record, the transition graph, and the bridge to action.

A strategy here is not a label. It is a typed record of goals

    Economy   when to take bases, how much production per base
    Posture   defend / pressure / contain / all_in, the army size and
              strength ratio needed to move, what to hit first, how to
              approach, when to give up
    Intel     which reconnaissance it pays for
    Opening   scripted first minutes (standard, proxy)
    Defense   how the opening is defended: main-ramp wall, natural
              bunker, and what an expected rush changes

plus Transitions: (condition on the World) -> next strategy.

Three steps every second of game time:

  1. classify   World.observe(bot) condenses our state and what we know
                of the enemy into one record (a belief, under fog).
  2. pick       StrategyGraph checks the active strategy's transitions
                in order; the first whose condition holds (and whose
                minimum hold time has passed) fires. The starting
                strategy comes from W_STRATEGY, or from a Thompson-
                sampling bandit over our own results (W_STRATEGY=auto).
  3. execute    Strategy.knobs() translates the record into the switches
                the executors already read (LP planner, expansion,
                attack gate, approach state machine, intel). The
                executors do not know which strategy is active.

Step 3 is an adapter, not a rewrite: the bot grew ~60 W_* switches and
every executor reads them at call time, so a strategy is applied by
setting the switches it owns and clearing the ones the previous
strategy set. A switch given on the launch command line always wins,
which keeps one-change-per-batch experiments possible.

Army composition is part of the record too (Composition): the matchup
plan decides the mix and Vikings are fitted to the enemy's air. The
phase policy (macro_policy) still paces the opening and the attack
size, but its anti_air phase no longer replaces the plan.

    W_STRATEGY=<name>|auto     default: macro_pressure (the old bot)
    python -m mining.strategy list
    python -m mining.strategy stats RUN [RUN ...]   # per-strategy results,
                                                     # writes the bandit file
    python -m mining.strategy choices RUN [RUN ...] # the recorded choices:
                                                     # paths, time in each
                                                     # strategy, switches by
                                                     # world state

Game-log rows written: `strategy` at every switch (from, to, why, the
World at that moment, every transition's condition, switches applied)
and `strategy_state` every 30 s (active strategy, World, conditions).
"""

from __future__ import annotations

import json
import os
import random
import sys
from dataclasses import asdict, dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

_LAUNCH_ENV = dict(os.environ)     # explicit launch switches win
STATS_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                          "strategy_stats.json")


# ── 1. the world ──────────────────────────────────────────────────────

@dataclass
class World:
    t: float = 0.0
    enemy_race: Optional[str] = None      # "T" / "P" / "Z" / None
    bases: int = 1
    workers: int = 12
    army: int = 0
    supply: int = 12
    bank: float = 0.0
    army_ratio: Optional[float] = None    # ours / enemy's known; None = unknown
    enemy_army_seen: int = 0              # combat units ever seen (max counts)
    enemy_bases: int = 1
    home_threat: bool = False             # enemy combat near our bases now
    attacking: bool = False
    failed_attacks: int = 0               # launches that were called off
    t_in_strategy: float = 0.0
    t_since_threat: float = 1e9
    raiding: bool = False                 # a raid party is out
    responses: str = ""                   # active responses to enemy units
    threat: int = 0                       # defense.py: 0 quiet, 1 one-base
                                          # enemy, 2 rush expected
    rush_dist: float = 0.0                # straight line between the mains
    long_map: bool = False                # rush_dist >= W_LONG_MAP_DIST (90)

    def record(self) -> dict:
        """Compact form for the game log."""
        d = asdict(self)
        for k, v in d.items():
            if isinstance(v, float):
                d[k] = None if v >= 1e8 else round(v, 2)
        return d

    @classmethod
    def observe(cls, bot, graph: "StrategyGraph") -> "World":
        from . import intel
        from . import micro_data as md
        w = cls(t=float(bot.time))
        try:
            w.enemy_race = bot.observation_log.enemy_race_inferred()
        except Exception:
            pass
        w.bases = int(bot.townhalls.amount)
        w.workers = int(bot.workers.amount)
        w.supply = int(bot.supply_used)
        w.bank = float(bot.minerals)
        army = getattr(bot, "_last_my_army", None)
        if army is not None:
            w.army = int(army.amount)
            w.army_ratio = intel.army_ratio(bot, army)
        try:
            obs = bot.observation_log
            w.enemy_army_seen = sum(
                o.max_count_seen for n, o in obs.units.items()
                if md.is_combat(n.upper()))
            w.enemy_bases = 1 + (obs.natural_taken_time is not None) + (
                obs.third_taken_time is not None)
        except Exception:
            pass
        try:
            anchors = [th.position for th in bot.townhalls] or [
                bot.start_location]
            w.home_threat = sum(
                1 for e in bot.enemy_units
                if md.is_combat(e.type_id.name)
                and min(e.distance_to(a) for a in anchors) < 24) >= 3
        except Exception:
            pass
        w.attacking = bool(getattr(bot, "attack_launched", False))
        w.threat = int(getattr(getattr(bot, "defense", None), "level", 0))
        w.raiding = bool(getattr(getattr(bot, "raid", None), "active", False))
        try:
            w.responses = ",".join(bot.responses.names())
        except Exception:
            pass
        w.rush_dist, w.long_map = map_features(bot)
        w.failed_attacks = graph.failed_attacks
        w.t_in_strategy = w.t - graph.since
        if w.home_threat:
            graph.last_threat_t = w.t
        w.t_since_threat = w.t - graph.last_threat_t
        return w


def map_features(bot) -> Tuple[float, bool]:
    """(distance between the mains, is this a long map?). Simple64 is
    45; ladder maps are ~130-150. Timings learned on one do not carry
    to the other: the Protoss late-expansion rule from Simple64 went
    0 for 7 on Catalyst."""
    try:
        d = float(bot.start_location.distance_to(
            bot.enemy_start_locations[0]))
    except Exception:
        return 0.0, False
    return d, d >= float(os.environ.get("W_LONG_MAP_DIST", "90"))


# ── the record ────────────────────────────────────────────────────────

@dataclass(frozen=True)
class Economy:
    # seconds before which no second base is started, per enemy race;
    # None = the bot's measured default (P 345, T/Z 200)
    expand_t: Optional[Dict[str, float]] = None
    expand_by_intel: bool = False     # expand when army ratio allows
    # On a long map: game times for the 2nd, 3rd, 4th base, with
    # minerals held back for each. Experts take the second at a median
    # 1:44 and the third at 4:58; a third at 5:00 left our army at ~8
    # units for the built-in AI's 6:40 wave, so ours waits until after
    # it. Empty tuple = keep the race-timed second base on long maps.
    schedule_long: Tuple[float, ...] = (100.0, 450.0, 630.0)
    gas_throttle_long: bool = True    # close refineries while gas piles up
    prod_first_base: Optional[int] = None
    prod_per_base: Optional[int] = None
    # Enemy races against which production follows the expert pattern
    # (W_PROD_EXPERT: Reactors on the Barracks, tanks before Marines at
    # the Factory, 3 production buildings on one base + 2 per further
    # base). Also used until the race is known (about 0:45).
    # 880 games vs Harder, Nov 28 2026 (5 rounds x 8 arms, others
    # pooled): vs Terran 90/162 with, 60/156 without (+17 points,
    # p = 0.002); vs Protoss 85/130 against 79/145 (+11, p = 0.07);
    # vs Zerg 78/148 against 89/139 (-11, p = 0.05). Hence not vs Zerg.
    expert_production: str = "TP"


@dataclass(frozen=True)
class Posture:
    mode: str = "pressure"            # defend | pressure | contain | all_in
    attack_count: Optional[int] = None    # None = phase policy's count
    attack_ratio: Optional[float] = None  # strength ratio to launch (2.0)
    assault_ratio: Optional[float] = None     # contain: ratio to climb
    assault_supply: Optional[float] = None    # contain: or this supply
    target_first: str = "buildings"   # buildings | workers
    cliff_path: bool = True
    hold_ramp: bool = False           # wait at the top of our own ramp
    no_bio_into_tanks: bool = False   # infantry does not walk into
                                      # Siege Tanks it cannot answer
    # mining/raid.py: hit the enemy's worst-guarded mineral line, leave
    # when their army comes. Same 880 games: vs Zerg 96/147 with,
    # 71/140 without (+15 points, p = 0.012); vs Terran +2, vs Protoss
    # +3 (no difference shown). On for every race.
    raid: bool = True
    # mining/responses.py: answers to enemy units seen, beside the
    # strategy. Only the responses marked proven there run by default
    # (W_RESP_ENABLE=all for every one in the table).
    responses: bool = True
    recall_fraction: Optional[float] = None


@dataclass(frozen=True)
class Intel:
    scans: bool = True
    reaper: bool = False
    scv_restraint: bool = False
    wave_warning: bool = False


@dataclass(frozen=True)
class Composition:
    """What army to build.

    matchup_races: enemy races for which the matchup plan
        (mining/race_build_plans.py: standard, anti-mech, anti-muta,
        anti-skytoss ...) always decides the mix. For a race not listed
        the old rule applies: the phase policy's anti_air phase replaces
        the plan once any air tech is seen, which in practice was every
        game from 8-10 minutes on.
    vikings: "scaled" fits the Viking count to the enemy's air units;
        "plan" keeps the plan's fixed count.
    tank_siege: Siege Tanks use siege mode.

    Nov 2026, 44 games each on Acid Plant + Catalyst vs Hard: the old
    rule 97/132 (73%, Terran 26W/19L); matchup plans 35/44 (Terran
    10W/3L); matchup plans + siege 40/44 (91%, Terran 11W/3L).
    """
    matchup_races: str = "PTZ"
    vikings: str = "scaled"
    viking_per_air: float = 1.0
    viking_max: int = 12
    tank_siege: bool = True
    medivac_per_bio: float = 0.0      # 0 = the plan's fixed count


@dataclass(frozen=True)
class Opening:
    kind: str = "standard"            # standard | proxy
    proxy_rax: int = 2


@dataclass(frozen=True)
class Defense:
    """How the first minutes are defended (mining/defense.py).

    ramp_wall: first two depots and the first Barracks on the exact
        main-ramp slots; depots are a door, raised while enemy ground
        units are at the ramp and the army is holding. Expert Terrans
        have the full wall by 4:00 in 82% of games.
    rax_first: nothing but SCVs is bought between the first depot and
        the first Barracks (it was 18 s late in half the games).
    hold_behind_wall: an army that is not strong enough waits inside
        the wall instead of walking out to meet the attack.
    bunker: "reactive" builds one garrisoned bunker in front of the
        natural once the threat level reaches bunker_level (1 = the
        enemy has no second base by 3:00; 2 = a rush is expected);
        "always" builds it regardless; "off" never.
    expand: "reactive" holds the next Command Center back while a rush
        is expected; "fixed" keeps the Economy timings.
    army_first: while a rush is expected, no Factory / Starport /
        Engineering Bay / Armory / second Refinery, no add-ons, and up
        to four Barracks.

    Nov 2026, 40 games each on Acid Plant + Catalyst, built-in AI forced
    through Rush / Timing / Power / Macro / Air, resign rule off:
    vs Harder everything off 7/39 wins with the base destroyed in 19
    games; everything on 18/40 with 8 destroyed (p = 0.015).
    vs Hard everything off 35/40 (3 destroyed), everything on 39/40
    (none destroyed).
    One change at a time vs Harder (resign rule still on, so read the
    "base destroyed" count, not wins): off 10, wall 9, + bunker 3,
    + expand/army-first 1. The bunker does most of the work.
    """
    ramp_wall: bool = True
    rax_first: bool = True            # depot, Barracks, then gas
    hold_behind_wall: bool = True
    bunker: str = "reactive"          # off | reactive | always
    bunker_level: int = 1
    expand: str = "reactive"          # fixed | reactive
    army_first: bool = True


@dataclass(frozen=True)
class Transition:
    to: str
    why: str
    when: Callable[[World], bool]


@dataclass(frozen=True)
class Strategy:
    name: str
    about: str
    economy: Economy = Economy()
    posture: Posture = Posture()
    intel: Intel = Intel()
    opening: Opening = Opening()
    composition: Composition = Composition()
    defense: Defense = Defense()
    transitions: Tuple[Transition, ...] = ()
    min_hold_s: float = 45.0          # commit this long before switching
    selectable: bool = True           # may the bandit open with it
    expert_share: float = 0.0         # how often pros play this branch

    # ── 3. the bridge: record -> executor switches ───────────────────
    def knobs(self, long_map: bool = False,
              race: Optional[str] = None) -> Dict[str, str]:
        """race: the enemy's race once known ("T"/"P"/"Z"), else None.
        The graph applies the switches again when it becomes known."""
        k: Dict[str, str] = {}
        e, p, i, o = self.economy, self.posture, self.intel, self.opening
        if long_map and e.schedule_long:
            k["W_EXPAND_SCHEDULE"] = ",".join(
                str(int(x)) for x in e.schedule_long)
            if e.gas_throttle_long:
                k["W_GAS_THROTTLE"] = "1"
        if e.expand_t is not None:
            for r_key, sec in e.expand_t.items():
                k[f"W_EXPAND_T_{r_key}"] = str(sec)
        if e.expand_by_intel:
            k["W_EXPAND_BY_INTEL"] = "1"
        # Expert-style production is one package of three switches; a
        # launch line that turns W_PROD_EXPERT off turns all of it off.
        if ((race is None or race in e.expert_production)
                and _LAUNCH_ENV.get("W_PROD_EXPERT", "1") != "0"):
            k["W_PROD_EXPERT"] = "1"
            k["W_PROD_PER_BASE_1"] = "3"
            k["W_PROD_PER_BASE"] = "2"
        if e.prod_first_base is not None:
            k["W_PROD_PER_BASE_1"] = str(e.prod_first_base)
        if e.prod_per_base is not None:
            k["W_PROD_PER_BASE"] = str(e.prod_per_base)

        k["W_CLIFF_PATH"] = "1" if p.cliff_path else "0"
        if p.mode == "contain":
            k["W_CONTAIN"] = "1"
        if p.mode == "defend":
            # never launch short of overwhelming odds
            k["W_ATTACK_RATIO"] = str(p.attack_ratio or 3.0)
        elif p.mode == "all_in":
            k["W_ATTACK_RATIO"] = str(p.attack_ratio or 0.0)
            k["W_CLIFF_GUARD_DISABLE"] = "1"
            # W_ALLOUT_RECALL (0.5): a max-out attack that has lost
            # half its army is called home and goes again as one group.
            # 0 = never recalled (the behaviour until Nov 28 2026; 76 of
            # 88 against Harder with recall and the per-unit controller,
            # 57 of 88 with neither). 490 games of 18+
            # minutes (Nov 28 2026): one launch and no recall after
            # all_out; in the 329 losses the army fell from 63 to 37
            # units within two minutes and stayed there for ten while
            # the bank grew to 7,000, and 45% of its fights were five of
            # ours or fewer against a group.
            k["W_RECALL_FRACTION"] = str(p.recall_fraction or float(
                _LAUNCH_ENV.get("W_ALLOUT_RECALL", "0.5") or 0))
        elif p.attack_ratio is not None:
            k["W_ATTACK_RATIO"] = str(p.attack_ratio)
        if p.recall_fraction is not None and p.mode != "all_in":
            k["W_RECALL_FRACTION"] = str(p.recall_fraction)
        if p.attack_count is not None:
            k["W_ATTACK_COUNT"] = str(p.attack_count)
        if p.assault_ratio is not None:
            k["W_ASSAULT_RATIO"] = str(p.assault_ratio)
        if p.assault_supply is not None:
            k["W_ASSAULT_SUPPLY"] = str(p.assault_supply)
        if p.target_first == "workers":
            k["W_WORKER_HUNT"] = "1"
        if p.no_bio_into_tanks:
            k["W_NO_BIO_INTO_TANKS"] = "1"
        if p.raid:
            k["W_RAID"] = "1"
        if p.responses:
            k["W_RESPONSES"] = "1"
        if p.hold_ramp:
            k["W_RALLY_RAMP"] = "1"
            k["W_RALLY_RAMP_UNTIL"] = "99999"
            k["W_RALLY_RAMP_ANY_BASES"] = "1"

        c = self.composition
        k["W_COMP_MATCHUP_RACES"] = c.matchup_races
        k["W_VIKINGS"] = c.vikings
        k["W_VIKING_PER_AIR"] = str(c.viking_per_air)
        k["W_VIKING_MAX"] = str(c.viking_max)
        if c.tank_siege:
            k["W_TANK_SIEGE"] = "1"
        if c.medivac_per_bio > 0:
            k["W_MEDIVAC_PER_BIO"] = str(c.medivac_per_bio)

        if not i.scans:
            k["W_SCAN_DISABLE"] = "1"
        if i.reaper:
            k["W_REAPER_SCOUT"] = "1"
        if i.scv_restraint:
            k["W_SCOUT_RESTRAINT"] = "1"
        if i.wave_warning:
            k["W_WAVE_WARN"] = "1"

        if o.kind != "standard":
            k["W_OPENING"] = o.kind
            k["W_PROXY_RAX"] = str(o.proxy_rax)

        d = self.defense
        if d.rax_first:
            k["W_RAX_FIRST"] = "1"
        if d.ramp_wall:
            k["W_RAMP_WALL"] = "1"
            k["W_WALL_HOLD"] = "1" if d.hold_behind_wall else "0"
        if d.bunker != "off":
            k["W_DEF_BUNKER"] = d.bunker
            k["W_DEF_BUNKER_LEVEL"] = str(d.bunker_level)
        if d.expand != "fixed":
            k["W_DEF_EXPAND"] = d.expand
        if d.army_first:
            k["W_DEF_ARMY_FIRST"] = "1"
        return k


# ── the graph ─────────────────────────────────────────────────────────

def _maxed(w: World) -> bool:
    # W_ALLOUT_SUPPLY (170): the supply at which the army is sent
    # regardless of odds. 318 games vs Terran (Nov 28 2026): against the
    # AI's Macro and Power builds the armies were equal at 10:00 (5,000
    # each), the max-out attack went in at about 10:20, and by 14:00 we
    # had lost 10,500 of army value for their 7,500.
    return w.supply >= float(_LAUNCH_ENV.get("W_ALLOUT_SUPPLY", "170"))


def _overwhelmed(w: World) -> bool:
    """Being hit at home by more than we have."""
    return (w.home_threat and w.army_ratio is not None
            and w.army_ratio < 1.0 and not w.attacking)


def _attacks_failing(w: World) -> bool:
    return w.failed_attacks >= 2 and not w.attacking


def _recovered(w: World) -> bool:
    return (w.t_since_threat > 60 and w.army_ratio is not None
            and w.army_ratio >= 2.0)


ALL_OUT = Transition("all_out", "maxed out: spend the army", _maxed)
TO_HOLD = Transition("hold_the_line", "outnumbered at home", _overwhelmed)

STRATEGIES: Dict[str, Strategy] = {s.name: s for s in [
    Strategy(
        name="macro_pressure",
        about="The bot as tuned in Nov 2026: expand by enemy race, attack "
              "at the phase army size with a 2:1 edge, approach round the "
              "cliffs.",
        transitions=(
            ALL_OUT, TO_HOLD,
            Transition("contain", "two attacks called off: stop climbing, "
                       "sit below their ramp", _attacks_failing),
        ),
        expert_share=0.21,
    ),
    Strategy(
        name="fast_expand",
        about="Second base at 1:40 like 57% of expert Terran games, then "
              "the standard game. Falls back to holding the ramp if the "
              "first wave is bigger than the army.",
        economy=Economy(expand_t={"P": 100, "T": 100, "Z": 100, "None": 100}),
        intel=Intel(scans=True, wave_warning=True),
        transitions=(
            ALL_OUT, TO_HOLD,
            Transition("contain", "two attacks called off", _attacks_failing),
        ),
        expert_share=0.57,
    ),
    Strategy(
        name="worker_raid",
        about="Standard economy; once on their plateau the army goes for "
              "the mineral line first. Expert games: early action that "
              "kills 4+ workers wins ~65%, without kills ~40%.",
        posture=Posture(mode="pressure", target_first="workers"),
        transitions=(
            ALL_OUT, TO_HOLD,
            Transition("contain", "two attacks called off", _attacks_failing),
        ),
        expert_share=0.33,
    ),
    Strategy(
        name="contain",
        about="March round the cliffs, wait below their ramp, kill what "
              "comes down and anything on the low ground; climb only at "
              "3:1 or 150 supply, and then take the workers first.",
        posture=Posture(mode="contain", assault_ratio=3.0,
                        assault_supply=150, target_first="workers"),
        transitions=(ALL_OUT, TO_HOLD),
        expert_share=0.06,
    ),
    Strategy(
        name="hold_the_line",
        about="Defensive: army at the top of our ramp, no attack short of "
              "3:1. Entered when outnumbered at home; left once the "
              "threat has been gone a minute and we are 2:1 up.",
        posture=Posture(mode="defend", attack_ratio=3.0, hold_ramp=True),
        intel=Intel(scans=True, wave_warning=True),
        transitions=(
            ALL_OUT,
            Transition("macro_pressure", "threat gone and 2:1 up",
                       _recovered),
        ),
        min_hold_s=60.0,
        selectable=False,
    ),
    Strategy(
        name="all_out",
        about="Near the supply cap: attack regardless of ratio, no "
              "recall, no cliff guard. Terminal.",
        posture=Posture(mode="all_in", attack_ratio=0.0),
        selectable=False,
    ),
    Strategy(
        name="proxy_rax",
        about="EXPERIMENTAL (0 wins in 8): two Barracks below the enemy "
              "ramp, contain with the first marines.",
        opening=Opening(kind="proxy", proxy_rax=2),
        posture=Posture(mode="contain", attack_count=4, assault_ratio=2.0,
                        target_first="workers"),
        transitions=(
            Transition("macro_pressure", "proxy window over",
                       lambda w: w.t > 330),
        ),
        selectable=False,
        expert_share=0.13,
    ),
]}


class StrategyGraph:
    """Holds the active strategy for one game and applies transitions."""

    def __init__(self, bot):
        self.bot = bot
        self.active: Optional[Strategy] = None
        self.since: float = 0.0
        self.last_threat_t: float = -1e9
        self.failed_attacks: int = 0
        self._was_attacking = False
        self._last_step_t = -1e9
        self._owned: List[str] = []      # switches the active strategy set
        self._knob_race: Optional[str] = None   # race the switches were
                                                # last applied for
        self.history: List[Tuple[float, str, str]] = []
        self.world: Optional[World] = None

    # ── 2. pick ──────────────────────────────────────────────────────
    @staticmethod
    def choose_start() -> Tuple[str, str]:
        want = os.environ.get("W_STRATEGY", "macro_pressure")
        if want in STRATEGIES:
            return want, "W_STRATEGY"
        if want != "auto":
            print(f"[STRATEGY] unknown W_STRATEGY={want!r}; using default")
            return "macro_pressure", "fallback"
        stats = load_stats()
        best, best_draw = "macro_pressure", -1.0
        for name, s in STRATEGIES.items():
            if not s.selectable:
                continue
            w, l = stats.get(name, (0, 0))
            # Thompson sampling: Beta(1 + wins, 1 + losses). Untried
            # strategies draw from a flat prior and so get explored.
            draw = random.betavariate(1 + w, 1 + l)
            if draw > best_draw:
                best, best_draw = name, draw
        return best, f"bandit draw {best_draw:.2f}"

    def _checks(self, w: World) -> Dict[str, bool]:
        """Every transition of the active strategy and whether its
        condition holds right now (fired or not)."""
        out: Dict[str, bool] = {}
        if self.active is None:
            return out
        for tr in self.active.transitions:
            try:
                out[tr.to] = bool(tr.when(w))
            except Exception:
                out[tr.to] = False
        return out

    def _activate(self, name: str, why: str) -> None:
        new = STRATEGIES[name]
        t = float(self.bot.time)
        try:
            w = self.world or World.observe(self.bot, self)
            world_rec, checks = w.record(), self._checks(w)
        except Exception:
            world_rec, checks = None, {}
        old = self.active.name if self.active else None
        self._apply_knobs(new)
        self.active, self.since = new, t
        self.history.append((round(t, 1), name, why))
        print(f"[STRATEGY] t={t:.0f}s {old} -> {name} ({why})")
        gl = getattr(self.bot, "game_log", None)
        if gl is not None:
            try:
                # The choice, the state of the world it was made in, and
                # the alternatives that were open at that moment.
                gl._write({"kind": "strategy", "t": round(t, 1),
                           "from": old, "to": name, "why": why,
                           "world": world_rec, "checks": checks,
                           "knobs": {k: os.environ[k] for k in self._owned}})
            except Exception:
                pass

    def _race(self) -> Optional[str]:
        try:
            return self.bot.observation_log.enemy_race_inferred()
        except Exception:
            return None

    def _apply_knobs(self, strat: Strategy) -> None:
        """Clear what was set before, then set this strategy's switches
        for the enemy race as far as it is known. A switch given on the
        launch command line is never touched."""
        for k in self._owned:
            os.environ.pop(k, None)
        self._owned = []
        self._knob_race = self._race()
        for k, v in strat.knobs(map_features(self.bot)[1],
                                self._knob_race).items():
            if k in _LAUNCH_ENV:
                continue                  # launch command line wins
            os.environ[k] = v
            self._owned.append(k)

    def step(self) -> None:
        bot = self.bot
        if self.active is None:
            name, why = self.choose_start()
            self._activate(name, f"start: {why}")
        # The enemy's race became known: some switches depend on it.
        race = self._race()
        if race != self._knob_race and race is not None:
            before = {k: os.environ.get(k) for k in self._owned}
            self._apply_knobs(self.active)
            after = {k: os.environ.get(k) for k in self._owned}
            changed = {k: after.get(k) for k in set(before) | set(after)
                       if before.get(k) != after.get(k)}
            print(f"[STRATEGY] t={bot.time:.0f}s enemy race {race}: "
                  f"switches changed {changed}")
            gl = getattr(bot, "game_log", None)
            if gl is not None:
                try:
                    gl._write({"kind": "matchup", "t": round(float(bot.time), 1),
                               "race": race, "strategy": self.active.name,
                               "changed": changed})
                except Exception:
                    pass
        # count attacks that were called off (recall or cliff pull-out)
        atk = bool(getattr(bot, "attack_launched", False))
        if self._was_attacking and not atk:
            self.failed_attacks += 1
        self._was_attacking = atk
        t = float(bot.time)
        if t - self._last_step_t < 1.0:
            return
        self._last_step_t = t
        w = self.world = World.observe(bot, self)
        # Time series for later analysis: every W_STRATEGY_LOG_S (30 s)
        # the active strategy, the world, and which transitions were
        # open but not taken (including ones blocked by the hold time).
        if t - getattr(self, "_last_log_t", -1e9) >= float(
                os.environ.get("W_STRATEGY_LOG_S", "30")):
            self._last_log_t = t
            gl = getattr(bot, "game_log", None)
            if gl is not None:
                try:
                    gl._write({
                        "kind": "strategy_state", "t": round(t, 1),
                        "active": self.active.name,
                        "world": w.record(), "checks": self._checks(w),
                        "holding": w.t_in_strategy < self.active.min_hold_s})
                except Exception:
                    pass
        if w.t_in_strategy < self.active.min_hold_s:
            return
        for tr in self.active.transitions:
            try:
                fire = tr.when(w)
            except Exception:
                fire = False
            if fire and tr.to in STRATEGIES:
                if tr.to == "contain":
                    self.failed_attacks = 0
                self._activate(tr.to, tr.why)
                return


# ── learning from our own games ───────────────────────────────────────

def load_stats() -> Dict[str, Tuple[int, int]]:
    try:
        raw = json.load(open(STATS_PATH))
        return {k: (int(v["wins"]), int(v["losses"])) for k, v in raw.items()}
    except Exception:
        return {}


def stats(runs: List[str], write: bool = True) -> None:
    """Results by STARTING strategy, and which transitions fired."""
    from .diagnose import load_runs
    from collections import Counter, defaultdict
    res = defaultdict(lambda: [0, 0])
    by_race = defaultdict(lambda: [0, 0])
    trans = defaultdict(lambda: [0, 0])
    for g in load_runs(runs):
        evs = g.by.get("strategy", [])
        start = evs[0]["to"] if evs else "macro_pressure"
        win = g.outcome == "WIN"
        res[start][0 if win else 1] += 1
        by_race[start, g.race][0 if win else 1] += 1
        for e in evs[1:]:
            trans[f'{e["from"]} -> {e["to"]}'][0 if win else 1] += 1
    print(f"{'starting strategy':18s} {'games':>5s} {'win%':>5s}   by race")
    for name, (w, l) in sorted(res.items(), key=lambda kv: -sum(kv[1])):
        races = "  ".join(
            f"{r} {by_race[name, r][0]}W/{by_race[name, r][1]}L"
            for r in "PTZ" if sum(by_race[name, r]))
        print(f"{name:18s} {w + l:5d} {w / (w + l):5.0%}   {races}")
    if trans:
        print("\ntransitions fired (games, win% of games where it fired)")
        for k, (w, l) in sorted(trans.items(), key=lambda kv: -sum(kv[1])):
            print(f"  {k:36s} {w + l:4d} {w / (w + l):5.0%}")
    if write:
        old = load_stats()
        out = {}
        for name in set(old) | set(res):
            w0, l0 = old.get(name, (0, 0)) if "--add" in sys.argv else (0, 0)
            w, l = res.get(name, (0, 0))
            out[name] = {"wins": w0 + w, "losses": l0 + l}
        json.dump(out, open(STATS_PATH, "w"), indent=1)
        print(f"\nbandit file written: {STATS_PATH}")


def _ratio_bucket(r) -> str:
    if r is None:
        return "unknown"
    return "behind" if r < 0.8 else "ahead" if r > 1.25 else "even"


def choices(runs: List[str]) -> None:
    """The recorded choices as data: what was chosen in which state of
    the world, how the game then ended, and how long each strategy was
    held. Same shape as the expert tree (posture, army ratio, enemy at
    home or not) so the two can be compared."""
    from .diagnose import load_runs
    from collections import Counter, defaultdict
    sw = defaultdict(lambda: [0, 0])        # (from, ratio, threat, to)
    open_not_taken = defaultdict(lambda: [0, 0])
    time_in = defaultdict(float)
    time_in_w = defaultdict(float)
    paths = Counter()
    path_w = Counter()
    n_games = 0
    for g in load_runs(runs):
        evs = g.by.get("strategy", [])
        if not evs:
            continue
        n_games += 1
        win = g.outcome == "WIN"
        seq = [e["to"] for e in evs]
        paths[tuple(seq[:5])] += 1
        path_w[tuple(seq[:5])] += win
        for a, b in zip(evs, evs[1:] + [{"t": g.T}]):
            time_in[a["to"]] += b["t"] - a["t"]
            if win:
                time_in_w[a["to"]] += b["t"] - a["t"]
        for e in evs[1:]:
            w = e.get("world") or {}
            k = (e["from"], _ratio_bucket(w.get("army_ratio")),
                 "threat" if w.get("home_threat") else "quiet", e["to"])
            sw[k][0 if win else 1] += 1
        for e in g.by.get("strategy_state", []):
            w = e.get("world") or {}
            for to, ok in (e.get("checks") or {}).items():
                if ok:
                    k = (e["active"], to,
                         "held" if e.get("holding") else "free")
                    open_not_taken[k][0 if win else 1] += 1
    print(f"{n_games} games with strategy records\n")
    print("strategy paths (first five)")
    for k, c in paths.most_common(12):
        print(f"  {c:4d}  win {path_w[k] / c:4.0%}   " + " -> ".join(k))
    print("\ngame time spent in each strategy (share; share within wins)")
    tot, totw = sum(time_in.values()) or 1, sum(time_in_w.values()) or 1
    for k, v in sorted(time_in.items(), key=lambda kv: -kv[1]):
        print(f"  {k:16s} {v / tot:5.0%}   {time_in_w[k] / totw:5.0%}")
    print("\nswitches by the state of the world they were made in")
    for k, (w, l) in sorted(sw.items(), key=lambda kv: -sum(kv[1])):
        print(f"  {k[0]:15s} ratio {k[1]:7s} {k[2]:6s} -> {k[3]:15s} "
              f"n={w + l:4d}  win {w / (w + l):4.0%}")
    if open_not_taken:
        print("\ntransitions whose condition held at a 30 s sample "
              "(held = blocked by the commit time)")
        for k, (w, l) in sorted(open_not_taken.items(),
                                key=lambda kv: -sum(kv[1])):
            print(f"  {k[0]:15s} -> {k[1]:15s} {k[2]:5s} samples={w + l:5d}"
                  f"  win {w / (w + l):4.0%}")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "list"
    if cmd == "list":
        for s in STRATEGIES.values():
            print(f"{s.name}{'' if s.selectable else '  (not a starting choice)'}")
            print(f"    {s.about}")
            for tr in s.transitions:
                print(f"    -> {tr.to}: {tr.why}")
            print(f"    switches: {s.knobs()}")
    elif cmd == "stats":
        stats([a for a in sys.argv[2:] if not a.startswith("--")])
    elif cmd == "choices":
        choices([a for a in sys.argv[2:] if not a.startswith("--")])
