"""Strategy — the record, the transition graph, and the bridge to action.

A strategy here is not a label. It is a typed record of goals

    Economy   when to take bases, how much production per base
    Posture   defend / pressure / contain / all_in, the army size and
              strength ratio needed to move, what to hit first, how to
              approach, when to give up
    Intel     which reconnaissance it pays for
    Opening   scripted first minutes (standard, proxy)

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

Army composition is still chosen by the phase policy (macro_policy);
`composition` is the seam for moving that here.

    W_STRATEGY=<name>|auto     default: macro_pressure (the old bot)
    python -m mining.strategy list
    python -m mining.strategy stats RUN [RUN ...]   # per-strategy results,
                                                     # writes the bandit file
"""

from __future__ import annotations

import json
import os
import random
import sys
from dataclasses import dataclass, field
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
        w.failed_attacks = graph.failed_attacks
        w.t_in_strategy = w.t - graph.since
        if w.home_threat:
            graph.last_threat_t = w.t
        w.t_since_threat = w.t - graph.last_threat_t
        return w


# ── the record ────────────────────────────────────────────────────────

@dataclass(frozen=True)
class Economy:
    # seconds before which no second base is started, per enemy race;
    # None = the bot's measured default (P 345, T/Z 200)
    expand_t: Optional[Dict[str, float]] = None
    expand_by_intel: bool = False     # expand when army ratio allows
    prod_first_base: Optional[int] = None
    prod_per_base: Optional[int] = None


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
    recall_fraction: Optional[float] = None


@dataclass(frozen=True)
class Intel:
    scans: bool = True
    reaper: bool = False
    scv_restraint: bool = False
    wave_warning: bool = False


@dataclass(frozen=True)
class Opening:
    kind: str = "standard"            # standard | proxy
    proxy_rax: int = 2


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
    composition: Optional[Dict[str, float]] = None   # seam; phase policy today
    transitions: Tuple[Transition, ...] = ()
    min_hold_s: float = 45.0          # commit this long before switching
    selectable: bool = True           # may the bandit open with it
    expert_share: float = 0.0         # how often pros play this branch

    # ── 3. the bridge: record -> executor switches ───────────────────
    def knobs(self) -> Dict[str, str]:
        k: Dict[str, str] = {}
        e, p, i, o = self.economy, self.posture, self.intel, self.opening
        if e.expand_t is not None:
            for race, sec in e.expand_t.items():
                k[f"W_EXPAND_T_{race}"] = str(sec)
        if e.expand_by_intel:
            k["W_EXPAND_BY_INTEL"] = "1"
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
            k["W_RECALL_FRACTION"] = str(p.recall_fraction or 0.0)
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
        if p.hold_ramp:
            k["W_RALLY_RAMP"] = "1"
            k["W_RALLY_RAMP_UNTIL"] = "99999"
            k["W_RALLY_RAMP_ANY_BASES"] = "1"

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
        return k


# ── the graph ─────────────────────────────────────────────────────────

def _maxed(w: World) -> bool:
    return w.supply >= 170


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

    def _activate(self, name: str, why: str) -> None:
        new = STRATEGIES[name]
        t = float(self.bot.time)
        old = self.active.name if self.active else None
        # clear what the old strategy set, then set the new one's
        for k in self._owned:
            os.environ.pop(k, None)
        self._owned = []
        for k, v in new.knobs().items():
            if k in _LAUNCH_ENV:
                continue                  # launch command line wins
            os.environ[k] = v
            self._owned.append(k)
        self.active, self.since = new, t
        self.history.append((round(t, 1), name, why))
        print(f"[STRATEGY] t={t:.0f}s {old} -> {name} ({why})")
        gl = getattr(self.bot, "game_log", None)
        if gl is not None:
            try:
                gl._write({"kind": "strategy", "t": round(t, 1),
                           "from": old, "to": name, "why": why,
                           "knobs": {k: os.environ[k] for k in self._owned}})
            except Exception:
                pass

    def step(self) -> None:
        bot = self.bot
        if self.active is None:
            name, why = self.choose_start()
            self._activate(name, f"start: {why}")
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
