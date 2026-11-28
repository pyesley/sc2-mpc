"""Responses — answers to what the enemy is seen to have, several at once.

The strategy graph holds one strategy for the main army. A response is
smaller and runs beside it: it is switched on by enemy units we have
seen, adds its answer to the army we are building, asks for the
buildings and research that answer needs, may impose a rule on the main
army, and switches itself off some time after the threat is gone. Any
number can be active together; raids, lookouts and the defence run in
parallel too. Where two responses want the same thing (the Starport's
time, gas) the planner divides the income between the combined targets.

    W_RESPONSES=1            turn the layer on (the strategy record
                             does, see strategy.Posture.responses)
    W_RESP_ENABLE=proven     which responses may run: "proven" (default)
                             = those whose own results support them,
                             "all", or a comma list of names
    W_RESP_MEMORY_S=240      an enemy unit not seen for this long is not
                             counted
    W_RESP_BANSHEE_PER_TANK  Banshees per enemy Siege Tank (0.5; 0 = none)
    W_RESP_DIRECT=1          Tech Lab Starports train the Banshees a
                             response asks for before anything else (off
                             by default). Without it the planner decides,
                             and it buys cheap units first: 318 games vs
                             Terran on Nov 28 2026 had 0.4-1.1 Banshees
                             at any time although the target was 9-17.

Each response states its evidence. "Experts" is mining/pro_responses.py:
what 3,624 expert Terran production windows show they make in the three
minutes after a unit is prominent in the enemy army, against the same
matchup and time without it (x1.0 = no change).

Results, 880 games vs Harder on Nov 28 2026 (5 rounds x 8 arms; every
response in the table enabled, others pooled): vs Terran 93/168 with
the layer, 57/150 without (+17 points, p = 0.002) - siege_tanks fired
in 141 of the 168. Vs Protoss 80/132 against 84/143 (no difference;
colossus fired in 59, disruptor in 31). Vs Zerg 71/140 against 96/147
(-15 points, p = 0.012); roaches fired in 131 of 140 games and
hydralisks in 98, so nearly every Zerg game was pushed towards tanks.
Hence only siege_tanks is marked proven. The others stay in the table
as hypotheses: copying what experts build did not carry over to our
bot, most likely because its tank handling is not theirs.

Game-log rows: kind `response` (name, on/off, the enemy counts that
decided it, what it asks for).
"""

from __future__ import annotations

import math
import os
from collections import Counter
from dataclasses import dataclass, field
from typing import Dict, List, Tuple

from sc2.ids.ability_id import AbilityId
from sc2.ids.unit_typeid import UnitTypeId as U
from sc2.ids.upgrade_id import UpgradeId

_MERGE = {"SIEGETANKSIEGED": "SIEGETANK", "LURKERMPBURROWED": "LURKERMP",
          "ROACHBURROWED": "ROACH", "ZERGLINGBURROWED": "ZERGLING",
          "BANELINGBURROWED": "BANELING", "HYDRALISKBURROWED": "HYDRALISK",
          "WIDOWMINEBURROWED": "WIDOWMINE", "VIKINGASSAULT": "VIKINGFIGHTER",
          "LIBERATORAG": "LIBERATOR", "HELLIONTANK": "HELLION"}


def enabled() -> bool:
    return os.environ.get("W_RESPONSES", "0") == "1"


def _f(name: str, default: str) -> float:
    return float(os.environ.get(name, default))


@dataclass(frozen=True)
class Response:
    name: str
    about: str
    evidence: str
    trigger: Dict[str, int]                 # enemy unit -> count that turns it on
    per_unit: Dict[U, float] = field(default_factory=dict)   # ours per theirs
    floor: Dict[U, int] = field(default_factory=dict)        # at least
    cap: Dict[U, int] = field(default_factory=dict)          # at most
    scale: Dict[U, float] = field(default_factory=dict)      # x the plan's count
    rules: Dict[str, str] = field(default_factory=dict)      # switches while on
    research: Tuple[UpgradeId, ...] = ()
    addons: Tuple[U, ...] = ()              # add-ons that must exist
    structures: Dict[U, int] = field(default_factory=dict)   # at least n
    hold_s: float = 150.0                   # stays on after the last sighting
    proven: bool = False                    # our own games support it


def allowed(r: "Response") -> bool:
    want = os.environ.get("W_RESP_ENABLE", "proven").strip().lower()
    if want == "all":
        return True
    if want in ("proven", ""):
        return r.proven
    return r.name in {x.strip() for x in want.split(",")}


def _table() -> List[Response]:
    banshee = _f("W_RESP_BANSHEE_PER_TANK", "0.5")
    tank_per = {U.SIEGETANK: 1.0, U.VIKINGFIGHTER: 0.5}
    tank_floor = {U.SIEGETANK: 3, U.VIKINGFIGHTER: 2}
    tank_cap = {U.SIEGETANK: 10, U.VIKINGFIGHTER: 8}
    tank_addons: Tuple[U, ...] = ()
    tank_research: Tuple[UpgradeId, ...] = ()
    tank_structs = {U.FACTORY: 2}
    if banshee > 0:
        tank_per[U.BANSHEE] = banshee
        tank_floor[U.BANSHEE] = 2
        tank_cap[U.BANSHEE] = 6
        tank_addons = (U.STARPORTTECHLAB,)
        tank_research = (UpgradeId.BANSHEECLOAK,)
        tank_structs = {U.FACTORY: 2, U.STARPORT: 2}
    return [
        Response(
            name="siege_tanks",
            about="Enemy Siege Tanks: out-range and splash infantry and "
                  "cannot shoot up. Answer with our own tanks, Vikings to "
                  "own the air and their spotters, Banshees to kill tanks "
                  "from above, far fewer Marauders (armoured, they take "
                  "bonus damage); infantry does not walk into the line.",
            evidence="Experts vs Terran make Marines 34%, Tanks 25%, "
                     "Vikings 16%, Medivacs 11%, Marauders 3% of value; "
                     "Banshees are not in their top eight, so the Banshee "
                     "part is the owner's hypothesis against the built-in "
                     "AI (0.8 Vikings at 10:00). Our bot at 10:00 vs "
                     "Terran: 26 Marines, 15 Marauders, 1.4 tanks, and "
                     "wiped in 83% of its attacks.",
            trigger={"SIEGETANK": 2},
            per_unit=tank_per, floor=tank_floor, cap=tank_cap,
            scale={U.MARAUDER: 0.3},
            rules={"W_NO_BIO_INTO_TANKS": "1"},
            research=tank_research, addons=tank_addons,
            structures=tank_structs, hold_s=240.0, proven=True),
        Response(
            name="colossus",
            about="Colossi: long-range splash that melts infantry and can "
                  "be shot by anti-air. Answer with Vikings.",
            evidence="Experts: Vikings 18% of value when Colossi are "
                     "prominent (x2.9), Ghosts x2.4.",
            trigger={"COLOSSUS": 1},
            per_unit={U.VIKINGFIGHTER: 2.0}, floor={U.VIKINGFIGHTER: 4},
            cap={U.VIKINGFIGHTER: 12}),
        Response(
            name="disruptor",
            about="Disruptors: purification novas kill clumps. Answer "
                  "with Liberators that zone them.",
            evidence="Experts: Liberators 12% of value when Disruptors "
                     "are prominent (x2.6).",
            trigger={"DISRUPTOR": 1},
            per_unit={U.LIBERATOR: 1.5}, floor={U.LIBERATOR: 2},
            cap={U.LIBERATOR: 6}),
        Response(
            name="roaches",
            about="Roach armies: armoured, short range. Answer with Siege "
                  "Tanks and Marauders.",
            evidence="Experts: Tanks 24% of value when Roaches are "
                     "prominent (x1.9), Marines down to 23% (x0.6).",
            trigger={"ROACH": 6},
            per_unit={U.SIEGETANK: 0.25}, floor={U.SIEGETANK: 3},
            cap={U.SIEGETANK: 8}, scale={U.MARAUDER: 1.3},
            structures={U.FACTORY: 2}),
        Response(
            name="hydralisks",
            about="Hydralisks: fragile ranged damage. Answer with Siege "
                  "Tanks and Liberators.",
            evidence="Experts: Tanks x1.3, Liberators x1.4, Ghosts x3.9 "
                     "(Ghosts are not in our planner yet).",
            trigger={"HYDRALISK": 6},
            per_unit={U.SIEGETANK: 0.2}, floor={U.SIEGETANK: 2,
                                                U.LIBERATOR: 2},
            cap={U.SIEGETANK: 6, U.LIBERATOR: 4}),
    ]


class Responses:
    """One per game. step() once a second; adjust() when the planner's
    target is built; act() late in the step for unit orders."""

    def __init__(self, bot):
        self.bot = bot
        self.table = _table()
        self.last_met: Dict[str, float] = {}
        self.active: Dict[str, int] = {}       # name -> triggering count
        self._owned: List[str] = []
        self._t = -1e9
        self._launch_env = dict(getattr(
            __import__("mining.strategy", fromlist=["_LAUNCH_ENV"]),
            "_LAUNCH_ENV", {}))

    # ── what the enemy has ───────────────────────────────────────────
    def enemy_counts(self) -> Counter:
        bot = self.bot
        raid = getattr(bot, "raid", None)
        seen = raid.seen if raid is not None else {}
        now = float(bot.time)
        mem = _f("W_RESP_MEMORY_S", "240")
        c: Counter = Counter()
        for nm, _x, _y, t, _w in seen.values():
            if now - t <= mem:
                c[_MERGE.get(nm, nm)] += 1
        return c

    # ── once a second ────────────────────────────────────────────────
    def step(self) -> None:
        if not enabled():
            return
        bot = self.bot
        now = float(bot.time)
        if now - self._t < 1.0:
            return
        self._t = now
        counts = self.enemy_counts()
        new: Dict[str, int] = {}
        for r in self.table:
            if not allowed(r):
                continue
            n = max((counts.get(k, 0) for k in r.trigger), default=0)
            met = any(counts.get(k, 0) >= v for k, v in r.trigger.items())
            if met:
                self.last_met[r.name] = now
            if now - self.last_met.get(r.name, -1e9) <= r.hold_s:
                new[r.name] = max(n, self.active.get(r.name, 0) if not met
                                  else n)
        if set(new) != set(self.active):
            for name in set(new) - set(self.active):
                r = self._by_name(name)
                print(f"[RESPONSE] t={now:.0f}s ON  {name}: enemy "
                      f"{ {k: counts.get(k, 0) for k in r.trigger} }")
                self._log(name, True, counts, r)
            for name in set(self.active) - set(new):
                print(f"[RESPONSE] t={now:.0f}s OFF {name}")
                self._log(name, False, counts, self._by_name(name))
            self._apply_rules(new)
        self.active = new

    def _by_name(self, name: str) -> Response:
        return next(r for r in self.table if r.name == name)

    def _log(self, name: str, on: bool, counts: Counter, r: Response) -> None:
        gl = getattr(self.bot, "game_log", None)
        if gl is None:
            return
        try:
            gl._write({
                "kind": "response", "t": round(float(self.bot.time), 1),
                "name": name, "on": on,
                "enemy": {k: counts.get(k, 0) for k in r.trigger},
                "adds": {u.name: v for u, v in r.per_unit.items()},
                "rules": dict(r.rules),
                "research": [u.name for u in r.research],
                "structures": {u.name: v for u, v in r.structures.items()}})
        except Exception:
            pass

    def _apply_rules(self, active: Dict[str, int]) -> None:
        for k in self._owned:
            os.environ.pop(k, None)
        self._owned = []
        for name in active:
            for k, v in self._by_name(name).rules.items():
                if k in self._launch_env:
                    continue            # the launch line wins
                os.environ[k] = v
                self._owned.append(k)

    # ── what the active responses ask for ────────────────────────────
    def names(self) -> List[str]:
        return sorted(self.active)

    def adjust(self, target: Dict, weights: Dict) -> Tuple[Dict, Dict]:
        """Add the active responses' answers to the planner's target mix
        (and make sure the planner values those units)."""
        if not enabled() or not self.active:
            return target, weights
        target, weights = dict(target), dict(weights)
        for name, n in self.active.items():
            r = self._by_name(name)
            for u, k in r.scale.items():
                if u in target:
                    target[u] = int(round(target[u] * k))
            for u in set(r.per_unit) | set(r.floor):
                want = int(math.ceil(r.per_unit.get(u, 0.0) * n))
                want = max(want, r.floor.get(u, 0))
                want = min(want, r.cap.get(u, want))
                if want > target.get(u, 0):
                    target[u] = want
                weights[u] = max(float(weights.get(u, 0.0)), 1.2)
        return target, weights

    def wanted(self, unit: U) -> int:
        """How many of `unit` the active responses ask for (0 = none)."""
        if not enabled():
            return 0
        best = 0
        for name, n in self.active.items():
            r = self._by_name(name)
            if unit not in r.per_unit and unit not in r.floor:
                continue
            want = int(math.ceil(r.per_unit.get(unit, 0.0) * n))
            want = max(want, r.floor.get(unit, 0))
            want = min(want, r.cap.get(unit, want))
            best = max(best, want)
        return best

    def research(self) -> List[UpgradeId]:
        if not enabled():
            return []
        return [u for name in self.active
                for u in self._by_name(name).research]

    def wants_addon(self, addon: U) -> bool:
        return enabled() and any(
            addon in self._by_name(n).addons for n in self.active)

    def wants_structures(self) -> Dict[U, int]:
        out: Dict[U, int] = {}
        if not enabled():
            return out
        for name in self.active:
            for u, n in self._by_name(name).structures.items():
                out[u] = max(out.get(u, 0), n)
        return out

    # ── unit orders that belong to a response ────────────────────────
    def act(self) -> None:
        """Banshees: cloak when something is near, and shoot the tanks
        first. Called after the rest of army control."""
        if not enabled() or "siege_tanks" not in self.active:
            return
        bot = self.bot
        banshees = bot.units(U.BANSHEE)
        if not banshees.exists:
            return
        tanks = bot.enemy_units.of_type({U.SIEGETANK, U.SIEGETANKSIEGED})
        cloak = UpgradeId.BANSHEECLOAK in bot.state.upgrades
        for b in banshees:
            if (cloak and not b.is_cloaked and b.energy >= 40
                    and bot.enemy_units.closer_than(11, b).exists):
                b(AbilityId.BEHAVIOR_CLOAKON_BANSHEE)
            if tanks.exists:
                t = tanks.closest_to(b)
                if t.distance_to(b) <= 16:
                    b.attack(t)
