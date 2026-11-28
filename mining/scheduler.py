"""Scheduler (advisor, first version) — put competing activities in order
by what they are expected to do to the chance of winning.

    python -m mining.scheduler replay RUN gNNN [step_s]
    python -m mining.scheduler table            # the effect assumptions

Every activity is scored in the same unit: the expected change in win
probability over the next few minutes, from the value model fitted on
68,636 expert games (mining/value_model.json: win probability as a
function of army-value ratio and worker ratio at 4, 6, 8 and 10
minutes). Dividing by what the activity costs gives a rate, and the
activities are done in the order of that rate, as far as the bank and
the income of the next two minutes reach.

This version only ADVISES: it reads a finished game's log and prints
what it would have ordered at each moment. Nothing in the bot uses it
yet. The effect numbers are the weak part; each says where it came from
so it can be replaced by a measurement.
"""

from __future__ import annotations

import glob
import json
import math
import os
import sys
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional

from . import gamerec_data as gd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL = os.path.join(ROOT, "mining", "value_model.json")
WORKERS = {"SCV", "PROBE", "DRONE", "MULE"}


# ── the common currency ──────────────────────────────────────────────

class Value:
    """P(win) from army-value ratio and worker ratio, by game time."""

    def __init__(self, path: str = MODEL):
        raw = json.load(open(path))
        self.pts = sorted((int(k), v) for k, v in raw.items())

    def coef(self, t: float):
        p = self.pts
        if t <= p[0][0]:
            return p[0][1]
        if t >= p[-1][0]:
            return p[-1][1]
        for (t0, a), (t1, b) in zip(p, p[1:]):
            if t0 <= t <= t1:
                f = (t - t0) / (t1 - t0)
                return [x + f * (y - x) for x, y in zip(a, b)]
        return p[-1][1]

    def p(self, t, army_us, army_them, w_us, w_them) -> float:
        b = self.coef(t)
        z = (b[1] * math.log((army_us + 300) / (army_them + 300))
             + b[2] * math.log(max(w_us, 1) / max(w_them, 1)))
        return 1.0 / (1.0 + math.exp(-z))


# ── the state the advisor sees ───────────────────────────────────────

@dataclass
class State:
    t: float
    army_us: float            # value of our army
    army_them: float          # value of the enemy army we know of
    w_us: int
    w_them: int
    bases: int
    bank: float
    income: float             # minerals + gas per minute (estimate)
    threat: int               # 0 quiet, 1 one-base enemy, 2 rush expected
    enemy_race: str
    enemy_tanks: int
    bunker: bool
    attacking: bool


# ── activities and what we believe they do ───────────────────────────

@dataclass
class Activity:
    name: str
    about: str
    source: str               # where the effect numbers come from
    cost: Callable[[State], float]
    ok: Callable[[State], bool]
    after: Callable[[State], State]     # expected position afterwards


def _with(s: State, **kw) -> State:
    d = dict(s.__dict__)
    d.update(kw)
    return State(**d)


def activities() -> List[Activity]:
    A = []
    A.append(Activity(
        "more army", "400 resources of Marines and Marauders",
        "definition", lambda s: 400, lambda s: True,
        lambda s: _with(s, army_us=s.army_us + 400)))
    A.append(Activity(
        "expand", "a new base: about 12 more workers within three minutes",
        "expert economy curve; our own batches (economy package)",
        lambda s: 400 + 12 * 50,
        lambda s: s.threat < 2 and s.bases < 6,
        lambda s: _with(s, w_us=s.w_us + 12)))
    A.append(Activity(
        "bunker and wall", "a garrisoned bunker at the base under threat",
        "40-game batches vs Harder: base destroyed in 19 games without "
        "the defence, 8 with it; assumed to save half the army and a "
        "fifth of the workers when an attack comes",
        lambda s: 250,
        lambda s: not s.bunker and s.t < 480,
        lambda s: s))            # its value is in the scenario below
    A.append(Activity(
        "raid with the main attack",
        "a quarter of the army hits an outlying base while the main "
        "army fights",
        "three 22-game waves: 7.7 workers killed and 0.6 units lost per "
        "raid; the Harder AI replaces most of them (persistence 0.3)",
        lambda s: 0.6 * 75,
        lambda s: s.t >= 300 and s.army_us >= 1500 and s.threat < 2,
        lambda s: _with(s, w_them=max(5, s.w_them - 7.7 * 0.3),
                        army_us=s.army_us - 45)))
    A.append(Activity(
        "raid on its own", "a detachment raids while no attack is out",
        "same waves: 1.1 workers killed and 0.8 units lost per raid",
        lambda s: 0.8 * 75,
        lambda s: s.t >= 300 and s.army_us >= 1500 and s.threat < 2
        and not s.attacking,
        lambda s: _with(s, w_them=max(5, s.w_them - 1.1 * 0.3),
                        army_us=s.army_us - 60)))
    A.append(Activity(
        "answer their tanks",
        "our own tanks, Vikings and Banshees instead of more infantry",
        "254 games vs Harder: against Terran we lose 1.73 of army value "
        "for every 1 destroyed; ASSUMED to become 1.0 with the answer "
        "(not measured yet)",
        lambda s: 1200,
        lambda s: s.enemy_tanks >= 2,
        lambda s: s))            # valued in the fight scenario below
    A.append(Activity(
        "attack their main",
        "the main army attacks now",
        "254 games vs Harder, value lost per value destroyed in our "
        "attacks: 1.73 vs Terran, 0.75 vs Protoss, 0.85 vs Zerg",
        lambda s: 0.0,
        lambda s: s.army_us >= 1500 and not s.attacking and s.threat < 2,
        lambda s: s))
    return A


EXCHANGE = {"T": 1.73, "P": 0.75, "Z": 0.85}


def gain(a: Activity, s: State, V: Value) -> float:
    """Expected change in win probability, in points."""
    h = s.t + 180                       # judged three minutes on
    base = V.p(h, s.army_us, s.army_them, s.w_us, s.w_them)
    if a.name == "bunker and wall":
        p_attack = {0: 0.10, 1: 0.35, 2: 0.80}[s.threat]
        hit = V.p(h, 0.3 * s.army_us, 0.8 * s.army_them,
                  0.6 * s.w_us, s.w_them)
        held = V.p(h, 0.65 * s.army_us, 0.5 * s.army_them,
                   0.8 * s.w_us, s.w_them)
        return 100 * p_attack * (held - hit)
    if a.name == "attack their main":
        x = EXCHANGE.get(s.enemy_race, 1.0)
        if s.enemy_tanks < 2 and s.enemy_race == "T":
            x = 1.2
        fight = 0.6 * min(s.army_us, s.army_them * 1.2)   # value engaged
        after = V.p(h, s.army_us - fight * min(1.0, x),
                    s.army_them - fight * min(1.0, 1 / x),
                    s.w_us, s.w_them)
        return 100 * (after - base)
    if a.name == "answer their tanks":
        fight = 0.6 * min(s.army_us, s.army_them * 1.2)
        bad = V.p(h, s.army_us - fight, s.army_them - fight / 1.73,
                  s.w_us, s.w_them)
        good = V.p(h, s.army_us - fight, s.army_them - fight,
                   s.w_us, s.w_them)
        return 100 * (good - bad)
    s2 = a.after(s)
    return 100 * (V.p(h, s2.army_us, s2.army_them, s2.w_us, s2.w_them)
                  - base)


def advise(s: State, V: Value) -> List[dict]:
    """Activities that apply now, best rate first, marked with whether
    the bank plus two minutes of income covers them in that order."""
    rows = []
    for a in activities():
        if not a.ok(s):
            continue
        g = gain(a, s, V)
        c = a.cost(s)
        rows.append({"name": a.name, "gain": g, "cost": c,
                     "rate": g / max(c, 50.0) * 100})
    rows.sort(key=lambda r: -r["rate"])
    budget = s.bank + 2.0 * s.income
    for r in rows:
        r["fund"] = r["gain"] > 0 and r["cost"] <= budget
        if r["fund"]:
            budget -= r["cost"]
    return rows


# ── reading a finished game ──────────────────────────────────────────

def states_from_log(path: str, step: float = 60.0) -> List[State]:
    out: List[State] = []
    race = "?"
    threat = 0
    attacking = False
    bunker = False
    next_t = 120.0
    for line in open(path):
        d = json.loads(line)
        k = d["kind"]
        if k == "plan_change" and race == "?":
            race = d.get("opp_race", "?")
        elif k == "defense" and d.get("what") == "level":
            threat = {"quiet": 0, "one_base": 1, "rush": 2}[d["level"]]
        elif k == "attack_launch":
            attacking = True
        elif k in ("attack_recall", "cliff_guard", "tank_refuse"):
            attacking = False
        elif k == "snapshot" and d["t"] >= next_t:
            next_t = d["t"] + step
            st = d["structs"]
            bunker = st.get("BUNKER", 0) > 0
            en = (d.get("enemy") or {}).get("units") or {}
            w_them = max([v for n, v in en.items()
                          if n.upper() in WORKERS] or [12])
            army_them = sum(gd.value(gd.norm(n)) * v for n, v in en.items()
                            if n.upper() not in WORKERS
                            and gd.known(gd.norm(n))
                            and gd.cat(gd.norm(n)) == "A")
            tanks = sum(v for n, v in en.items()
                        if n.upper().startswith("SIEGETANK"))
            bases = sum(v for n, v in st.items() if n in (
                "COMMANDCENTER", "ORBITALCOMMAND", "PLANETARYFORTRESS"))
            # the growing enemy we have not looked at: assume it keeps
            # pace with time (the built-in AI at Harder)
            w_them = max(w_them, min(70, int(12 + d["t"] / 9)))
            out.append(State(
                t=d["t"], army_us=75.0 * d["army"], army_them=army_them,
                w_us=d["workers"], w_them=w_them, bases=max(1, bases),
                bank=d["min"] + d["gas"], income=14.0 * d["workers"],
                threat=threat, enemy_race=race, enemy_tanks=tanks,
                bunker=bunker, attacking=attacking))
    return out


def replay(run: str, gid: str, step: float = 60.0) -> None:
    V = Value()
    path = os.path.join(ROOT, "mining", "event_logs", run, gid + ".jsonl")
    outcome = "?"
    for line in open(path):
        if '"outcome"' in line:
            d = json.loads(line)
            if d["kind"] == "outcome":
                outcome = f'{d["outcome"]} at {gd.mmss(d["t"])}'
    states = states_from_log(path, step)
    print(f"{run} {gid}: enemy {states[0].enemy_race if states else '?'}, "
          f"result {outcome}\n")
    print(" time  army us/them  workers  threat  P(win)  advised order "
          "(points of win probability; * = affordable now)")
    for s in states:
        rows = advise(s, V)
        p = V.p(s.t, s.army_us, s.army_them, s.w_us, s.w_them)
        txt = "  >  ".join(
            f"{'*' if r['fund'] else ''}{r['name']} {r['gain']:+.0f}"
            for r in rows[:5])
        print(f" {gd.mmss(s.t):>5} {s.army_us:5.0f}/{s.army_them:<5.0f} "
              f"{s.w_us:3d}/{s.w_them:<3d}   {s.threat}     {p:4.0%}   {txt}")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "table"
    if cmd == "replay":
        replay(sys.argv[2], sys.argv[3],
               float(sys.argv[4]) if len(sys.argv) > 4 else 60.0)
    else:
        for a in activities():
            print(f"{a.name}: {a.about}\n    evidence: {a.source}")
