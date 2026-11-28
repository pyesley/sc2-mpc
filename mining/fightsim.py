"""Positional fight simulator — many fights at once, on tensors.

What it is for: the bot's old look-ahead scored a fight with two
numbers per army (Lanchester). This simulates every unit - position,
health, weapon timer, reach, speed, splash - for B copies of a fight in
parallel (GPU if there is one), so a planner can try hundreds of ways to
fight and keep the ones that win.

    python -m mining.fightsim fight "MARINE:24,MARAUDER:8,MEDIVAC:4" \\
        "ROACH:18,HYDRALISK:8" [--posture meet] [--us commit] [--up 1]
    python -m mining.fightsim check TAG [TAG ...]   # against arena results
    python -m mining.fightsim speed                 # fights per second

Unit numbers are read from the game itself (mining/fightsim_units.json,
dumped from SC2 4.10: health, armour, radius, speed, each weapon's
damage, bonus, attacks, range and period). Times are in the game's
"Faster" seconds, the same clock the bot and the arena use.

What is modelled
  * movement toward the nearest enemy a unit can hit, stopping in reach;
    a soft push apart so ground units do not stack (melee has to
    surround, splash sees real density);
  * each weapon on its own timer; damage = attacks x (base + bonus vs
    the target's class - its armour); ground / air weapons;
  * Siege Tank shells (three splash rings, friendly fire, minimum range,
    cannot move sieged), Banelings (explode on contact);
  * Stim (+50% fire rate and speed, health cost), Concussive slow,
    Combat Shield, +1/+1, and the Zerg's speed upgrades (level 1 of the
    debug upgrade cheat the arena uses);
  * Medivacs: follow the infantry, heal the most wounded in reach, pay
    energy (they start with 50, as freshly made ones do);
  * the two ways of fighting the arena measures: "amove"/"commit"
    (nearest target, with or without Stim) and "machine" (Stim, focus
    fire without overkill, kiting shorter-ranged enemies, getting under
    sieged tanks);
  * the arena's postures (meet, we_attack, they_attack, column, waves).

What is not: spells, line and cone splash (Hellion, Colossus, Lurker),
projectile flight time, turning and acceleration, terrain. `check`
reports how far that leaves it from the real game.
"""

from __future__ import annotations

import json
import math
import os
import sys
import time as _time
from typing import Dict, List, Optional, Tuple

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
UNITS = json.load(open(os.path.join(ROOT, "mining", "fightsim_units.json")))
DT = 4 / 22.4                 # one bot step
FAST = 1.4                    # "Faster" game speed
BIG = 1.0e6

LIGHT, ARMORED, BIO, MECH, MASSIVE = 1, 2, 3, 4, 7
_TERRAN_INF = {"MARINE", "MARAUDER", "REAPER", "GHOST"}
_TERRAN = {"MARINE", "MARAUDER", "REAPER", "GHOST", "HELLION", "HELLIONTANK",
           "WIDOWMINE", "CYCLONE", "SIEGETANK", "SIEGETANKSIEGED", "THOR",
           "MEDIVAC", "VIKINGFIGHTER", "VIKINGASSAULT", "LIBERATOR",
           "LIBERATORAG", "BANSHEE", "RAVEN", "BATTLECRUISER", "SCV"}
_ZERG = {"ZERGLING", "BANELING", "ROACH", "RAVAGER", "HYDRALISK", "LURKERMP",
         "LURKERMPBURROWED", "INFESTOR", "SWARMHOSTMP", "ULTRALISK", "QUEEN",
         "MUTALISK", "CORRUPTOR", "BROODLORD", "VIPER", "OVERLORD",
         "OVERSEER", "DRONE"}
_PRIORITY = {"BANELING": 3.0, "INFESTOR": 2.5, "HIGHTEMPLAR": 2.5,
             "DISRUPTOR": 2.5, "SIEGETANKSIEGED": 2.2, "SIEGETANK": 1.8,
             "COLOSSUS": 1.8, "WIDOWMINE": 1.8, "RAVAGER": 1.4,
             "IMMORTAL": 1.2, "MEDIVAC": 0.5, "QUEEN": 0.9}
_VALUE_ALIAS = {"SIEGETANKSIEGED": "SIEGETANK", "VIKINGASSAULT":
                "VIKINGFIGHTER", "LIBERATORAG": "LIBERATOR"}


def _value(name: str) -> float:
    from . import gamerec_data as gd
    k = gd.norm(_VALUE_ALIAS.get(name, name))
    return float(gd.value(k)) if gd.known(k) else 0.0


def unit_stats(name: str, up: int) -> dict:
    """One unit type's numbers, in Faster seconds, with level-`up`
    upgrades (0 or 1) applied the way the arena's cheat applies them."""
    u = UNITS[name]
    attrs = set(u["attrs"])
    s = dict(name=name, hp=u["hp"] + u["shield"], armor=u["armor"],
             radius=u["radius"], speed=u["speed"] * FAST, flying=u["flying"],
             light=LIGHT in attrs, armored=ARMORED in attrs, bio=BIO in attrs,
             massive=MASSIVE in attrs, g=None, a=None, splash=None,
             min_range=0.0, bane=False, medic=name == "MEDIVAC",
             stim=False, stim_cost=0.0, conc=False, value=_value(name),
             energy=0.0, prio=_PRIORITY.get(name, 1.0))
    for w in u["weapons"]:
        rec = dict(dmg=w["damage"], attacks=w["attacks"], range=w["range"],
                   cd=w["speed"] / FAST,
                   bonus={b["attr"]: b["bonus"] for b in w["bonus"]})
        if w["type"] in (1, 3) and s["g"] is None:
            s["g"] = dict(rec, bonus=dict(rec["bonus"]))
        if w["type"] in (2, 3) and s["a"] is None:
            s["a"] = dict(rec, bonus=dict(rec["bonus"]))
    if name == "SIEGETANKSIEGED":
        s["splash"] = (0.4687, 0.7812, 1.25)
        s["min_range"] = 2.0
    if name == "BANELING":
        s["bane"] = True
        s["g"] = None
    if name == "MEDIVAC":
        s["energy"] = 50.0
    if up >= 1:
        def bump(w, d, b=None):
            if w is not None:
                w["dmg"] += d
                if b:
                    for k in w["bonus"]:
                        w["bonus"][k] += b
        if name in _TERRAN:
            if name in _TERRAN_INF:
                s["armor"] += 1
                bump(s["g"], 1, 1 if name == "MARAUDER" else 0)
                if s["a"] is not None and s["a"] is not s["g"]:
                    bump(s["a"], 1)
            else:
                s["armor"] += 1
                bump(s["g"], {"SIEGETANK": 2, "SIEGETANKSIEGED": 4,
                              "THOR": 3}.get(name, 1), 1)
                if s["a"] is not None:
                    bump(s["a"], 1)
            if name == "MARINE":
                s["hp"] += 10                       # Combat Shield
            if name in ("MARINE", "MARAUDER"):
                s["stim"] = True
                s["stim_cost"] = 10.0 if name == "MARINE" else 20.0
            if name == "MARAUDER":
                s["conc"] = True
        elif name in _ZERG:
            s["armor"] += 1
            bump(s["g"], 2 if name in ("ROACH", "ULTRALISK") else 1)
            if s["a"] is not None and s["a"] is not s["g"]:
                bump(s["a"], 1)
            if name == "ZERGLING":
                s["speed"] *= 1.6                   # Metabolic Boost
                s["g"]["cd"] /= 1.4                 # Adrenal Glands
            elif name == "ROACH":
                s["speed"] += 0.75 * FAST           # Glial Reconstitution
            elif name == "BANELING":
                s["speed"] += 0.45 * FAST           # Centrifugal Hooks
            elif name == "HYDRALISK":
                s["speed"] += 0.5625 * FAST         # Muscular Augments
                s["g"]["range"] += 1                # Grooved Spines
                s["a"]["range"] += 1
        else:
            s["armor"] += 1
            bump(s["g"], 1, 1)
            if s["a"] is not None and s["a"] is not s["g"]:
                bump(s["a"], 1, 1)
    return s


def _hit(w: Optional[dict], victim: dict) -> float:
    """Damage of one volley of weapon w on the victim."""
    if w is None:
        return 0.0
    d = w["dmg"]
    for attr, b in w["bonus"].items():
        if ((attr == LIGHT and victim["light"]) or
                (attr == ARMORED and victim["armored"]) or
                (attr == BIO and victim["bio"]) or
                (attr == MASSIVE and victim["massive"])):
            d += b
    return w["attacks"] * max(0.5, d - victim["armor"])


def _layout(comp: Dict[str, int], where: Tuple[float, float], facing: float,
            column: bool) -> List[Tuple[str, float, float]]:
    """Where the arena spawns each unit (mining/arena.py _spawn)."""
    order = sorted(comp.items(), key=lambda kv: (
        kv[0].startswith("SIEGETANK"), kv[0] == "MEDIVAC"))
    out, row, j = [], 0, 0
    for name, n in order:
        back = 3.0 if name.startswith("SIEGETANK") else (
            2.0 if name == "MEDIVAC" else 0.0)
        left = n
        r = UNITS[name]["radius"]
        while left > 0:
            k = min(left, 6 if column else 10)
            if column:
                cx, cy = where[0] - facing * 3.5 * j, where[1]
            else:
                cx, cy = where[0] - facing * back, where[1] + (row - 1.5) * 2.2
            side = int(math.ceil(math.sqrt(k)))
            for i in range(k):
                out.append((name, cx + (i % side - (side - 1) / 2) * 2.1 * r,
                            cy + (i // side - (side - 1) / 2) * 2.1 * r))
            left -= k
            row = (row + 1) % 4
            j += 1
    return out


class Sim:
    """B copies of one fight. Side 0 is ours, side 1 theirs."""

    def __init__(self, ours: Dict[str, int], theirs: Dict[str, int], *,
                 posture: str = "meet", up_us: int = 1, up_them: int = 0,
                 ctrl_us: str = "commit", ctrl_them: str = "amove",
                 B: int = 1, device: Optional[str] = None, jitter: float = 0.25,
                 seed: int = 0, dt: float = DT, siege_s: float = 2.7,
                 phase: float = 1.0, amove_repick: int = 1,
                 units: Optional[List[dict]] = None,
                 kite_eff: float = 0.4, mirror: bool = True):
        """`units`, if given, replaces the arena layout with an explicit
        position: a list of dicts with name, side (0 ours / 1 theirs),
        x, y and optionally hp, cd, stim, energy - e.g. the live state
        of a fight in a game. Ours must come first."""
        self.dev = dev = torch.device(device or (
            "cuda" if torch.cuda.is_available() and B >= 64 else "cpu"))
        self.B, self.dt, self.posture, self.siege_s = B, dt, posture, siege_s
        self.amove_repick = amove_repick
        # share of the reload time a kiting unit really spends moving
        # (the rest goes on turning round and winding up the shot).
        # Fitted on the arena, Nov 28 2026: 30 Marines, 10 Marauders, 6
        # Medivacs vs 22 Roaches, 12 Hydralisks with speed upgrades gave
        # -0.07 in the game; the simulator said +0.30 with perfect
        # kiting and -0.07 at 0.7 (and +0.79 against +0.80 without the
        # Zerg upgrades). That fit was on the arena's tidy layout and did
        # not survive: fitted on 88 match-ups replayed from their REAL
        # positions at first contact (`fit`), 0.3-0.5 is best (machine
        # fights: mean error 0.07, against 0.13 at 0 and 0.09 at 1).
        self.kite_eff = kite_eff
        # `mirror`: the machine controller as it really behaves in the
        # game (mining/micro_machine.py), which the first version of
        # this simulator did not copy in three places:
        #   - Marines within 3 of a Baneling run from it and do not shoot;
        #   - a Baneling counts as a short-reach enemy, so units kite it;
        #   - the kite rule compares speeds and reach as the bot sees
        #     them, and it sees an enemy's WITHOUT its upgrades (so a
        #     Marauder kites a Hydralisk whose reach, with Grooved
        #     Spines, equals its own).
        # Found on 45 Marines + 4 Medivacs against 60 Zerglings + 20
        # Banelings, all upgraded (Nov 28 2026): the game gave +0.73,
        # the simulator +0.34, with the Banelings arriving a second
        # early and killing twice the Marines.
        self.mirror = mirror
        g = torch.Generator().manual_seed(seed)
        gap = {"meet": 26.0, "we_attack": 30.0, "column": 26.0,
               "they_attack": 30.0, "waves": 38.0}[posture]
        ours = dict(ours or {})
        if posture == "they_attack" and "SIEGETANK" in ours:
            ours["SIEGETANKSIEGED"] = ours.pop("SIEGETANK")
        if units is not None:
            units = sorted(units, key=lambda u: u["side"])
            lay = [(u["name"], float(u["x"]), float(u["y"])) for u in units]
            n_us = sum(1 for u in units if u["side"] == 0)
            jitter = 0.0 if jitter == 0.25 else jitter
        else:
            lay = (_layout(ours, (-gap / 2, 0.0), +1.0, posture == "column")
                   + _layout(theirs, (gap / 2, 0.0), -1.0, False))
            n_us = sum(ours.values())
        ups = [up_us if i < n_us else up_them for i in range(len(lay))]
        # every unit has two rows of numbers: as it walks, and sieged
        # (the same row twice for everything but a Siege Tank)
        st_m, st_s = [], []
        for (nm, _, _), up in zip(lay, ups):
            if nm in ("SIEGETANK", "SIEGETANKSIEGED"):
                st_m.append(unit_stats("SIEGETANK", up))
                st_s.append(unit_stats("SIEGETANKSIEGED", up))
            else:
                x = unit_stats(nm, up)
                st_m.append(x)
                st_s.append(x)
        N = self.N = len(lay)
        self.names = [nm for nm, _, _ in lay]
        f = lambda key: torch.tensor([float(x[key]) for x in st_m], device=dev)
        b = lambda key: torch.tensor([bool(x[key]) for x in st_m], device=dev)
        self.side = torch.tensor([0] * n_us + [1] * (N - n_us), device=dev)
        self.hp_max, self.radius, self.speed = f("hp"), f("radius"), f("speed")
        # speed as the opponent's bot sees it: no speed upgrades
        self.speed_seen = torch.tensor(
            [float(unit_stats("SIEGETANK" if nm == "SIEGETANKSIEGED" else nm,
                              0)["speed"]) for nm in self.names], device=dev)
        # ... and its reach without range upgrades (Grooved Spines)
        def _rng(nm, up):
            w = unit_stats(nm, up)["g"]
            return float(w["range"]) if w else 0.0
        self.range_up = torch.tensor(
            [_rng(nm, up) - _rng(nm, 0) for (nm, _, _), up in zip(lay, ups)],
            device=dev)
        self.light_bio = torch.tensor(
            [nm in ("MARINE", "REAPER", "GHOST") for nm in self.names],
            device=dev)
        self.value, self.prio = f("value"), f("prio")
        self.flying, self.bio, self.bane = b("flying"), b("bio"), b("bane")
        self.medic, self.conc, self.massive = b("medic"), b("conc"), b("massive")
        self.stimmable, self.stim_cost = b("stim"), f("stim_cost")
        self.tank = torch.tensor([nm in ("SIEGETANK", "SIEGETANKSIEGED")
                                  for nm in self.names], device=dev)
        self.fighter = ~self.medic
        self.ground = ~self.flying
        self.enemy = self.side[:, None] != self.side[None, :]

        def tables(st_a):
            dmg, reach, period = (torch.zeros(N, N), torch.zeros(N, N),
                                  torch.ones(N, N))
            for i, a in enumerate(st_a):
                for j, v in enumerate(st_m):
                    w = a["a"] if v["flying"] else a["g"]
                    if w is not None:
                        dmg[i, j] = _hit(w, v)
                        reach[i, j] = w["range"] + a["radius"] + v["radius"]
                        period[i, j] = w["cd"]
            return dmg.to(dev), reach.to(dev), period.to(dev)
        self.dmg_m, self.reach_m, self.period_m = tables(st_m)
        self.dmg_s, self.reach_s, self.period_s = tables(st_s)
        bane_dmg = torch.zeros(N, N)
        for i, a in enumerate(st_m):
            if not a["bane"]:
                continue
            for j, v in enumerate(st_m):
                if not v["flying"]:
                    bane_dmg[i, j] = max(0.5, 16.0 + 2.0 * ups[i] + (
                        (19.0 + 2.0 * ups[i]) if v["light"] else 0.0)
                        - v["armor"])
        self.bane_dmg = bane_dmg.to(dev)

        def flags(ctrl):
            return dict(stim=ctrl in ("commit", "machine"),
                        focus=ctrl == "machine", kite=ctrl == "machine",
                        dive=ctrl == "machine")
        fu, ft = flags(ctrl_us), flags(ctrl_them)
        pick = lambda k: torch.where(self.side == 0,
                                     torch.tensor(fu[k], device=dev),
                                     torch.tensor(ft[k], device=dev))
        self.p_stim, self.p_focus = pick("stim"), pick("focus")
        self.p_kite, self.p_dive = pick("kite"), pick("dive")
        # state
        xy = torch.tensor([[x, y] for _, x, y in lay])
        pos = xy[None].repeat(B, 1, 1) + jitter * torch.randn(
            B, N, 2, generator=g)
        self.pos = pos.to(dev)
        self.hp = self.hp_max[None].repeat(B, 1)
        self.alive = torch.ones(B, N, dtype=torch.bool, device=dev)
        # Real units do not fire in the same instant: each starts
        # somewhere in its own weapon cycle. (With every timer at zero
        # the whole army fired together, a dozen shots into one target,
        # and Banelings walked through the wasted volleys.)
        own = torch.where(self.dmg_m > 0, self.period_m,
                          torch.zeros_like(self.period_m)).max(dim=1).values
        self.cd = (torch.rand(B, N, generator=g).to(dev) * own[None]
                   * phase)
        self.stim_t = torch.zeros(B, N, device=dev)
        self.slow_t = torch.zeros(B, N, device=dev)
        self.morph = torch.zeros(B, N, device=dev)       # sieging, time left
        self.sg = torch.tensor([nm == "SIEGETANKSIEGED" for nm in self.names],
                               device=dev)[None].repeat(B, 1)
        self.energy = f("energy")[None].repeat(B, 1)
        self.t = 0.0
        self.t_end = torch.full((B,), float("nan"), device=dev)
        self.done = torch.zeros(B, dtype=torch.bool, device=dev)
        self.hold = torch.zeros(B, N, dtype=torch.bool, device=dev)
        if posture == "we_attack":
            self.hold[:, self.side == 1] = True
        elif posture in ("they_attack", "waves"):
            self.hold[:, self.side == 0] = True
        self.release = torch.zeros(N, device=dev)
        if posture == "waves":
            idx = sorted((i for i in range(N) if i >= n_us),
                         key=lambda i: self.names[i])
            for k, i in enumerate(idx):
                self.release[i] = 14.0 * (k % 3)
        if units is not None:                      # a live position
            def col(key, default):
                return torch.tensor([float(u.get(key, default[i]))
                                     for i, u in enumerate(units)], device=dev)
            self.hp = torch.minimum(col("hp", self.hp_max.tolist()),
                                    self.hp_max)[None].repeat(B, 1)
            if any("cd" in u for u in units):
                self.cd = col("cd", [0.0] * N)[None].repeat(B, 1)
            self.stim_t = col("stim", [0.0] * N)[None].repeat(B, 1)
            self.energy = col("energy", self.energy[0].tolist())[
                None].repeat(B, 1)
        self.home = self.pos.clone()
        self.plan = None
        # groups a plan moves: 0 ground fighters, 1 Siege Tanks, 2 air
        # fighters (ours only; Medivacs follow the infantry by themselves)
        grp = []
        for i, nm in enumerate(self.names):
            if i >= n_us or nm == "MEDIVAC":
                grp.append(-1)
            elif nm in ("SIEGETANK", "SIEGETANKSIEGED"):
                grp.append(1)
            elif UNITS[nm]["flying"]:
                grp.append(2)
            else:
                grp.append(0)
        self.grp = torch.tensor(grp, device=dev)
        self.v0 = [float(self.value[self.side == s].sum()) for s in (0, 1)]
        self._eye = torch.eye(N, dtype=torch.bool, device=dev)
        self._ar = torch.arange(N, device=dev)[None]

    # ── one step for all B fights ────────────────────────────────────
    def step(self) -> None:
        dt, N, B, dev = self.dt, self.N, self.B, self.dev
        pos, alive, sg = self.pos, self.alive, self.sg
        diff = pos[:, :, None, :] - pos[:, None, :, :]        # i - j
        D = diff.norm(dim=-1)
        both = alive[:, :, None] & alive[:, None, :]
        sg3 = sg[:, :, None]
        dmg = torch.where(sg3, self.dmg_s[None], self.dmg_m[None])
        reach = torch.where(sg3, self.reach_s[None], self.reach_m[None])
        period = torch.where(sg3, self.period_s[None], self.period_m[None])
        acting = alive & (self.morph <= 0)
        valid = self.enemy[None] & (dmg > 0) & both
        # what a unit walks toward: the nearest enemy it can hit - for a
        # Baneling, which has no weapon, the nearest enemy on the ground
        seek = valid | (self.enemy[None] & both & self.bane[None, :, None]
                        & self.ground[None, None, :])
        Dv = torch.where(seek, D, torch.full_like(D, BIG))
        dmin, near = Dv.min(dim=2)                 # nearest it can hit
        has = dmin < BIG / 2
        edge = D - self.radius[None, None, :]      # to the target's edge
        min_r = torch.where(sg, 2.0, 0.0)
        inreach = valid & (D <= reach + 0.05) & (edge >= min_r[:, :, None])
        # ── Siege Tanks set up: two ground targets in 12.5, none on top
        if bool(self.tank.any()):
            foe_g = (self.enemy[None] & both & self.ground[None, None, :])
            cnt = (foe_g & (D <= 12.5)).sum(dim=2)
            close = (foe_g & (D <= 4.0)).any(dim=2)
            start = (self.tank[None] & acting & ~sg & (cnt >= 2) & ~close)
            self.morph = torch.where(start, torch.full_like(self.morph,
                                                            self.siege_s),
                                     self.morph)
            acting = acting & ~start
        # ── which target ────────────────────────────────────────────
        Di = torch.where(inreach, D, torch.full_like(D, BIG))
        dmin_i, near_i = Di.min(dim=2)
        tgt = torch.where(dmin_i < BIG / 2, near_i, near)
        # score of every target in reach: for attack-move the nearer the
        # better; for the machine controller, the share of its remaining
        # life the shot removes, a bonus for the kill, its priority
        score = 1.0 / (1.0 + D)
        focus_u = self.p_focus[None] & acting
        if bool(self.p_focus.any()):
            hpj = self.hp[:, None, :].clamp(min=1.0)
            fs = (dmg / hpj).clamp(max=1.0) + 0.5 * (dmg >= hpj)
            fs = fs * self.prio[None, None, :] * (0.6 + 0.4 * dmg / 20.0)
            score = torch.where(focus_u[:, :, None], fs, score)
        score = torch.where(inreach, score, torch.full_like(score, -1.0))
        best_s, best = score.max(dim=2)
        pick = acting & (best_s > 0)
        tgt = torch.where(pick & focus_u, best, tgt)
        ready = acting & (self.cd <= 0)
        # Shots already enough to kill a target are sent elsewhere: twice
        # for the machine controller, `amove_repick` times for attack-
        # move (the game resolves hits one after another, so even plain
        # attack-move wastes few).
        rounds = max(2 if bool(self.p_focus.any()) else 0, self.amove_repick)
        if rounds:
            for it in range(rounds):
                may = pick & ready & (focus_u if it >= self.amove_repick
                                      else torch.ones_like(pick))
                sel = torch.zeros(B, N, N, device=dev)
                sel.scatter_(2, tgt[:, :, None], 1.0)
                plan = sel * dmg * (ready & pick)[:, :, None]
                before = plan.cumsum(dim=1) - plan
                mine = before.gather(2, tgt[:, :, None]).squeeze(2)
                wasted = may & (mine >= self.hp.gather(1, tgt))
                dead = plan.sum(dim=1) >= self.hp
                s2 = torch.where(dead[:, None, :],
                                 torch.full_like(score, -1.0), score)
                b2s, b2 = s2.max(dim=2)
                tgt = torch.where(wasted & (b2s > 0), b2, tgt)
        t3 = tgt[:, :, None]
        d_t = D.gather(2, t3).squeeze(2)
        r_t = reach.gather(2, t3).squeeze(2)
        ok_t = inreach.gather(2, t3).squeeze(2)
        # ── the plan: where each group should be now ────────────────
        # A unit fights by reflex only while it is within its group's
        # leash of its place in the plan and an enemy is close; otherwise
        # it walks to its place - and a walking unit does not shoot.
        follow = torch.zeros_like(alive)
        mv_plan = None
        if self.plan is not None:
            wp, leash, H, t0, c0, off, on, sq = self.plan
            K = wp.shape[2]
            a = min(max((self.t - t0) / H * K, 0.0), K - 1e-6)
            k0 = int(a)
            pts = torch.cat([torch.zeros_like(wp[:, :, :1]), wp], dim=2)
            disp = pts[:, :, k0] + (a - k0) * (pts[:, :, k0 + 1]
                                               - pts[:, :, k0])
            gi = self.grp.clamp(min=0)
            goal = (c0 + disp)[:, gi] + sq[:, gi][:, :, None] * off
            to = goal - pos
            tether = to.norm(dim=-1)
            r_near = reach.gather(2, near[:, :, None]).squeeze(2)
            engage = has & (dmin <= r_near + 4.0) & (tether <= leash[:, gi])
            follow = (self.grp >= 0)[None] & alive & ~engage & on[:, None]
            mv_plan = to / tether.clamp(min=1e-3)[:, :, None]
            walking = follow & (tether > 0.4)
        else:
            walking = follow
        # ── Stim ────────────────────────────────────────────────────
        cost = self.stim_cost[None]
        do_stim = (self.p_stim[None] & self.stimmable[None] & alive & has
                   & (self.stim_t <= 0) & (d_t <= r_t + 2.0)
                   & (self.hp > 2.0 * cost))
        self.hp = self.hp - cost * do_stim
        self.stim_t = torch.where(do_stim, torch.full_like(self.stim_t, 11.0),
                                  self.stim_t)
        stimmed = self.stim_t > 0
        # ── fire ────────────────────────────────────────────────────
        # ── Marines run from a Baneling about to reach them ─────────
        split = None
        if self.mirror and bool(self.bane.any()) and bool(self.p_kite.any()):
            bfoe = self.enemy[None] & both & self.bane[None, None, :]
            db, jb = torch.where(bfoe, D, torch.full_like(D, BIG)).min(dim=2)
            split = (self.p_kite[None] & self.light_bio[None] & alive
                     & (db < 3.0) & ~walking)
            away = pos - pos.gather(1, jb[:, :, None].expand(B, N, 2))
            away = away / away.norm(dim=-1, keepdim=True).clamp(min=1e-3)
        fire = (acting & has & ok_t & (self.cd <= 0) & ~self.bane[None]
                & ~walking)
        if split is not None:
            fire = fire & ~split
        sel = torch.zeros(B, N, N, device=dev)
        sel.scatter_(2, t3, 1.0)
        shot = sel * dmg * fire[:, :, None]
        sp = fire & sg
        if bool(sp.any()):
            # shells: everything on the ground near the target, both sides
            Dt = D.gather(1, t3.expand(B, N, N))
            ring = torch.where(Dt <= 0.4687, 1.0, torch.where(
                Dt <= 0.7812, 0.5, torch.where(Dt <= 1.25, 0.25, 0.0)))
            wide = (ring * self.dmg_s_any()[None] * self.ground[None, None, :]
                    * alive[:, None, :] * ~self._eye[None])
            shot = torch.where(sp[:, :, None], wide, shot)
        dmg_in = shot.sum(dim=1)
        conc_hit = (sel * (fire & self.conc[None])[:, :, None]).sum(dim=1) > 0
        self.slow_t = torch.where(conc_hit & ~self.massive[None],
                                  torch.full_like(self.slow_t, 1.07),
                                  self.slow_t)
        # ── Banelings ───────────────────────────────────────────────
        if bool(self.bane.any()):
            touch = (self.enemy[None] & both & self.ground[None, None, :]
                     & (D <= self.radius[None, :, None]
                        + self.radius[None, None, :] + 0.3))
            boom = alive & self.bane[None] & touch.any(dim=2)
            near_b = (self.enemy[None] & alive[:, None, :]
                      & self.ground[None, None, :] & (edge <= 2.2))
            dmg_in = dmg_in + (boom[:, :, None] * near_b
                               * self.bane_dmg[None]).sum(dim=1)
            alive = alive & ~boom
        # weapon timers
        per = period.gather(2, t3).squeeze(2) / torch.where(stimmed, 1.5, 1.0)
        self.cd = torch.where(fire, self.cd.clamp(min=-dt) + per,
                              self.cd - dt)
        # ── Medivacs heal ───────────────────────────────────────────
        if bool(self.medic.any()):
            frac = self.hp / self.hp_max[None]
            can = (~self.enemy[None] & both & self.bio[None, None, :]
                   & (D <= 4.0 + self.radius[None, :, None]
                      + self.radius[None, None, :])
                   & (frac[:, None, :] < 0.999)
                   & (self.medic[None] & (self.energy > 1.0))[:, :, None])
            fr = torch.where(can, frac[:, None, :].expand(B, N, N),
                             torch.full_like(D, 9.0))
            fmin, patient = fr.min(dim=2)
            amount = 12.6 * dt * (fmin < 8.0)
            healed = torch.zeros_like(self.hp)
            healed.scatter_add_(1, patient, amount)
            self.energy = (self.energy - amount / 3.0
                           + 0.7875 * dt).clamp(0.0, 200.0)
            self.hp = torch.minimum(self.hp + healed, self.hp_max[None])
        # ── damage lands ────────────────────────────────────────────
        self.hp = self.hp - dmg_in
        alive = alive & (self.hp > 0)
        # ── movement ────────────────────────────────────────────────
        spd = (self.speed[None] * torch.where(stimmed, 1.5, 1.0)
               * torch.where(self.slow_t > 0, 0.5, 1.0))
        n3 = near[:, :, None]
        to_near = -diff.gather(2, n3[..., None].expand(B, N, 1, 2)).squeeze(2)
        unit = to_near / dmin.clamp(min=1e-3)[:, :, None]
        r_n = reach.gather(2, n3).squeeze(2)
        stepv = torch.minimum((dmin - r_n + 0.15).clamp(min=0.0), spd * dt)
        move = unit * stepv[:, :, None]
        reloading = self.cd > dt
        # kite: the nearest has the shorter reach on me and is no faster
        reach_T = reach.transpose(1, 2)            # [b, i, j] = j's on i
        rev = reach_T.gather(2, n3).squeeze(2)
        rev_ok = (dmg.transpose(1, 2) > 0).gather(2, n3).squeeze(2)
        spd_n = spd.gather(1, near)
        if self.mirror:
            seen = (self.speed_seen[None] * torch.where(stimmed, 1.5, 1.0)
                    * torch.where(self.slow_t > 0, 0.5, 1.0))
            spd_n = seen.gather(1, near)
            rev = rev - self.range_up[near] * (rev > 0)
            nb = self.bane[near]                   # nearest is a Baneling
            rev = torch.where(nb, 0.25 + self.radius[None]
                              + self.radius[near], rev)
            rev_ok = rev_ok | nb
        kite = (self.p_kite[None] & reloading & has & rev_ok
                & (r_n > rev + 0.75) & (dmin < r_n - 0.4)
                & (spd >= 0.95 * spd_n))
        full = (spd * dt)[:, :, None]
        move = torch.where(kite[:, :, None], -unit * full * self.kite_eff,
                           move)
        # dive: in under a sieged tank's gun
        dive = (self.p_dive[None] & reloading & has & self.ground[None]
                & sg.gather(1, near)
                & (dmin > self.radius[None] + self.radius[near] + 0.6))
        move = torch.where(dive[:, :, None], unit * full, move)
        if split is not None:
            move = torch.where(split[:, :, None], away * full, move)
        if mv_plan is not None:
            stepp = torch.minimum(tether, spd * dt)[:, :, None]
            move = torch.where(follow[:, :, None], mv_plan * stepp, move)
        # Medivacs: stay with their own infantry, a little behind it
        if bool(self.medic.any()):
            for s in (0, 1):
                grp = alive & (self.side == s)[None] & self.fighter[None]
                c = (pos * grp[:, :, None]).sum(dim=1) / grp.sum(
                    dim=1, keepdim=True).clamp(min=1)
                foe = alive & (self.side != s)[None]
                cf = (pos * foe[:, :, None]).sum(dim=1) / foe.sum(
                    dim=1, keepdim=True).clamp(min=1)
                away = c - cf
                away = away / away.norm(dim=1, keepdim=True).clamp(min=1e-3)
                to = (c + 2.5 * away)[:, None, :] - pos
                dist = to.norm(dim=-1).clamp(min=1e-3)
                mv = to / dist[:, :, None] * torch.minimum(
                    dist, spd * dt)[:, :, None]
                m = (self.medic & (self.side == s))[None, :, None]
                move = torch.where(m, mv, move)
        # a side that is standing starts when the fight reaches it
        contact = (dmin <= 16.0) & has
        side_contact = torch.stack(
            [(contact & (self.side == s)[None]).any(dim=1) for s in (0, 1)],
            dim=1)
        self.hold = self.hold & ~side_contact[:, self.side]
        still = self.hold
        if self.posture == "waves":
            # we go home when nothing is near; they wait for their wave
            far = ~((dmin <= 18.0) & has)
            back = self.home - pos
            bd = back.norm(dim=-1).clamp(min=1e-3)
            homev = back / bd[:, :, None] * torch.minimum(
                bd, spd * dt)[:, :, None]
            ours = (self.side == 0)[None] & far & self.fighter[None]
            move = torch.where(ours[:, :, None], homev, move)
            still = ((self.side == 1) & (self.release > self.t))[None].expand(
                B, N)
            has_or_home = has | ours | follow
        else:
            has_or_home = has | follow
        still = (still | sg | (self.morph > 0) | (self.speed <= 0)[None]
                 | ~alive | (~has_or_home & ~self.medic[None]))
        move = torch.where(still[:, :, None], torch.zeros_like(move), move)
        pos = pos + move
        # push overlapping ground units apart (one pass)
        gnd = alive & self.ground[None]
        pair = gnd[:, :, None] & gnd[:, None, :] & ~self._eye[None]
        want = 0.85 * (self.radius[None, :, None] + self.radius[None, None, :])
        d2 = pos[:, :, None, :] - pos[:, None, :, :]
        dd = d2.norm(dim=-1).clamp(min=1e-3)
        over = (want - dd).clamp(min=0.0) * pair
        push = (d2 / dd[..., None] * (0.5 * over)[..., None]).sum(dim=2)
        fixed = sg | (self.morph > 0)
        push = torch.where(fixed[:, :, None], torch.zeros_like(push), push)
        self.pos = pos + push
        self.alive = alive
        self.stim_t = self.stim_t - dt
        self.slow_t = self.slow_t - dt
        was = self.morph > 0
        self.morph = self.morph - dt
        self.sg = sg | (was & (self.morph <= 0))
        self.t += dt
        left = [(alive & (self.side == s)[None] & self.fighter[None]
                 ).any(dim=1) for s in (0, 1)]
        over_now = ~(left[0] & left[1])
        newly = over_now & ~self.done
        self.t_end = torch.where(newly, torch.full_like(self.t_end, self.t),
                                 self.t_end)
        self.done = self.done | over_now

    N_GROUPS = 3

    def set_plan(self, wp: torch.Tensor, leash: torch.Tensor,
                 horizon: float, on: Optional[torch.Tensor] = None,
                 squeeze: Optional[torch.Tensor] = None) -> None:
        """wp (B, 3, K, 2): where each group's centre should be, as a
        displacement from where it is now, at K evenly spaced times up
        to `horizon` seconds. leash (B, 3): how far from its place a
        unit may go to fight. squeeze (B, 3): a unit's place is the
        group's centre plus squeeze x its offset from the centre now
        (1 = keep the formation, 0.3 = gather)."""
        G = self.N_GROUPS
        c0 = torch.zeros(self.B, G, 2, device=self.dev)
        for g in range(G):
            m = (self.alive & (self.grp == g)[None])
            c0[:, g] = (self.pos * m[:, :, None]).sum(dim=1) / m.sum(
                dim=1, keepdim=True).clamp(min=1)
        off = self.pos - c0[:, self.grp.clamp(min=0)]
        if on is None:                      # which copies follow a plan
            on = torch.ones(self.B, dtype=torch.bool)
        if squeeze is None:
            squeeze = torch.ones(self.B, G)
        self.plan = (wp.to(self.dev), leash.to(self.dev), float(horizon),
                     self.t, c0, off, on.to(self.dev), squeeze.to(self.dev))

    def soft_margin(self) -> torch.Tensor:
        """Margin that also credits damage done to units still alive:
        value x remaining health, both sides, over our starting value."""
        frac = (self.hp / self.hp_max[None]).clamp(0.0, 1.0) * self.alive
        v = [(self.value[None] * frac * (self.side == s)[None]).sum(dim=1)
             for s in (0, 1)]
        if not hasattr(self, "_soft0"):
            return torch.zeros(self.B, device=self.dev)
        return ((self._soft0[1] - v[1]) - (self._soft0[0] - v[0])) / \
            self._soft0[0].clamp(min=1.0)

    def mark(self) -> None:
        """Remember the position now as the zero of soft_margin."""
        frac = (self.hp / self.hp_max[None]).clamp(0.0, 1.0) * self.alive
        self._soft0 = [(self.value[None] * frac * (self.side == s)[None]
                        ).sum(dim=1) for s in (0, 1)]

    _STATE = ("pos", "hp", "alive", "cd", "stim_t", "slow_t", "morph", "sg",
              "energy", "hold", "home")

    def fork(self, b: int, B: int, jitter: float = 0.0,
             seed: int = 0) -> "Sim":
        """B copies of fight number b as it stands now (for look-ahead)."""
        import copy
        f = copy.copy(self)
        for k in self._STATE:
            x = getattr(self, k)[b:b + 1]
            setattr(f, k, x.repeat(B, *([1] * (x.dim() - 1))).clone())
        if jitter > 0:
            g = torch.Generator().manual_seed(seed)
            f.pos = f.pos + jitter * torch.randn(
                B, self.N, 2, generator=g).to(self.dev)
        f.B = B
        f.done = torch.zeros(B, dtype=torch.bool, device=self.dev)
        f.t_end = torch.full((B,), float("nan"), device=self.dev)
        f.plan = None
        for k in ("_soft0",):
            if hasattr(f, k):
                delattr(f, k)
        return f

    def advance(self, seconds: float) -> None:
        for _ in range(int(round(seconds / self.dt))):
            self.step()

    def dmg_s_any(self) -> torch.Tensor:
        """A sieged tank's shell on any ground unit near its target,
        friend or foe (N, N)."""
        if not hasattr(self, "_any"):
            self._any = self.dmg_s.clone()
            st = [unit_stats("SIEGETANKSIEGED" if nm in (
                "SIEGETANK", "SIEGETANKSIEGED") else nm, 0)
                for nm in self.names]
            for i in range(self.N):
                if not bool(self.tank[i]):
                    continue
                for j in range(self.N):
                    if self._any[i, j] <= 0 and not st[j]["flying"]:
                        self._any[i, j] = _hit(st[i]["g"], st[j])
        return self._any

    def run(self, t_max: float = 120.0) -> dict:
        steps = int(t_max / self.dt)
        for k in range(steps):
            self.step()
            if k % 8 == 7 and bool(self.done.all()):
                break
        v = [(self.value[None] * self.alive * (self.side == s)[None]
              ).sum(dim=1) for s in (0, 1)]
        margin = ((self.v0[1] - v[1]) - (self.v0[0] - v[0])) / max(
            1.0, self.v0[0])
        fa = [(self.alive & (self.side == s)[None] & self.fighter[None]
               ).any(dim=1) for s in (0, 1)]
        win = torch.where(fa[0] & ~fa[1], 1, torch.where(
            fa[1] & ~fa[0], -1, 0))
        return dict(margin=margin, win=win, v_us=v[0], v_them=v[1],
                    t=torch.nan_to_num(self.t_end, nan=self.t))


def simulate(ours, theirs, B=16, **kw) -> dict:
    s = Sim(ours, theirs, B=B, **kw)
    r = s.run(170.0 if kw.get("posture") == "waves" else 120.0)
    return dict(margin=float(r["margin"].mean()),
                margin_sd=float(r["margin"].std()) if B > 1 else 0.0,
                won=float((r["win"] == 1).float().mean()),
                t=float(r["t"].mean()))


# ── against the arena ─────────────────────────────────────────────────

def check(tags: List[str], B: int = 12) -> None:
    rows = []
    for tag in tags:
        p = os.path.join(ROOT, "mining", "arena_results", tag, "trials.jsonl")
        rows += [json.loads(l) for l in open(p)]
    cells: Dict[tuple, list] = {}
    for r in rows:
        if r["control"] not in ("amove", "commit", "machine"):
            continue
        if r["posture"] not in ("meet", "we_attack", "they_attack",
                                "column", "waves"):
            continue
        k = (json.dumps(r["start_us"], sort_keys=True),
             json.dumps(r["start_them"], sort_keys=True), r["posture"],
             r["control"], r["up_us"], r["up_them"])
        cells.setdefault(k, []).append(r)
    out = []
    t0 = _time.time()
    for k, rs in cells.items():
        ours, theirs = json.loads(k[0]), json.loads(k[1])
        # the arena records sieged tanks as tanks; put the posture back
        if k[2] == "we_attack" and "SIEGETANK" in theirs and any(
                "sieged" in r["them_key"] for r in rs):
            theirs["SIEGETANKSIEGED"] = theirs.pop("SIEGETANK")
        if any(n not in UNITS for n in list(ours) + list(theirs)):
            continue
        try:
            s = simulate(ours, theirs, B=B, posture=k[2], ctrl_us=k[3],
                         up_us=k[4], up_them=k[5],
                         device="cuda" if torch.cuda.is_available() else "cpu")
        except Exception as e:
            print("sim failed", k[2:], type(e).__name__, e)
            continue
        m = [r["margin"] for r in rs]
        out.append(dict(posture=k[2], control=k[3], up_them=k[5],
                        arena=sum(m) / len(m),
                        arena_won=sum(r["winner"] == "us" for r in rs) / len(rs),
                        arena_t=sum(r["t"] for r in rs) / len(rs),
                        sim=s["margin"], sim_won=s["won"], sim_t=s["t"],
                        ours=ours, theirs=theirs, n=len(rs)))
    print(f"{len(out)} distinct fights from {len(rows)} arena trials, "
          f"simulated {B}x each in {_time.time() - t0:.1f} s")

    def stats(sel, label):
        if len(sel) < 3:
            return
        a = [o["arena"] for o in sel]
        s = [o["sim"] for o in sel]
        ma, ms = sum(a) / len(a), sum(s) / len(s)
        cov = sum((x - ma) * (y - ms) for x, y in zip(a, s))
        va = sum((x - ma) ** 2 for x in a)
        vs = sum((y - ms) ** 2 for y in s)
        r = cov / math.sqrt(va * vs) if va > 0 and vs > 0 else float("nan")
        mae = sum(abs(x - y) for x, y in zip(a, s)) / len(a)
        agree = sum((o["arena_won"] >= 0.5) == (o["sim_won"] >= 0.5)
                    for o in sel) / len(sel)
        print(f"  {label:28s} n={len(sel):3d}  arena {ma:+.2f}  sim {ms:+.2f}  "
              f"corr {r:5.2f}  mean abs error {mae:.2f}  "
              f"same winner {agree:4.0%}  time arena "
              f"{sum(o['arena_t'] for o in sel) / len(sel):4.0f}s sim "
              f"{sum(o['sim_t'] for o in sel) / len(sel):4.0f}s")

    stats(out, "all")
    for c in ("amove", "commit", "machine"):
        stats([o for o in out if o["control"] == c], "control " + c)
    for p in ("meet", "column", "we_attack", "they_attack", "waves"):
        stats([o for o in out if o["posture"] == p], "posture " + p)
    stats([o for o in out if o["up_them"]], "upgraded enemy")
    worst = sorted(out, key=lambda o: -abs(o["arena"] - o["sim"]))[:10]
    print("\n  largest disagreements (arena margin, simulated margin):")
    for o in worst:
        us = ", ".join(f"{v} {k.title()}" for k, v in o["ours"].items())
        th = ", ".join(f"{v} {k.title()}" for k, v in o["theirs"].items())
        print(f"    {o['arena']:+.2f} {o['sim']:+.2f}  {o['posture']:11s} "
              f"{o['control']:7s} up_them={o['up_them']}  {us}  vs  {th}")
    json.dump(out, open(os.path.join(ROOT, "mining", "arena_results",
                                     "_fightsim_check.json"), "w"), indent=1)


def fit(tags: List[str], B: int = 48) -> None:
    """Replay arena fights from the REAL position at first contact and
    see which value of each simulator parameter matches the game best.
    (Fitting on the arena's tidy starting layout gave kite_eff 0.7; from
    a real position the same fight needs about 0.)"""
    rows = []
    for tag in tags:
        p = os.path.join(ROOT, "mining", "arena_results", tag, "trials.jsonl")
        rows += [json.loads(l) for l in open(p)]
    rows = [r for r in rows if r.get("contact", {}).get("units")
            and r["control"] in ("amove", "commit", "machine")
            and r["posture"] != "waves"]
    cells: Dict[tuple, list] = {}
    for r in rows:
        k = (r["key"], r["them_key"], r["posture"], r["control"],
             r["up_us"], r["up_them"])
        cells.setdefault(k, []).append(r)
    print(f"{len(rows)} fights with a recorded position, "
          f"{len(cells)} distinct match-ups")
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    grid = (0.0, 0.15, 0.3, 0.5, 0.7, 1.0)
    res = {ke: [] for ke in grid}
    for k, rs in cells.items():
        arena = sum(r["margin"] for r in rs) / len(rs)
        for ke in grid:
            ms = []
            for r in rs[:3]:
                un = [u for u in r["contact"]["units"] if u["name"] in UNITS]
                base = Sim(None, None, units=un, up_us=k[4], up_them=k[5],
                           ctrl_us=k[3], B=1, device=dev, kite_eff=ke)
                f = base.fork(0, B, jitter=0.15, seed=5)
                # what had already been lost before contact is in the
                # arena's margin too, so count from the full armies
                out = f.run(90.0)
                v0u = sum(_value(n) * c for n, c in r["start_us"].items())
                v0t = sum(_value(n) * c for n, c in r["start_them"].items())
                m = ((v0t - out["v_them"]) - (v0u - out["v_us"])) / max(1, v0u)
                ms.append(float(m.mean()))
            res[ke].append((k, arena, sum(ms) / len(ms)))
    print(f"\n  {'kite_eff':>8s} {'all':>18s} {'machine':>18s} "
          f"{'machine, upgraded enemy':>26s} {'commit/amove':>18s}")

    def mae(sel):
        return (sum(abs(a - s) for _, a, s in sel) / len(sel), len(sel)) \
            if sel else (float("nan"), 0)
    for ke in grid:
        allr = res[ke]
        parts = [allr, [x for x in allr if x[0][3] == "machine"],
                 [x for x in allr if x[0][3] == "machine" and x[0][5]],
                 [x for x in allr if x[0][3] != "machine"]]
        print(f"  {ke:8.2f} " + " ".join(
            f"{mae(p_)[0]:10.3f} (n={mae(p_)[1]:3d})" for p_ in parts))
    json.dump({str(ke): [(list(k), a, s_) for k, a, s_ in v]
               for ke, v in res.items()},
              open(os.path.join(ROOT, "mining", "arena_results",
                                "_fightsim_fit.json"), "w"))


def _parse(s: str) -> Dict[str, int]:
    out = {}
    for part in s.split(","):
        n, c = part.split(":")
        out[n.strip().upper()] = int(c)
    return out


if __name__ == "__main__":
    a = sys.argv[1:]
    cmd = a[0] if a else "speed"

    def opt(name, default):
        return a[a.index(name) + 1] if name in a else default

    if cmd == "fight":
        r = simulate(_parse(a[1]), _parse(a[2]), B=int(opt("--B", "16")),
                     posture=opt("--posture", "meet"),
                     ctrl_us=opt("--us", "commit"),
                     ctrl_them=opt("--them", "amove"),
                     up_us=int(opt("--up", "1")),
                     up_them=int(opt("--up-them", "0")))
        print(r)
    elif cmd == "fit":
        fit(a[1:])
    elif cmd == "check":
        check(a[1:] if len(a) > 1 else ["control"], B=64)
    elif cmd == "speed":
        ours = {"MARINE": 30, "MARAUDER": 10, "MEDIVAC": 6}
        theirs = {"ROACH": 15, "BANELING": 11, "ZERGLING": 10, "HYDRALISK": 7}
        for dev, B in (("cpu", 1), ("cpu", 64), ("cuda", 64), ("cuda", 1024),
                       ("cuda", 4096)):
            if dev == "cuda" and not torch.cuda.is_available():
                continue
            s = Sim(ours, theirs, B=B, device=dev, ctrl_us="machine")
            t0 = _time.time()
            r = s.run(40.0)
            if dev == "cuda":
                torch.cuda.synchronize()
            el = _time.time() - t0
            print(f"{dev:5s} B={B:5d}: {el:6.2f} s for 40 s of fighting -> "
                  f"{B / el:8.0f} fights/s   margin {float(r['margin'].mean()):+.2f}")
