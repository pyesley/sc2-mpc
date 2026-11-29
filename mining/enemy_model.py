"""enemy_model — a running estimate of what the enemy has built.

The bot remembers what it has seen (observation_log) but never projects
forward. This module does: PREDICT from a prior fitted on finished games
(the replay holds the truth about the enemy), CORRECT whenever enemy
units are seen or killed, and SCORE the estimate against the replay.

Offline only for now: nothing here is imported by the bot.

    python -m mining.enemy_model build RUN [RUN ...]   # truth + sightings per game
    python -m mining.enemy_model score [RUN ...]       # error tables (all built runs)
    python -m mining.enemy_model fit   [RUN ...]       # learn the correction, save it, score it
    python -m mining.enemy_model tune  [RUN ...]       # grid-search the hand-made correction
    python -m mining.enemy_model show RUN gNNN         # one game, minute by minute

What is estimated, per (difficulty level, enemy race):
    army value and its make-up by unit type, workers, income, bases,
    upgrade levels, which buildings exist.

PREDICT   prior curves over game time, from the truth of other games:
          median value of army ever made, workers, income, bases, share
          of each unit type, P(building exists), expected upgrade levels.
CORRECT   one number per game, s = ln(this enemy's army output / the
          prior's). The estimate is  exp(s) * made(t) - value we killed.
          Seeing more than that raises s at once; a fresh fight that
          shows clearly less lowers it slowly (we never see everything).
          Unit types seen prove their buildings (a Colossus proves a
          Robotics Bay).

Offline the sightings come from the game log, which is coarser than what
the live bot sees: enemy units in logged fights (tags), the snapshot's
highest-count-per-type, and enemy deaths. Scans and scouting sightings
outside fights are not in the log, so live use should do better.
"""

from __future__ import annotations

import glob
import json
import math
import os
import sys
from collections import defaultdict
from statistics import median
from typing import Dict, List, Optional

import numpy as np

from . import gamerec_data as D

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(ROOT, "records", "_enemy")
STEP = 30.0
TMAX = 1800.0
GRID = np.arange(0.0, TMAX + 1, STEP)
WORKERS = {"SCV", "PROBE", "DRONE"}

# unit type -> buildings its existence proves
REQ = {
    "MARAUDER": ["BARRACKS"], "REAPER": ["BARRACKS"], "GHOST": ["BARRACKS", "GHOSTACADEMY"],
    "HELLION": ["FACTORY"], "HELLIONTANK": ["FACTORY", "ARMORY"], "WIDOWMINE": ["FACTORY"],
    "CYCLONE": ["FACTORY"], "SIEGETANK": ["FACTORY"], "THOR": ["FACTORY", "ARMORY"],
    "VIKINGFIGHTER": ["STARPORT"], "MEDIVAC": ["STARPORT"], "LIBERATOR": ["STARPORT"],
    "RAVEN": ["STARPORT"], "BANSHEE": ["STARPORT"], "BATTLECRUISER": ["STARPORT", "FUSIONCORE"],
    "STALKER": ["CYBERNETICSCORE"], "SENTRY": ["CYBERNETICSCORE"], "ADEPT": ["CYBERNETICSCORE"],
    "HIGHTEMPLAR": ["TEMPLARARCHIVE", "TWILIGHTCOUNCIL"], "ARCHON": ["TWILIGHTCOUNCIL"],
    "DARKTEMPLAR": ["DARKSHRINE", "TWILIGHTCOUNCIL"],
    "IMMORTAL": ["ROBOTICSFACILITY"], "OBSERVER": ["ROBOTICSFACILITY"], "WARPPRISM": ["ROBOTICSFACILITY"],
    "COLOSSUS": ["ROBOTICSFACILITY", "ROBOTICSBAY"], "DISRUPTOR": ["ROBOTICSFACILITY", "ROBOTICSBAY"],
    "PHOENIX": ["STARGATE"], "VOIDRAY": ["STARGATE"], "ORACLE": ["STARGATE"],
    "CARRIER": ["STARGATE", "FLEETBEACON"], "TEMPEST": ["STARGATE", "FLEETBEACON"],
    "ROACH": ["ROACHWARREN"], "RAVAGER": ["ROACHWARREN"], "BANELING": ["BANELINGNEST"],
    "HYDRALISK": ["HYDRALISKDEN", "LAIR"], "LURKERMP": ["LURKERDENMP", "HYDRALISKDEN", "LAIR"],
    "MUTALISK": ["SPIRE", "LAIR"], "CORRUPTOR": ["SPIRE", "LAIR"], "INFESTOR": ["INFESTATIONPIT", "LAIR"],
    "SWARMHOSTMP": ["INFESTATIONPIT", "LAIR"], "ULTRALISK": ["ULTRALISKCAVERN", "HIVE"],
    "BROODLORD": ["GREATERSPIRE", "HIVE"], "VIPER": ["HIVE"],
}

# correction parameters (see EnemyModel.update); `tune` prints better ones
# tau: seconds over which a correction fades back to the prior (an early
#      surprise is mostly timing, not a lasting factor);
# kappa: enemy army losses per unit of value we know we killed (some
#      deaths are not credited to us).
PARAMS = dict(c_up=1.3, c_dn=2.5, g_dn=0.15, k_min=1500.0, window=120.0, fresh=30.0,
              tau=120.0, kappa=1.2)


# ── per-game data: truth from the replay, sightings from the log ─────────

def _gids(run: str) -> List[str]:
    return sorted(os.path.basename(p)[:-6] for p in
                  glob.glob(os.path.join(ROOT, "event_logs", run, "g*.jsonl")))


def build_game(args) -> Optional[dict]:
    run, gid = args
    from . import gamerec_build as B
    from . import gamerec_replay as R
    try:
        log, rp = B.paths(run, gid)
        if not rp:
            return None
        rep = R.read_replay(rp)
    except Exception:
        return None
    meta = {}
    race = None
    outcome = None
    bins: Dict[int, Dict[int, str]] = defaultdict(dict)
    maxc, last_max = [], {}
    launches = []
    live_sight, live_kills = [], []
    for line in open(log):
        if '"kind":"enemy_seen"' in line:
            d = json.loads(line)
            if d.get("u"):
                live_sight.append([d["t"], [[int(a), b] for a, b in d["u"]]])
            live_kills += [[d["t"], int(a), b] for a, b in d.get("k", ())]
        elif '"kind":"unit_state"' in line:
            d = json.loads(line)
            b = bins[int(d["t"] // 10)]
            for row in d.get("them", ()):
                b[int(row[0])] = D.norm(row[1])
        elif '"kind":"snapshot"' in line:
            d = json.loads(line)
            u = {D.norm(k): v for k, v in (d.get("enemy", {}).get("units") or {}).items()}
            if u != last_max:
                maxc.append([d["t"], u])
                last_max = u
        elif line.startswith('{"kind":"meta"'):
            meta = json.loads(line)
        elif '"kind":"matchup"' in line:
            race = json.loads(line).get("race")
        elif '"kind":"attack_launch"' in line:
            launches.append(json.loads(line)["t"])
        elif '"kind":"outcome"' in line:
            outcome = json.loads(line).get("outcome")
    T = float(rep["T"])
    them = [u for u in rep["units"].values() if u["pid"] == R.THEM]
    if race is None:
        ws = {D.norm(u["type0"]) for u in them}
        race = "T" if "SCV" in ws else "P" if "PROBE" in ws else "Z"
    n = int(min(T, TMAX) // STEP) + 1
    army = np.zeros(n); made = np.zeros(n)
    comp = [defaultdict(int) for _ in range(n)]
    kills = []
    for u in them:
        if u["done"] is None:
            continue
        died = u["died"]
        tname = D.norm(u.get("type_at_death") or u["type"]) if died is not None else None
        if died is not None and D.cat(tname) == "A" and u.get("killer_pid") == R.US:
            kills.append([round(died, 1), u["uid"] + D.TAG_OFFSET, tname])
        for i in range(int(math.ceil(u["done"] / STEP)), n):
            t = i * STEP
            name = D.norm(R.type_at(u, t if died is None else min(t, died - 0.01)))
            if D.cat(name) != "A":
                continue
            v = D.value(name)
            made[i] += v
            if died is None or died > t:
                army[i] += v
                comp[i][name] += 1
    stats = rep["stats"][R.THEM]
    st = lambda t, k: (R.stat_at(stats, t) or {}).get(k, 0)
    ths = R.townhalls(rep, R.THEM)
    bases = [sum(1 for h in ths if h["t0"] <= i * STEP and (h["died"] is None or h["died"] > i * STEP))
             for i in range(n)]
    structs = sorted([round(u["t0"], 1), D.norm(u["type0"])] for u in them
                     if D.cat(D.norm(u["type0"])) == "S")
    kills.sort()
    src = "fights"
    if live_sight or live_kills:      # the bot logged exactly what its model was fed
        src = "live"
        kills = live_kills
    return dict(
        src=src,
        run=run, gid=gid, level=meta.get("opp_diff"), race=race,
        build=(meta.get("env_overrides") or {}).get("AI_BUILD"), map=meta.get("map"),
        T=round(T, 1), outcome=outcome, launches=launches,
        army=army.tolist(), made=made.tolist(), comp=[dict(c) for c in comp],
        workers=[st(i * STEP, "workers") for i in range(n)],
        income=[st(i * STEP, "income") for i in range(n)], bases=bases,
        upg=[[t, nm] for t, nm in rep["upgrades"][R.THEM]], structs=structs,
        sight=(live_sight if src == "live" else
               [[b * 10.0 + 10.0, sorted(v.items())] for b, v in sorted(bins.items())]),
        maxc=maxc, kills=kills)


def build(runs: List[str], procs: int = 8) -> None:
    from multiprocessing import Pool
    os.makedirs(OUT, exist_ok=True)
    for run in runs:
        jobs = [(run, g) for g in _gids(run)]
        with Pool(procs) as p:
            games = [g for g in p.map(build_game, jobs) if g and g["outcome"]]
        json.dump(games, open(os.path.join(OUT, run + ".json"), "w"))
        print(f"{run}: {len(games)} games -> {os.path.join(OUT, run + '.json')}")


def load(runs: Optional[List[str]] = None) -> List[dict]:
    paths = ([os.path.join(OUT, r + ".json") for r in runs] if runs
             else sorted(glob.glob(os.path.join(OUT, "*.json"))))
    games = []
    for p in paths:
        games += json.load(open(p))
    return games


# ── PREDICT: the prior ────────────────────────────────────────────────────

class Prior:
    """Curves over GRID for one (level, race), from the truth of `games`."""

    MIN = 4          # games still running needed for a point of a curve

    def to_dict(self) -> dict:
        """Plain data, so the saved file does not depend on which module
        was __main__ when it was written."""
        return {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in self.__dict__.items()}

    @classmethod
    def from_dict(cls, d: dict) -> "Prior":
        p = cls.__new__(cls)
        for k, v in d.items():
            setattr(p, k, np.array(v) if k in ("made", "army", "workers", "income", "bases", "levels") else v)
        return p

    def __init__(self, games: List[dict]):
        self.n = len(games)
        N = len(GRID)

        def curve(key):
            out = np.full(N, np.nan)
            for i in range(N):
                v = [g[key][i] for g in games if i < len(g[key])]
                if len(v) >= self.MIN:
                    out[i] = median(v)
            ok = np.where(~np.isnan(out))[0]
            if len(ok) == 0:
                return np.zeros(N)
            last = ok[-1]                     # past the data: keep the last slope
            k = max(last - 4, 0)
            slope = (out[last] - out[k]) / max(last - k, 1)
            for i in range(last + 1, N):
                out[i] = out[last] + max(slope, 0.0) * (i - last)
            return out

        self.made = curve("made"); self.army = curve("army")
        self.workers = curve("workers"); self.income = curve("income")
        self.bases = curve("bases")
        self.share: List[Dict[str, float]] = []
        self.struct: List[Dict[str, float]] = []
        self.levels = np.zeros(N)
        last_share, last_struct, last_lv = {}, {}, 0.0
        for i in range(N):
            t = GRID[i]
            alive = [g for g in games if i < len(g["army"])]
            if len(alive) >= self.MIN:
                tot = defaultdict(float)
                for g in alive:
                    for k, c in g["comp"][i].items():
                        tot[k] += c * D.value(k)
                s = sum(tot.values()) or 1.0
                last_share = {k: v / s for k, v in tot.items()}
                cnt = defaultdict(int)
                for g in alive:
                    for nm in {nm for ts, nm in g["structs"] if ts <= t}:
                        cnt[nm] += 1
                last_struct = {k: v / len(alive) for k, v in cnt.items()}
                last_lv = float(np.mean([sum(1 for tu, nm in g["upg"] if tu <= t and "Level" in nm)
                                         for g in alive]))
            self.share.append(last_share); self.struct.append(last_struct)
            self.levels[i] = last_lv

    def at(self, arr, t: float) -> float:
        return float(np.interp(min(max(t, 0.0), TMAX), GRID, arr))

    def idx(self, t: float) -> int:
        return int(min(max(t, 0.0), TMAX) // STEP)


def fit_priors(games: List[dict]) -> Dict[tuple, Prior]:
    by = defaultdict(list)
    for g in games:
        by[(g["level"], g["race"])].append(g)
        by[(g["level"], "*")].append(g)
    return {k: Prior(v) for k, v in by.items()}


def pick_prior(priors, level, race) -> Optional[Prior]:
    p = priors.get((level, race))
    if p is None or p.n < 6:
        p = priors.get((level, "*"), p)
    return p


# ── CORRECT: the running estimate ─────────────────────────────────────────

class EnemyModel:
    def __init__(self, prior: Prior, params: Optional[dict] = None):
        self.p = prior
        self.k = dict(PARAMS, **(params or {}))
        self.s = 0.0                               # ln(output of this enemy / prior)
        self.tags: Dict[int, list] = {}            # tag -> [type, last seen]
        self.dead: set = set()
        self.killed_value = 0.0
        self.killed_n: Dict[str, int] = defaultdict(int)
        self.maxc: Dict[str, int] = {}
        self.types_seen: set = set()
        self.levels_seen: Optional[tuple] = None   # (t, levels) if upgrades were read off a unit
        self.t_down = -1e9
        self.t_s = 0.0                             # when s was last set
        self.ever: Dict[int, str] = {}             # every army tag ever seen
        self.kill_log: List[tuple] = []            # (t, value) of our kills
        self.t_sight = None                        # last time army units were seen
        self.fit = None                            # fitted correction (see FitCorrection)

    def s_at(self, t: float) -> float:
        return self.s * math.exp(-max(t - self.t_s, 0.0) / self.k["tau"])

    # what we know for sure ------------------------------------------------
    def known_alive(self, t: float, within: float) -> float:
        return sum(D.value(ty) for tag, (ty, ts) in self.tags.items()
                   if t - ts <= within and tag not in self.dead)

    def floor(self, t: float) -> float:
        """Army value that certainly exists: units seen recently and not
        killed since, or the highest counts ever seen minus our kills."""
        m = sum(max(n - self.killed_n.get(ty, 0), 0) * D.value(ty)
                for ty, n in self.maxc.items() if D.cat(ty) == "A")
        return max(self.known_alive(t, self.k["window"]), m)

    def _army(self, t: float) -> float:
        return (math.exp(self.s_at(t)) * self.p.at(self.p.made, t)
                - self.k["kappa"] * self.killed_value)

    # observations ----------------------------------------------------------
    def observe_units(self, t: float, units) -> None:
        """units: iterable of (tag, type) visible now."""
        for tag, ty in units:
            if D.cat(ty) == "A":
                self.tags[tag] = [ty, t]
                self.ever[tag] = ty
                self.types_seen.add(ty)
                self.t_sight = t
        self.update(t, fight=True)

    def observe_max(self, t: float, counts: Dict[str, int]) -> None:
        for ty, n in counts.items():
            if n > self.maxc.get(ty, 0):
                self.maxc[ty] = n
            if D.cat(ty) == "A":
                self.types_seen.add(ty)
        self.update(t, fight=False)

    def observe_kill(self, t: float, tag: int, ty: str) -> None:
        if tag in self.dead:
            return
        self.dead.add(tag)
        self.killed_value += D.value(ty)
        self.killed_n[ty] += 1
        self.kill_log.append((t, D.value(ty)))

    def features(self, t: float) -> List[float]:
        """What the bot knows at time t, relative to the prior curves.
        Input of the fitted correction (names: FitCorrection.NAMES)."""
        p = self.p
        pa = max(p.at(p.army, t), 100.0)
        pm = max(p.at(p.made, t), 100.0)
        ln = lambda v, ref: math.log((v + 100.0) / ref)
        maxf = sum(max(n - self.killed_n.get(ty, 0), 0) * D.value(ty)
                   for ty, n in self.maxc.items() if D.cat(ty) == "A")
        maxall = sum(n * D.value(ty) for ty, n in self.maxc.items() if D.cat(ty) == "A")
        ever = sum(D.value(ty) for ty in self.ever.values())
        recent = lambda w: sum(v for tk, v in self.kill_log if t - tk <= w)
        return [
            t / 600.0, math.log(pa), math.log(pm / pa),
            ln(self.known_alive(t, 30.0), pa), ln(self.known_alive(t, 120.0), pa),
            ln(self.known_alive(t, 300.0), pa), ln(maxf, pa), ln(maxall, pm), ln(ever, pm),
            self.killed_value / pm, recent(60.0) / pa, recent(180.0) / pa,
            (min(t - self.t_sight, 600.0) / 600.0) if self.t_sight is not None else 2.0,
            float(len(self.types_seen)),
            ln(max(pm - self.k["kappa"] * self.killed_value, 0.0), pa),
        ]

    def observe_levels(self, t: float, levels: int) -> None:
        self.levels_seen = (t, levels)

    def update(self, t: float, fight: bool) -> None:
        k = self.k
        made = max(self.p.at(self.p.made, t), 1.0)
        est = self._army(t)
        f = self.floor(t) * k["c_up"]
        if f > est:                                # saw more than believed: jump
            self.s = math.log(max(f + k["kappa"] * self.killed_value, 1.0) / made)
            self.t_s = t
            return
        if fight and t - self.t_down >= 10.0:      # a fresh fight shows clearly less
            fresh = self.known_alive(t, k["fresh"])
            if fresh >= k["k_min"] and est > fresh * k["c_dn"]:
                self.t_down = t
                self.s = self.s_at(t) - k["g_dn"] * math.log(est / (fresh * k["c_dn"]))
                self.t_s = t

    # the estimate ------------------------------------------------------------
    def estimate(self, t: float) -> dict:
        p = self.p
        army = max(self._army(t), self.floor(t), 0.0)
        if self.fit is not None:
            army = self.fit.army(self, t)
        i = p.idx(t)
        # make-up: what we know is alive, the rest spread by the prior's shares
        known = defaultdict(float)
        for tag, (ty, ts) in self.tags.items():
            if t - ts <= self.k["window"] and tag not in self.dead:
                known[ty] += D.value(ty)
        rest = max(army - sum(known.values()), 0.0)
        comp = dict(known)
        for ty, sh in p.share[i].items():
            comp[ty] = comp.get(ty, 0.0) + rest * sh
        struct = dict(p.struct[i])
        for ty in self.types_seen:
            for b in REQ.get(ty, ()):
                struct[b] = 1.0
        lv = p.levels[i]
        if self.levels_seen:
            ts, n = self.levels_seen
            lv = max(n, n + lv - p.levels[p.idx(ts)])
        return dict(t=t, army=army, s=self.s_at(t), comp_value=comp, workers=p.at(p.workers, t),
                    income=p.at(p.income, t), bases=p.at(p.bases, t),
                    levels=lv, struct=struct)


# ── SCORE ─────────────────────────────────────────────────────────────────

class FitCorrection:
    """The correction learned from finished games: a small neural net
    (22 inputs, two hidden layers, three copies averaged) that maps what
    the bot knows (EnemyModel.features, level, race) to
    ln(true army / prior army). Trained on absolute error, so it aims at
    the median. torch only; scikit-learn is not installed here."""

    LEVELS = ("VeryHard", "CheatVision", "CheatMoney", "CheatInsane")
    NAMES = ["time", "prior army", "prior made/army", "alive seen 30s", "alive seen 2min", "alive seen 5min",
             "most seen - kills", "most ever seen", "all units ever seen", "our kills / made",
             "kills last 1min", "kills last 3min", "time since sighting", "unit types seen",
             "prior made - kills"] + list(LEVELS) + ["vs T", "vs P", "vs Z"]
    PATH = os.path.join(ROOT, "enemy_model_fit.pkl")   # numpy weights + priors; the bot loads this

    def __init__(self, level=None, race=None):
        self.nets, self.mu, self.sd = [], None, None
        self.level, self.race = level, race

    @classmethod
    def x(cls, feat, level, race):
        return list(feat) + [float(level == l) for l in cls.LEVELS] + [float(race == r) for r in "TPZ"]

    @staticmethod
    def _net(n):
        import torch.nn as nn
        return nn.Sequential(nn.Linear(n, 32), nn.ReLU(), nn.Linear(32, 16), nn.ReLU(), nn.Linear(16, 1))

    def train(self, X, y, seeds=(0, 1, 2), epochs=500):
        import torch
        torch.set_num_threads(4)
        X = torch.tensor(X, dtype=torch.float32); y = torch.tensor(y, dtype=torch.float32)
        self.mu = X.mean(0); self.sd = X.std(0).clamp_min(1e-3)
        Z = (X - self.mu) / self.sd
        self.nets = []
        for seed in seeds:
            torch.manual_seed(seed)
            net = self._net(Z.shape[1])
            opt = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=1e-2)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
            for _ in range(epochs):
                opt.zero_grad()
                loss = (net(Z).squeeze(1) - y).abs().mean()
                loss.backward(); opt.step(); sched.step()
            self.nets.append([(l.weight.detach().numpy().copy(), l.bias.detach().numpy().copy())
                              for l in net if hasattr(l, "weight")])
        self.mu, self.sd = self.mu.numpy(), self.sd.numpy()
        return self

    def predict(self, X) -> np.ndarray:
        """Plain numpy, so the bot needs no torch."""
        Z = (np.asarray(X, dtype=np.float32) - self.mu) / self.sd
        out = 0.0
        for layers in self.nets:
            h = Z
            for i, (W, b) in enumerate(layers):
                h = h @ W.T + b
                if i < len(layers) - 1:
                    h = np.maximum(h, 0.0)
            out = out + h[:, 0]
        return out / len(self.nets)

    def army(self, m: "EnemyModel", t: float) -> float:
        pa = max(m.p.at(m.p.army, t), 100.0)
        if not m.types_seen and not m.kill_log:
            return pa          # nothing seen yet: outside what the net was trained on
        z = float(self.predict([self.x(m.features(t), self.level, self.race)])[0])
        return max(pa * math.exp(z), m.known_alive(t, 60.0))

    def save(self, priors=None):
        import pickle
        pickle.dump(dict(mu=self.mu, sd=self.sd, nets=self.nets,
                         priors={k: p.to_dict() for k, p in (priors or {}).items()}),
                    open(self.PATH, "wb"))

    @classmethod
    def load(cls, level, race, bundle=None):
        import pickle
        d = bundle or pickle.load(open(cls.PATH, "rb"))
        f = cls(level, race)
        f.mu, f.sd, f.nets = d["mu"], d["sd"], d["nets"]
        return f


def fit_eval(rows: List[dict], save: bool = False, games=None) -> None:
    """Add row['fit'] = the fitted correction's army estimate, each wave
    predicted by a model trained on the other waves."""
    X = [FitCorrection.x(r["feat"], r["level"], r["race"]) for r in rows]
    y = [math.log(max(r["true"], 200.0) / max(r["prior"], 100.0)) for r in rows]
    runs = sorted({r["run"] for r in rows})
    for run in runs:
        tr = [i for i, r in enumerate(rows) if r["run"] != run and r["kind"] == "score"]
        te = [i for i, r in enumerate(rows) if r["run"] == run]
        f = FitCorrection().train([X[i] for i in tr], [y[i] for i in tr])
        z = f.predict([X[i] for i in te])
        for i, zi in zip(te, z):
            rows[i]["fit"] = max(max(rows[i]["prior"], 100.0) * math.exp(float(zi)), rows[i]["alive60"])
    if save:
        sc = [i for i, r in enumerate(rows) if r["kind"] == "score"]
        Xs, ys = np.array([X[i] for i in sc]), np.array([y[i] for i in sc])
        f = FitCorrection().train(Xs.tolist(), ys.tolist())
        f.save(priors=fit_priors(games) if games else None)
        print(f"fitted on {len(sc)} game-minutes of {len(runs)} waves -> {FitCorrection.PATH}")
        base = float(np.abs(f.predict(Xs.tolist()) - ys).mean())
        rng = np.random.default_rng(0)
        imp = []
        for j, nm in enumerate(FitCorrection.NAMES):
            Xp = Xs.copy(); Xp[:, j] = rng.permutation(Xp[:, j])
            imp.append((float(np.abs(f.predict(Xp.tolist()) - ys).mean()) - base, nm))
        print("what it leans on (error added when that input is scrambled): "
              + ", ".join(f"{n} {v:.3f}" for v, n in sorted(imp, reverse=True)[:8]))


def replay_game(g: dict, prior: Prior, params=None, emulate_levels=False, every=60.0, t0=180.0,
                fit=None):
    """Feed one game's sightings to a model; yield (t, estimate, model) at
    each scoring time and at each attack launch (kind 'launch')."""
    m = EnemyModel(prior, params)
    m.fit = fit
    ev = [(t, 0, "kill", (tag, ty)) for t, tag, ty in g["kills"]]
    ev += [(t, 1, "sight", u) for t, u in g["sight"]]
    ev += [(t, 1, "max", c) for t, c in g["maxc"]]
    T = min(g["T"], TMAX)
    ev += [(t, 2, "score", None) for t in np.arange(t0, T + 0.1, every)]
    ev += [(t, 2, "launch", None) for t in g["launches"] if t <= T]
    ev.sort(key=lambda e: (e[0], e[1]))
    for t, _, kind, x in ev:
        if kind == "kill":
            m.observe_kill(t, x[0], x[1])
        elif kind == "sight":
            m.observe_units(t, x)
            if emulate_levels:
                m.observe_levels(t, sum(1 for tu, nm in g["upg"] if tu <= t and "Level" in nm))
        elif kind == "max":
            m.observe_max(t, x)
        else:
            yield t, kind, m.estimate(t), m


def truth_at(g: dict, t: float) -> dict:
    i = min(int(t // STEP), len(g["army"]) - 1)
    return dict(army=g["army"][i], comp=g["comp"][i], workers=g["workers"][i],
                income=g["income"][i], bases=g["bases"][i],
                levels=sum(1 for tu, nm in g["upg"] if tu <= t and "Level" in nm),
                struct={nm for ts, nm in g["structs"] if ts <= t})


def bot_belief(m: EnemyModel) -> float:
    """What the bot believes today: the highest counts ever seen, valued."""
    return sum(n * D.value(ty) for ty, n in m.maxc.items() if D.cat(ty) == "A")


def _overlap(a: Dict[str, float], b: Dict[str, float]) -> float:
    sa, sb = sum(a.values()), sum(b.values())
    if sa <= 0 or sb <= 0:
        return float("nan")
    return 1.0 - 0.5 * sum(abs(a.get(k, 0) / sa - b.get(k, 0) / sb) for k in set(a) | set(b))


def evaluate(games: List[dict], params=None, subset=None) -> List[dict]:
    """Rows of predicted vs true, with the prior fitted on the OTHER runs
    of the same level (leave one run out)."""
    rows = []
    for run in sorted({g["run"] for g in games}):
        test = [g for g in games if g["run"] == run]
        level = test[0]["level"]
        train = [g for g in games if g["run"] != run and g["level"] == level]
        if len(train) < 8:
            continue
        priors = fit_priors(train)
        for j, g in enumerate(test):
            if subset is not None and (j % 2) != subset:
                continue
            p = pick_prior(priors, g["level"], g["race"])
            if p is None:
                continue
            for t, kind, e, m in replay_game(g, p, params):
                tr = truth_at(g, t)
                i = p.idx(t)
                tc = {k: c * D.value(k) for k, c in tr["comp"].items()}
                rows.append(dict(
                    run=run, gid=g["gid"], level=level, race=g["race"], t=t, kind=kind,
                    true=tr["army"], est=e["army"], prior=p.at(p.army, t),
                    prior_kills=max(p.at(p.made, t) - m.k["kappa"] * m.killed_value, 0.0),
                    bot=bot_belief(m), seen=bool(m.types_seen),
                    feat=m.features(t), alive60=m.known_alive(t, 60.0),
                    w_true=tr["workers"], w_est=e["workers"], i_true=tr["income"], i_est=e["income"],
                    b_true=tr["bases"], b_est=e["bases"], lv_true=tr["levels"], lv_prior=p.levels[i],
                    ov_est=_overlap(e["comp_value"], tc), ov_prior=_overlap(p.share[i], tc),
                    ov_bot=_overlap({k: n * D.value(k) for k, n in m.maxc.items() if D.cat(k) == "A"}, tc),
                    struct_true=sorted(tr["struct"]), struct_est=e["struct"], struct_prior=p.struct[i]))
    return rows


def _err(rows, key, floor=200.0):
    """median |ln(est/true)| , median ln(est/true), share within 25 %."""
    r = [math.log(max(x[key], floor) / max(x["true"], floor)) for x in rows]
    if not r:
        return (float("nan"),) * 3
    a = np.abs(r)
    return float(np.median(a)), float(np.median(r)), float(np.mean(a <= math.log(1.25)))


def report(rows: List[dict]) -> None:
    names = [("bot", "bot today (most ever seen)"), ("prior", "prior curve only"),
             ("prior_kills", "prior made - our kills"), ("est", "hand-made correction")]
    if rows and "fit" in rows[0]:
        names.append(("fit", "fitted correction"))
    LV = {"VeryHard": "Very Hard", "CheatVision": "Cheat Vision", "CheatMoney": "Cheat Money",
          "CheatInsane": "Cheat Insane"}
    sc = [x for x in rows if x["kind"] == "score"]
    for level in [l for l in LV if any(x["level"] == l for x in sc)]:
        L = [x for x in sc if x["level"] == level]
        ng = len({(x["run"], x["gid"]) for x in L})
        print(f"\n=== {LV[level]}: {ng} games, {len(L)} game-minutes from 3:00 "
              f"(prior fitted on the other waves of the level) ===")
        print("ENEMY ARMY VALUE   typical error = median |ln(est/true)| as a factor; bias = median est/true")
        print(f"  {'method':28s} {'typical':>8s} {'bias':>6s} {'within 25%':>10s}   by game time: "
              + "  ".join(f"{a}-{b} min" for a, b in ((3, 6), (6, 9), (9, 12), (12, 30))))
        for key, lab in names:
            a, b, w = _err(L, key)
            seg = []
            for lo, hi in ((180, 360), (360, 540), (540, 720), (720, 1801)):
                sa, sb, _ = _err([x for x in L if lo <= x["t"] < hi], key)
                seg.append(f"x{math.exp(sa):4.2f} ({math.exp(sb):4.2f})")
            print(f"  {lab:28s}  x{math.exp(a):5.2f} {math.exp(b):6.2f} {100 * w:9.0f}%   " + "   ".join(seg))
        la = [x for x in rows if x["kind"] == "launch" and x["level"] == level]
        if la:
            print(f"  at our {len(la)} attack launches: true enemy army median {np.median([x['true'] for x in la]):.0f}; "
                  + "; ".join(f"{lab.split(' (')[0]} x{math.exp(_err(la, key)[0]):.2f} (bias {math.exp(_err(la, key)[1]):.2f})"
                              for key, lab in names))
        f = lambda a, b: float(np.median([abs(x[a] - x[b]) for x in L]))
        rel = lambda a, b: float(np.median([abs(x[a] - x[b]) / max(x[b], 1) for x in L]))
        print(f"ECONOMY (prior only)  workers: median error {f('w_est', 'w_true'):.0f} ({100 * rel('w_est', 'w_true'):.0f}%)"
              f"   income: {f('i_est', 'i_true'):.0f} ({100 * rel('i_est', 'i_true'):.0f}%)"
              f"   bases: mean error {np.mean([abs(x['b_est'] - x['b_true']) for x in L]):.2f}")
        ov = lambda k: float(np.nanmean([x[k] for x in L]))
        print(f"ARMY MAKE-UP  overlap of value shares by unit type (1 = identical): "
              f"bot today {ov('ov_bot'):.2f}   prior {ov('ov_prior'):.2f}   estimator {ov('ov_est'):.2f}")
        print(f"UPGRADE LEVELS  true mean {np.mean([x['lv_true'] for x in L]):.1f}; mean error: "
              f"bot today (assumes none) {np.mean([x['lv_true'] for x in L]):.2f}   prior {np.mean([abs(x['lv_prior'] - x['lv_true']) for x in L]):.2f}")
        bs_p = bs_e = n = hit = 0
        allb = sorted({b for x in L for b in x["struct_prior"]} | {b for x in L for b in x["struct_true"]})
        tech = [b for b in allb if b not in D.TOWNHALL and b not in
                ("SUPPLYDEPOT", "PYLON", "REFINERY", "ASSIMILATOR", "EXTRACTOR", "HATCHERY", "NEXUS",
                 "BARRACKS", "GATEWAY", "SPAWNINGPOOL", "CREEPTUMOR", "CREEPTUMORQUEEN", "CREEPTUMORBURROWED")]
        for x in L:
            ts = set(x["struct_true"])
            for b in tech:
                y = 1.0 if b in ts else 0.0
                pp, pe = x["struct_prior"].get(b, 0.0), x["struct_est"].get(b, 0.0)
                if 0.1 < pp < 0.9:                 # only the buildings that are in doubt
                    bs_p += (pp - y) ** 2; bs_e += (pe - y) ** 2; n += 1
                    hit += (pe >= 0.5) == (y == 1.0)
        if n:
            print(f"TECH BUILDINGS in doubt (prior 10-90%): {n} cases; Brier score prior {bs_p / n:.3f}, "
                  f"with units-prove-buildings {bs_e / n:.3f} (0.25 = coin flip); right call {100 * hit / n:.0f}%")


def tune(games: List[dict]) -> dict:
    """Grid search on even-numbered games of each wave; the odd ones stay
    untouched for `score`."""
    best, bp = 9.0, None
    import itertools
    grid = dict(c_up=(1.0, 1.15, 1.3), c_dn=(1.6, 2.5), g_dn=(0.0, 0.15, 0.4),
                tau=(120.0, 300.0, 600.0, 1e9), kappa=(1.0, 1.2))
    for vals in itertools.product(*grid.values()):
        prm = dict(zip(grid, vals))
        rows = [x for x in evaluate(games, prm, subset=0) if x["kind"] == "score"]
        a = _err(rows, "est")[0]
        if a < best:
            best, bp = a, prm
            print(f"  x{math.exp(a):.3f}  {prm}", flush=True)
    return bp


def show(run: str, gid: str) -> None:
    games = load()
    g = next(x for x in games if x["run"] == run and x["gid"] == gid)
    train = [x for x in games if x["run"] != run and x["level"] == g["level"]]
    p = pick_prior(fit_priors(train), g["level"], g["race"])
    print(f"{run} {gid}: {g['outcome']} vs {g['level']} {g['race']} ({g['build']}) on {g['map']}, {D.mmss(g['T'])}")
    print("  time    true army   estimator   bot today   prior | workers true/est | levels true/prior | top true units -> top estimated")
    fit = FitCorrection.load(g["level"], g["race"]) if os.path.exists(FitCorrection.PATH) else None
    for t, kind, e, m in replay_game(g, p, fit=fit):
        tr = truth_at(g, t)
        tc = sorted(tr["comp"].items(), key=lambda kv: -kv[1] * D.value(kv[0]))[:4]
        ec = sorted(e["comp_value"].items(), key=lambda kv: -kv[1])[:4]
        tag = " <- attack launched" if kind == "launch" else ""
        print(f"  {D.mmss(t):>5s}  {tr['army']:9.0f}  {e['army']:10.0f}  {bot_belief(m):10.0f}  {p.at(p.army, t):6.0f} |"
              f"   {tr['workers']:3.0f}/{e['workers']:3.0f}       |   {tr['levels']}/{e['levels']:.1f}   | "
              + ", ".join(f"{n} {D.short(k)}" for k, n in tc) + "  ->  "
              + ", ".join(f"{v / max(D.value(k), 1):.0f} {D.short(k)}" for k, v in ec) + tag)


def main(argv: List[str]) -> None:
    if not argv or argv[0] in ("-h", "--help"):
        print(__doc__); return
    cmd, rest = argv[0], argv[1:]
    if cmd == "build":
        build(rest)
    elif cmd == "score":
        rows = evaluate(load(rest or None), subset=1 if "--odd" in os.environ.get("EM_FLAGS", "") else None)
        fit_eval(rows)
        report(rows)
    elif cmd == "fit":
        games = load(rest or None)
        rows = evaluate(games)
        fit_eval(rows, save=True, games=games)
        report(rows)
    elif cmd == "tune":
        print("best:", tune(load(rest or None)))
    elif cmd == "show":
        show(rest[0], rest[1])
    else:
        print(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])
