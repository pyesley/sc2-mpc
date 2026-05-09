"""MacroPriorScorer — wires the 5k-replay soft prior into the LP scoring.

The phase tree picks a target composition with float `unit_weights`. The LP
maximises Σ w_unit · n_unit. The 5k-replay prior outputs P(action | state)
over ("train", unit) and ("build", structure) actions. We blend:

    train weight     w' = w_phase * (1 + W_PRIOR_TRAIN * P_prior)
    struct priority  p' = p_base  + W_PRIOR_BUILD * 100 * P_prior

Env-var knobs (Eureka-tunable):
    MACRO_PRIOR_PATH     default "prior/prior_table_5k.pkl"
    MACRO_PRIOR_DISABLE  set to "1" to make this a passthrough
    W_PRIOR_TRAIN        default 1.0
    W_PRIOR_BUILD        default 0.5
"""

from __future__ import annotations

import os
from collections import Counter
from typing import Dict, Optional, Tuple

from sc2.ids.unit_typeid import UnitTypeId


# ── Knobs (module-level so Eureka can override or env-vars patch) ──

W_PRIOR_TRAIN = float(os.environ.get("W_PRIOR_TRAIN", "1.0"))
W_PRIOR_BUILD = float(os.environ.get("W_PRIOR_BUILD", "0.5"))
MACRO_PRIOR_PATH = os.environ.get("MACRO_PRIOR_PATH", "prior/prior_table_5k.pkl")
MACRO_PRIOR_DISABLE = os.environ.get("MACRO_PRIOR_DISABLE", "") == "1"


# UnitTypeId → schema target_name (matches prior/schema.py {TERRAN,PROTOSS,ZERG}_*)

UNIT_TYPE_TO_SCHEMA: Dict[UnitTypeId, str] = {
    UnitTypeId.SCV: "SCV",
    UnitTypeId.MARINE: "Marine",
    UnitTypeId.MARAUDER: "Marauder",
    UnitTypeId.REAPER: "Reaper",
    UnitTypeId.GHOST: "Ghost",
    UnitTypeId.HELLION: "Hellion",
    UnitTypeId.HELLIONTANK: "Hellbat",
    UnitTypeId.WIDOWMINE: "WidowMine",
    UnitTypeId.SIEGETANK: "SiegeTank",
    UnitTypeId.CYCLONE: "Cyclone",
    UnitTypeId.THOR: "Thor",
    UnitTypeId.MEDIVAC: "Medivac",
    UnitTypeId.VIKINGFIGHTER: "VikingFighter",
    UnitTypeId.LIBERATOR: "Liberator",
    UnitTypeId.BANSHEE: "Banshee",
    UnitTypeId.RAVEN: "Raven",
    UnitTypeId.BATTLECRUISER: "Battlecruiser",
}

STRUCT_TYPE_TO_SCHEMA: Dict[UnitTypeId, str] = {
    UnitTypeId.COMMANDCENTER: "CommandCenter",
    UnitTypeId.ORBITALCOMMAND: "OrbitalCommand",
    UnitTypeId.PLANETARYFORTRESS: "PlanetaryFortress",
    UnitTypeId.SUPPLYDEPOT: "SupplyDepot",
    UnitTypeId.REFINERY: "Refinery",
    UnitTypeId.BARRACKS: "Barracks",
    UnitTypeId.BARRACKSTECHLAB: "BarracksTechLab",
    UnitTypeId.BARRACKSREACTOR: "BarracksReactor",
    UnitTypeId.FACTORY: "Factory",
    UnitTypeId.FACTORYTECHLAB: "FactoryTechLab",
    UnitTypeId.FACTORYREACTOR: "FactoryReactor",
    UnitTypeId.STARPORT: "Starport",
    UnitTypeId.STARPORTTECHLAB: "StarportTechLab",
    UnitTypeId.STARPORTREACTOR: "StarportReactor",
    UnitTypeId.ENGINEERINGBAY: "EngineeringBay",
    UnitTypeId.ARMORY: "Armory",
    UnitTypeId.FUSIONCORE: "FusionCore",
    UnitTypeId.GHOSTACADEMY: "GhostAcademy",
    UnitTypeId.MISSILETURRET: "MissileTurret",
    UnitTypeId.BUNKER: "Bunker",
    UnitTypeId.SENSORTOWER: "SensorTower",
}


def _normalize_race(race) -> str:
    """Coerce sc2.data.Race or str → 'T'/'P'/'Z' or 'Random'."""
    if race is None:
        return "Random"
    s = str(race)
    # sc2.data.Race.Terran → "Race.Terran"; opponent_race string → "Terran" or "T"
    s = s.split(".")[-1]
    return {"Terran": "T", "Protoss": "P", "Zerg": "Z",
            "T": "T", "P": "P", "Z": "Z"}.get(s, "Random")


class MacroPriorScorer:
    """Loads the soft prior once; produces blended weights per LP solve."""

    def __init__(self, prior_path: Optional[str] = None,
                 w_prior_train: Optional[float] = None,
                 w_prior_build: Optional[float] = None):
        self.disabled = MACRO_PRIOR_DISABLE
        self.w_prior_train = (w_prior_train if w_prior_train is not None
                              else W_PRIOR_TRAIN)
        self.w_prior_build = (w_prior_build if w_prior_build is not None
                              else W_PRIOR_BUILD)
        self.prior = None
        self.last_info: dict = {}
        self._cached_t: float = -1.0
        self._cached_dist: dict = {}
        self._last_log_t: float = -100.0

        if self.disabled:
            return

        path = prior_path or MACRO_PRIOR_PATH
        if not os.path.isabs(path):
            # Relative paths resolve against /home/pyesley/sc2-mpc
            path = os.path.join("/home/pyesley/sc2-mpc", path)

        try:
            from prior.query import PriorTable
            self.prior = PriorTable.load(path)
            print(f"[PRIOR] loaded {len(self.prior)} cells from {path} "
                  f"(W_TRAIN={self.w_prior_train}, W_BUILD={self.w_prior_build})")
        except Exception as e:
            print(f"[PRIOR] failed to load {path}: {e!r} — disabled")
            self.disabled = True

    def _opp_race(self, bot) -> str:
        # opponent_race is the string from MacroBot ctor; "Random" possible.
        race_str = getattr(bot, "opponent_race", None)
        coerced = _normalize_race(race_str)
        if coerced != "Random":
            return coerced
        # Fall back to BotAI.enemy_race if set by python-sc2 once scouted
        return _normalize_race(getattr(bot, "enemy_race", None))

    def _structures_count(self, bot) -> dict:
        """Build the structures dict the prior expects: {schema_name: count}.

        We use *currently-existing* structures (ready + pending) since the
        prior was trained on UnitInitEvent (decision-time) snapshots."""
        out = Counter()
        for stype, name in STRUCT_TYPE_TO_SCHEMA.items():
            try:
                n = bot.structures(stype).amount
            except Exception:
                n = 0
            if n > 0:
                out[name] = int(n)
        return dict(out)

    def _query(self, bot) -> dict:
        """Return Action → prob dict (averaged over opp races if 'Random')."""
        if self.disabled or self.prior is None:
            return {}
        # Cache by game-time + game-loop coarse key so multiple blend calls
        # in the same LP solve share one query.
        t_key = round(float(bot.time), 1)
        if t_key == self._cached_t:
            return self._cached_dist

        my = "T"  # this bot is Terran; prior pipeline focuses on Terran perspective
        opp = self._opp_race(bot)
        time_sec = float(bot.time)
        supply_used = int(bot.supply_used)
        structs = self._structures_count(bot)

        if opp == "Random":
            # Average across the 3 races
            agg = Counter()
            infos = []
            for o in ("T", "P", "Z"):
                d, info = self.prior.query(
                    my_race=my, opp_race=o, time_sec=time_sec,
                    supply_used=supply_used, structures_count=structs)
                infos.append(info)
                for action, prob in d.items():
                    agg[action] += prob / 3.0
            dist = dict(agg)
            self.last_info = {"averaged_random": True, "infos": infos}
        else:
            d, info = self.prior.query(
                my_race=my, opp_race=opp, time_sec=time_sec,
                supply_used=supply_used, structures_count=structs)
            dist = dict(d)
            self.last_info = info

        self._cached_t = t_key
        self._cached_dist = dist
        # Periodic visibility (every 30 game-sec) so we can see the prior firing
        if time_sec - self._last_log_t >= 30.0 and dist:
            self._last_log_t = time_sec
            top = sorted(dist.items(), key=lambda kv: -kv[1])[:3]
            top_str = "  ".join(f"{a.kind}:{a.target}={p:.2f}" for a, p in top)
            relax = self.last_info.get("relax_level", "?")
            print(f"[PRIOR] t={time_sec:5.0f}s sup={supply_used:>2d} "
                  f"opp={opp} relax={relax}  → {top_str}")
        return dist

    def blend_unit_weights(self, phase_weights: Dict[UnitTypeId, float],
                           bot) -> Dict[UnitTypeId, float]:
        """Multiplicative blend: w' = w_phase * (1 + W_PRIOR_TRAIN * P)."""
        if self.disabled or self.prior is None:
            return dict(phase_weights)
        dist = self._query(bot)
        # Sum probabilities by target name (action.kind == "train")
        train_probs: Dict[str, float] = {}
        for action, p in dist.items():
            if action.kind == "train":
                train_probs[action.target] = train_probs.get(action.target, 0.0) + p
        out = {}
        for utype, w in phase_weights.items():
            name = UNIT_TYPE_TO_SCHEMA.get(utype)
            p = train_probs.get(name, 0.0) if name else 0.0
            out[utype] = w * (1.0 + self.w_prior_train * p)
        return out

    def blend_struct_priorities(self, base_priorities: Dict[UnitTypeId, float],
                                 bot) -> Dict[UnitTypeId, float]:
        """Additive bonus: p' = p_base + W_PRIOR_BUILD * 100 * P."""
        if self.disabled or self.prior is None:
            return dict(base_priorities)
        dist = self._query(bot)
        build_probs: Dict[str, float] = {}
        for action, p in dist.items():
            if action.kind == "build":
                build_probs[action.target] = build_probs.get(action.target, 0.0) + p
        out = {}
        for stype, base in base_priorities.items():
            name = STRUCT_TYPE_TO_SCHEMA.get(stype)
            p = build_probs.get(name, 0.0) if name else 0.0
            out[stype] = base + self.w_prior_build * 100.0 * p
        return out
