"""story_data — everything the game-story pages need, derived once.

Two sources are joined here:

  * the bot's JSONL event log  (what the bot knew and decided)
  * the .SC2Replay             (what really happened: every unit and
                                building of both sides with its birth,
                                death, position and killer)

A unit tag in the log equals the replay's unit id plus 2**32, so a unit
the bot tracked in a battle can be looked up in the replay (when it
really died and what killed it).

Nothing in this module draws; mining/story_pages.py does.
"""

from __future__ import annotations

import glob
import json
import math
import os
import re
from collections import Counter, defaultdict
from typing import Dict, List, Optional, Tuple

ROOT = os.path.dirname(os.path.abspath(__file__))
FPS = 22.4
TAG_OFFSET = 1 << 32

MERGE = {"SiegeTankSieged": "SiegeTank", "VikingAssault": "VikingFighter",
         "LiberatorAG": "Liberator", "WidowMineBurrowed": "WidowMine",
         "HellionTank": "Hellbat", "ThorAP": "Thor",
         "LurkerMPBurrowed": "LurkerMP", "WarpPrismPhasing": "WarpPrism",
         "SupplyDepotLowered": "SupplyDepot", "BarracksFlying": "Barracks",
         "FactoryFlying": "Factory", "StarportFlying": "Starport",
         "CommandCenterFlying": "CommandCenter",
         "OrbitalCommandFlying": "OrbitalCommand",
         "SpineCrawlerUprooted": "SpineCrawler",
         "SporeCrawlerUprooted": "SporeCrawler",
         "RefineryRich": "Refinery", "ExtractorRich": "Extractor",
         "AssimilatorRich": "Assimilator", "ObserverSiegeMode": "Observer",
         "OverseerSiegeMode": "Overseer", "TechLab": "TechLab"}
SKIP = {"Larva", "Egg", "Broodling", "Locust", "LocustMP", "LocustMPFlying",
        "Interceptor", "AutoTurret", "KD8Charge", "CreepTumor",
        "CreepTumorBurrowed", "CreepTumorQueen", "AdeptPhaseShift",
        "DisruptorPhased", "ForceField", "OverlordCocoon", "BanelingCocoon",
        "RavagerCocoon", "BroodLordCocoon", "LurkerMPEgg",
        "TransportOverlordCocoon", "PointDefenseDrone", "Nuke",
        "BroodlingEscort", "InfestorTerran", "InfestedTerransEgg",
        "ParasiticBombDummy", "OracleStasisTrap", "MULE"}
NOT_FIGHTERS = {"Overlord", "Overseer", "Observer", "OverlordTransport"}
TOWNHALLS = {"CommandCenter", "OrbitalCommand", "PlanetaryFortress",
             "Hatchery", "Lair", "Hive", "Nexus"}
_NAMES = """SCV MULE Marine Marauder Reaper Ghost Hellion Hellbat WidowMine
SiegeTank Cyclone Thor VikingFighter Medivac Liberator Raven Banshee
Battlecruiser CommandCenter OrbitalCommand PlanetaryFortress SupplyDepot
Refinery Barracks Factory Starport EngineeringBay Armory MissileTurret Bunker
SensorTower GhostAcademy FusionCore TechLab Reactor BarracksTechLab
BarracksReactor FactoryTechLab FactoryReactor StarportTechLab StarportReactor
Drone Zergling Baneling Roach Ravager Hydralisk LurkerMP Infestor SwarmHostMP
Ultralisk Mutalisk Corruptor BroodLord Viper Queen Overlord Overseer Hatchery
Lair Hive Extractor SpawningPool EvolutionChamber RoachWarren BanelingNest
HydraliskDen Spire GreaterSpire InfestationPit UltraliskCavern LurkerDenMP
NydusNetwork NydusCanal SpineCrawler SporeCrawler Probe Zealot Stalker Adept
Sentry HighTemplar DarkTemplar Archon Immortal Colossus Disruptor Phoenix
VoidRay Oracle Tempest Carrier Mothership WarpPrism Observer Nexus Pylon
Assimilator Gateway WarpGate Forge CyberneticsCore TwilightCouncil
TemplarArchive DarkShrine RoboticsFacility RoboticsBay Stargate FleetBeacon
PhotonCannon ShieldBattery Changeling""".split()
CANON = {n.upper(): n for n in _NAMES}
CANON.update({k.upper(): v for k, v in MERGE.items()})
PRETTY = {"VikingFighter": "Viking", "LurkerMP": "Lurker", "SCV": "SCV",
          "MULE": "MULE", "SwarmHostMP": "Swarm Host",
          "LurkerDenMP": "Lurker Den"}
# approximate cost, minerals + gas
COST = {
    "SCV": 50, "Marine": 50, "Marauder": 125, "Reaper": 100, "Ghost": 275,
    "Hellion": 100, "Hellbat": 100, "WidowMine": 100, "SiegeTank": 275,
    "Cyclone": 175, "Thor": 500, "VikingFighter": 225, "Medivac": 200,
    "Liberator": 275, "Raven": 250, "Banshee": 250, "Battlecruiser": 700,
    "Drone": 50, "Zergling": 25, "Baneling": 50, "Roach": 100,
    "Ravager": 200, "Hydralisk": 150, "LurkerMP": 300, "Infestor": 250,
    "SwarmHostMP": 175, "Ultralisk": 475, "Mutalisk": 200, "Corruptor": 250,
    "BroodLord": 550, "Viper": 300, "Queen": 150, "Overlord": 100,
    "Overseer": 150, "Probe": 50, "Zealot": 100, "Stalker": 175,
    "Adept": 125, "Sentry": 150, "HighTemplar": 200, "DarkTemplar": 250,
    "Archon": 450, "Immortal": 375, "Colossus": 500, "Disruptor": 300,
    "Phoenix": 250, "VoidRay": 400, "Oracle": 300, "Tempest": 425,
    "Carrier": 600, "Mothership": 800, "WarpPrism": 250, "Observer": 100,
    "CommandCenter": 400, "OrbitalCommand": 550, "PlanetaryFortress": 700,
    "SupplyDepot": 100, "Refinery": 75, "Barracks": 150, "Factory": 250,
    "Starport": 250, "EngineeringBay": 125, "Armory": 200,
    "MissileTurret": 100, "Bunker": 100, "SensorTower": 175,
    "GhostAcademy": 200, "FusionCore": 300, "TechLab": 75, "Reactor": 100,
    "BarracksTechLab": 75, "BarracksReactor": 100, "FactoryTechLab": 75,
    "FactoryReactor": 100, "StarportTechLab": 75, "StarportReactor": 100,
    "Hatchery": 350, "Lair": 500, "Hive": 850, "Extractor": 75,
    "SpawningPool": 250, "EvolutionChamber": 125, "RoachWarren": 200,
    "BanelingNest": 200, "HydraliskDen": 250, "Spire": 450,
    "InfestationPit": 250, "SpineCrawler": 150, "SporeCrawler": 125,
    "Nexus": 400, "Pylon": 100, "Assimilator": 75, "Gateway": 150,
    "WarpGate": 150, "Forge": 150, "CyberneticsCore": 150,
    "PhotonCannon": 150, "ShieldBattery": 100, "Stargate": 300,
    "RoboticsFacility": 250, "TwilightCouncil": 250,
}
TECH_STRUCTS = {"Factory", "Starport", "EngineeringBay", "Armory",
                "FactoryTechLab", "StarportTechLab", "FactoryReactor",
                "StarportReactor", "GhostAcademy", "FusionCore"}


def canon(name: str) -> str:
    """One spelling per unit: 'SIEGETANKSIEGED', 'SiegeTankSieged' and
    'Siegetank' all become 'SiegeTank'."""
    if not name:
        return "?"
    name = MERGE.get(name, name)
    c = CANON.get(name.upper())
    if c:
        return MERGE.get(c, c)
    if name.endswith("Burrowed"):
        return canon(name[:-8])
    if name.upper().endswith("BURROWED"):
        return canon(name[:-8])
    return name if any(ch.islower() for ch in name) else name.title()


def pretty(name: str) -> str:
    c = canon(name)
    if c in PRETTY:
        return PRETTY[c]
    return re.sub(r"(?<=[a-z])(?=[A-Z])", " ", c)


def value(name: str) -> int:
    return COST.get(canon(name), 100)


def mmss(t) -> str:
    t = max(0, int(round(float(t))))
    return f"{t // 60}:{t % 60:02d}"


def comp_text(c: Dict[str, int], n: int = 4, sep: str = ", ") -> str:
    """'12 Marine, 4 Marauder, +3 other'."""
    m = Counter()
    for k, v in c.items():
        if v > 0:
            m[pretty(k)] += v
    items = m.most_common()
    out = [f"{v} {k}" for k, v in items[:n]]
    rest = sum(v for _, v in items[n:])
    if rest:
        out.append(f"+{rest} other")
    return sep.join(out) or "none"


def dist(a, b) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


# ── replay ────────────────────────────────────────────────────────────

class RUnit:
    __slots__ = ("uid", "pid", "name", "name0", "t0", "init", "done",
                 "died", "x", "y", "dx", "dy", "kpid", "kname", "changes")

    def __init__(self, uid, pid, name, t, x, y, init):
        self.uid, self.pid, self.name0 = uid, pid, name
        self.name = name
        self.t0, self.init = t, init
        self.done = None if init else t
        self.died = None
        self.x, self.y = x, y
        self.dx = self.dy = None
        self.kpid = None
        self.kname = None
        self.changes: List[Tuple[float, str]] = []

    @property
    def kind(self) -> str:
        from .game_report import is_structure, is_worker
        n = self.name0
        if is_worker(n):
            return "worker"
        if is_structure(n) or is_structure(MERGE.get(n, n)):
            return "structure"
        return "army"

    def alive(self, t: float) -> bool:
        if self.t0 > t:
            return False
        if self.init and (self.done is None or self.done > t):
            return False
        return self.died is None or self.died > t


class ReplayData:
    """All tracker events of one replay, indexed by unit."""

    def __init__(self, path: str):
        from .game_report import load_replay, extract_series
        r = load_replay(path)
        self.us, self.them = extract_series(r, 1), extract_series(r, 2)
        self.units: Dict[int, RUnit] = {}
        self.upgrades = {1: [], 2: []}
        self.positions: List[Tuple[float, int, float, float]] = []
        idx: Dict[int, int] = {}
        end = 0.0
        for e in r.tracker_events:
            t = e.frame / FPS
            end = max(end, t)
            n = e.name
            if n in ("UnitBornEvent", "UnitInitEvent"):
                u = RUnit(e.unit_id, e.control_pid, e.unit_type_name, t,
                          e.x, e.y, n == "UnitInitEvent")
                self.units[e.unit_id] = u
                idx[e.unit_id_index] = e.unit_id
            elif n == "UnitDoneEvent":
                u = self.units.get(e.unit_id)
                if u is not None:
                    u.done = t
            elif n == "UnitTypeChangeEvent":
                u = self.units.get(e.unit_id)
                if u is not None:
                    u.changes.append((t, e.unit_type_name))
                    u.name = e.unit_type_name
            elif n == "UnitDiedEvent":
                u = self.units.get(e.unit_id)
                if u is not None:
                    u.died, u.dx, u.dy = t, e.x, e.y
                    u.kpid = e.killer_pid
                    k = self.units.get(getattr(e, "killing_unit_id", None))
                    u.kname = k.name if k is not None else None
            elif n == "UpgradeCompleteEvent":
                nm = e.upgrade_type_name
                if e.pid in (1, 2) and t > 1 and not nm.startswith("Spray") \
                        and "Reward" not in nm:
                    self.upgrades[e.pid].append((t, nm))
            elif n == "UnitPositionsEvent":
                for i, (x, y) in e.positions:
                    uid = idx.get(i)
                    if uid is not None:
                        self.positions.append((t, uid, x, y))
        self.end = end
        # every point order the bot issued (the built-in AI issues none)
        self.commands: List[Tuple[float, float, float]] = []
        try:
            for e in r.game_events:
                if e.name in ("TargetPointCommandEvent",
                              "UpdateTargetPointCommandEvent"):
                    try:
                        self.commands.append((e.frame / FPS, float(e.x),
                                              float(e.y)))
                    except Exception:
                        pass
        except Exception:
            pass
        self.comp_times, self.comp = self._comp_series()

    # -- composition over time -----------------------------------------
    def _is_army(self, u: RUnit) -> bool:
        n = canon(u.name0)
        return (u.pid in (1, 2) and u.kind == "army" and u.name0 not in SKIP
                and n not in SKIP and "Changeling" not in u.name0
                and not u.name0.startswith("Beacon"))

    def _comp_series(self):
        times = [10.0 * i for i in range(int(self.end // 10) + 1)]
        comp = {1: [Counter() for _ in times], 2: [Counter() for _ in times]}
        for u in self.units.values():
            if not self._is_army(u) or canon(u.name0) in NOT_FIGHTERS:
                continue
            t_in = u.done if u.done is not None else None
            if t_in is None:
                continue
            t_out = u.died if u.died is not None else self.end + 1
            # alive at any moment of the 10 s bin [t, t + 10): a unit
            # that lived for a few seconds still shows up once
            i0 = max(0, int(math.floor(t_in / 10.0)))
            i1 = int(math.floor(min(t_out, self.end) / 10.0))
            nm = canon(u.name0)
            for i in range(i0, min(i1, len(times) - 1) + 1):
                if t_out > times[i] and t_in < times[i] + 10.0:
                    comp[u.pid][i][nm] += 1
        return times, comp

    def value_series(self, pid: int):
        """(times, army value) from the units alive and the cost table:
        the one scale used for army size everywhere in the story."""
        return self.comp_times, [sum(value(k) * v for k, v in c.items())
                                 for c in self.comp[pid]]

    def died_index(self) -> dict:
        if getattr(self, "_died", None) is None:
            self._died = {uid: {"died": u.died}
                          for uid, u in self.units.items()}
        return self._died

    def army_at(self, pid: int, t: float) -> Counter:
        c = Counter()
        for u in self.units.values():
            if u.pid == pid and self._is_army(u) and u.alive(t) \
                    and canon(u.name0) not in NOT_FIGHTERS:
                c[canon(u.name0)] += 1
        return c

    def army_value_at(self, pid: int, t: float) -> float:
        """Value of the army units alive at t (cost table x counts), so
        that '7 Marines' is always 350."""
        return float(sum(value(k) * v for k, v in self.army_at(pid, t).items()))

    def series_at(self, pid: int, t: float, field: str) -> float:
        s = self.us if pid == 1 else self.them
        best = 0.0
        for tt, v in zip(s.t, getattr(s, field)):
            if tt <= t + 0.5:
                best = v
            else:
                break
        return best

    def structures(self, pid: int) -> List[RUnit]:
        out = [u for u in self.units.values()
               if u.pid == pid and u.kind == "structure"
               and not u.name0.startswith("Beacon")]
        out.sort(key=lambda u: u.t0)
        return out

    def townhalls(self, pid: int) -> List[RUnit]:
        return [u for u in self.structures(pid)
                if canon(u.name0) in TOWNHALLS]

    def count_alive(self, pid: int, t: float, names) -> int:
        names = set(names)
        return sum(1 for u in self.units.values()
                   if u.pid == pid and canon(u.name0) in names and u.alive(t))

    def workers_at(self, pid: int, t: float) -> int:
        return int(self.series_at(pid, t, "workers_active"))

    def deaths(self) -> List[RUnit]:
        """Units and buildings killed by the other player."""
        out = []
        for u in self.units.values():
            if u.pid not in (1, 2) or u.died is None:
                continue
            if u.kpid is None or u.kpid == u.pid or u.kpid not in (1, 2):
                continue
            n = canon(u.name0)
            if u.name0 in SKIP or n in SKIP or "Changeling" in u.name0 \
                    or u.name0.startswith("Beacon"):
                continue
            out.append(u)
        out.sort(key=lambda u: u.died)
        return out


# ── fights ────────────────────────────────────────────────────────────

# the six mutually exclusive states of one of our weapon units at one
# sample (mining/gamerec_micro.py): together they are 100% of the base
STATES = ("fire_in", "hold", "fire_out", "approach", "retreat", "idle")
BATTLE_GAP_S = 12.0     # army deaths closer in time than this ...
BATTLE_DIST = 24.0      # ... and this close to where the battle began
FIGHT_GAP_S = 25.0      # same, for raids on workers and buildings
FIGHT_DIST = 32.0


class Fight:
    """One fight: a cluster of real deaths (replay) plus whatever battle
    records of the bot's log overlap it."""

    def __init__(self):
        self.no = 0
        self.kind = "battle"
        self.anchor = (0.0, 0.0)
        self.deaths: List[RUnit] = []
        self.bids: List[str] = []
        self.t0 = self.t1 = 0.0
        self.td0 = self.td1 = 0.0
        self.xy = (0.0, 0.0)
        self.ticks: List[dict] = []
        self.states: List[dict] = []
        self.starts: List[dict] = []
        self.ends: List[dict] = []

    # -- replay truth ---------------------------------------------------
    def lost(self, pid: int, kind: Optional[str] = "army") -> Counter:
        c = Counter()
        for u in self.deaths:
            if u.pid == pid and (kind is None or u.kind == kind):
                c[canon(u.name0)] += 1
        return c

    def n_lost(self, pid: int, kind: Optional[str] = "army") -> int:
        return sum(self.lost(pid, kind).values())

    def value_lost(self, pid: int, kind: Optional[str] = None) -> int:
        return sum(value(u.name0) for u in self.deaths
                   if u.pid == pid and (kind is None or u.kind == kind))

    def killers(self, victim_pid: int) -> Counter:
        c = Counter()
        for u in self.deaths:
            if u.pid == victim_pid and u.kind != "structure":
                c[canon(u.kname) if u.kname else "unknown"] += 1
        return c

    @property
    def dur(self) -> float:
        return self.t1 - self.t0

    @property
    def size(self) -> int:
        return self.value_lost(1) + self.value_lost(2)

    @property
    def result(self) -> str:
        a, b = self.value_lost(1), self.value_lost(2)
        if a >= 1.5 * b and a - b >= 150:
            return "lost"
        if b >= 1.5 * a and b - a >= 150:
            return "won"
        return "even"

    # -- the bot's own tracking -----------------------------------------
    def our_tags(self) -> Dict[int, str]:
        out = {}
        for s in self.states:
            for u in s["us"]:
                out[u[0]] = canon(u[1])
        return out

    def their_tags(self) -> Dict[int, str]:
        out = {}
        for s in self.states:
            for u in s["them"]:
                out[u[0]] = canon(u[1])
        return out

    def our_comp(self) -> Counter:
        return Counter(self.our_tags().values())

    def their_comp_tracked(self) -> Counter:
        return Counter(self.their_tags().values())

    def label_shares(self) -> Counter:
        c = Counter()
        for s in self.states:
            for u in s["us"]:
                c[u[7]] += 1
        return c

    def firing_series(self) -> List[Tuple[float, float, int]]:
        """(t, share of tracked units with weapon on cooldown, n)."""
        out = []
        for x in self.ticks:
            n = sum(x["us_alive"].values())
            if n > 0 and x.get("firing") is not None:
                out.append((x["t"], x["firing"] / n, n))
        return out

    def firing_median(self, min_n: int = 3) -> Optional[float]:
        v = sorted(x["firing"] / sum(x["us_alive"].values())
                   for x in self.ticks
                   if x.get("firing") is not None
                   and sum(x["us_alive"].values()) >= min_n
                   and x["dmg_to_them"] + x["dmg_to_us"] > 0)
        return v[len(v) // 2] if v else None

    def damage_series(self, replay: Optional["ReplayData"]):
        """(t, dealt, taken) per sample, from the HP of the units the
        bot tracked. A unit that vanishes from the record counts only
        if the replay says it died (the bot's own tick totals also count
        enemies that merely walked out of sight)."""
        by_bid = defaultdict(list)
        for s in self.states:
            by_bid[s["battle_id"]].append(s)
        out = []
        for rows in by_bid.values():
            for a, b in zip(rows, rows[1:]):
                if b["t"] - a["t"] > 5:
                    continue
                res = []
                for key in ("them", "us"):
                    prev = {u[0]: u for u in a[key]}
                    cur = {u[0]: u for u in b[key]}
                    tot = 0.0
                    for tag, pu in prev.items():
                        hp0 = pu[4] + pu[5]
                        cu = cur.get(tag)
                        if cu is not None:
                            tot += max(0.0, hp0 - (cu[4] + cu[5]))
                        elif replay is not None:
                            ru = replay.units.get(tag - TAG_OFFSET)
                            if ru is not None and ru.died is not None \
                                    and ru.died <= b["t"] + 2.0:
                                tot += hp0
                    res.append(tot)
                out.append((b["t"], res[0], res[1]))
        out.sort()
        return out

    def dmg(self, replay: Optional["ReplayData"] = None) -> Tuple[int, int]:
        if replay is not None and self.states:
            ds = self.damage_series(replay)
            return (int(sum(d for _, d, _ in ds)),
                    int(sum(k for _, _, k in ds)))
        return (sum(x["dmg_to_them"] for x in self.ticks),
                sum(x["dmg_to_us"] for x in self.ticks))

    def max_vis(self) -> Tuple[int, int, dict]:
        """(most enemies visible near our army in any sample, most of
        them standing on higher ground in any sample, the make-up at the
        first peak). One definition of 'on higher ground' everywhere:
        more than 1 height unit above the centre of our units."""
        best = (0, 0, {})
        for x in self.ticks:
            if x.get("vis", 0) > best[0]:
                best = (x["vis"], 0, x.get("vis_comp", {}))
        high = max((x.get("vis_high", 0) for x in self.ticks), default=0)
        return best[0], high, best[2]

    def pred(self) -> Optional[dict]:
        """The pre-fight prediction of the largest battle record."""
        if not self.starts:
            return None
        return max(self.starts, key=lambda b: sum(b["us"].values()))

    def centroid_series(self):
        out = []
        for s in self.states:
            if not s["us"]:
                continue
            ux = sum(u[2] for u in s["us"]) / len(s["us"])
            uy = sum(u[3] for u in s["us"]) / len(s["us"])
            th = None
            if s["them"]:
                th = (sum(u[2] for u in s["them"]) / len(s["them"]),
                      sum(u[3] for u in s["them"]) / len(s["them"]))
            out.append((s["t"], (ux, uy), th, len(s["us"])))
        return out

    def utilisation(self) -> Optional[dict]:
        tot = Counter()
        n = zero = 0
        for e in self.ends:
            for u in (e.get("units") or {}).values():
                a = float(u.get("alive_s", 0) or 0)
                if a <= 0:
                    continue
                n += 1
                tot["alive"] += a
                for k in ("motion_pct", "attack_pct", "idle_pct"):
                    tot[k] += a * float(u.get(k, 0) or 0)
                if float(u.get("dmg_dealt", 0) or 0) <= 0:
                    zero += 1
        if n == 0 or tot["alive"] <= 0:
            return None
        return dict(n=n, zero=zero,
                    motion=tot["motion_pct"] / tot["alive"],
                    attack=tot["attack_pct"] / tot["alive"],
                    idle=tot["idle_pct"] / tot["alive"])

    def micro(self, replay: Optional["ReplayData"]) -> Optional[dict]:
        """Unit-time classes from mining/gamerec_micro.py (the same
        measures as the record tables): firing with a tracked enemy in
        range, in range with the weapon ready but not firing, walking
        toward / away, standing. Adds
          inr_fire   of the unit-time with an enemy in range, the share
                     spent firing
          rows       one dict per sample (n_w, n_fire, n_inr, cls)."""
        if getattr(self, "_micro", None) is not None:
            return self._micro or None
        self._micro = False
        if not self.states:
            return None
        try:
            from . import gamerec_micro as gm
            by = defaultdict(list)
            for s in self.states:
                by[s["battle_id"]].append(s)
            frags = [{"id": b, "states": rows, "dmg": []}
                     for b, rows in sorted(by.items(),
                                           key=lambda kv: kv[1][0]["t"])]
            r = gm.analyse(frags, replay.died_index() if replay else None,
                           self.t0)
            m = dict(r["micro"])
            m["rows"] = r["rows"]
            # ONE base for every share: the samples of our tracked weapon
            # units while a tracked enemy was alive. The six states are
            # mutually exclusive and sum to 100%.
            cnt = Counter()
            for row in r["rows"]:
                for k in STATES:
                    cnt[k] += row["cls"].get(k, 0)
            base = sum(cnt.values())
            m["base"] = base
            m["counts"] = dict(cnt)
            m["st"] = ({k: cnt[k] / base for k in STATES} if base else None)
            if base:
                assert abs(sum(m["st"].values()) - 1.0) < 1e-6
                assert all(0.0 <= v <= 1.0 for v in m["st"].values())
            fi, ho = cnt["fire_in"], cnt["hold"]
            m["in_range"] = (fi + ho) / base if base else None
            m["inr_fire"] = fi / (fi + ho) if fi + ho >= 4 else None
            m["n_them"] = len(self.their_tags())
            self._micro = m
        except Exception as e:
            print(f"[game_story] micro measures unavailable: "
                  f"{type(e).__name__}: {e}")
        return self._micro or None

    def coverage(self, replay: Optional["ReplayData"]) -> dict:
        """How much of our army the bot's battle record followed."""
        tags = self.our_tags()
        n = len(tags)
        army = sum(replay.army_at(1, self.td0 - 1).values()) if replay else n
        dead = [u for u in self.deaths if u.pid == 1 and u.kind == "army"]
        dead_tr = sum(1 for u in dead if u.uid + TAG_OFFSET in tags)
        tot = max(army, n, 1)
        return dict(tracked=n, army=tot, army_start=army, share=n / tot,
                    dead=len(dead), dead_tracked=dead_tr)

    def focus(self, replay: Optional[ReplayData]) -> Optional[dict]:
        """How concentrated our fire was, from the HP of the enemy units
        the bot tracked: share of the damage that landed on units which
        then died, and how many enemy units were being hurt at once."""
        by_bid = defaultdict(list)
        for s in self.states:
            by_bid[s["battle_id"]].append(s)
        total = on_dead = 0.0
        hit_counts = []
        tracked = set()
        for rows in by_bid.values():
            for a, b in zip(rows, rows[1:]):
                prev = {u[0]: u for u in a["them"]}
                cur = {u[0]: u for u in b["them"]}
                tracked.update(prev)
                n_hit = 0
                for tag, pu in prev.items():
                    hp0 = pu[4] + pu[5]
                    cu = cur.get(tag)
                    died_t = None
                    if replay is not None:
                        ru = replay.units.get(tag - TAG_OFFSET)
                        if ru is not None:
                            died_t = ru.died
                    if cu is not None:
                        d = max(0.0, hp0 - (cu[4] + cu[5]))
                    elif died_t is not None and died_t <= b["t"] + 2.0:
                        d = hp0
                    else:
                        d = 0.0
                    if d > 0:
                        n_hit += 1
                        total += d
                        if died_t is not None and died_t <= self.t1 + 3.0:
                            on_dead += d
                if prev:
                    hit_counts.append(n_hit)
        if total < 100 or len(tracked) < 3:
            return None
        hc = [h for h in hit_counts if h > 0]
        return dict(total=total, share_on_killed=on_dead / total,
                    avg_targets=(sum(hc) / len(hc)) if hc else 0.0,
                    tracked=len(tracked))


def _cluster(deaths: List[RUnit], gap: float, dmax: float) -> List[Fight]:
    """Group deaths that follow each other within `gap` seconds and lie
    within `dmax` of the place where the group began."""
    out: List[Fight] = []
    open_: List[Fight] = []
    for u in deaths:
        p = (u.dx, u.dy)
        best = None
        for f in open_:
            if u.died - f.t1 > gap:
                continue
            d = dist(p, f.anchor)
            if d <= dmax and (best is None or d < best[0]):
                best = (d, f)
        if best is None:
            f = Fight()
            f.t0 = u.died
            f.anchor = p
            out.append(f)
            open_.append(f)
        else:
            f = best[1]
        f.deaths.append(u)
        f.t1 = u.died
        if len(f.deaths) <= 10:
            f.anchor = (sum(d.dx for d in f.deaths) / len(f.deaths),
                        sum(d.dy for d in f.deaths) / len(f.deaths))
        open_ = [x for x in open_ if u.died - x.t1 <= gap]
    return out


def build_fights(game, replay: Optional[ReplayData]) -> List[Fight]:
    """Cluster real deaths in time and space, then attach the bot's
    battle records. Without a replay, fall back to the log's records."""
    starts = {e["battle_id"]: e for e in game.by.get("battle_start", [])}
    ends = {e["battle_id"]: e for e in game.by.get("battle_end", [])}
    ticks = defaultdict(list)
    for e in game.by.get("battle_tick", []):
        ticks[e["battle_id"]].append(e)
    states = defaultdict(list)
    for e in game.by.get("unit_state", []):
        states[e["battle_id"]].append(e)
    span = {}
    for bid, s in starts.items():
        t1 = s["t"]
        if bid in ends:
            t1 = ends[bid]["t"]
        elif ticks[bid]:
            t1 = ticks[bid][-1]["t"]
        span[bid] = (s["t"], t1, s.get("xy"))

    fights: List[Fight] = []
    if replay is not None:
        deaths = replay.deaths()
        # 1. battles: army units dying close together in time and space
        clashes = _cluster([u for u in deaths if u.kind == "army"],
                           BATTLE_GAP_S, BATTLE_DIST)
        battles = [f for f in clashes if len(f.deaths) >= 3]
        pool = [u for f in clashes if len(f.deaths) < 3 for u in f.deaths]
        # 2. workers / buildings that died inside a battle belong to it
        for u in deaths:
            if u.kind == "army":
                continue
            home = None
            for f in battles:
                if f.t0 - 4 <= u.died <= f.t1 + 4 and dist(
                        (u.dx, u.dy), f.anchor) <= 28:
                    home = f
                    break
            if home is not None:
                home.deaths.append(u)
            else:
                pool.append(u)
        # 3. the rest: raids on workers / buildings and small skirmishes
        pool.sort(key=lambda u: u.died)
        fights = battles + _cluster(pool, FIGHT_GAP_S, FIGHT_DIST)
        for f in fights:
            f.deaths.sort(key=lambda u: u.died)
            f.t0, f.t1 = f.deaths[0].died, f.deaths[-1].died
            f.xy = (sum(d.dx for d in f.deaths) / len(f.deaths),
                    sum(d.dy for d in f.deaths) / len(f.deaths))
            if f in battles:
                f.kind = "battle"
            elif any(d.kind != "army" for d in f.deaths):
                f.kind = "raid"
            else:
                f.kind = "skirmish"
        # attach the bot's battle rows one by one: a single engagement
        # record can run for minutes and pass through several fights
        def _home(t, xy):
            best = None
            for f in fights:
                if not (f.t0 - 8 <= t <= f.t1 + 5):
                    continue
                d = dist(xy, f.xy) if xy else 0.0
                if d <= 36 and (best is None or d < best[0]):
                    best = (d, f)
            return best[1] if best else None

        for bid, rows in ticks.items():
            for x in rows:
                f = _home(x["t"], x.get("us_xy"))
                if f is not None:
                    f.ticks.append(x)
                    if bid not in f.bids:
                        f.bids.append(bid)
        for bid, rows in states.items():
            for x in rows:
                if not x["us"]:
                    continue
                c = (sum(u[2] for u in x["us"]) / len(x["us"]),
                     sum(u[3] for u in x["us"]) / len(x["us"]))
                f = _home(x["t"], c)
                if f is not None:
                    f.states.append(x)
                    if bid not in f.bids:
                        f.bids.append(bid)
        for bid, (b0, b1, bxy) in span.items():
            f = _home(b0, bxy) or _home(b0 + 4, bxy)
            if f is not None and bid not in f.bids:
                f.bids.append(bid)
    else:
        for b in game.battles:
            f = Fight()
            f.t0, f.t1, f.xy = b["t"], b["t_end"], tuple(b.get("xy") or (0, 0))
            for bid, (b0, b1, _) in span.items():
                if b0 >= f.t0 - 0.1 and b1 <= f.t1 + 0.1:
                    f.bids.append(bid)
                    f.ticks.extend(ticks[bid])
                    f.states.extend(states[bid])
            fights.append(f)

    for f in fights:
        f.bids.sort()
        for bid in f.bids:
            f.starts.append(starts[bid])
            if bid in ends:
                f.ends.append(ends[bid])
        f.ticks.sort(key=lambda e: e["t"])
        f.states.sort(key=lambda e: e["t"])
        f.td0, f.td1 = f.t0, f.t1          # first / last death
        rows_t = [e["t"] for e in f.ticks] + [e["t"] for e in f.states]
        if rows_t:
            f.t0 = min(f.t0, min(rows_t))
            f.t1 = max(f.t1, max(rows_t))
    fights.sort(key=lambda f: f.t0)
    for i, f in enumerate(fights):
        f.no = i + 1
    return fights


# ── map ───────────────────────────────────────────────────────────────

def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", (s or "").lower())


def load_terrain(map_name: str) -> Optional[dict]:
    import numpy as np
    want = _norm(map_name)
    for f in glob.glob(os.path.join(ROOT, "maps", "_terrain_cache", "*.npz")):
        if _norm(os.path.basename(f)[:-4]) == want:
            try:
                d = np.load(f)
                return dict(terrain=d["terrain"], pathing=d["pathing"])
            except Exception:
                return None
    return None


def load_mapfacts(map_name: str, home) -> Tuple[Optional[dict], Optional[dict]]:
    """(our side, enemy side) of pro_defense_mapfacts.json: main, ramp
    top/bottom, wall slots, natural."""
    try:
        d = json.load(open(os.path.join(ROOT, "pro_defense_mapfacts.json")))
    except Exception:
        return None, None
    ent = d.get(_norm(map_name))
    if not ent or not home:
        return None, None
    ent = sorted(ent, key=lambda e: dist(e["start"], home))
    ours = ent[0] if dist(ent[0]["start"], home) < 12 else None
    theirs = ent[1] if len(ent) > 1 else None
    return ours, theirs


class Landmarks:
    """Named places used to say where something happened."""

    def __init__(self, game, replay: Optional[ReplayData]):
        self.home = tuple(game.home) if game.home else None
        self.ours, self.theirs = load_mapfacts(game.map, self.home)
        self.our_bases: List[Tuple[float, Tuple[float, float]]] = []
        self.enemy_bases: List[Tuple[float, Tuple[float, float], Optional[float]]] = []
        if replay is not None:
            # a town hall rebuilt on the same spot is the same base
            for u in replay.townhalls(1):
                p = (u.x + 0.5, u.y + 0.5)
                if not any(dist(p, q) <= 5 for _, q in self.our_bases):
                    self.our_bases.append((u.t0, p))
            for u in replay.townhalls(2):
                p = (u.x + 0.5, u.y + 0.5)
                for i, (t0, q, died) in enumerate(self.enemy_bases):
                    if dist(p, q) <= 5:
                        self.enemy_bases[i] = (t0, q, u.died if (
                            died is not None) else None)
                        break
                else:
                    self.enemy_bases.append((u.t0, p, u.died))
        if not self.our_bases and self.home:
            self.our_bases.append((0.0, self.home))
            for e in game.by.get("expand", []):
                if e.get("xy"):
                    self.our_bases.append((e["t"], tuple(e["xy"])))
        if self.home is None and self.our_bases:
            self.home = self.our_bases[0][1]
        self.enemy_main = None
        if self.enemy_bases:
            self.enemy_main = self.enemy_bases[0][1]
        elif self.theirs:
            self.enemy_main = tuple(self.theirs["start"])
        self.enemy_ramp = tuple(self.theirs["ramp_top"]) if self.theirs else None
        self.our_ramp = tuple(self.ours["ramp_top"]) if self.ours else None
        self.our_natural = tuple(self.ours["natural"]) if self.ours else None
        self.enemy_natural = tuple(self.theirs["natural"]) if self.theirs else None
        ai = game.by.get("approach_init", [])
        self.staging = tuple(ai[0]["staging"]) if ai else None
        if ai and self.enemy_ramp is None:
            self.enemy_ramp = tuple(ai[0]["ramp_top"])

    @staticmethod
    def base_name(i: int) -> str:
        return ["main", "natural", "3rd base", "4th base", "5th base",
                "6th base", "7th base", "8th base", "9th base"][i] \
            if i < 9 else f"base {i + 1}"

    def nearest_own_base(self, xy, t: float, lead: float = 1.0):
        best = None
        for i, (t0, p) in enumerate(self.our_bases):
            if t0 > t + lead:
                continue
            d = dist(xy, p)
            if best is None or d < best[0]:
                best = (d, i, p)
        return best

    def nearest_enemy_base(self, xy, t: float = 1e9):
        """Nearest place where the enemy ever had a town hall. A place
        keeps its name after the base is destroyed (and before it is
        built), so the same spot is always called the same thing."""
        best = None
        for i, (t0, p, died) in enumerate(self.enemy_bases):
            d = dist(xy, p)
            if best is None or d < best[0]:
                best = (d, i, p, t0)
        if best is None and self.enemy_main:
            best = (dist(xy, self.enemy_main), 0, self.enemy_main, 0.0)
        return best

    def _own_site(self, xy):
        best = None
        for i, (t0, p) in enumerate(self.our_bases):
            d = dist(xy, p)
            if best is None or d < best[0]:
                best = (d, i, p, t0)
        return best

    def side(self, xy, t: float) -> str:
        """'home' / 'enemy' / 'mid'. Home needs a base of ours that
        exists at that time; the enemy's ground is by position."""
        o = self.nearest_own_base(xy, t, lead=30.0)
        e = self.nearest_enemy_base(xy)
        if o and o[0] <= 22 and (not e or o[0] <= e[0]):
            return "home"
        if e and e[0] <= 22:
            return "enemy"
        return "mid"

    def where(self, xy, t: float) -> str:
        o = self._own_site(xy)
        e = self.nearest_enemy_base(xy)

        def own(i, t0):
            return (f"our {self.base_name(i)}" if t0 <= t + 30 else
                    f"the site of our later {self.base_name(i)}")
        if o and o[0] <= 16 and (not e or o[0] <= e[0]):
            return f"at {own(o[1], o[3])}"
        later = bool(e) and e[3] > t + 30
        if e and e[0] <= 16:
            return (f"at the site of the enemy's later "
                    f"{self.base_name(e[1])}" if later else
                    f"at the enemy {self.base_name(e[1])}")
        if o and o[0] <= 26 and (not e or o[0] <= e[0]):
            return f"just outside {own(o[1], o[3])}"
        if e and e[0] <= 26 and not later:
            return f"just outside the enemy {self.base_name(e[1])}"
        bits = []
        ob = self.nearest_own_base(xy, t, lead=30.0)
        if ob:
            bits.append(f"{ob[0]:.0f} tiles from our {self.base_name(ob[1])}")
        if self.enemy_ramp:
            bits.append(f"{dist(xy, self.enemy_ramp):.0f} from the enemy "
                        f"main ramp")
        elif e:
            bits.append(f"{e[0]:.0f} from the enemy {self.base_name(e[1])}")
        if later and e[0] <= 30:
            bits.append(f"{e[0]:.0f} from where the enemy later built its "
                        f"{self.base_name(e[1])}")
        return "mid-map (" + ", ".join(bits) + ")"


# ── structures ────────────────────────────────────────────────────────

def lp_request_since(game, what: str, t: float) -> Optional[float]:
    """Since when had the planner (lp_solve rows) been asking for
    `what` (upper-case name) continuously up to time t? None = it was
    not asking at t."""
    rows = [r for r in game.by.get("lp_solve", []) if r["t"] <= t + 0.5]
    if not rows:
        return None

    def asks(r):
        return what in r.get("build_structs", []) or what in r.get(
            "build_addons", [])
    # allow the request to have lapsed a few seconds before the start
    i = len(rows) - 1
    while i >= 0 and not asks(rows[i]) and t - rows[i]["t"] < 12:
        i -= 1
    if i < 0 or not asks(rows[i]):
        return None
    since = rows[i]["t"]
    while i > 0:
        prev = rows[i - 1]
        if asks(prev):
            since = prev["t"]
            i -= 1
        elif rows[i]["t"] - prev["t"] <= 8 and i > 1 and asks(rows[i - 2]):
            i -= 1          # a short gap in the request
        else:
            break
    return since


def lp_request_spans(game, what: str) -> List[Tuple[float, float]]:
    """Intervals during which the planner was asking for `what`."""
    rows = game.by.get("lp_solve", [])
    spans = []
    cur = None
    for i, r in enumerate(rows):
        t_next = rows[i + 1]["t"] if i + 1 < len(rows) else r["t"] + 3
        on = what in r.get("build_structs", []) or what in r.get(
            "build_addons", [])
        if on:
            if cur is None:
                cur = [r["t"], t_next]
            else:
                cur[1] = t_next
        elif cur is not None:
            spans.append(tuple(cur))
            cur = None
    if cur is not None:
        spans.append(tuple(cur))
    # merge spans separated by short gaps
    out = []
    for s in spans:
        if out and s[0] - out[-1][1] <= 10:
            out[-1] = (out[-1][0], s[1])
        else:
            out.append(s)
    return out


def build_structures(game, replay: Optional[ReplayData],
                     lm: Landmarks) -> List[dict]:
    """Our buildings in the order they were started. Start/finish/death
    from the replay; exact position from the log when it matches."""
    log_rows = [dict(r) for r in game.by.get("build", [])
                if r.get("kind_built") == "structure"]
    out = []
    if replay is not None:
        used = set()
        for u in replay.structures(1):
            nm = canon(u.name0)
            if u.t0 <= 0.5 and nm in TOWNHALLS:
                continue                      # the starting Command Center
            xy = (float(u.x), float(u.y))
            match = None
            for i, r in enumerate(log_rows):
                if i in used or canon(r["what"]) != nm or not r.get("xy"):
                    continue
                if abs(r["xy"][0] - u.x) <= 1.6 and abs(r["xy"][1] - u.y) <= 1.6 \
                        and r["t"] >= u.t0 - 1:
                    match = i
                    break
            if match is not None:
                used.add(match)
                xy = tuple(log_rows[match]["xy"])
            morph = [c for c in u.changes
                     if canon(c[1]) in ("OrbitalCommand", "PlanetaryFortress")]
            out.append(dict(name=nm, what=u.name0.upper(), t_start=u.t0,
                            t_done=u.done, t_died=u.died, xy=xy,
                            killed_by=u.kname, morph=morph[0] if morph else None))
    else:
        for r in log_rows:
            out.append(dict(name=canon(r["what"]), what=r["what"],
                            t_start=None, t_done=r["t"], t_died=None,
                            xy=tuple(r["xy"]) if r.get("xy") else None,
                            killed_by=None, morph=None))
    out.sort(key=lambda s: (s["t_start"] if s["t_start"] is not None
                            else s["t_done"]))
    for i, s in enumerate(out):
        s["no"] = i + 1
        t = s["t_start"] if s["t_start"] is not None else s["t_done"]
        s["t"] = t
        s["req_since"] = lp_request_since(game, s["what"], t)
        if s["xy"] is not None:
            # a base whose Command Center starts within 90 s counts
            nb = lm.nearest_own_base(s["xy"], t, lead=90.0)
            # a new Command Center is its own base: measure to the others
            if s["name"] in TOWNHALLS:
                others = [(dist(s["xy"], p), j, p)
                          for j, (t0, p) in enumerate(lm.our_bases)
                          if dist(s["xy"], p) > 3 and t0 <= t + 1]
                nb = min(others) if others else nb
            s["base_d"] = nb[0] if nb else None
            s["base_i"] = nb[1] if nb else None
        else:
            s["base_d"] = s["base_i"] = None
    return out
