"""gamerec_data — unit tables shared by the game-record builder.

COST gives (minerals, gas, category) per unit type, keyed by the
upper-case type name (the bot log's `MARINE` and the replay's `Marine`
both normalise to it). Categories:

    A  army unit          W  worker
    S  structure          X  ignored (larva, eggs, summons, beacons)

Costs are the full cost of the unit as it stands (a Ravager includes its
Roach, an Orbital its Command Center). `gamerec build` checks the table
against the replay's own resources-lost counters and reports the gap.
"""

from __future__ import annotations

from typing import Dict, Tuple

from . import micro_data as md

FPS = 22.4
TAG_OFFSET = 1 << 32          # bot unit tag = replay unit id + 2**32

_A, _W, _S, _X = "A", "W", "S", "X"

COST: Dict[str, Tuple[int, int, str]] = {
    # ── Terran units
    "SCV": (50, 0, _W), "MULE": (0, 0, _X),
    "MARINE": (50, 0, _A), "MARAUDER": (100, 25, _A),
    "REAPER": (50, 50, _A), "GHOST": (150, 125, _A),
    "HELLION": (100, 0, _A), "HELLIONTANK": (100, 0, _A),
    "WIDOWMINE": (75, 25, _A), "CYCLONE": (125, 50, _A),
    "SIEGETANK": (150, 125, _A), "THOR": (300, 200, _A),
    "VIKINGFIGHTER": (150, 75, _A), "MEDIVAC": (100, 100, _A),
    "LIBERATOR": (150, 125, _A), "RAVEN": (100, 150, _A),
    "BANSHEE": (150, 100, _A), "BATTLECRUISER": (400, 300, _A),
    # ── Terran structures
    "COMMANDCENTER": (400, 0, _S), "ORBITALCOMMAND": (550, 0, _S),
    "PLANETARYFORTRESS": (550, 150, _S), "SUPPLYDEPOT": (100, 0, _S),
    "REFINERY": (75, 0, _S), "BARRACKS": (150, 0, _S),
    "ENGINEERINGBAY": (125, 0, _S), "BUNKER": (100, 0, _S),
    "MISSILETURRET": (100, 0, _S), "SENSORTOWER": (100, 50, _S),
    "FACTORY": (150, 100, _S), "GHOSTACADEMY": (150, 50, _S),
    "ARMORY": (150, 50, _S), "STARPORT": (150, 100, _S),
    "FUSIONCORE": (150, 150, _S),
    "TECHLAB": (50, 25, _S), "REACTOR": (50, 50, _S),
    "BARRACKSTECHLAB": (50, 25, _S), "BARRACKSREACTOR": (50, 50, _S),
    "FACTORYTECHLAB": (50, 25, _S), "FACTORYREACTOR": (50, 50, _S),
    "STARPORTTECHLAB": (50, 25, _S), "STARPORTREACTOR": (50, 50, _S),
    # ── Protoss units
    "PROBE": (50, 0, _W),
    "ZEALOT": (100, 0, _A), "STALKER": (125, 50, _A),
    "SENTRY": (50, 100, _A), "ADEPT": (100, 25, _A),
    "HIGHTEMPLAR": (50, 150, _A), "DARKTEMPLAR": (125, 125, _A),
    "ARCHON": (100, 300, _A), "OBSERVER": (25, 75, _A),
    "WARPPRISM": (250, 0, _A), "IMMORTAL": (275, 100, _A),
    "COLOSSUS": (300, 200, _A), "DISRUPTOR": (150, 150, _A),
    "PHOENIX": (150, 100, _A), "VOIDRAY": (250, 150, _A),
    "ORACLE": (150, 150, _A), "TEMPEST": (250, 175, _A),
    "CARRIER": (350, 250, _A), "MOTHERSHIP": (400, 400, _A),
    # ── Protoss structures
    "NEXUS": (400, 0, _S), "PYLON": (100, 0, _S),
    "ASSIMILATOR": (75, 0, _S), "GATEWAY": (150, 0, _S),
    "WARPGATE": (150, 0, _S), "FORGE": (150, 0, _S),
    "CYBERNETICSCORE": (150, 0, _S), "PHOTONCANNON": (150, 0, _S),
    "SHIELDBATTERY": (100, 0, _S), "TWILIGHTCOUNCIL": (150, 100, _S),
    "ROBOTICSFACILITY": (150, 100, _S), "STARGATE": (150, 150, _S),
    "TEMPLARARCHIVE": (150, 200, _S), "DARKSHRINE": (150, 150, _S),
    "ROBOTICSBAY": (150, 150, _S), "FLEETBEACON": (300, 200, _S),
    # ── Zerg units
    "DRONE": (50, 0, _W),
    "OVERLORD": (100, 0, _X), "OVERSEER": (150, 50, _X),
    "OVERLORDTRANSPORT": (125, 25, _X),
    "ZERGLING": (25, 0, _A), "BANELING": (50, 25, _A),
    "QUEEN": (150, 0, _A), "ROACH": (75, 25, _A),
    "RAVAGER": (100, 100, _A), "HYDRALISK": (100, 50, _A),
    "LURKERMP": (150, 150, _A), "MUTALISK": (100, 100, _A),
    "CORRUPTOR": (150, 100, _A), "BROODLORD": (300, 250, _A),
    "INFESTOR": (100, 150, _A), "SWARMHOSTMP": (100, 75, _A),
    "VIPER": (100, 200, _A), "ULTRALISK": (275, 200, _A),
    # ── Zerg structures
    "HATCHERY": (300, 0, _S), "LAIR": (450, 100, _S),
    "HIVE": (650, 250, _S), "EXTRACTOR": (25, 0, _S),
    "SPAWNINGPOOL": (200, 0, _S), "EVOLUTIONCHAMBER": (75, 0, _S),
    "ROACHWARREN": (150, 0, _S), "BANELINGNEST": (100, 50, _S),
    "SPINECRAWLER": (100, 0, _S), "SPORECRAWLER": (75, 0, _S),
    "HYDRALISKDEN": (100, 100, _S), "LURKERDENMP": (100, 150, _S),
    "INFESTATIONPIT": (100, 100, _S), "SPIRE": (200, 200, _S),
    "GREATERSPIRE": (300, 350, _S), "NYDUSNETWORK": (150, 150, _S),
    "NYDUSCANAL": (75, 75, _S), "ULTRALISKCAVERN": (150, 200, _S),
}

# Morphs and alternate modes count as the base type.
MERGE: Dict[str, str] = {
    "SIEGETANKSIEGED": "SIEGETANK", "VIKINGASSAULT": "VIKINGFIGHTER",
    "LIBERATORAG": "LIBERATOR", "WIDOWMINEBURROWED": "WIDOWMINE",
    "THORAP": "THOR", "SUPPLYDEPOTLOWERED": "SUPPLYDEPOT",
    "BARRACKSFLYING": "BARRACKS", "FACTORYFLYING": "FACTORY",
    "STARPORTFLYING": "STARPORT",
    "COMMANDCENTERFLYING": "COMMANDCENTER",
    "ORBITALCOMMANDFLYING": "ORBITALCOMMAND",
    "REFINERYRICH": "REFINERY", "ASSIMILATORRICH": "ASSIMILATOR",
    "EXTRACTORRICH": "EXTRACTOR",
    "WARPPRISMPHASING": "WARPPRISM", "OBSERVERSIEGEMODE": "OBSERVER",
    "LURKERMPBURROWED": "LURKERMP", "LURKERMPEGG": "LURKERMP",
    "BANELINGCOCOON": "BANELING", "RAVAGERCOCOON": "RAVAGER",
    "BROODLORDCOCOON": "BROODLORD", "OVERLORDCOCOON": "OVERSEER",
    "TRANSPORTOVERLORDCOCOON": "OVERLORDTRANSPORT",
    "OVERSEERSIEGEMODE": "OVERSEER",
    "SPINECRAWLERUPROOTED": "SPINECRAWLER",
    "SPORECRAWLERUPROOTED": "SPORECRAWLER",
    "SWARMHOSTBURROWEDMP": "SWARMHOSTMP",
}

TOWNHALL = {"COMMANDCENTER", "ORBITALCOMMAND", "PLANETARYFORTRESS",
            "NEXUS", "HATCHERY", "LAIR", "HIVE"}
PRODUCTION = {"BARRACKS", "FACTORY", "STARPORT", "GATEWAY", "WARPGATE",
              "ROBOTICSFACILITY", "STARGATE"}
STATIC_DEFENCE = {"BUNKER", "MISSILETURRET", "PLANETARYFORTRESS",
                  "PHOTONCANNON", "SHIELDBATTERY", "SPINECRAWLER",
                  "SPORECRAWLER"}
AIR = {"BANSHEE", "VOIDRAY", "MUTALISK", "BATTLECRUISER", "CARRIER",
       "LIBERATOR", "ORACLE", "TEMPEST", "BROODLORD", "PHOENIX",
       "CORRUPTOR", "VIKINGFIGHTER", "MEDIVAC", "RAVEN", "WARPPRISM",
       "OBSERVER", "VIPER", "MOTHERSHIP"}

SHORT = {
    "MARINE": "Mar", "MARAUDER": "Mrd", "MEDIVAC": "Med", "REAPER": "Rea",
    "SIEGETANK": "Tank", "VIKINGFIGHTER": "Vik", "LIBERATOR": "Lib",
    "BANSHEE": "Ban", "HELLION": "Hel", "HELLIONTANK": "Hbat",
    "CYCLONE": "Cyc", "THOR": "Thor", "GHOST": "Gho", "RAVEN": "Rav",
    "BATTLECRUISER": "BC", "WIDOWMINE": "Mine", "SCV": "SCV",
    "ZEALOT": "Zea", "STALKER": "Stk", "ADEPT": "Adp", "SENTRY": "Sen",
    "IMMORTAL": "Imm", "COLOSSUS": "Col", "ARCHON": "Arc",
    "HIGHTEMPLAR": "HT", "DARKTEMPLAR": "DT", "VOIDRAY": "VR",
    "PHOENIX": "Phx", "ORACLE": "Ora", "TEMPEST": "Tmp", "CARRIER": "Car",
    "DISRUPTOR": "Dis", "OBSERVER": "Obs", "WARPPRISM": "Prism",
    "PROBE": "Prb", "ZERGLING": "Ling", "BANELING": "Bane", "ROACH": "Rch",
    "RAVAGER": "Rvg", "HYDRALISK": "Hyd", "LURKERMP": "Lurk",
    "MUTALISK": "Muta", "CORRUPTOR": "Cor", "BROODLORD": "BL",
    "QUEEN": "Qn", "INFESTOR": "Inf", "ULTRALISK": "Ultra",
    "VIPER": "Vip", "SWARMHOSTMP": "SH", "DRONE": "Drn",
    # structures
    "SUPPLYDEPOT": "Depot", "COMMANDCENTER": "CC", "ORBITALCOMMAND": "Orbital",
    "PLANETARYFORTRESS": "PF", "BARRACKS": "Rax", "FACTORY": "Fact",
    "STARPORT": "Port", "BARRACKSTECHLAB": "RaxTech",
    "BARRACKSREACTOR": "RaxReact", "FACTORYTECHLAB": "FactTech",
    "FACTORYREACTOR": "FactReact", "STARPORTTECHLAB": "PortTech",
    "STARPORTREACTOR": "PortReact", "ENGINEERINGBAY": "EBay",
    "REFINERY": "Gas", "ASSIMILATOR": "Gas", "EXTRACTOR": "Gas",
    "MISSILETURRET": "Turret", "ARMORY": "Armory", "BUNKER": "Bunker",
    "GATEWAY": "Gate", "CYBERNETICSCORE": "Cyber",
    "TWILIGHTCOUNCIL": "Twilight", "TEMPLARARCHIVE": "Archives",
    "ROBOTICSFACILITY": "Robo", "ROBOTICSBAY": "RoboBay",
    "PHOTONCANNON": "Cannon", "SHIELDBATTERY": "Battery",
    "DARKSHRINE": "DarkShrine", "FLEETBEACON": "FleetBeacon",
    "SPAWNINGPOOL": "Pool", "HATCHERY": "Hatch", "ROACHWARREN": "RoachWarren",
    "BANELINGNEST": "BaneNest", "EVOLUTIONCHAMBER": "Evo",
    "HYDRALISKDEN": "HydraDen", "LURKERDENMP": "LurkerDen",
    "SPINECRAWLER": "Spine", "SPORECRAWLER": "Spore",
    "INFESTATIONPIT": "InfestPit", "TECHLAB": "TechLab",
    "REACTOR": "Reactor", "BASE2": "2nd base", "BASE3": "3rd base",
    "BASE4": "4th base", "BASE5": "5th base", "BASE6": "6th base",
}


def norm(name: str) -> str:
    """Upper-case type name with morphs folded into the base type."""
    n = (name or "").upper()
    if n.endswith("BURROWED") and n not in MERGE:
        n = n[:-8]
    return MERGE.get(n, n)


def cat(name: str) -> str:
    return COST.get(norm(name), (0, 0, _X))[2]


def value(name: str) -> int:
    c = COST.get(norm(name))
    return (c[0] + c[1]) if c else 0


def known(name: str) -> bool:
    return norm(name) in COST


def short(name: str, width: int = 6) -> str:
    n = norm(name)
    return SHORT.get(n, n.title()[:width])


def comp_str(comp: dict, limit: int = 6) -> str:
    """{'MARINE': 20, 'MARAUDER': 4} -> '20 Mar, 4 Mrd'."""
    if not comp:
        return "-"
    items = sorted(comp.items(), key=lambda kv: (-kv[1], kv[0]))
    s = ", ".join(f"{n} {short(k)}" for k, n in items[:limit])
    if len(items) > limit:
        s += f", +{sum(n for _, n in items[limit:])} other"
    return s


def weapon_range(name: str) -> float:
    return md.range_of((name or "").upper())


def dps(attacker: str, target: str) -> float:
    """Table DPS of attacker against target's armor class (no stim, no
    upgrades). 0 when the attacker cannot hit that target."""
    return md.effective_dps((attacker or "").upper(), (target or "").upper())


def mmss(t) -> str:
    if t is None:
        return "  -  "
    t = max(0, int(round(t)))
    return f"{t // 60}:{t % 60:02d}"
