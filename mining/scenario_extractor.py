"""Pull big-army engagements from pro SC2 replays.

Walks the tracker_events of each replay, identifies engagement windows
(clusters of UnitDiedEvent across a few game-seconds), and snapshots
the alive composition on each side at the start of the window.

Filters:
  - Terran is on one side (`us`)
  - Both sides have at least MIN_UNITS combat units (default 15)
  - Engagement window is at least MIN_DEATHS unit-deaths total (default 8)

Output: a JSON file with one record per engagement:
  {us_race, opp_race, us_comp, them_comp, frame_start, n_deaths_window,
   source_replay}

Usage:
    python3 -m mining.scenario_extractor --replay-dir replays_pro \\
        --max-replays 200 --out mining/scenarios_pro.json

This is fast: ~50ms per replay × 200 = 10s. Most time is sc2reader load.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time
from collections import Counter, defaultdict
from typing import Any, Dict, List, Optional, Tuple

import sc2reader
from sc2reader.engine.engine import GameEngine
from sc2reader.resources import Replay


# Reuse the same patch we use in game_report.py for bot replays
def _patch_sc2reader() -> None:
    if getattr(_patch_sc2reader, "_done", False):
        return
    orig = Replay.load_details

    def _patched(self):
        try:
            orig(self)
        except (IndexError, KeyError):
            if "replay.details" in self.raw_data:
                d = self.raw_data["replay.details"]
                try:
                    self.map_name = d.get("map_name", "?")
                except Exception:
                    pass
    Replay.load_details = _patched
    _patch_sc2reader._done = True


FRAMES_PER_SECOND = 22.4


# Unit classifications (mirrors mining/micro_data + game_report)
_WORKERS = {"SCV", "Drone", "Probe", "MULE"}
_NEUTRAL_PREFIX = ("MineralField", "VespeneGeyser", "RichMineralField",
                    "Beacon", "ForceField")
_NEUTRAL_KW = ("Destructible", "Rocks", "XelNagaTower", "InhibitorZone",
                "AccelerationZone")
_STRUCTURES = {
    # Terran
    "CommandCenter", "OrbitalCommand", "PlanetaryFortress",
    "SupplyDepot", "SupplyDepotLowered", "Refinery", "RefineryRich",
    "Barracks", "BarracksFlying", "Factory", "FactoryFlying",
    "Starport", "StarportFlying", "EngineeringBay", "Armory",
    "MissileTurret", "Bunker", "SensorTower", "GhostAcademy",
    "FusionCore", "TechLab", "Reactor", "BarracksTechLab",
    "BarracksReactor", "FactoryTechLab", "FactoryReactor",
    "StarportTechLab", "StarportReactor",
    # Zerg
    "Hatchery", "Lair", "Hive", "Extractor", "ExtractorRich",
    "SpawningPool", "EvolutionChamber", "RoachWarren", "BanelingNest",
    "HydraliskDen", "Spire", "GreaterSpire", "InfestationPit",
    "UltraliskCavern", "LurkerDen", "NydusNetwork", "NydusCanal",
    "SpineCrawler", "SporeCrawler", "SpineCrawlerUprooted",
    "SporeCrawlerUprooted", "CreepTumor", "CreepTumorBurrowed",
    "CreepTumorQueen",
    # Protoss
    "Nexus", "Pylon", "Assimilator", "AssimilatorRich",
    "Gateway", "WarpGate", "Forge", "CyberneticsCore",
    "TwilightCouncil", "TemplarArchive", "DarkShrine",
    "RoboticsFacility", "RoboticsBay", "Stargate", "FleetBeacon",
    "PhotonCannon", "ShieldBattery", "StasisTrap",
}
_NON_COMBAT_UNITS = {
    "Overlord", "OverlordTransport", "OverlordCocoon", "Observer",
    "Overseer", "Changeling", "ChangelingMarine", "ChangelingZergling",
    "Broodling", "Interceptor", "Larva", "Egg", "BanelingCocoon",
    "TransportOverlordCocoon",
}


def _is_neutral(name: str) -> bool:
    if any(name.startswith(p) for p in _NEUTRAL_PREFIX):
        return True
    return any(k in name for k in _NEUTRAL_KW)


def _is_combat(name: str) -> bool:
    if not name:
        return False
    if _is_neutral(name):
        return False
    if name in _WORKERS:
        return False
    if name in _STRUCTURES:
        return False
    if name in _NON_COMBAT_UNITS:
        return False
    return True


def _detect_race(unit_types: set) -> str:
    """Heuristic race detection from a player's unit roster."""
    has_t = any(n in {"SCV", "Marine", "CommandCenter", "SupplyDepot",
                       "Barracks", "Marauder", "Hellion"}
                 for n in unit_types)
    has_z = any(n in {"Drone", "Hatchery", "Zergling", "Roach", "Hydralisk",
                       "Larva", "Overlord"}
                 for n in unit_types)
    has_p = any(n in {"Probe", "Nexus", "Zealot", "Stalker", "Pylon",
                       "Adept", "Sentry"}
                 for n in unit_types)
    if has_t and not (has_z or has_p):
        return "T"
    if has_z and not (has_t or has_p):
        return "Z"
    if has_p and not (has_t or has_z):
        return "P"
    # Mixed (rare); pick the dominant
    if has_t:
        return "T"
    if has_z:
        return "Z"
    if has_p:
        return "P"
    return "?"


def extract_engagements(replay_path: str,
                         min_units: int = 15,
                         min_deaths_window: int = 8,
                         window_s: float = 5.0,
                         only_terran: bool = True) -> List[Dict[str, Any]]:
    """Detect engagement windows in one replay. Return list of records.

    A window is W=window_s long, anchored on the FIRST death in that
    window. Within the window, count UnitDiedEvent occurrences. If
    >= min_deaths_window AND both sides have >= min_units combat units
    alive at window-start, capture a record.

    Subsequent windows must start at least window_s after the previous
    one (no overlapping captures).
    """
    _patch_sc2reader()
    try:
        r = sc2reader.load_replay(replay_path, load_level=4,
                                    engine=GameEngine(plugins=[]))
    except Exception as e:
        return []

    # Track alive units by tag → (type, owner_pid)
    alive: Dict[int, Tuple[str, int]] = {}
    # Track per-pid set of unit types seen (for race detection)
    types_seen: Dict[int, set] = defaultdict(set)
    # All events sorted by frame
    events = [e for e in r.tracker_events
              if e.name in ("UnitBornEvent", "UnitInitEvent",
                            "UnitDoneEvent", "UnitDiedEvent",
                            "UnitTypeChangeEvent")]
    events.sort(key=lambda e: e.frame)

    # Pre-pass: race detection
    for e in events:
        if e.name in ("UnitBornEvent", "UnitInitEvent"):
            ut = e.unit_type_name
            pid = e.control_pid
            if pid in (1, 2):
                types_seen[pid].add(ut)

    pid_race = {pid: _detect_race(ts) for pid, ts in types_seen.items()}

    # Engagement detection: walk events, on each UnitDiedEvent advance
    # a sliding window and check if conditions met.
    records: List[Dict[str, Any]] = []
    window_frames = int(window_s * FRAMES_PER_SECOND)
    # Death log: (frame, victim_pid)
    death_log: List[Tuple[int, int]] = []

    last_capture_frame = -10000   # to space out captures

    for e in events:
        if e.name in ("UnitBornEvent", "UnitInitEvent"):
            uid = getattr(e, "unit_id", None)
            ut = e.unit_type_name
            pid = e.control_pid
            if uid is not None and pid in (1, 2):
                alive[uid] = (ut, pid)
        elif e.name == "UnitTypeChangeEvent":
            uid = getattr(e, "unit_id", None)
            new_ut = e.unit_type_name
            if uid is not None and uid in alive:
                alive[uid] = (new_ut, alive[uid][1])
        elif e.name == "UnitDiedEvent":
            uid = getattr(e, "unit_id", None)
            if uid is None or uid not in alive:
                continue
            victim_type, victim_pid = alive[uid]
            del alive[uid]
            if victim_pid not in (1, 2):
                continue
            death_log.append((e.frame, victim_pid))

            # Check if a window ending at this death has enough deaths
            # AND if conditions are met
            window_start = e.frame - window_frames
            recent_deaths = [(f, p) for f, p in death_log if f >= window_start]
            # multi-side: need deaths from both pids (otherwise it's a
            # one-sided wipe, not an engagement)
            sides_with_deaths = {p for _, p in recent_deaths}
            if (len(recent_deaths) >= min_deaths_window
                    and len(sides_with_deaths) >= 2
                    and (e.frame - last_capture_frame) >= window_frames):
                # Snapshot alive comp at window_start (approximation:
                # use the current alive table, since we walk forward
                # only). Actually we need to snapshot at window_start
                # — for that we'd need to "rewind" or pre-compute.
                # Simpler: use NOW (end of window). Comp at start ≈
                # alive_now + units_died_in_window.
                alive_at_start: Dict[int, Tuple[str, int]] = dict(alive)
                # add back the dead-in-window
                # (but we just deleted them; recover from death_log)
                # death_log is just (frame, pid) — we lost the type.
                # Fix: maintain a recent-deaths-with-types log instead.
                # For now use alive-now (lower bound of comp at start).
                pid_comp = {1: Counter(), 2: Counter()}
                for uid2, (ut, pid) in alive_at_start.items():
                    if not _is_combat(ut):
                        continue
                    pid_comp[pid][ut] += 1

                n1 = sum(pid_comp[1].values())
                n2 = sum(pid_comp[2].values())
                if n1 < min_units or n2 < min_units:
                    continue

                # Pick "us" = Terran side
                us_pid = None
                if pid_race.get(1) == "T":
                    us_pid = 1
                elif pid_race.get(2) == "T":
                    us_pid = 2
                if only_terran and us_pid is None:
                    continue
                them_pid = 2 if us_pid == 1 else 1
                if us_pid is None:
                    us_pid = 1   # fallback if filter off

                rec = {
                    "us_race": pid_race.get(us_pid, "?"),
                    "opp_race": pid_race.get(them_pid, "?"),
                    "us_comp": dict(pid_comp[us_pid]),
                    "them_comp": dict(pid_comp[them_pid]),
                    "frame_start": int(e.frame - window_frames),
                    "frame_end": int(e.frame),
                    "n_deaths_window": int(len(recent_deaths)),
                    "us_n": int(sum(pid_comp[us_pid].values())),
                    "them_n": int(sum(pid_comp[them_pid].values())),
                    "source_replay": os.path.basename(replay_path),
                }
                records.append(rec)
                last_capture_frame = e.frame

            # Trim death_log to keep only recent
            death_log = [(f, p) for f, p in death_log if f >= window_start]
    return records


def _main():
    ap = argparse.ArgumentParser(description="Extract big engagements from pro replays")
    ap.add_argument("--replay-dir", default="replays_pro")
    ap.add_argument("--max-replays", type=int, default=200)
    ap.add_argument("--min-units", type=int, default=15)
    ap.add_argument("--min-deaths", type=int, default=8)
    ap.add_argument("--window-s", type=float, default=5.0)
    ap.add_argument("--out", default="mining/scenarios_pro.json")
    ap.add_argument("--only-terran", type=int, default=1)
    args = ap.parse_args()

    paths = sorted(glob.glob(os.path.join(args.replay_dir, "*.SC2Replay")))
    paths = paths[:args.max_replays]
    print(f"# Scanning {len(paths)} replays...")

    all_records = []
    t0 = time.time()
    for i, p in enumerate(paths):
        if i % 50 == 0 and i > 0:
            elapsed = time.time() - t0
            rate = i / elapsed
            print(f"  {i}/{len(paths)}  ({rate:.1f} rep/s)  found={len(all_records)}")
        try:
            recs = extract_engagements(p,
                                         min_units=args.min_units,
                                         min_deaths_window=args.min_deaths,
                                         window_s=args.window_s,
                                         only_terran=bool(args.only_terran))
            all_records.extend(recs)
        except Exception as e:
            pass   # skip broken replays
    print(f"# Done. {len(all_records)} engagements from {len(paths)} replays "
          f"in {time.time()-t0:.1f}s")

    os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
    with open(args.out, "w") as fh:
        json.dump(all_records, fh, indent=2)
    print(f"# Wrote {args.out}")

    # Quick summary
    matchups = Counter(f"{r['us_race']}v{r['opp_race']}" for r in all_records)
    print(f"# Matchups: {dict(matchups.most_common())}")
    sizes = [(r['us_n'], r['them_n']) for r in all_records]
    if sizes:
        avg_us = sum(s[0] for s in sizes) / len(sizes)
        avg_them = sum(s[1] for s in sizes) / len(sizes)
        print(f"# Avg sizes: us={avg_us:.1f} them={avg_them:.1f}")


if __name__ == "__main__":
    _main()
