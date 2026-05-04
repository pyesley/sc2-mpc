"""
Single-replay parser → list of (state, action) event rows.

Algorithm:
  - sc2reader gives us tracker events (UnitInitEvent, UnitDoneEvent,
    PlayerStatsEvent) and game events sorted by frame.
  - We stream them in order, maintaining a running state per player:
      * minerals, gas, supply_used (latest from PlayerStatsEvent)
      * structures_count: dict[type_name, int]
  - Each UnitInitEvent (start of construction or training) is recorded
    as one (state-at-event-time, action) row.
  - Worker training is included — early SCVs/Probes/Drones are macro
    decisions.

Output: one DataFrame row per recorded event, columns from
schema.EVENT_COLUMNS.

Why UnitInitEvent rather than UnitDoneEvent: the *decision* to build
happens at init time. Done time is when the unit pops, which is later
and conflates "what was decided at t" with "what state was at t".
"""

from __future__ import annotations

import os
from collections import defaultdict
from typing import Dict, List, Optional, Tuple

import sc2reader

from .schema import (
    ALL_STRUCTURES, ALL_UNITS, EVENT_COLUMNS, RACE_CODE,
    LATE_GAME_CUTOFF_SEC,
)


# Frames per second for SC2 tracker events (Faster game speed).
FPS = 22.4


def parse_replay(path: str) -> List[Dict]:
    """Returns a list of event dict rows. Empty list if replay can't
    be loaded or has < 2 players."""
    try:
        replay = sc2reader.load_replay(path, load_level=4)
    except Exception as e:
        # Bad replay (truncated, missing details, unsupported version, ...)
        return []

    if len(replay.players) < 2:
        return []

    # Map player slot (1, 2) → race string and Player object
    players = {}
    for p in replay.players:
        # sc2reader often calls slots .pid / .player_id. Use whichever exists.
        pid = getattr(p, "pid", None) or getattr(p, "player_id", None)
        if pid is None:
            continue
        race = getattr(p, "play_race", None) or getattr(p, "pick_race", None)
        if race not in RACE_CODE:
            continue
        players[pid] = {
            "race": RACE_CODE[race],
            "result": getattr(p, "result", None),  # "Win" / "Loss" / None
        }
    if len(players) < 2:
        return []

    pids = sorted(players.keys())
    if len(pids) != 2:
        return []
    p1, p2 = pids[0], pids[1]
    opp_of = {p1: p2, p2: p1}

    # Winner pid (or 0 if unknown)
    winner_pid = 0
    for pid, info in players.items():
        if info["result"] == "Win":
            winner_pid = pid
            break

    # Per-player running state
    running = {
        pid: {
            "minerals": 50.0,    # SC2 starting resources
            "gas": 0.0,
            "supply_used": 12,   # 12 workers + 0 army at game start
            "structures": defaultdict(int),
        }
        for pid in pids
    }
    # The starting CC counts as one structure built
    for pid in pids:
        running[pid]["structures"]["CommandCenter" if players[pid]["race"] == "T"
                                    else ("Nexus" if players[pid]["race"] == "P"
                                          else "Hatchery")] = 1

    rows: List[Dict] = []
    replay_id = os.path.splitext(os.path.basename(path))[0]

    # Iterate tracker_events in frame order. (sc2reader sorts them.)
    for event in replay.tracker_events:
        frame = event.frame
        time_sec = frame / FPS
        if time_sec > LATE_GAME_CUTOFF_SEC:
            break

        ev_name = event.name

        # PlayerStatsEvent: snapshot of resources/supply, fires every ~10 sec
        if ev_name == "PlayerStatsEvent":
            pid = event.pid
            if pid not in running:
                continue
            running[pid]["minerals"] = float(getattr(event, "minerals_current", 0))
            running[pid]["gas"] = float(getattr(event, "vespene_current", 0))
            food_used = getattr(event, "food_used", None)
            if food_used is not None:
                running[pid]["supply_used"] = int(food_used)

        # UnitInitEvent: a unit/structure has STARTED being built/trained.
        # This is the decision point we want to record.
        elif ev_name == "UnitInitEvent":
            pid = getattr(event, "control_pid", None)
            if pid is None:
                pid = getattr(event, "controlling_player", None)
                if pid is not None:
                    pid = pid.pid
            if pid not in running:
                continue
            unit = event.unit
            type_name = unit.name  # e.g., "Barracks"

            # Skip if not a recognized structure or unit type (filters
            # out interceptors, broodlings, etc.)
            is_struct = type_name in ALL_STRUCTURES
            is_unit = type_name in ALL_UNITS
            if not (is_struct or is_unit):
                continue

            # Snapshot state BEFORE recording this action
            state = running[pid]
            structures_str = repr(sorted(state["structures"].items()))

            rows.append({
                "replay_id": replay_id,
                "player_idx": pid,
                "my_race": players[pid]["race"],
                "opp_race": players[opp_of[pid]]["race"],
                "time_sec": time_sec,
                "supply_used": int(state["supply_used"]),
                "structures_str": structures_str,
                "action_kind": "build" if is_struct else "train",
                "action_target": type_name,
                "minerals": float(state["minerals"]),
                "gas": float(state["gas"]),
                "winner_player": winner_pid,
            })

            # Update running structure count AFTER recording
            if is_struct:
                state["structures"][type_name] += 1

        # UnitDoneEvent: a structure finished — already counted via Init.
        # No action needed; running structures count was bumped at Init.

    return rows


def parse_one_to_dataframe(path: str):
    """Convenience wrapper: returns a pandas DataFrame."""
    import pandas as pd
    rows = parse_replay(path)
    if not rows:
        return pd.DataFrame(columns=EVENT_COLUMNS)
    return pd.DataFrame(rows)
