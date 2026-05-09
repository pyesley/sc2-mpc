"""Single-replay scout-order parser.

For each Terran player in a replay, scan TargetPointCommandEvent in
t<240s. Classify each order by (inferred_unit_type, destination_region)
into one of the seven hand-coded scout-action specs. Emit one row per
detected dispatch; emit a single 'idle' row per (replay, player, t_bin)
that contained zero dispatches so the empirical frequency is correctly
normalized.

Heuristics (intentionally simple — empirical frequency aggregates wash
out single-replay noise):
  - enemy_main: position of opponent's first townhall (frame 0).
  - enemy_natural: position of opponent's earliest non-main townhall
    spawn (init or born event); fallback to a geometric midpoint if
    they never expand within the replay.
  - destination region:
        main      : dist to enemy_main < 10
        natural   : dist to enemy_natural < 8
        perimeter : 10 <= dist to enemy_main < 18  (and not natural)
        other     : everything else
  - inferred_unit_type at order time: peek at alive Terran units.
        reaper alive       → Reaper
        elif medivac alive → Medivac
        else               → SCV
  - filter: only orders that head toward enemy half (dist_to_home > 30
    AND dist_to_enemy_main < 30). This eliminates within-base macros.
"""

from __future__ import annotations

import os
from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import sc2reader

FPS = 22.4
T_WINDOW_SEC = 240.0   # scout decisions before this; later orders are macro

# t_bins (mirror mining.scout_actions.library)
T_OPENING = "opening"        # 0 - 90s
T_EARLY = "early"            # 90 - 240s

VALID_T_BINS = (T_OPENING, T_EARLY)


def t_bin_for(t: float) -> str:
    if t < 90.0:
        return T_OPENING
    return T_EARLY


# Race coding (mirror prior/schema.py)
_RACE_CODE = {"Terran": "T", "Protoss": "P", "Zerg": "Z"}

# Townhalls (used to locate enemy_natural)
_TOWNHALL = frozenset({
    "CommandCenter", "OrbitalCommand", "PlanetaryFortress",
    "Hatchery", "Lair", "Hive", "Nexus",
})

# Scout-relevant abilities. Most pro orders are RightClick + Attack;
# Move/Patrol/ScanMove cover the rest. We ignore build / cast abilities.
_SCOUT_ABILITIES = frozenset({
    "RightClick", "Attack", "Move", "Patrol", "ScanMove",
    "Move_Move", "Smart",
})


# ── Spec name constants (must match library.py) ─────────────

SPEC_WORKER_MAIN = "worker_scout_main_quick"
SPEC_WORKER_NATURAL = "worker_check_natural"
SPEC_WORKER_PERIMETER = "worker_circle_main_perimeter"
SPEC_REAPER_MAIN = "reaper_poke_main"
SPEC_REAPER_NATURAL_ML = "reaper_check_natural_mineral_line"
SPEC_MEDIVAC = "medivac_overflight_main"
SPEC_IDLE = "idle"

ALL_SPEC_NAMES = (SPEC_WORKER_MAIN, SPEC_WORKER_NATURAL,
                   SPEC_WORKER_PERIMETER, SPEC_REAPER_MAIN,
                   SPEC_REAPER_NATURAL_ML, SPEC_MEDIVAC, SPEC_IDLE)


# ── Region thresholds ──────────────────────────────────────

_MAIN_RADIUS = 10.0
_NATURAL_RADIUS = 8.0
_PERIMETER_RING_INNER = 10.0
_PERIMETER_RING_OUTER = 18.0
_HOME_MIN_DIST = 30.0
_ENEMY_MAX_DIST = 30.0


@dataclass
class ScoutEvent:
    replay_id: str
    pid: int
    my_race: str
    opp_race: str
    time_sec: float
    t_bin: str
    spec_name: str
    inferred_unit_type: str   # "SCV" | "Reaper" | "Medivac" | "" (idle)
    dest_x: float
    dest_y: float
    dist_to_enemy_main: float
    dist_to_enemy_natural: float
    ability_name: str
    my_player_won: bool


# ── Parser ────────────────────────────────────────────────

def parse_replay(path: str) -> List[ScoutEvent]:
    """Returns scout-event rows. Empty if replay can't be loaded or has
    no Terran player."""
    try:
        replay = sc2reader.load_replay(path, load_level=4)
    except Exception:
        return []
    if len(replay.players) < 2:
        return []

    # --- Player metadata ---
    players: Dict[int, Dict] = {}
    for p in replay.players:
        pid = getattr(p, "pid", None) or getattr(p, "player_id", None)
        if pid is None:
            continue
        race_full = getattr(p, "play_race", None) or getattr(p, "pick_race", None)
        race = _RACE_CODE.get(race_full)
        if race is None:
            continue
        players[pid] = {
            "race": race,
            "won": getattr(p, "result", None) == "Win",
        }
    if len(players) != 2:
        return []
    pids = sorted(players.keys())
    p1, p2 = pids[0], pids[1]
    opp_of = {p1: p2, p2: p1}

    # Skip if no Terran player at all
    if not any(players[pid]["race"] == "T" for pid in pids):
        return []

    replay_id = os.path.splitext(os.path.basename(path))[0]

    # --- Discover start_locations + enemy_natural per pid ---
    # Start = centroid of frame-0 worker UnitBornEvent positions per pid.
    # Natural = position of first non-main townhall-spawn (any tracker
    # event), limited to the same pid.
    worker_positions: Dict[int, List[Tuple[float, float]]] = defaultdict(list)
    townhall_events: Dict[int, List[Tuple[int, float, float, str]]] = (
        defaultdict(list)
    )
    for ev in replay.tracker_events:
        if ev.frame == 0 and ev.name == "UnitBornEvent":
            try:
                if ev.unit.is_worker and ev.control_pid in pids:
                    worker_positions[ev.control_pid].append(
                        (float(ev.x), float(ev.y)))
            except AttributeError:
                pass
        if ev.name in ("UnitBornEvent", "UnitInitEvent"):
            type_name = getattr(ev, "unit_type_name", None)
            pid = getattr(ev, "control_pid", None)
            if (type_name in _TOWNHALL and pid in pids):
                townhall_events[pid].append(
                    (ev.frame, float(ev.x), float(ev.y), type_name))

    starts: Dict[int, Tuple[float, float]] = {}
    for pid, ws in worker_positions.items():
        if not ws:
            continue
        cx = sum(x for x, _ in ws) / len(ws)
        cy = sum(y for _, y in ws) / len(ws)
        starts[pid] = (cx, cy)
    if len(starts) != 2:
        return []

    naturals: Dict[int, Optional[Tuple[float, float]]] = {}
    for pid in pids:
        nat = _infer_natural(starts[pid], townhall_events.get(pid, []))
        naturals[pid] = nat   # may be None if they never expanded

    # --- Sweep game events for scout orders ---
    # We need to know what units are alive per (pid, type) at the time
    # of each order — for inferred_unit_type. Walk UnitBornEvent and
    # UnitDiedEvent in lockstep with TargetPointCommandEvent by frame.
    # Tracker and game events are separate streams; we merge them.

    # alive[pid][unit_class] counts. unit_class ∈ {"Reaper","Medivac",
    # "SCV","Drone","Probe"}.
    # We don't track individual units' tags — only counts.
    alive: Dict[int, Dict[str, int]] = {pid: defaultdict(int) for pid in pids}

    # Index tracker-event lifecycle changes by frame for fast lookup.
    # event_log[frame] = list of (kind, pid, unit_class, delta)
    lifecycle: Dict[int, List[Tuple[int, str, int]]] = defaultdict(list)
    for ev in replay.tracker_events:
        if ev.frame > FPS * T_WINDOW_SEC:
            break
        if ev.name == "UnitBornEvent":
            type_name = getattr(ev, "unit_type_name", None)
            pid = getattr(ev, "control_pid", None)
            cls = _unit_class(type_name)
            if cls and pid in pids:
                lifecycle[ev.frame].append((pid, cls, +1))
        elif ev.name == "UnitDiedEvent":
            try:
                u = ev.unit
                if u is None:
                    continue
                pid = getattr(u, "owner", None)
                pid = getattr(pid, "pid", pid)
                cls = _unit_class(u.name)
                if cls and pid in pids:
                    lifecycle[ev.frame].append((pid, cls, -1))
            except AttributeError:
                pass

    # Per (pid, t_bin) → list of detected dispatches. We collect all
    # then keep only the *first* per bin (one event per bin per player)
    # plus emit idle if none.
    dispatches: Dict[Tuple[int, str], List[ScoutEvent]] = defaultdict(list)

    # Walk game events frame-ascending. We keep a running "frame
    # cursor" so we apply lifecycle events up to (but not past) the
    # current frame before evaluating each order.
    last_processed_frame = -1
    for ev in replay.game_events:
        frame = ev.frame
        if frame > FPS * T_WINDOW_SEC:
            break
        # Apply lifecycle deltas up to this frame
        if frame > last_processed_frame:
            for f in range(last_processed_frame + 1, frame + 1):
                for (pid, cls, delta) in lifecycle.get(f, ()):
                    alive[pid][cls] = max(0, alive[pid][cls] + delta)
            last_processed_frame = frame

        if ev.name != "TargetPointCommandEvent":
            continue
        ability = getattr(ev, "ability_name", None)
        if ability not in _SCOUT_ABILITIES:
            continue
        # ev.pid is the *user_id* (slot index); ev.player.pid is the
        # actual player id we care about. The two diverge whenever the
        # replay has spectator slots ahead of the players.
        player_obj = getattr(ev, "player", None)
        pid = getattr(player_obj, "pid", None) if player_obj else None
        if pid not in pids:
            continue
        if players[pid]["race"] != "T":
            continue   # Terran-only scope

        time_sec = frame / FPS
        dest = (float(ev.x), float(ev.y))
        my_start = starts[pid]
        en_start = starts[opp_of[pid]]
        en_nat = naturals[opp_of[pid]]

        d_home = _dist(dest, my_start)
        d_main = _dist(dest, en_start)
        d_nat = _dist(dest, en_nat) if en_nat is not None else 1e9

        # Scout-into-enemy filter
        if d_home < _HOME_MIN_DIST:
            continue
        if d_main > _ENEMY_MAX_DIST:
            continue

        region = _classify_region(d_main, d_nat)
        if region == "other":
            # Skip — pro micro / map traversal that didn't visit a
            # named region. Don't pollute the prior with "everything
            # else."
            continue

        unit_type = _infer_unit_type(alive[pid])
        spec_name = _spec_for(unit_type, region)
        if spec_name is None:
            continue   # combination doesn't map to a known spec

        opp_race = players[opp_of[pid]]["race"]
        bin_now = t_bin_for(time_sec)

        evt = ScoutEvent(
            replay_id=replay_id,
            pid=pid,
            my_race="T",
            opp_race=opp_race,
            time_sec=time_sec,
            t_bin=bin_now,
            spec_name=spec_name,
            inferred_unit_type=unit_type,
            dest_x=dest[0],
            dest_y=dest[1],
            dist_to_enemy_main=d_main,
            dist_to_enemy_natural=d_nat,
            ability_name=ability,
            my_player_won=players[pid]["won"],
        )
        dispatches[(pid, bin_now)].append(evt)

    # Keep first-per-cell + emit idle for missing cells
    out: List[ScoutEvent] = []
    for pid in pids:
        if players[pid]["race"] != "T":
            continue
        opp_race = players[opp_of[pid]]["race"]
        for tbin in VALID_T_BINS:
            cell_events = dispatches.get((pid, tbin), [])
            if cell_events:
                out.append(cell_events[0])
            else:
                # idle event
                t0 = 0.0 if tbin == T_OPENING else 90.0
                out.append(ScoutEvent(
                    replay_id=replay_id, pid=pid, my_race="T",
                    opp_race=opp_race, time_sec=t0, t_bin=tbin,
                    spec_name=SPEC_IDLE, inferred_unit_type="",
                    dest_x=0.0, dest_y=0.0,
                    dist_to_enemy_main=0.0, dist_to_enemy_natural=0.0,
                    ability_name="",
                    my_player_won=players[pid]["won"],
                ))
    return out


# ── Helpers ────────────────────────────────────────────────

def _dist(a: Tuple[float, float], b: Tuple[float, float]) -> float:
    return ((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2) ** 0.5


def _infer_natural(home: Tuple[float, float],
                    townhalls: List[Tuple[int, float, float, str]]
                    ) -> Optional[Tuple[float, float]]:
    """Find the player's natural by picking their earliest non-main
    townhall position. None if they never built one."""
    # Sort by frame, skip the frame-0 main, find first subsequent
    # townhall close-ish to home (< 25u — naturals are typically
    # 12-18u away).
    for (frame, x, y, _) in townhalls:
        if frame == 0:
            continue
        d = _dist((x, y), home)
        if 8.0 <= d <= 25.0:
            return (x, y)
    return None


def _classify_region(d_main: float, d_natural: float) -> str:
    if d_main < _MAIN_RADIUS:
        return "main"
    if d_natural < _NATURAL_RADIUS:
        return "natural"
    if _PERIMETER_RING_INNER <= d_main < _PERIMETER_RING_OUTER:
        return "perimeter"
    return "other"


_UNIT_CLASS_MAP = {
    # Workers
    "SCV": "SCV", "Drone": "Drone", "Probe": "Probe",
    # Terran early scouts
    "Reaper": "Reaper", "Medivac": "Medivac",
    # Terran combat — used to verify Terran has produced *something*
    "Marine": "Marine", "Marauder": "Marauder",
    "Hellion": "Hellion", "WidowMine": "WidowMine",
    "SiegeTank": "SiegeTank",
    "Banshee": "Banshee", "VikingFighter": "Viking",
    "VikingAssault": "Viking",
    "Liberator": "Liberator", "LiberatorAG": "Liberator",
}


def _unit_class(type_name: Optional[str]) -> Optional[str]:
    if type_name is None:
        return None
    return _UNIT_CLASS_MAP.get(type_name)


def _infer_unit_type(alive_counts: Dict[str, int]) -> str:
    """Heuristic — which Terran unit was most likely commanded.

    Order matters: reapers are the rare strong scout, then medivac,
    then SCV as the fallback. Empirically the first reaper or medivac
    produced is almost always sent scouting in pro replays.
    """
    if alive_counts.get("Reaper", 0) > 0:
        return "Reaper"
    if alive_counts.get("Medivac", 0) > 0:
        return "Medivac"
    return "SCV"


def _spec_for(unit_type: str, region: str) -> Optional[str]:
    if unit_type == "SCV":
        if region == "main":
            return SPEC_WORKER_MAIN
        if region == "natural":
            return SPEC_WORKER_NATURAL
        if region == "perimeter":
            return SPEC_WORKER_PERIMETER
    elif unit_type == "Reaper":
        if region == "main":
            return SPEC_REAPER_MAIN
        if region == "natural":
            return SPEC_REAPER_NATURAL_ML
        # Reaper at perimeter is unusual — drop
    elif unit_type == "Medivac":
        # Medivac scouts are typically overflights — main/perimeter
        if region in ("main", "perimeter"):
            return SPEC_MEDIVAC
    return None
