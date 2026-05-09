"""Post-game PDF report generator.

Sister artifact to .SC2Replay (human-watchable) and the JSONL event log
(Claude-readable). The PDF is human-readable: the SC2 score-screen view
of the game.

Inputs:
  - .SC2Replay file produced by `mining/run_macro_game.py`
  - optional JSONL event log (will get a `score_summary` event appended)

Output:
  - .pdf with two pages:
      page 1 — header + 2x2 timeseries plots (army value, resource
                collection rate, technology spending, workers active)
                blue=bot, red=enemy.
      page 2 — Score Summary table (resources/units/structures/tech)
               + Units table (trained/killed/built/razed)
               + Performance bar chart (avg unspent, supply-capped time,
                 workers created, APM)

All data comes from sc2reader's tracker_events:
  PlayerStatsEvent (10s heartbeat per player) → 4 plot series
  UnitBornEvent / UnitInitEvent / UnitDoneEvent → trained/built counts
  UnitDiedEvent                                  → killed/razed counts
  Final PlayerStatsEvent                         → score summary table

The bot is assumed to be pid=1 (python-sc2 always lists the bot first
in `run_game([Bot, Computer])`). Enemy is pid=2. Override via
`our_pid=` if needed.
"""

from __future__ import annotations

import json
import os
import tempfile
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import sc2reader
from sc2reader.engine.engine import GameEngine
from sc2reader.resources import Replay


# ──────────────────────── replay loading ──────────────────────────

def _patch_sc2reader_for_bot_replays() -> None:
    """python-sc2's saved replays don't carry `cache_handles`. Patch
    `Replay.load_details` to swallow the resulting IndexError so we can
    still parse the tracker stream.
    """
    if getattr(_patch_sc2reader_for_bot_replays, "_done", False):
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
    _patch_sc2reader_for_bot_replays._done = True


def load_replay(path: str) -> Replay:
    _patch_sc2reader_for_bot_replays()
    # Empty plugin list — context-tracking plugin chokes on bot replays
    # because their player table is empty (None.pid).
    return sc2reader.load_replay(path, load_level=4, engine=GameEngine(plugins=[]))


# SC2 "Faster" speed runs at 22.4 game-frames per game-second.
FRAMES_PER_SECOND = 22.4


# ──────────────────────── unit classification ─────────────────────

_WORKERS = {"SCV", "Drone", "Probe", "MULE"}

_STRUCTURES = {
    # Terran
    "CommandCenter", "OrbitalCommand", "PlanetaryFortress",
    "SupplyDepot", "SupplyDepotLowered",
    "Refinery", "RefineryRich",
    "Barracks", "BarracksFlying",
    "Factory", "FactoryFlying",
    "Starport", "StarportFlying",
    "EngineeringBay", "Armory",
    "MissileTurret", "Bunker", "SensorTower",
    "GhostAcademy", "FusionCore",
    "TechLab", "Reactor",
    "BarracksTechLab", "BarracksReactor",
    "FactoryTechLab", "FactoryReactor",
    "StarportTechLab", "StarportReactor",
    # Zerg
    "Hatchery", "Lair", "Hive",
    "Extractor", "ExtractorRich",
    "SpawningPool", "EvolutionChamber",
    "RoachWarren", "BanelingNest",
    "HydraliskDen", "Spire", "GreaterSpire",
    "InfestationPit", "UltraliskCavern", "LurkerDen",
    "NydusNetwork", "NydusCanal",
    "SpineCrawler", "SporeCrawler",
    "SpineCrawlerUprooted", "SporeCrawlerUprooted",
    "CreepTumor", "CreepTumorBurrowed", "CreepTumorQueen",
    # Protoss
    "Nexus", "Pylon",
    "Assimilator", "AssimilatorRich",
    "Gateway", "WarpGate", "Forge",
    "CyberneticsCore", "TwilightCouncil", "TemplarArchive",
    "DarkShrine",
    "RoboticsFacility", "RoboticsBay",
    "Stargate", "FleetBeacon",
    "PhotonCannon", "ShieldBattery", "StasisTrap",
}

_NEUTRAL_PREFIXES = (
    "MineralField", "VespeneGeyser", "RichMineralField",
    "Beacon", "ForceField",
)
_NEUTRAL_KEYWORDS = ("Destructible", "Rocks", "XelNagaTower",
                     "InhibitorZone", "AccelerationZone")


def is_neutral(name: str) -> bool:
    if any(name.startswith(p) for p in _NEUTRAL_PREFIXES):
        return True
    return any(k in name for k in _NEUTRAL_KEYWORDS)


def is_worker(name: str) -> bool:
    return name in _WORKERS


def is_structure(name: str) -> bool:
    return name in _STRUCTURES


def is_army(name: str) -> bool:
    return not (is_neutral(name) or is_worker(name) or is_structure(name))


# ──────────────────────── data extraction ─────────────────────────

@dataclass
class PlayerSeries:
    """Per-player time-series, sampled at PlayerStatsEvent cadence (~10s)."""
    pid: int
    t: List[float] = field(default_factory=list)
    army_value: List[float] = field(default_factory=list)
    collection_rate: List[float] = field(default_factory=list)
    tech_spent_cum: List[float] = field(default_factory=list)
    workers_active: List[int] = field(default_factory=list)
    # Supplementary series for performance metrics
    minerals_current: List[float] = field(default_factory=list)
    vespene_current: List[float] = field(default_factory=list)
    food_used: List[float] = field(default_factory=list)
    food_made: List[float] = field(default_factory=list)


@dataclass
class FinalScore:
    pid: int
    resources_collected: int       # cumulative minerals + vespene mined
    units_value: int                # cumulative army-cat invested (m+v)
    structures_value: int           # cumulative economy-cat invested
    technology_value: int           # cumulative tech-cat invested
    units_trained: int
    units_killed: int
    structures_built: int
    structures_razed: int
    avg_unspent_resources: float
    time_supply_capped_s: float
    workers_created: int
    apm: float


def extract_series(replay, pid: int) -> PlayerSeries:
    s = PlayerSeries(pid=pid)
    pse = [e for e in replay.tracker_events
           if e.name == "PlayerStatsEvent" and e.pid == pid]
    pse.sort(key=lambda e: e.frame)
    for e in pse:
        t = e.frame / FRAMES_PER_SECOND
        s.t.append(t)
        s.army_value.append(
            (e.minerals_used_current_army or 0)
            + (e.vespene_used_current_army or 0))
        s.collection_rate.append(
            (e.minerals_collection_rate or 0)
            + (e.vespene_collection_rate or 0))
        # cumulative tech-category spend = currently invested + lost +
        # in progress. monotonically grows except when buildings die.
        tech_now = (
            (e.minerals_used_current_technology or 0)
            + (e.vespene_used_current_technology or 0)
            + (e.minerals_used_in_progress_technology or 0)
            + (e.vespene_used_in_progress_technology or 0)
            + (e.minerals_lost_technology or 0)
            + (e.vespene_lost_technology or 0))
        s.tech_spent_cum.append(tech_now)
        s.workers_active.append(e.workers_active_count or 0)
        s.minerals_current.append(e.minerals_current or 0)
        s.vespene_current.append(e.vespene_current or 0)
        s.food_used.append(e.food_used or 0)
        s.food_made.append(e.food_made or 0)
    return s


def _final_pse(replay, pid: int):
    pse = [e for e in replay.tracker_events
           if e.name == "PlayerStatsEvent" and e.pid == pid]
    return max(pse, key=lambda e: e.frame) if pse else None


def _category_total(e, cat: str) -> int:
    """Cumulative resources invested in cat ∈ {army, economy, technology}.
    = currently alive + currently in progress + lost.
    """
    return int(
        (getattr(e, f"minerals_used_current_{cat}", 0) or 0)
        + (getattr(e, f"vespene_used_current_{cat}", 0) or 0)
        + (getattr(e, f"minerals_used_in_progress_{cat}", 0) or 0)
        + (getattr(e, f"vespene_used_in_progress_{cat}", 0) or 0)
        + (getattr(e, f"minerals_lost_{cat}", 0) or 0)
        + (getattr(e, f"vespene_lost_{cat}", 0) or 0))


def _resources_collected(e) -> int:
    """Cumulative minerals+vespene mined. = current bank + everything
    that bank money was spent on + everything killed (as a player) is
    NOT counted because killed-of-enemy doesn't add to your bank."""
    cats = ("army", "economy", "technology")
    spent = sum(
        (getattr(e, f"minerals_used_current_{c}", 0) or 0)
        + (getattr(e, f"vespene_used_current_{c}", 0) or 0)
        + (getattr(e, f"minerals_used_in_progress_{c}", 0) or 0)
        + (getattr(e, f"vespene_used_in_progress_{c}", 0) or 0)
        + (getattr(e, f"minerals_lost_{c}", 0) or 0)
        + (getattr(e, f"vespene_lost_{c}", 0) or 0)
        for c in cats)
    bank = (e.minerals_current or 0) + (e.vespene_current or 0)
    return int(bank + spent)


def _supply_capped_time(series: PlayerSeries) -> float:
    """Approx seconds where food_used >= food_made > 0 (supply blocked).
    Linearly attributes ~10s per PlayerStatsEvent that's blocked."""
    if not series.t:
        return 0.0
    blocked = 0.0
    for i, t in enumerate(series.t):
        used = series.food_used[i]
        made = series.food_made[i]
        # Treat 200 cap as not-blocked (intentional cap, not blocked).
        if made > 0 and made < 200 and used >= made:
            dt = (series.t[i] - series.t[i - 1]) if i > 0 else 10.0
            blocked += dt
    return blocked


def _avg_unspent(series: PlayerSeries) -> float:
    if not series.t:
        return 0.0
    vals = [m + v for m, v in zip(series.minerals_current, series.vespene_current)]
    return sum(vals) / len(vals)


def _unit_counts(replay, our_pid: int, enemy_pid: int) -> Dict[int, Dict[str, int]]:
    """Counts trained / killed / built / razed for both players.

    trained: army UnitBornEvent or UnitDoneEvent (warps, larva morphs,
        production buildings) where control_pid == player.
    killed: UnitDiedEvent where killer_pid == player and victim was
        an army unit owned by the other player.
    built:  UnitInitEvent (or UnitDoneEvent if no Init was seen) where
        the unit is a structure and control_pid == player.
    razed:  UnitDiedEvent where killer_pid == player and the dying unit
        was an enemy structure.

    We need to know each unit's (type_name, owner_pid) when it dies.
    Track from Born/Init events so DiedEvent can be classified.
    """
    counts = {our_pid: Counter(), enemy_pid: Counter()}

    # owner_by_id: unit_id → (type_name, owner_pid). Built from Born+Init.
    owner_by_id: Dict[int, Tuple[str, int]] = {}

    # Worker-counts
    workers_created = {our_pid: 0, enemy_pid: 0}

    for e in replay.tracker_events:
        if e.name == "UnitBornEvent":
            uid = getattr(e, "unit_id", None)
            ut = e.unit_type_name
            pid = e.control_pid
            if uid is not None:
                owner_by_id[uid] = (ut, pid)
            if pid in counts:
                if is_worker(ut):
                    workers_created[pid] += 1
                    counts[pid]["units_trained"] += 1
                elif is_army(ut):
                    counts[pid]["units_trained"] += 1
                # Structures via Born are unusual (warpins?); skip here.
        elif e.name == "UnitInitEvent":
            uid = getattr(e, "unit_id", None)
            ut = e.unit_type_name
            pid = e.control_pid
            if uid is not None:
                owner_by_id[uid] = (ut, pid)
            if pid in counts and is_structure(ut):
                counts[pid]["structures_built"] += 1
        elif e.name == "UnitDoneEvent":
            # Doesn't add new owner info beyond Init/Born.
            pass
        elif e.name == "UnitTypeChangeEvent":
            # Morph: SCV → CommandCenter (no — that's via Init).
            # CommandCenter → OrbitalCommand (yes, this is a typechange).
            # Update owner table so subsequent died events see new type.
            uid = getattr(e, "unit_id", None)
            new_ut = e.unit_type_name
            if uid is not None and uid in owner_by_id:
                owner_by_id[uid] = (new_ut, owner_by_id[uid][1])
        elif e.name == "UnitDiedEvent":
            uid = getattr(e, "unit_id", None)
            killer = e.killer_pid
            if uid is None or uid not in owner_by_id:
                continue
            victim_type, victim_pid = owner_by_id[uid]
            if is_neutral(victim_type):
                continue
            if killer in counts and victim_pid != killer:
                if is_structure(victim_type):
                    counts[killer]["structures_razed"] += 1
                elif is_army(victim_type) or is_worker(victim_type):
                    counts[killer]["units_killed"] += 1

    # Pin worker-creation counts onto the dict for downstream use
    counts[our_pid]["workers_created"] = workers_created[our_pid]
    counts[enemy_pid]["workers_created"] = workers_created[enemy_pid]
    return counts


def extract_final_score(replay, pid: int,
                        series: PlayerSeries,
                        unit_counts: Dict[str, int]) -> FinalScore:
    fpse = _final_pse(replay, pid)
    if fpse is None:
        return FinalScore(pid=pid, resources_collected=0, units_value=0,
                          structures_value=0, technology_value=0,
                          units_trained=0, units_killed=0,
                          structures_built=0, structures_razed=0,
                          avg_unspent_resources=0.0,
                          time_supply_capped_s=0.0,
                          workers_created=0, apm=0.0)
    apm = _apm_for_pid(replay, pid)
    return FinalScore(
        pid=pid,
        resources_collected=_resources_collected(fpse),
        units_value=_category_total(fpse, "army"),
        structures_value=_category_total(fpse, "economy"),
        technology_value=_category_total(fpse, "technology"),
        units_trained=int(unit_counts.get("units_trained", 0)),
        units_killed=int(unit_counts.get("units_killed", 0)),
        structures_built=int(unit_counts.get("structures_built", 0)),
        structures_razed=int(unit_counts.get("structures_razed", 0)),
        avg_unspent_resources=_avg_unspent(series),
        time_supply_capped_s=_supply_capped_time(series),
        workers_created=int(unit_counts.get("workers_created", 0)),
        apm=apm,
    )


def _apm_for_pid(replay, pid: int) -> float:
    """Best-effort APM from replay events. python-sc2's bot replays
    don't bind the player table, so command events come back with
    pid=0/None for almost all event types — that yields APM≈0. For our
    own pid we prefer to override this with the bot's reported
    `state.score.current_apm` (recorded in the JSONL), but for the
    enemy this is the only signal we have."""
    n = 0
    for e in replay.events:
        evpid = (getattr(e, "control_player_id", None)
                  or getattr(e, "pid", None))
        if evpid is None:
            p = getattr(e, "player", None)
            evpid = getattr(p, "pid", None) if p is not None else None
        if evpid != pid:
            continue
        if e.name in (
            "CommandEvent",
            "TargetUnitCommandEvent",
            "TargetPointCommandEvent",
            "BasicCommandEvent",
            "UpdateTargetUnitCommandEvent",
            "UpdateTargetPointCommandEvent",
        ):
            n += 1
    minutes = max(replay.frames / FRAMES_PER_SECOND / 60.0, 0.01)
    return n / minutes


def _our_apm_from_jsonl(jsonl_path: Optional[str]) -> Optional[float]:
    """Scan a JSONL event log for the last snapshot with an `apm`
    field. Returns None if not found / unreadable."""
    if not jsonl_path or not os.path.exists(jsonl_path):
        return None
    last_apm = None
    try:
        with open(jsonl_path) as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except Exception:
                    continue
                if row.get("kind") == "snapshot" and "apm" in row:
                    last_apm = float(row["apm"])
    except Exception:
        return None
    return last_apm


# ──────────────────────── plotting ────────────────────────────────

_BLUE = "#1f77ff"
_RED = "#d62728"


def _plot_4grid(s_us: PlayerSeries, s_them: PlayerSeries, png_path: str):
    fig, axes = plt.subplots(2, 2, figsize=(9.5, 6.0))
    fig.suptitle("Time-series — bot (blue) vs enemy (red)", fontsize=12)

    def _ax(ax, title, ylabel, us_y, them_y):
        ax.plot(s_us.t, us_y, color=_BLUE, linewidth=1.6, label="bot")
        ax.plot(s_them.t, them_y, color=_RED, linewidth=1.6, label="enemy")
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("time (s)", fontsize=8)
        ax.set_ylabel(ylabel, fontsize=8)
        ax.tick_params(labelsize=7)
        ax.grid(True, alpha=0.25)
        ax.legend(fontsize=7, loc="best")

    _ax(axes[0][0], "Army value", "minerals + vespene",
        s_us.army_value, s_them.army_value)
    _ax(axes[0][1], "Resource collection rate", "per minute",
        s_us.collection_rate, s_them.collection_rate)
    _ax(axes[1][0], "Upgrade / tech spending (cumulative)", "minerals + vespene",
        s_us.tech_spent_cum, s_them.tech_spent_cum)
    _ax(axes[1][1], "Workers active", "count",
        s_us.workers_active, s_them.workers_active)

    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(png_path, dpi=150)
    plt.close(fig)


def _plot_perf_bars(us: FinalScore, them: FinalScore, png_path: str):
    metrics = [
        ("Avg unspent\nresources", us.avg_unspent_resources, them.avg_unspent_resources),
        ("Time supply\ncapped (s)", us.time_supply_capped_s, them.time_supply_capped_s),
        ("Workers\ncreated", us.workers_created, them.workers_created),
        ("APM", us.apm, them.apm),
    ]
    fig, ax = plt.subplots(figsize=(9.0, 3.6))
    x = list(range(len(metrics)))
    width = 0.35
    us_vals = [m[1] for m in metrics]
    them_vals = [m[2] for m in metrics]
    ax.bar([xi - width / 2 for xi in x], us_vals, width=width,
           color=_BLUE, label="bot")
    ax.bar([xi + width / 2 for xi in x], them_vals, width=width,
           color=_RED, label="enemy")
    for xi, (label, uv, ev) in zip(x, metrics):
        ax.text(xi - width / 2, uv, f"{uv:.0f}",
                ha="center", va="bottom", fontsize=8, color=_BLUE)
        ax.text(xi + width / 2, ev, f"{ev:.0f}",
                ha="center", va="bottom", fontsize=8, color=_RED)
    ax.set_xticks(x)
    ax.set_xticklabels([m[0] for m in metrics], fontsize=9)
    ax.set_title("Performance", fontsize=11)
    ax.legend(fontsize=8)
    ax.grid(True, axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(png_path, dpi=150)
    plt.close(fig)


# ──────────────────────── PDF assembly ────────────────────────────

def _build_pdf(out_pdf_path: str,
               header_lines: List[str],
               grid_png: str,
               score_summary: FinalScore,
               score_summary_them: FinalScore,
               perf_png: str) -> None:
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import letter
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.lib.units import inch
    from reportlab.platypus import (Image, PageBreak, Paragraph,
                                     SimpleDocTemplate, Spacer, Table,
                                     TableStyle)

    os.makedirs(os.path.dirname(os.path.abspath(out_pdf_path)) or ".",
                exist_ok=True)
    doc = SimpleDocTemplate(out_pdf_path, pagesize=letter,
                             leftMargin=0.5 * inch, rightMargin=0.5 * inch,
                             topMargin=0.5 * inch, bottomMargin=0.5 * inch)
    styles = getSampleStyleSheet()
    story = []

    # ── Page 1: header + 2x2 timeseries ────────────────
    for line in header_lines:
        story.append(Paragraph(line, styles["Heading3"]))
    story.append(Spacer(1, 0.1 * inch))
    story.append(Image(grid_png, width=7.0 * inch, height=4.4 * inch))
    story.append(PageBreak())

    # ── Page 2: tables + perf ──────────────────────────
    story.append(Paragraph("Score Summary", styles["Heading2"]))
    score_data = [
        ["", "bot", "enemy"],
        ["Total resources collected",
         f"{score_summary.resources_collected:,}",
         f"{score_summary_them.resources_collected:,}"],
        ["Units (cumulative value)",
         f"{score_summary.units_value:,}",
         f"{score_summary_them.units_value:,}"],
        ["Structures (cumulative value)",
         f"{score_summary.structures_value:,}",
         f"{score_summary_them.structures_value:,}"],
        ["Technology (cumulative value)",
         f"{score_summary.technology_value:,}",
         f"{score_summary_them.technology_value:,}"],
    ]
    t1 = Table(score_data, colWidths=[3.0 * inch, 1.6 * inch, 1.6 * inch])
    t1.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#dfe7ff")),
        ("ALIGN", (1, 0), (-1, -1), "RIGHT"),
        ("ALIGN", (0, 0), (0, -1), "LEFT"),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("BOX", (0, 0), (-1, -1), 0.5, colors.grey),
        ("INNERGRID", (0, 0), (-1, -1), 0.25, colors.lightgrey),
        ("TEXTCOLOR", (1, 0), (1, 0), colors.HexColor("#1f77ff")),
        ("TEXTCOLOR", (2, 0), (2, 0), colors.HexColor("#d62728")),
    ]))
    story.append(t1)
    story.append(Spacer(1, 0.18 * inch))

    story.append(Paragraph("Units", styles["Heading2"]))
    units_data = [
        ["", "bot", "enemy"],
        ["Units trained",
         f"{score_summary.units_trained:,}",
         f"{score_summary_them.units_trained:,}"],
        ["Units killed",
         f"{score_summary.units_killed:,}",
         f"{score_summary_them.units_killed:,}"],
        ["Structures built",
         f"{score_summary.structures_built:,}",
         f"{score_summary_them.structures_built:,}"],
        ["Structures razed",
         f"{score_summary.structures_razed:,}",
         f"{score_summary_them.structures_razed:,}"],
    ]
    t2 = Table(units_data, colWidths=[3.0 * inch, 1.6 * inch, 1.6 * inch])
    t2.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#dfe7ff")),
        ("ALIGN", (1, 0), (-1, -1), "RIGHT"),
        ("ALIGN", (0, 0), (0, -1), "LEFT"),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("BOX", (0, 0), (-1, -1), 0.5, colors.grey),
        ("INNERGRID", (0, 0), (-1, -1), 0.25, colors.lightgrey),
        ("TEXTCOLOR", (1, 0), (1, 0), colors.HexColor("#1f77ff")),
        ("TEXTCOLOR", (2, 0), (2, 0), colors.HexColor("#d62728")),
    ]))
    story.append(t2)
    story.append(Spacer(1, 0.18 * inch))

    story.append(Paragraph("Performance", styles["Heading2"]))
    story.append(Image(perf_png, width=6.5 * inch, height=2.6 * inch))

    doc.build(story)


# ──────────────────────── public API ──────────────────────────────

def generate_report(replay_path: str,
                    out_pdf_path: str,
                    *,
                    jsonl_path: Optional[str] = None,
                    our_pid: int = 1) -> Dict[str, Any]:
    """Generate the .pdf for one game; optionally append a `score_summary`
    event to `jsonl_path`. Returns the summary dict that was appended.
    """
    replay = load_replay(replay_path)

    # Detect enemy pid: any pid in PlayerStatsEvent that isn't `our_pid`.
    pids = sorted({e.pid for e in replay.tracker_events
                   if e.name == "PlayerStatsEvent"})
    enemy_candidates = [p for p in pids if p != our_pid]
    if not enemy_candidates:
        raise ValueError(f"no enemy pid found in {replay_path}; pids={pids}")
    enemy_pid = enemy_candidates[0]

    s_us = extract_series(replay, our_pid)
    s_them = extract_series(replay, enemy_pid)

    counts = _unit_counts(replay, our_pid, enemy_pid)
    final_us = extract_final_score(replay, our_pid, s_us, counts[our_pid])
    final_them = extract_final_score(replay, enemy_pid, s_them, counts[enemy_pid])

    # python-sc2 bot replays don't bind game events to players, so
    # _apm_for_pid is unreliable for both players. Prefer the bot's
    # self-reported current_apm (recorded in the JSONL snapshots).
    jsonl_apm = _our_apm_from_jsonl(jsonl_path)
    if jsonl_apm is not None:
        final_us.apm = jsonl_apm

    # ── Header strings ─────────────────────────────────
    duration_s = replay.frames / FRAMES_PER_SECOND
    map_name = getattr(replay, "map_name", "?") or "?"
    game_id = os.path.splitext(os.path.basename(replay_path))[0]
    header_lines = [
        f"<b>Game Report:</b> {game_id}",
        f"<b>Map:</b> {map_name} &nbsp;&nbsp; "
        f"<b>Duration:</b> {duration_s:.0f}s "
        f"({duration_s / 60:.1f} min)",
        f"<b>Our pid:</b> {our_pid} "
        f"&nbsp;&nbsp; <b>Enemy pid:</b> {enemy_pid}",
    ]

    # ── Render plots ───────────────────────────────────
    with tempfile.TemporaryDirectory() as tmp:
        grid_png = os.path.join(tmp, "grid.png")
        perf_png = os.path.join(tmp, "perf.png")
        _plot_4grid(s_us, s_them, grid_png)
        _plot_perf_bars(final_us, final_them, perf_png)
        _build_pdf(out_pdf_path, header_lines, grid_png,
                   final_us, final_them, perf_png)

    # ── Score summary dict (also appended to JSONL) ────
    summary = {
        "kind": "score_summary",
        "duration_s": round(duration_s, 1),
        "map": map_name,
        "us": _final_to_dict(final_us),
        "them": _final_to_dict(final_them),
    }
    if jsonl_path:
        try:
            with open(jsonl_path, "a") as fh:
                fh.write(json.dumps(summary, separators=(",", ":")) + "\n")
        except Exception as e:
            print(f"[game_report] failed to append score_summary to "
                  f"{jsonl_path}: {e}")

    return summary


def _final_to_dict(fs: FinalScore) -> Dict[str, Any]:
    return {
        "pid": fs.pid,
        "resources_collected": fs.resources_collected,
        "units_value": fs.units_value,
        "structures_value": fs.structures_value,
        "technology_value": fs.technology_value,
        "units_trained": fs.units_trained,
        "units_killed": fs.units_killed,
        "structures_built": fs.structures_built,
        "structures_razed": fs.structures_razed,
        "avg_unspent_resources": round(fs.avg_unspent_resources, 1),
        "time_supply_capped_s": round(fs.time_supply_capped_s, 1),
        "workers_created": fs.workers_created,
        "apm": round(fs.apm, 1),
    }


# ──────────────────────── CLI ─────────────────────────────────────

def _main():
    import argparse
    p = argparse.ArgumentParser(description="Generate a per-game PDF report")
    p.add_argument("replay", help="path to .SC2Replay")
    p.add_argument("--out", help="output .pdf path",
                   default=None)
    p.add_argument("--jsonl", help="event-log .jsonl to append summary to",
                   default=None)
    p.add_argument("--our-pid", type=int, default=1)
    args = p.parse_args()

    out = args.out
    if out is None:
        gid = os.path.splitext(os.path.basename(args.replay))[0]
        out = os.path.join("mining", "reports", f"{gid}.pdf")

    summary = generate_report(args.replay, out,
                               jsonl_path=args.jsonl,
                               our_pid=args.our_pid)
    print(f"wrote {out}")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    _main()
