"""gamerec_replay — ground truth from a .SC2Replay.

The replay knows every unit and structure of both sides: when and where
it was started, finished, morphed, and killed (and by which unit). The
bot's JSONL log only knows what the bot saw. Replays are loaded with
`mining.game_report.load_replay` (plain sc2reader fails on bot replays).

Coordinates are integer-truncated game coordinates; frame / 22.4 = game
seconds. The bot is player 1, the built-in AI player 2.
"""

from __future__ import annotations

from bisect import bisect_right
from typing import Dict, List, Optional

from . import gamerec_data as D

US, THEM = 1, 2

STAT_FIELDS = ("t", "workers", "income", "army", "bank", "food_used",
               "food_made", "lost_army", "lost_econ", "lost_tech",
               "killed_army", "killed_econ", "killed_tech", "tech",
               "econ_val")


def read_replay(path: str) -> dict:
    """Return dict(T, units, stats, upgrades, pos).

    units    {uid: {uid, pid, type0, type, t0, x, y, init, done, died,
                    dx, dy, killer_pid, killer_uid, type_at_death,
                    morphs:[(t, type)]}}
    stats    {pid: [dict(STAT_FIELDS)]}   one row per ~10 s
    upgrades {pid: [(t, name)]}
    pos      [(t, [(uid, x, y), ...])]    units in combat, every ~10.7 s
    """
    from .game_report import load_replay
    r = load_replay(path)
    units: Dict[int, dict] = {}
    stats = {US: [], THEM: []}
    upgrades = {US: [], THEM: []}
    pos = []
    idx2uid: Dict[int, int] = {}
    for e in r.tracker_events:
        n = e.name
        t = e.frame / D.FPS
        if n in ("UnitBornEvent", "UnitInitEvent"):
            idx2uid[e.unit_id_index] = e.unit_id
            pid = e.control_pid
            if pid not in (US, THEM):
                continue
            units[e.unit_id] = dict(
                uid=e.unit_id, pid=pid, type0=e.unit_type_name,
                type=e.unit_type_name, t0=t, x=e.x, y=e.y,
                init=(n == "UnitInitEvent"),
                done=(None if n == "UnitInitEvent" else t),
                died=None, morphs=[])
        elif n == "UnitDoneEvent":
            u = units.get(e.unit_id)
            if u is not None:
                u["done"] = t
        elif n == "UnitTypeChangeEvent":
            u = units.get(e.unit_id)
            if u is not None:
                u["type"] = e.unit_type_name
                u["morphs"].append((t, e.unit_type_name))
        elif n == "UnitDiedEvent":
            u = units.get(e.unit_id)
            if u is not None:
                u["died"] = t
                u["dx"], u["dy"] = e.x, e.y
                u["killer_pid"] = e.killer_pid
                u["killer_uid"] = getattr(e, "killing_unit_id", None)
                u["type_at_death"] = u["type"]
        elif n == "PlayerStatsEvent" and e.pid in stats:
            g = lambda k: getattr(e, k, 0) or 0
            stats[e.pid].append(dict(
                t=round(t, 1),
                workers=g("workers_active_count"),
                income=g("minerals_collection_rate")
                + g("vespene_collection_rate"),
                army=g("minerals_used_current_army")
                + g("vespene_used_current_army"),
                bank=g("minerals_current") + g("vespene_current"),
                food_used=g("food_used"), food_made=g("food_made"),
                lost_army=g("minerals_lost_army") + g("vespene_lost_army"),
                lost_econ=g("minerals_lost_economy")
                + g("vespene_lost_economy"),
                lost_tech=g("minerals_lost_technology")
                + g("vespene_lost_technology"),
                killed_army=g("minerals_killed_army")
                + g("vespene_killed_army"),
                killed_econ=g("minerals_killed_economy")
                + g("vespene_killed_economy"),
                killed_tech=g("minerals_killed_technology")
                + g("vespene_killed_technology"),
                tech=g("minerals_used_current_technology")
                + g("vespene_used_current_technology"),
                econ_val=g("minerals_used_current_economy")
                + g("vespene_used_current_economy")))
        elif n == "UpgradeCompleteEvent" and e.pid in upgrades:
            nm = e.upgrade_type_name
            if not nm.startswith("Spray") and t > 0:
                upgrades[e.pid].append((round(t, 1), nm))
        elif n == "UnitPositionsEvent":
            row = []
            for idx, xy in e.positions:
                uid = idx2uid.get(idx)
                if uid in units:
                    row.append((uid, xy[0], xy[1]))
            if row:
                pos.append((round(t, 1), row))
    return dict(T=r.frames / D.FPS, units=units, stats=stats,
                upgrades=upgrades, pos=pos)


def stat_at(rows: List[dict], t: float) -> Optional[dict]:
    """Latest PlayerStats row at or before t."""
    if not rows:
        return None
    i = bisect_right([r["t"] for r in rows], t + 0.05) - 1
    return rows[max(i, 0)]


def type_at(u: dict, t: float) -> str:
    """Unit's type name at time t (follows morphs)."""
    name = u["type0"]
    for mt, mn in u["morphs"]:
        if mt <= t:
            name = mn
        else:
            break
    return name


def killed_by_enemy(u: dict) -> bool:
    """Died to the other player (not a morph, cancel, salvage, or a
    timed-out summon)."""
    return (u["died"] is not None
            and u.get("killer_pid") in (US, THEM)
            and u["killer_pid"] != u["pid"])


def deaths(rep: dict) -> List[dict]:
    """Combat deaths of both sides, oldest first:
    dict(t, x, y, pid, uid, type, cat, value, killer_uid, killer_type)."""
    out = []
    units = rep["units"]
    for u in units.values():
        if not killed_by_enemy(u):
            continue
        name = D.norm(u["type_at_death"])
        c = D.cat(name)
        if c == "X":
            continue
        if c == "S" and u["done"] is None:
            frac = 0.5          # died under construction: partial value
        else:
            frac = 1.0
        k = units.get(u.get("killer_uid"))
        out.append(dict(
            t=round(u["died"], 1), x=u["dx"], y=u["dy"], pid=u["pid"],
            uid=u["uid"], type=name, cat=c,
            value=int(D.value(name) * frac),
            killer_uid=u.get("killer_uid"),
            killer_type=(D.norm(type_at(k, u["died"])) if k else None)))
    out.sort(key=lambda d: d["t"])
    return out


def townhalls(rep: dict, pid: int) -> List[dict]:
    """Townhalls of one side in start order: dict(t0, done, died, x, y)."""
    out = []
    for u in rep["units"].values():
        if u["pid"] == pid and D.norm(u["type0"]) in D.TOWNHALL:
            out.append(dict(t0=round(u["t0"], 1),
                            done=u["done"] if u["done"] is not None else None,
                            died=u["died"], x=u["x"], y=u["y"]))
    out.sort(key=lambda b: b["t0"])
    return out


def alive_count(rep: dict, pid: int, t: float, cats: str = "A") -> Dict[str, int]:
    """{type: n} of one side's finished units of the given categories
    alive at time t."""
    out: Dict[str, int] = {}
    for u in rep["units"].values():
        if u["pid"] != pid or u["done"] is None or u["done"] > t:
            continue
        if u["died"] is not None and u["died"] <= t:
            continue
        name = D.norm(type_at(u, t))
        if D.cat(name) in cats:
            out[name] = out.get(name, 0) + 1
    return out
