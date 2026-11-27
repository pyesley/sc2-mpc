"""Openings — selectable game plans, matched to what expert replays do.

mining/pro_watch.py on the pro archive: Terrans expand by 2:00 in over
half their games, build something forward (proxy) in about one in
eight, and the early action that pays is the one that kills workers.
The bot had exactly one opening. W_OPENING picks:

  standard     (default) what the bot did before
  fast_expand  second Command Center from W_FAST_EXPAND_T (100 s)
  proxy        two Barracks below the enemy's ramp from ~0:40, units
               gather there and go in at W_PROXY_ATTACK_N (4) units
               until W_PROXY_UNTIL (330 s); then the standard game

W_WORKER_HUNT=1 (any opening): once the army is on the enemy plateau it
goes for the mineral line first (mining/approach.py).
"""

from __future__ import annotations

import os
from typing import Optional

from sc2.ids.unit_typeid import UnitTypeId
from sc2.position import Point2


def name() -> str:
    return os.environ.get("W_OPENING", "standard")


def _f(k: str, d: str) -> float:
    return float(os.environ.get(k, d))


def proxy_active(bot) -> bool:
    return name() == "proxy" and bot.time < _f("W_PROXY_UNTIL", "330")


def expand_time_override() -> Optional[float]:
    if name() == "fast_expand":
        return _f("W_FAST_EXPAND_T", "100")
    return None


def attack_need(bot, phase_count: int) -> int:
    """Army size that opens the attack gate."""
    if proxy_active(bot):
        return int(_f("W_PROXY_ATTACK_N", "4"))
    # a Strategy's Posture.attack_count (mining/strategy.py)
    ov = os.environ.get("W_ATTACK_COUNT")
    if ov:
        return int(float(ov))
    return phase_count


def _spot(bot) -> Optional[Point2]:
    """Proxy site: beside the staging point below the enemy ramp, on the
    side away from the ramp (out of the plateau's range and sight)."""
    from . import approach as approach_mod
    ap = getattr(bot, "_approach", None)
    if ap is None:
        ap = bot._approach = approach_mod.Approach(bot)
    ap._init()
    if not ap.ready:
        return None
    return ap.staging.towards(ap.ramp_bottom, -_f("W_PROXY_BACK", "4"))


def rally_point(bot) -> Optional[Point2]:
    """Where un-launched army units wait during a proxy opening."""
    if not proxy_active(bot):
        return None
    ap = getattr(bot, "_approach", None)
    return ap.staging if ap is not None and ap.ready else None


def hold_home_barracks(bot) -> bool:
    """While the proxy Barracks are still owed, the planner must not
    spend the first 150 minerals on a Barracks at home."""
    return (name() == "proxy"
            and getattr(bot, "_proxy_built", 0) < int(_f("W_PROXY_RAX", "2"))
            and bot.time < _f("W_PROXY_BUILD_UNTIL", "150"))


async def proxy_step(bot) -> None:
    if name() != "proxy" or bot.time > _f("W_PROXY_BUILD_UNTIL", "150"):
        return
    want = int(_f("W_PROXY_RAX", "2"))
    built = getattr(bot, "_proxy_built", 0)
    if built >= want or bot.time < _f("W_PROXY_SEND_T", "18"):
        return
    spot = _spot(bot)
    if spot is None:
        return
    w = bot.workers.find_by_tag(getattr(bot, "_proxy_tag", -1))
    if w is None:
        pool = bot.workers.filter(lambda u: not u.is_constructing_scv)
        if not pool.exists:
            return
        w = pool.closest_to(spot)
        bot._proxy_tag = w.tag
        w.move(spot)
        _log(bot, "proxy_send", spot)
        return
    if w.is_constructing_scv:
        return
    now = float(bot.time)
    if os.environ.get("W_PROXY_DEBUG") and int(now) % 5 == 0:
        bot.game_log._write({"kind": "proxy_dbg", "t": round(now, 1),
            "d": round(w.distance_to(spot)), "min": bot.minerals,
            "depot": bot.structures(UnitTypeId.SUPPLYDEPOT).ready.amount,
            "depot_all": bot.structures.amount,
            "orders": [o.ability.id.name for o in w.orders]})
    if now - getattr(bot, "_proxy_last_t", -1e9) < 3.0:
        return
    if (bot.structures.of_type({UnitTypeId.SUPPLYDEPOT,
                                UnitTypeId.SUPPLYDEPOTLOWERED}).ready.exists
            and bot.can_afford(UnitTypeId.BARRACKS)
            and w.distance_to(spot) < 15):
        try:
            pos = await bot.find_placement(
                UnitTypeId.BARRACKS, near=spot, placement_step=3)
        except Exception:
            pos = None
        if pos is not None:
            w.build(UnitTypeId.BARRACKS, pos)
            bot._proxy_built = built + 1
            bot._proxy_last_t = now
            _log(bot, "proxy_build", pos)
            print(f"[OPENING] proxy Barracks {built + 1}/{want} at "
                  f"t={now:.0f}s -> ({pos.x:.0f},{pos.y:.0f})")
            return
    if w.is_idle or w.is_gathering:
        w.move(spot)
        bot._proxy_last_t = now


def _log(bot, kind: str, pos) -> None:
    gl = getattr(bot, "game_log", None)
    if gl is None:
        return
    try:
        gl._write({"kind": kind, "t": round(float(bot.time), 1),
                   "xy": [round(float(pos.x), 1), round(float(pos.y), 1)]})
    except Exception:
        pass
