"""Intel — cheap reconnaissance and the rules that act on it.

Nov 2026 audit (88 games vs Hard): the bot lost 4.6 SCVs a game on
scouting runs, never used a Scanner Sweep (every game had an Orbital
Command; all its energy went to MULEs), never built the Reaper its
scout library already has missions for, and the enemy-army count it
did collect fed only the attack gate.

Everything here is a plain function of the bot, each with its own
switch, so one batch can test one behaviour.

  W_SCAN_DISABLE=1        no scans at all (MULE-only, the old way)
  W_SCAN_RESERVE_T=240    from this game time keep 50 energy for a scan
  W_SCAN_COOLDOWN_S=25    minimum gap between scans
  W_SCAN_ATTACK_FRESH_S=60  a pre-attack scan younger than this is reused
  W_REAPER_SCOUT=0/1      build one early Reaper for the scout missions
  W_EXPAND_BY_INTEL=0/1   expansion waits for a favourable army ratio
  W_WAVE_WARN=0/1         pull to the ramp when a wave is seen coming
"""

from __future__ import annotations

import os
from typing import Optional

from sc2.ids.ability_id import AbilityId
from sc2.ids.unit_typeid import UnitTypeId
from sc2.position import Point2

from . import micro_data as md

SCAN_ENERGY = 50.0


def _f(name: str, default: str) -> float:
    return float(os.environ.get(name, default))


def _on(name: str, default: str = "0") -> bool:
    return os.environ.get(name, default) == "1"


# ── Scanner sweep ────────────────────────────────────────────────────

def scans_enabled() -> bool:
    return not _on("W_SCAN_DISABLE")


def mule_energy_needed(bot) -> float:
    """Energy an Orbital must hold before it may drop a MULE. Once the
    game is old enough for attacks, one scan's worth stays in reserve."""
    if scans_enabled() and bot.time >= _f("W_SCAN_RESERVE_T", "240"):
        # a hidden enemy has been seen (mining/detection.py): keep a
        # second scan back for it
        if getattr(bot, "_detect_seen_t", None) is not None:
            return 3 * SCAN_ENERGY
        return 2 * SCAN_ENERGY
    return SCAN_ENERGY


def _scan_caster(bot):
    best = None
    for oc in bot.townhalls(UnitTypeId.ORBITALCOMMAND).ready:
        if oc.energy >= SCAN_ENERGY and (
                best is None or oc.energy > best.energy):
            best = oc
    return best


def can_scan(bot) -> bool:
    if not scans_enabled():
        return False
    if bot.time - getattr(bot, "_scan_last_t", -1e9) < _f(
            "W_SCAN_COOLDOWN_S", "25"):
        return False
    return _scan_caster(bot) is not None


def scan(bot, pos: Point2, reason: str) -> bool:
    """Scanner Sweep at `pos`. Returns True if the order was issued."""
    if not can_scan(bot):
        return False
    oc = _scan_caster(bot)
    try:
        oc(AbilityId.SCANNERSWEEP_SCAN, pos)
    except Exception as e:
        print(f"[INTEL] scan failed: {type(e).__name__}: {e}")
        return False
    bot._scan_last_t = float(bot.time)
    bot._scan_last_reason = reason
    print(f"[INTEL] SCAN ({reason}) at t={bot.time:.0f}s "
          f"-> ({pos.x:.0f},{pos.y:.0f})")
    gl = getattr(bot, "game_log", None)
    if gl is not None:
        try:
            gl._write({"kind": "scan", "t": round(float(bot.time), 1),
                       "why": reason,
                       "xy": [round(float(pos.x), 1),
                              round(float(pos.y), 1)]})
        except Exception:
            pass
    return True


def enemy_main_scan_point(bot) -> Point2:
    """Scan centre for 'what is waiting for us': the enemy main, pulled
    a little toward our side so the ramp and the army parked at it fall
    inside the 13-tile sweep."""
    main = bot.enemy_start_locations[0]
    return main.towards(bot.start_location, _f("W_SCAN_MAIN_PULL", "5"))


def pre_attack_scan(bot) -> bool:
    """Called when the attack gate is about to open. Returns True when
    the launch should wait a moment: a scan was just cast and the
    observation log has not absorbed it yet. The gate then re-evaluates
    against what the scan showed. With no energy the launch proceeds
    unscanned, as before."""
    if not scans_enabled():
        return False
    now = float(bot.time)
    last = getattr(bot, "_scan_attack_t", -1e9)
    settle = _f("W_SCAN_SETTLE_S", "2.0")
    if now - last < settle:
        return True                       # scan in the air, wait
    if now - last < _f("W_SCAN_ATTACK_FRESH_S", "60"):
        return False                      # recent look, go
    if scan(bot, enemy_main_scan_point(bot), "pre_attack"):
        bot._scan_attack_t = now
        return True
    return False


def scan_unseen_attackers(bot, army_center: Point2) -> bool:
    """The army is taking fire from something it cannot see (cliff
    guard trigger). Light up the ground ahead of it."""
    ahead = army_center.towards(bot.enemy_start_locations[0],
                                _f("W_SCAN_AHEAD", "7"))
    return scan(bot, ahead, "unseen_fire")


# ── Reaper scout ─────────────────────────────────────────────────────

def maybe_train_reaper(bot) -> bool:
    """One Reaper, early, for the scout library's reaper missions (it
    climbs the cliff into the enemy main and outruns early units).
    Replacements up to W_REAPER_MAX while t < W_REAPER_UNTIL."""
    if not _on("W_REAPER_SCOUT"):
        return False
    if bot.time > _f("W_REAPER_UNTIL", "300"):
        return False
    made = getattr(bot, "_reapers_ordered", 0)
    if made >= int(_f("W_REAPER_MAX", "1")):
        return False
    if bot.units(UnitTypeId.REAPER).amount + bot.already_pending(
            UnitTypeId.REAPER) > 0:
        return False
    if not bot.can_afford(UnitTypeId.REAPER):
        return False
    for rax in bot.structures(UnitTypeId.BARRACKS).ready.idle:
        try:
            rax.train(UnitTypeId.REAPER)
        except Exception:
            return False
        bot._reapers_ordered = made + 1
        print(f"[INTEL] REAPER scout ordered at t={bot.time:.0f}s")
        return True
    return False


# ── SCV scout restraint (read by the scout optimizer) ────────────────

def scv_scout_allowed(bot, spec_name: str, scv_kills: int) -> bool:
    """SCV scouts died 404 times in 88 games; the perimeter-circling
    mission died 164 times out of 181. Keep the early look, then stop:
      * never the circling mission (W_SCOUT_CIRCLE=1 restores it),
      * no SCV scouts after W_SCOUT_SCV_UNTIL (180 s),
      * none once W_SCOUT_SCV_MAX_KILLS (1) have died.
    Off by default (W_SCOUT_RESTRAINT=1 enables): the 44-game test cut
    SCV scout deaths from 4.4 to 1.0 a game but won 43% against 48%,
    and the minute-7 army halved (16 -> 8). With less scouting the
    attack gate's enemy estimate runs low, so it launches early and
    the army dies. Needs scans or a better estimate before it pays."""
    if not _on("W_SCOUT_RESTRAINT") or _on("W_SCOUT_RESTRAINT_DISABLE"):
        return True
    if "circle" in spec_name and not _on("W_SCOUT_CIRCLE"):
        return False
    if bot.time > _f("W_SCOUT_SCV_UNTIL", "180"):
        return False
    if scv_kills >= int(_f("W_SCOUT_SCV_MAX_KILLS", "1")):
        return False
    return True


# ── Acting on the enemy army count ───────────────────────────────────

def army_ratio(bot, my_army) -> Optional[float]:
    """Our Lanchester strength over the enemy's best-known army (the
    observation log's max counts). None when no enemy combat unit has
    ever been seen, i.e. we know nothing."""
    from . import micro_eval
    try:
        ev = micro_eval.evaluate_with_observation(
            my_army, bot.observation_log)
    except Exception:
        return None
    if ev.n_them <= 0:
        return None
    return float(ev.ratio)


def expansion_safe(bot, my_army, race_min_t: float) -> bool:
    """W_EXPAND_BY_INTEL=1: replace the fixed per-race expansion time
    with what we know. From W_EXPAND_EARLIEST (200 s) expand as soon as
    our army is at least W_EXPAND_SAFE_RATIO (1.3) times the enemy's
    known army; expand regardless at W_EXPAND_LATEST (345 s). Knowing
    nothing counts as unsafe. Off: just the race time."""
    if not _on("W_EXPAND_BY_INTEL"):
        return bot.time >= race_min_t
    t = float(bot.time)
    if t < _f("W_EXPAND_EARLIEST", "200"):
        return False
    if t >= _f("W_EXPAND_LATEST", "345"):
        return True
    r = army_ratio(bot, my_army)
    return r is not None and r >= _f("W_EXPAND_SAFE_RATIO", "1.3")


def wave_incoming(bot) -> bool:
    """W_WAVE_WARN=1: at least W_WAVE_MIN_UNITS (4) enemy combat units
    are visible within W_WAVE_RADIUS (40) of our start but still outside
    the defence radius. On Simple64 the mains are ~45 apart, so this is
    only a few seconds of warning; it is used to gather at the ramp
    before the wave arrives rather than after."""
    if not _on("W_WAVE_WARN"):
        return False
    home = bot.start_location
    r = _f("W_WAVE_RADIUS", "40")
    n = 0
    for e in bot.enemy_units:
        if not md.is_combat(e.type_id.name):
            continue
        if e.distance_to(home) <= r:
            n += 1
    hit = n >= int(_f("W_WAVE_MIN_UNITS", "4"))
    if hit and not getattr(bot, "_wave_warned", False):
        bot._wave_warned = True
        gl = getattr(bot, "game_log", None)
        if gl is not None:
            try:
                gl._write({"kind": "wave_warning",
                           "t": round(float(bot.time), 1), "n": n})
            except Exception:
                pass
    if not hit:
        bot._wave_warned = False
    return hit
