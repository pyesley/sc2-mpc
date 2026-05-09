"""Layer A — Symbol vocabulary + grounding.

A symbol is a name like "enemy_main" or "enemy_natural_mineral_line" that
unambiguously refers to a location in the current game. The grounding
function maps a symbol to (x, y) at runtime by querying the bot and the
ObservationLog.

This is the single point at which natural-language action specs become
concrete moves. Adding a new spatial concept means adding a symbol here
and a single grounding case below — nothing else.

The vocabulary is intentionally small. Claude (or a human) writing a
ScoutActionSpec must use one of these names; misspellings fail loudly.
"""

from __future__ import annotations

from typing import Optional, Tuple


# ── Vocabulary ───────────────────────────────────────────────

class Symbol:
    """String-typed symbol names. Use the class attributes, not raw
    strings, when authoring specs — typos otherwise fail at runtime."""

    # Enemy locations (require enemy_main/natural to be known)
    ENEMY_MAIN = "enemy_main"
    ENEMY_NATURAL = "enemy_natural"
    ENEMY_THIRD = "enemy_third"

    # Mineral lines — centroids of mineral fields near each location
    ENEMY_MINERAL_LINE = "enemy_mineral_line"
    ENEMY_NATURAL_MINERAL_LINE = "enemy_natural_mineral_line"

    # Corners of the enemy main perimeter (for circling / peeking)
    ENEMY_MAIN_CORNER_NE = "enemy_main_corner_NE"
    ENEMY_MAIN_CORNER_NW = "enemy_main_corner_NW"
    ENEMY_MAIN_CORNER_SE = "enemy_main_corner_SE"
    ENEMY_MAIN_CORNER_SW = "enemy_main_corner_SW"

    # Approach geometry
    ENEMY_RAMP = "enemy_ramp"
    ENEMY_PATH_MIDPOINT = "enemy_path_midpoint"

    # Watchtowers (fall back to ENEMY_PATH_MIDPOINT when unavailable)
    WATCHTOWER_N = "watchtower_N"
    WATCHTOWER_S = "watchtower_S"

    # Friendly locations
    HOME_MAIN = "home_main"
    HOME_NATURAL = "home_natural"


ALL_SYMBOLS = (
    Symbol.ENEMY_MAIN,
    Symbol.ENEMY_NATURAL,
    Symbol.ENEMY_THIRD,
    Symbol.ENEMY_MINERAL_LINE,
    Symbol.ENEMY_NATURAL_MINERAL_LINE,
    Symbol.ENEMY_MAIN_CORNER_NE,
    Symbol.ENEMY_MAIN_CORNER_NW,
    Symbol.ENEMY_MAIN_CORNER_SE,
    Symbol.ENEMY_MAIN_CORNER_SW,
    Symbol.ENEMY_RAMP,
    Symbol.ENEMY_PATH_MIDPOINT,
    Symbol.WATCHTOWER_N,
    Symbol.WATCHTOWER_S,
    Symbol.HOME_MAIN,
    Symbol.HOME_NATURAL,
)


# ── Grounding ────────────────────────────────────────────────

# Corner offset from main centroid. Mains are ~14 wide so ±6 from centroid
# puts us on the perimeter without being clipped by buildings/cliffs.
_CORNER_OFFSET = 6.0


def ground_symbol(symbol: str, bot, log) -> Optional[Tuple[float, float]]:
    """Resolve a symbol to (x, y) for the current game state.

    Returns None if the symbol is not currently resolvable (e.g., the
    enemy natural hasn't been inferred yet). Callers must handle None
    gracefully — typically by skipping the action entirely.
    """
    if symbol not in _GROUNDERS:
        # Unknown symbol — fail loudly so spec authors notice typos
        raise KeyError(f"Unknown scout-action symbol: {symbol!r}. "
                       f"Valid: {sorted(ALL_SYMBOLS)}")
    return _GROUNDERS[symbol](bot, log)


# ── Per-symbol grounding helpers ─────────────────────────────

def _enemy_main(bot, log) -> Optional[Tuple[float, float]]:
    if log.enemy_main_pos is not None:
        return log.enemy_main_pos
    try:
        p = bot.enemy_start_locations[0]
        return (float(p.x), float(p.y))
    except Exception:
        return None


def _home_main(bot, log) -> Optional[Tuple[float, float]]:
    try:
        p = bot.start_location
        return (float(p.x), float(p.y))
    except Exception:
        return None


def _enemy_natural(bot, log) -> Optional[Tuple[float, float]]:
    return log.enemy_natural_pos


def _home_natural(bot, log) -> Optional[Tuple[float, float]]:
    home = _home_main(bot, log)
    if home is None:
        return None
    return _closest_other_expansion(bot, home)


def _enemy_third(bot, log) -> Optional[Tuple[float, float]]:
    main = _enemy_main(bot, log)
    nat = _enemy_natural(bot, log)
    if main is None or nat is None:
        return None
    try:
        exps = list(bot.expansion_locations_list)
    except Exception:
        return None
    best = None
    best_d = None
    for p in exps:
        x, y = float(p.x), float(p.y)
        # Skip the main and the natural
        if (x - main[0]) ** 2 + (y - main[1]) ** 2 < 16.0:
            continue
        if (x - nat[0]) ** 2 + (y - nat[1]) ** 2 < 16.0:
            continue
        # The third is the next-closest to the main
        d = (x - main[0]) ** 2 + (y - main[1]) ** 2
        if best_d is None or d < best_d:
            best_d = d
            best = (x, y)
    return best


def _enemy_mineral_line(bot, log) -> Optional[Tuple[float, float]]:
    return _mineral_line_near(bot, _enemy_main(bot, log))


def _enemy_natural_mineral_line(bot, log) -> Optional[Tuple[float, float]]:
    return _mineral_line_near(bot, _enemy_natural(bot, log))


def _enemy_main_corner_NE(bot, log):
    return _corner_offset(bot, log, +1, +1)


def _enemy_main_corner_NW(bot, log):
    return _corner_offset(bot, log, -1, +1)


def _enemy_main_corner_SE(bot, log):
    return _corner_offset(bot, log, +1, -1)


def _enemy_main_corner_SW(bot, log):
    return _corner_offset(bot, log, -1, -1)


def _enemy_ramp(bot, log) -> Optional[Tuple[float, float]]:
    """Best-effort enemy ramp position. python-sc2 has main_base_ramp
    for the player but no equivalent for the enemy. Approximate: midpoint
    between enemy_main and enemy_natural, which is usually near the ramp."""
    main = _enemy_main(bot, log)
    nat = _enemy_natural(bot, log)
    if main is None or nat is None:
        return main
    return ((main[0] + nat[0]) / 2.0, (main[1] + nat[1]) / 2.0)


def _enemy_path_midpoint(bot, log) -> Optional[Tuple[float, float]]:
    home = _home_main(bot, log)
    enemy = _enemy_main(bot, log)
    if home is None or enemy is None:
        return None
    return ((home[0] + enemy[0]) / 2.0, (home[1] + enemy[1]) / 2.0)


def _watchtower_N(bot, log) -> Optional[Tuple[float, float]]:
    return _watchtower_pick(bot, prefer_north=True)


def _watchtower_S(bot, log) -> Optional[Tuple[float, float]]:
    return _watchtower_pick(bot, prefer_north=False)


def _watchtower_pick(bot, prefer_north: bool) -> Optional[Tuple[float, float]]:
    """Pick a watchtower from bot.state.units (XelnagaTower) or fall back
    to None."""
    try:
        towers = []
        # python-sc2: bot.watchtowers gives current Xel'Naga tower units
        for u in getattr(bot, "watchtowers", []) or []:
            towers.append((float(u.position.x), float(u.position.y)))
    except Exception:
        return None
    if not towers:
        return None
    towers.sort(key=lambda xy: xy[1], reverse=prefer_north)
    return towers[0]


# ── Building blocks ─────────────────────────────────────────

def _corner_offset(bot, log, sx: int, sy: int) -> Optional[Tuple[float, float]]:
    main = _enemy_main(bot, log)
    if main is None:
        return None
    return (main[0] + sx * _CORNER_OFFSET, main[1] + sy * _CORNER_OFFSET)


def _mineral_line_near(bot, anchor) -> Optional[Tuple[float, float]]:
    if anchor is None:
        return None
    try:
        minerals = list(bot.mineral_field)
    except Exception:
        return None
    if not minerals:
        return anchor
    near = []
    for m in minerals:
        try:
            x, y = float(m.position.x), float(m.position.y)
        except Exception:
            continue
        if (x - anchor[0]) ** 2 + (y - anchor[1]) ** 2 < 14.0 ** 2:
            near.append((x, y))
    if not near:
        return anchor
    cx = sum(x for x, _ in near) / len(near)
    cy = sum(y for _, y in near) / len(near)
    return (cx, cy)


def _closest_other_expansion(bot, anchor) -> Optional[Tuple[float, float]]:
    try:
        exps = list(bot.expansion_locations_list)
    except Exception:
        return None
    best = None
    best_d = None
    for p in exps:
        x, y = float(p.x), float(p.y)
        d = (x - anchor[0]) ** 2 + (y - anchor[1]) ** 2
        if d < 16.0:
            continue   # the anchor itself
        if best_d is None or d < best_d:
            best_d = d
            best = (x, y)
    return best


# ── Dispatch table ──────────────────────────────────────────

_GROUNDERS = {
    Symbol.ENEMY_MAIN: _enemy_main,
    Symbol.ENEMY_NATURAL: _enemy_natural,
    Symbol.ENEMY_THIRD: _enemy_third,
    Symbol.ENEMY_MINERAL_LINE: _enemy_mineral_line,
    Symbol.ENEMY_NATURAL_MINERAL_LINE: _enemy_natural_mineral_line,
    Symbol.ENEMY_MAIN_CORNER_NE: _enemy_main_corner_NE,
    Symbol.ENEMY_MAIN_CORNER_NW: _enemy_main_corner_NW,
    Symbol.ENEMY_MAIN_CORNER_SE: _enemy_main_corner_SE,
    Symbol.ENEMY_MAIN_CORNER_SW: _enemy_main_corner_SW,
    Symbol.ENEMY_RAMP: _enemy_ramp,
    Symbol.ENEMY_PATH_MIDPOINT: _enemy_path_midpoint,
    Symbol.WATCHTOWER_N: _watchtower_N,
    Symbol.WATCHTOWER_S: _watchtower_S,
    Symbol.HOME_MAIN: _home_main,
    Symbol.HOME_NATURAL: _home_natural,
}
