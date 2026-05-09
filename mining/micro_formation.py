"""Concave-arc formation generator for the CONCAVE_ENGAGE strategy.

The geometric expression of Lanchester: more of your guns shooting at
the enemy at the same time. Pros set up concaves before contact.

Algorithm:
  1. Pick the staging point: a position on the line from the army
     centroid to the target, set back from the target by
     ENGAGE_DISTANCE (= max friendly weapon range + buffer).
  2. Sort units by ROLE: FRONT-line first, MID, then REAR/HEALER.
  3. Place each unit on the arc:
        FRONT: arc radius = ENGAGE_DISTANCE      (closest to enemy)
        MID:   arc radius = ENGAGE_DISTANCE + 1.5
        REAR:  arc radius = ENGAGE_DISTANCE + 3.0
        HEALER:radius      = ENGAGE_DISTANCE + 4.5
     Within each ring, units are spaced across an arc width
     proportional to count.
  4. The arc OPENS toward the enemy (concave) — units fan out around the
     line of advance.

Triggered when the army is approaching but no enemy is in vision yet.
Once an enemy is in vision range, control hands off to M3 primitives.
"""

from __future__ import annotations

import math
import os
from typing import Dict, List, Optional, Set, Tuple

from sc2.position import Point2

from . import micro_data as md


# ── env knobs ───────────────────────────────────────────────

def _f(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, str(default)))
    except ValueError:
        return default


# Distance from target where we want the FRONT line to halt.
def engage_distance() -> float:
    return _f("W_FORMATION_ENGAGE_DIST", 9.0)


# Half-arc width in radians (e.g. π/2 = 90° fan).
def arc_half_width() -> float:
    return _f("W_FORMATION_ARC_HALF_RAD", math.pi / 2.5)   # ~72°


# Per-role radial offset behind the FRONT line.
_ROLE_OFFSET: Dict[str, float] = {
    "FRONT":  0.0,
    "MID":    1.8,
    "REAR":   3.5,
    "SIEGE":  3.5,
    "HEALER": 4.8,
    "CASTER": 3.0,
    "AIR":    0.0,
    "OTHER":  2.0,
}


# Within-arc spacing (game units between adjacent unit slots).
SLOT_SPACING = 1.4


def _centroid(units) -> Optional[Point2]:
    pts = [u.position for u in units]
    if not pts:
        return None
    cx = sum(p.x for p in pts) / len(pts)
    cy = sum(p.y for p in pts) / len(pts)
    return Point2((cx, cy))


def _role(unit) -> str:
    try:
        return md.role_of(unit.type_id.name)
    except AttributeError:
        return "OTHER"


def is_formed_up(units, target: Point2,
                  tolerance: float = 2.5) -> bool:
    """True when every unit is within `tolerance` of its slot. Used to
    decide when to release the army from formation into engagement
    mode."""
    if not units:
        return True
    waypoints = compute_concave_slots(units, target)
    if not waypoints:
        return True
    for u in units:
        wp = waypoints.get(u.tag)
        if wp is None:
            continue
        if u.position.distance_to(wp) > tolerance:
            return False
    return True


def compute_concave_slots(units, target: Point2) -> Dict[int, Point2]:
    """Return {unit_tag: waypoint} for an arc-formation around `target`.

    Units that don't fit our role table get OTHER offsets. Air units
    get FRONT offsets (they ignore terrain).
    """
    if not units:
        return {}
    centroid = _centroid(units)
    if centroid is None:
        return {}

    # Direction of advance (centroid → target)
    dx = target.x - centroid.x
    dy = target.y - centroid.y
    dist = math.hypot(dx, dy)
    if dist < 0.5:
        return {}
    advance = (dx / dist, dy / dist)
    perp = (-advance[1], advance[0])   # left-hand normal

    # The arc CENTER (where the front-line keystone unit should be)
    eng = engage_distance()
    keystone_x = target.x - advance[0] * eng
    keystone_y = target.y - advance[1] * eng

    # Group units by role
    by_role: Dict[str, List] = {}
    for u in units:
        by_role.setdefault(_role(u), []).append(u)

    waypoints: Dict[int, Point2] = {}
    arc_half = arc_half_width()

    for role, group in by_role.items():
        # Sort within role by tag (deterministic) so slots stay stable
        group_sorted = sorted(group, key=lambda u: u.tag)
        n = len(group_sorted)
        offset_back = _ROLE_OFFSET.get(role, 2.0)
        # Place units on an arc centered on (keystone_x, keystone_y)
        # offset back by `offset_back`, fanned out across [-arc_half,
        # +arc_half].
        for i, u in enumerate(group_sorted):
            # i ranges 0..n-1; t in [-1, 1]
            if n == 1:
                t = 0.0
            else:
                t = (2 * i / (n - 1)) - 1.0   # -1 .. +1
            theta = t * arc_half
            # Place on arc:
            #   forward axis  = "back" from keystone (along -advance)
            #   sideways axis = perp
            r = SLOT_SPACING * (n - 1) / 2.0   # arc size scales with count
            # Project (radial distance r in the arc) into world coords
            sx = math.sin(theta) * r
            cx = math.cos(theta) * r
            world_x = (keystone_x
                        + perp[0] * sx
                        + (-advance[0]) * (offset_back + cx * 0.0))
            world_y = (keystone_y
                        + perp[1] * sx
                        + (-advance[1]) * (offset_back + cx * 0.0))
            waypoints[u.tag] = Point2((world_x, world_y))

    return waypoints


def assign_formation(units, target: Point2) -> Set[int]:
    """Move each unit toward its concave slot. Returns the set of unit
    tags actually issued a move command (units already at their slot
    are NOT claimed, so the dispatcher's caller can attack-move them
    instead of leaving them idle). Idempotent — calling each step is
    fine.
    """
    waypoints = compute_concave_slots(units, target)
    if not waypoints:
        return set()
    acted: Set[int] = set()
    for u in units:
        wp = waypoints.get(u.tag)
        if wp is None:
            continue
        # Already there? skip the redundant move() call.
        if u.position.distance_to(wp) < 1.0:
            continue
        u.move(wp)
        acted.add(u.tag)
    return acted
