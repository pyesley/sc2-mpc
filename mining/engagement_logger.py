"""
Engagement detection and logging.

Each game step, the logger looks for contact between our combat units
and enemy combat units. A new engagement is opened when contact is
first detected; we snapshot the units involved (tags, types, world
positions, HP+shield). The engagement stays open until contact has
been absent for DISENGAGE_GRACE_STEPS steps. On close, we snapshot the
survivors among the original tags and write a JSONL record.

We deliberately do NOT track reinforcements. The point is to capture
the unit pairing at the moment a fight committed; reinforcements that
arrive mid-fight are a different engagement worth their own snapshot.
"""

from __future__ import annotations

import json
import os
import time as _time
from dataclasses import dataclass, asdict
from typing import Dict, List, Optional, Set, Tuple

from sc2.bot_ai import BotAI
from sc2.unit import Unit
from sc2.units import Units


FIGHT_RADIUS = 12.0
DISENGAGE_GRACE_STEPS = 16
SNAPSHOT_RADIUS = FIGHT_RADIUS * 1.6  # how far around contact we capture

# Worker units have can_attack=True but we don't count them as combat —
# probes scouting our base or marines killing an SCV are not the
# engagements we want to mine.
_WORKER_TYPE_NAMES = {"SCV", "PROBE", "DRONE", "MULE"}


@dataclass
class UnitSnapshot:
    tag: int
    type_name: str
    pos: Tuple[float, float]
    hp: float
    shield: float
    hp_max: float
    shield_max: float
    is_flying: bool

    @classmethod
    def from_unit(cls, u: Unit) -> "UnitSnapshot":
        return cls(
            tag=int(u.tag),
            type_name=u.type_id.name,
            pos=(float(u.position.x), float(u.position.y)),
            hp=float(u.health),
            shield=float(u.shield),
            hp_max=float(u.health_max),
            shield_max=float(u.shield_max),
            is_flying=bool(u.is_flying),
        )


@dataclass
class EngagementSnapshot:
    step: int
    time: float
    my_units: List[UnitSnapshot]
    enemy_units: List[UnitSnapshot]


@dataclass
class EngagementRecord:
    engagement_id: str
    build_order: str
    opponent_race: str
    opponent_difficulty: str
    map_name: str
    start: EngagementSnapshot
    end: EngagementSnapshot
    my_lost_tags: List[int]
    enemy_lost_tags: List[int]
    duration: float
    mission: str = "FIGHT"

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class _Active:
    start: EngagementSnapshot
    start_my_tags: Set[int]
    start_enemy_tags: Set[int]
    contact_center: Tuple[float, float]
    last_contact_step: int
    mission: str = "FIGHT"


def _enemy_combat(bot: BotAI) -> Units:
    """Visible enemy combat units (workers + structures excluded)."""
    return bot.enemy_units.filter(
        lambda u: u.can_attack
                  and not u.is_structure
                  and not u.is_mineral_field
                  and u.type_id.name not in _WORKER_TYPE_NAMES
    )


def _any_contact(my: Units, enemy: Units, radius: float) -> Optional[Tuple[float, float]]:
    """Return a center point of first detected contact, or None."""
    if not my or not enemy:
        return None
    for u in my:
        for e in enemy:
            if u.distance_to(e) < radius:
                cx = 0.5 * (u.position.x + e.position.x)
                cy = 0.5 * (u.position.y + e.position.y)
                return (cx, cy)
    return None


def _within(units: Units, center: Tuple[float, float], radius: float) -> List[Unit]:
    cx, cy = center
    out = []
    for u in units:
        dx = u.position.x - cx
        dy = u.position.y - cy
        if dx * dx + dy * dy <= radius * radius:
            out.append(u)
    return out


class EngagementLogger:
    """Drop-in component the bot calls every on_step."""

    def __init__(self, log_path: str, build_order: str,
                 opponent_race: str, opponent_difficulty: str,
                 map_name: str):
        self.log_path = log_path
        self.build_order = build_order
        self.opponent_race = opponent_race
        self.opponent_difficulty = opponent_difficulty
        self.map_name = map_name

        self._active: Optional[_Active] = None
        self.records: List[EngagementRecord] = []
        self._n_engagements = 0
        self._step = 0

        os.makedirs(os.path.dirname(log_path) or ".", exist_ok=True)
        # Truncate so each game's log is independent.
        with open(log_path, "w") as f:
            pass

    def step(self, bot: BotAI, my_army: Units):
        self._step += 1
        my = my_army
        enemy = _enemy_combat(bot)

        if self._active is not None:
            a = self._active
            my_in_eng = [u for u in my if u.tag in a.start_my_tags]
            enemy_in_eng = [u for u in enemy if u.tag in a.start_enemy_tags]

            # Close immediately when one side of the ORIGINAL roster is
            # gone. Otherwise mid-fight reinforcements from elsewhere get
            # blamed on a snapshot that doesn't include them, which
            # creates spurious "lost 800 value to one zergling" records.
            if not enemy_in_eng:
                self._close(bot, my, enemy)
            elif not my_in_eng:
                self._close(bot, my, enemy)
            else:
                # Both rosters still have living members. Continuity =
                # any original-tag pair still within fight radius.
                still_contact = _any_contact(my_in_eng, enemy_in_eng,
                                             FIGHT_RADIUS * 1.5)
                if still_contact is not None:
                    a.last_contact_step = self._step
                elif self._step - a.last_contact_step > DISENGAGE_GRACE_STEPS:
                    self._close(bot, my, enemy)

        if self._active is None:
            contact_center = _any_contact(my, enemy, FIGHT_RADIUS)
            if contact_center is not None:
                self._open(bot, my, enemy, contact_center)

    def finalize_game(self, bot: BotAI):
        """Force-close any open engagement at game end."""
        if self._active is not None:
            self._close(bot, bot.units, _enemy_combat(bot))

    # --- internals ---------------------------------------------------

    def _open(self, bot: BotAI, my: Units, enemy: Units,
              center: Tuple[float, float]):
        my_in = _within(my, center, SNAPSHOT_RADIUS)
        enemy_in = _within(enemy, center, SNAPSHOT_RADIUS)
        if not my_in or not enemy_in:
            return

        snap = EngagementSnapshot(
            step=self._step,
            time=float(bot.time),
            my_units=[UnitSnapshot.from_unit(u) for u in my_in],
            enemy_units=[UnitSnapshot.from_unit(u) for u in enemy_in],
        )

        # Mission inference at open time. Defer the import to avoid a
        # circular dependency (mission_classifier imports UnitSnapshot
        # from this module).
        from .mission_classifier import classify_mission
        our_main = (float(bot.start_location.x), float(bot.start_location.y))
        mission = classify_mission(snap.my_units, snap.enemy_units,
                                   center, our_main)

        self._active = _Active(
            start=snap,
            start_my_tags={u.tag for u in my_in},
            start_enemy_tags={u.tag for u in enemy_in},
            contact_center=center,
            last_contact_step=self._step,
            mission=mission,
        )

    def _close(self, bot: BotAI, my: Units, enemy: Units):
        a = self._active
        # Final survivors among the original tags (anyone else dropped from
        # vision is treated as dead — biased toward "we won" in the rare
        # case enemy walked out of vision intact, but for our purposes
        # vision loss IS effectively "they're not contributing anymore").
        final_my_tags = {u.tag for u in my} & a.start_my_tags
        final_enemy_tags = {u.tag for u in enemy} & a.start_enemy_tags

        end_my = [UnitSnapshot.from_unit(u) for u in my
                  if u.tag in final_my_tags]
        end_enemy = [UnitSnapshot.from_unit(u) for u in enemy
                     if u.tag in final_enemy_tags]

        end_snap = EngagementSnapshot(
            step=self._step,
            time=float(bot.time),
            my_units=end_my,
            enemy_units=end_enemy,
        )

        my_lost = sorted(a.start_my_tags - final_my_tags)
        enemy_lost = sorted(a.start_enemy_tags - final_enemy_tags)

        self._n_engagements += 1
        eid = (f"{self.build_order}_{self.opponent_difficulty}_"
               f"{int(_time.time())}_{self._n_engagements:02d}")

        rec = EngagementRecord(
            engagement_id=eid,
            build_order=self.build_order,
            opponent_race=self.opponent_race,
            opponent_difficulty=self.opponent_difficulty,
            map_name=self.map_name,
            start=a.start,
            end=end_snap,
            my_lost_tags=my_lost,
            enemy_lost_tags=enemy_lost,
            duration=float(bot.time) - a.start.time,
            mission=a.mission,
        )
        self.records.append(rec)

        with open(self.log_path, "a") as f:
            f.write(json.dumps(rec.to_dict()) + "\n")

        self._active = None
