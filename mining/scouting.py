"""
ScoutingTracker — heuristic Bayesian-ish enemy strategy classifier.

Maintains a score per pre-defined enemy strategy. Each step, looks at
visible enemy units + structures and increments scores using a simple
indicator/anti-indicator weighting plus an early-window bonus (units
seen before T_EARLY_GAME count more — they're committed signals
rather than tech-up afterthoughts).

Output is consumed by MacroPolicy transitions:
  - top_hypothesis() — name of most likely strategy + its raw score
  - has_air_threat() — bool aggregate over air-strategy scores
  - has_zealot_rush() — early-zealot-rush flag
  - has_mech_signal() — mass-roach / siege-tank flag
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple

from sc2.bot_ai import BotAI
from sc2.ids.unit_typeid import UnitTypeId


T_EARLY_GAME = 4 * 60.0   # 4 game minutes — commitment window


@dataclass
class StrategyDef:
    name: str
    indicators: Dict[UnitTypeId, float] = field(default_factory=dict)
    anti_indicators: Dict[UnitTypeId, float] = field(default_factory=dict)
    air_threat: bool = False
    rush_threat: bool = False


# ─── Strategy library ─────────────────────────────────────────

_STRATEGIES = {
    # ── Zerg ──────────────────────────────────────────────────
    "zerg_zergling_rush": StrategyDef(
        name="zerg_zergling_rush",
        indicators={
            UnitTypeId.ZERGLING: 0.4,
            UnitTypeId.SPAWNINGPOOL: 0.6,
        },
        anti_indicators={
            UnitTypeId.ROACHWARREN: -1.5,
            UnitTypeId.LAIR: -0.5,
            UnitTypeId.HYDRALISKDEN: -1.0,
        },
        rush_threat=True,
    ),
    "zerg_roach_push": StrategyDef(
        name="zerg_roach_push",
        indicators={
            UnitTypeId.ROACH: 0.6,
            UnitTypeId.ROACHWARREN: 1.0,
            UnitTypeId.RAVAGER: 0.5,
        },
    ),
    "zerg_mutalisk": StrategyDef(
        name="zerg_mutalisk",
        indicators={
            UnitTypeId.SPIRE: 1.5,
            UnitTypeId.MUTALISK: 0.8,
            UnitTypeId.LAIR: 0.3,
        },
        air_threat=True,
    ),
    "zerg_hydralisk": StrategyDef(
        name="zerg_hydralisk",
        indicators={
            UnitTypeId.HYDRALISKDEN: 1.0,
            UnitTypeId.HYDRALISK: 0.6,
            UnitTypeId.LURKERDEN: 0.8,
            UnitTypeId.LURKER: 0.7,
        },
    ),
    "zerg_late_air": StrategyDef(
        name="zerg_late_air",
        indicators={
            UnitTypeId.GREATERSPIRE: 1.5,
            UnitTypeId.BROODLORD: 1.5,
            UnitTypeId.CORRUPTOR: 0.6,
        },
        air_threat=True,
    ),
    # ── Protoss ───────────────────────────────────────────────
    "protoss_zealot_rush": StrategyDef(
        name="protoss_zealot_rush",
        indicators={
            UnitTypeId.ZEALOT: 0.5,
            UnitTypeId.GATEWAY: 0.4,
        },
        anti_indicators={
            UnitTypeId.CYBERNETICSCORE: -1.0,
            UnitTypeId.ROBOTICSFACILITY: -0.5,
            UnitTypeId.STARGATE: -0.5,
        },
        rush_threat=True,
    ),
    "protoss_stalker": StrategyDef(
        name="protoss_stalker",
        indicators={
            UnitTypeId.CYBERNETICSCORE: 0.5,
            UnitTypeId.STALKER: 0.6,
            UnitTypeId.GATEWAY: 0.3,
        },
    ),
    "protoss_voidray": StrategyDef(
        name="protoss_voidray",
        indicators={
            UnitTypeId.STARGATE: 1.5,
            UnitTypeId.VOIDRAY: 1.0,
            UnitTypeId.PHOENIX: 0.5,
            UnitTypeId.FLEETBEACON: 1.0,
        },
        air_threat=True,
    ),
    "protoss_robo": StrategyDef(
        name="protoss_robo",
        indicators={
            UnitTypeId.ROBOTICSFACILITY: 1.0,
            UnitTypeId.IMMORTAL: 1.0,
            UnitTypeId.COLOSSUS: 1.2,
            UnitTypeId.OBSERVER: 0.3,
        },
    ),
    # ── Terran ────────────────────────────────────────────────
    "terran_bio": StrategyDef(
        name="terran_bio",
        indicators={
            UnitTypeId.BARRACKS: 0.4,
            UnitTypeId.MARINE: 0.3,
            UnitTypeId.MARAUDER: 0.4,
            UnitTypeId.BARRACKSTECHLAB: 0.3,
        },
    ),
    "terran_mech": StrategyDef(
        name="terran_mech",
        indicators={
            UnitTypeId.FACTORY: 0.6,
            UnitTypeId.SIEGETANK: 1.0,
            UnitTypeId.HELLION: 0.4,
            UnitTypeId.THOR: 1.2,
        },
    ),
    "terran_air": StrategyDef(
        name="terran_air",
        indicators={
            UnitTypeId.STARPORT: 0.6,
            UnitTypeId.STARPORTTECHLAB: 0.5,
            UnitTypeId.BANSHEE: 1.0,
            UnitTypeId.BATTLECRUISER: 1.5,
        },
        air_threat=True,
    ),
}


@dataclass
class ScoutingTracker:
    """Updated each `on_step`. Pure observational — no probabilistic
    inference, just a weighted indicator score per strategy."""

    strategy_scores: Dict[str, float] = field(default_factory=dict)
    first_seen: Dict[UnitTypeId, float] = field(default_factory=dict)
    seen_count: Dict[UnitTypeId, int] = field(default_factory=dict)
    last_update_time: float = 0.0

    def update(self, bot: BotAI):
        t = float(bot.time)
        # Tally observations
        for u in bot.enemy_units:
            tid = u.type_id
            self.seen_count[tid] = self.seen_count.get(tid, 0) + 1
            if tid not in self.first_seen:
                self.first_seen[tid] = t
        for s in bot.enemy_structures:
            tid = s.type_id
            self.seen_count[tid] = self.seen_count.get(tid, 0) + 1
            if tid not in self.first_seen:
                self.first_seen[tid] = t

        # Recompute scores from scratch (fast — 12 strategies × ~5 indicators).
        scores: Dict[str, float] = {}
        for name, sdef in _STRATEGIES.items():
            score = 0.0
            for tid, w in sdef.indicators.items():
                if tid in self.seen_count:
                    cap_count = min(3, self.seen_count[tid])
                    score += w * cap_count
                    # Early-game bonus — committed strategies show their
                    # signals before 4 game-minutes.
                    if self.first_seen[tid] < T_EARLY_GAME:
                        score += w * 0.5
            for tid, w in sdef.anti_indicators.items():
                if tid in self.seen_count:
                    score += w * min(3, self.seen_count[tid])
            scores[name] = score
        self.strategy_scores = scores
        self.last_update_time = t

    # ─── Query API used by MacroPolicy ─────────────────────────

    def top_hypothesis(self) -> Tuple[str, float]:
        if not self.strategy_scores:
            return "unknown", 0.0
        name, score = max(self.strategy_scores.items(), key=lambda kv: kv[1])
        if score < 0.5:
            return "unknown", score
        return name, score

    def score(self, strategy_name: str) -> float:
        return self.strategy_scores.get(strategy_name, 0.0)

    def has_air_threat(self) -> bool:
        # Threshold tuned higher: any single observation of an air
        # building (e.g. starport spotted on scout pass) lights up the
        # score around 0.6-0.9. Requiring 2.5+ means we wait for a
        # commitment signal — second air structure or actual air units
        # in combat — before pivoting our composition.
        return sum(self.strategy_scores.get(s, 0.0)
                   for s in ("zerg_mutalisk", "zerg_late_air",
                             "protoss_voidray", "terran_air")) > 2.5

    def has_zealot_rush(self) -> bool:
        return self.strategy_scores.get("protoss_zealot_rush", 0.0) > 1.0

    def has_roach_push(self) -> bool:
        return self.strategy_scores.get("zerg_roach_push", 0.0) > 1.0

    def has_zergling_rush(self) -> bool:
        return self.strategy_scores.get("zerg_zergling_rush", 0.0) > 1.0

    def has_mech_signal(self) -> bool:
        return self.strategy_scores.get("terran_mech", 0.0) > 1.0

    def summary(self) -> str:
        if not self.strategy_scores:
            return "no observations"
        ranked = sorted(self.strategy_scores.items(),
                        key=lambda kv: -kv[1])[:3]
        return ", ".join(f"{n}={s:.1f}" for n, s in ranked)
