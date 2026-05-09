"""Synthetic micro scenario tester.

Spawn a specified composition on Flat32 and run the bot's exact micro
pipeline (MicroDispatcher + BattleTracker + fallback) without going
through a full game build. Each scenario completes in 5-10 wall-seconds.

Examples:

    # 15 marines vs 1 marine — the smoking-gun scenario
    python3 -m mining.scenario_micro --us 15:MARINE --them 1:MARINE

    # MMM vs Roach/Hydra
    python3 -m mining.scenario_micro \\
        --us 12:MARINE,4:MARAUDER,2:MEDIVAC \\
        --them 6:ROACH,4:HYDRALISK

Outputs (same as a full game):
    mining/event_logs/synth_<run>/<scenario_id>.jsonl
    mining/event_logs/synth_<run>/<scenario_id>_battle_snapshots.json
    mining/battles/synth_<run>/<scenario_id>_battles.pdf

Architecture:
    Use a Bot vs VeryEasy Computer (the Computer is a placeholder; we
    spawn the enemy units via debug_create_unit as player_id=2). The
    Computer's own units stay at its base, irrelevant.
"""

from __future__ import annotations

import argparse
import asyncio
import os
import time as _time
from collections import Counter
from typing import List, Tuple

from sc2 import maps
from sc2.bot_ai import BotAI
from sc2.data import Race, Difficulty, Result
from sc2.ids.unit_typeid import UnitTypeId
from sc2.main import run_game
from sc2.player import Bot, Computer
from sc2.position import Point2

from .battle_tracker import BattleTracker
from .engagement_logger import EngagementLogger
from .game_log import GameLog
from .micro_dispatcher import MicroDispatcher


# Spawn locations scale with map size. For Flat32, 16u apart. For
# Flat96, 32u apart (room for 100+-unit armies). Map-name-driven
# defaults in _spawn_centers_for_map().
US_SPAWN_CENTER = Point2((24.0, 32.0))
THEM_SPAWN_CENTER = Point2((40.0, 32.0))
SPAWN_JITTER = 1.5


def _spawn_centers_for_map(map_name: str):
    """Return (us_center, them_center) suited to the map's playable
    area. Bigger maps space the armies further apart so 100+-unit
    spawns don't overlap or fall off the map."""
    name = (map_name or "").lower()
    if "flat128" in name:
        return Point2((48.0, 64.0)), Point2((80.0, 64.0))
    if "flat96" in name:
        return Point2((32.0, 48.0)), Point2((64.0, 48.0))
    if "flat64" in name:
        return Point2((22.0, 32.0)), Point2((42.0, 32.0))
    # Default = Flat32 layout
    return Point2((24.0, 32.0)), Point2((40.0, 32.0))


def _parse_comp(s: str) -> List[Tuple[UnitTypeId, int]]:
    """Parse "15:MARINE,4:MARAUDER" → [(MARINE, 15), (MARAUDER, 4)]."""
    out = []
    for part in s.split(","):
        part = part.strip()
        if not part:
            continue
        if ":" not in part:
            raise ValueError(f"bad comp piece {part!r}; expected COUNT:TYPE")
        cnt_s, name = part.split(":", 1)
        n = int(cnt_s)
        utid = getattr(UnitTypeId, name.upper())
        out.append((utid, n))
    return out


def _scatter_positions(center: Point2, n: int, jitter: float = SPAWN_JITTER) -> List[Point2]:
    """Scatter n positions around center within a small grid."""
    if n <= 0:
        return []
    import math
    out = []
    cols = int(math.ceil(math.sqrt(n)))
    spacing = jitter
    for i in range(n):
        r = i // cols
        c = i % cols
        dx = (c - (cols - 1) / 2) * spacing
        dy = (r - ((n - 1) // cols) / 2) * spacing
        out.append(Point2((center.x + dx, center.y + dy)))
    return out


class MicroTestBot(BotAI):
    """Spawns the configured composition then runs the bot's combat
    block (engagement_logger + battle_tracker + dispatcher + fallback)
    until one side is dead or TIME_LIMIT s elapses."""

    TIME_LIMIT_S = 30.0

    def __init__(self, us_comp, them_comp, scenario_id, run_name=""):
        super().__init__()
        self.us_comp = us_comp
        self.them_comp = them_comp
        self.scenario_id = scenario_id
        self.run_name = run_name

        # Lifecycle
        self.spawn_done = False
        self.battle_started = False
        self.our_tags: set = set()
        self.enemy_tags: set = set()
        # Snapshot of pre-existing enemy units (Computer's natural CC +
        # workers) BEFORE we spawn any of our scenario enemies. We use
        # this to subtract Computer's natural roster from enemy_tags so
        # them_alive reports only the units we explicitly spawned.
        self._pre_spawn_enemy_tags: set = set()
        self.start_time: float = 0.0
        self.last_status_t: float = 0.0
        self.ended = False
        self.outcome = "UNKNOWN"

        # Dispatch artifacts. Mirror the macro_bot wiring so the same
        # diagnostics pipeline applies.
        log_out_dir = (os.path.join("mining", "event_logs",
                                      f"synth_{run_name}")
                        if run_name else "mining/event_logs")
        self.game_log = GameLog(scenario_id, out_dir=log_out_dir)
        self.micro = MicroDispatcher()
        self.battle_tracker = None
        # Engagement logger — needs a sister log path (we use a temp).
        eng_log_path = os.path.join(
            log_out_dir, f"{scenario_id}_engagements.jsonl")
        self.logger = EngagementLogger(
            log_path=eng_log_path,
            build_order="synth", opponent_race="Random",
            opponent_difficulty="Synth", map_name="Flat32",
        )

    async def on_step(self, iteration: int):
        if self.ended:
            return

        # ── First step: spawn units ─────────────────
        if iteration == 0:
            await self._spawn_units()
            self.spawn_done = True
            return

        # ── Wait for spawns to register ─────────────
        if not self.battle_started:
            n_us = sum(n for _, n in self.us_comp)
            n_them = sum(n for _, n in self.them_comp)
            n_us_now = len(self.units)
            n_them_now = len(self.enemy_units)
            ok = (n_us_now >= n_us and n_them_now >= n_them)
            # Watchdog: at least 5 game-seconds of waiting before declaring
            # spawn-incomplete. Big-army spawns (90+ units) need time for
            # debug_create_unit to register all of them. The first window
            # is permissive — wait until we have ≥80% of expected units OR
            # 8 game-seconds have passed.
            soft_ok = (n_us_now >= 0.8 * n_us
                        and n_them_now >= 0.8 * n_them)
            if not ok and self.time >= 5.0 and soft_ok:
                print(f"[SCENARIO] {self.scenario_id} watchdog: "
                       f"forcing start with us={n_us_now}/{n_us} "
                       f"them={n_them_now}/{n_them} "
                       f"(soft 80% spawn threshold reached)")
                ok = True
            elif not ok and self.time >= 8.0 and (n_us_now > 0 or n_them_now > 0):
                print(f"[SCENARIO] {self.scenario_id} watchdog: "
                       f"forcing start with us={n_us_now}/{n_us} "
                       f"them={n_them_now}/{n_them} "
                       f"(timeout — best-effort)")
                ok = True
            elif not ok and self.time >= 10.0:
                # Total spawn failure — bail out cleanly.
                await self._end("LOSS",
                                  f"spawn failure us={n_us_now}/{n_us} them={n_them_now}/{n_them}")
                return
            if ok:
                self.our_tags = {u.tag for u in self.units}
                # Subtract Computer's natural pre-spawn units so
                # enemy_tags only contains the units WE spawned for
                # this scenario.
                self.enemy_tags = ({u.tag for u in self.enemy_units}
                                     - self._pre_spawn_enemy_tags)
                self.start_time = self.time
                self.battle_started = True
                # Emit meta + force the engagement_logger to detect
                # contact on the next step.
                try:
                    self.game_log.emit_meta(
                        my_race="T", opp_race="?", opp_diff="Synth",
                        map_name="Flat32",
                        env_overrides={
                            "scenario_id": self.scenario_id,
                            "us": str(self.us_comp),
                            "them": str(self.them_comp),
                        })
                except Exception:
                    pass
                print(f"[SCENARIO] {self.scenario_id} ready: "
                      f"us={len(self.our_tags)} them={len(self.enemy_tags)}")
            return

        # ── Active battle: mirror macro_bot.on_step combat block ──
        my_army = self.units.tags_in(list(self.our_tags))
        enemy = self.enemy_units.tags_in(list(self.enemy_tags))

        # Termination conditions
        if not my_army:
            await self._end("LOSS", "all our units dead")
            return
        if not enemy:
            await self._end("WIN", "all enemies dead")
            return
        if self.time - self.start_time > self.TIME_LIMIT_S:
            await self._end("TIMEOUT",
                             f"{my_army.amount} vs {enemy.amount} alive")
            return

        # engagement_logger drives the battle_tracker's open/tick/close
        self.logger.step(self, my_army)
        if self.battle_tracker is None:
            self.battle_tracker = BattleTracker(self.game_log, self.micro)
        try:
            self.battle_tracker.step(self, self.logger, my_army)
        except Exception as e:
            if iteration % 50 == 0:
                print(f"[battle_tracker] step raised {e}")

        # Target = enemy centroid (so dispatcher's evaluator sees them)
        ex = sum(u.position.x for u in enemy) / enemy.amount
        ey = sum(u.position.y for u in enemy) / enemy.amount
        tgt = Point2((ex, ey))

        # Run the dispatcher (same wiring as macro_bot). With M3 default
        # gates (env-var driven), this exercises the exact code path
        # that's been broken.
        try:
            micro_acted = self.micro.step(self, my_army, tgt,
                                            skip_tags=set())
        except Exception as e:
            micro_acted = set()
            if iteration % 50 == 0:
                print(f"[micro] step raised {e}")

        # Fallback attack-move for unclaimed units
        for u in my_army.idle:
            if u.tag in micro_acted:
                continue
            u.attack(tgt)
        # Per-100-iter safety net (matches macro_bot)
        if iteration % 100 == 0:
            for u in my_army:
                if u.tag in micro_acted:
                    continue
                if u.distance_to(tgt) > 8:
                    u.attack(tgt)

        # Periodic console status
        if self.time - self.last_status_t >= 2.0:
            self.last_status_t = self.time
            print(f"  t={self.time - self.start_time:5.1f}s  "
                  f"us={my_army.amount} them={enemy.amount}  "
                  f"phase={self.micro.last_phase()}  "
                  f"prim={self.micro.last_counts()}")

    async def _spawn_units(self):
        # Reveal the map so we can see units the moment they spawn,
        # regardless of vision distance. Critical on bigger maps
        # (Flat96+) where the enemy spawn point sits outside our
        # natural vision range.
        try:
            await self.client.debug_show_map()
        except Exception:
            pass
        # Snapshot Computer Player 2's natural units (CC + workers + any
        # units it already produced) BEFORE we kill or spawn anything,
        # so we can subtract them from end-state counts. We DON'T kill
        # them — Computer's CC needs to survive for the game to keep
        # going, otherwise Player 2 ends and the bot wins prematurely.
        try:
            self._pre_spawn_enemy_tags = {u.tag for u in self.enemy_units}
        except Exception:
            self._pre_spawn_enemy_tags = set()
        # Clear our own pre-existing units (we'll spawn fresh ones)
        try:
            if self.units:
                await self.client.debug_kill_unit(self.units)
        except Exception:
            pass
        # Pick spawn centers based on the map name (passed via env or attr)
        map_name = os.environ.get("SCENARIO_MAP", "Flat32")
        us_center, them_center = _spawn_centers_for_map(map_name)
        # Spawn in batches of CHUNK units to avoid overwhelming the
        # debug_create_unit API. We tested per-unit calls with 60+ units
        # and the protocol drops most of them silently. Batching by type
        # with count=N at slightly different positions is reliable.
        CHUNK = 10
        # Spawn us
        await self._spawn_side(self.us_comp, us_center, player=1, chunk=CHUNK)
        # Spawn them
        await self._spawn_side(self.them_comp, them_center, player=2, chunk=CHUNK)

    async def _spawn_side(self, comp_list, center: Point2,
                           *, player: int, chunk: int = 10) -> None:
        """Spawn a side's army in chunks. For each (type_id, n) entry,
        fire `count=chunk` debug_create_unit calls at slightly offset
        positions until n units of that type are spawned."""
        for type_id, n in comp_list:
            remaining = n
            spawn_idx = 0
            while remaining > 0:
                this_chunk = min(remaining, chunk)
                # Offset each chunk by a small grid step so units don't
                # all stack at the same point (SC2 sometimes drops
                # overlapping spawns).
                row = spawn_idx // 4
                col = spawn_idx % 4
                pos = Point2((center.x + (col - 1.5) * 1.5,
                                center.y + (row - 1.5) * 1.5))
                try:
                    await self.client.debug_create_unit(
                        [[type_id, this_chunk, pos, player]])
                except Exception as e:
                    print(f"[scenario] spawn {type_id.name} x{this_chunk} "
                          f"player={player} failed: {e}")
                    break
                remaining -= this_chunk
                spawn_idx += 1

    async def _end(self, outcome: str, reason: str):
        self.ended = True
        self.outcome = outcome
        elapsed = self.time - self.start_time
        # Count only the units we explicitly spawned for the engagement.
        # Without this filter, them_alive includes the Computer player's
        # natural starting units (CC + 12 workers ≈ 13 extra units),
        # inflating LOSS verdicts on every scenario.
        try:
            us_alive = len(self.units.tags_in(list(self.our_tags))) \
                        if self.our_tags else self.units.amount
            them_alive = len(self.enemy_units.tags_in(list(self.enemy_tags))) \
                          if self.enemy_tags else self.enemy_units.amount
        except Exception:
            us_alive = self.units.amount
            them_alive = self.enemy_units.amount
        print(f"[SCENARIO] OUTCOME={outcome} ({reason}) "
              f"  duration={elapsed:.1f}s  "
              f"us_alive={us_alive} them_alive={them_alive}")
        try:
            self.logger.finalize_game(self)
        except Exception:
            pass
        # Surrender so the game ends quickly and on_end fires.
        try:
            await self.client.leave()
        except Exception:
            pass

    async def on_end(self, game_result):
        # Final outcome event into JSONL
        try:
            self.game_log.emit_outcome(
                t=float(self.time),
                outcome=self.outcome,
                n_engagements=len(self.logger.records),
                phase_history=[],
            )
        except Exception:
            pass
        # Dump per-battle snapshots for the report renderer
        if self.battle_tracker is not None:
            try:
                snap_dir = (os.path.join("mining", "event_logs",
                                            f"synth_{self.run_name}")
                              if self.run_name else "mining/event_logs")
                snap_path = os.path.join(
                    snap_dir,
                    f"{self.scenario_id}_battle_snapshots.json")
                self.battle_tracker.dump_snapshots(snap_path)
            except Exception as e:
                print(f"[battle_tracker] dump on_end failed: {e}")
        # Close game_log
        try:
            self.game_log.close()
        except Exception:
            pass
        # Generate the per-battle PDF report
        try:
            from .battle_report import generate_battle_report
            event_log_dir = (os.path.join("mining", "event_logs",
                                            f"synth_{self.run_name}")
                              if self.run_name else "mining/event_logs")
            jsonl_path = os.path.join(event_log_dir,
                                        f"{self.scenario_id}.jsonl")
            snap_path = os.path.join(event_log_dir,
                                       f"{self.scenario_id}_battle_snapshots.json")
            battle_dir = (os.path.join("mining", "battles",
                                          f"synth_{self.run_name}")
                            if self.run_name else "mining/battles")
            os.makedirs(battle_dir, exist_ok=True)
            battle_pdf = os.path.join(
                battle_dir, f"{self.scenario_id}_battles.pdf")
            if os.path.exists(jsonl_path):
                n = generate_battle_report(
                    jsonl_path,
                    snap_path if os.path.exists(snap_path) else None,
                    battle_pdf,
                    game_id=self.scenario_id)
                print(f"[SCENARIO] battle report saved to {battle_pdf} "
                      f"({n} battles)")
        except Exception as e:
            print(f"[SCENARIO] battle report gen failed: {e}")


def main():
    ap = argparse.ArgumentParser(description="Synthetic micro scenario")
    ap.add_argument("--us", required=True,
                     help='our composition, e.g. "15:MARINE,4:MARAUDER"')
    ap.add_argument("--them", required=True,
                     help='enemy composition, e.g. "1:MARINE"')
    ap.add_argument("--run", default="default",
                     help='RUN_NAME suffix for artifact directories')
    ap.add_argument("--map", default="Flat32",
                     help='map name (must accept debug_create_unit)')
    ap.add_argument("--id", default="",
                     help='scenario id (default = timestamp)')
    ap.add_argument("--time-limit", type=float, default=30.0,
                     help='game-time seconds before TIMEOUT (default 30)')
    args = ap.parse_args()

    us_comp = _parse_comp(args.us)
    them_comp = _parse_comp(args.them)

    scenario_id = args.id or f"s_{int(_time.time())}"
    bot = MicroTestBot(us_comp=us_comp, them_comp=them_comp,
                        scenario_id=scenario_id, run_name=args.run)
    bot.TIME_LIMIT_S = args.time_limit
    # Make the map name visible to the spawn helper
    os.environ["SCENARIO_MAP"] = args.map
    print(f"[SCENARIO] map={args.map} id={scenario_id}")
    print(f"  us:   {us_comp}")
    print(f"  them: {them_comp}")
    run_game(
        maps.get(args.map),
        [
            Bot(Race.Terran, bot),
            Computer(Race.Terran, Difficulty.VeryEasy),
        ],
        realtime=False,
    )


if __name__ == "__main__":
    main()
