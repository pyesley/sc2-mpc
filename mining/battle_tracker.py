"""Per-battle telemetry tracker.

Observes the existing `EngagementLogger`'s lifecycle (open → active →
close) and emits structured battle_* events into the GameLog so Claude
can analyze engagements from the symbolic log alone.

Three event types (defined in game_log.py):

  battle_start  — once when EngagementLogger transitions to _active
                   not None. Captures pre-engagement evaluator output +
                   starting composition.
  battle_tick   — every ~1.5 game-seconds while _active. HP totals,
                   damage rates (delta from prev tick), positions,
                   spread, micro phase, primitive counts.
  battle_end    — once when EngagementLogger closes. Verdict +
                   calibration error vs predicted win probability.

The tracker also caches per-tick unit positions in `self.snapshots`
so the post-game image renderer can pull positions for snapshot
images (start / mid / end frames per battle).
"""

from __future__ import annotations

import math
import os
import statistics
from collections import Counter
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from . import micro_data as md
from . import micro_eval


TICK_INTERVAL_S = 1.5


@dataclass
class _ActiveBattle:
    battle_id: str
    t_start: float
    last_tick_t: float
    last_us_hp: float
    last_them_hp: float
    cumulative_us_value_lost: float = 0.0
    cumulative_them_value_lost: float = 0.0
    predicted_win_prob: float = 0.5
    predicted_verdict: str = "UNKNOWN"
    snapshots: List[Dict] = field(default_factory=list)


@dataclass
class BattleSnapshot:
    """Per-tick capture for image rendering and per-unit analysis.

    The us tuples carry the richer per-unit state needed for trace
    analysis; them tuples are simpler since we don't command them.

    us tuple = (tag, type, x, y, hp, shield, cooldown, cmd_src)
        cmd_src ∈ {smpc, stutter, retreat, focus, formation,
                    phase_retreat, stim, fallback, none}
    them tuple = (tag, type, x, y, hp, shield)

    Damage events are heuristic: per unit that lost HP in a tick, we
    attribute to the nearest enemy with non-zero DPS vs us. Imperfect
    but lets us reconstruct "who shot whom" timelines.
    """
    t: float
    t_rel: float
    battle_id: str
    us_units: List[Tuple[int, str, float, float, float, float, float, str]]
    them_units: List[Tuple[int, str, float, float, float, float]]
    damage_events: List[Tuple[int, int, float]] = field(default_factory=list)
    # (attacker_tag, target_tag, dmg_estimate)


class BattleTracker:
    """Drop-in companion to EngagementLogger. Step it AFTER
    engagement_logger.step() each on_step()."""

    def __init__(self, game_log, micro_dispatcher,
                  observation_log_factory=None):
        self.game_log = game_log
        self.micro = micro_dispatcher

        # Lifecycle state
        self._active: Optional[_ActiveBattle] = None
        self._n_battles = 0
        # Last-seen unit HP/shield by tag (us + them) — drives the
        # damage-delta calc per tick.
        self._last_hp_by_tag: Dict[int, float] = {}
        # Per-unit cumulative state used for utilization roll-up at
        # battle end. Keyed by tag; values track time-weighted breakdown.
        # {tag: {"alive_s": float, "motion_s": float, "attack_s": float,
        #         "idle_s": float, "n_cmds": int,
        #         "src_counts": Counter, "dmg_dealt": float,
        #         "type": str, "first_t": float}}
        self._unit_track: Dict[int, Dict] = {}

        # All snapshots across all battles, keyed by battle_id. Used
        # by the post-game image renderer + per-unit replays.
        self.snapshots: Dict[str, List[BattleSnapshot]] = {}

    def dump_snapshots(self, path: str) -> None:
        """Write all captured snapshots as JSON. Used by the post-game
        battle_report to render scatter images and the analysis tools
        (narrate_battle, postmortem) for per-unit replay."""
        import json as _json
        os.makedirs(os.path.dirname(os.path.abspath(path)) or ".",
                     exist_ok=True)
        rows = []
        for bid, snaps in self.snapshots.items():
            for s in snaps:
                rows.append({
                    "battle_id": s.battle_id,
                    "t": round(s.t, 1),
                    "t_rel": round(s.t_rel, 1),
                    "us": [[tag, name, round(x, 1), round(y, 1),
                              round(hp, 1), round(sh, 1),
                              round(cd, 1), src]
                            for (tag, name, x, y, hp, sh, cd, src)
                            in s.us_units],
                    "them": [[tag, name, round(x, 1), round(y, 1),
                                round(hp, 1), round(sh, 1)]
                              for (tag, name, x, y, hp, sh) in s.them_units],
                    "dmg": [[a, t, round(d, 1)]
                              for (a, t, d) in s.damage_events],
                })
        try:
            with open(path, "w") as fh:
                _json.dump(rows, fh)
        except Exception as e:
            print(f"[battle_tracker] dump_snapshots failed: {e}")

    def utilization_for_battle(self, battle_id: str) -> Dict[int, Dict]:
        """At battle_end, compute per-unit utilization roll-up over
        the snapshots stored for this battle. Returns
        {tag: {alive_s, motion_pct, attack_pct, idle_pct, n_cmds,
                src_counts, dmg_dealt, type}}.
        Only includes units whose first_t is within this battle's
        timespan (a tag could persist across battles)."""
        out: Dict[int, Dict] = {}
        snaps = self.snapshots.get(battle_id, [])
        if not snaps:
            return out
        battle_t0 = snaps[0].t
        battle_t1 = snaps[-1].t
        for tag, tr in self._unit_track.items():
            if not (battle_t0 - 0.5 <= tr["first_t"] <= battle_t1 + 0.5):
                continue
            alive_s = max(tr["alive_s"], 1e-6)
            out[tag] = {
                "type": tr["type"],
                "alive_s": round(alive_s, 1),
                "motion_pct": round(100 * tr["motion_s"] / alive_s, 0),
                "attack_pct": round(100 * tr["attack_s"] / alive_s, 0),
                "idle_pct": round(100 * tr["idle_s"] / alive_s, 0),
                "n_cmds": int(tr["n_cmds"]),
                "src": dict(tr["src_counts"]),
                "dmg_dealt": round(tr["dmg_dealt"], 0),
            }
        return out

    def reset_unit_track_for_new_battle(self) -> None:
        """Wipe the per-unit roll-up at the start of each new battle so
        stats don't leak across engagements."""
        self._unit_track = {}

    # ── helpers ────────────────────────────────────────────

    @staticmethod
    def _full_hp(u) -> float:
        """HP including shields."""
        try:
            return float(u.health) + float(getattr(u, "shield", 0) or 0)
        except Exception:
            return 0.0

    @staticmethod
    def _comp(units) -> Dict[str, int]:
        c: Counter = Counter()
        for u in units:
            try:
                c[u.type_id.name] += 1
            except AttributeError:
                pass
        return dict(c)

    @staticmethod
    def _centroid(units) -> Optional[Tuple[float, float]]:
        pts = [(u.position.x, u.position.y) for u in units]
        if not pts:
            return None
        cx = sum(p[0] for p in pts) / len(pts)
        cy = sum(p[1] for p in pts) / len(pts)
        return (cx, cy)

    @staticmethod
    def _spread(units) -> float:
        if not units:
            return 0.0
        c = BattleTracker._centroid(units)
        if c is None:
            return 0.0
        cx, cy = c
        ds = [math.hypot(u.position.x - cx, u.position.y - cy) for u in units]
        if len(ds) < 2:
            return 0.0
        return float(statistics.pstdev(ds))

    def _hp_delta_to(self, current_units) -> float:
        """Sum of HP losses in `current_units` (incl. dead) since the
        last tick. Approximates damage TAKEN by these units this tick."""
        loss = 0.0
        seen_tags = set()
        for u in current_units:
            now = self._full_hp(u)
            seen_tags.add(u.tag)
            prev = self._last_hp_by_tag.get(u.tag)
            if prev is not None and now < prev:
                loss += (prev - now)
        # Tags that disappeared (unit died) → assume full prev HP lost.
        # Bound to last-seen prev tags from this side only.
        return loss

    def _refresh_hp_table(self, *units_lists) -> None:
        """Rebuild the HP-by-tag table from the union of the supplied
        Unit lists. Tags missing from the new union are cleared."""
        new_table: Dict[int, float] = {}
        for ul in units_lists:
            for u in ul:
                new_table[u.tag] = self._full_hp(u)
        self._last_hp_by_tag = new_table

    @staticmethod
    def _value(u) -> float:
        """Coarse mineral+vespene value used for value-lost stats.
        Accepts either a live python-sc2 Unit (.health + .shield) or a
        _DeadUnit tuple-likes from snapshot replay (.hp)."""
        # Cheap approximation: HP * 0.6, capped — we only need
        # comparable ratios.
        try:
            hp = getattr(u, "hp", None)
            if hp is None:
                hp = BattleTracker._full_hp(u)
            return min(float(hp), 250) * 0.6
        except Exception:
            return 30.0

    @staticmethod
    def _value_of_dead(prev_units, current_tags) -> float:
        v = 0.0
        for u in prev_units:
            if u.tag not in current_tags:
                v += BattleTracker._value(u)
        return v

    # ── main step ─────────────────────────────────────────

    def step(self, bot, engagement_logger, my_army):
        """Observe the engagement logger and emit battle events."""
        active = engagement_logger._active   # internal but stable
        t = float(bot.time)

        # ENEMIES of interest in this fight: visible enemy combat units.
        from .engagement_logger import _enemy_combat
        enemy = _enemy_combat(bot)

        # Restrict to units inside the engagement (matches logger semantics)
        if active is not None:
            us_in_eng = [u for u in my_army
                          if u.tag in active.start_my_tags]
            them_in_eng = [u for u in enemy
                            if u.tag in active.start_enemy_tags]
        else:
            us_in_eng, them_in_eng = [], []

        # ── Transition: NEW battle just opened ────────
        if self._active is None and active is not None:
            self._n_battles += 1
            battle_id = f"b{self._n_battles:03d}"
            self.reset_unit_track_for_new_battle()
            us_hp = sum(self._full_hp(u) for u in us_in_eng)
            them_hp = sum(self._full_hp(u) for u in them_in_eng)
            # Pre-engagement evaluator output (run fresh — cheap)
            ev = micro_eval.evaluate_units(us_in_eng, them_in_eng)
            self._active = _ActiveBattle(
                battle_id=battle_id,
                t_start=t,
                last_tick_t=t,
                last_us_hp=us_hp,
                last_them_hp=them_hp,
                predicted_win_prob=ev.win_prob,
                predicted_verdict=ev.verdict,
            )
            self.snapshots[battle_id] = []
            cc = active.contact_center
            try:
                if self.game_log is not None:
                    self.game_log.emit_battle_start(
                        t=t, battle_id=battle_id,
                        location=cc, location_anchor=None,
                        us_comp=self._comp(us_in_eng),
                        them_comp=self._comp(them_in_eng),
                        us_total_hp=us_hp, them_total_hp=them_hp,
                        predicted_verdict=ev.verdict,
                        predicted_ratio=ev.ratio,
                        predicted_win_prob=ev.win_prob,
                        predicted_loss_frac=ev.expected_loss_frac,
                        us_dom_armor=ev.us_dom_armor,
                        them_dom_armor=ev.them_dom_armor,
                    )
            except Exception as e:
                print(f"[battle_tracker] battle_start emit failed: {e}")
            self._record_snapshot(t, us_in_eng, them_in_eng)
            self._refresh_hp_table(us_in_eng, them_in_eng)

        # ── ACTIVE battle: maybe emit a tick ───────────
        elif self._active is not None and active is not None:
            ab = self._active
            if t - ab.last_tick_t >= TICK_INTERVAL_S:
                us_hp = sum(self._full_hp(u) for u in us_in_eng)
                them_hp = sum(self._full_hp(u) for u in them_in_eng)
                # Damage dealt this tick = HP delta on each side.
                # Damage TO us = decrease in us_hp + value of dead us
                # Damage TO them = decrease in them_hp + value of dead them
                dmg_to_us = max(0.0, ab.last_us_hp - us_hp)
                dmg_to_them = max(0.0, ab.last_them_hp - them_hp)
                # Update cumulative value-lost trackers
                ab.cumulative_us_value_lost += sum(
                    self._value(u) for u in self._dead_since(
                        ab.battle_id, side="us", current=us_in_eng))
                ab.cumulative_them_value_lost += sum(
                    self._value(u) for u in self._dead_since(
                        ab.battle_id, side="them", current=them_in_eng))
                phase = self.micro.last_phase() if self.micro else "?"
                counts = self.micro.last_counts() if self.micro else None
                try:
                    if self.game_log is not None:
                        self.game_log.emit_battle_tick(
                            t=t, battle_id=ab.battle_id,
                            t_rel=t - ab.t_start,
                            us_alive=self._comp(us_in_eng),
                            them_alive=self._comp(them_in_eng),
                            us_hp=us_hp, them_hp=them_hp,
                            dmg_to_them=dmg_to_them,
                            dmg_to_us=dmg_to_us,
                            us_centroid=self._centroid(us_in_eng),
                            them_centroid=self._centroid(them_in_eng),
                            us_spread=self._spread(us_in_eng),
                            them_spread=self._spread(them_in_eng),
                            micro_phase=phase,
                            primitive_counts=counts,
                            extra=self._terrain_extra(
                                bot, us_in_eng, enemy, dmg_to_us),
                        )
                except Exception as e:
                    print(f"[battle_tracker] tick emit failed: {e}")
                self._record_snapshot(t, us_in_eng, them_in_eng)
                ab.last_tick_t = t
                ab.last_us_hp = us_hp
                ab.last_them_hp = them_hp
                self._refresh_hp_table(us_in_eng, them_in_eng)

        # ── Transition: battle just CLOSED ─────────────
        elif self._active is not None and active is None:
            ab = self._active
            # Engagement logger closed → pull the most recent record to
            # compute final composition and verdict.
            rec = (engagement_logger.records[-1]
                    if engagement_logger.records else None)
            us_killed = self._killed_comp(rec, side="us") if rec else {}
            them_killed = self._killed_comp(rec, side="them") if rec else {}
            verdict = self._verdict(rec) if rec else "UNKNOWN"
            us_value_lost = ab.cumulative_us_value_lost
            them_value_lost = ab.cumulative_them_value_lost
            actual_p = 1.0 if verdict in ("WIN", "PYRRHIC_WIN") else 0.0
            calib_err = ab.predicted_win_prob - actual_p
            unit_stats = self.utilization_for_battle(ab.battle_id)
            try:
                if self.game_log is not None:
                    self.game_log.emit_battle_end(
                        t=t, battle_id=ab.battle_id,
                        duration_s=t - ab.t_start,
                        us_killed=us_killed,
                        them_killed=them_killed,
                        us_value_lost=us_value_lost,
                        them_value_lost=them_value_lost,
                        verdict=verdict,
                        predicted_win_prob=ab.predicted_win_prob,
                        calibration_error=calib_err,
                        unit_stats=unit_stats,
                    )
            except Exception as e:
                print(f"[battle_tracker] battle_end emit failed: {e}")
            # Final snapshot (positions at close)
            self._record_snapshot(t, us_in_eng, them_in_eng)
            self._active = None
            self._last_hp_by_tag.clear()

    def _terrain_extra(self, bot, us, enemy, dmg_to_us) -> Dict:
        """Cliff / fog diagnostics for a battle tick. The roster-based
        fields above only follow the enemies seen when the battle opened,
        so they cannot tell 'we lost a fair fight' from 'we were shot
        from high ground we could not see'. These fields can:
          us_h      terrain height under our centroid
          firing    how many of our units have a weapon on cooldown
          vis       ALL visible enemy combat units within 14 of us
          vis_high  of those, how many stand on higher ground
          vis_comp  their composition
          unseen    we took damage while nobody on our side was firing
        """
        try:
            c = self._centroid(us)
            if c is None:
                return {}
            from sc2.position import Point2
            cp = Point2(c)
            us_h = float(bot.get_terrain_z_height(cp))
            near = [e for e in enemy if e.distance_to(cp) < 14.0]
            high = 0
            for e in near:
                if float(bot.get_terrain_z_height(e.position)) > us_h + 1.0:
                    high += 1
            firing = sum(1 for u in us if u.weapon_cooldown > 0)
            return {
                "us_h": round(us_h, 1),
                "firing": firing,
                "vis": len(near),
                "vis_high": high,
                "vis_comp": self._comp(near),
                "unseen": bool(dmg_to_us > 0 and firing == 0),
            }
        except Exception:
            return {}

    # ── snapshot helpers ──────────────────────────────────

    def _record_snapshot(self, t: float, us_units, them_units) -> None:
        if self._active is None:
            return
        ab = self._active
        # Per-unit command source: read from the dispatcher (only valid
        # this step). Tags absent → fallback (caller's attack-move loop).
        src_map = {}
        try:
            if self.micro is not None:
                src_map = self.micro.last_acted_by_unit() or {}
        except Exception:
            pass

        # Capture richer per-unit us tuples
        us_tuples = []
        for u in us_units:
            try:
                hp = float(u.health)
                sh = float(getattr(u, "shield", 0) or 0)
                cd = float(getattr(u, "weapon_cooldown", 0) or 0)
                src = src_map.get(u.tag, "fallback")
                us_tuples.append((
                    u.tag, u.type_id.name,
                    float(u.position.x), float(u.position.y),
                    hp, sh, cd, src,
                ))
            except Exception:
                continue
        them_tuples = []
        for u in them_units:
            try:
                them_tuples.append((
                    u.tag, u.type_id.name,
                    float(u.position.x), float(u.position.y),
                    float(u.health),
                    float(getattr(u, "shield", 0) or 0),
                ))
            except Exception:
                continue

        # Compute damage events from HP delta vs prior snapshot in this
        # battle. Both sides — attribute to nearest in-range enemy with
        # non-zero DPS vs the target's armor class.
        # IMPORTANT: snapshot must be a copy of the live list, otherwise
        # appending below would alias prev_snaps and prev_snaps[-1]
        # would be the just-appended snap (dt always ≈ 0).
        prev_snaps = list(self.snapshots.get(ab.battle_id, []))
        damage_events: List[Tuple[int, int, float]] = []
        if prev_snaps:
            prev = prev_snaps[-1]
            damage_events = self._infer_damage_events(prev, us_tuples,
                                                      them_tuples)

        snap = BattleSnapshot(
            t=t, t_rel=t - ab.t_start, battle_id=ab.battle_id,
            us_units=us_tuples, them_units=them_tuples,
            damage_events=damage_events,
        )
        self.snapshots.setdefault(ab.battle_id, []).append(snap)

        # Update per-unit utilization tracking
        self._update_unit_track(prev_snaps, snap, t)

        # Emit per-unit state event into the JSONL stream
        try:
            if self.game_log is not None:
                self._emit_unit_state(t, ab, us_tuples, them_tuples)
                for ev in damage_events:
                    self._emit_damage_event(t, ab.battle_id, ev)
        except Exception as e:
            print(f"[battle_tracker] unit_state emit failed: {e}")

    @staticmethod
    def _infer_damage_events(prev: BattleSnapshot,
                              us_tuples, them_tuples) -> List[Tuple[int, int, float]]:
        """Attribute HP losses to nearest valid attacker. Heuristic:
        for each unit that lost HP between prev and now, search the
        opposing side for the closest unit with effective_dps > 0
        against this target's armor class within (range + 1.5)."""
        from . import micro_data as md
        events: List[Tuple[int, int, float]] = []
        # Build lookup of prev HP+pos by tag, separately for us and them.
        prev_us = {tup[0]: tup for tup in prev.us_units}
        prev_them = {tup[0]: tup for tup in prev.them_units}

        cur_us = {t[0]: t for t in us_tuples}
        cur_them = {t[0]: t for t in them_tuples}

        # Damage TO us → attribute to a them-side attacker
        for tag, cur in cur_us.items():
            prev_t = prev_us.get(tag)
            if prev_t is None:
                continue
            cur_hp = cur[4] + cur[5]   # health + shield
            prev_hp = prev_t[4] + prev_t[5]
            dmg = prev_hp - cur_hp
            if dmg <= 1.0:
                continue
            target_armor = md.armor_class_of(cur[1])
            best_attacker = None
            best_d = float("inf")
            for atk_tag, atk in cur_them.items():
                # range-of-attacker + 1.5 buffer
                r = md.range_of(atk[1]) + 1.5
                d = ((atk[2] - cur[2]) ** 2 + (atk[3] - cur[3]) ** 2) ** 0.5
                if d > r:
                    continue
                table = md.DPS.get(md._norm(atk[1]), {})
                if table.get(target_armor, table.get("default", 0)) <= 0:
                    continue
                if d < best_d:
                    best_d = d
                    best_attacker = atk_tag
            if best_attacker is not None:
                events.append((best_attacker, tag, float(dmg)))

        # Damage TO them → attribute to an us-side attacker
        for tag, cur in cur_them.items():
            prev_t = prev_them.get(tag)
            if prev_t is None:
                continue
            cur_hp = cur[4] + cur[5]
            prev_hp = prev_t[4] + prev_t[5]
            dmg = prev_hp - cur_hp
            if dmg <= 1.0:
                continue
            target_armor = md.armor_class_of(cur[1])
            best_attacker = None
            best_d = float("inf")
            for atk_tag, atk in cur_us.items():
                r = md.range_of(atk[1]) + 1.5
                d = ((atk[2] - cur[2]) ** 2 + (atk[3] - cur[3]) ** 2) ** 0.5
                if d > r:
                    continue
                table = md.DPS.get(md._norm(atk[1]), {})
                if table.get(target_armor, table.get("default", 0)) <= 0:
                    continue
                if d < best_d:
                    best_d = d
                    best_attacker = atk_tag
            if best_attacker is not None:
                events.append((best_attacker, tag, float(dmg)))

        return events

    def _update_unit_track(self, prev_snaps: List[BattleSnapshot],
                            cur_snap: BattleSnapshot, t: float) -> None:
        """Maintain cumulative per-unit time-weighted breakdown for
        utilization roll-up at battle end. Each unit gets:
            alive_s, motion_s, attack_s, idle_s,
            n_cmds, src_counts, dmg_dealt, type, first_t
        """
        from collections import Counter
        if not prev_snaps:
            # First tick — initialize tracks for visible us-units
            for tup in cur_snap.us_units:
                tag, name, x, y, hp, sh, cd, src = tup
                self._unit_track[tag] = {
                    "alive_s": 0.0, "motion_s": 0.0,
                    "attack_s": 0.0, "idle_s": 0.0,
                    "n_cmds": 0, "src_counts": Counter(),
                    "dmg_dealt": 0.0, "type": name,
                    "first_t": t, "_prev_pos": (x, y),
                }
            return
        prev = prev_snaps[-1]
        dt = max(t - prev.t, 1e-6)
        prev_us = {tup[0]: tup for tup in prev.us_units}
        for tup in cur_snap.us_units:
            tag, name, x, y, hp, sh, cd, src = tup
            tr = self._unit_track.setdefault(tag, {
                "alive_s": 0.0, "motion_s": 0.0,
                "attack_s": 0.0, "idle_s": 0.0,
                "n_cmds": 0, "src_counts": Counter(),
                "dmg_dealt": 0.0, "type": name,
                "first_t": t, "_prev_pos": (x, y),
            })
            tr["alive_s"] += dt
            # Motion classification: did we move > 0.5u this tick?
            px, py = tr["_prev_pos"]
            moved = ((x - px) ** 2 + (y - py) ** 2) ** 0.5
            if moved > 0.5:
                tr["motion_s"] += dt
            elif cd > 0:
                tr["attack_s"] += dt    # firing (or just fired)
            else:
                tr["idle_s"] += dt
            if src and src != "fallback":
                tr["n_cmds"] += 1
                tr["src_counts"][src] += 1
            tr["_prev_pos"] = (x, y)

        # Damage dealt: from this snap's damage_events, sum by attacker.
        for atk_tag, _, dmg in cur_snap.damage_events:
            if atk_tag in self._unit_track:
                self._unit_track[atk_tag]["dmg_dealt"] += dmg

    def _emit_unit_state(self, t: float, ab: _ActiveBattle,
                          us_tuples, them_tuples) -> None:
        """Emit a compact per-unit state event into the JSONL."""
        # us tuple → [tag, type, x, y, hp, sh, cd, src]
        # them tuple → [tag, type, x, y, hp, sh]
        if not hasattr(self.game_log, "emit_unit_state"):
            return
        try:
            self.game_log.emit_unit_state(
                t=t, battle_id=ab.battle_id, t_rel=t - ab.t_start,
                us=[[tag, name, round(x, 1), round(y, 1),
                      round(hp, 0), round(sh, 0), round(cd, 1), src]
                     for (tag, name, x, y, hp, sh, cd, src) in us_tuples],
                them=[[tag, name, round(x, 1), round(y, 1),
                        round(hp, 0), round(sh, 0)]
                       for (tag, name, x, y, hp, sh) in them_tuples],
            )
        except Exception:
            pass

    def _emit_damage_event(self, t: float, battle_id: str,
                            ev: Tuple[int, int, float]) -> None:
        if not hasattr(self.game_log, "emit_damage_event"):
            return
        try:
            attacker, target, dmg = ev
            self.game_log.emit_damage_event(
                t=t, battle_id=battle_id,
                attacker_tag=attacker, target_tag=target, dmg=dmg)
        except Exception:
            pass

    def _dead_since(self, battle_id: str, side: str, current):
        """Yield _DeadUnit for units that were in the prior snapshot
        for this battle but not in `current`. Handles both us tuples
        (8-tuple with cd/src) and them tuples (6-tuple)."""
        snaps = self.snapshots.get(battle_id, [])
        if not snaps:
            return
        prev = snaps[-1]
        prev_units = prev.us_units if side == "us" else prev.them_units
        cur_tags = {u.tag for u in current}
        for tup in prev_units:
            tag = tup[0]
            name = tup[1]
            x = tup[2]
            y = tup[3]
            hp = tup[4] + (tup[5] if len(tup) > 5 else 0)
            if tag not in cur_tags:
                yield _DeadUnit(tag=tag, name=name, x=x, y=y, hp=hp)

    @staticmethod
    def _killed_comp(rec, side: str) -> Dict[str, int]:
        """{type_name: count} for units killed during the engagement.
        We use start_units - end_units on the named side."""
        if rec is None:
            return {}
        if side == "us":
            start = rec.start.my_units
            end = rec.end.my_units
        else:
            start = rec.start.enemy_units
            end = rec.end.enemy_units
        sc = Counter(u.type_name for u in start)
        ec = Counter(u.type_name for u in end)
        diff = sc - ec
        return dict(diff)

    @staticmethod
    def _verdict(rec) -> str:
        """Coarse {WIN, LOSS, PYRRHIC_WIN, PYRRHIC_LOSS, TRADE,
        DISENGAGE} from the EngagementRecord."""
        if rec is None:
            return "UNKNOWN"
        my_start = sum(1 for _ in rec.start.my_units)
        my_end = sum(1 for _ in rec.end.my_units)
        en_start = sum(1 for _ in rec.start.enemy_units)
        en_end = sum(1 for _ in rec.end.enemy_units)
        my_loss_frac = (my_start - my_end) / max(my_start, 1)
        en_loss_frac = (en_start - en_end) / max(en_start, 1)
        if en_end == 0 and my_end == 0:
            return "TRADE"
        if en_end == 0:
            return "WIN" if my_loss_frac < 0.5 else "PYRRHIC_WIN"
        if my_end == 0:
            return "LOSS"
        if my_loss_frac < 0.2 and en_loss_frac < 0.2:
            return "DISENGAGE"
        if my_loss_frac > en_loss_frac + 0.2:
            return "PYRRHIC_LOSS"
        if en_loss_frac > my_loss_frac + 0.2:
            return "PYRRHIC_WIN"
        return "TRADE"


@dataclass
class _DeadUnit:
    tag: int
    name: str
    x: float
    y: float
    hp: float

    def __iter__(self):
        return iter((self.tag, self.name, self.x, self.y, self.hp))
