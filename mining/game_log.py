"""Symbolic per-game event log for Claude analysis.

Writes one JSONL file per game to mining/event_logs/<game_id>.jsonl,
capturing the causal chain of decisions + state transitions:
    meta, snapshot, lp_solve, l3_classify, scout_dispatch, scout_outcome,
    engagement_start, engagement_end, build, outcome.

Sister artifact to the .SC2Replay file. The replay is for human eyes
(the visible game); the JSONL is for Claude (the symbolic timeline).

Volume target: ~50-150 events per game, ~10KB per file. 60 games fits
comfortably in a Claude context window with room for analysis text.

Decision-event-driven, NOT per-tick — we only log when the bot makes
a choice, the classifier flips, an engagement starts/ends, a build is
issued, or a periodic snapshot fires.
"""

from __future__ import annotations

import json
import math
import os
import time
from typing import Any, Dict, Iterable, List, Optional, Tuple


# Default symbol-vocabulary keys (mirrors mining/scout_actions/symbols.py).
# We use these to label positions symbolically rather than as raw (x,y),
# so Claude reads "near home_natural" not "(52.3, 19.1)".
SYM_HOME_MAIN = "home_main"
SYM_HOME_NATURAL = "home_natural"
SYM_ENEMY_MAIN = "enemy_main"
SYM_ENEMY_NATURAL = "enemy_natural"
SYM_PATH_MIDPOINT = "path_midpoint"


class GameLog:
    """Per-game JSONL emitter. One file per game.

    Lifecycle: ctor → emit_meta() once → many emit_*() during play →
    emit_outcome() once at end → close().

    All emit_* methods are no-ops if write fails (e.g., disk full); the
    bot continues regardless. Logging must never crash a game.
    """

    def __init__(self, game_id: str, out_dir: str = "mining/event_logs"):
        self.game_id = game_id
        self.path = os.path.abspath(os.path.join(out_dir, f"{game_id}.jsonl"))
        os.makedirs(out_dir, exist_ok=True)
        self._fh = None
        self._opened = False
        self._snap_t_last = -1e9
        self._snap_period = 10.0   # seconds between snapshots
        self._engagement_seen_n = 0   # used to detect new records
        self._scout_completed_seen: set = set()
        self._buildings_seen_done: set = set()

    # ── Open / close ────────────────────────────────────────

    def _open(self):
        if self._opened:
            return
        try:
            self._fh = open(self.path, "w", buffering=1)   # line-buffered
            self._opened = True
        except Exception as e:
            print(f"[GameLog] failed to open {self.path}: {e}")
            self._fh = None

    def close(self):
        if self._fh is not None:
            try:
                self._fh.close()
            except Exception:
                pass
        self._fh = None
        self._opened = False

    # ── Low-level write ────────────────────────────────────

    def _write(self, row: Dict[str, Any]):
        self._open()
        if self._fh is None:
            return
        try:
            self._fh.write(json.dumps(row, separators=(",", ":")) + "\n")
        except Exception as e:
            print(f"[GameLog] write failed: {e}")

    # ── Event emitters ─────────────────────────────────────

    def emit_meta(self, *, my_race: str, opp_race: str, opp_diff: str,
                   map_name: str, env_overrides: Optional[Dict] = None) -> None:
        """First event in the file. Call once at game start."""
        self._write({
            "kind": "meta",
            "game_id": self.game_id,
            "ts_utc": int(time.time()),
            "my_race": my_race,
            "opp_race": opp_race,
            "opp_diff": opp_diff,
            "map": map_name,
            "env_overrides": env_overrides or {},
        })

    def emit_snapshot(self, *, t: float, supply_used: int, supply_cap: int,
                       n_workers: int, n_army: int, minerals: float,
                       gas: float, structures_summary: Dict[str, int],
                       phase_name: str, scout_summary: str = "",
                       my_army_loc: Optional[str] = None,
                       per_cc: Optional[List[Dict[str, Any]]] = None,
                       enemy_obs: Optional[Dict[str, Any]] = None,
                       rush_signals: Optional[Dict[str, Any]] = None,
                       apm: Optional[float] = None) -> None:
        """Periodic state pulse. Throttled to self._snap_period.

        per_cc is an optional list of {pos, a, i} dicts — one per
        townhall — recording assigned vs ideal harvester counts. Lets
        Claude detect over-saturated home base / under-saturated
        natural / etc.
        """
        if t - self._snap_t_last < self._snap_period:
            return
        self._snap_t_last = t
        row: Dict[str, Any] = {
            "kind": "snapshot",
            "t": round(t, 1),
            "supply": [supply_used, supply_cap],
            "workers": int(n_workers),
            "army": int(n_army),
            "min": int(minerals),
            "gas": int(gas),
            "structs": structures_summary,
            "phase": phase_name,
            "scout": scout_summary,
        }
        if my_army_loc:
            row["army_loc"] = my_army_loc
        if per_cc is not None:
            row["per_cc"] = per_cc
        if enemy_obs is not None:
            row["enemy"] = enemy_obs
        if rush_signals is not None:
            row["rush"] = rush_signals
        if apm is not None:
            row["apm"] = round(float(apm), 1)
        self._write(row)

    def emit_lp_solve(self, *, t: float, phase_name: str,
                       target_comp: Dict[str, int],
                       build_structs: Iterable[str],
                       build_addons: Iterable[str]) -> None:
        """Each economy LP resolve. Captures what the LP wants and why."""
        self._write({
            "kind": "lp_solve",
            "t": round(t, 1),
            "phase": phase_name,
            "target": target_comp,
            "build_structs": list(build_structs),
            "build_addons": list(build_addons),
        })

    def emit_l3(self, *, t: float, top_class: str, conf: float,
                 belief: Dict[str, float]) -> None:
        """Opponent classifier milestone snapshot. One per crossing of
        each milestone time (60s, 120s, 180s, ...)."""
        self._write({
            "kind": "l3",
            "t": round(t, 1),
            "top": top_class,
            "conf": round(conf, 3),
            "belief": {k: round(v, 3) for k, v in belief.items()
                        if v >= 0.05},  # drop near-zero classes for compactness
        })

    def emit_scout_dispatch(self, *, t: float, spec_name: str,
                             unit_type: str, dest_symbol: str) -> None:
        self._write({
            "kind": "scout_dispatch",
            "t": round(t, 1),
            "spec": spec_name,
            "unit": unit_type,
            "dest": dest_symbol,
        })

    def emit_scout_outcome(self, *, t: float, mission_name: str,
                            outcome: str, saw: Iterable[str] = ()) -> None:
        """Outcome ∈ {scouted, killed, timeout, no_scout}. saw = list of
        observed structure/unit type names (when scouted)."""
        self._write({
            "kind": "scout_outcome",
            "t": round(t, 1),
            "mission": mission_name,
            "outcome": outcome,
            **({"saw": list(saw)} if saw else {}),
        })

    def emit_engagement_start(self, *, t: float, where: str,
                               us: str, them: str) -> None:
        self._write({
            "kind": "engagement_start",
            "t": round(t, 1),
            "where": where,
            "us": us,
            "them": them,
        })

    def emit_engagement_end(self, *, t: float, where: str,
                             us_lost: str, them_lost: str,
                             verdict: str) -> None:
        """verdict ∈ {win, loss, pyrrhic_win, pyrrhic_loss, trade,
        disengage, cleanup}."""
        self._write({
            "kind": "engagement_end",
            "t": round(t, 1),
            "where": where,
            "us_lost": us_lost,
            "them_lost": them_lost,
            "verdict": verdict,
        })

    def emit_build(self, *, t: float, kind_built: str, what: str,
                    where_symbol: Optional[str] = None,
                    where_xy: Optional[Tuple[float, float]] = None) -> None:
        """A structure or unit completed. kind_built ∈ {structure, unit}.

        where_symbol: a symbolic anchor like 'home_main' / 'natural' / 'expansion'.
        where_xy: literal map coordinates (rounded to 1 decimal).
        """
        row: Dict[str, Any] = {
            "kind": "build",
            "t": round(t, 1),
            "kind_built": kind_built,
            "what": what,
        }
        if where_symbol:
            row["where"] = where_symbol
        if where_xy is not None:
            row["xy"] = [round(where_xy[0], 1), round(where_xy[1], 1)]
        self._write(row)

    def emit_expand(self, *, t: float, n_cc: int,
                     where_xy: Optional[Tuple[float, float]] = None) -> None:
        """Our nth townhall completed. Tracks when we expand."""
        row: Dict[str, Any] = {
            "kind": "expand",
            "t": round(t, 1),
            "n_cc": int(n_cc),
        }
        if where_xy is not None:
            row["xy"] = [round(where_xy[0], 1), round(where_xy[1], 1)]
        self._write(row)

    def emit_enemy_expand(self, *, t: float, kind: str,
                           where_xy: Optional[Tuple[float, float]] = None) -> None:
        """Enemy expansion observed. kind ∈ {natural, third}."""
        row: Dict[str, Any] = {
            "kind": "enemy_expand",
            "t": round(t, 1),
            "what": kind,
        }
        if where_xy is not None:
            row["xy"] = [round(where_xy[0], 1), round(where_xy[1], 1)]
        self._write(row)

    def emit_battle_start(self, *, t: float, battle_id: str,
                            location: Optional[Tuple[float, float]] = None,
                            location_anchor: Optional[str] = None,
                            us_comp: Dict[str, int],
                            them_comp: Dict[str, int],
                            us_total_hp: float,
                            them_total_hp: float,
                            predicted_verdict: str,
                            predicted_ratio: float,
                            predicted_win_prob: float,
                            predicted_loss_frac: float,
                            us_dom_armor: str,
                            them_dom_armor: str) -> None:
        """First event in a battle. Pre-engagement evaluator output +
        starting compositions. Sets up the calibration record that
        battle_end will close."""
        row: Dict[str, Any] = {
            "kind": "battle_start",
            "t": round(t, 1),
            "battle_id": battle_id,
            "us": us_comp,
            "them": them_comp,
            "us_hp": int(us_total_hp),
            "them_hp": int(them_total_hp),
            "pred_verdict": predicted_verdict,
            "pred_ratio": round(predicted_ratio, 2),
            "pred_win_p": round(predicted_win_prob, 2),
            "pred_loss_frac": round(predicted_loss_frac, 2),
            "us_armor": us_dom_armor,
            "them_armor": them_dom_armor,
        }
        if location is not None:
            row["xy"] = [round(location[0], 1), round(location[1], 1)]
        if location_anchor is not None:
            row["where"] = location_anchor
        self._write(row)

    def emit_battle_tick(self, *, t: float, battle_id: str,
                           t_rel: float,
                           us_alive: Dict[str, int],
                           them_alive: Dict[str, int],
                           us_hp: float, them_hp: float,
                           dmg_to_them: float, dmg_to_us: float,
                           us_centroid: Optional[Tuple[float, float]],
                           them_centroid: Optional[Tuple[float, float]],
                           us_spread: float, them_spread: float,
                           micro_phase: str,
                           primitive_counts: Optional[Dict[str, int]] = None,
                           extra: Optional[Dict[str, Any]] = None) -> None:
        """Periodic snapshot during a battle. Captures HP totals,
        damage flow, positions, and which primitives fired."""
        row: Dict[str, Any] = {
            "kind": "battle_tick",
            "t": round(t, 1),
            "battle_id": battle_id,
            "t_rel": round(t_rel, 1),
            "us_alive": us_alive,
            "them_alive": them_alive,
            "us_hp": int(us_hp),
            "them_hp": int(them_hp),
            "dmg_to_them": int(dmg_to_them),
            "dmg_to_us": int(dmg_to_us),
            "us_spread": round(us_spread, 1),
            "them_spread": round(them_spread, 1),
            "phase": micro_phase,
        }
        if us_centroid is not None:
            row["us_xy"] = [round(us_centroid[0], 1), round(us_centroid[1], 1)]
        if them_centroid is not None:
            row["them_xy"] = [round(them_centroid[0], 1), round(them_centroid[1], 1)]
        if extra:
            row.update(extra)
        if primitive_counts is not None:
            row["prim"] = {k: int(v) for k, v in primitive_counts.items()
                            if v > 0}
        self._write(row)

    def emit_battle_end(self, *, t: float, battle_id: str,
                          duration_s: float,
                          us_killed: Dict[str, int],
                          them_killed: Dict[str, int],
                          us_value_lost: float, them_value_lost: float,
                          verdict: str,
                          predicted_win_prob: float,
                          calibration_error: float,
                          unit_stats: Optional[Dict[int, Dict[str, Any]]] = None) -> None:
        """End of a battle. Records actual outcome + calibration error
        (predicted_win_prob - actual_win_indicator). Drives Eureka over
        the evaluator thresholds.

        unit_stats (optional): per-unit utilization roll-up keyed by
        unit_tag. Each value is a dict with keys: type, alive_s,
        motion_pct, attack_pct, idle_pct, n_cmds, src (counts), dmg_dealt.
        """
        row: Dict[str, Any] = {
            "kind": "battle_end",
            "t": round(t, 1),
            "battle_id": battle_id,
            "dur": round(duration_s, 1),
            "us_killed": us_killed,
            "them_killed": them_killed,
            "us_lost": int(us_value_lost),
            "them_lost": int(them_value_lost),
            "verdict": verdict,
            "pred_win_p": round(predicted_win_prob, 2),
            "calib_err": round(calibration_error, 2),
        }
        if unit_stats:
            # JSON keys must be strings; tags are ints.
            row["units"] = {str(k): v for k, v in unit_stats.items()}
        self._write(row)

    def emit_unit_state(self, *, t: float, battle_id: str, t_rel: float,
                          us: List, them: List) -> None:
        """Per-unit state during a battle. Called by BattleTracker.
        us  = [[tag, type, x, y, hp, sh, cd, src], ...]
        them = [[tag, type, x, y, hp, sh], ...]"""
        self._write({
            "kind": "unit_state",
            "t": round(t, 1),
            "battle_id": battle_id,
            "t_rel": round(t_rel, 1),
            "us": us,
            "them": them,
        })

    def emit_damage_event(self, *, t: float, battle_id: str,
                            attacker_tag: int, target_tag: int,
                            dmg: float) -> None:
        """Heuristic per-shot damage attribution event."""
        self._write({
            "kind": "damage_event",
            "t": round(t, 1),
            "battle_id": battle_id,
            "atk": int(attacker_tag),
            "tgt": int(target_tag),
            "dmg": round(float(dmg), 1),
        })

    def emit_outcome(self, *, t: float, outcome: str,
                      n_engagements: int, phase_history: List[str],
                      end_reason: Optional[str] = None,
                      end_detail: Optional[Dict[str, Any]] = None) -> None:
        """Last event in the file. outcome ∈ {WIN, LOSS, TIE}.
        end_reason: victory | defeat | tie | resign | game_limit |
        wall_limit (the last three are the bot leaving, scored LOSS)."""
        row: Dict[str, Any] = {
            "kind": "outcome",
            "t": round(t, 1),
            "outcome": outcome,
            "n_engagements": int(n_engagements),
            "phase_history": list(phase_history),
        }
        if end_reason:
            row["end_reason"] = end_reason
        if end_detail:
            row["end_detail"] = end_detail
        self._write(row)


# ── Helpers ────────────────────────────────────────────

def summarize_units_by_type(units) -> str:
    """Compact composition summary like '4M+1MM+2T'."""
    from collections import Counter
    abbrev = {
        "Marine": "M", "Marauder": "MM", "Medivac": "MV",
        "Reaper": "R", "Hellion": "H", "SiegeTank": "T",
        "VikingFighter": "Vk", "VikingAssault": "Vk",
        "Banshee": "B", "Liberator": "L", "WidowMine": "WM",
        "Zergling": "ZL", "Roach": "Z", "Hydralisk": "Hy",
        "Mutalisk": "Mu", "Baneling": "Bn", "Queen": "Q",
        "Zealot": "Z", "Stalker": "S", "Adept": "A",
        "Sentry": "Se", "Immortal": "I", "Colossus": "Co",
        "DarkTemplar": "DT", "HighTemplar": "HT", "VoidRay": "VR",
        "Phoenix": "Ph", "Tempest": "Te", "Carrier": "Ca",
        "Probe": "P", "Drone": "D", "SCV": "SCV",
    }
    cnt = Counter()
    for u in units:
        try:
            name = u.name
        except AttributeError:
            try:
                name = u.type_id.name
            except AttributeError:
                continue
        cnt[abbrev.get(name, name[:3])] += 1
    if not cnt:
        return "0"
    parts = [f"{n}{abbrev_name}" for abbrev_name, n in
             sorted(cnt.items(), key=lambda kv: -kv[1])]
    return "+".join(parts)


def label_position(xy: Tuple[float, float], anchors: Dict[str, Tuple[float, float]],
                    threshold: float = 12.0) -> str:
    """Map (x,y) → nearest symbolic anchor name, or 'midfield' if too far
    from any."""
    if xy is None:
        return "unknown"
    best = None
    best_d = float("inf")
    for name, axy in anchors.items():
        if axy is None:
            continue
        d = math.hypot(xy[0] - axy[0], xy[1] - axy[1])
        if d < best_d:
            best_d = d
            best = name
    if best is not None and best_d < threshold:
        return f"near {best}"
    return "midfield"


def structures_summary(bot) -> Dict[str, int]:
    """Compact dict of {struct_type_name: count} for our base. Skips
    in-progress structures (only ready ones for stability)."""
    from collections import Counter
    cnt: Counter = Counter()
    try:
        for s in bot.structures.ready:
            try:
                cnt[s.type_id.name] += 1
            except AttributeError:
                continue
    except Exception:
        pass
    return dict(cnt)
