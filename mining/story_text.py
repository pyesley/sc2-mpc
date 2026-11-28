"""story_text — the words of the game story.

Turns log rows and replay facts into plain sentences: the decision
timeline, what each strategy / phase / plan means, the reading of each
fight, why the game was won or lost, and what the bot should change.
Every sentence is assembled from numbers of this one game; a detector
that does not find its evidence says nothing.
"""

from __future__ import annotations

import glob
import json
import os
from collections import Counter
from typing import Dict, List, Optional, Tuple

from . import story_data as sd
from .story_data import mmss, pretty, comp_text, dist, canon

# ── what the bot's vocabulary means ───────────────────────────────────

STRATEGY_ABOUT = {
    "macro_pressure": "Default. Expand on a schedule, build the matchup "
                      "plan's army, attack when the army is big enough and "
                      "about 2x the enemy army it knows of, walk round the "
                      "cliffs to the enemy ramp.",
    "fast_expand": "Second base at 1:40, otherwise like macro_pressure.",
    "worker_raid": "Like macro_pressure, but in the enemy base go for the "
                   "workers first.",
    "contain": "Wait below the enemy ramp, kill what comes down; climb "
               "only at 3:1 or 150 supply.",
    "hold_the_line": "Defensive. Army waits at the top of our own ramp; no "
                     "attack unless 3x stronger. Left again once no enemy "
                     "has been near for 60 s and we are 2x stronger.",
    "all_out": "Near the supply cap: attack whatever the odds, never call "
               "the attack off, cliff guard switched off. Never left again.",
    "proxy_rax": "Experimental: Barracks below the enemy ramp.",
}
COND_TEXT = {
    "all_out": "supply is 170 or more",
    "hold_the_line": "3+ enemy combat units within 24 tiles of one of our "
                     "bases AND army ratio below 1.0 AND no attack under way",
    "contain": "two attacks have been called off AND no attack under way",
    "macro_pressure": "no enemy near our bases for 60 s AND army ratio 2.0 "
                      "or more",
}
PHASE_ATTACK = {"start": 999, "bio_open": 14, "marauder_focus": 18,
                "anti_air": 22, "expand_safely": 22, "late_bio": 30}
PHASE_WHY = {
    ("start", "bio_open"): "the first Barracks finished",
    ("bio_open", "expand_safely"): "game time reached 5:00",
    ("bio_open", "marauder_focus"): "a scouting score (zergling rush, roach "
                                    "push or stalkers) passed its threshold",
    ("bio_open", "anti_air"): "scouting scores for enemy air passed 2.5",
    ("marauder_focus", "late_bio"): "game time reached 6:00",
    ("marauder_focus", "anti_air"): "scouting scores for enemy air passed 2.5",
    ("expand_safely", "late_bio"): "supply reached 50 (or 7:00 passed)",
    ("expand_safely", "anti_air"): "scouting scores for enemy air passed 2.5",
    ("late_bio", "anti_air"): "scouting scores for enemy air passed 2.5 "
                              "(Starports / air units seen)",
}
PLAN_TRIGGER = {
    "TvT_anti_mech": "a Factory Tech Lab, Siege Tank, Cyclone or Thor was "
                     "seen",
    "TvP_anti_robo": "Robotics tech, an Immortal or a Colossus was seen",
    "TvP_anti_skytoss": "a Stargate or Protoss air unit was seen",
    "TvZ_anti_muta": "a Spire or a Mutalisk was seen",
    "TvZ_anti_lurker": "a Lurker Den or a Lurker was seen",
}
PLAN_TARGET = {
    "TvT_standard": "12 Marine, 8 Marauder, 3 Medivac, 2 Banshee, 4 Siege "
                    "Tank, 2 Liberator",
    "TvT_anti_mech": "10 Marine, 10 Marauder, 4 Medivac, 4 Banshee, 6 Siege "
                     "Tank, 2 Liberator",
    "TvZ_standard": "18 Marine, 4 Marauder, 2 Medivac",
    "TvZ_anti_muta": "30 Marine, 4 Marauder, 4 Medivac",
    "TvZ_anti_lurker": "16 Marine, 10 Marauder, 4 Medivac, 4 Siege Tank, 2 "
                       "Liberator",
    "TvP_standard": "16 Marine, 8 Marauder, 3 Medivac, 3 Liberator",
    "TvP_anti_robo": "12 Marine, 10 Marauder, 3 Medivac, 3 Liberator",
    "TvP_anti_skytoss": "24 Marine, 4 Marauder, 3 Medivac",
}
SPLASH = {"SiegeTank", "Baneling", "LurkerMP", "Colossus", "Disruptor",
          "WidowMine", "HighTemplar", "Hellbat", "Hellion", "Archon",
          "Ultralisk", "Ravager", "Infestor"}
LABEL_TEXT = {
    "fallback": "plain attack-move (no micro rule claimed the unit)",
    "smpc_attack": "micro controller: attack",
    "smpc_hold": "micro controller: hold position",
    "smpc_kite": "micro controller: kite (shoot, step back)",
    "smpc_retreat": "micro controller: retreat",
    "smpc": "micro controller", "stutter": "stutter-step",
    "retreat": "retreat", "focus": "focus fire", "formation": "formation",
    "phase_retreat": "retreat (phase rule)", "stim": "stim", "none": "none",
}
LABEL_SHORT = {"fallback": "default attack-move",
               "smpc_attack": "controller: attack",
               "smpc_hold": "controller: hold",
               "smpc_kite": "controller: kite",
               "smpc_retreat": "controller: retreat"}
# the bot's own unit weights (macro_bot._UNIT_VALUE, supply-like); the
# resign rule and the cliff guard multiply these, not resource costs
BOT_WEIGHT = {"Marine": 1, "Marauder": 2, "Reaper": 1, "Ghost": 2,
              "Hellion": 2, "Hellbat": 2, "WidowMine": 2, "SiegeTank": 3,
              "Cyclone": 3, "Thor": 6, "VikingFighter": 2, "Medivac": 2,
              "Liberator": 3, "Raven": 2, "Banshee": 3, "Battlecruiser": 6,
              "Zealot": 2, "Stalker": 2, "Adept": 2, "Sentry": 2,
              "Immortal": 4, "Colossus": 6, "VoidRay": 4, "Zergling": 1,
              "Baneling": 1, "Roach": 2, "Ravager": 3, "Hydralisk": 2,
              "LurkerMP": 3, "Infestor": 2, "Ultralisk": 6, "Mutalisk": 2,
              "Corruptor": 2, "BroodLord": 4, "Queen": 2}
MINERALS = {"SupplyDepot": 100, "Barracks": 150, "Factory": 150,
            "Starport": 150, "CommandCenter": 400, "Refinery": 75,
            "EngineeringBay": 125, "Armory": 150, "Bunker": 100,
            "MissileTurret": 100, "BarracksTechLab": 50,
            "BarracksReactor": 50, "FactoryTechLab": 50,
            "FactoryReactor": 50, "StarportTechLab": 50,
            "StarportReactor": 50}
LESSON_TITLE = {
    "_cap": "Ran out the clock with enemy buildings standing",
    "_left": "Left the game with the base standing",
    "_rush": "Not ready for the first wave",
    "_charge": "Cliff-guard 'charge': MOVE order under fire",
    "_pullout": "Cliff-guard pull-out lost units on the way home",
    "_addons": "Add-ons waited minutes for an idle parent building",
    "_prodcap": "Production cap held back Barracks",
    "_launch": "Attack launched on an underestimate",
    "_stale": "Enemy estimate keeps dead units",
    "_fire": "Under fire without shooting back",
    "_tanks": "Walked into sieged tanks",
    "_splash": "Clumped against area damage",
    "_allout": "all_out: attack never called back",
    "_home": "Home defence met the enemy piecemeal",
    "_trickle": "New units sent in one at a time",
    "_noreact": "No rule to leave a fight that turns bad",
    "_close": "Slow to finish a won game",
    "_blind": "Enemy expansions unseen",
    "_bank": "Money unspent / supply blocked",
    "_research": "Stimpack not researched first",
    "_scouts": "SCV scouts fed to the enemy",
    "_never": "Plan units never built",
    "_medivac": "Medivacs shot down",
    "_siege": "Siege Tank lost without sieging",
    "_struct": "Buildings placed far from any base",
    "_depots": "More supply depots than 200 supply needs",
    "_econ": "Economy behind the expert curve",
}
KNOB_TEXT = {
    "W_EXPAND_SCHEDULE": "bases due at {v} s (2nd, 3rd, 4th)",
    "W_GAS_THROTTLE": "close extra refineries when gas piles up",
    "W_CLIFF_PATH": "march round the cliffs to a staging point below the "
                    "enemy ramp",
    "W_ATTACK_RATIO": "attack only at strength ratio {v} or more",
    "W_RALLY_RAMP": "army waits at the top of our main ramp",
    "W_WAVE_WARN": "gather at the ramp when a wave is seen coming",
    "W_CLIFF_GUARD_DISABLE": "cliff guard off",
    "W_RECALL_FRACTION": "call the attack off below {v} of the launch size",
    "W_COMP_MATCHUP_RACES": "army mix comes from the matchup plan",
    "W_VIKINGS": "Vikings fitted to the enemy air seen",
    "W_TANK_SIEGE": "Siege Tanks use siege mode",
    "W_CONTAIN": "wait below the enemy ramp",
    "W_WORKER_HUNT": "go for the workers first",
}
def knob_text(k: str, v) -> str:
    try:
        zero = float(v) == 0.0
    except (TypeError, ValueError):
        zero = False
    if k == "W_ATTACK_RATIO" and zero:
        return "attack at any strength ratio"
    if k == "W_RECALL_FRACTION" and zero:
        return "never call the attack off"
    if k == "W_EXPAND_SCHEDULE":
        try:
            ts = ", ".join(mmss(float(x)) for x in str(v).split(",") if x)
            return f"2nd, 3rd and 4th base due at {ts}"
        except ValueError:
            pass
    return KNOB_TEXT[k].format(v=v)


UPGRADE_NAME = {
    "Stimpack": "Stimpack", "ShieldWall": "Combat Shield",
    "PunisherGrenades": "Concussive Shells",
    "TerranInfantryWeaponsLevel1": "Infantry Weapons 1",
    "TerranInfantryWeaponsLevel2": "Infantry Weapons 2",
    "TerranInfantryWeaponsLevel3": "Infantry Weapons 3",
    "TerranInfantryArmorsLevel1": "Infantry Armor 1",
    "TerranInfantryArmorsLevel2": "Infantry Armor 2",
    "TerranInfantryArmorsLevel3": "Infantry Armor 3",
    "BansheeCloak": "Banshee Cloak", "zerglingmovementspeed": "Zergling "
    "Speed", "GlialReconstitution": "Roach Speed",
    "overlordspeed": "Overlord Speed", "Burrow": "Burrow",
    "ZergMissileWeaponsLevel1": "Zerg Missile 1",
    "ZergMeleeWeaponsLevel1": "Zerg Melee 1",
    "ZergGroundArmorsLevel1": "Zerg Carapace 1",
    "TerranVehicleWeaponsLevel1": "Vehicle Weapons 1",
    "TerranVehicleAndShipArmorsLevel1": "Vehicle Plating 1",
    "TerranShipWeaponsLevel1": "Ship Weapons 1",
    "HiSecAutoTracking": "Hi-Sec Auto Tracking",
    "TerranBuildingArmor": "Building Armor",
    "DrillClaws": "Drilling Claws", "SmartServos": "Smart Servos",
    "CycloneLockOnDamageUpgrade": "Mag-Field Accelerator",
    "HighCapacityBarrels": "Infernal Pre-Igniter",
    "EvolveMuscularAugments": "Hydralisk Speed",
    "EvolveGroovedSpines": "Hydralisk Range",
    "CentrificalHooks": "Baneling Speed",
}
GLOSSARY = [
    ("strategy", "The bot's overall posture (macro_pressure, hold_the_line, "
     "all_out ...). It sets when to expand, when the army may attack and "
     "how it defends. One is active at a time; fixed conditions switch "
     "between them."),
    ("attack size (stage)", "The army size needed before an attack may "
     "launch. It follows a clock-driven stage inside the bot (log name "
     "'phase': start = never, bio_open 14 units, marauder_focus 18, "
     "expand_safely 22, anti_air 22, late_bio 30). In these runs the "
     "stage decides nothing else."),
    ("army mix (plan)", "Which units to build against this enemy race "
     "(log name 'plan', e.g. TvT_standard), replaced by a reactive variant "
     "when a trigger unit or building is seen (e.g. TvT_anti_mech)."),
    ("planner", "A small optimiser that runs every 3 s and lists the "
     "buildings and units to start with the money expected in the next "
     "30 s."),
    ("value", "Minerals + gas cost of the units (or buildings) counted "
     "from the replay. The one size scale used in the stories."),
    ("strength ratio", "The bot's own estimate. Strength of an army = "
     "the sum over its units of hit points x damage per second against "
     "the other side's most common armour type. The ratio is our army's "
     "strength divided by that of every enemy combat unit it has EVER SEEN "
     "(largest count per type; dead units stay, unseen ones are missing). "
     "Only the ratio is quoted, never the raw strengths."),
    ("attack gate", "An attack launches when the army has at least the "
     "attack size AND the strength ratio is at least the strategy's value "
     "(2.0 normally, 3.0 when holding, none when all-out)."),
    ("recall", "The attack is called off when the army falls under half "
     "its launch size; all units are ordered home and the next attack "
     "needs 1.2x more units."),
    ("cliff guard", "A rule for an attacking army taking damage from "
     "enemies mostly on higher ground or unseen. If the bot counts our "
     "army at 1.5x the enemy it knows: 'charge' = every unit below the "
     "enemy plateau gets a MOVE order (no shooting) to the enemy main, "
     "repeated for 10 s. Otherwise 'pull out' = move home, attack "
     "cancelled."),
    ("staging / assault", "Every attack marches to a staging point below "
     "the enemy ramp, then goes up the ramp ('assault')."),
    ("home threat", "3 or more enemy combat units within 24 tiles of one "
     "of our Command Centers."),
    ("battle record", "What the bot logs during a fight: every ~1.5 s the "
     "position, HP and weapon state of our units and of the enemy units "
     "that were present when the record opened. Units that join later are "
     "not in it."),
    ("in range / firing when in range", "A unit of ours is 'in range' "
     "when a tracked enemy is inside its weapon range. 'Firing when in "
     "range' is the share of that time its weapon was cycling; the rest "
     "is 'in range, ready, not firing'."),
    ("order source", "The log label of what last commanded a unit: "
     "default attack-move (log: fallback) = no micro rule; controller: "
     "attack / hold / kite (log: smpc_*) = the micro controller's choice. "
     "The cliff guard's MOVE order does not change the label."),
    ("logged verdict", "ENGAGE / RETREAT with a win chance, written when "
     "a battle record opens. Nothing in the bot acts on it."),
    ("battle / raid / skirmish", "Three or more army deaths (replay) "
     "within 12 s and 24 tiles are one battle; killing of workers and "
     "buildings outside a battle is a raid; one or two army deaths are a "
     "skirmish."),
    ("home / away / mid-map", "Within about 22 tiles of one of our bases "
     "is home; within 22 of a place where the enemy had a town hall is "
     "away; else mid-map. A place keeps its name after the base dies."),
    ("how a game ends", "Enemy destroyed (win); our last building "
     "destroyed; the bot left the game (its resign rule, or a time "
     "limit); or the 20:00 clock."),
    ("expert curve", "Median of 12,957 professional Terran games of 10+ "
     "minutes: 29 workers at 4:00, 44 at 6:00, 57 at 8:00; second base at "
     "1:44, third at 4:58."),
]
RULES = [
    "Resign rule: after 2:00 the bot leaves the game when the enemy army "
    "(every unit type ever seen at its largest count, which never drops "
    "when they die) outweighs our current army by 2,000 for 10 s. It also "
    "leaves at 20:00 game time and at a wall-clock limit of the batch. "
    "None of these writes a log row.",
    "Home defence: every army unit attack-moves at the nearest enemy near "
    "one of our bases, whatever the odds; in hold_the_line the army waits "
    "at the top of the main ramp when no enemy is near.",
    "Expansion schedule: second base due at 1:40, third at 7:30, fourth "
    "at 10:30; 400 minerals are held back 25 s before each.",
    "Production cap: 4 production buildings on one base, 3 more per "
    "further base; Engineering Bay and Armory wait for the second base.",
    "Add-ons are only started on a parent building that is idle and has "
    "none.",
    "Research: the first upgrade in the plan's order that is affordable "
    "is bought, so a cheaper later one can jump the queue.",
]
SOURCES = [
    "Replay (truth): unit and building births, finishes, deaths with "
    "position and killer, upgrades, workers, income, both sides. Army "
    "value = units alive x cost table.",
    "Bot log (belief): strategy, stages, plans, planner requests, attack / "
    "recall / cliff-guard events, scouting, and the battle records.",
    "Fights are built from replay deaths; the bot's own battle summaries "
    "(killed / lost / verdict) are not used because they follow only the "
    "units present when a record opened.",
    "Micro shares come from mining/gamerec_micro.py, the same code that "
    "fills the record tables under mining/records/.",
]


LOG_GAPS = [
    "resign / leave decision: no row. Wanted: {kind: resign, t, why "
    "(army_deficit | game_limit | wall_limit), our_value, their_value}.",
    "army position between fights: no row. Wanted every 10 s: {kind: "
    "army_pos, t, n, centroid xy, spread, order target xy, state "
    "(rally | march | hold | assault | defend | recall)}.",
    "battle rows follow only the units present when the battle opened. "
    "Wanted per tick: every visible enemy unit (tag, type, xy, hp) and "
    "our units that joined later.",
    "what a scout saw: scout_outcome has no 'saw' list. Wanted: enemy "
    "structures and unit counts seen on that mission.",
    "enemy knowledge: snapshot.enemy.units keeps only the six largest "
    "counts. Wanted: the full observation log (type -> max seen, first "
    "seen t, last seen t) and the enemy strength the attack gate used.",
    "attack gate when it stays shut: nothing is logged. Wanted every 10 s "
    "while not attacking: {army, need, ratio, ratio_need, verdict}.",
    "build rows are written at completion only. Wanted at order time: "
    "{kind: build_order, t, what, xy, source (planner | expansion "
    "schedule | wall | static defence | ebay rule ...), minerals, gas}.",
    "unit orders: unit_state carries the command source label only. "
    "Wanted: the actual order (attack / move / hold / ability, target).",
    "production idle time and supply blocks: not logged. Wanted per "
    "snapshot: idle production buildings, queued units, supply-blocked "
    "flag.",
    "upgrades: no row when research starts / finishes (taken from the "
    "replay here).",
    "phase change reason: only the new phase is logged, not which "
    "scouting score fired.",
    "stim and other abilities: no row says when a unit used Stimpack, "
    "siege mode or a heal; siege state is read from the unit type, stim "
    "cannot be read at all. Wanted in unit_state: active buffs.",
    "approach of the enemy army: snapshot.enemy.closest_dist and the "
    "snapshot.rush flags are never set in these logs, so the warning "
    "time before an attack cannot be measured. Wanted per snapshot: "
    "nearest enemy combat unit to each of our bases, and its count.",
]


# ── run-wide context ──────────────────────────────────────────────────

_RUN_CACHE: Dict[str, dict] = {}


def run_context(run: str) -> dict:
    """A few numbers over every game of the run, to say whether
    something in this game is unusual."""
    if run in _RUN_CACHE:
        return _RUN_CACHE[run]
    n = wins = rush2 = with_l3 = rush_w = other_w = caps = 0
    for f in sorted(glob.glob(os.path.join(
            sd.ROOT, "event_logs", run, "g[0-9][0-9][0-9].jsonl"))):
        out = None
        l3 = None
        try:
            for line in open(f):
                if '"kind":"l3"' in line and l3 is None:
                    r = json.loads(line)
                    if 110 <= r["t"] <= 130:
                        l3 = r
                elif '"kind":"outcome"' in line:
                    out = json.loads(line)
        except Exception:
            continue
        if out is None:
            continue
        n += 1
        wins += out["outcome"] == "WIN"
        caps += (out["outcome"] != "WIN" and out.get("t", 0) >= 1195)
        if l3 is not None:
            with_l3 += 1
            is_rush = (l3.get("top") == "early_rush"
                       and l3.get("conf", 0) >= 0.9)
            rush2 += is_rush
            if out["outcome"] == "WIN":
                rush_w += is_rush
                other_w += not is_rush
    ctx = dict(n=n, wins=wins, caps=caps, l3_n=with_l3, l3_rush=rush2,
               l3_rush_wins=rush_w, l3_other_wins=other_w)
    _RUN_CACHE[run] = ctx
    return ctx


# ── helpers on the story ──────────────────────────────────────────────

def snap_at(s, t: float) -> Optional[dict]:
    best = None
    for x in s.g.snaps:
        if x["t"] <= t + 0.5:
            best = x
        else:
            break
    return best


def W(s, t: float):
    """Our worker count at t: always the bot's snapshot at or before t."""
    sn = snap_at(s, t)
    return sn.get("workers") if sn else None


def B(s, t: float) -> int:
    """Our finished town halls at t (same snapshot as W)."""
    sn = snap_at(s, t)
    st = (sn or {}).get("structs") or {}
    return sum(v for k, v in st.items()
               if k in ("COMMANDCENTER", "ORBITALCOMMAND",
                        "PLANETARYFORTRESS"))


def pct(v) -> str:
    return "n/a" if v is None else f"{v:.0%}"


def state_at(s, t: float) -> Optional[dict]:
    best = None
    for x in s.g.by.get("strategy_state", []):
        if x["t"] <= t + 0.5:
            best = x
        else:
            break
    return best


def phase_at(s, t: float) -> str:
    cur = "start"
    for pt, name in s.phases:
        if pt <= t + 0.5:
            cur = name
    return cur


def knob_at(s, t: float, name: str, default: Optional[str] = None):
    val = default
    for e in s.g.by.get("strategy", []):
        if e["t"] <= t + 0.5:
            val = (e.get("knobs") or {}).get(name, default)
    return val


def attack_need_at(s, t: float) -> int:
    """Army size that opens the attack gate at time t."""
    need = PHASE_ATTACK.get(phase_at(s, t), 30)
    raised = 0
    for e in s.g.by.get("attack_recall", []) + s.g.by.get("cliff_guard", []):
        if e["t"] <= t and e.get("next_min"):
            raised = max(raised, int(e["next_min"]))
    return max(need, raised) if need < 900 else need


def ratio_need_at(s, t: float) -> float:
    v = knob_at(s, t, "W_ATTACK_RATIO", "2.0")
    try:
        return float(v)
    except Exception:
        return 2.0


def attacking_spans(s) -> List[Tuple[float, float, str]]:
    """(launch, end, how it ended)."""
    ends = [(e["t"], "recalled") for e in s.g.by.get("attack_recall", [])]
    ends += [(e["t"], "pulled out by the cliff guard")
             for e in s.g.by.get("cliff_guard", []) if e.get("mode") == "pullout"]
    ends.sort()
    out = []
    for e in s.g.by.get("attack_launch", []):
        end = next(((t, w) for t, w in ends if t > e["t"]), None)
        nxt = next((x["t"] for x in s.g.by.get("attack_launch", [])
                    if x["t"] > e["t"]), None)
        if end is None or (nxt is not None and end[0] > nxt):
            out.append((e["t"], nxt if nxt is not None else s.T,
                        "still attacking at the end"))
        else:
            out.append((e["t"], end[0], end[1]))
    return out


def army_after(s, t: float, dt: float = 12.0) -> Optional[int]:
    for x in s.g.snaps:
        if x["t"] >= t + dt:
            return x.get("army")
    return s.g.snaps[-1].get("army") if s.g.snaps else None


def fight_at(s, t: float, pad: float = 6.0):
    best = None
    for f in s.fights:
        if f.t0 - pad <= t <= f.t1 + pad:
            if best is None or f.size > best.size:
                best = f
    return best


def fight_name(f) -> str:
    return f"fight {f.no}"


def enemy_name(s) -> str:
    return s.race


def fmt_ratio(r) -> str:
    if r is None:
        return "unknown (no enemy army seen yet)"
    if r == float("inf") or r > 999:
        return "very high"
    return f"{r:.2f}"


def our_upgrades(s) -> List[Tuple[float, str]]:
    if s.rp is None:
        return []
    return [(t, UPGRADE_NAME.get(n, n)) for t, n in s.rp.upgrades[1]]


def their_upgrades(s) -> List[Tuple[float, str]]:
    if s.rp is None:
        return []
    return [(t, UPGRADE_NAME.get(n, n)) for t, n in s.rp.upgrades[2]]


def end_state(s) -> dict:
    """How the game ended, from the replay."""
    d = dict(kind="unknown", structs=None, workers=None, bases=None)
    snap = s.g.snaps[-1] if s.g.snaps else {}
    d["workers"] = snap.get("workers")
    d["bank"] = (snap.get("min"), snap.get("gas"))
    d["supply"] = snap.get("supply")
    d["army"] = snap.get("army")
    if s.rp is not None:
        alive = [u for u in s.rp.structures(1) if u.died is None
                 and (u.done is not None)]
        d["structs"] = len(alive)
        d["bases"] = sum(1 for u in alive if canon(u.name0) in sd.TOWNHALLS)
        ealive = [u for u in s.rp.structures(2) if u.died is None]
        d["enemy_structs"] = ealive
    if s.win:
        d["kind"] = "win"
    elif s.T >= 1195:
        d["kind"] = "cap"
    elif d["structs"] is not None and d["structs"] == 0:
        d["kind"] = "eliminated"
    elif d["structs"] is not None and d["structs"] > 0:
        d["kind"] = "left"
    return d


def left_reason(s) -> str:
    """Why the bot left a game it had not lost on the map. The log has
    no row for it; the code has three exits."""
    wipe = [f for f in s.fights if f.value_lost(1, "army") >= 1000
            and 0 <= s.T - f.t1 <= 30]
    base = ("The log has no row for the reason. The bot's code leaves a "
            "game in three cases: its resign rule (the value of every "
            "enemy unit type ever seen, at its largest count, exceeds our "
            "current army by 2,000 for 10 s), the 20:00 game limit, or "
            "the wall-clock limit of the batch.")
    if wipe:
        return (base + f" Here it left {s.T - wipe[-1].td0:.0f} s after "
                f"its army began dying in fight {wipe[-1].no}, which fits "
                f"the resign rule.")
    return base + " Which one fired here cannot be told from the log."


# ── the decision timeline ─────────────────────────────────────────────

def build_decisions(s) -> List[dict]:
    """Every decision the log records, in time order, each with the
    numbers that explain it. dict(t, tag, text)."""
    g = s.g
    rows: List[dict] = []

    def add(t, tag, text):
        rows.append(dict(t=float(t), tag=tag, text=text))

    # strategy
    for e in g.by.get("strategy", []):
        w = e.get("world") or {}
        if e.get("from") is None:
            why = e.get("why", "")
            src = ("fixed by the launch setting W_STRATEGY, not chosen by "
                   "the bot" if "W_STRATEGY" in why else why)
            add(e["t"], "STRATEGY",
                f"Start in strategy {e['to']} ({src}). "
                + STRATEGY_ABOUT.get(e["to"], ""))
        else:
            chk = e.get("checks") or {}
            other = ", ".join(f"{k}: {'TRUE' if v else 'false'}"
                              for k, v in chk.items())
            add(e["t"], "STRATEGY",
                f"Switch {e['from']} -> {e['to']} because '{e.get('why')}'. "
                f"World then: {w.get('army')} army units, strength ratio "
                f"{fmt_ratio(w.get('army_ratio'))}, {w.get('enemy_army_seen')} "
                f"enemy combat units ever seen, enemy near our bases: "
                f"{'YES' if w.get('home_threat') else 'no'}, supply "
                f"{w.get('supply')}, {w.get('bases')} bases, "
                f"{w.get('workers')} workers. Conditions: {other}. "
                + STRATEGY_ABOUT.get(e["to"], ""))
    # phases
    prev = "start"
    for t, name in s.phases:
        why = PHASE_WHY.get((prev, name), "its time or scouting rule fired")
        extra = ""
        if name in ("marauder_focus", "anti_air"):
            sn = snap_at(s, t + 10)
            if sn and sn.get("scout"):
                extra = f" Scouting scores then: {sn['scout']}."
        if name == "anti_air":
            extra += (" (The stage is called anti_air for historical "
                      "reasons; in these runs it only changes the attack "
                      "size and does not change which units are built - "
                      "the army mix does that.)")
        add(t, "ATK SIZE",
            f"Attack-size stage {prev} -> {name}: {why}.{extra} Army "
            f"size needed to attack is now {PHASE_ATTACK.get(name, '?')}"
            + (" (was never-attack)." if prev == "start" else
               f" (was {PHASE_ATTACK.get(prev, '?')})."))
        prev = name
    # matchup plan
    for e in g.by.get("plan_change", []):
        trig = PLAN_TRIGGER.get(e["plan"])
        race = sd_race(e.get("opp_race"))
        if trig:
            add(e["t"], "ARMY MIX",
                f"Army-mix plan -> {e['plan']}: {trig}. Target mix: "
                f"{PLAN_TARGET.get(e['plan'], '?')} (scaled up as the army "
                f"grows).")
        else:
            add(e["t"], "ARMY MIX",
                f"Enemy race identified as {race}; army-mix plan "
                f"{e['plan']} chosen. Target mix: "
                f"{PLAN_TARGET.get(e['plan'], '?')}; Vikings only as enemy "
                f"air is seen.")
    # expansions (start time from the replay)
    sched = knob_at(s, 0, "W_EXPAND_SCHEDULE", "")
    try:
        sched_t = [float(x) for x in sched.split(",") if x.strip()]
    except Exception:
        sched_t = []
    ccs = [b for b in s.structs if b["name"] in sd.TOWNHALLS]
    for i, b in enumerate(ccs):
        due = (f" The expansion schedule had base {i + 2} due at "
               f"{mmss(sched_t[i])}." if i < len(sched_t) else
               " The schedule only covers the 2nd to 4th base; the log "
               "does not say which rule started this one.")
        done = (f", finished {mmss(b['t_done'])}" if b["t_done"] else
                ", never finished")
        t = b["t_start"] if b["t_start"] is not None else b["t_done"]
        bn, again = cc_label(s, b)
        add(t, "EXPAND",
            (f"Base {bn}: Command Center rebuilt (structure "
             if again else f"Base {bn}: Command Center started (structure ")
            + f"#{b['no']}){done} at "
            f"({b['xy'][0]:.0f}, {b['xy'][1]:.0f}), "
            f"{b['base_d']:.0f} tiles from our nearest base.{due}")
    # first building of each kind (the build order's turning points)
    seen_kind = Counter()
    for b in s.structs:
        k = seen_kind[b["name"]]
        seen_kind[b["name"]] += 1
        show = k == 0 and b["name"] in (
            "Barracks", "Factory", "Starport", "EngineeringBay", "Armory",
            "Bunker", "FactoryTechLab", "BarracksTechLab")
        if not show or b["t_start"] is None:
            continue
        nth = "" if k == 0 else f" {k + 1}"
        add(b["t_start"], "BUILD",
            f"{pretty(b['name'])}{nth} started (structure #{b['no']}, "
            + (f"finished {mmss(b['t_done'])}" if b["t_done"] else
               "never finished")
            + f"). {structure_why(s, b, k)}")
    # attacks
    for k, e in enumerate(g.by.get("attack_launch", [])):
        t = e["t"]
        need_n = attack_need_at(s, t - 0.5)
        need_r = ratio_need_at(s, t)
        st = state_at(s, t)
        seen = (st["world"].get("enemy_army_seen") if st else None)
        txt = (f"ATTACK {k + 1} launched with {e['army']} army units. Gate: "
               f"army {e['army']} >= {need_n} needed; the bot's strength "
               f"ratio {e['ratio']:.2f} >= {need_r:g} needed (its own "
               f"formula, our army against the {seen} enemy combat units "
               f"ever seen).")
        if s.rp is not None:
            ea = s.rp.army_at(2, t)
            ov, tv = s.rp.army_value_at(1, t), s.rp.army_value_at(2, t)
            txt += (f" Replay truth: the enemy had {sum(ea.values())} army "
                    f"units worth {tv:,.0f}, ours were worth {ov:,.0f}"
                    + (f" (value ratio {ov / tv:.2f})." if tv else "."))
        if s.lm.staging:
            txt += (f" Route: every attack marches to the same staging "
                    f"point below the enemy ramp, ({s.lm.staging[0]:.0f}, "
                    f"{s.lm.staging[1]:.0f}), on a path that avoids the "
                    f"low ground under the enemy plateau; the path itself "
                    f"is not logged.")
        add(t, "ATTACK", txt)
    scans = g.by.get("scan", [])
    for e in scans:
        if e.get("why") == "hunt":
            continue
        why = {"pre_attack": "look at the enemy main before attacking",
               "unseen_fire": "army is being shot by something it cannot "
                              "see"}.get(e.get("why"), e.get("why", ""))
        add(e["t"], "SCAN", f"Scanner sweep at ({e['xy'][0]:.0f}, "
            f"{e['xy'][1]:.0f}), {s.lm.where(e['xy'], e['t'])}: {why}.")
    # hidden enemies (mining/detection.py): first sighting, each sweep
    # on a unit we could not target, and the turrets as one line
    det = g.by.get("detect", [])
    for e in det:
        nm = str(e.get("unit", "")).replace("BURROWED", " (burrowed)").title()
        if e.get("what") == "seen":
            add(e["t"], "DETECT", f"Hidden threat first seen: {nm}. From "
                f"now on a Missile Turret goes up at every mineral line "
                f"and the Orbitals keep a scan in reserve.")
        elif e.get("what") == "scan":
            add(e["t"], "DETECT", f"Scanner sweep on {e.get('n_hidden', 1)} "
                f"hidden {nm} at ({e['xy'][0]:.0f}, {e['xy'][1]:.0f}), "
                f"{s.lm.where(e['xy'], e['t'])}, with {e.get('shooters', '?')} "
                f"of our units close enough to shoot.")
    tur = [e for e in det if e.get("what") == "turret"]
    if tur:
        add(tur[0]["t"], "DETECT", f"{len(tur)} Missile Turrets ordered "
            f"against hidden units between {mmss(tur[0]['t'])} and "
            f"{mmss(tur[-1]['t'])}.")
    for e in g.by.get("race_timing", []):
        if e.get("hold"):
            add(e["t"], "TIMING", f"Enemy is Protoss: no attack before "
                f"12:00 unless the army is maxed out (W_RACE_TIMING).")
    hunts = [e for e in scans if e.get("why") == "hunt"]
    if hunts:
        add(hunts[0]["t"], "SCAN",
            f"{len(hunts)} scanner sweep(s) looking for remaining enemy "
            f"buildings: " + "; ".join(
                f"{mmss(e['t'])} {s.lm.where(e['xy'], e['t']).split(' (')[0]}"
                f" ({e['xy'][0]:.0f}, {e['xy'][1]:.0f})" for e in hunts)
            + ".")
    for e in g.by.get("approach", []):
        add(e["t"], "ATTACK",
            f"Army ({e['army']} units) reached the staging point below the "
            f"enemy ramp and started the {e['state']} up the ramp; "
            f"strength ratio {fmt_ratio(e.get('ratio'))}.")
    for e in g.by.get("cliff_guard", []):
        t = e["t"]
        after = army_after(s, t, 8)
        d_ramp = (f"{dist(e['xy'], s.lm.enemy_ramp):.0f} tiles from the "
                  f"enemy main ramp" if s.lm.enemy_ramp else "")
        if e.get("mode") == "charge":
            act = ("CHARGE: every unit below the enemy plateau given a "
                   "MOVE order (no shooting) to the enemy main, repeated "
                   "for 10 s, because the bot's own count put our army at "
                   f"{e['us'] / max(e['them'], 1):.1f}x the enemy it knew "
                   "(1.5x or more = charge)")
        else:
            act = ("PULL OUT: whole army ordered home and the attack "
                   "cancelled, because the bot's own count put our army "
                   f"at {e['us'] / max(e['them'], 1):.1f}x the enemy it "
                   "knew (under 1.5x = pull out); next attack needs "
                   f"{e.get('next_min')} units")
        add(t, "GUARD",
            f"Cliff guard fired at ({e['xy'][0]:.0f}, {e['xy'][1]:.0f}), "
            f"{d_ramp}: army taking damage, {e['high']} of {e['vis']} visible "
            f"enemies on higher ground. {act}. Army {e['army']} -> "
            f"{after} units ~10 s later.")
    for e in g.by.get("attack_recall", []):
        add(e["t"], "RECALL",
            f"Attack called off: {e['army']} units left of the "
            f"{e['launched']} that launched (under half). All units ordered "
            f"home; next attack needs {e.get('next_min')} units.")
    # scouting: one row per kind of scout
    outs = list(g.by.get("scout_outcome", []))
    groups: Dict[str, list] = {}
    for e in g.by.get("scout_dispatch", []):
        o = next((x for x in outs if x["t"] >= e["t"]
                  and x["mission"] == e["spec"]), None)
        if o is not None:
            outs.remove(o)
        groups.setdefault(e["unit"], []).append((e, o))
    for unit, lst in groups.items():
        dests = Counter(e["dest"].replace("enemy_", "").replace("_", " ")
                        for e, _ in lst)
        ok = [o for _, o in lst if o and o["outcome"] == "scouted"]
        dead = [o for _, o in lst if o and o["outcome"] == "killed"]
        other = [o for _, o in lst if o and o["outcome"] not in
                 ("scouted", "killed")]
        txt = (f"Scouting with {unit}s, {mmss(lst[0][0]['t'])}-"
               f"{mmss(lst[-1][0]['t'])}: {len(lst)} sent to the enemy "
               + ", ".join(f"{k} x{v}" for k, v in dests.most_common(3))
               + f". Reached it: {len(ok)}"
               + (" (" + ", ".join(mmss(o["t"]) for o in ok[:4]) + ")"
                  if ok else "")
               + f"; killed: {len(dead)}"
               + (" (" + ", ".join(mmss(o["t"]) for o in dead[:8]) + ")"
                  if dead else "")
               + (f"; timed out: {len(other)}" if other else "") + ".")
        if ok and s.rp is not None:
            t_ok = ok[0]["t"]
            es_ = [u for u in s.rp.structures(2) if 1 < u.t0 <= t_ok]
            c_ = Counter(pretty(u.name0) for u in es_
                         if canon(u.name0) not in ("SupplyDepot", "Pylon",
                                                   "Extractor", "Refinery",
                                                   "Assimilator"))
            txt += (f" When the first one arrived ({mmss(t_ok)}) the "
                    f"enemy had started: {comp_text(c_, 5)} (replay). The "
                    f"log does not record what the scout saw.")
        add(lst[0][0]["t"], "SCOUT", txt)
    for e in g.by.get("enemy_expand", []):
        true = ""
        if s.rp is not None:
            ths = s.rp.townhalls(2)
            i = 1 if e.get("what") == "natural" else 2
            if len(ths) > i:
                true = (f" (replay: the enemy's base {i + 1} was started at "
                        f"{mmss(ths[i].t0)})")
        add(e["t"], "INTEL", f"Bot first saw the enemy {e.get('what')}"
            + (f" at ({e['xy'][0]:.0f}, {e['xy'][1]:.0f})" if e.get("xy") else "")
            + true + ".")
    # gas throttle: pair close / reopen
    gts = g.by.get("gas_throttle", [])
    for i, e in enumerate(gts):
        if e.get("closed"):
            nxt = next((x for x in gts[i + 1:] if not x.get("closed")), None)
            add(e["t"], "ECON",
                f"Gas throttle ON: {e['gas']:.0f} gas banked vs "
                f"{e['min']:.0f} minerals; all but one refinery closed"
                + (f" until {mmss(nxt['t'])} (gas down to {nxt['gas']:.0f})."
                   if nxt else " until the end."))
    for e in g.by.get("wave_warning", []):
        add(e["t"], "INTEL", f"Wave warning: {e.get('n')} enemy combat "
            f"units within 40 tiles of our main; army gathers at the ramp.")
    for e in g.by.get("rush_detected", []):
        add(e["t"], "INTEL", "Rush threat near home detected: expansion "
            "suspended.")
    for e in g.by.get("defense", []):
        kv = ", ".join(f"{k}={v}" for k, v in e.items()
                       if k not in ("kind", "t", "what"))
        add(e["t"], "DEFENSE", f"Defence module: {e.get('what')} ({kv}).")
    # classifier: one row per change of the top class or big confidence step
    last = None
    for e in g.by.get("l3", []):
        key = (e.get("top"), round(e.get("conf", 0), 1))
        if last is None or key[0] != last[0] or abs(key[1] - last[1]) >= 0.3:
            b = ", ".join(f"{k} {v:.0%}" for k, v in sorted(
                e.get("belief", {}).items(), key=lambda kv: -kv[1])[:3])
            add(e["t"], "INTEL",
                f"Opponent classifier belief: {b}. (Recorded only: no "
                f"decision reads it.)")
        last = key
    # fights
    for f in s.fights:
        if f.size < 400 and f.n_lost(1, None) + f.n_lost(2, None) < 5:
            continue
        add(f.t0, "FIGHT",
            f"{f.kind.capitalize()} {f.no} "
            f"({mmss(f.t0)}-{mmss(f.t1)}, {s.lm.where(f.xy, f.t0)}): we lost "
            f"{comp_text(f.lost(1, None), 3)} (value {f.value_lost(1):,}); "
            f"enemy lost {comp_text(f.lost(2, None), 3)} (value "
            f"{f.value_lost(2):,}). See the fight pages.")
    # the end
    es = end_state(s)
    if es["kind"] == "win":
        add(s.T, "END", "Victory: the enemy's last building fell.")
    elif es["kind"] == "cap":
        left = es.get("enemy_structs") or []
        add(s.T, "END", "Game stopped at the 20:00 limit and scored as a "
            f"loss; {len(left)} enemy buildings were still standing.")
    elif es["kind"] == "eliminated":
        add(s.T, "END", "Defeat: our last building was destroyed.")
    elif es["kind"] == "left":
        add(s.T, "END",
            f"Defeat: the bot left the game with {es['structs']} buildings, "
            f"{es['bases']} bases and {es['workers']} workers still alive. "
            + left_reason(s))
    else:
        add(s.T, "END", f"Game ended: {s.g.outcome}.")
    rows.sort(key=lambda r: (r["t"], r["tag"] != "STRATEGY"))
    return rows


def sd_race(code: Optional[str]) -> str:
    return {"T": "Terran", "P": "Protoss", "Z": "Zerg"}.get(code or "", "?")


# ── structures: why was it built ──────────────────────────────────────

def structure_why(s, b: dict, k_same: int) -> str:
    """Plain reason for one building. k_same = how many of this type
    were started before it."""
    name, t = b["name"], b["t"]
    req = b.get("req_since")
    plan = s.plan_at(t)
    tgt = s.target_at(t)

    def asked(since=None):
        since = req if since is None else since
        if since is None:
            return ""
        lag = t - since
        if lag < 4:
            return f" Planner asked at {mmss(since)}."
        return (f" Planner had asked since {mmss(since)} "
                f"({lag:.0f} s before it started).")

    prev = s.prev_same_start(b)
    since = max(req, prev) if (req is not None and prev is not None) else req
    sn = snap_at(s, t)
    sup = (f"{sn['supply'][0]}/{sn['supply'][1]}" if sn else "?")
    if name == "SupplyDepot":
        if b.get("natural_wall"):
            return ("Natural-wall rule: once a 2nd Command Center exists, "
                    "depots go on the choke slots in front of the natural. "
                    f"Supply was {sup}.")
        if req is not None:
            return f"Supply: {sup} when started; planner adds a depot when " \
                   f"fewer than 4 supply are free.{asked(since)}"
        return (f"Supply {sup}. Not in the planner's list at that moment: "
                "placed by the natural-wall rule or the depot rule.")
    if name == "Barracks":
        if k_same == 0:
            return ("First production building; the planner ranks the "
                    f"first Barracks above everything else.{asked()}")
        wall = (" Placed on the natural's choke (wall rule)."
                if b.get("natural_wall") else "")
        return (f"Barracks {k_same + 1}: planner wants more Marine / "
                f"Marauder production for the plan's mix.{asked(since)}{wall}")
    if name == "Refinery":
        gasu = [pretty(u) for u, v in (tgt or {}).items()
                if v > 0 and canon(u) not in ("Marine",)]
        return (f"Gas for the plan's gas units ({', '.join(gasu[:4]) or 'tech'})"
                f"; up to 2 per base.{asked(since)}")
    if name == "Factory":
        need = [f"{v} {pretty(u)}" for u, v in (tgt or {}).items()
                if canon(u) in ("SiegeTank", "Medivac", "Banshee",
                                "Liberator", "VikingFighter") and v > 0]
        return (f"Tech path: the {plan or 'phase'} target includes "
                f"{', '.join(need) or 'units that need it'}; a Factory is "
                f"required for tanks and for the Starport.{asked(since)}")
    if name == "Starport":
        need = [f"{v} {pretty(u)}" for u, v in (tgt or {}).items()
                if canon(u) in ("Medivac", "Banshee", "Liberator",
                                "VikingFighter") and v > 0]
        return (f"Air units in the {plan or 'phase'} target "
                f"({', '.join(need) or 'Medivacs'}).{asked(since)}")
    if name == "CommandCenter":
        return "Expansion (see the EXPAND rows of the decision timeline)."
    if name == "EngineeringBay":
        return ("Fixed rule, not the planner: one Engineering Bay after "
                "3:00 once a 2nd base exists, for infantry upgrades.")
    if name == "Armory":
        return ("Fixed rule, not the planner: an Armory as soon as a "
                "Factory is ready (unlocks level 2-3 upgrades).")
    if name == "Bunker":
        return ("Static-defence rule: one Bunker at the natural's choke "
                "after 3:00.")
    if name == "MissileTurret":
        return "Anti-air / detection turret."
    if name == "BarracksTechLab":
        return f"Lets that Barracks build Marauders and research Stimpack." \
               f"{asked(since)}"
    if name == "BarracksReactor":
        return f"Doubles that Barracks' Marine output.{asked(since)}"
    if name == "FactoryTechLab":
        return f"Required to build Siege Tanks.{asked(since)}"
    if name == "FactoryReactor":
        return f"Planner add-on for the Factory.{asked(since)}"
    if name == "StarportTechLab":
        return f"Required for Banshees (and Cloak).{asked(since)}"
    if name == "StarportReactor":
        return f"Doubles Starport output.{asked(since)}"
    return asked(since).strip() or "No rule recorded for this building."


def structure_code(s, b: dict, k_same: int) -> Tuple[str, str, str, str]:
    """(by, asked, delay, purpose) for the structure table.
    by: P planner, S expansion schedule, R fixed rule, W natural-wall rule."""
    name, t = b["name"], b["t"]
    req = b.get("req_since")
    prev = s.prev_same_start(b)
    since = max(req, prev) if (req is not None and prev is not None) else req
    by = "P" if req is not None else "R"
    purpose = {
        "Barracks": ("first production building" if k_same == 0
                     else "more Marine / Marauder production"),
        "Refinery": "gas for the mix's gas units",
        "Factory": "Siege Tanks; unlocks the Starport",
        "Starport": "air units of the mix",
        "EngineeringBay": "infantry upgrades (after 3:00, 2nd base)",
        "Armory": "level 2-3 upgrades (once a Factory is ready)",
        "Bunker": "static defence at the natural",
        "MissileTurret": "anti-air / detection",
        "BarracksTechLab": "Marauders and Stimpack",
        "BarracksReactor": "double Marine output",
        "FactoryTechLab": "needed for Siege Tanks",
        "FactoryReactor": "Factory add-on",
        "StarportTechLab": "Banshees and Cloak",
        "StarportReactor": "double Starport output",
    }.get(name, "")
    if name == "SupplyDepot":
        sn = snap_at(s, t)
        sup = f"{sn['supply'][0]}/{sn['supply'][1]}" if sn else "?"
        if b.get("natural_wall") and req is None:
            by, purpose = "W", f"natural choke slot (supply {sup})"
        else:
            purpose = f"supply was {sup}"
    elif name in sd.TOWNHALLS:
        by = "S"
        bn, again = cc_label(s, b)
        purpose = (f"rebuild of base {bn}" if again else f"base {bn}")
        since = None
    elif name == "Barracks" and b.get("natural_wall"):
        purpose += " (on the natural choke)"
    if since is None:
        return by, "-", "-", purpose
    return by, mmss(since), f"{max(0, t - since):.0f} s", purpose


def recoverable(s) -> List[str]:
    """The state of the game at the moment the bot left it."""
    if s.rp is None or end_state(s)["kind"] != "left":
        return []
    t = s.T - 1
    oa, ea = s.rp.army_at(1, t), s.rp.army_at(2, t)
    ov, tv = s.rp.army_value_at(1, t), s.rp.army_value_at(2, t)
    inc_u = s.rp.series_at(1, t, "collection_rate")
    inc_t = s.rp.series_at(2, t, "collection_rate")
    prod = Counter(pretty(b["name"]) for b in s.structs
                   if b["name"] in ("Barracks", "Factory", "Starport")
                   and b["t_done"] and b["t_died"] is None)
    made = Counter(canon(u.name0) for u in s.rp.units.values()
                   if u.pid == 1 and u.kind == "army" and u.done is not None
                   and t - 60 <= u.done <= t and u.name0 not in sd.SKIP
                   and "Changeling" not in u.name0)
    near = None
    for tt, uid, x, y in s.rp.positions:
        u = s.rp.units.get(uid)
        if u is None or u.pid != 2 or u.kind != "army" or not (
                t - 45 <= tt <= t) or not u.alive(tt):
            continue
        o = s.lm.nearest_own_base((x, y), t)
        if o and (near is None or o[0] < near[0]):
            near = (o[0], o[1], tt)
    sn = s.g.snaps[-1] if s.g.snaps else {}
    gap = tv - ov
    out = [
        f"Armies at {mmss(t)} (replay): ours {sum(oa.values())} units "
        f"worth {ov:,.0f} ({comp_text(oa, 4)}); the enemy's "
        f"{sum(ea.values())} worth {tv:,.0f} ({comp_text(ea, 4)}).",
        (f"Nearest enemy army unit with a known position in the last "
         f"45 s: {near[0]:.0f} tiles from our {s.lm.base_name(near[1])} "
         f"(at {mmss(near[2])})." if near else
         "No enemy army unit had a recorded position near our bases in "
         "the last 45 s; the last fight was "
         + (s.lm.where(s.fights[-1].xy, s.fights[-1].t0)
            if s.fights else "nowhere") + "."),
        f"Income per minute: ours {inc_u:,.0f}, the enemy's {inc_t:,.0f}; "
        f"workers {s.rp.workers_at(1, t)} against "
        f"{s.rp.workers_at(2, t)}; our bank {sn.get('min', 0):,} minerals "
        f"/ {sn.get('gas', 0):,} gas.",
        f"Our production standing: {comp_text(prod, 4)}; army units "
        f"finished in the last 60 s: {comp_text(made, 4)}.",
        (f"Closing the army gap of {gap:,.0f} takes about "
         f"{gap / max(inc_u, 1):.1f} minutes of our income"
         + (f" (the bank covers {min(gap, sn.get('min', 0) + sn.get('gas', 0)):,.0f} "
            f"of it at once)" if sn else "")
         + "; the bot left instead." if gap > 0 else
         "Our army was not the smaller one in value when the bot left."),
    ]
    return out


def cc_label(s, b) -> Tuple[int, bool]:
    """(base number, is this a rebuild on an existing site)."""
    for i, (t0, p) in enumerate(s.lm.our_bases):
        if b["xy"] and dist(b["xy"], p) <= 5:
            return i + 1, b["t"] > t0 + 5
    return len(s.lm.our_bases) + 1, False


def structure_oddities(s) -> List[str]:
    """Things about the build that the data shows are unusual."""
    out: List[str] = []
    st = s.structs
    if not st:
        return out
    # 1 far placements
    far = [b for b in st if b["base_d"] is not None and b["base_d"] > 18
           and b["name"] not in sd.TOWNHALLS and b["name"] != "Refinery"]
    if far:
        ex = "; ".join(
            f"#{b['no']} {pretty(b['name'])} at ({b['xy'][0]:.0f}, "
            f"{b['xy'][1]:.0f}), {b['base_d']:.0f} tiles from our "
            f"{s.lm.base_name(b['base_i'])} ({mmss(b['t'])})"
            for b in far[:5])
        out.append(f"{len(far)} building(s) placed more than 18 tiles from "
                   f"any of our Command Centers: {ex}"
                   + (" ..." if len(far) > 5 else "."))
    # 2 tech before army
    first_home = s.first_enemy_contact()
    tech = [b for b in st if b["name"] in sd.TECH_STRUCTS
            or b["name"] in ("EngineeringBay", "Armory")]
    if tech and s.rp is not None and first_home is not None \
            and first_home.result == "lost" and first_home.t0 <= 480:
        t_ref = first_home.td0 - 1
        early = [b for b in tech if b["t"] <= t_ref]
        if early:
            cost = sum(sd.value(b["name"]) for b in early)
            rax = sum(1 for b in st if b["name"] == "Barracks"
                      and b["t_done"] and b["t_done"] <= t_ref)
            av = s.rp.army_value_at(1, t_ref)
            ev = s.rp.army_value_at(2, t_ref)
            what = Counter(pretty(b["name"]) for b in early)
            out.append(
                f"Tech before army: at {mmss(t_ref)}"
                + (" (the second before the first death of the first "
                   "enemy attack)" if first_home else "")
                + f" the bot had started {comp_text(what, 6)} worth "
                f"{cost:,} with {rax} finished Barracks; its army was worth "
                f"{av:,.0f}, the enemy's {ev:,.0f} (replay).")
    # 3 planner waited long
    waits = []
    seen = Counter()
    for b in st:
        k = seen[b["name"]]
        seen[b["name"]] += 1
        req = b.get("req_since")
        if req is None or b["name"] == "SupplyDepot":
            continue
        prev = s.prev_same_start(b)
        since = max(req, prev) if prev is not None else req
        lag = b["t"] - since
        if lag >= 45:
            waits.append((lag, b, since))
    waits.sort(key=lambda w: -w[0])
    if waits:
        out.append(f"{len(waits)} building(s) waited 45 s or more between "
                   f"the planner asking and the start (longest "
                   f"{waits[0][0]:.0f} s, #{waits[0][1]['no']} "
                   f"{pretty(waits[0][1]['name'])}); the production page "
                   f"says what held each of the longest ones.")
    nat = [b for b in st if b.get("natural_wall")]
    if nat:
        c = Counter(pretty(b["name"]) for b in nat)
        out.append(f"Natural choke: {comp_text(c, 3)} were placed within "
                   f"10 tiles of the natural's Command Center (the "
                   f"natural-wall rule). The log has no row saying "
                   f"whether they closed the choke.")
    dep = [b for b in st if b["name"] == "SupplyDepot" and b["t_done"]]
    ccs = 1 + sum(1 for b in st if b["name"] in sd.TOWNHALLS
                  and b["t_done"])
    cap = 8 * len(dep) + 15 * ccs
    if cap >= 248:
        t200 = next((x["t"] for x in s.g.snaps if x["supply"][1] >= 200),
                    None)
        after = [b for b in dep if t200 is not None and b["t"] >= t200]
        out.append(f"Depots past the limit: {len(dep)} Supply Depots and "
                   f"{ccs} Command Centers add up to {cap} supply against "
                   f"a limit of 200"
                   + (f"; {len(after)} depots were started after the cap "
                      f"had reached 200 at {mmss(t200)}" if t200 else "")
                   + ".")
    # 4 asked for but never built
    never = []
    for what in ("BARRACKSTECHLAB", "BARRACKSREACTOR", "FACTORYTECHLAB",
                 "STARPORTTECHLAB", "FACTORY", "STARPORT", "BARRACKS",
                 "COMMANDCENTER"):
        spans = sd.lp_request_spans(s.g, what)
        if not spans:
            continue
        last = spans[-1]
        built_after = [b for b in st if b["what"] == what
                       and b["t"] >= last[0] - 2]
        if not built_after and last[1] - last[0] >= 40:
            never.append(f"{pretty(what)} asked for from {mmss(last[0])} to "
                         f"{mmss(last[1])} ({last[1] - last[0]:.0f} s) and "
                         f"none was started in that time")
    if never:
        out.append("Planner requests that produced nothing: "
                   + "; ".join(never[:4]) + ".")
    # 5 main ramp wall
    if s.lm.ours:
        slots = [tuple(p) for p in s.lm.ours.get("wall_depots", [])]
        if s.lm.ours.get("wall_rax"):
            slots.append(tuple(s.lm.ours["wall_rax"]))
        on = sum(1 for p in slots
                 if any(b["xy"] and dist(b["xy"], p) <= 1.6 for b in st))
        if slots and on == 0:
            near = sum(1 for b in st if b["xy"] and s.lm.our_ramp
                       and dist(b["xy"], s.lm.our_ramp) <= 6)
            out.append(f"Main ramp left open: none of the {len(slots)} "
                       f"standard wall slots at the top of our ramp was "
                       f"used ({near} building(s) within 6 tiles of the "
                       f"ramp top).")
        elif slots:
            out.append(f"Main ramp wall: {on} of {len(slots)} standard wall "
                       f"slots at the top of our ramp were built on.")
    # 6 losses
    lost = [b for b in st if b["t_died"] is not None]
    if lost:
        c = Counter(pretty(b["name"]) for b in lost)
        out.append(f"{len(lost)} of our {len(st)} buildings were destroyed "
                   f"(first at {mmss(min(b['t_died'] for b in lost))}): "
                   f"{comp_text(c, 6)}.")
    # 7 production count vs bases at 6:00
    for t_ref in (360.0,):
        if s.T > t_ref and s.rp is not None:
            prod = sum(1 for b in st if b["name"] in ("Barracks", "Factory",
                                                       "Starport")
                       and b["t_done"] and b["t_done"] <= t_ref
                       and (b["t_died"] is None or b["t_died"] > t_ref))
            rax = sum(1 for b in st if b["name"] == "Barracks"
                      and b["t_done"] and b["t_done"] <= t_ref
                      and (b["t_died"] is None or b["t_died"] > t_ref))
            sn = snap_at(s, t_ref)
            if sn:
                out.append(f"At 6:00: {rax} Barracks, {prod} production "
                           f"buildings in all, {B(s, t_ref)} bases, "
                           f"{sn['workers']} workers, bank {sn['min']} "
                           f"minerals / {sn['gas']} gas.")
    return out


# ── reading of one fight ──────────────────────────────────────────────

def fight_context(s, f) -> dict:
    """Numbers about one fight used by its page and by the lessons."""
    if getattr(f, "_ctx", None) is not None:
        return f._ctx
    c = dict()
    c["where"] = s.lm.where(f.xy, f.t0)
    c["side"] = s.lm.side(f.xy, f.t0)
    c["strategy"] = s.strategy_at(f.t0)
    c["attacking"] = any(a <= f.t0 + 2 and f.t0 <= b + 20
                         for a, b, _ in attacking_spans(s))
    c["tracked"] = len(f.our_tags())
    c["vis"], c["vis_high"], c["vis_comp"] = f.max_vis()
    c["pred"] = f.pred()
    c["fire"] = f.firing_median()
    c["labels"] = f.label_shares()
    c["dmg_dealt"], c["dmg_taken"] = f.dmg(s.rp)
    c["guard"] = [e for e in s.g.by.get("cliff_guard", [])
                  if f.t0 - 6 <= e["t"] <= f.t1 + 2]
    c["recall"] = [e for e in s.g.by.get("attack_recall", [])
                   if f.t0 - 2 <= e["t"] <= f.t1 + 12]
    if s.rp is not None:
        t_in = f.td0 - 1
        c["enemy_true"] = s.rp.army_at(2, t_in)
        c["enemy_true_v"] = s.rp.army_value_at(2, t_in)
        c["our_true"] = s.rp.army_at(1, t_in)
        c["our_true_v"] = s.rp.army_value_at(1, t_in)
    c.update(s.fight_motion(f))
    c["focus"] = f.focus(s.rp)
    tank = sieged = 0
    for st in f.states:
        for u in st["us"]:
            if u[1].upper().startswith("SIEGETANK"):
                tank += 1
                sieged += u[1].upper() == "SIEGETANKSIEGED"
    c["tank_samples"], c["tank_sieged"] = tank, sieged
    c["killers"] = f.killers(1)
    c["tank_kills"] = c["killers"].get("SiegeTank", 0)
    # coverage of the bot's record, and the micro classes
    c["cov"] = f.coverage(s.rp)
    c["cov_ok"] = c["tracked"] > 0 and c["cov"]["share"] >= 0.7
    m = f.micro(s.rp)
    c["m"] = m
    c["micro_ok"] = bool(m and m.get("us_ws", 0) >= 15
                         and m["n_them"] >= max(3, 0.15 * c["tracked"]))
    c["micro_ok"] = bool(c["micro_ok"] and m and m.get("base", 0) >= 12)
    c["inr_fire"] = m["inr_fire"] if (m and c["micro_ok"]) else None
    c["inr"] = m["in_range"] if (m and c["micro_ok"]) else None
    c["st"] = m["st"] if (m and c["micro_ok"]) else None
    if m and m.get("st"):
        for k_, name_ in (("hold", "hold_share"), ("approach",
                          "approach_share"), ("retreat", "retreat_share"),
                          ("idle", "idle_share")):
            m[name_] = m["st"][k_]
    c["headline_ok"] = c["cov_ok"] and c["micro_ok"]
    f._ctx = c
    return c


def coverage_note(c: dict) -> str:
    cv = c["cov"]
    if cv["tracked"] >= cv["army_start"]:
        return (f"the bot's battle record followed all {cv['tracked']} of "
                f"our army units that fought (including any produced "
                f"during the fight) and {cv['dead_tracked']} of the "
                f"{cv['dead']} that died")
    return (f"the bot's battle record followed {cv['tracked']} of our "
            f"{cv['army']} army units and {cv['dead_tracked']} of the "
            f"{cv['dead']} that died")


STATE_NAME = {
    "fire_in": "in range, firing",
    "hold": "in range, weapon ready, not firing",
    "fire_out": "firing at a target the record does not track",
    "approach": "no enemy in range, closing",
    "retreat": "no enemy in range, moving away",
    "idle": "no enemy in range, standing",
}


def micro_phrase(c: dict) -> str:
    """Where the tracked unit-time went: six states that sum to 100%."""
    m = c.get("m")
    if not m or not m.get("st") or not c["micro_ok"]:
        n = (m or {}).get("n_them", 0)
        return (f"not measurable: the record tracked {n} enemy "
                f"{'unit' if n == 1 else 'units'} for {c['tracked']} of "
                f"ours, too few to say who was in range")
    st = m["st"]
    return (f"of the {m['base']} unit-samples (one unit at one ~1.5 s "
            f"sample) of our tracked units: "
            + "; ".join(f"{STATE_NAME[k]} {st[k]:.0%}" for k in sd.STATES)
            + f" (sum 100%). In range in all: {m['in_range']:.0%}"
            + (f", firing {m['inr_fire']:.0%} of that"
               if m["inr_fire"] is not None else "") + ".")


def fight_bottom_line(s, f, c: dict) -> str:
    """One sentence: what kind of fight this was. Percentages from the
    bot's record are only used when it covers 70%+ of our army."""
    lu = f.n_lost(1, "army") + f.n_lost(1, "worker")
    m = c.get("m") or {}
    ok = c["headline_ok"]
    pre = ""
    if c["tracked"] and not c["cov_ok"]:
        pre = ("(" + coverage_note(c) + ", so its percentages are not a "
               "measure of the whole army) ")
    charge = [e for e in c["guard"] if e.get("mode") == "charge"]
    pull = [e for e in c["guard"] if e.get("mode") == "pullout"]
    tot_k = sum(c["killers"].values()) or 1
    ov, tv = c.get("our_true_v"), c.get("enemy_true_v")
    if pull:
        e = pull[0]
        return pre + (
            f"the cliff guard pulled the army out after seeing {e['vis']} "
            f"enemies, {e['high']} of them on higher ground: it turned for "
            f"home"
            + (f" ({pct(m.get('retreat_share'))} of unit-time walking away)"
               if ok else "")
            + f", lost {lu} unit(s), and the attack was cancelled.")
    if f.kind == "skirmish":
        return (f"a small skirmish: {lu} of ours and {f.n_lost(2)} of "
                f"theirs died.")
    if f.kind == "raid":
        if f.value_lost(1) > f.value_lost(2):
            return (f"the enemy was killing workers and buildings with "
                    f"almost nothing of ours there to stop it "
                    f"({c['tracked']} of our army units appear in the "
                    f"bot's record of it).")
        return ("our army was taking the enemy's base apart; little "
                "fought back.")
    if charge and f.result == "lost":
        e = charge[0]
        d = dist(e["xy"], s.lm.enemy_main) if s.lm.enemy_main else 0
        return pre + (
            f"from {mmss(e['t'])} for 10 s every unit below the enemy "
            f"plateau was ordered to MOVE (not attack) to the enemy main, "
            f"{d:.0f} tiles away, through the enemy army"
            + (f"; of our tracked units' time, {c['st']['fire_in']:.0%} "
               f"was in range and firing, {c['st']['hold']:.0%} in range "
               f"but not firing, and "
               f"{c['st']['approach'] + c['st']['retreat']:.0%} walking "
               f"with no enemy in range" if ok and c.get("st") else "")
            + f". {lu} of ours died for {f.n_lost(2)} of theirs.")
    top_k = c["killers"].most_common(1)
    if c["tank_kills"] >= 0.5 * tot_k and lu >= 8 and f.result != "won":
        tk = ""
        if c["tank_samples"]:
            tk = (f" Our own tracked tanks were in siege mode in "
                  f"{c['tank_sieged'] / c['tank_samples']:.0%} of their "
                  f"samples.")
        return pre + (
            f"we walked into sieged tanks: {c['tank_kills']} of our "
            f"{tot_k} dead were killed by Siege Tanks"
            + (f", with {c['vis_high']} of {c['vis']} visible enemies on "
               f"higher ground" if c["vis"] and c["vis_high"] * 2
               >= c["vis"] else "")
            + (f"; our tracked units had an enemy in range only "
               f"{pct(c['inr'])} of the time" if ok else "") + "." + tk)
    if top_k and top_k[0][0] in SPLASH and top_k[0][1] >= 0.5 * tot_k \
            and lu >= 6 and f.result != "won":
        kn, kc = top_k[0]
        seen_types = set(f.their_tags().values())
        for x in f.ticks:
            seen_types.update(canon(k) for k in (x.get("vis_comp") or {}))
        sp = [x["us_spread"] for x in f.ticks if x.get("us_spread")
              is not None and sum(x["us_alive"].values()) >= 4]
        return pre + (
            f"{kc} of our {tot_k} dead were killed by {pretty(kn)}s, an "
            f"area-damage unit that punishes units standing together"
            + (f" (our group's spread was about {sum(sp) / len(sp):.1f} "
               f"tiles)" if sp else "")
            + ("; the bot's battle record never listed a "
               f"{pretty(kn)} among the enemies it saw"
               if kn not in seen_types else "")
            + (f". With an enemy in range our units did fire "
               f"({c['inr_fire']:.0%} of that time)."
               if ok and c["inr_fire"] is not None else "."))
    if f.result == "lost":
        if ok and m.get("hold_share", 0) and m["hold_share"] >= 0.25:
            return pre + (
                f"our units stood in range with weapons ready and did not "
                f"fire for {m['hold_share']:.0%} of the unit-time (firing "
                f"{pct(c['inr_fire'])} of the time in range).")
        if ok and c["inr"] is not None and c["inr"] < 0.4:
            return pre + (
                f"our units were out of range for most of it (in range "
                f"{c['inr']:.0%} of the time) while the enemy was "
                f"shooting; they spent {pct(m.get('approach_share'))} of "
                f"the time walking in and {pct(m.get('idle_share'))} "
                f"standing.")
        if ov and tv and tv > 1.25 * ov:
            return pre + (
                f"the enemy army was simply the bigger one (value "
                f"{tv:,.0f} against {ov:,.0f})"
                + (f"; with an enemy in range our units fired "
                   f"{c['inr_fire']:.0%} of the time"
                   if ok and c["inr_fire"] is not None else "") + ".")
        return pre + "a lost trade" + (
            f" (army value {ov:,.0f} against {tv:,.0f} going in)."
            if ov and tv else ".")
    word = "won" if f.result == "won" else "an even trade"
    size = f" with {size_word(ov, tv)}" if ov and tv else ""
    fac = fight_factors(s, f, c)
    return pre + word + size + (
        ". What tipped it: " + "; ".join(fac[:4]) + "." if fac else
        ". The data shows no single reason beyond the numbers.")


CANT_HIT_GROUND = {"VikingFighter", "Corruptor", "Phoenix", "Medivac",
                   "Raven", "Overseer", "Observer", "WarpPrism"}


def size_word(ov, tv) -> str:
    """One wording for the same two numbers everywhere."""
    r = ov / max(tv, 1.0)
    w = ("a much bigger army" if r >= 1.4 else
         "a somewhat bigger army" if r >= 1.15 else
         "an army of about the same value" if r >= 0.87 else
         "the smaller army")
    return f"{w} (value {ov:,.0f} against {tv:,.0f} going in)"


def fight_factors(s, f, c: dict) -> List[str]:
    """Measurable reasons a fight went our way, most telling first."""
    out: List[str] = []
    tv = c.get("enemy_true_v") or 0
    et = c.get("enemy_true") or {}
    if tv:
        cant = {k: v for k, v in et.items() if k in CANT_HIT_GROUND}
        cv = sum(sd.value(k) * v for k, v in cant.items())
        if cv >= 0.15 * tv:
            out.append(f"{cv / tv:.0%} of the enemy army's value "
                       f"({comp_text(cant, 3)}) cannot shoot ground units")
    k2 = f.killers(2)
    tot2 = sum(k2.values())
    if tot2 >= 5 and k2.get("SiegeTank", 0) >= 0.2 * tot2:
        out.append(f"our Siege Tanks made {k2['SiegeTank']} of the {tot2} "
                   f"kills"
                   + (f" (sieged in "
                      f"{c['tank_sieged'] / c['tank_samples']:.0%} of "
                      f"their tracked samples)" if c["tank_samples"]
                      else ""))
    if s.rp is not None and c["side"] == "home":
        new = sum(1 for u in s.rp.units.values()
                  if u.pid == 1 and u.kind == "army" and u.done is not None
                  and f.t0 <= u.done <= f.t1 and u.name0 not in sd.SKIP)
        out.append("it was fought at our base, where each new unit joins "
                   "at once"
                   + (f" ({new} of ours finished during the fight)"
                      if new >= 2 else "")
                   + " and the enemy's reinforcements are a map away")
    if c["tracked"] and not c["cov_ok"] and f.result == "won":
        cv_ = c["cov"]
        out.append(f"most of our army joined after the bot's record "
                   f"opened ({cv_['tracked']} of {cv_['army']} units are "
                   f"in it), so the enemy met our units a few at a time "
                   f"but the whole army in the end")
    ou = [n for t, n in our_upgrades(s) if t <= f.t0]
    eu = [n for t, n in their_upgrades(s) if t <= f.t0]
    if "Stimpack" in ou and "Stimpack" not in eu and s.race == "Terran":
        out.append("we had Stimpack researched and the enemy did not")
    elif "Stimpack" in eu and "Stimpack" not in ou:
        out.append("the enemy had Stimpack researched and we did not")
    elif len(ou) - len(eu) >= 2:
        out.append(f"we had {len(ou)} upgrades finished against "
                   f"{len(eu)}")
    if k2.get("SCV", 0) >= 2:
        out.append(f"SCVs made {k2['SCV']} of the kills")
    if c["vis"] >= 6 and c["vis_high"] * 2 >= c["vis"]:
        out.append(f"(against us) up to {c['vis_high']} of the "
                   f"{c['vis']} visible enemies stood on higher ground")
    if tot2 >= 5:
        kn, kc = k2.most_common(1)[0]
        if kn != "SiegeTank":
            out.append(f"{pretty(kn)}s made {kc} of the {tot2} kills")
    return out


def fight_sequence(s, f, c: dict) -> str:
    """The fight cut into two to four stretches, each with its numbers."""
    m = c.get("m")
    if not m or f.t1 - f.t0 < 8:
        return ""
    cuts = sorted({e["t"] for e in c["guard"] + c["recall"]
                   if f.t0 + 2 < e["t"] < f.t1 - 2})
    names = {}
    for e in c["guard"]:
        names[e["t"]] = ("after the cliff-guard "
                         + ("MOVE order" if e.get("mode") == "charge"
                            else "pull-out"))
    for e in c["recall"]:
        names[e["t"]] = "after the recall"
    if cuts:
        edges = [f.t0] + cuts + [f.t1 + 0.1]
        labels = ["before it"] + [names[t] for t in cuts]
    else:
        n = 3 if f.t1 - f.t0 >= 18 else 2
        edges = [f.t0 + (f.t1 - f.t0) * i / n for i in range(n)] + [f.t1 + 0.1]
        labels = (["opening", "middle", "end"] if n == 3
                  else ["first half", "second half"])
    parts = []
    for (a, b), lab in zip(zip(edges, edges[1:]), labels):
        rows = [r for r in m["rows"] if a <= r["t"] < b]
        nw = sum(r["cls"].get(k, 0) for r in rows for k in sd.STATES)
        fi = sum(r["cls"].get("fire_in", 0) for r in rows)
        ho = sum(r["cls"].get("hold", 0) for r in rows)
        inr = fi + ho
        dealt = sum(r["dealt"] for r in rows)
        taken = sum(r["taken"] for r in rows)
        lu = sum(1 for u in f.deaths if u.pid == 1 and u.kind != "structure"
                 and a <= u.died < b)
        lt = sum(1 for u in f.deaths if u.pid == 2 and u.kind != "structure"
                 and a <= u.died < b)
        vis = max((x.get("vis", 0) for x in f.ticks if a <= x["t"] < b),
                  default=0)
        if not rows and not lu and not lt:
            continue
        mic = ""
        if nw and c["micro_ok"]:
            mic = (f"in range {inr / nw:.0%} of {nw} unit-samples"
                   + (f" (firing {fi / (fi + ho):.0%} of that)"
                      if fi + ho >= 3 else "") + ", ")
        dm = (f"damage {dealt:,.0f} dealt / {taken:,.0f} taken"
              if c["micro_ok"] else f"damage taken {taken:,.0f}")
        parts.append(
            f"{mmss(a)}-{mmss(min(b, f.t1))} ({lab}): {mic}up to {vis} "
            f"enemies visible, {dm}, {lu} of ours and {lt} of theirs died")
    if len(parts) < 2:
        return ""
    return "Sequence: " + "; ".join(parts) + "."


def fight_reading(s, f, c: Optional[dict] = None) -> List[str]:
    """A few plain sentences on how the fight went."""
    c = c or fight_context(s, f)
    out: List[str] = []
    lu, lt = f.n_lost(1, None), f.n_lost(2, None)
    vu, vt = f.value_lost(1), f.value_lost(2)
    ctx = {"home": "a defence at home", "enemy": "an attack on the enemy's "
           "ground", "mid": "a meeting in the middle of the map"}[c["side"]]
    atk = ("our attack was under way" if c["attacking"] else
           "no attack of ours was under way")
    out.append(
        f"{f.kind.capitalize()} {f.no} was {ctx}, {c['where']}, "
        f"{mmss(f.t0)}-{mmss(f.t1)} ({f.dur:.0f} s); strategy "
        f"{c['strategy']}, {atk}. Result: we lost {lu} ("
        f"{comp_text(f.lost(1, None), 4)}; value {vu:,}) and the enemy lost "
        f"{lt} ({comp_text(f.lost(2, None), 4)}; value {vt:,}).")
    bits = []
    if c.get("enemy_true") is not None:
        bits.append(f"going in (replay) our whole army was "
                    f"{sum(c['our_true'].values())} units worth "
                    f"{c['our_true_v']:,.0f} "
                    f"({comp_text(c['our_true'], 4)}), the enemy's "
                    f"{sum(c['enemy_true'].values())} worth "
                    f"{c['enemy_true_v']:,.0f} "
                    f"({comp_text(c['enemy_true'], 4)})")
    if c["tracked"]:
        bits.append(coverage_note(c) + (
            "" if c["cov_ok"] else
            " - the record only holds units that were there when it "
            "opened, so the micro numbers below describe those few"))
    if bits:
        out.append("Forces: " + "; ".join(bits) + ".")
    if f.states:
        lab = c["labels"]
        tot = sum(lab.values()) or 1
        labs = ", ".join(f"{LABEL_SHORT.get(k, k)} {v / tot:.0%}"
                         for k, v in lab.most_common(4))
        sp = sorted(x["us_spread"] for x in f.ticks
                    if x.get("us_spread") is not None
                    and sum(x["us_alive"].values()) >= 4)
        dmg = (f"{c['dmg_dealt']:,} dealt, {c['dmg_taken']:,} taken"
               if c["micro_ok"] else
               f"dealt n/a (too few tracked enemies), {c['dmg_taken']:,} "
               f"taken")
        out.append(f"Micro, tracked units only - {micro_phrase(c)} Order "
                   f"source in the log: {labs}. Damage measured on tracked "
                   f"units: {dmg}."
                   + (f" Median spread of our group: "
                      f"{sp[len(sp) // 2]:.1f} tiles." if sp else ""))
        seq = fight_sequence(s, f, c)
        if seq:
            out.append(seq)
    else:
        out.append("Micro: the bot's log has no battle rows for this "
                   "fight (no army unit of ours was engaged when it "
                   "happened), so only the replay's deaths are known.")
    for e in c["guard"]:
        if e.get("mode") == "charge":
            out.append(
                f"Cliff guard, {mmss(e['t'])}-{mmss(e['t'] + 10)} (shaded "
                f"in the charts): 'charge' mode orders every army unit "
                f"standing below the enemy plateau to MOVE, not "
                f"attack-move, to the enemy main and repeats that order "
                f"every step for 10 s. A moving unit does not shoot. The "
                f"order-source label in chart D still reads 'controller: "
                f"attack' because the log label is not updated by the "
                f"guard. It fired here because {e['high']} of {e['vis']} "
                f"enemies within 12 tiles of the units being hit were on "
                f"higher ground at that instant (charts and tables give "
                f"the peak over the whole fight, within 14 tiles of the "
                f"army's centre) and the bot's own count put our army at "
                f"{e['us'] / max(e['them'], 1):.1f}x the enemy it knew "
                f"(charge needs 1.5x).")
        else:
            out.append(f"At {mmss(e['t'])} the cliff guard PULLED the army "
                       f"OUT (every unit ordered home with a MOVE order, "
                       f"attack cancelled).")
    for e in c["recall"]:
        out.append(f"At {mmss(e['t'])} the attack was called off with "
                   f"{e['army']} of {e['launched']} units left (bot's "
                   f"count).")
    p = c["pred"]
    if p is not None and sum(p["us"].values()) >= 3:
        n_seen = sum(p["them"].values())
        out.append(
            f"Logged prediction: when its record opened the bot saw "
            f"{n_seen} enemy unit(s) ({comp_text(p['them'], 3)}) and its "
            f"evaluator wrote {p['pred_verdict']} (win chance "
            f"{p['pred_win_p']:.0%})"
            + (f"; up to {c['vis']} enemies were visible later, "
               f"{c['vis_high']} on higher ground" if c["vis"] else "")
            + f". Actual: {f.result.upper()}. This verdict is written to "
            f"the log only; nothing in the bot acts on it.")
    ou = {n: t for t, n in our_upgrades(s) if t <= f.t0}
    eu = {n: t for t, n in their_upgrades(s) if t <= f.t0}
    if ou or eu:
        out.append("Upgrades finished before the fight - ours: "
                   + (", ".join(sorted(ou, key=ou.get)[:6]) or "none")
                   + "; enemy: "
                   + (", ".join(sorted(eu, key=eu.get)[:6]) or "none")
                   + ". Whether Stimpack was actually used is not in the "
                   "log.")
    k, k2 = c["killers"], f.killers(2)
    bits = []
    if sum(k.values()) >= 3:
        bits.append("What killed our units: " + comp_text(k, 5) + ".")
    if sum(k2.values()) >= 3:
        bits.append("What killed theirs: " + comp_text(k2, 5) + ".")
    if c.get("net_move") is not None and c["net_move"] >= 4:
        bits.append(f"The centre of our tracked units moved "
                    f"{c['net_move']:.0f} tiles during the fight.")
    if bits:
        out.append(" ".join(bits))
    return out


# ── why the game was won or lost ──────────────────────────────────────


def decisive_fight(s):
    """The battle that turned the game.

    Win: the battle with the largest net army value in our favour.
    Loss: the first battle we lost (300+ of army value) after our last
    sizeable won battle, i.e. the one we never recovered from. A game
    stopped by the clock has no such battle; its costliest one is
    returned so the charts can still point at it."""
    battles = [f for f in s.fights if f.kind == "battle"]
    if not battles:
        return None

    def net_army(f):
        return f.value_lost(2, "army") - f.value_lost(1, "army")
    if s.win:
        # the first battle, after our last real defeat, that destroyed a
        # third or more of the enemy's army
        last_lost = max((f.t0 for f in battles if f.result == "lost"
                         and f.value_lost(1, "army") >= 800), default=-1.0)
        for f in battles:
            if f.t0 <= last_lost or f.result != "won":
                continue
            lost = f.value_lost(2, "army")
            before = (s.rp.army_value_at(2, f.t0) if s.rp is not None
                      else 0.0)
            if lost >= 600 and lost >= 0.3 * max(before, 1.0):
                return f
        best = max(battles, key=net_army)
        return best if net_army(best) > 0 else None
    if s.T >= 1195:
        best = min(battles, key=net_army)
        return best if net_army(best) < 0 else None
    last_won = max((f.t0 for f in battles
                    if f.result == "won" and f.size >= 800), default=-1.0)
    cands = [f for f in battles if f.result == "lost" and f.t0 > last_won
             and f.value_lost(1, "army") >= 300]
    if cands:
        return cands[0]
    best = min(battles, key=net_army)
    return best if net_army(best) < 0 else None


def story_brief(s) -> str:
    """Six sentences: the whole game."""
    g = s.g
    es = end_state(s)
    out = []
    plans = [e["plan"] for e in g.by.get("plan_change", [])]
    ccs = [b for b in s.structs if b["name"] in sd.TOWNHALLS]
    new_ccs = [b for b in ccs if not cc_label(s, b)[1]]
    out.append(
        f"The bot (Terran) opened in strategy {s.strategy[0][1] if s.strategy else '?'} "
        f"with matchup plan {plans[0] if plans else 'none'} against "
        f"{s.race}"
        + (f", started its 2nd Command Center at {mmss(ccs[0]['t'])}"
           if ccs else ", never expanded")
        + (f" and its 3rd at {mmss(new_ccs[1]['t'])}"
           if len(new_ccs) > 1 else "")
        + ".")
    fc = s.first_enemy_contact()
    if fc is not None:
        out.append(
            f"The enemy first hit us at {mmss(fc.t0)} "
            f"({s.lm.where(fc.xy, fc.t0)}): we lost "
            f"{comp_text(fc.lost(1, None), 3)}, they lost "
            f"{comp_text(fc.lost(2, None), 3)}.")
    for e in g.by.get("strategy", [])[1:]:
        out.append(f"At {mmss(e['t'])} it switched to {e['to']} "
                   f"('{e.get('why')}').")
    la = g.by.get("attack_launch", [])
    if la:
        sp = attacking_spans(s)
        parts = []
        for (a, b, how), e in zip(sp, la):
            parts.append(f"{mmss(a)} with {e['army']} units ({how}"
                         + (f" at {mmss(b)}" if "still" not in how else "")
                         + ")")
        out.append("It attacked " + ("once: " if len(la) == 1 else
                                     f"{len(la)} times: ") + "; ".join(parts)
                   + ".")
    else:
        out.append("It never launched an attack.")
    df = decisive_fight(s)
    if df is not None:
        lead = ("Its costliest battle was" if es["kind"] == "cap" else
                "The fight that decided the game was")
        out.append(
            f"{lead} {fight_name(df)} at "
            f"{mmss(df.t0)} ({s.lm.where(df.xy, df.t0)}): we lost value "
            f"{df.value_lost(1):,}, the enemy {df.value_lost(2):,}.")
    out.append({
        "win": f"The enemy's last building fell at {mmss(s.T)}.",
        "cap": f"At the 20:00 limit {len(es.get('enemy_structs') or [])} "
               f"enemy buildings were still standing, so the game counts "
               f"as a loss.",
        "eliminated": f"Our last building was destroyed at {mmss(s.T)}.",
        "left": f"The bot left the game at {mmss(s.T)} with "
                f"{es.get('workers')} workers and {es.get('bases')} bases "
                f"still alive.",
        "unknown": f"The game ended at {mmss(s.T)}.",
    }[es["kind"]])
    return " ".join(out)


def why_page(s) -> Tuple[str, List[str]]:
    """(headline cause, evidence bullets)."""
    g = s.g
    es = end_state(s)
    ev: List[str] = []
    df = decisive_fight(s)
    fc = s.first_enemy_contact()
    head = ""
    if es["kind"] == "cap":
        left = es.get("enemy_structs") or []
        pts = Counter()
        for u in left:
            pts[(round(u.x / 8) * 8, round(u.y / 8) * 8)] += 1
        head = (f"LOSS BY THE CLOCK. The bot won the war but did not finish: "
                f"at 20:00 the enemy still had {len(left)} building(s) and "
                f"the game is scored as a loss.")
        ev.extend(cap_evidence(s, left))
    elif es["kind"] in ("eliminated", "left") and df is not None:
        side = s.lm.side(df.xy, df.t0)
        gap = s.T - df.t1
        if side == "home":
            head = (f"LOST AT HOME. The enemy's attack at {mmss(df.t0)} "
                    f"({s.lm.where(df.xy, df.t0)}) destroyed the army "
                    f"(we lost value {df.value_lost(1):,}, they lost "
                    f"{df.value_lost(2):,}) and the bot never had enough "
                    f"units again; the game ended "
                    + (f"{gap:.0f} s later." if gap >= 5 else "with it."))
        else:
            head = (f"LOST THE ARMY AWAY FROM HOME. In {fight_name(df)} at "
                    f"{mmss(df.t0)} ({s.lm.where(df.xy, df.t0)}) we lost "
                    f"value {df.value_lost(1):,} and killed "
                    f"{df.value_lost(2):,}; the game ended {gap:.0f} s "
                    f"after it"
                    + (" when the bot left the game." if es["kind"] == "left"
                       else "."))
    elif es["kind"] == "win" and df is not None:
        lead = ""
        if s.rp is not None:
            t_lead = 0.0
            tt, va = s.rp.value_series(1)
            _, vb = s.rp.value_series(2)
            for t, a, b in zip(tt, va, vb):
                if a <= b:
                    t_lead = t
            lead = (f" From {mmss(t_lead + 10)} to the end our army was "
                    f"always the more valuable one.")
        c = fight_context(s, df)
        t = df.td0 - 1
        ov, tv = c.get("our_true_v") or 0, c.get("enemy_true_v") or 0
        ow = s.rp.workers_at(1, t) if s.rp else "?"
        tw = s.rp.workers_at(2, t) if s.rp else "?"
        ob = sum(1 for t0, _ in s.lm.our_bases if t0 <= t)
        eb = sum(1 for t0, _, d in s.lm.enemy_bases if t0 <= t)
        if ov >= 1.4 * max(tv, 1):
            big = sorted((f for f in s.fights if f.kind == "battle"),
                         key=lambda f: -f.value_lost(2, "army"))[:3]
            big.sort(key=lambda f: f.t0)
            head = (f"WON ON SIZE; NO SINGLE FIGHT DECIDED IT. At "
                    f"{mmss(t)} (replay) the bot had {ow} workers and "
                    f"{ob} bases started against {tw} and {eb}, and an "
                    f"army worth {ov:,.0f} against {tv:,.0f}. The enemy "
                    f"army was then ground down in "
                    + "; ".join(f"fight {f.no} ({mmss(f.t0)}, enemy army "
                                f"value lost {f.value_lost(2, 'army'):,} "
                                f"for {f.value_lost(1, 'army'):,} of ours)"
                                for f in big)
                    + f".{lead} The last enemy building fell at "
                    f"{mmss(s.T)}.")
        else:
            fac = fight_factors(s, df, c)
            head = (f"WON THE DECISIVE FIGHT WITH "
                    f"{size_word(ov, tv).upper().split(' (')[0]}. At "
                    f"{mmss(t)} (replay) the armies were worth {ov:,.0f} "
                    f"(ours) and {tv:,.0f}; workers {ow} against {tw}, "
                    f"bases started {ob} against {eb}. "
                    f"{fight_name(df).capitalize()} ({mmss(df.t0)}, "
                    f"{s.lm.where(df.xy, df.t0)}) then cost the enemy "
                    f"value {df.value_lost(2):,} for {df.value_lost(1):,} "
                    f"of ours"
                    + (". What tipped it: " + "; ".join(fac[:3]) if fac
                       else "") + f".{lead} The last enemy building fell "
                    f"{s.T - df.t1:.0f} s after that fight.")
    else:
        head = f"{'WON' if s.win else 'LOST'} at {mmss(s.T)}."

    # evidence, in order of the story
    if df is not None:
        c = fight_context(s, df)
        if c.get("enemy_true") is not None:
            ev.append(
                f"Going into {fight_name(df)} ({mmss(df.t0)}) the replay "
                f"shows our army worth {c['our_true_v']:,.0f} "
                f"({sum(c['our_true'].values())} units) against "
                f"{c['enemy_true_v']:,.0f} "
                f"({sum(c['enemy_true'].values())} units). "
                + (coverage_note(c).capitalize() + "." if c["tracked"]
                   else ""))
        bl = fight_bottom_line(s, df, c)
        if bl:
            ev.append(f"What kind of fight it was ({fight_name(df)}): {bl}")
        for e in c["guard"]:
            if e.get("mode") == "charge":
                ev.append(
                    f"During that fight the cliff guard ordered a 'charge' "
                    f"at {mmss(e['t'])}: a plain MOVE order toward the "
                    f"enemy main, issued "
                    f"{dist(e['xy'], s.lm.enemy_ramp):.0f} tiles from the "
                    f"enemy ramp, repeated for 10 s. A moving unit does "
                    f"not shoot"
                    + (f" (in the record our units had an enemy in range "
                       f"{pct(c['inr'])} of the time)" if c["headline_ok"]
                       else "")
                    + f". We lost {df.n_lost(1)} army units in that "
                    f"fight.")
    if fc is not None and (df is None or fc.no != df.no) and not s.win \
            and fc.result == "lost":
        ev.append(f"First enemy contact at home was {fight_name(fc)} at "
                  f"{mmss(fc.t0)}: we lost {comp_text(fc.lost(1, None), 3)} "
                  f"(value {fc.value_lost(1):,}), they lost "
                  f"{comp_text(fc.lost(2, None), 3)} (value "
                  f"{fc.value_lost(2):,}).")
    # preparation before the first contact (for home losses)
    if fc is not None and s.rp is not None and fc.result == "lost" \
            and s.lm.side(fc.xy, fc.t0) == "home":
        t = fc.td0 - 1
        st = [b for b in s.structs if b["t"] <= t]
        tech = [b for b in st if b["name"] in sd.TECH_STRUCTS
                or b["name"] in ("EngineeringBay", "Armory")]
        rax = sum(1 for b in st if b["name"] == "Barracks"
                  and b["t_done"] and b["t_done"] <= t)
        ccs = sum(1 for b in st if b["name"] in sd.TOWNHALLS)
        if tech:
            ev.append(
                f"Preparation: at {mmss(t)} (replay, the second before "
                f"the first death) the bot had {rax} finished Barracks "
                f"and an army worth "
                f"{s.rp.army_value_at(1, t):,.0f}; it had spent "
                f"{sum(sd.value(b['name']) for b in tech):,} on tech "
                f"buildings ({comp_text(Counter(b['name'] for b in tech), 5)})"
                + (f" and {400 * ccs:,} on {ccs} extra Command Center(s)"
                   if ccs else "")
                + f". The enemy army was worth "
                f"{s.rp.army_value_at(2, t):,.0f}.")
    # launches on an underestimate
    for k, e in enumerate(g.by.get("attack_launch", [])):
        if s.rp is None:
            break
        st = state_at(s, e["t"])
        seen = st["world"].get("enemy_army_seen") if st else None
        true_n = sum(s.rp.army_at(2, e["t"]).values())
        ours_v = s.rp.army_value_at(1, e["t"])
        their_v = s.rp.army_value_at(2, e["t"])
        if seen is not None and their_v > 0 and (
                true_n >= 1.5 * max(seen, 1) or ours_v < 1.3 * their_v):
            ev.append(
                f"Attack {k + 1} ({mmss(e['t'])}) was launched on a "
                f"strength ratio of {e['ratio']:.2f} computed from {seen} "
                f"enemy combat units ever seen; the replay shows "
                f"{true_n} enemy army units alive then. In value it was "
                f"{ours_v:,.0f} against {their_v:,.0f} "
                f"({ours_v / their_v:.2f} : 1).")
    # economy
    sc = g.score or {}
    if sc:
        us, th = sc.get("us", {}), sc.get("them", {})
        ev.append(
            f"Economy over the whole game: we collected "
            f"{us.get('resources_collected', 0):,} resources, the enemy "
            f"{th.get('resources_collected', 0):,}; average unspent bank "
            f"{us.get('avg_unspent_resources', 0):,.0f} (ours) vs "
            f"{th.get('avg_unspent_resources', 0):,.0f}.")
    w6 = W(s, 360)
    if w6 is not None and s.T >= 360:
        ew = s.rp.workers_at(2, 360) if s.rp is not None else None
        ev.append(f"Workers at 6:00: {w6} (expert median 44"
                  + (f", this enemy {ew}" if ew is not None else "") + ").")
    if es["kind"] == "left":
        ev.append(
            f"How it ended: the bot left the game at {mmss(s.T)} with "
            f"{es['structs']} buildings, {es['bases']} bases, "
            f"{es['workers']} workers, {es['army']} army units and "
            f"{es['bank'][0]} minerals / {es['bank'][1]} gas in the bank. "
            + left_reason(s))
    if s.win and fc is not None and fc.result != "lost" \
            and (df is None or fc.no != df.no):
        ev.append(f"The enemy's first attack on our bases ({fight_name(fc)}, "
                  f"{mmss(fc.t0)}, {s.lm.where(fc.xy, fc.t0)}) was held: we "
                  f"lost {comp_text(fc.lost(1, None), 3)} (value "
                  f"{fc.value_lost(1):,}), they lost "
                  f"{comp_text(fc.lost(2, None), 3)} (value "
                  f"{fc.value_lost(2):,}).")
    if s.win and s.rp is not None:
        ob = len(s.lm.our_bases)
        eb = len(s.lm.enemy_bases)
        ev.append(f"Bases taken over the game: ours {ob}, the enemy's {eb}. "
                  f"Workers at the decisive fight: ours "
                  f"{s.rp.workers_at(1, df.t0) if df else '?'}, enemy "
                  f"{s.rp.workers_at(2, df.t0) if df else '?'}.")
    if s.win:
        tot_u = sum(f.value_lost(1) for f in s.fights)
        tot_t = sum(f.value_lost(2) for f in s.fights)
        ev.append(f"Over all fights we lost value {tot_u:,} and destroyed "
                  f"{tot_t:,}.")
        bad = [f for f in s.fights if f.kind == "battle"
               and f.result == "lost" and f.value_lost(1) >= 800]
        for f in bad[:2]:
            ev.append(f"It was not clean: {fight_name(f)} at {mmss(f.t0)} "
                      f"({s.lm.where(f.xy, f.t0)}) cost value "
                      f"{f.value_lost(1):,} for {f.value_lost(2):,}.")
    return head, ev


def cap_evidence(s, left) -> List[str]:
    ev = []
    if not left or s.rp is None:
        return ev
    groups: List[List] = []
    for u in left:
        for grp in groups:
            if dist((u.x, u.y), (grp[0].x, grp[0].y)) <= 16:
                grp.append(u)
                break
        else:
            groups.append([u])
    for grp in groups:
        cx = sum(u.x for u in grp) / len(grp)
        cy = sum(u.y for u in grp) / len(grp)
        t_first = min(u.t0 for u in grp)
        c = Counter(pretty(u.name0) for u in grp)
        cmds = [dist((x, y), (cx, cy)) for t, x, y in s.rp.commands
                if t >= t_first]
        near_cmd = min(cmds) if cmds else None
        scans = [dist(e["xy"], (cx, cy)) for e in s.g.by.get("scan", [])
                 if e.get("xy")]
        fights_near = [f for f in s.fights if dist(f.xy, (cx, cy)) <= 18
                       and f.t0 >= t_first]
        ev.append(
            f"Still standing at 20:00: {comp_text(c, 6)} around "
            f"({cx:.0f}, {cy:.0f}), {s.lm.where((cx, cy), s.T)}; the "
            f"first of them was started at {mmss(t_first)}. "
            + (f"After that time no order of the bot targeted a point "
               f"closer than {near_cmd:.0f} tiles to it"
               if near_cmd is not None and near_cmd > 12 else
               f"The bot did issue orders within {near_cmd:.0f} tiles of it"
               if near_cmd is not None else "")
            + (f"; its nearest scanner sweep was {min(scans):.0f} tiles "
               f"away" if scans else "; no scan went near it")
            + (f"; {len(fights_near)} fight(s) happened within 18 tiles."
               if fights_near else "; no fight happened within 18 tiles."))
    # how long it had
    ap = [e for e in s.g.by.get("approach", []) if e.get("state") == "assault"]
    em = s.lm.enemy_main
    main_dead = None
    for f in s.fights:
        if em and dist(f.xy, em) <= 16 and f.value_lost(2, "structure") >= 1000:
            main_dead = f.t1
    if ap:
        ev.append(f"The army began its assault up the enemy ramp at "
                  f"{mmss(ap[-1]['t'])}"
                  + (f", the main was razed by about {mmss(main_dead)}"
                     if main_dead else "")
                  + f", leaving {s.T - (main_dead or ap[-1]['t']):.0f} s to "
                  f"find the rest.")
    # where the army was sent while it searched
    t_from = max(main_dead or 0, s.T - 300)
    grid = Counter()
    for t, x, y in s.rp.commands:
        if t >= t_from:
            p = (round(x / 6) * 6, round(y / 6) * 6)
            o = s.lm.nearest_own_base(p, t)
            if o and o[0] <= 25:
                continue            # rally points and building orders
            grid[p] += 1
    if grid:
        top = grid.most_common(5)
        ev.append(f"From {mmss(t_from)} to the end the bot's point orders "
                  f"away from our own bases went most often to: "
                  + "; ".join(f"({p[0]}, {p[1]}) {s.lm.where(p, t_from)} "
                              f"x{n}" for p, n in top) + ".")
    maxed = [x["t"] for x in s.g.snaps if x["supply"][0] >= 190]
    if maxed:
        last = s.g.snaps[-1]
        ev.append(f"Supply was 190+ from {mmss(maxed[0])} "
                  f"({len(maxed)} snapshots); at the end it was "
                  f"{last['supply'][0]}/{last['supply'][1]} with "
                  f"{last['min']:,} minerals and {last['gas']:,} gas "
                  f"unspent: one large army, nothing left to build, and "
                  f"all of it moving as a single group.")
    hunts = [e for e in s.g.by.get("scan", []) if e.get("why") == "hunt"]
    if hunts:
        ev.append("Hunt scans went to: " + "; ".join(
            f"({e['xy'][0]:.0f}, {e['xy'][1]:.0f}) at {mmss(e['t'])}"
            for e in hunts) + ".")
    known = s.g.by.get("enemy_expand", [])
    ths = s.rp.townhalls(2)
    ev.append(f"The enemy took {len(s.lm.enemy_bases)} bases over the game "
              f"({len(ths)} town halls counting rebuilt ones; replay); "
              f"the bot's log records seeing only {len(known)} "
              f"expansion(s) (natural / third). It keeps no list of enemy "
              f"bases beyond the third.")
    av_u = s.rp.army_value_at(1, s.T - 5)
    av_t = s.rp.army_value_at(2, s.T - 5)
    ev.append(f"At the end our army was worth {av_u:,.0f}, the enemy's "
              f"{av_t:,.0f}; we had {B(s, s.T)} bases.")
    return ev


# ── what the bot should do differently ────────────────────────────────

def resign_inputs(s) -> str:
    """The two sides of the resign rule at the moment the bot left, in
    the bot's own unit weights x 50 (bounds: the log keeps only the six
    largest enemy counts; the replay caps what can have been seen)."""
    if s.rp is None or not s.g.snaps:
        return ""
    ours = sum(BOT_WEIGHT.get(k, 1) * v
               for k, v in s.rp.army_at(1, s.T - 1).items()) * 50
    listed = (s.g.snaps[-1].get("enemy") or {}).get("units") or {}
    lo = sum(BOT_WEIGHT.get(canon(k), 0) * v for k, v in listed.items()) * 50
    peak = Counter()
    for c in s.rp.comp[2]:
        for k, v in c.items():
            peak[k] = max(peak[k], v)
    hi = sum(BOT_WEIGHT.get(k, 1) * v for k, v in peak.items()) * 50
    return (f"Its inputs when it left, in the bot's own unit weights: our "
            f"army {ours:,.0f}; the enemy list between {lo:,.0f} (the six "
            f"unit types the log shows) and {hi:,.0f} (every enemy unit "
            f"type at its largest count in the replay); so the gap was "
            f"between {lo - ours:,.0f} and {hi - ours:,.0f} against the "
            f"2,000 the rule needs.")


def lessons(s) -> List[dict]:
    """Observations with this game's numbers and a concrete change:
    dict(key, title, obs, sug, cost). cost = value we lost that the
    observation accounts for (None when it is not a loss of units)."""
    g = s.g
    out: List[dict] = []
    es = end_state(s)

    def add(key, obs, sug, cost=None):
        out.append(dict(key=key, title=LESSON_TITLE[key], obs=obs, sug=sug,
                        cost=cost))

    def safe(fn):
        try:
            fn()
        except Exception as e:      # one bad detector must not kill the page
            print(f"[game_story] lesson {fn.__name__} skipped: "
                  f"{type(e).__name__}: {e}")

    battles = [f for f in s.fights if f.kind == "battle"]

    def _cap():
        if es["kind"] != "cap":
            return
        ev = cap_evidence(s, es.get("enemy_structs") or [])
        add("_cap", " ".join(ev[:2]),
            "Remember every enemy town hall and building ever seen, scan "
            "each expansion site in turn once the main is dead, make the "
            "hunt sweep visit every base location nearest first, and "
            "split the army into 2-3 groups when it is this far ahead.")
    safe(_cap)

    def _left():
        if es["kind"] != "left":
            return
        df = decisive_fight(s)
        fits = "fits the resign rule" in left_reason(s)
        add("_left",
            f"The bot left the game at {mmss(s.T)}"
            + (f", {s.T - df.td0:.0f} s after its army began dying in "
               f"{fight_name(df)}" if df else "")
            + f", with {es['workers']} workers, {es['bases']} bases, "
            f"{es['structs']} buildings and {es['bank'][0]} minerals "
            f"banked."
            + (f" The enemy army was worth "
               f"{s.rp.army_value_at(2, s.T - 3):,.0f} and had not reached "
               f"any of our bases." if s.rp is not None and not any(
                   s.lm.side(f.xy, f.t0) == "home" and f.t0 > s.T - 60
                   for f in s.fights) else "")
            + " " + left_reason(s) + (" " + resign_inputs(s) if fits else "")
            + (" State of the game then: " + " ".join(recoverable(s)[2:5])
               if s.rp is not None else ""),
            ("Do not resign on army size alone while the economy is "
             "intact: require enemies inside our bases or workers below "
             "about 15, and count only enemy units seen alive recently "
             "(the list never drops dead units). Go to hold_the_line and "
             "rebuild instead, and log which rule ended the game.")
            if fits else
            ("Write a log row saying why the bot left (resign rule, game "
             "limit or the batch's wall-clock limit): if it was the "
             "wall-clock limit this game was cut short, not lost."))
    safe(_left)

    def _rush():
        fc = s.first_enemy_contact()
        if fc is None or s.rp is None or fc.result != "lost":
            return
        if s.lm.side(fc.xy, fc.t0) != "home" or fc.t0 > 480:
            return
        t = fc.td0 - 1
        st = [b for b in s.structs if b["t"] <= t]
        tech = [b for b in st if b["name"] in sd.TECH_STRUCTS
                or b["name"] in ("EngineeringBay", "Armory")]
        rax = sum(1 for b in st if b["name"] == "Barracks"
                  and b["t_done"] and b["t_done"] <= t)
        ccs = sum(1 for b in st if b["name"] in sd.TOWNHALLS)
        erax = [u for u in s.rp.structures(2)
                if canon(u.name0) in ("Barracks", "Gateway", "SpawningPool",
                                      "RoachWarren", "BanelingNest")
                and u.t0 <= t]
        eth = [u for u in s.rp.townhalls(2) if 1 < u.t0 <= t]
        home_cost = sum(f.value_lost(1) for f in s.fights
                        if s.lm.side(f.xy, f.t0) == "home"
                        and fc.t0 <= f.t0 <= fc.t0 + 240)
        add("_rush",
            f"Not ready for the first wave (at {mmss(t)}, replay): {rax} "
            f"finished Barracks and an army worth "
            f"{s.rp.army_value_at(1, t):,.0f} against "
            f"{s.rp.army_value_at(2, t):,.0f}. By then "
            f"{sum(sd.value(b['name']) for b in tech):,} had gone into "
            f"{comp_text(Counter(b['name'] for b in tech), 5)} and "
            f"{400 * ccs:,} into {ccs} extra Command Center(s). The enemy "
            f"had {len(erax)} army-producing building(s) and {len(eth)} "
            f"expansion(s) by then (replay). We had "
            f"{sum(1 for b in st if b['name'] == 'Bunker')} Bunker(s)"
            + (", and none of the standard wall slots at the top of our "
               "ramp was built on" if not _wall_used(s) else "")
            + ". No decision in the bot reads a rush signal: the snapshot "
            "rush flags were false all game and the opponent classifier "
            "is recorded only.",
            "Give the bot a real rush signal (enemy production buildings "
            "seen and no expansion by about 3:00, units crossing the map) "
            "and let it switch to an army-first build: no Factory / "
            "Starport / Engineering Bay / Armory until the wave is beaten, "
            "3 Barracks, a bunker at the natural, hold behind the ramp.",
            cost=home_cost)
    safe(_rush)

    def _guard():
        for e in g.by.get("cliff_guard", []):
            f = fight_at(s, e["t"], 8)
            if f is None:
                continue
            c = fight_context(s, f)
            m = c.get("m") or {}
            d = dist(e["xy"], s.lm.enemy_ramp) if s.lm.enemy_ramp else None
            ratio = e["us"] / max(e["them"], 1)
            if e.get("mode") == "charge" and f.value_lost(1) >= 1.5 * max(
                    f.value_lost(2), 1) and f.value_lost(1) >= 600:
                add("_charge",
                    f"Cliff-guard 'charge' turned {fight_name(f)} "
                    f"({mmss(f.t0)}) into a wipe. It fired "
                    + (f"{d:.0f} tiles from the enemy ramp " if d else "")
                    + f"with {e['vis']} enemies visible ({e['high']} on "
                    f"higher ground); the bot's own count put our army at "
                    f"{ratio:.1f}x the enemy it knew (charge needs 1.5x), "
                    f"so for 10 s every unit below the enemy plateau was "
                    f"ordered to MOVE to the enemy main"
                    + (f". In the record our units had an enemy in range "
                       f"{pct(c['inr'])} of the time and spent "
                       f"{pct(m.get('approach_share'))} of it walking"
                       if c["headline_ok"] else "")
                    + f". We lost {f.n_lost(1)} units (value "
                    f"{f.value_lost(1):,}) for {f.n_lost(2)} "
                    f"({f.value_lost(2):,}). Replay: the enemy army was "
                    f"worth {c.get('enemy_true_v', 0):,.0f}, ours "
                    f"{c.get('our_true_v', 0):,.0f}.",
                    "Never give a plain MOVE under fire. Allow 'charge' "
                    "only within about 15 tiles of the enemy ramp (here "
                    + (f"{d:.0f}" if d else "far")
                    + "); elsewhere attack-move at the visible enemies or "
                    "fall back fighting. Compare against the enemies "
                    "visible now, not only the ever-seen list.",
                    cost=f.value_lost(1))
            elif e.get("mode") == "pullout" and (
                    f.value_lost(1) >= 400 or f.n_lost(1) >= 4):
                add("_pullout",
                    f"Cliff-guard pull-out at {mmss(e['t'])} "
                    + (f"({d:.0f} tiles from the enemy ramp) " if d else "")
                    + f"cancelled the attack of {e['army']} units after "
                    f"seeing {e['vis']} enemies, {e['high']} on higher "
                    f"ground; {f.n_lost(1)} unit(s) died in it. The next "
                    f"attack then had to wait for {e.get('next_min')} "
                    f"units.",
                    "A pull-out is a MOVE order home (no shooting back): "
                    "log the units lost during each one and compare with "
                    "a fighting withdrawal.", cost=f.value_lost(1))
    safe(_guard)

    def _launch():
        if s.rp is None:
            return
        parts, cost = [], 0
        for k, e in enumerate(g.by.get("attack_launch", [])):
            st = state_at(s, e["t"])
            seen = st["world"].get("enemy_army_seen") if st else None
            true_n = sum(s.rp.army_at(2, e["t"]).values())
            ours_v = s.rp.army_value_at(1, e["t"])
            their_v = s.rp.army_value_at(2, e["t"])
            if seen is None or their_v <= 0:
                continue
            if true_n >= 1.5 * max(seen, 1) or ours_v < 1.3 * their_v:
                f = next((x for x in battles if x.t0 >= e["t"]), None)
                res = ""
                if f is not None:
                    res = (f"; next battle {fight_name(f)} ({mmss(f.t0)}) "
                           f"{f.result}, value {f.value_lost(1):,} lost "
                           f"for {f.value_lost(2):,}")
                    if f.result != "won":
                        cost += f.value_lost(1)
                parts.append(
                    f"attack {k + 1} ({mmss(e['t'])}): the bot's strength "
                    f"ratio was {e['ratio']:.2f} from {seen} enemy combat "
                    f"units ever seen, the replay has {true_n} alive and "
                    f"a value ratio of {ours_v / their_v:.2f} : 1 "
                    f"({ours_v:,.0f} vs {their_v:,.0f}){res}")
        if parts:
            add("_launch",
                "Attacks opened on an underestimate of the enemy: "
                + ". ".join(p[0].upper() + p[1:] for p in parts) + ".",
                "Do not treat unseen as zero: scale the enemy estimate "
                "with game time and their worker / production count, or "
                "require a scan of their army (not their main) younger "
                "than 30 s before the gate may open.", cost=cost or None)
    safe(_launch)

    def _stale():
        if s.rp is None:
            return
        rows = []
        for x in g.by.get("strategy_state", []):
            if x["t"] < 300:
                continue
            seen = x["world"].get("enemy_army_seen") or 0
            true_n = sum(s.rp.army_at(2, x["t"]).values())
            if seen >= 2 * true_n + 10:
                rows.append((x["t"], seen, true_n,
                             x["world"].get("army_ratio")))
        if len(rows) < 3:
            return
        worst = max(rows, key=lambda r: r[1] - r[2])
        ov = s.rp.army_value_at(1, worst[0])
        tv = s.rp.army_value_at(2, worst[0])
        add("_stale",
            f"The bot's enemy estimate keeps dead units. In {len(rows)} "
            f"half-minute samples between {mmss(rows[0][0])} and "
            f"{mmss(rows[-1][0])} its list held at least twice the enemy "
            f"army that was alive; at {mmss(worst[0])} it counted "
            f"{worst[1]} enemy combat units while the replay shows "
            f"{worst[2]}, and its strength ratio read "
            f"{fmt_ratio(worst[3])} when the armies were worth {ov:,.0f} "
            f"against {tv:,.0f}.",
            "Subtract enemy units the bot has killed (it sees its own "
            "kills) or age out sightings older than about 90 s. The "
            "attack gate, the hold_the_line switches and the resign rule "
            "all read this number.")
    safe(_stale)

    def _fire():
        tank, low = [], []
        for f in sorted(battles, key=lambda x: -x.value_lost(1))[:8]:
            if f.result == "won" or f.value_lost(1) < 500 \
                    or f.n_lost(1) < 6:
                continue
            c = fight_context(s, f)
            if any(e.get("mode") == "charge" for e in c["guard"]):
                continue
            tot_k = sum(c["killers"].values()) or 1
            m = c.get("m") or {}
            if c["tank_kills"] >= 0.5 * tot_k and f.n_lost(1) >= 8:
                tank.append((f, c, tot_k))
            elif c["headline_ok"] and f.result == "lost" and (
                    (m.get("hold_share") or 0) >= 0.25
                    or (c["inr"] is not None and c["inr"] < 0.4
                        and (m.get("idle_share") or 0) >= 0.25)):
                low.append((f, c, m))
        if tank:
            tank.sort(key=lambda x: x[0].t0)
            parts = []
            for f, c, tot_k in tank:
                tk = (f"; our tracked tanks sieged in "
                      f"{c['tank_sieged'] / c['tank_samples']:.0%} of "
                      f"their samples" if c["tank_samples"] else "")
                parts.append(
                    f"{fight_name(f)} ({mmss(f.t0)}, "
                    f"{c['where'].split(' (')[0]}): {c['tank_kills']} of "
                    f"our {tot_k} dead were killed by Siege Tanks, "
                    f"{c['vis_high']} of {c['vis']} visible enemies on "
                    f"higher ground, value {f.value_lost(1):,} lost for "
                    f"{f.value_lost(2):,}{tk}")
            add("_tanks",
                "Walked into sieged tanks: " + "; ".join(parts) + ". Both "
                "attacks march to the same staging point below the enemy "
                "ramp, so they cross the same ground." if len(tank) > 1 else
                "Walked into sieged tanks: " + "; ".join(parts) + ".",
                "Treat enemy sieged tanks as a no-go ring of 13 tiles: "
                "either commit fully onto the tanks (stim, spread, no "
                "hold orders inside the ring), go round, or stop outside "
                "it and siege our own tanks first.",
                cost=sum(f.value_lost(1) for f, _, _ in tank))
        if low:
            parts = []
            for f, c, m in low[:4]:
                parts.append(
                    f"{fight_name(f)} ({mmss(f.t0)}, "
                    f"{c['where'].split(' (')[0]}): in range "
                    f"{pct(c['inr'])} of the time, firing "
                    f"{pct(c['inr_fire'])} of that, in range with weapon "
                    f"ready but not firing {pct(m.get('hold_share'))}, "
                    f"standing out of range {pct(m.get('idle_share'))}; "
                    f"value {f.value_lost(1):,} lost for "
                    f"{f.value_lost(2):,}")
            add("_fire",
                "Battles we did not win in which our tracked units were "
                "mostly out of range or in range without firing: "
                + "; ".join(parts) + ".",
                "Find which rule held or moved the units in these fights "
                "(chart D on the fight page shows the order source) and "
                "make it attack-move while enemies are in range; log the "
                "actual order per unit so this can be read directly.",
                cost=sum(f.value_lost(1) for f, _, _ in low[:4]))
    safe(_fire)

    def _splash():
        for f in battles:
            if f.result == "won" or f.n_lost(1) < 6:
                continue
            c = fight_context(s, f)
            top = c["killers"].most_common(1)
            tot_k = sum(c["killers"].values()) or 1
            if not top or top[0][0] not in SPLASH \
                    or top[0][0] == "SiegeTank" or top[0][1] < 0.5 * tot_k:
                continue
            kn, kc = top[0]
            seen_types = set(f.their_tags().values())
            for x in f.ticks:
                seen_types.update(canon(k) for k in (x.get("vis_comp") or {}))
            sp = [x["us_spread"] for x in f.ticks
                  if x.get("us_spread") is not None
                  and sum(x["us_alive"].values()) >= 4]
            add("_splash",
                f"{kc} of our {tot_k} dead in {fight_name(f)} "
                f"({mmss(f.t0)}, {c['where'].split(' (')[0]}) were killed "
                f"by {pretty(kn)}s (area damage)"
                + (f"; our group's spread was about "
                   f"{sum(sp) / len(sp):.1f} tiles" if sp else "")
                + ("; the bot's battle record never listed a "
                   f"{pretty(kn)} among the enemies it saw"
                   if kn not in seen_types else "")
                + f". We lost value {f.value_lost(1):,} for "
                f"{f.value_lost(2):,}.",
                f"Give the micro a rule for {pretty(kn)}s: shoot them "
                "first at range, split the Marines instead of standing in "
                "one clump, and fight at the top of the ramp or behind a "
                "wall so they cannot roll in.", cost=f.value_lost(1))
    safe(_splash)

    def _allout():
        t_ao = next((e["t"] for e in g.by.get("strategy", [])
                     if e["to"] == "all_out"), None)
        if t_ao is None or s.rp is None:
            return
        bad = [f for f in battles if f.t0 >= t_ao
               and f.result != "won" and f.value_lost(1) >= 2000]
        if not bad:
            return
        f = bad[0]
        la = next((e for e in g.by.get("attack_launch", [])
                   if e["t"] >= t_ao - 1), None)
        n0 = sum(s.rp.army_at(1, f.td0 - 1).values())
        add("_allout",
            f"all_out (from {mmss(t_ao)}, at supply 170) removes the ratio "
            f"gate, the recall and the cliff guard"
            + (f": the attack at {mmss(la['t'])} went at a strength ratio "
               f"of {la['ratio']:.2f}" if la else "")
            + f". In {fight_name(f)} ({mmss(f.t0)}) we lost "
            f"{f.n_lost(1)} of the {n0} army units we had (replay) and "
            f"the attack was not called back; under all_out we lost value "
            f"{sum(x.value_lost(1) for x in bad):,} in {len(bad)} "
            f"battle(s) we did not win ("
            + ", ".join(f"fight {x.no}: {x.value_lost(1):,} for "
                        f"{x.value_lost(2):,}" for x in bad[:3]) + ").",
            "Keep the recall rule in all_out: fall back and re-form when "
            "the army is under half its launch size, and leave all_out "
            "again if supply drops below about 120.",
            cost=sum(x.value_lost(1) for x in bad))
    safe(_allout)

    def _home():
        for f in battles:
            if s.lm.side(f.xy, f.t0) != "home" or f.result != "lost" \
                    or f.value_lost(1, "army") < 300:
                continue
            c = fight_context(s, f)
            m = c.get("m") or {}
            arr = ""
            if m.get("arrival_spread_s") is not None:
                arr = (f" Our units reached the fight over "
                       f"{m['arrival_spread_s']:.0f} s"
                       + (f" ({m['arrive10_share']:.0%} of them within the "
                          f"first 10 s)" if m.get("arrive10_share")
                          is not None else "") + ".")
            add("_home",
                f"The home defence has one rule: every army unit "
                f"attack-moves at the nearest enemy near a base, whatever "
                f"the odds. In {fight_name(f)} ({mmss(f.t0)}, "
                f"{c['where']}) that put an army worth "
                f"{c.get('our_true_v', 0):,.0f} against one worth "
                f"{c.get('enemy_true_v', 0):,.0f} on open ground "
                f"{dist(f.xy, s.lm.our_ramp):.0f} tiles from the top of "
                f"our ramp; we lost {f.n_lost(1)} army units and killed "
                f"{f.n_lost(2)}.{arr}"
                if s.lm.our_ramp else
                f"In {fight_name(f)} ({mmss(f.t0)}) the home defence "
                f"attack-moved an army worth {c.get('our_true_v', 0):,.0f} "
                f"into one worth {c.get('enemy_true_v', 0):,.0f}.",
                "When the enemy at home is clearly the bigger army "
                "(compare values, not the logged verdict), gather at the "
                "top of the main ramp or next to a bunker and fight "
                "there, with SCVs pulled or repairing, instead of on open "
                "ground at the natural.", cost=f.value_lost(1, "army"))
            break
    safe(_home)

    def _trickle():
        allours = [u for f in s.fights if s.lm.side(f.xy, f.t0) == "home"
                   for u in f.deaths if u.pid == 1 and u.kind == "army"]
        singles = [u for u in allours
                   if sum(1 for v in allours if v is not u
                          and abs(v.died - u.died) <= 8) <= 1]
        singles.sort(key=lambda u: u.died)
        if len(singles) >= 4:
            add("_trickle",
                f"{len(singles)} of our army units died at home alone or "
                f"in pairs (at most one other army unit of ours died "
                f"within 8 s): "
                f"{comp_text(Counter(u.name0 for u in singles), 4)}, "
                f"between {mmss(singles[0].died)} and "
                f"{mmss(singles[-1].died)}. New units went at the enemy "
                f"as they were produced.",
                "While enemies are in the base and the army is gone, hold "
                "new units at the production building (or in a bunker) "
                "until a group of 6-8 exists.",
                cost=sum(sd.value(u.name0) for u in singles))
    safe(_trickle)

    def _noreact():
        for f in battles:
            p = f.pred()
            if p is None or f.result != "lost" or f.value_lost(1) < 800 \
                    or s.lm.side(f.xy, f.t0) == "home":
                continue
            c = fight_context(s, f)
            if c["guard"]:
                continue
            n0 = sum(p["them"].values())
            if c["vis"] >= max(8, 2.5 * n0):
                add("_noreact",
                    f"Nothing in the bot re-evaluates a fight once it has "
                    f"started. {fight_name(f).capitalize()} "
                    f"({mmss(f.t0)}) opened against {n0} visible enemy "
                    f"unit(s); up to {c['vis']} were visible later "
                    f"({c['vis_high']} on higher ground). The only exits "
                    f"are the recall at half the launch size and the "
                    f"cliff guard; we lost value {f.value_lost(1):,} for "
                    f"{f.value_lost(2):,}.",
                    "Add a disengage rule: when the visible enemy value "
                    "passes ours during an attack, fall back fighting to "
                    "the last safe point instead of waiting for half the "
                    "army to die.")
                break
    safe(_noreact)

    def _close():
        if not s.win:
            return
        df = decisive_fight(s)
        if df is None or s.T - df.t1 < 150:
            return
        later = [f for f in s.fights if f.t0 > df.t1
                 and f.value_lost(2, "structure") >= 300]
        seq = "; ".join(f"{mmss(f.t0)} "
                        f"{s.lm.where(f.xy, f.t0).split(' (')[0]}"
                        for f in later[:8])
        ev = s.rp.army_value_at(2, df.t1 + 20) if s.rp else 0
        ov = s.rp.army_value_at(1, df.t1 + 20) if s.rp else 0
        ctx = run_context(s.run)
        add("_close",
            f"Closing the game took {s.T - df.t1:.0f} s after "
            f"{fight_name(df)} although our army was then worth {ov:,.0f} "
            f"against {ev:,.0f}. The army moved as one group and razed "
            f"the enemy's bases one after another: {seq}.",
            "Once the enemy army is broken, split into two or three "
            "groups and send one to every known enemy base at once; scan "
            f"the remaining expansion sites early. (In this run "
            f"{ctx['caps']} of {ctx['n']} games ended unfinished at the "
            f"20:00 limit and count as losses.)")
    safe(_close)

    def _blind():
        if s.rp is None or len(s.lm.enemy_bases) < 2:
            return
        seen = {e.get("what"): e["t"] for e in g.by.get("enemy_expand", [])}
        parts = []
        for i, key in ((1, "natural"), (2, "third")):
            if len(s.lm.enemy_bases) <= i:
                continue
            t_true = s.lm.enemy_bases[i][0]
            t_seen = seen.get(key)
            if t_seen is None and s.T - t_true >= 180:
                parts.append(f"base {i + 1} started {mmss(t_true)}, never "
                             f"seen")
            elif t_seen is not None and t_seen - t_true >= 180:
                parts.append(f"base {i + 1} started {mmss(t_true)}, first "
                             f"seen {mmss(t_seen)} "
                             f"({(t_seen - t_true) / 60:.1f} min later)")
        if not parts:
            return
        dests = Counter(e.get("dest", "?").replace("enemy_", "")
                        .replace("_", " ")
                        for e in g.by.get("scout_dispatch", []))
        add("_blind",
            "The bot did not know the enemy had expanded: "
            + "; ".join(parts) + f" (the enemy took "
            f"{len(s.lm.enemy_bases)} bases in all). Scouts were sent to: "
            + ", ".join(f"{k} x{v}" for k, v in dests.most_common(4)) + ".",
            "Send one early scout (or a scan) to the enemy natural at "
            "about 3:00 and again at 5:00: one base or two decides "
            "between preparing for a rush and expanding.")
    safe(_blind)

    def _bank():
        pre = [x["min"] for x in g.snaps
               if x["supply"][0] < 190 and x["t"] > 120]
        avg_pre = sum(pre) / len(pre) if pre else 0
        blocked = [x["t"] for x in g.snaps
                   if x["supply"][1] < 200 and x["supply"][0] >= x["supply"][1]
                   and x["t"] > 30]
        maxed = [x for x in g.snaps if x["supply"][0] >= 190]
        if avg_pre < 600 and len(blocked) < 12:
            return
        note = ""
        if maxed:
            note = (f" (After {mmss(maxed[0]['t'])} supply was 190+ and "
                    f"the bank grew to {maxed[-1]['min']:,}: at the cap "
                    f"more production would not help, so that part is "
                    f"not counted here.)")
        sug = []
        if avg_pre >= 600:
            sug.append("add production (Barracks / Reactors) whenever "
                       "minerals stay above about 500 for 30 s below the "
                       "supply cap")
        if len(blocked) >= 12:
            sug.append("build depots ahead of supply instead of at the cap")
        add("_bank",
            f"Below 190 supply the bank averaged {avg_pre:,.0f} minerals; "
            f"supply was at a cap below the 200 limit in {len(blocked)} "
            f"ten-second snapshots "
            f"(about {len(blocked) * 10} s"
            + (f", first {mmss(blocked[0])}, last {mmss(blocked[-1])}"
               if blocked else "") + f").{note}",
            (" and ".join(sug)).capitalize() + ".")
    safe(_bank)

    def _addons():
        wb = [w for w in wait_blockers(s, 12)
              if w["b"]["name"].endswith(("TechLab", "Reactor"))
              and w["lag"] >= 150 and "not money" in w["why"]]
        if wb:
            add("_addons",
                "Add-ons the planner asked for waited minutes although "
                "the minerals were there: " + "; ".join(
                    f"#{w['b']['no']} {pretty(w['b']['name'])} asked "
                    f"{mmss(w['since'])}, started {mmss(w['b']['t'])} "
                    f"({w['lag']:.0f} s)" for w in wb[:4])
                + ". An add-on is only started on a parent building that "
                "is idle and has none, and the parents were kept busy "
                "training.",
                "Reserve the parent: when the planner asks for an add-on, "
                "stop queueing units on one Barracks / Factory / Starport "
                "without one until the add-on has started.")
    safe(_addons)

    def _prodcap():
        wb = [w for w in wait_blockers(s, 12)
              if "production cap full" in w["why"] and w["lag"] >= 100]
        if wb:
            snaps = [x for x in g.snaps
                     if wb[0]["since"] <= x["t"] <= wb[0]["b"]["t"]]
            med = sorted(x["min"] for x in snaps)[len(snaps) // 2] \
                if snaps else 0
            add("_prodcap",
                "The production cap (4 production buildings on one base, "
                "3 more per further base) held back buildings the planner "
                "wanted: " + "; ".join(
                    f"#{w['b']['no']} {pretty(w['b']['name'])} asked "
                    f"{mmss(w['since'])}, started {mmss(w['b']['t'])} "
                    f"({w['lag']:.0f} s; {w['why'].split(' until')[0]})"
                    for w in wb[:3])
                + f". Median bank during the first of these waits: {med} "
                f"minerals.",
                "Let the cap rise with income rather than with the base "
                "count: allow one more production building whenever "
                "minerals stay above about 400 with every building busy.")
    safe(_prodcap)

    def _research():
        ups = our_upgrades(s)
        if not ups:
            return
        stim = next((t for t, n in ups if n == "Stimpack"), None)
        early = [(t, n) for t, n in ups
                 if n in ("Concussive Shells", "Combat Shield")
                 and (stim is None or t < stim)]
        if not early:
            return
        t, n = early[0]
        mar = s.rp.army_at(1, t).get("Marauder", 0) if s.rp else 0
        eu = their_upgrades(s)
        estim = next((tt for tt, nn in eu if nn == "Stimpack"), None)
        add("_research",
            f"{n} finished at {mmss(t)} "
            + ("and Stimpack never finished" if stim is None
               else f"before Stimpack ({mmss(stim)})")
            + f"; we had {mar} Marauder(s) then"
            + (f"; the enemy's Stimpack finished at {mmss(estim)}"
               if estim else "")
            + ". The plan's research order puts Stimpack first, but the "
            "research loop skips an upgrade it cannot afford and buys the "
            "next one it can.",
            "Hold the gas for the first item in the research order "
            "instead of falling through to cheaper upgrades.")
    safe(_research)

    def _scouts():
        outs = g.by.get("scout_outcome", [])
        killed = [e for e in outs if e.get("outcome") == "killed"
                  and "worker" in e.get("mission", "")]
        sent = [e for e in g.by.get("scout_dispatch", [])
                if e.get("unit") == "SCV"]
        if len(killed) >= 3:
            ok = [e for e in outs if e.get("outcome") == "scouted"]
            add("_scouts",
                f"{len(killed)} of {len(sent)} SCV scouts were killed "
                f"(at {', '.join(mmss(e['t']) for e in killed[:6])}); "
                f"{len(ok)} mission(s) reached the enemy base"
                + (f" (the first at {mmss(ok[0]['t'])})" if ok else "")
                + f". {len(g.by.get('scan', []))} scanner sweep(s) were "
                f"used in the whole game.",
                "After the first SCV scout dies, stop sending SCVs into "
                "the enemy main; spend one scan around 4:00-5:00 on the "
                "enemy's production instead, and log what each scout and "
                "scan saw.", cost=50 * len(killed))
    safe(_scouts)

    def _never():
        if s.rp is None or s.T < 480:
            return
        built = Counter()
        for u in s.rp.units.values():
            if u.pid == 1 and u.kind == "army":
                built[canon(u.name0)] += 1
        want: Dict[str, float] = {}
        for r in g.by.get("lp_solve", []):
            for k, v in (r.get("target") or {}).items():
                if v >= 2 and canon(k) not in want:
                    want[canon(k)] = r["t"]
        miss = [(k, t) for k, t in want.items() if built.get(k, 0) == 0
                and s.T - t >= 240]
        if miss:
            add("_never",
                "Units the army-mix plan asked for (2 or more) that were "
                "never built: " + "; ".join(
                    f"{pretty(k)} (in the target from {mmss(t)})"
                    for k, t in miss) + ".",
                "Check the tech chain for these units (building, add-on, "
                "gas) in the planner: a unit that stays in the target but "
                "never has its building never arrives.")
    safe(_never)

    def _medivac():
        if s.rp is None:
            return
        med = [u for u in s.rp.units.values()
               if u.pid == 1 and canon(u.name0) == "Medivac"]
        down = [u for u in med if u.died is not None and u.kpid == 2]
        if len(down) >= 3 and len(down) >= 0.4 * len(med):
            kk = Counter(pretty(u.kname) if u.kname else "unknown"
                         for u in down)
            add("_medivac",
                f"{len(down)} of the {len(med)} Medivacs built were shot "
                f"down (killed by: {comp_text(kk, 4)}). Medivacs are in "
                f"the army group and get the same attack-move order as "
                f"the infantry; they fly faster, so they arrive first.",
                "Give Medivacs a follow order (stay behind the centre of "
                "the infantry) instead of attack-move.",
                cost=200 * len(down))
    safe(_medivac)

    def _siege():
        if s.rp is None:
            return
        tanks = [u for u in s.rp.units.values()
                 if u.pid == 1 and canon(u.name0) == "SiegeTank"]
        if not tanks:
            return
        never = [u for u in tanks
                 if not any("Sieged" in c[1] for c in u.changes)]
        lost = [u for u in never if u.died is not None and u.kpid == 2]
        if lost and len(never) >= 0.5 * len(tanks):
            add("_siege",
                f"{len(never)} of {len(tanks)} Siege Tank(s) never went "
                f"into siege mode; {len(lost)} of those were lost "
                f"(first at {mmss(min(u.died for u in lost))}). The siege "
                f"rule needs two ground targets within 12.5 tiles and "
                f"none within 4.",
                "Let a lone tank at home siege on the first enemy in "
                "range (drop the two-target minimum when defending), and "
                "keep tanks behind the infantry.",
                cost=275 * len(lost))
    safe(_siege)

    def _struct():
        far = [b for b in s.structs if b["base_d"] is not None
               and b["base_d"] > 18 and b["name"] not in sd.TOWNHALLS
               and b["name"] != "Refinery"]
        if far:
            add("_struct",
                f"{len(far)} building(s) placed more than 18 tiles from "
                f"any of our Command Centers: " + "; ".join(
                    f"#{b['no']} {pretty(b['name'])} at "
                    f"({b['xy'][0]:.0f}, {b['xy'][1]:.0f}), "
                    f"{b['base_d']:.0f} tiles away ({mmss(b['t'])})"
                    for b in far[:4]) + ".",
                "Keep supply depots and production within about 15 tiles "
                "of a finished Command Center.")
    safe(_struct)

    def _depots():
        dep = [b for b in s.structs if b["name"] == "SupplyDepot"
               and b["t_done"]]
        ccs = 1 + sum(1 for b in s.structs if b["name"] in sd.TOWNHALLS
                      and b["t_done"])
        cap = 8 * len(dep) + 15 * ccs
        extra = (cap - 200) // 8
        if extra >= 6:
            late = [b for b in dep if b["t"] >= s.T * 0.5]
            add("_depots",
                f"{len(dep)} Supply Depots and {ccs} Command Centers give "
                f"{cap} supply; the limit is 200, so about {extra} depots "
                f"({extra * 100:,} minerals) could never be used. "
                f"{len(late)} of them were started in the second half of "
                f"the game.",
                "Stop building depots once depots and Command Centers "
                "together provide 200 supply.", cost=None)
    safe(_depots)

    def _econ():
        if s.T < 420:
            return
        hit = [f.t0 for f in s.fights if s.lm.side(f.xy, f.t0) == "home"
               and f.n_lost(1, "worker") >= 4]
        if hit and min(hit) < 480:
            return
        w6, w8 = W(s, 360), W(s, 480)
        if w6 is not None and w6 < 36:
            add("_econ",
                f"Economy behind the expert curve: {w6} workers at 6:00 "
                f"(experts 44)"
                + (f", {w8} at 8:00 (experts 57)" if w8 and s.T >= 480
                   else "") + f"; {B(s, 360)} bases at 6:00 (experts 3).",
                "Keep SCV production constant from every Command Center "
                "through the first wave.")
    safe(_econ)

    order = ["_cap", "_left", "_rush", "_charge", "_launch", "_tanks",
             "_fire", "_splash", "_allout", "_home", "_trickle", "_pullout",
             "_stale", "_noreact", "_close", "_blind", "_medivac", "_siege",
             "_addons", "_prodcap", "_bank", "_research", "_scouts",
             "_never", "_depots", "_struct", "_econ"]
    if s.win:
        order = ["_charge", "_launch", "_tanks", "_fire", "_splash",
                 "_allout", "_close", "_stale", "_rush", "_home",
                 "_trickle", "_pullout", "_noreact", "_blind", "_medivac",
                 "_siege", "_addons", "_prodcap", "_bank", "_research",
                 "_scouts", "_never", "_depots", "_struct", "_econ", "_cap",
                 "_left"]
    rank = {n: i for i, n in enumerate(order)}
    return sorted(out, key=lambda d: rank.get(d["key"], 99))


PRIMARY = ["_cap", "_rush", "_charge", "_tanks", "_splash", "_launch",
           "_allout", "_fire", "_home", "_left"]


def primary_cause(s) -> Optional[dict]:
    """The one recommendation a lost game is filed under in the run
    index, so that its lost value is counted once."""
    if s.win:
        return None
    for key in PRIMARY:
        for d in s.lessons:
            if d["key"] == key:
                return d
    return s.lessons[0] if s.lessons else None


def _wall_used(s) -> bool:
    if not s.lm.ours:
        return True
    slots = [tuple(p) for p in s.lm.ours.get("wall_depots", [])]
    if s.lm.ours.get("wall_rax"):
        slots.append(tuple(s.lm.ours["wall_rax"]))
    return any(b["xy"] and dist(b["xy"], p) <= 1.6
               for p in slots for b in s.structs)


def micro_findings(s) -> List[str]:
    """What the fights of this game say about the bot's micro."""
    out: List[str] = []
    battles = [f for f in s.fights if f.kind == "battle" and f.states]
    if not battles:
        return ["No battle of this game has unit rows in the log."]
    ctxs = [(f, fight_context(s, f)) for f in battles]
    labs = Counter()
    for f in battles:
        labs.update(f.label_shares())
    tot = sum(labs.values()) or 1
    kite = labs.get("smpc_kite", 0) + labs.get("smpc_retreat", 0)
    out.append("Order source over all battle samples: "
               + ", ".join(f"{LABEL_SHORT.get(k, k)} {v / tot:.0%}"
                           for k, v in labs.most_common())
               + (f". Kite / retreat orders made up {kite / tot:.1%}."
                  if kite else ". The micro controller never ordered a "
                  "kite or a retreat: units attack, hold, or are left on "
                  "the default attack-move."))
    weak = [(f, c) for f, c in ctxs if not c["cov_ok"] and f.size >= 600]
    if weak:
        out.append("Battles the record covers too thinly to judge the "
                   "whole army (under 70% of our units): "
                   + "; ".join(f"fight {f.no}: {c['cov']['tracked']} of "
                               f"{c['cov']['army']} units"
                               for f, c in weak[:8])
                   + ". The record keeps only the units present when it "
                   "opened.")
    hg = [f for f, c in ctxs if c["vis"] >= 6 and c["vis_high"] * 2 >= c["vis"]]
    if hg:
        out.append("Battles fought with half or more of the visible "
                   "enemies on higher ground: "
                   + ", ".join(f"fight {f.no} ({mmss(f.t0)}, {f.result})"
                               for f in hg[:6]) + ".")
    cal = [(f, c["pred"]) for f, c in ctxs
           if c["pred"] is not None and f.size >= 600]
    if cal:
        wrong = [(f, p) for f, p in cal
                 if (p["pred_win_p"] >= 0.7 and f.result == "lost")
                 or (p["pred_win_p"] <= 0.3 and f.result == "won")]
        out.append(
            f"The verdict the bot logs when a battle record opens "
            f"(ENGAGE / RETREAT with a win chance) is not used to steer "
            f"units. It was clearly wrong in {len(wrong)} of {len(cal)} "
            f"sizeable battles"
            + (": " + "; ".join(f"fight {f.no} said "
                                f"{p['pred_win_p']:.0%}, {f.result}"
                                for f, p in wrong[:4]) if wrong else "")
            + ", because it only counts the units present at that "
            "moment.")
    if s.rp is not None:
        tanks = [u for u in s.rp.units.values()
                 if u.pid == 1 and canon(u.name0) == "SiegeTank"]
        if tanks:
            sieged = sum(1 for u in tanks
                         if any("Sieged" in c[1] for c in u.changes))
            died = sum(1 for u in tanks if u.died is not None)
            out.append(f"Siege Tanks: {len(tanks)} built, {sieged} went "
                       f"into siege mode at least once, {died} lost.")
        med = [u for u in s.rp.units.values()
               if u.pid == 1 and canon(u.name0) == "Medivac"]
        if med:
            died = sum(1 for u in med if u.died is not None
                       and u.kpid == 2)
            out.append(f"Medivacs: {len(med)} built, {died} shot down; "
                       f"they receive the same attack-move as the "
                       f"infantry.")
    fo = [(f.focus(s.rp), f) for f, c in ctxs if c["cov_ok"]]
    fo = [(x, f) for x, f in fo if x]
    if fo:
        avg = sum(x["share_on_killed"] for x, _ in fo) / len(fo)
        out.append(f"Focus: across {len(fo)} battle(s), {avg:.0%} of the "
                   f"damage dealt to tracked enemy units landed on units "
                   f"that died. There is no focus-fire order in the log.")
    return out


def wait_blockers(s, n: int = 5) -> List[dict]:
    """The longest waits between the planner asking for a building and
    the building starting, with what the bank looked like and what the
    money went into meanwhile."""
    waits = []
    seen = Counter()
    for b in s.structs:
        k = seen[b["name"]]
        seen[b["name"]] += 1
        req = b.get("req_since")
        if req is None or b["name"] == "SupplyDepot":
            continue
        prev = s.prev_same_start(b)
        since = max(req, prev) if prev is not None else req
        if b["t"] - since >= 60:
            waits.append((b["t"] - since, b, since, k))
    waits.sort(key=lambda w: -w[0])
    out = []
    prod = ("Barracks", "Factory", "Starport")
    for lag, b, since, k in waits[:n]:
        snaps = [x for x in s.g.snaps if since <= x["t"] <= b["t"]]
        mins = sorted(x["min"] for x in snaps) or [0]
        med = mins[len(mins) // 2]
        cost = MINERALS.get(b["name"], 100)
        can = sum(1 for x in snaps if x["min"] >= cost)
        others = Counter(pretty(x["name"]) for x in s.structs
                         if since <= x["t"] < b["t"] and x is not b)
        spent = sum(MINERALS.get(x["name"], 100) for x in s.structs
                    if since <= x["t"] < b["t"] and x is not b)
        units = Counter()
        if s.rp is not None:
            for u in s.rp.units.values():
                if u.pid == 1 and since <= u.t0 < b["t"] \
                        and u.kind in ("army", "worker") \
                        and u.name0 not in sd.SKIP:
                    units[canon(u.name0)] += 1
        n_prod = sum(1 for x in s.structs if x["name"] in prod
                     and x["t"] < since + 1
                     and (x["t_died"] is None or x["t_died"] > since))
        bases = max(1, B(s, since))
        cap = 4 + 3 * (bases - 1)
        why = []
        if b["name"] in prod and k >= 1 and n_prod >= cap:
            t_free = next((x["t_done"] for x in s.structs
                           if x["name"] in sd.TOWNHALLS and x["t_done"]
                           and x["t_done"] > since), None)
            why.append(f"production cap full ({n_prod} production "
                       f"buildings, cap {cap} on {bases} base(s))"
                       + (f" until the next base finished at "
                          f"{mmss(t_free)}" if t_free and t_free <= b["t"]
                          else ""))
        if can <= len(snaps) * 0.3:
            why.append(f"bank below its {cost} minerals in "
                       f"{len(snaps) - can} of {len(snaps)} snapshots "
                       f"(median {med})")
        elif not why and b["name"].endswith(("TechLab", "Reactor")):
            why.append(f"not money (the {cost} minerals were there in "
                       f"{can} of {len(snaps)} snapshots, median {med}): "
                       f"an add-on is only started on a parent building "
                       f"that is idle and has none, and the parents were "
                       f"busy training or already fitted")
        elif not why:
            why.append(f"not money (the {cost} minerals were there in "
                       f"{can} of {len(snaps)} snapshots, median {med}): "
                       f"a placement or rule held it; the log does not "
                       f"say which")
        out.append(dict(b=b, since=since, lag=lag, why="; ".join(why),
                        bought=(comp_text(others, 5) + f" ({spent:,} "
                                f"minerals)" if others else "no building"),
                        units=comp_text(units, 4)))
    return out
