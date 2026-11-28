"""Arena — standoff fights that test match-up hypotheses.

Not full games. Two armies of the same cost are put on a flat map within
fighting distance and fight it out, many times, in seconds. The point is
to test a stated belief about which units answer which ("Marauders beat
Roaches better than a tank line does, because Roaches close before the
tanks are sieged") before it is built into the bot's responses, instead
of copying what experts build or searching over whole games.

    python -m mining.arena list                 # hypotheses and their fights
    python -m mining.arena run [NAME ...] [--reps 5] [--procs 3] [--tag X]
    python -m mining.arena report [TAG]         # tables + verdict per hypothesis
    python -m mining.arena fight "MARAUDER:24" "ROACH:30" [--posture meet]
                                                # one ad-hoc fight, printed

How a fight is set up
  * Two scripted players on Melee/Flat96 with the fog off. No built-in
    AI: the other side is a second python-sc2 bot in the same process.
  * OUR side is driven by what the bot uses in games: MicroDispatcher
    (with W_USE_SMPC=1 as on the benchmark launch line), the Siege Tank
    rule (macro_bot._tank_siege), attack-move for whatever is left.
    `control="commit"` instead never retreats: attack-move, Stim on
    contact, tanks siege. Comparing the two separates "this army is
    weak" from "our control wastes it".
  * THEIR side attack-moves at our centre and re-targets every second;
    its tanks use the same siege rule. Banelings, Roaches, Zealots etc.
    need nothing more. It casts no spells (no Fungal, Bile, Storm) -
    a stated limit of this lab.
  * Postures: "column" as "meet" but our army starts strung out along
    its line of march (the way it arrives after crossing the map);
    "waves" we hold while they come in three waves 14 s apart with 1.8x
    our value in total;
    "meet" both walk at each other from 26 apart;
    "we_attack" they stand (their tanks start sieged) and we walk in
    from 30; "they_attack" we stand (our tanks start sieged) and they
    walk in.
  * Upgrades come from the debug "upgrade" cheat, per player and per
    game: level 1 = Stim, Combat Shield, Concussive, +1/+1 (and the
    other side's equivalents); 0 = nothing.

What is measured, per trial: value alive at the end on each side, the
winner, the time, and whether our infantry ever had the Stim buff.
"margin" = (their value destroyed - our value destroyed) / our starting
value: +1 is a clean sweep, 0 an even trade, -1 a wipe for nothing.

Results: mining/arena_results/<tag>/trials.jsonl (one row per trial).
"""

from __future__ import annotations

import json
import math
import os
import sys
import time as _time
from dataclasses import dataclass, field, asdict
from typing import Dict, List, Optional, Tuple

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "mining", "arena_results")

NONFIGHTERS = {"MEDIVAC", "OVERLORD", "OVERSEER", "OBSERVER", "WARPPRISM",
               "RAVEN", "LARVA", "EGG", "SCV", "DRONE", "PROBE", "MULE"}
_ALIAS = {"SIEGETANKSIEGED": "SIEGETANK", "VIKINGASSAULT": "VIKINGFIGHTER",
          "LIBERATORAG": "LIBERATOR", "WIDOWMINEBURROWED": "WIDOWMINE",
          "HELLIONTANK": "HELLION", "ROACHBURROWED": "ROACH",
          "ZERGLINGBURROWED": "ZERGLING", "BANELINGBURROWED": "BANELING",
          "HYDRALISKBURROWED": "HYDRALISK", "LURKERMPBURROWED": "LURKERMP"}


def _value(name: str) -> int:
    from . import gamerec_data as gd
    k = gd.norm(_ALIAS.get(name.upper(), name.upper()))
    return int(gd.value(k)) if gd.known(k) else 0


def army_value(comp: Dict[str, int]) -> int:
    return sum(_value(n) * c for n, c in comp.items())


def fit(mix: Dict[str, float], budget: int) -> Dict[str, int]:
    """Counts whose total value is close to `budget`, with each unit
    type getting the given share of the value."""
    tot = sum(mix.values())
    out = {}
    for n, w in mix.items():
        out[n] = max(1, int(round(budget * w / tot / _value(n))))
    return out


# ── what a fight is ───────────────────────────────────────────────────

@dataclass
class Fight:
    key: str                       # label of OUR army in tables
    ours: Dict[str, int]
    theirs: Dict[str, int]
    posture: str = "meet"          # meet | we_attack | they_attack
    up_us: int = 1                 # debug upgrade level for us
    up_them: int = 0
    control: str = "bot"           # bot | commit
    them_key: str = ""

    def gid(self) -> Tuple[int, int, str]:
        """Fights that can share one game (upgrades are per game)."""
        return (self.up_us, self.up_them, self.control)


@dataclass
class Hypothesis:
    name: str
    claim: str
    why: str
    fights: List[Fight] = field(default_factory=list)
    # verdict rule: the armies in `better` should beat those in `worse`
    better: Tuple[str, ...] = ()
    worse: Tuple[str, ...] = ()
    where: Tuple[str, ...] = ()    # postures the claim is about


B = 3000    # value of each army
WAVES_X = 1.8


def _scale(comp: Dict[str, int], x: float) -> Dict[str, int]:
    return {k: max(1, int(round(v * x))) for k, v in comp.items()}


def _ours() -> Dict[str, Dict[str, int]]:
    return {
        "marines":          fit({"MARINE": 1}, B),
        "marauders":        fit({"MARAUDER": 1}, B),
        "marine+marauder":  fit({"MARINE": 1, "MARAUDER": 1}, B),
        "marauder+medivac": fit({"MARAUDER": 0.75, "MEDIVAC": 0.25}, B),
        "marines+medivac":  fit({"MARINE": 0.75, "MEDIVAC": 0.25}, B),
        "bio+medivac":      fit({"MARINE": 0.4, "MARAUDER": 0.35,
                                 "MEDIVAC": 0.25}, B),
        "bio+tanks":        fit({"MARINE": 0.35, "MARAUDER": 0.3,
                                 "SIEGETANK": 0.35}, B),
        "marauder+tanks":   fit({"MARAUDER": 0.65, "SIEGETANK": 0.35}, B),
        "marine+tanks":     fit({"MARINE": 0.65, "SIEGETANK": 0.35}, B),
    }


def _zerg() -> Dict[str, Dict[str, int]]:
    return {
        "roach":       fit({"ROACH": 1}, B),
        "roach+hydra": fit({"ROACH": 0.6, "HYDRALISK": 0.4}, B),
        "ling+bane":   fit({"ZERGLING": 0.5, "BANELING": 0.5}, B),
        # the Harder AI's army at 10:00 in its Macro build (880 games,
        # Nov 28 2026): Roach 14.7, Baneling 11.5, Zergling 9.9,
        # Hydralisk 6.7 (Infestors left out: no spells here)
        "AI at 10:00": fit({"ROACH": 0.40, "BANELING": 0.24,
                            "ZERGLING": 0.08, "HYDRALISK": 0.28}, B),
    }


def _terran() -> Dict[str, Dict[str, int]]:
    return {
        # the Harder AI's Terran army at 10:00 (Macro/Power builds):
        # Marine 16-19, Marauder 10-12, Siege Tank 4.3, Medivac 2.4-3.2
        "AI line": fit({"MARINE": 0.27, "MARAUDER": 0.38,
                        "SIEGETANK": 0.35}, B),
    }


def hypotheses() -> List[Hypothesis]:
    ours, zerg, terran = _ours(), _zerg(), _terran()
    H: List[Hypothesis] = []

    def grid(o_keys, them_key, them, postures, **kw) -> List[Fight]:
        # In "waves" the enemy has WAVES_X times our value, in three
        # equal waves: with the same value every army won by 0.8-0.95
        # and nothing could be told apart.
        return [Fight(key=k, ours=ours[k],
                      theirs=(_scale(them, WAVES_X) if p == "waves"
                              else them),
                      posture=p, them_key=them_key, **kw)
                for p in postures for k in o_keys]

    all_o = ("marines", "marauders", "marine+marauder", "marauder+medivac",
             "bio+medivac", "bio+tanks", "marauder+tanks", "marine+tanks")
    H.append(Hypothesis(
        name="roach_marauder_vs_tank",
        claim="Against Roaches met in the open, Marauders (with Stim and "
              "Concussive) do better than an army of the same cost that "
              "includes Siege Tanks; tanks only pay off when they are "
              "already sieged.",
        why="Owner's reasoning: tanks are slow to get into position and "
            "Roaches are fast, so by the time a tank is in siege mode the "
            "Roaches are inside its range. Marauders do +10 to armoured "
            "(Roaches are armoured) and slow with Concussive.",
        fights=grid(all_o, "roach", zerg["roach"],
                    ("meet", "we_attack", "they_attack")),
        better=("marauders", "marauder+medivac"),
        worse=("bio+tanks", "marauder+tanks", "marine+tanks"),
        where=("meet", "we_attack")))
    H.append(Hypothesis(
        name="roach_hydra",
        claim="The same holds against Roach + Hydralisk.",
        why="Hydralisks are light and fragile (Marines and tank splash "
            "are good against them), so tanks may earn more here than "
            "against pure Roach.",
        fights=grid(all_o, "roach+hydra", zerg["roach+hydra"],
                    ("meet", "they_attack")),
        better=("marauders", "marauder+medivac", "bio+medivac"),
        worse=("bio+tanks", "marauder+tanks", "marine+tanks"),
        where=("meet",)))
    H.append(Hypothesis(
        name="ling_bane",
        claim="Against Zergling + Baneling, Marauders hold up and "
              "Marines melt; sieged tanks help only when the Zerg must "
              "come to us.",
        why="Banelings do 35 splash to light units (Marines), 20 to the "
            "armoured Marauder; Zerglings surround slow units.",
        fights=grid(all_o, "ling+bane", zerg["ling+bane"],
                    ("meet", "they_attack")),
        better=("marauders", "marauder+medivac", "marauder+tanks"),
        worse=("marines", "marine+tanks"),
        where=("meet", "they_attack")))
    H.append(Hypothesis(
        name="zerg_ai_army",
        claim="Against the army the Harder AI really has at 10:00, a "
              "Marauder-heavy army with Medivacs is our best of these.",
        why="That army is 40% Roach, 28% Hydralisk, 24% Baneling by "
            "value.",
        fights=grid(all_o, "AI at 10:00", zerg["AI at 10:00"],
                    ("meet", "we_attack", "they_attack")),
        better=("marauder+medivac", "bio+medivac", "marauders"),
        worse=("bio+tanks", "marine+tanks", "marines"),
        where=("meet", "we_attack")))
    H.append(Hypothesis(
        name="stim_matters",
        claim="Our infantry fights much better with its upgrades (Stim, "
              "Combat Shield, Concussive, +1/+1) than without, and the "
              "bot's fight control actually uses Stim.",
        why="Stim is +50% attack and move speed; the bot researches it "
            "in every game by 7:10. If control never presses it, that "
            "research is wasted.",
        fights=(grid(("marauders", "marine+marauder", "bio+medivac"),
                     "roach", zerg["roach"], ("meet",), up_us=0)
                + grid(("marauders", "marine+marauder", "bio+medivac"),
                       "roach", zerg["roach"], ("meet",), up_us=1)
                + grid(("marauders", "marine+marauder", "bio+medivac"),
                       "roach", zerg["roach"], ("meet",), up_us=1,
                       control="commit")),
        where=("meet",)))
    plain = ("marines", "marine+marauder", "marauders")
    medic = ("marines+medivac", "bio+medivac", "marauder+medivac")
    for nm, ctrls, claim in (
            ("medivac_stim", ("commit", "bot+stim"),
             "With Stim in use, an infantry army that spends a quarter of "
             "its value on Medivacs does better than the same value of "
             "infantry alone - most clearly when it has to fight several "
             "waves in a row."),
            ("medivac_without_stim", ("amove",),
             "Without Stim the same Medivacs are worth less (this is how "
             "the bot has been fighting: Stim researched, never used).")):
        fs: List[Fight] = []
        for ctrl in ctrls:
            for tk in ("roach+hydra", "AI at 10:00"):
                fs += grid(plain + medic, tk, zerg[tk], ("meet", "waves"),
                           control=ctrl)
        H.append(Hypothesis(
            name=nm, claim=claim,
            why="Owner: Medivac plus Stim is the standard expert way to "
                "fight with infantry. Stim costs 10 HP (Marine) or 20 "
                "(Marauder) for +50% fire rate and speed; Medivacs give "
                "the HP back, so the army can Stim every fight. Expert "
                "Terrans keep about one Medivac per five infantry.",
            fights=fs, better=medic, worse=plain, where=("meet", "waves")))
    # how we fight, same armies: today's control, today's + Stim, plain
    # attack-move + Stim, and the per-unit controller
    std_armies = ("marine+marauder", "bio+medivac", "marauder+medivac",
                  "marines+medivac", "bio+tanks")
    fs = []
    for ctrl in ("bot", "bot+stim", "commit", "machine"):
        for tk in ("roach+hydra", "AI at 10:00", "ling+bane"):
            fs += grid(std_armies, tk, zerg[tk], ("meet", "waves"),
                       control=ctrl)
    H.append(Hypothesis(
        name="machine_micro",
        claim="Per-unit control (Stim discipline, no-overkill focus fire, "
              "step-and-shoot, kiting, Medivac handling, rotating the "
              "wounded, Baneling splits) wins the same fights by more "
              "than the control the bot uses today.",
        why="Owner: manage the units the way only a fast computer can. "
            "Today's control picks one action for the whole army and "
            "never used Stim.",
        fights=fs))
    fs = []
    for ctrl in ("machine", "machine-stim", "machine-focus",
                 "machine-stutter", "machine-kite", "machine-medivac",
                 "machine-rotate", "machine-split"):
        for tk in ("roach+hydra", "AI at 10:00", "ling+bane"):
            fs += grid(("bio+medivac", "marauder+medivac"), tk, zerg[tk],
                       ("meet", "waves"), control=ctrl)
    H.append(Hypothesis(
        name="machine_parts",
        claim="Each part of the per-unit controller earns its place: "
              "switching it off lowers the result.",
        why="A part that does not help is removed; nothing is kept on "
            "faith.",
        fights=fs))
    # ── the groupings both sides really field ──────────────────────
    # Enemy: the Harder AI's army at 10:00 in its Macro build (880
    # games, Nov 28 2026; spellcasters and mines left out). Ours: what
    # the bot had at 10:00 against that race, and combined-arms
    # alternatives of about the same value.
    z10 = {"ROACH": 15, "BANELING": 11, "ZERGLING": 10, "HYDRALISK": 7}
    ours_z = {
        "ours today (vs Z)":    {"MARINE": 45, "MARAUDER": 6,
                                 "SIEGETANK": 1, "MEDIVAC": 3},
        "marine-marauder-medivac": {"MARINE": 30, "MARAUDER": 10,
                                    "MEDIVAC": 6},
        "marauder+medivac+viking": {"MARAUDER": 20, "MEDIVAC": 4,
                                    "VIKINGFIGHTER": 2},
        "MMM + tanks":          {"MARINE": 26, "MARAUDER": 6, "MEDIVAC": 4,
                                 "SIEGETANK": 4},
        "marine+tank+medivac":  {"MARINE": 40, "SIEGETANK": 4,
                                 "MEDIVAC": 4},
        "MMM + hellions":       {"MARINE": 26, "MARAUDER": 8, "MEDIVAC": 4,
                                 "HELLION": 8},
    }
    fs = []
    for ctrl in ("commit", "machine"):
        for upt in (0, 1):
            for p in ("meet", "we_attack", "they_attack", "waves"):
                for k, comp in ours_z.items():
                    fs.append(Fight(
                        key=k, ours=comp,
                        theirs=_scale(z10, WAVES_X) if p == "waves" else z10,
                        posture=p, control=ctrl, up_them=upt,
                        them_key="Zerg AI army at 10:00"))
    H.append(Hypothesis(
        name="groups_vs_zerg",
        claim="Against the mixed Zerg army the AI really has at 10:00 "
              "(Roach, Baneling, Zergling, Hydralisk), a Marauder-heavy "
              "group with Medivacs and some air cover does better than "
              "the Marine mass the bot builds today, and tanks do not "
              "help unless the Zerg come to us.",
        why="Owner: tanks are too slow to set up against fast Zerg; "
            "Marauders with all upgrades plus air cover are best. Tested "
            "with whole groups, not single unit types, with and without "
            "the Zerg's own upgrades (Roach and Zergling speed, +1).",
        fights=fs,
        better=("marauder+medivac+viking", "marine-marauder-medivac"),
        worse=("ours today (vs Z)", "MMM + tanks", "marine+tank+medivac"),
        where=("meet", "we_attack", "waves")))
    t10 = {"MARINE": 16, "MARAUDER": 10, "SIEGETANK": 4, "HELLION": 3,
           "MEDIVAC": 2, "VIKINGFIGHTER": 2}
    t10_sieged = {("SIEGETANKSIEGED" if k == "SIEGETANK" else k): v
                  for k, v in t10.items()}
    ours_t = {
        "ours today (vs T)":   {"MARINE": 35, "MARAUDER": 8, "SIEGETANK": 6,
                                "MEDIVAC": 2, "VIKINGFIGHTER": 2},
        "marine-marauder-medivac": {"MARINE": 44, "MARAUDER": 14,
                                    "MEDIVAC": 6},
        "marine+tank+viking":  {"MARINE": 40, "SIEGETANK": 7, "MEDIVAC": 2,
                                "VIKINGFIGHTER": 4},
        "bio+tank+banshee":    {"MARINE": 30, "MARAUDER": 6, "SIEGETANK": 4,
                                "BANSHEE": 6, "MEDIVAC": 2},
        "bio+banshee":         {"MARINE": 40, "MARAUDER": 8, "BANSHEE": 8,
                                "MEDIVAC": 2},
        "marine+marauder+tank+medivac": {"MARINE": 30, "MARAUDER": 14,
                                    "SIEGETANK": 5, "MEDIVAC": 4},
    }
    fs = []
    for ctrl in ("commit", "machine"):
        for k, comp in ours_t.items():
            fs.append(Fight(key=k, ours=comp, theirs=t10_sieged,
                            posture="we_attack", control=ctrl,
                            them_key="Terran AI army at 10:00 (sieged)"))
            fs.append(Fight(key=k, ours=comp, theirs=t10, posture="meet",
                            control=ctrl,
                            them_key="Terran AI army at 10:00"))
            fs.append(Fight(key=k, ours=comp, theirs=t10,
                            posture="they_attack", control=ctrl,
                            them_key="Terran AI army at 10:00"))
    H.append(Hypothesis(
        name="groups_vs_terran",
        claim="Against the Terran army the AI really has at 10:00 "
              "(Marines, Marauders, four tanks, Hellions, two Vikings), "
              "a group with Banshees breaks its sieged line at least "
              "cost; infantry and Medivacs alone is the worst way in.",
        why="Owner's tank policy (do not march infantry into tanks, "
            "pivot to Banshees) against experts' practice (tanks and "
            "Vikings). Whole groups on both sides.",
        fights=fs,
        better=("bio+tank+banshee", "bio+banshee"),
        worse=("marine-marauder-medivac",),
        where=("we_attack",)))
    fs = []
    col_armies = {k: ours_z[k] for k in (
        "marine-marauder-medivac", "MMM + tanks", "marine+tank+medivac",
        "marauder+medivac+viking")}
    for ctrl in ("commit", "machine", "machine-form"):
        for upt in (0, 1):
            for p in ("meet", "column"):
                for k, comp in col_armies.items():
                    fs.append(Fight(key=k, ours=comp, theirs=z10, posture=p,
                                    control=ctrl, up_them=upt,
                                    them_key="Zerg AI army at 10:00"))
    H.append(Hypothesis(
        name="strung_out",
        claim="When our army is caught strung out on the march, groups "
              "with Siege Tanks lose their edge over tank-less groups "
              "(the tanks are at the back and not sieged in time), and "
              "waiting to arrive together wins part of it back.",
        why="Owner: tanks are slow to get into position against fast "
            "Zerg. The first arena pass spawned armies already together, "
            "which hides exactly this.",
        fights=fs,
        better=("marine-marauder-medivac", "marauder+medivac+viking"),
        worse=("MMM + tanks", "marine+tank+medivac"),
        where=("column",)))
    # the planner in the real game, against reflexes alone
    pt = [
        ("even Roach/Hydra", {"MARINE": 30, "MARAUDER": 10, "MEDIVAC": 6},
         {"ROACH": 22, "HYDRALISK": 12}, "meet", 1),
        ("strung out", {"MARINE": 40, "SIEGETANK": 4, "MEDIVAC": 4},
         z10, "column", 1),
        ("Zergling/Baneling", {"MARINE": 45, "MEDIVAC": 4},
         {"ZERGLING": 60, "BANELING": 20}, "meet", 1),
        ("outnumbered", {"MARINE": 20, "MARAUDER": 6, "MEDIVAC": 2},
         {"ROACH": 16, "HYDRALISK": 9, "ZERGLING": 10}, "meet", 1),
    ]
    fs = []
    for ctrl in ("machine", "plan"):
        for nm, o, t_, p, upt in pt:
            fs.append(Fight(key=ctrl, ours=o, theirs=t_, posture=p,
                            control=ctrl, up_them=upt, them_key=nm))
    au = []
    hydra = {"ROACH": 10, "HYDRALISK": 24}
    for ctrl in ("machine", "machine+up"):
        for nm, o, t_, p, upt in pt:
            au.append(Fight(key=ctrl, ours=o, theirs=t_, posture=p,
                            control=ctrl, up_them=1, them_key=nm))
        au.append(Fight(key=ctrl, ours={"MARINE": 20, "MARAUDER": 16,
                                        "MEDIVAC": 5}, theirs=hydra,
                        posture="meet", control=ctrl, up_them=1,
                        them_key="Hydralisk-heavy"))
        au.append(Fight(key=ctrl, ours={"MARINE": 30, "MARAUDER": 10,
                                        "MEDIVAC": 6}, theirs=z10,
                        posture="meet", control=ctrl, up_them=1,
                        them_key="Zerg AI army"))
        # the cost of the assumption when it is wrong
        au.append(Fight(key=ctrl, ours={"MARINE": 30, "MARAUDER": 10,
                                        "MEDIVAC": 6},
                        theirs={"ROACH": 22, "HYDRALISK": 12},
                        posture="meet", control=ctrl, up_them=0,
                        them_key="even Roach/Hydra, not upgraded"))
        au.append(Fight(key=ctrl, ours={"MARINE": 45, "MEDIVAC": 4},
                        theirs={"ZERGLING": 60, "BANELING": 20},
                        posture="meet", control=ctrl, up_them=0,
                        them_key="Zergling/Baneling, not upgraded"))
    H.append(Hypothesis(
        name="assume_upgrades",
        claim="The per-unit controller does better when it judges enemy "
              "reach and speed as if upgraded.",
        why="The game reports an enemy's reach and speed without its "
            "upgrades; the controller then kites Hydralisks it cannot "
            "out-range and Zerglings it cannot outrun, and loses shots.",
        fights=au, better=("machine+up",), worse=("machine",),
        where=("meet", "column")))
    H.append(Hypothesis(
        name="assume_range",
        claim="Judging only the enemy's REACH as if upgraded keeps the "
              "gain against Hydralisks without the loss against "
              "Zerglings and Banelings.",
        why="Assuming speed upgrades too cost 0.31 against Zerglings "
            "and Banelings: stepping back from Zerglings pays even "
            "though they are faster.",
        fights=[Fight(key="machine+upr", ours=x.ours, theirs=x.theirs,
                      posture=x.posture, up_us=x.up_us, up_them=x.up_them,
                      control="machine+upr", them_key=x.them_key)
                for x in au if x.control == "machine"],
        better=("machine+upr",), worse=("machine",),
        where=("meet", "column")))
    H.append(Hypothesis(
        name="plays_test",
        claim="A few plain manoeuvres at contact (gather, gather while "
              "giving ground, fall back, hold) help in some fights, the "
              "simulator can tell which, and choosing by simulator beats "
              "the controller alone.",
        why="The free-form planner helped only where a manoeuvre was "
            "needed and over-rated its plans by 0.3; a short menu is "
            "fast enough for a real game and can be checked play by "
            "play against the simulator.",
        fights=[Fight(key=c, ours=x.ours, theirs=x.theirs,
                      posture=x.posture, up_us=x.up_us, up_them=x.up_them,
                      control=c, them_key=x.them_key)
                for x in fs if x.control == "machine"
                for c in ("machine", "play-gather", "play-gather_back",
                          "play-fall_back", "play-hold", "playbook")],
        better=("playbook",), worse=("machine",),
        where=("meet", "column")))
    H.append(Hypothesis(
        name="planner_test",
        claim="Steering the per-unit controller with the diffusion "
              "planner does better in the real game than the controller "
              "alone.",
        why="In the simulator it does; whether the simulator is true "
            "enough about manoeuvres is the question.",
        fights=fs, better=("plan",), worse=("machine",),
        where=("meet", "column")))
    tvt = {
        "marine+marauder":  ours["marine+marauder"],
        "bio+medivac":      ours["bio+medivac"],
        "bio+tanks":        ours["bio+tanks"],
        "marine+tanks":     ours["marine+tanks"],
        "bio+banshee":      fit({"MARINE": 0.4, "MARAUDER": 0.25,
                                 "BANSHEE": 0.35}, B),
        "bio+tank+viking":  fit({"MARINE": 0.35, "MARAUDER": 0.1,
                                 "SIEGETANK": 0.35,
                                 "VIKINGFIGHTER": 0.2}, B),
        "bio+tank+banshee": fit({"MARINE": 0.35, "SIEGETANK": 0.35,
                                 "BANSHEE": 0.3}, B),
    }
    line = dict(terran["AI line"])
    line_sieged = {("SIEGETANKSIEGED" if k == "SIEGETANK" else k): v
                   for k, v in line.items()}
    H.append(Hypothesis(
        name="tank_line",
        claim="A sieged Terran line (Marines, Marauders, tanks) is "
              "broken at least cost with Banshees in the army; infantry "
              "alone is the worst way in.",
        why="Owner's policy: do not march infantry into tanks, pivot to "
            "Banshees. Tanks cannot shoot up; Liquipedia: 'breaking "
            "sieged tanks without aircraft is hardly imaginable'. "
            "Experts, though, build tanks and Vikings, not Banshees.",
        fights=([Fight(key=k, ours=v, theirs=line_sieged,
                       posture="we_attack", them_key="AI line (sieged)")
                 for k, v in tvt.items()]
                + [Fight(key=k, ours=v, theirs=line, posture="they_attack",
                         them_key="AI line") for k, v in tvt.items()]),
        better=("bio+banshee", "bio+tank+banshee"),
        worse=("marine+marauder", "bio+medivac"),
        where=("we_attack",)))
    return H


# ── the two players ───────────────────────────────────────────────────

def _run_game(fights: List[Fight], reps: int, out_path: str,
              tag: str) -> None:
    """One SC2 game: every fight in `fights` (all with the same upgrade
    levels and control) `reps` times. Appends rows to out_path."""
    os.environ.setdefault("W_USE_SMPC", "1")
    os.environ.setdefault("W_TANK_SIEGE", "1")
    from sc2 import maps
    from sc2.bot_ai import BotAI
    from sc2.data import Race
    from sc2.ids.ability_id import AbilityId
    from sc2.ids.buff_id import BuffId
    from sc2.ids.unit_typeid import UnitTypeId as U
    from sc2.main import run_game
    from sc2.player import Bot
    from sc2.position import Point2
    from .micro_dispatcher import MicroDispatcher
    from .micro_machine import MachineMicro
    from . import micro_primitives
    from .macro_bot import MacroBot

    up_us, up_them, control = fights[0].gid()
    # "bot" = the fight control as it runs in games today (no Stim);
    # "bot+stim" = the same with W_SMPC_STIM=1
    os.environ["W_SMPC_STIM"] = "1" if control == "bot+stim" else "0"
    # The arena calls the machine controller itself (self.mm); the
    # dispatcher must stay on the old route so that "bot" keeps meaning
    # the fight control without it.
    os.environ["W_MICRO_MACHINE"] = "0"
    # "machine+up" = the machine controller judging enemy reach and
    # speed as if upgraded (W_MM_ASSUME_UP)
    os.environ["W_MM_ASSUME_UP"] = ("1" if control.endswith("+up") else
                                    "range" if control.endswith("+upr")
                                    else "0")
    # "machine" = mining/micro_machine.py; "machine-kite-rotate" runs it
    # with those parts switched off
    # "plan" = the machine controller steered by the model-based
    # diffusion planner (mining/planner.py), re-planned every 3 s
    # "play-NAME" = the machine controller, with manoeuvre NAME of the
    # playbook (mining/planner.py PLAYS) made once at contact;
    # "playbook" = the simulator chooses between fighting and a play
    if (control.startswith("machine") or control == "plan"
            or control.startswith("play")):
        off = control.replace("+upr", "").replace("+up", "").split("-")[1:]
        for part in ("stim", "focus", "stutter", "kite", "medivac",
                     "rotate", "split", "form", "dive"):
            os.environ["W_MM_" + part.upper()] = "0" if part in off else "1"
    sched = [(f, r) for f in fights for r in range(reps)]

    class Shared:
        state = "BOOT"       # BOOT NEXT SPAWN FIGHT CLEAR DONE
        i = -1
        fight: Optional[Fight] = None
        us_center = None
        them_center = None
        t0 = 0.0
        us_ready = False
        them_ready = False
        engaged = False
        us_home = None

    S = Shared()

    def is_army(u) -> bool:
        return (not u.is_structure
                and u.type_id.name.upper() not in (
                    "SCV", "DRONE", "PROBE", "MULE", "LARVA", "EGG",
                    "OVERLORD", "BROODLING", "LOCUSTMP", "AUTOTURRET",
                    "KD8CHARGE"))

    def fighters(units) -> list:
        return [u for u in units if is_army(u)
                and u.type_id.name.upper() not in NONFIGHTERS]

    def centre(units) -> Optional[Point2]:
        us = list(units)
        if not us:
            return None
        return Point2((sum(u.position.x for u in us) / len(us),
                       sum(u.position.y for u in us) / len(us)))

    def comp_of(units) -> Dict[str, int]:
        c: Dict[str, int] = {}
        for u in units:
            if is_army(u):
                n = _ALIAS.get(u.type_id.name.upper(), u.type_id.name.upper())
                c[n] = c.get(n, 0) + 1
        return c

    def tank_rule(bot) -> None:
        try:
            MacroBot._tank_siege(bot)
        except Exception as e:
            if int(bot.time) % 20 == 0:
                print(f"[arena] tank rule raised {e}")

    class Us(BotAI):
        def __init__(self):
            super().__init__()
            self.micro = MicroDispatcher()
            self.mm = MachineMicro()
            self.planner = None
            self.playbook = None
            self._played = False
            self._contact = None
            self.cur_plan = None
            self._plan_t = -1e9
            self._plan_log = []
            self._ups = 0
            self._stim_seen = 0
            self._stim_possible = 0
            self._last_dmg_t = 0.0
            self._last_tot = None
            self._start_us: Dict[str, int] = {}
            self._start_them: Dict[str, int] = {}
            self._retreated = False

        async def _spawn(self, comp, where: Point2, owner: int,
                         facing: float, column: bool = False) -> None:
            # a block per unit type, tanks at the back; `column` strings
            # the army out along its line of march, 3.5 per block, the
            # way it arrives after crossing the map
            order = sorted(comp.items(), key=lambda kv: (
                kv[0].startswith("SIEGETANK"), kv[0] == "MEDIVAC"))
            row = 0
            j = 0
            for name, n in order:
                back = 3.0 if name.startswith("SIEGETANK") else (
                    2.0 if name == "MEDIVAC" else 0.0)
                left = n
                while left > 0:
                    k = min(left, 10 if not column else 6)
                    if column:
                        pos = Point2((where.x - facing * 3.5 * j, where.y))
                    else:
                        pos = Point2((where.x - facing * back,
                                      where.y + (row - 1.5) * 2.2))
                    await self.client.debug_create_unit(
                        [[getattr(U, name), k, pos, owner]])
                    left -= k
                    row = (row + 1) % 4
                    j += 1

        async def on_step(self, iteration: int):
            c = self.game_info.map_center
            if S.state == "BOOT":
                if iteration == 0:
                    await self.client.debug_show_map()
                    if self.workers:
                        await self.client.debug_kill_unit(self.workers)
                    return
                if self._ups < up_us:
                    await self.client.debug_upgrade()
                    self._ups += 1
                    return
                if iteration > 12 and S.them_ready:
                    S.state = "NEXT"
                return
            if S.state == "NEXT":
                S.i += 1
                if S.i >= len(sched):
                    S.state = "DONE"
                    await self.client.leave()
                    return
                f, _ = sched[S.i]
                S.fight = f
                gap = {"meet": 26.0, "we_attack": 30.0, "column": 26.0,
                       "they_attack": 30.0, "waves": 38.0}[f.posture]
                S.us_center = Point2((c.x - gap / 2, c.y))
                S.them_center = Point2((c.x + gap / 2, c.y))
                ours = dict(f.ours)
                if f.posture == "they_attack" and "SIEGETANK" in ours:
                    ours["SIEGETANKSIEGED"] = ours.pop("SIEGETANK")
                await self._spawn(ours, S.us_center, 1, +1.0,
                                  column=(f.posture == "column"))
                await self._spawn(f.theirs, S.them_center, 2, -1.0)
                S.t0 = self.time
                S.engaged = False
                S.us_home = S.us_center
                S.state = "SPAWN"
                return
            mine = [u for u in self.units if is_army(u)]
            theirs = [u for u in self.enemy_units if is_army(u)]
            if S.state == "SPAWN":
                f = S.fight
                want_u = sum(f.ours.values())
                want_t = sum(f.theirs.values())
                if ((len(mine) >= want_u and len(theirs) >= want_t)
                        or self.time - S.t0 > 4.0):
                    if len(mine) < 0.8 * want_u or len(theirs) < 0.8 * want_t:
                        print(f"[arena] spawn short: {len(mine)}/{want_u} "
                              f"{len(theirs)}/{want_t}")
                    self._start_us = comp_of(mine)
                    self._start_them = comp_of(theirs)
                    self._stim_seen = self._stim_possible = 0
                    self._last_dmg_t = self.time
                    self._last_tot = None
                    self._retreated = False
                    self.cur_plan = None
                    self._played = False
                    self._plan_t = -1e9
                    self._plan_log = []
                    self._contact = None
                    S.t0 = self.time
                    S.state = "FIGHT"
                return
            if S.state == "FIGHT":
                f = S.fight
                t = self.time - S.t0
                mf, tf = fighters(mine), fighters(theirs)
                tot = (sum(u.health + u.shield for u in mine)
                       + sum(u.health + u.shield for u in theirs))
                if self._last_tot is None or tot < self._last_tot - 1:
                    self._last_dmg_t = self.time
                self._last_tot = tot
                quiet = self.time - self._last_dmg_t
                waves = f.posture == "waves"
                if (not mf or not tf or t > (170.0 if waves else 120.0)
                        or (t > 20.0 and quiet > (32.0 if waves else 15.0))):
                    await self._finish(mine, theirs, t, quiet)
                    return
                # stim bookkeeping
                bio = [u for u in mine if u.type_id in (U.MARINE, U.MARAUDER)]
                if bio:
                    self._stim_possible += 1
                    if any(BuffId.STIMPACK in u.buffs
                           or BuffId.STIMPACKMARAUDER in u.buffs for u in bio):
                        self._stim_seen += 1
                uc = centre(mf) or S.us_center
                tc = centre(tf) or S.them_center
                army = self.units.filter(is_army)
                medics = [u for u in army if u.type_id == U.MEDIVAC]
                tick = iteration % 6 == 0
                if waves:
                    # we hold our ground and fight what comes
                    close = [e for e in tf if e.distance_to(uc) < 18.0]
                    S.us_center = uc
                    if not close:
                        for u in army:
                            if u.type_id == U.MEDIVAC:
                                if tick:
                                    u.attack(uc)
                            elif (u.distance_to(S.us_home) > 5.0
                                  and (tick or u.is_idle)):
                                u.attack(S.us_home)
                        return
                    tc = centre(close)
                else:
                    S.us_center, S.them_center = uc, tc
                    near = min((u.distance_to(tc) for u in mf), default=99.0)
                    if near < 16.0:
                        S.engaged = True
                    if not S.engaged:
                        if f.posture == "they_attack":
                            return              # we stand
                        # walking in: one body, Medivacs behind it
                        for u in army:
                            if u.type_id == U.MEDIVAC:
                                if tick:
                                    u.move(uc)
                            elif tick or u.is_idle:
                                u.attack(tc)
                        return
                if os.environ.get("ARENA_DEBUG") and iteration % 6 == 0:
                    def _sp(us):
                        us = [u for u in us if u.type_id == U.MARINE]
                        if len(us) < 2:
                            return 0.0
                        cx = sum(u.position.x for u in us) / len(us)
                        cy = sum(u.position.y for u in us) / len(us)
                        return sum(((u.position.x - cx) ** 2 + (u.position.y - cy) ** 2) ** 0.5 for u in us) / len(us)
                    print(f"[dbg] t={t:.1f} ours={comp_of(mine)} theirs={comp_of(theirs)} "
                          f"marine spread={_sp(mine):.1f} front gap={min((u.distance_to(tc) for u in mf), default=99):.1f} "
                          f"mm={getattr(self.mm, 'counts', {})}")
                if self._contact is None:
                    # the position when the fight starts, for fitting the
                    # simulator on real positions (mining/fightsim.py fit)
                    try:
                        self._contact = dict(
                            t=round(t, 2),
                            units=[{k: (round(v, 2) if isinstance(v, float)
                                        else v) for k, v in u.items()
                                    if k != "tag"} for u in self._live(
                                army, self.enemy_units.filter(is_army))])
                    except Exception:
                        self._contact = {}
                tank_rule(self)
                acted = set()
                if f.control in ("bot", "bot+stim"):
                    try:
                        acted = self.micro.step(self, army, tc,
                                                skip_tags=set())
                    except Exception as e:
                        if iteration % 50 == 0:
                            print(f"[arena] micro raised {e}")
                    ph = str(self.micro.last_phase())
                    if "RETREAT" in ph.upper():
                        self._retreated = True
                elif f.control == "commit":
                    try:
                        micro_primitives.stim_on_contact(
                            self, army, self.enemy_units.filter(is_army))
                    except Exception:
                        pass
                elif f.control == "plan" or f.control.startswith("play"):
                    try:
                        acted = self._plan_step(army, tf, tc)
                    except Exception as e:
                        if iteration % 20 == 0:
                            print(f"[arena] planner raised "
                                  f"{type(e).__name__}: {e}")
                elif f.control.startswith("machine"):
                    try:
                        _t0 = _time.perf_counter()
                        acted = self.mm.step(
                            self, army, self.enemy_units.filter(is_army), tc)
                        if os.environ.get("ARENA_DEBUG"):
                            self._mm_ms = getattr(self, "_mm_ms", [])
                            self._mm_ms.append(
                                (_time.perf_counter() - _t0) * 1000.0)
                            if len(self._mm_ms) % 20 == 0:
                                ms = sorted(self._mm_ms[-20:])
                                print(f"[dbg] machine step ms median "
                                      f"{ms[10]:.1f} max {ms[-1]:.1f} "
                                      f"units {army.amount} vs "
                                      f"{len(theirs)}")
                    except Exception as e:
                        if iteration % 50 == 0:
                            print(f"[arena] machine micro raised "
                                  f"{type(e).__name__}: {e}")
                for u in army:
                    if u.tag in acted or u.type_id == U.SIEGETANKSIEGED:
                        continue
                    if u.is_idle or iteration % 12 == 0:
                        if u.type_id == U.MEDIVAC:
                            u.attack(uc)        # scan-move: it heals
                        else:
                            u.attack(tc)
                return
            if S.state == "CLEAR":
                left = mine + theirs
                if left:
                    await self.client.debug_kill_unit([u.tag for u in left])
                    S.t0 = self.time
                elif self.time - S.t0 > 1.5:
                    S.state = "NEXT"
                return

        # ── the planner in the loop ─────────────────────────────────
        @staticmethod
        def _group(u):
            if u.type_id == U.MEDIVAC:
                return None
            if u.type_id in (U.SIEGETANK, U.SIEGETANKSIEGED):
                return 1
            return 2 if u.is_flying else 0

        def _live(self, army, foes):
            from .fightsim import UNITS as _SIM_UNITS
            out = []
            for side, group in ((0, army), (1, foes)):
                for u in group:
                    nm = u.type_id.name.upper()
                    if nm not in _SIM_UNITS:
                        continue
                    d = dict(name=nm, side=side, x=float(u.position.x),
                             y=float(u.position.y),
                             hp=float(u.health + u.shield),
                             cd=float(u.weapon_cooldown) / 22.4, tag=u.tag)
                    if nm == "MEDIVAC":
                        d["energy"] = float(u.energy)
                        if os.environ.get("ARENA_DEBUG") and not getattr(
                                self, "_dbg_energy", False):
                            self._dbg_energy = True
                            print(f"[dbg] medivac energy {u.energy} "
                                  f"max {u.energy_max}")
                    if (BuffId.STIMPACK in u.buffs
                            or BuffId.STIMPACKMARAUDER in u.buffs):
                        d["stim"] = 5.0
                    out.append(d)
            return out

        def _plan_step(self, army, foes, tc) -> set:
            """Re-plan every 3 s from the live position, then: a unit
            that is off its place in the plan, or has no enemy close,
            walks to its place; everyone else fights by reflex."""
            import numpy as _np
            import torch as _torch
            from .planner import Planner
            from .fightsim import Sim
            f = S.fight
            enemies = self.enemy_units.filter(is_army)
            if f.control.startswith("play"):
                self._play_decide(army, enemies)
                P = None
            else:
                if self.planner is None:
                    self.planner = Planner()
                P = self.planner
            if P is not None and self.time - self._plan_t >= 3.0:
                self._plan_t = self.time
                live = self._live(army, enemies)
                if (sum(1 for u in live if u["side"] == 0) >= 2
                        and sum(1 for u in live if u["side"] == 1) >= 2):
                    if os.environ.get("ARENA_DUMP") and not getattr(
                            self, "_dumped", False):
                        self._dumped = True
                        json.dump(dict(live=live, up_us=f.up_us,
                                       up_them=f.up_them,
                                       t=self.time - S.t0),
                                  open(os.environ["ARENA_DUMP"], "w"))
                    base = Sim(None, None, units=live, up_us=f.up_us,
                               up_them=f.up_them, ctrl_us="machine", B=1,
                               device="cuda" if _torch.cuda.is_available()
                               else "cpu")
                    warm = (self.cur_plan or {}).get("Y")
                    res = P.plan(lambda B, seed: base.fork(
                        0, B, jitter=0.15, seed=seed), warm=warm)
                    self._plan_log.append(
                        (round(self.time - S.t0, 1), bool(res["use_plan"]),
                         round(res["margin"], 2),
                         round(res["reflex_margin"], 2),
                         round(res["seconds"], 1)))
                    if res["use_plan"]:
                        wp, leash = P.decode(res["plan"].view(1, -1))
                        c0, cnt = _np.zeros((3, 2)), _np.zeros(3)
                        for u in army:
                            g = self._group(u)
                            if g is not None:
                                c0[g] += (u.position.x, u.position.y)
                                cnt[g] += 1
                        c0 /= _np.maximum(cnt, 1)[:, None]
                        off = {u.tag: _np.array([u.position.x, u.position.y])
                               - c0[self._group(u)]
                               for u in army if self._group(u) is not None}
                        self.cur_plan = dict(
                            Y=res["plan"], wp=wp[0].numpy(),
                            leash=leash[0].numpy(), c0=c0, off=off,
                            t0=self.time, H=P.H, sq=_np.ones(3))
                        if os.environ.get("ARENA_DEBUG"):
                            print(f"[plan] t={self.time - S.t0:.1f} "
                                  f"{res['text']}  sim {res['margin']:+.2f} "
                                  f"vs reflex {res['reflex_margin']:+.2f} "
                                  f"({res['seconds']:.1f}s)")
                    else:
                        self.cur_plan = None
            walkers = set()
            pl = self.cur_plan
            if pl is not None and enemies:
                K = pl["wp"].shape[1]
                a = min(max((self.time - pl["t0"]) / pl["H"] * K, 0.0),
                        K - 1e-6)
                k0 = int(a)
                pts = _np.concatenate([_np.zeros((3, 1, 2)), pl["wp"]], axis=1)
                disp = pts[:, k0] + (a - k0) * (pts[:, k0 + 1] - pts[:, k0])
                for u in army:
                    g = self._group(u)
                    o = pl["off"].get(u.tag)
                    if g is None or o is None or u.type_id == U.SIEGETANKSIEGED:
                        continue
                    goal = pl["c0"][g] + disp[g] + pl["sq"][g] * o
                    tether = float(_np.hypot(u.position.x - goal[0],
                                             u.position.y - goal[1]))
                    e = enemies.closest_to(u)
                    rng = u.air_range if e.is_flying else u.ground_range
                    close = u.distance_to(e) <= rng + u.radius + e.radius + 4.0
                    if not (close and tether <= pl["leash"][g]):
                        if tether > 0.4:
                            u.move(Point2((float(goal[0]), float(goal[1]))))
                        walkers.add(u.tag)
            acted = self.mm.step(self, army, enemies, tc, skip_tags=walkers)
            return set(acted) | walkers

        def _play_decide(self, army, enemies) -> None:
            """Playbook controls. "play-NAME": make that play once, at
            contact. "playbook": ask the simulator, at contact and again
            3 s after each answer, whether a play beats fighting on."""
            import numpy as _np
            import torch as _torch
            from .planner import Playbook
            from .fightsim import Sim
            f = S.fight
            if self.playbook is None:
                self.playbook = Playbook()
            PB = self.playbook
            if self.cur_plan is not None:
                if self.time - self.cur_plan["t0"] >= PB.H:
                    self.cur_plan = None            # the play is over
                    self._plan_t = self.time - 3.0
                return
            if not enemies or not army:
                return
            if f.control.startswith("play-"):
                if self._played:
                    return
                self._played = True
                name = f.control[5:]
                self._plan_log.append((round(self.time - S.t0, 1), name))
            else:
                if self.time - self._plan_t < 3.0:
                    return
                self._plan_t = self.time
                live = self._live(army, enemies)
                if (sum(1 for u in live if u["side"] == 0) < 2
                        or sum(1 for u in live if u["side"] == 1) < 2):
                    return
                base = Sim(None, None, units=live, up_us=f.up_us,
                           up_them=f.up_them, ctrl_us="machine", B=1,
                           device="cuda" if _torch.cuda.is_available()
                           else "cpu")
                res = PB.choose(lambda B, seed: base.fork(
                    0, B, jitter=0.15, seed=seed), seed=len(self._plan_log))
                name = res["play"]
                self._plan_log.append(
                    (round(self.time - S.t0, 1), name or "fight",
                     round(res["gain"], 2),
                     {k: round(v, 2) for k, v in res["margins"].items()},
                     round(res["seconds"], 2)))
                if os.environ.get("ARENA_DEBUG"):
                    print(f"[play] t={self.time - S.t0:.1f} "
                          f"{name or 'fight'} gain {res['gain']:+.2f} "
                          f"{self._plan_log[-1][3]} ({res['seconds']:.2f}s)")
                if name is None:
                    return
            c0, cnt = _np.zeros((3, 2)), _np.zeros(3)
            for u in army:
                g = self._group(u)
                if g is not None:
                    c0[g] += (u.position.x, u.position.y)
                    cnt[g] += 1
            mine_c = c0.sum(axis=0) / max(1.0, cnt.sum())
            c0 /= _np.maximum(cnt, 1)[:, None]
            ec = enemies.center
            ax = _np.array([ec.x, ec.y]) - mine_c
            ax = ax / max(1e-3, float(_np.hypot(ax[0], ax[1])))
            off = {u.tag: _np.array([u.position.x, u.position.y])
                   - c0[self._group(u)]
                   for u in army if self._group(u) is not None}
            wp, leash, sq = PB.arrays(name, ax)
            self.cur_plan = dict(Y=None, wp=wp.numpy(), leash=leash.numpy(),
                                 sq=sq.numpy(), c0=c0, off=off, t0=self.time,
                                 H=PB.H)

        async def _finish(self, mine, theirs, t, quiet) -> None:
            f, rep = sched[S.i]
            end_us, end_them = comp_of(mine), comp_of(theirs)
            v_us0, v_them0 = army_value(self._start_us), army_value(
                self._start_them)
            v_us1, v_them1 = army_value(end_us), army_value(end_them)
            mf, tf = fighters(mine), fighters(theirs)
            win = ("us" if mf and not tf else "them" if tf and not mf
                   else "draw")
            row = {
                "tag": tag, "key": f.key, "them_key": f.them_key,
                "posture": f.posture, "up_us": f.up_us, "up_them": f.up_them,
                "control": f.control, "rep": rep,
                "start_us": self._start_us, "start_them": self._start_them,
                "end_us": end_us, "end_them": end_them,
                "v_us0": v_us0, "v_them0": v_them0,
                "v_us1": v_us1, "v_them1": v_them1,
                "hp_us": round(sum(u.health for u in mine)
                               / max(1.0, sum(u.health_max for u in mine)), 3)
                if mine else 0.0,
                "hp_them": round(sum(u.health for u in theirs)
                                 / max(1.0, sum(u.health_max for u in theirs)), 3)
                if theirs else 0.0,
                "winner": win, "t": round(t, 1),
                "stalled": bool(quiet > 15.0), "retreated": self._retreated,
                "stim_share": round(self._stim_seen
                                    / max(1, self._stim_possible), 3),
                "plans": list(self._plan_log),
                "contact": self._contact or {},
                "margin": round(((v_them0 - v_them1) - (v_us0 - v_us1))
                                / max(1, v_us0), 3),
            }
            with open(out_path, "a") as fh:
                fh.write(json.dumps(row) + "\n")
            print(f"[arena] {S.i + 1}/{len(sched)} {f.key} vs {f.them_key} "
                  f"{f.posture} up{f.up_us}/{f.up_them} {f.control}: {win} "
                  f"margin {row['margin']:+.2f} t={t:.0f}s "
                  f"stim {row['stim_share']:.2f}")
            S.t0 = self.time
            S.state = "CLEAR"

    class Them(BotAI):
        def __init__(self):
            super().__init__()
            self._ups = 0
            self._wave: Dict[int, int] = {}
            self._wave_trial = -1

        async def on_step(self, iteration: int):
            if iteration == 0:
                # (the map is revealed by the other player; the cheat is
                # a toggle shared by the game, calling it twice undoes it)
                if self.workers:
                    await self.client.debug_kill_unit(self.workers)
                return
            if self._ups < up_them:
                await self.client.debug_upgrade()
                self._ups += 1
                return
            S.them_ready = True
            if S.state != "FIGHT" or S.fight is None:
                return
            f = S.fight
            army = self.units.filter(is_army)
            if not army:
                return
            if f.posture == "we_attack" and not S.engaged:
                return                          # they stand
            tank_rule(self)
            tgt = S.us_center
            if tgt is None:
                return
            released = None
            if f.posture == "waves":
                # three equal waves, 14 s apart
                if self._wave_trial != S.i:
                    self._wave_trial = S.i
                    order = sorted(army, key=lambda u: (u.type_id.name, u.tag))
                    self._wave = {u.tag: k % 3 for k, u in enumerate(order)}
                released = int((self.time - S.t0) // 14.0)
            for u in army:
                if u.type_id == U.SIEGETANKSIEGED:
                    continue
                if released is not None and self._wave.get(u.tag, 0) > released:
                    continue                    # this wave has not left yet
                if u.is_idle or iteration % 6 == 0:
                    if u.type_id.name.upper() in NONFIGHTERS:
                        u.attack(S.them_center or tgt)
                    else:
                        u.attack(tgt)

    try:
        run_game(maps.get(os.environ.get("ARENA_MAP", "Flat96")),
                 [Bot(Race.Terran, Us()), Bot(Race.Zerg, Them())],
                 realtime=False, disable_fog=True)
    except Exception as e:
        # leaving the game after the last trial ends it with an error in
        # python-sc2; the rows are already written
        if S.state != "DONE":
            raise


def _worker(args) -> str:
    fights, reps, out_path, tag = args
    try:
        _run_game(fights, reps, out_path, tag)
        return "ok"
    except Exception as e:           # a crashed game loses its trials only
        return f"{type(e).__name__}: {e}"


# ── running and reporting ─────────────────────────────────────────────

def run(names: List[str], reps: int, procs: int, tag: str) -> str:
    H = [h for h in hypotheses() if not names or h.name in names]
    out_dir = os.path.join(OUT, tag)
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "trials.jsonl")
    json.dump([{"name": h.name, "claim": h.claim, "why": h.why,
                "better": h.better, "worse": h.worse, "where": h.where,
                "fights": [asdict(f) for f in h.fights]} for h in H],
              open(os.path.join(out_dir, "hypotheses.json"), "w"), indent=1)
    # unique fights, grouped by what can share a game, split over procs
    seen, groups = set(), {}
    for h in H:
        for f in h.fights:
            sig = json.dumps(asdict(f), sort_keys=True)
            if sig in seen:
                continue
            seen.add(sig)
            groups.setdefault(f.gid(), []).append(f)
    jobs = []
    for gid, fs in groups.items():
        n = max(1, min(procs, math.ceil(len(fs) / 6)))
        for i in range(n):
            part = fs[i::n]
            if part:
                jobs.append((part, reps, out_path, tag))
    print(f"{len(seen)} fights x {reps} = {len(seen) * reps} trials in "
          f"{len(jobs)} games, {procs} at a time -> {out_path}")
    from concurrent.futures import ProcessPoolExecutor
    t0 = _time.time()
    with ProcessPoolExecutor(procs) as ex:
        for res in ex.map(_worker, jobs):
            if res != "ok":
                print("game failed:", res)
    print(f"done in {_time.time() - t0:.0f} s")
    return out_dir


def _load(tag: str) -> Tuple[List[dict], List[dict]]:
    d = os.path.join(OUT, tag)
    rows = [json.loads(l) for l in open(os.path.join(d, "trials.jsonl"))]
    hyp = json.load(open(os.path.join(d, "hypotheses.json")))
    return rows, hyp


def _mean(v):
    return sum(v) / len(v) if v else 0.0


def _sd(v):
    if len(v) < 2:
        return 0.0
    m = _mean(v)
    return math.sqrt(sum((x - m) ** 2 for x in v) / (len(v) - 1))


def report(tag: str) -> None:
    rows, hyp = _load(tag)
    print(f"{len(rows)} trials in mining/arena_results/{tag}\n")
    for h in hyp:
        print("=" * 78)
        print(f"{h['name']}\n  claim: {h['claim']}\n  why:   {h['why']}")
        sigs = {(f["key"], f["them_key"], f["posture"], f["up_us"],
                 f["up_them"], f["control"]) for f in h["fights"]}
        mine = [r for r in rows if (r["key"], r["them_key"], r["posture"],
                                    r["up_us"], r["up_them"],
                                    r["control"]) in sigs]
        cells = {}
        for r in mine:
            cells.setdefault((r["them_key"] + (" (upgraded)" if r["up_them"]
                                               else ""),
                              r["posture"], r["up_us"],
                              r["control"], r["key"]), []).append(r)
        blocks = sorted({k[:4] for k in cells})
        for b in blocks:
            print(f"\n  vs {b[0]} | {b[1]} | our upgrades {b[2]} | control "
                  f"{b[3]}")
            print(f"    {'our army':18s} {'what it was':34s} {'n':>2s} "
                  f"{'won':>4s} {'margin':>7s} {'+/-':>5s} {'ours left':>9s} "
                  f"{'theirs left':>11s} {'time':>5s} {'stim':>5s} "
                  f"{'retreat':>7s}")
            lines = []
            for k, rs in cells.items():
                if k[:4] != b:
                    continue
                m = [r["margin"] for r in rs]
                comp = ", ".join(f"{v} {n.title()}" for n, v in sorted(
                    rs[0]["start_us"].items(), key=lambda kv: -kv[1]))
                lines.append((_mean(m), (
                    f"    {k[4]:18s} {comp[:34]:34s} {len(rs):2d} "
                    f"{sum(r['winner'] == 'us' for r in rs):2d}/{len(rs):<1d} "
                    f"{_mean(m):+7.2f} {_sd(m):5.2f} "
                    f"{_mean([r['v_us1'] / max(1, r['v_us0']) for r in rs]):9.0%} "
                    f"{_mean([r['v_them1'] / max(1, r['v_them0']) for r in rs]):11.0%} "
                    f"{_mean([r['t'] for r in rs]):5.0f} "
                    f"{_mean([r['stim_share'] for r in rs]):5.2f} "
                    f"{sum(r['retreated'] for r in rs):3d}/{len(rs)}")))
            for _, ln in sorted(lines, key=lambda x: -x[0]):
                print(ln)
        ctrls = sorted({r["control"] for r in mine})
        if len(ctrls) > 1:
            print("\n  by control (all armies and enemies of this set "
                  "together)")
            print(f"    {'control':18s} {'posture':12s} {'n':>4s} {'won':>5s} "
                  f"{'margin':>7s} {'+/-':>5s} {'stim':>5s} {'retreats':>8s}")
            for p in sorted({r["posture"] for r in mine}):
                for c in ctrls:
                    rs = [r for r in mine if r["control"] == c
                          and r["posture"] == p]
                    if not rs:
                        continue
                    m = [r["margin"] for r in rs]
                    print(f"    {c:18s} {p:12s} {len(rs):4d} "
                          f"{_mean([r['winner'] == 'us' for r in rs]):5.0%} "
                          f"{_mean(m):+7.2f} "
                          f"{1.96 * _sd(m) / math.sqrt(len(m)):5.2f} "
                          f"{_mean([r['stim_share'] for r in rs]):5.2f} "
                          f"{sum(r['retreated'] for r in rs):8d}")
        if h["better"] and h["worse"]:
            for p in (h["where"] or sorted({r["posture"] for r in mine})):
                bt = [r["margin"] for r in mine if r["posture"] == p
                      and r["key"] in h["better"]]
                ws = [r["margin"] for r in mine if r["posture"] == p
                      and r["key"] in h["worse"]]
                if not bt or not ws:
                    continue
                d = _mean(bt) - _mean(ws)
                se = math.sqrt(_sd(bt) ** 2 / len(bt)
                               + _sd(ws) ** 2 / len(ws)) or 1e-9
                verdict = ("SUPPORTED" if d / se > 2 else
                           "REFUTED" if d / se < -2 else "NOT SETTLED")
                print(f"\n  verdict ({p}): {'/'.join(h['better'])} "
                      f"{_mean(bt):+.2f} against {'/'.join(h['worse'])} "
                      f"{_mean(ws):+.2f}: difference {d:+.2f} "
                      f"(+/- {1.96 * se:.2f}) -> {verdict}")
        print()


def _parse(s: str) -> Dict[str, int]:
    out = {}
    for part in s.split(","):
        n, c = part.split(":")
        out[n.strip().upper()] = int(c)
    return out


if __name__ == "__main__":
    a = sys.argv[1:]
    cmd = a[0] if a else "list"

    def opt(name, default):
        return a[a.index(name) + 1] if name in a else default

    if cmd == "list":
        for h in hypotheses():
            print(f"{h.name}: {len(h.fights)} fights\n  {h.claim}")
            for f in h.fights[:3]:
                print(f"    e.g. {f.key} {f.ours} ({army_value(f.ours)}) vs "
                      f"{f.them_key} {f.theirs} ({army_value(f.theirs)}) "
                      f"[{f.posture}]")
    elif cmd == "run":
        flags = {"--reps", "--procs", "--tag"}
        names = [x for i, x in enumerate(a[1:], 1)
                 if not x.startswith("--") and a[i - 1] not in flags]
        tag = opt("--tag", _time.strftime("%m%d_%H%M"))
        d = run(names, int(opt("--reps", "5")), int(opt("--procs", "3")), tag)
        report(os.path.basename(d))
    elif cmd == "report":
        tags = sorted(os.listdir(OUT)) if os.path.isdir(OUT) else []
        report(a[1] if len(a) > 1 else tags[-1])
    elif cmd == "fight":
        f = Fight(key="ad hoc", ours=_parse(a[1]), theirs=_parse(a[2]),
                  posture=opt("--posture", "meet"),
                  up_us=int(opt("--up", "1")),
                  up_them=int(opt("--up-them", "0")),
                  control=opt("--control", "bot"), them_key="ad hoc")
        tag = opt("--tag", "adhoc")
        os.makedirs(os.path.join(OUT, tag), exist_ok=True)
        p = os.path.join(OUT, tag, "trials.jsonl")
        _run_game([f], int(opt("--reps", "3")), p, tag)
        for l in open(p).read().splitlines()[-int(opt("--reps", "3")):]:
            print(l)
