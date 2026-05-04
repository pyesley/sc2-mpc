"""
Per-game entrypoint. Reads parameters from env vars / argv and runs
exactly one game. Designed to be invoked by run_selfplay.py as a
subprocess (`python -m mining.run_one_game`), one process per game.

Env vars:
  BUILD_ORDER       one of bio_marine_marauder | mech_tank_marine |
                    marine_medivac_drop | mass_marine | random  (default random)
  OPPONENT_RACE     Terran|Protoss|Zerg|Random  (default Random)
  OPPONENT_DIFF     VeryEasy|Easy|Medium|Hard|VeryHard|CheatVision|...
                    (default Easy)
  MAP_NAME          any installed melee map  (default Simple64)
  LOG_DIR           where to write engagement JSONL  (default mining/logs)
  EXTRACTED_DIR     where to write flagged scenario .py files
                    (default mining/extracted)
  GAME_ID           tag for this game's output files  (default ts+pid)
  REALTIME          1|0  (default 0 — headless faster-than-real)
"""

from __future__ import annotations

import os
import random
import sys

from sc2 import maps
from sc2.data import Race, Difficulty
from sc2.main import run_game
from sc2.player import Bot, Computer

from .bot import MiningBot
from .build_orders import BUILD_ORDERS


_RACE = {"Terran": Race.Terran, "Protoss": Race.Protoss,
         "Zerg": Race.Zerg, "Random": Race.Random}
_DIFF = {
    "VeryEasy": Difficulty.VeryEasy,
    "Easy": Difficulty.Easy,
    "Medium": Difficulty.Medium,
    "MediumHard": Difficulty.MediumHard,
    "Hard": Difficulty.Hard,
    "Harder": Difficulty.Harder,
    "VeryHard": Difficulty.VeryHard,
    "CheatVision": Difficulty.CheatVision,
    "CheatMoney": Difficulty.CheatMoney,
    "CheatInsane": Difficulty.CheatInsane,
}


def main():
    build = os.environ.get("BUILD_ORDER", "random")
    if build == "random":
        build = random.choice(list(BUILD_ORDERS.keys()))

    opp_race_name = os.environ.get("OPPONENT_RACE", "Random")
    opp_diff_name = os.environ.get("OPPONENT_DIFF", "Easy")
    map_name = os.environ.get("MAP_NAME", "Simple64")
    log_dir = os.environ.get("LOG_DIR", "mining/logs")
    extracted_dir = os.environ.get("EXTRACTED_DIR", "mining/extracted")
    game_id = os.environ.get("GAME_ID", "")
    realtime = os.environ.get("REALTIME", "0") == "1"

    if opp_race_name not in _RACE:
        print(f"unknown OPPONENT_RACE={opp_race_name}, falling back to Random")
        opp_race_name = "Random"
    if opp_diff_name not in _DIFF:
        print(f"unknown OPPONENT_DIFF={opp_diff_name}, falling back to Easy")
        opp_diff_name = "Easy"

    bot = MiningBot(
        build_name=build,
        opponent_race=opp_race_name,
        opponent_difficulty=opp_diff_name,
        map_name=map_name,
        log_dir=log_dir,
        extracted_dir=extracted_dir,
        game_id=game_id,
    )

    print(f"Launching: build={build} opponent={opp_race_name}({opp_diff_name}) "
          f"map={map_name} log_dir={log_dir} extracted_dir={extracted_dir}")

    run_game(
        maps.get(map_name),
        [
            Bot(Race.Terran, bot),
            Computer(_RACE[opp_race_name], _DIFF[opp_diff_name]),
        ],
        realtime=realtime,
    )


if __name__ == "__main__":
    main()
