"""
Per-game entrypoint for the MacroBot. Mirrors run_one_game.py.
  python -m mining.run_macro_game

Env vars:
  OPPONENT_RACE   Terran|Protoss|Zerg|Random
  OPPONENT_DIFF   VeryEasy|Easy|Medium|...
  MAP_NAME        default Simple64
  LOG_DIR         default mining/logs
  EXTRACTED_DIR   default mining/extracted
  GAME_ID         tag for output files
"""

from __future__ import annotations

import os

from sc2 import maps
from sc2.data import Race, Difficulty
from sc2.main import run_game
from sc2.player import Bot, Computer

from .macro_bot import MacroBot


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
    opp_race = os.environ.get("OPPONENT_RACE", "Random")
    opp_diff = os.environ.get("OPPONENT_DIFF", "Easy")
    map_name = os.environ.get("MAP_NAME", "Simple64")
    log_dir = os.environ.get("LOG_DIR", "mining/logs")
    extracted_dir = os.environ.get("EXTRACTED_DIR", "mining/extracted")
    game_id = os.environ.get("GAME_ID", "")

    if opp_race not in _RACE:
        opp_race = "Random"
    if opp_diff not in _DIFF:
        opp_diff = "Easy"

    bot = MacroBot(
        opponent_race=opp_race,
        opponent_difficulty=opp_diff,
        map_name=map_name,
        log_dir=log_dir,
        extracted_dir=extracted_dir,
        game_id=game_id,
    )
    print(f"[MACRO] Launching: opponent={opp_race}({opp_diff}) "
          f"map={map_name}")
    run_game(
        maps.get(map_name),
        [
            Bot(Race.Terran, bot),
            Computer(_RACE[opp_race], _DIFF[opp_diff]),
        ],
        realtime=False,
    )


if __name__ == "__main__":
    main()
