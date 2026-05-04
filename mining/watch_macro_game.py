"""
Run one macro game and save a replay file for offline viewing.

Linux SC2 4.10 is headless (no live UI), so we save an SC2 replay and
you watch it on a Windows/Mac SC2 client. Drop the .SC2Replay file
into your client's Replays folder (or open it directly via File menu)
and SC2 plays it back at any speed with full vision.

Usage (e.g. macro vs Hard, replay saved to mining/replays/):
    SC2PATH=/home/pyesley/StarCraftII OPPONENT_DIFF=Hard \\
        python -m mining.watch_macro_game

Env vars: same as run_macro_game.py, plus
  REPLAY_NAME    file name (default: macro_<diff>_<ts>.SC2Replay)
  REPLAY_DIR     output directory (default: mining/replays)
"""

from __future__ import annotations

import os
import time

from sc2 import maps
from sc2.data import Race, Difficulty
from sc2.main import run_game
from sc2.player import Bot, Computer

from .macro_bot import MacroBot
from .run_macro_game import _RACE, _DIFF


def main():
    opp_race = os.environ.get("OPPONENT_RACE", "Random")
    opp_diff = os.environ.get("OPPONENT_DIFF", "Hard")
    map_name = os.environ.get("MAP_NAME", "Simple64")
    log_dir = os.environ.get("LOG_DIR", "mining/logs")
    extracted_dir = os.environ.get("EXTRACTED_DIR", "mining/extracted")
    replay_dir = os.environ.get("REPLAY_DIR", "mining/replays")
    replay_name = os.environ.get(
        "REPLAY_NAME",
        f"macro_{opp_diff}_{int(time.time())}.SC2Replay",
    )
    os.makedirs(replay_dir, exist_ok=True)
    replay_path = os.path.abspath(os.path.join(replay_dir, replay_name))

    if opp_race not in _RACE:
        opp_race = "Random"
    if opp_diff not in _DIFF:
        opp_diff = "Hard"

    bot = MacroBot(
        opponent_race=opp_race,
        opponent_difficulty=opp_diff,
        map_name=map_name,
        log_dir=log_dir,
        extracted_dir=extracted_dir,
        game_id=f"watch_{int(time.time())}",
    )
    print(f"[WATCH] Running macro vs Computer({opp_diff}) {opp_race} on {map_name}")
    print(f"[WATCH] Replay will save to: {replay_path}")

    run_game(
        maps.get(map_name),
        [
            Bot(Race.Terran, bot),
            Computer(_RACE[opp_race], _DIFF[opp_diff]),
        ],
        realtime=False,
        save_replay_as=replay_path,
    )

    print(f"[WATCH] Done. Replay file: {replay_path}")
    print(f"[WATCH] To watch: copy this file to your Windows/Mac StarCraft II")
    print(f"[WATCH]           client's Replays folder, then open via")
    print(f"[WATCH]           Replays menu (or drag-and-drop).")


if __name__ == "__main__":
    main()
