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
  AI_BUILD        RandomBuild|Rush|Timing|Power|Macro|Air (built-in AI's
                  build; default RandomBuild)
"""

from __future__ import annotations

import os

from sc2 import maps
from sc2.data import AIBuild, Race, Difficulty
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


def _ai_build() -> AIBuild:
    """AI_BUILD=Rush|Timing|Power|Macro|Air forces the built-in AI's
    build (default: its own random choice)."""
    name = os.environ.get("AI_BUILD", "RandomBuild").strip()
    return getattr(AIBuild, name, AIBuild.RandomBuild)


def _run_subdir(base: str, run_name: str) -> str:
    """Nest `base` under `run_name` if set; return as-is otherwise.
    Example: _run_subdir("mining/replays", "macro_hard22b")
              → "mining/replays/macro_hard22b"."""
    if run_name:
        return os.path.join(base, run_name)
    return base


def main():
    opp_race = os.environ.get("OPPONENT_RACE", "Random")
    opp_diff = os.environ.get("OPPONENT_DIFF", "Easy")
    map_name = os.environ.get("MAP_NAME", "Simple64")
    log_dir = os.environ.get("LOG_DIR", "mining/logs")
    extracted_dir = os.environ.get("EXTRACTED_DIR", "mining/extracted")
    game_id = os.environ.get("GAME_ID", "")
    # Per-batch run name. When set, all artifacts (event_logs, replays,
    # reports, battles, snapshots) are nested under this subdirectory so
    # each batch is self-contained — same convention macro_hard22b /
    # macro_hard22f used by the existing batches in event_logs/replays.
    run_name = os.environ.get("RUN_NAME", "").strip()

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
          f"map={map_name}"
          + (f" run={run_name}" if run_name else ""))
    # Save full replay (sister artifact to mining/event_logs/<game_id>.jsonl)
    # unless explicitly disabled. SC2 4.10 Linux is headless, so this is
    # the only way to view a game on a Mac/Windows SC2 client afterward.
    save_replays = os.environ.get("SAVE_REPLAYS", "1") != "0"
    replay_dir = _run_subdir(
        os.environ.get("REPLAY_DIR", "mining/replays"), run_name)
    replay_path = None
    if save_replays:
        os.makedirs(replay_dir, exist_ok=True)
        replay_path = os.path.abspath(os.path.join(
            replay_dir, f"{bot.game_id}_macro_{opp_diff}.SC2Replay"))
    run_game(
        maps.get(map_name),
        [
            Bot(Race.Terran, bot),
            Computer(_RACE[opp_race], _DIFF[opp_diff],
                     ai_build=_ai_build()),
        ],
        realtime=False,
        save_replay_as=replay_path,
    )
    if replay_path:
        print(f"[MACRO] replay saved to {replay_path}")

    # JSONL path is shared by both reports below; honors RUN_NAME.
    event_log_dir = _run_subdir("mining/event_logs", run_name)
    jsonl_path = os.path.abspath(os.path.join(
        event_log_dir, f"{bot.game_id}.jsonl"))

    # Post-game PDF report (and append score_summary to the JSONL so
    # Claude reads the same numbers we render in the PDF).
    if replay_path and os.environ.get("REPORT_DISABLE", "0") != "1":
        try:
            from .game_report import generate_report
            report_dir = _run_subdir(
                os.environ.get("REPORT_DIR", "mining/reports"), run_name)
            os.makedirs(report_dir, exist_ok=True)
            pdf_path = os.path.abspath(os.path.join(
                report_dir, f"{bot.game_id}_macro_{opp_diff}.pdf"))
            jp = jsonl_path if os.path.exists(jsonl_path) else None
            generate_report(replay_path, pdf_path,
                             jsonl_path=jp, our_pid=1)
            print(f"[MACRO] report saved to {pdf_path}")
        except Exception as e:
            print(f"[MACRO] report generation failed: {e}")

    # Per-battle PDF (M0 prediction vs actual outcome + snapshot images).
    # Disable with REPORT_BATTLES_DISABLE=1.
    if (os.environ.get("REPORT_BATTLES_DISABLE", "0") != "1"
            and os.environ.get("BATTLE_TRACKER_DISABLE", "0") != "1"):
        try:
            from .battle_report import generate_battle_report
            snap_path = os.path.abspath(os.path.join(
                event_log_dir,
                f"{bot.game_id}_battle_snapshots.json"))
            battle_dir = _run_subdir(
                os.environ.get("BATTLE_DIR", "mining/battles"), run_name)
            os.makedirs(battle_dir, exist_ok=True)
            battle_pdf = os.path.abspath(os.path.join(
                battle_dir, f"{bot.game_id}_macro_{opp_diff}_battles.pdf"))
            if os.path.exists(jsonl_path):
                n = generate_battle_report(
                    jsonl_path,
                    snap_path if os.path.exists(snap_path) else None,
                    battle_pdf,
                    game_id=bot.game_id)
                if n > 0:
                    print(f"[MACRO] battle report saved to {battle_pdf} "
                          f"({n} battles)")
                else:
                    print(f"[MACRO] no battles in log (no battle report)")
        except Exception as e:
            print(f"[MACRO] battle report generation failed: {e}")


if __name__ == "__main__":
    main()
