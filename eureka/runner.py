"""Runner — applies a Proposal's env_overrides and runs the self-play
harness, then parses the output into a RunResult.

Subprocess stays simple: we shell out to `python -m mining.run_macro_selfplay`
with augmented env vars. The harness already aggregates win rate +
[LAYER3] milestones into its stdout; we parse those.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
import time
from collections import Counter
from typing import Dict, List, Optional

from .proposal import Proposal, RunResult


# Defaults — match SESSION_RESUME.md guidance. MAX_PARALLEL=8 because
# higher values bias outcomes (per investigation 2026-05-07).
DEFAULT_N_GAMES = 60
DEFAULT_DIFFS = "Medium"
DEFAULT_RACES = "Random"
DEFAULT_MAX_PARALLEL = 22
DEFAULT_PRIOR_TRAIN = "0.5"
DEFAULT_PRIOR_BUILD = "0.3"


def run_proposal(proposal: Proposal, *,
                  n_games: int = DEFAULT_N_GAMES,
                  diffs: str = DEFAULT_DIFFS,
                  races: str = DEFAULT_RACES,
                  max_parallel: int = DEFAULT_MAX_PARALLEL,
                  log_dir: str = "/tmp/eureka_logs",
                  sc2_path: str = "/home/pyesley/StarCraftII",
                  project_root: Optional[str] = None) -> RunResult:
    """Apply the Proposal's env_overrides, run the self-play harness,
    parse the output, return a RunResult.

    Output log is saved to {log_dir}/{proposal.id}.log so future
    reviewers can audit.
    """
    if project_root is None:
        project_root = os.path.dirname(
            os.path.dirname(os.path.abspath(__file__)))
    os.makedirs(log_dir, exist_ok=True)
    log_path = os.path.join(log_dir, f"{proposal.id}.log")

    env = os.environ.copy()
    env["SC2PATH"] = sc2_path
    env["DIFFS"] = diffs
    env["RACES"] = races
    env["MAX_PARALLEL"] = str(max_parallel)
    env["W_PRIOR_TRAIN"] = env.get("W_PRIOR_TRAIN", DEFAULT_PRIOR_TRAIN)
    env["W_PRIOR_BUILD"] = env.get("W_PRIOR_BUILD", DEFAULT_PRIOR_BUILD)
    env["PYTHONPATH"] = project_root
    # Apply proposal overrides last so they take precedence
    for k, v in proposal.env_overrides.items():
        env[k] = str(v)

    started_at = time.time()
    print(f"[eureka] running {proposal.id}: n={n_games} "
          f"diff={diffs} parallel={max_parallel}")
    if proposal.env_overrides:
        print(f"  env_overrides: {proposal.env_overrides}")
    print(f"  log: {log_path}")

    with open(log_path, "w") as f:
        proc = subprocess.run(
            [sys.executable, "-u", "-m", "mining.run_macro_selfplay",
             str(n_games)],
            env=env, cwd=project_root,
            stdout=f, stderr=subprocess.STDOUT,
            timeout=max(1800, n_games * 60),
        )
    if proc.returncode != 0:
        print(f"[eureka] WARNING: harness exited {proc.returncode}")

    with open(log_path) as f:
        out = f.read()

    return _parse_run_result(proposal_id=proposal.id, out=out,
                              log_path=log_path,
                              diff=diffs, races=races,
                              started_at=started_at)


def _parse_run_result(*, proposal_id: str, out: str, log_path: str,
                       diff: str, races: str,
                       started_at: float) -> RunResult:
    """Pull win counts and key telemetry from the harness's stdout."""
    # The aggregate summary table looks like:
    #   diff        WIN  LOSS  TIE  ERR  win%
    #   Medium       39    21    0    0   65.0%
    wins = losses = ties = errors = 0
    n_games = 0
    avg_wall = 0.0
    walls: List[float] = []
    for m in re.finditer(
            r"^\s*(\w+)\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s+([\d.]+)%\s*$",
            out, re.MULTILINE):
        if m.group(1) == diff or m.group(1) == "TOTAL":
            wins = int(m.group(2))
            losses = int(m.group(3))
            ties = int(m.group(4))
            errors = int(m.group(5))
            break

    for m in re.finditer(r"^\s*game\s+\d+\s+\|.+wall=\s*([\d.]+)s",
                          out, re.MULTILINE):
        walls.append(float(m.group(1)))
    if walls:
        avg_wall = sum(walls) / len(walls)
        n_games = len(walls)
    else:
        n_games = wins + losses + ties + errors

    # [LAYER3_FINAL] top-class distribution across games
    final_top = Counter()
    for m in re.finditer(r"^\[LAYER3_FINAL\] t=\d+ top=(\S+)",
                          out, re.MULTILINE):
        final_top[m.group(1)] += 1

    return RunResult(
        proposal_id=proposal_id,
        n_games=n_games,
        wins=wins, losses=losses, ties=ties, errors=errors,
        avg_wall_time=avg_wall,
        log_path=log_path,
        diff=diff,
        races=races,
        layer3_final_top=dict(final_top),
        started_at=started_at,
    )
