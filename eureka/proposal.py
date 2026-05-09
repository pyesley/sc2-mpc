"""Proposal + RunResult dataclasses.

A Proposal is a single named change to test. It carries:
- env_overrides: env vars to set for the test run (the simplest mode)
- description_nl / rationale_nl: Claude-readable text so the ledger has
  meaning to a future reviewer

A RunResult is the outcome of running a Proposal — win rate, telemetry,
log path. Evaluator turns a (baseline, candidate) pair into a Verdict.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class Proposal:
    """A single named change to test against the current baseline.

    A Proposal is *self-contained*: applying it yields a runnable bot
    config. Two proposals with different env_overrides are independent
    experiments.
    """
    id: str                              # "20260507_2030_lower_threshold"
    target: str                          # "scout_optimizer", "classifier", ...
    description_nl: str                  # human/Claude-readable
    rationale_nl: str                    # why we think this might help
    env_overrides: Dict[str, str] = field(default_factory=dict)
    parent_baseline_id: str = ""        # which RunResult it forks from
    author: str = "human"                # "human" or "claude_api"

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2)

    @staticmethod
    def from_json(s: str) -> "Proposal":
        return Proposal(**json.loads(s))

    @staticmethod
    def make_id(short_name: str) -> str:
        return f"{time.strftime('%Y%m%d_%H%M%S')}_{short_name}"


@dataclass
class RunResult:
    """Outcome of executing a Proposal (or establishing a baseline)."""
    proposal_id: str
    n_games: int
    wins: int
    losses: int
    ties: int
    errors: int
    avg_wall_time: float
    log_path: str                        # path to the harness stdout log
    diff: str                            # difficulty (Medium / Hard)
    races: str                           # "Random" / etc.
    layer3_final_top: Dict[str, int] = field(default_factory=dict)
    started_at: float = field(default_factory=time.time)

    @property
    def win_rate(self) -> float:
        n = self.wins + self.losses + self.ties + self.errors
        return self.wins / n if n > 0 else 0.0

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2)

    @staticmethod
    def from_json(s: str) -> "RunResult":
        return RunResult(**json.loads(s))


@dataclass
class Verdict:
    """Statistical verdict from comparing a candidate run vs baseline."""
    accepted: bool
    z_score: float
    p_value: float
    delta_pp: float                      # win-rate difference, percentage points
    baseline_id: str
    candidate_id: str
    alpha: float
    note: str = ""

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2)


# ── Convenience constructor for inline proposals ───────────────

def make_proposal(*, short_name: str, target: str,
                   description: str, rationale: str,
                   env_overrides: Optional[Dict[str, str]] = None,
                   parent_baseline_id: str = "",
                   author: str = "human") -> Proposal:
    return Proposal(
        id=Proposal.make_id(short_name),
        target=target,
        description_nl=description,
        rationale_nl=rationale,
        env_overrides=env_overrides or {},
        parent_baseline_id=parent_baseline_id,
        author=author,
    )
