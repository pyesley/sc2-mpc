"""Ledger — append-only history of (proposal, result, verdict).

Stored as a single JSONL file per project. Each line is one event:
  {"event": "baseline_set"|"proposal"|"result"|"verdict"|"commit"|"revert",
   "ts": <epoch>, ... data ...}

The current baseline is reconstructed by replaying the ledger.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import asdict
from typing import Any, Dict, List, Optional

from .proposal import Proposal, RunResult, Verdict


class Ledger:
    """Single-file append-only log. Cheap to read, cheap to replay."""

    def __init__(self, path: str):
        self.path = path
        os.makedirs(os.path.dirname(path), exist_ok=True)
        if not os.path.exists(path):
            with open(path, "w") as f:
                pass

    # ── append API ──────────────────────────────────────────

    def append(self, event: str, data: Dict[str, Any]) -> None:
        record = {"event": event, "ts": time.time(), **data}
        with open(self.path, "a") as f:
            f.write(json.dumps(record) + "\n")

    def append_baseline(self, result: RunResult, note: str = "") -> None:
        self.append("baseline_set",
                    {"result": asdict(result), "note": note})

    def append_proposal(self, proposal: Proposal) -> None:
        self.append("proposal", {"proposal": asdict(proposal)})

    def append_result(self, result: RunResult) -> None:
        self.append("result", {"result": asdict(result)})

    def append_verdict(self, verdict: Verdict) -> None:
        self.append("verdict", {"verdict": asdict(verdict)})

    def append_commit(self, proposal_id: str, note: str = "") -> None:
        self.append("commit", {"proposal_id": proposal_id, "note": note})

    def append_revert(self, proposal_id: str, note: str = "") -> None:
        self.append("revert", {"proposal_id": proposal_id, "note": note})

    # ── replay / query API ──────────────────────────────────

    def records(self) -> List[Dict[str, Any]]:
        records = []
        with open(self.path) as f:
            for line in f:
                line = line.strip()
                if line:
                    records.append(json.loads(line))
        return records

    def current_baseline(self) -> Optional[RunResult]:
        """The most recent baseline_set or commit event yields the
        active baseline. Walking the ledger forward, every commit
        promotes the candidate to baseline."""
        result_by_id: Dict[str, RunResult] = {}
        baseline_id: Optional[str] = None

        for rec in self.records():
            ev = rec["event"]
            if ev == "baseline_set":
                r = RunResult(**rec["result"])
                result_by_id[r.proposal_id] = r
                baseline_id = r.proposal_id
            elif ev == "result":
                r = RunResult(**rec["result"])
                result_by_id[r.proposal_id] = r
            elif ev == "commit":
                pid = rec["proposal_id"]
                if pid in result_by_id:
                    baseline_id = pid
        if baseline_id is None:
            return None
        return result_by_id.get(baseline_id)

    def current_env_overrides(self) -> Dict[str, str]:
        """Reconstruct the cumulative env_overrides that define the
        current baseline. Walk the ledger forward; every commit merges
        its proposal's env_overrides into the active state. Later
        commits override earlier on key conflicts."""
        proposals: Dict[str, Dict[str, Any]] = {}
        env: Dict[str, str] = {}
        for rec in self.records():
            ev = rec["event"]
            if ev == "proposal":
                p = rec["proposal"]
                proposals[p["id"]] = p
            elif ev == "commit":
                pid = rec["proposal_id"]
                if pid in proposals:
                    overrides = proposals[pid].get("env_overrides", {})
                    for k, v in overrides.items():
                        env[k] = str(v)
        return env

    def history(self) -> List[Dict[str, Any]]:
        """Compact summary: one row per proposal cycle."""
        out: List[Dict[str, Any]] = []
        proposals: Dict[str, Proposal] = {}
        results: Dict[str, RunResult] = {}
        verdicts: Dict[str, Verdict] = {}
        committed: set = set()
        reverted: set = set()
        baseline_id: Optional[str] = None

        for rec in self.records():
            ev = rec["event"]
            if ev == "baseline_set":
                r = RunResult(**rec["result"])
                results[r.proposal_id] = r
                baseline_id = r.proposal_id
            elif ev == "proposal":
                p = Proposal(**rec["proposal"])
                proposals[p.id] = p
            elif ev == "result":
                r = RunResult(**rec["result"])
                results[r.proposal_id] = r
            elif ev == "verdict":
                v = Verdict(**rec["verdict"])
                verdicts[v.candidate_id] = v
            elif ev == "commit":
                committed.add(rec["proposal_id"])
                baseline_id = rec["proposal_id"]
            elif ev == "revert":
                reverted.add(rec["proposal_id"])

        for pid, p in proposals.items():
            r = results.get(pid)
            v = verdicts.get(pid)
            out.append({
                "proposal": p,
                "result": r,
                "verdict": v,
                "committed": pid in committed,
                "reverted": pid in reverted,
            })
        out.append({"current_baseline_id": baseline_id})
        return out
