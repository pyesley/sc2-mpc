"""Eureka CLI.

Subcommands:
  baseline               — run the unmodified bot for N games and record
                           the result as the current baseline.
  propose <file.json>    — register a Proposal from a JSON file.
  run <proposal_id>      — execute the proposal and evaluate it vs baseline.
  current                — print the current baseline.
  history                — print the proposal history (committed / reverted).

Run all from the project root, with PYTHONPATH=. .
"""

from __future__ import annotations

import argparse
import os
import sys
from dataclasses import asdict
from typing import Optional

from .evaluator import evaluate
from .ledger import Ledger
from .proposal import Proposal, RunResult, make_proposal
from .runner import (DEFAULT_DIFFS, DEFAULT_MAX_PARALLEL, DEFAULT_N_GAMES,
                      DEFAULT_RACES, run_proposal)


DEFAULT_LEDGER_PATH = "eureka/proposals/ledger.jsonl"


def _ledger() -> Ledger:
    path = os.environ.get("EUREKA_LEDGER", DEFAULT_LEDGER_PATH)
    return Ledger(path)


def cmd_baseline(args) -> int:
    proposal = make_proposal(
        short_name=args.name or "baseline",
        target="baseline",
        description="Unmodified bot — establish baseline win rate.",
        rationale="Need a reference point before evaluating proposals.",
        env_overrides={},
    )
    print(f"[eureka] baseline proposal id={proposal.id}")
    led = _ledger()
    led.append_proposal(proposal)
    res = run_proposal(proposal, n_games=args.n,
                        diffs=args.diff, races=args.races,
                        max_parallel=args.parallel)
    led.append_result(res)
    led.append_baseline(res, note=args.note or "")
    led.append_commit(proposal.id, note="initial baseline")
    print(f"[eureka] baseline win_rate={res.win_rate*100:.1f}% "
          f"({res.wins}/{res.n_games})")
    return 0


def cmd_propose(args) -> int:
    if not os.path.exists(args.file):
        print(f"[eureka] proposal file not found: {args.file}", file=sys.stderr)
        return 1
    with open(args.file) as f:
        proposal = Proposal.from_json(f.read())
    led = _ledger()
    led.append_proposal(proposal)
    print(f"[eureka] registered proposal id={proposal.id}")
    print(f"  target={proposal.target}")
    print(f"  description: {proposal.description_nl}")
    print(f"  env_overrides: {proposal.env_overrides}")
    print(f"  next: python -m eureka.cli run {proposal.id}")
    return 0


def cmd_run(args) -> int:
    led = _ledger()
    baseline = led.current_baseline()
    if baseline is None:
        print("[eureka] no baseline set yet. Run "
              "'python -m eureka.cli baseline' first.", file=sys.stderr)
        return 1
    proposal = _find_proposal(led, args.proposal_id)
    if proposal is None:
        print(f"[eureka] proposal {args.proposal_id} not found in ledger",
              file=sys.stderr)
        return 1
    print(f"[eureka] baseline: {baseline.proposal_id} "
          f"({baseline.win_rate*100:.1f}%, n={baseline.n_games})")

    # Compose cumulative env from prior commits, then candidate's overrides
    # on top. This way each proposal builds on the active baseline state
    # without having to re-state every prior accepted change.
    cumulative = led.current_env_overrides()
    merged = dict(cumulative)
    merged.update(proposal.env_overrides)
    if cumulative:
        print(f"[eureka] inherited from baseline: {cumulative}")
    print(f"[eureka] effective env_overrides:    {merged}")
    # Build a transient proposal with the merged overrides for the run
    from dataclasses import replace
    merged_proposal = replace(proposal, env_overrides=merged)

    res = run_proposal(merged_proposal, n_games=args.n,
                        diffs=args.diff, races=args.races,
                        max_parallel=args.parallel)
    led.append_result(res)
    print(f"[eureka] candidate win_rate={res.win_rate*100:.1f}% "
          f"({res.wins}/{res.n_games})")

    verdict = evaluate(baseline, res, alpha=args.alpha,
                        require_min_delta_pp=args.min_delta_pp)
    led.append_verdict(verdict)
    print(f"[eureka] {verdict.note}")
    if verdict.accepted:
        led.append_commit(proposal.id, note=args.note or "")
        print(f"[eureka] ACCEPTED — new baseline = {proposal.id}")
    else:
        led.append_revert(proposal.id, note=args.note or "")
        print(f"[eureka] REJECTED — baseline unchanged "
              f"({baseline.proposal_id})")
    return 0


def cmd_current(args) -> int:
    led = _ledger()
    base = led.current_baseline()
    if base is None:
        print("[eureka] no baseline set yet")
        return 1
    print(f"current_baseline_id  = {base.proposal_id}")
    print(f"win_rate             = {base.win_rate*100:.2f}%")
    print(f"games                = {base.wins}/{base.n_games}")
    print(f"diff/races           = {base.diff} / {base.races}")
    print(f"layer3_final_top     = {base.layer3_final_top}")
    print(f"log_path             = {base.log_path}")
    return 0


def cmd_history(args) -> int:
    led = _ledger()
    rows = led.history()
    print(f"{'when':<20s} {'id':<40s} {'target':<18s} {'wr':>6s} {'Δpp':>6s} {'p':>6s} status")
    print("-" * 110)
    for row in rows:
        if "current_baseline_id" in row:
            print(f"\ncurrent baseline = {row['current_baseline_id']}")
            continue
        p = row["proposal"]
        r = row.get("result")
        v = row.get("verdict")
        wr = f"{r.win_rate*100:.1f}%" if r else "—"
        delta = f"{v.delta_pp:+.1f}" if v else "—"
        pv = f"{v.p_value:.3f}" if v else "—"
        status = ("commit" if row.get("committed")
                   else "revert" if row.get("reverted")
                   else "pending")
        # extract the timestamp part of the id (YYYYMMDD_HHMMSS)
        when = p.id[:15] if len(p.id) >= 15 else p.id
        print(f"{when:<20s} {p.id:<40s} {p.target:<18s} "
              f"{wr:>6s} {delta:>6s} {pv:>6s} {status}")
    return 0


def _find_proposal(led: Ledger, proposal_id: str) -> Optional[Proposal]:
    for rec in led.records():
        if rec["event"] == "proposal":
            p = Proposal(**rec["proposal"])
            if p.id == proposal_id:
                return p
    return None


def main(argv=None) -> int:
    parser = argparse.ArgumentParser("eureka")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_base = sub.add_parser("baseline",
                             help="Run unmodified bot, set as baseline")
    p_base.add_argument("--n", type=int, default=DEFAULT_N_GAMES)
    p_base.add_argument("--diff", default=DEFAULT_DIFFS)
    p_base.add_argument("--races", default=DEFAULT_RACES)
    p_base.add_argument("--parallel", type=int, default=DEFAULT_MAX_PARALLEL)
    p_base.add_argument("--name", default="baseline")
    p_base.add_argument("--note", default="")
    p_base.set_defaults(func=cmd_baseline)

    p_pro = sub.add_parser("propose",
                            help="Register a Proposal from a JSON file")
    p_pro.add_argument("file")
    p_pro.set_defaults(func=cmd_propose)

    p_run = sub.add_parser("run",
                            help="Execute a registered proposal vs baseline")
    p_run.add_argument("proposal_id")
    p_run.add_argument("--n", type=int, default=DEFAULT_N_GAMES)
    p_run.add_argument("--diff", default=DEFAULT_DIFFS)
    p_run.add_argument("--races", default=DEFAULT_RACES)
    p_run.add_argument("--parallel", type=int, default=DEFAULT_MAX_PARALLEL)
    p_run.add_argument("--alpha", type=float, default=0.10)
    p_run.add_argument("--min-delta-pp", type=float, default=0.0,
                         dest="min_delta_pp")
    p_run.add_argument("--note", default="")
    p_run.set_defaults(func=cmd_run)

    p_cur = sub.add_parser("current", help="Print current baseline")
    p_cur.set_defaults(func=cmd_current)

    p_hist = sub.add_parser("history", help="Print proposal history")
    p_hist.set_defaults(func=cmd_history)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
