"""Eureka harness — win-rate-driven evolution of the bot.

Replaces unit-test-driven correctness with integrative-metric correctness.
Process: Claude (or a human) writes a Proposal → harness runs N games →
evaluator does a one-sided proportion test against the current baseline →
accept (commit, become new baseline) or reject (revert).

Lesson encoded by this harness: a subsystem-level "bug fix" that satisfies
unit tests can drop win rate when integrated. Win rate is the only test.

Layout:
- proposal.py — Proposal + RunResult dataclasses
- runner.py   — applies a proposal, runs N games, captures result
- evaluator.py — statistical accept/reject vs baseline
- ledger.py   — append-only history of (proposal, result, verdict)
- cli.py      — CLI: `python -m eureka.cli baseline | propose | run | history`
"""
