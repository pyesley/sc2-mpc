"""
Soft-prior pipeline: SC2 replays → state-action lookup table.

Submodules:
  schema       — state-key & action-set definitions, binning policy
  parser       — single-replay → list of (state, action) events
  batch_parser — directory of replays → events parquet (multi-process)
  aggregator   — events parquet → P(action | state) lookup table
  query        — runtime API: prior.query(state) → dict[action, prob]

The pipeline implements the AlphaStar-style behavioral cloning idea
non-parametrically: for each binned game-state signature, it stores
the empirical distribution over what high-skill players did next.
Use as a soft prior over candidate actions — the macro_policy /
EconomyLP candidate set scored against this prior + tactical cost
gives a build-order that mimics expert behavior.
"""
