"""Replay-mining of scout-action priors.

Pipeline: SC2Replay files → scout_parser (per-replay events)
       → batch_parser (multi-process parquet) → aggregator (frequency
       dict) → library_builder (LibraryEntry list with provenance=
       'replay_mined' + per-cell empirical frequency).

The output plugs into mining.scout_actions.ScoutActionLibrary alongside
the hand-coded seeds and feeds the optimizer's W_OPT_FREQ_PRIOR knob.
"""
