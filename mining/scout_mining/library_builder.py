"""Build replay-mined LibraryEntry rows from an aggregated frequency table.

Strategy: for each non-idle hand-coded spec (the 7 in
mining/scout_actions/library.py minus 'idle'), emit one LibraryEntry per
mined cell where that spec was observed, with:
  - applicable_to = ((my_race, opp_race, t_bin),)
  - frequency = empirical P(spec | cell)
  - provenance = "replay_mined"

These entries are appended to the seed library so the optimizer's
candidates_for() returns BOTH the seed (applicable_to=()) and the
mined entries for the matching cell. The seed entries have
frequency=1.0 (uniform); the mined entries carry the prior signal.

When `W_OPT_FREQ_PRIOR > 0` and a mined entry exists for the active
cell, it strictly dominates the seed (same spec, frequency>0 → higher
J). When no mined entry exists, the seed is used as before.

Note: 'idle' is a control action — we don't emit a 'replay_mined' idle
entry. Its empirical frequency *does* feed the optimizer indirectly,
because it's the implicit baseline against which other specs' priors
sit. We may revisit this if the W_OPT_THRESHOLD gate becomes brittle.
"""

from __future__ import annotations

import os
import pickle
from typing import Dict, List, Optional, Tuple

from ..scout_actions.library import (LibraryEntry, ScoutActionLibrary,
                                       T_EARLY, T_OPENING)
from ..scout_actions.spec import ScoutActionSpec
from .aggregator import CellKey


# Map spec_name → spec factory function (lazy import to avoid circular)
def _spec_factory_for(name: str) -> Optional[ScoutActionSpec]:
    from ..scout_actions.library import (_spec_idle,
                                            _spec_medivac_overflight_main,
                                            _spec_reaper_check_natural_mineral_line,
                                            _spec_reaper_poke_main,
                                            _spec_worker_check_natural,
                                            _spec_worker_circle_main_perimeter,
                                            _spec_worker_scout_main_quick)
    factories = {
        "worker_scout_main_quick": _spec_worker_scout_main_quick,
        "worker_check_natural": _spec_worker_check_natural,
        "worker_circle_main_perimeter": _spec_worker_circle_main_perimeter,
        "reaper_poke_main": _spec_reaper_poke_main,
        "reaper_check_natural_mineral_line":
            _spec_reaper_check_natural_mineral_line,
        "medivac_overflight_main": _spec_medivac_overflight_main,
        "idle": _spec_idle,
    }
    fn = factories.get(name)
    return fn() if fn else None


def build_mined_entries(table: Dict[CellKey, Dict]) -> List[LibraryEntry]:
    """Convert frequency table to LibraryEntry list."""
    entries: List[LibraryEntry] = []
    for (my_race, opp_race, t_bin), rec in table.items():
        for spec_name, freq in rec["freq"].items():
            if spec_name == "idle":
                continue
            spec = _spec_factory_for(spec_name)
            if spec is None:
                continue
            entries.append(LibraryEntry(
                spec=spec,
                applicable_to=((my_race, opp_race, t_bin),),
                frequency=float(freq),
                provenance="replay_mined",
            ))
    return entries


def load_mined_entries(pickle_path: str) -> List[LibraryEntry]:
    """Convenience: load either format and return a LibraryEntry list.

    Accepts both an aggregator freq-table pickle (dict[CellKey, dict])
    and a pre-built entries pickle (list[LibraryEntry])."""
    if not os.path.exists(pickle_path):
        return []
    with open(pickle_path, "rb") as f:
        obj = pickle.load(f)
    if isinstance(obj, dict):
        return build_mined_entries(obj)
    if isinstance(obj, list):
        return obj
    raise ValueError(
        f"Unrecognised pickle format at {pickle_path}: {type(obj)}")


def attach_to_library(library: ScoutActionLibrary,
                       pickle_path: str) -> int:
    """Append mined entries to an existing library. Returns count added."""
    mined = load_mined_entries(pickle_path)
    for e in mined:
        library.add(e)
    return len(mined)


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("freq_pickle")
    ap.add_argument("--out", default="scout_library_entries.pkl",
                     help="output pickle of List[LibraryEntry]")
    args = ap.parse_args()
    with open(args.freq_pickle, "rb") as f:
        table = pickle.load(f)
    entries = build_mined_entries(table)
    with open(args.out, "wb") as f:
        pickle.dump(entries, f)
    print(f"[library_builder] wrote {len(entries)} mined LibraryEntry "
          f"rows to {args.out}")


if __name__ == "__main__":
    main()
