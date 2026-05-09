"""Scout-action package — Layer 1 v2 of the adaptive-strategy stack.

Three layers:
- symbols.py — closed vocabulary of named map locations + grounding to (x,y)
- spec.py    — ScoutActionSpec dataclass (NL description + structured fields)
- library.py — ScoutActionLibrary, hand-curated seed entries (mined entries
               will be appended later from the replay-trajectory ETL)
- runtime.py — ScoutActionInstance: state machine wrapping a spec at runtime
- optimizer.py — ScoutOptimizer: argmax_a J(a|belief) / cost(a) picker

The natural-language description is the canonical representation of an
action — Claude reads/writes/modifies the NL, and the runtime grounds
it deterministically through the symbol vocabulary.
"""

from .spec import ScoutActionSpec
from .library import ScoutActionLibrary, default_terran_seed_library
from .symbols import Symbol, ground_symbol
from .optimizer import ScoutOptimizer
