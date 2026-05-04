"""
Registry mapping a battle composition signature to its SMPC cost
variant. Consulted by the future SMPC selector when an engagement is
detected mid-game; if the composition matches an entry here, the
selector dispatches to that cost module.

Battle key format: "<my_comp> vs <enemy_comp>" using the same
"<TYPE>×<count>,<TYPE>×<count>" format BATTLE_LIBRARY.md uses (sorted
alphabetically by type name within each side).

Add an entry here when a SMPC cost variant has been tuned to win the
battle. The `build_library.py` script reads this file to mark library
entries DONE.
"""

# {battle_key: cost_module_name}
BATTLE_TO_VARIANT = {
    # 1M+1MM vs 1S — pre_adv 1.34, a-move 60% (12/20), MPC 100% (20/20).
    "MARAUDER×1,MARINE×1 vs STALKER×1": "cost_bio_v_stalker",

    # 5M+1MM vs 2S — pre_adv 1.49, both a-move and MPC 100% on Flat32.
    "MARAUDER×1,MARINE×5 vs STALKER×2": "cost_bio_v_stalker",

    # 1M+1MM vs 1MM (bio mirror, recurring 5× in mining) —
    # pre_adv 1.55, a-move 37% (11/30), MPC 100% (30/30).
    # The kill-zone avoidance + focus-fire combo solves it cleanly.
    "MARAUDER×1,MARINE×1 vs MARAUDER×1": "cost_bio_v_marauder",

    # Banshee harass mission (1 banshee vs 6 SCVs + 3 marines + 1 turret +
    # 4 structures) — first SKIRMISH-class entry. Two-objective cost
    # (kill workers + see structures, don't die). a-move 40% (8/20),
    # MPC iter-1 55%, iter-2 80%, iter-3 90% (27/30).
    "BANSHEE×1 vs SCV×6,MARINE×3,MISSILETURRET×1": "cost_banshee_harass",
}


def pick_variant(my_comp_key: str, enemy_comp_key: str) -> str | None:
    """Return cost module name for this matchup, or None if no variant."""
    key = f"{my_comp_key} vs {enemy_comp_key}"
    return BATTLE_TO_VARIANT.get(key)
