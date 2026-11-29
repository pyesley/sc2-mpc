#!/bin/bash
# usage: run.sh RUN_NAME N [EXTRA=1 ...]
cd /home/pyesley/sc2-mpc
name=$1; n=$2; shift 2
env DIFFS=Hard W_USE_SMPC=1 L3_USE_TECH_RUSH_RAMP=1 W_TECH_RAMP_START=180 W_TECH_RAMP_FULL=300 W_BUNKER_COUNT=0 W_WALL_NATURAL_DISABLE=1 W_GARRISON_DISABLE=1 W_FIND_PLACEMENT_DISABLE=1 RUN_NAME=$name "$@" python -m mining.run_macro_selfplay $n 2>&1 | grep -E "^\s+\[g|Total wall|WIN|wins|Win" | tail -60
