#!/bin/bash
# Queue runner: plays the waves listed in queue.txt, one per line ("NAME ENV=.. ENV=.."), top first.
# The file can be edited while this runs (use qadd.sh, or edit under `flock queue.lock`).
# Stop: touch qrun.stop (finishes the wave in progress). Log: qrun.log
S=/home/pyesley/sc2-mpc/queue
Q=$S/queue.txt; L=$S/queue.lock
COMMON="MAPS=AcidPlantLE,CatalystLE AI_BUILDS=Rush,Timing,Power,Macro,Air W_WALL_LIMIT_S=1200 RUN_TIMEOUT=1400 W_GAME_LIMIT_S=1800 W_ALLOUT_RECALL=0.5 W_MICRO_MACHINE=1"
wait_free() { while pgrep -f "[m]ining.run_macro_selfplay" > /dev/null; do sleep 5; done; }
idle=0
while true; do
  [ -e $S/qrun.stop ] && { echo "QRUN STOPPED"; exit 0; }
  wait_free
  line=$(flock $L sh -c "head -n 1 $Q 2>/dev/null; tail -n +2 $Q > $Q.tmp 2>/dev/null && mv $Q.tmp $Q")
  if [ -z "$line" ]; then
    idle=$((idle + 1)); [ $idle -eq 1 ] && echo "QUEUE EMPTY $(date +%H:%M:%S)"
    [ $idle -gt 240 ] && { echo "QRUN IDLE 2h, EXIT"; exit 0; }
    sleep 30; continue
  fi
  idle=0
  set -- $line; name=$1; shift
  echo "=== $name start $(date +%H:%M:%S) :: $*"
  $S/run.sh $name 22 $COMMON "$@" | tail -1
  echo "=== $name done $(date +%H:%M:%S)"
done
