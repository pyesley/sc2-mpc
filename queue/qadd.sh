#!/bin/bash
# qadd.sh "NAME ENV=.. ENV=.." ["NAME2 ..."]   append waves to the queue
S=/home/pyesley/sc2-mpc/queue
for l in "$@"; do flock $S/queue.lock sh -c "echo '$l' >> $S/queue.txt"; done
cat $S/queue.txt
