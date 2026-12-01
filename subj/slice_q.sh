#!/bin/zsh
# How small can a subject expert be? Runs after the data-selection queue. Tiny dense 384, two runs at a time (10 GB cap).
# Stage 1: seed 0, every arm at every learning rate. Stage 2: seed 1, each arm at its best seed-0 learning rate.
while pgrep -f "spec_q.sh" > /dev/null || pgrep -f "timefull1_q.sh" > /dev/null; do sleep 60; done
export PATH=/opt/anaconda3/bin:$PATH
rm -f runs/slice_done
python3 slice_cmds.py grid | xargs -P 2 -S 4096 -I{} zsh -c '{}'
python3 slice_cmds.py confirm 2> runs/slice_pick.log | xargs -P 2 -S 4096 -I{} zsh -c '{}'
touch runs/slice_done
