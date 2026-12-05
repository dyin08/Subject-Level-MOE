#!/bin/zsh
# bench3_q.sh, queued 12-05 11:30, after plan4_q.sh. Re-run of plan2's fair inference timing (bench2), because bench2 ran while another
# GPU job (outside this project) was running. Same settings as bench2, but waits until the machine is on AC power and no other Python
# job has used noticeable CPU for 10 minutes (checked every minute), then records the conditions next to the results.
# Predictions are those of plan2 (3b): GPU MoE88/MoE8 <= 1.2 at batch >= 16 with no per-expert sync; MoE 11 about as fast as MoE 8.
export PATH=/opt/anaconda3/bin:$PATH
while pgrep -f "plan4_q.sh" > /dev/null; do sleep 60; done
caffeinate -i -w $$ &
quiet=0
while [ $quiet -lt 10 ]; do
  busy=$(ps -Ao %cpu,command | awk '/[Pp]ython/ && !/bench3_q/ {s += $1} END {print int(s)}')
  if pmset -g batt | grep -q "AC Power" && [ "$busy" -lt 10 ]; then quiet=$((quiet + 1)); else quiet=0; fi
  sleep 60
done
{ date; pmset -g batt | tail -1; ps -Ao %cpu,comm -r | head -6; } > runs/bench3_conditions.log
for dev in mps cpu; do
  BB=1,16,64,256 BE=8,11,88 BMODES=dispatch,padded,capacity python3 bench_time.py $dev > runs/bench3_$dev.jsonl 2> runs/bench3_$dev.err
  BD=256 BL=2 BT=256 BH=512 BB=1,16,64 BE=8,11,88 BMODES=padded,capacity python3 bench_time.py $dev > runs/bench3full_$dev.jsonl 2> runs/bench3full_$dev.err
done
python3 plan2_an.py > runs/plan2_an.log 2>&1
touch runs/bench3_done
