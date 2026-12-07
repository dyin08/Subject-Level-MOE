#!/bin/zsh
# acguard.sh PID, 12-07: pause one of our training runs (SIGSTOP) while on battery, resume it (SIGCONT) on mains power; exits when it ends.
P=$1
while kill -0 $P 2>/dev/null; do
  if pmset -g batt | grep -q "AC Power"; then kill -CONT $P; else kill -STOP $P; fi
  sleep 30
done
