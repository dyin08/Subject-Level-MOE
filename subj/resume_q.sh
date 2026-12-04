#!/bin/zsh
# resume_q.sh, 12-03: the user paused the runs for 4 hours at 13:31. Waits on the wall clock (so a laptop sleep does not delay it),
# then resumes the paused languages run (pid 56211) and plan2_q.sh (pid 49523), and keeps the machine awake while plan2 runs.
until [ $(date +%s) -ge 1796337086 ]; do sleep 60; done
kill -CONT 56211 49523
caffeinate -i -w 49523 &
echo "resumed at $(date +%H:%M)" >> runs/resume.log
