#!/bin/zsh
# skipC.sh, 12-06 17:20: the user chose to skip plan 4 C (last-layer walls on languages, mid size, about 12 h) after last-layer walls were
# withdrawn on seeds (3-seed mean -0.013 at maximum conflict). Waits until plan4_q.sh (pid 89416) starts the first languages run, stops the
# queue and that run, finishes plan 4's analysis and marks plan 4 done, so bench3_q.sh (which waits on plan4_q.sh) can start.
cd "/Users/davinyin1/Downloads/CS2420/CS2420 Projects/subj"
export PATH=/opt/anaconda3/bin:$PATH
Q=89416
while kill -0 $Q 2>/dev/null; do
  c=$(pgrep -P $Q -f "RWKM_flat_glast")
  if [ -n "$c" ]; then kill $Q; sleep 1; kill $c; sleep 2; rm -f runs/RWKM_flat_glast.log; break; fi
  sleep 5
done
python3 plan4_an.py > runs/plan4_an.log 2>&1
python3 plan2_an.py > runs/plan2_an.log 2>&1
touch runs/plan4_done
echo "plan 4 C skipped at $(date)" >> runs/plan4_skipC.log
