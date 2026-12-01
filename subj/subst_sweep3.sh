#!/bin/zsh
# Idea 2 (substitution), round 4: no compute cost for the first 40% of training, so experts learn A before the
# router is pushed to economise. Widths 48 and 64 (oracle can learn A there).
while pgrep -f subst_sweep2.sh >/dev/null; do sleep 20; done
C="--N 11 --d 64 --lr 3e-3 --steps 5000 --cost_warm 0.4"
{
for hid in 48 64; do
  for spec in "subw02:--mode sub --lam 0.02"; do
    tag=${spec%%:*}; a=${spec#*:}
    echo "THREADS=2 python3 subst.py $a $C --hid $hid --seed 0 --tag ${tag}_h${hid}_s0 > runs/subst_${tag}_h${hid}_s0.log 2>&1"
  done
done
} | xargs -P 3 -S 4096 -I{} zsh -c '{}'
grep -h RESULT runs/subst_subw02_h*_s0.log runs/subst_nosubw_h*_s0.log
