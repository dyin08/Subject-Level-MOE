#!/bin/zsh
# Idea 2, round 3: expert widths between "too small for subject A" (32) and "one expert does everything" (128).
while pgrep -f subst_sweep.sh >/dev/null; do sleep 20; done
C="--N 11 --d 64 --lr 3e-3 --steps 5000"
{
for hid in 48 64; do
  for spec in "oracle:--mode oracle" "sub02:--mode sub --lam 0.02"; do
    tag=${spec%%:*}; a=${spec#*:}
    echo "THREADS=2 python3 subst.py $a $C --hid $hid --seed 0 --tag ${tag}_h${hid}_s0 > runs/subst_${tag}_h${hid}_s0.log 2>&1"
  done
done
} | xargs -P 3 -S 4096 -I{} zsh -c '{}'
grep -h RESULT runs/subst_*_h48_s0.log runs/subst_*_h64_s0.log
